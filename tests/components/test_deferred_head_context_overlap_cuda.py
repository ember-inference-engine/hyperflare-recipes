# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""0-ULP CUDA graph parity and A/B overlap timing for deferred monolithic target head + PreparedContext."""

from __future__ import annotations

import gc
import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


def _deepseek41_config():
    from hyperflare_recipes.recipes.deepseek41.config import (
        ModelConfig,
        QUALIFIED_ENCODER_SCHEDULE,
        TEXT_GEOMETRY,
    )

    text = {
        **TEXT_GEOMETRY,
        **QUALIFIED_ENCODER_SCHEDULE,
        "hidden_size": 5120,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "compress_rope_theta": 10000.0,
        "rope_scaling": {
            "original_max_position_embeddings": 4096,
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 40.0,
        },
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [37, 38, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
        "compress_ratios": [*QUALIFIED_ENCODER_SCHEDULE["compress_ratios"], 0, 0, 0],
    }
    quant = {
        "quant_method": "fp8",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
        "activation_scheme": "dynamic",
    }
    return ModelConfig(text, quant)


class _HeadThenContextFwd:
    """Baseline unchunked verify order: target LM head finishes before context start_prepare."""

    def __init__(self, head, ctx, hidden, aux, counts, meta, out_logits):
        self.head, self.ctx = head, ctx
        self.hidden, self.aux, self.counts, self.meta = hidden, aux, counts, meta
        self.out_logits = out_logits

    def __call__(self):
        h = self.hidden + 0.0
        a = self.aux + 0.0
        logits = self.head(h)
        pending = self.ctx.start_prepare(a, self.meta)
        self.out_logits.copy_(logits)
        self.ctx.commit_prepared(pending, self.counts, self.meta)


class _DeferredHeadOverlapFwd:
    """Overlapped unchunked verify order: start_prepare -> order_barrier -> target LM head -> commit."""

    def __init__(self, head, ctx, hidden, aux, counts, meta, out_logits):
        self.head, self.ctx = head, ctx
        self.hidden, self.aux, self.counts, self.meta = hidden, aux, counts, meta
        self.out_logits = out_logits

    def __call__(self):
        from hyperflare_recipes.components.collectives import order_barrier
        from hyperflare_recipes.components.parallel_draft import _context_overlap_dependency

        h = self.hidden + 0.0
        a = self.aux + 0.0
        pending = self.ctx.start_prepare(a, self.meta)
        dep = _context_overlap_dependency(pending, main_only=False)
        assert dep is not None
        order_barrier(h, [dep])
        logits = self.head(h)
        self.out_logits.copy_(logits)
        self.ctx.commit_prepared(pending, self.counts, self.meta)


@pytest.mark.parametrize(("tokens", "vocab"), [(6, 32320), (48, 129280), (96, 129280)])
@torch.no_grad()
def test_deferred_head_context_overlap_0ulp_and_timing(tokens: int, vocab: int) -> None:
    """Verify 0-ULP logits/KV parity and zero replay allocations when overlapping head + PreparedContext."""
    from b12x.gemm._shared.wo_mxfp8 import quantize_mxfp8_rows_torch
    from b12x.gemm.blockscaled import pack_weight
    from ignition.preparation.aot import aot_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_recipes.components.dspark import PreparedContext
    from hyperflare_recipes.components.linear import UnquantizedProjection
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool

    torch._dynamo.reset()
    device = torch.device("cuda:0")
    config = _deepseek41_config()
    hidden_dim = 5120
    aux_cols = len(config.draft.target_layers) * hidden_dim
    draft_layers = config.draft.layers

    gen = torch.Generator(device="cpu").manual_seed(4215 + tokens)
    head_w = (torch.randn((vocab, hidden_dim), generator=gen) * 0.02).to(device=device, dtype=torch.bfloat16).contiguous()
    main_bf16 = (torch.randn((hidden_dim, aux_cols), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    kv_bf16 = (torch.randn((512 * draft_layers, hidden_dim), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)

    def pack_mxfp8(w_bf16):
        q = quantize_mxfp8_rows_torch(w_bf16)
        return pack_weight(
            q.values.contiguous(),
            q.scale_rows.view(torch.uint8).reshape(w_bf16.shape[0], -1).contiguous(),
            recipe="mxfp8",
        )

    weights = SimpleNamespace(
        config=config,
        shard=TensorParallelShard(0, 1),
        draft=SimpleNamespace(
            main_projection=pack_mxfp8(main_bf16),
            context_kv=pack_mxfp8(kv_bf16),
            main_norm=torch.ones((hidden_dim,), dtype=torch.bfloat16, device=device),
            layers=tuple(
                SimpleNamespace(attention={"kv_norm": torch.ones((512,), dtype=torch.bfloat16, device=device)})
                for _ in range(draft_layers)
            ),
        ),
    )

    width = 6
    batch = max(1, tokens // width)
    pool_base = ContinuationPool.allocate(config, batch + 2, 4, device, dspark=True)
    pool_ovlp = ContinuationPool.allocate(config, batch + 2, 4, device, dspark=True)
    meta = Metadata.allocate(tokens, batch, 2, device, samples=batch * width, max_query_tokens=width)
    hidden = (torch.randn((tokens, hidden_dim), generator=gen) * 0.1).to(device=device, dtype=torch.bfloat16).contiguous()
    aux = (torch.randn((tokens, aux_cols), generator=gen) * 0.1).to(device=device, dtype=torch.bfloat16).contiguous()
    counts = torch.full((batch,), min(3, width), dtype=torch.int32, device=device)
    starts = torch.arange(batch, dtype=torch.int64, device=device) * 16
    lengths = torch.full((batch,), width, dtype=torch.int32, device=device)
    states = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    pages = torch.zeros((batch, 2), dtype=torch.int32, device=device)
    meta.set(
        starts,
        lengths,
        states,
        pages,
        torch.zeros((batch, width), dtype=torch.int64, device=device),
        torch.tensor([batch], dtype=torch.int32, device=device),
    )
    out_base = torch.empty((tokens, vocab), dtype=torch.float32, device=device)
    out_ovlp = torch.empty((tokens, vocab), dtype=torch.float32, device=device)
    decl_logits = torch.empty((tokens, vocab), dtype=torch.float32, device=device)

    arena = ScratchArena(device, overlap=True)
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"test-deferred-head-ovlp-{tokens}-{vocab}",
        workload_schema="test",
        numerical_policy="default",
        compile_workers=4,
        autotune_effort="default",
    ) as session:
        session.register_scratch(arena)
        head_base = UnquantizedProjection(hidden, head_w, decl_logits, session=session, name="head_base").functional(
            session=session
        )
        head_ovlp = UnquantizedProjection(hidden, head_w, decl_logits, session=session, name="head_ovlp").functional(
            session=session
        )
        ctx_base = PreparedContext(weights, aux, meta, pool_base, session=session, name="ctx_base", workspace=arena)
        ctx_ovlp = PreparedContext(weights, aux, meta, pool_ovlp, session=session, name="ctx_ovlp", workspace=arena)
        session.tune(show_progress=False)
        assert ctx_ovlp.can_overlap_with(None, None)

        f_base = _HeadThenContextFwd(head_base, ctx_base, hidden, aux, counts, meta, out_base)
        f_ovlp = _DeferredHeadOverlapFwd(head_ovlp, ctx_ovlp, hidden, aux, counts, meta, out_ovlp)
        c_base = aot_forward(f_base)
        c_ovlp = aot_forward(f_ovlp)
        c_base(f_base)
        c_ovlp(f_ovlp)
        torch.cuda.synchronize()

        g_base = torch.cuda.CUDAGraph()
        g_ovlp = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(g_base):
            c_base(f_base)
        with session.capture(), torch.cuda.graph(g_ovlp):
            c_ovlp(f_ovlp)
        del ctx_ovlp, f_ovlp
        gc.collect()
        try:
            for _ in range(2):
                hidden.normal_(std=0.1)
                aux.normal_(std=0.1)
                pool_base.clear_for_preparation()
                pool_ovlp.clear_for_preparation()
                before = torch.cuda.memory_stats()["allocation.all.allocated"]
                g_base.replay()
                g_ovlp.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
                assert torch.equal(out_ovlp, out_base)
                for layer_idx in range(draft_layers):
                    assert torch.equal(
                        pool_ovlp.window(layer_idx, draft=True),
                        pool_base.window(layer_idx, draft=True),
                    )
            # Measure A/B graph replay wall time for profiling.
            iters = 30
            for _ in range(5):
                g_base.replay()
                g_ovlp.replay()
            torch.cuda.synchronize()
            s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s0.record()
            for _ in range(iters):
                g_base.replay()
            e0.record()
            s1.record()
            for _ in range(iters):
                g_ovlp.replay()
            e1.record()
            torch.cuda.synchronize()
            base_us = s0.elapsed_time(e0) * 1000.0 / iters
            ovlp_us = s1.elapsed_time(e1) * 1000.0 / iters
            print(f"tokens={tokens} vocab={vocab}: base={base_us:.1f}us overlap={ovlp_us:.1f}us delta={ovlp_us - base_us:+.1f}us")
        finally:
            g_base.reset()
            g_ovlp.reset()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM120 CUDA-graph tests for verify/draft live_tokens gating in recipes."""

from __future__ import annotations

import inspect
from unittest import mock

import pytest
import torch


def _is_sm12x_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12


def _b12x_supports_all_live_tokens() -> bool:
    try:
        from b12x.gemm import bf16_gemv, blockscaled, wo_projection
    except Exception:
        return False
    return all(
        "live_tokens_gating" in inspect.signature(fn).parameters
        for fn in (
            bf16_gemv.plan,
            blockscaled.plan,
            blockscaled.plan_swiglu_down,
            wo_projection.plan,
        )
    )


def test_component_signatures_expose_live_tokens_gating_and_forwarding() -> None:
    from hyperflare_recipes.components.attention_output import (
        PreparedGroupedOutputProjection,
    )
    from hyperflare_recipes.components.dense_epilogues import (
        PreparedFusedSwiGLUDown,
        run_encoded_projection_rope,
    )
    from hyperflare_recipes.components.linear import (
        QuantizedProjection,
        UnquantizedProjection,
    )
    from hyperflare_recipes.components.mlp import PreparedMLP
    from hyperflare_recipes.components.projection_overlap import (
        ConcurrentAttentionAux,
        run_mxfp8_projection_rope,
    )
    from hyperflare_recipes.components.vocabulary import (
        PreparedVocabularyProjection,
        WidenedQuantizedProjection,
    )

    for cls in (
        UnquantizedProjection,
        QuantizedProjection,
        WidenedQuantizedProjection,
        PreparedVocabularyProjection,
        PreparedMLP,
        PreparedFusedSwiGLUDown,
        PreparedGroupedOutputProjection,
    ):
        init_params = inspect.signature(cls.__init__).parameters
        call_params = inspect.signature(cls.__call__).parameters
        assert "live_tokens_gating" in init_params, f"{cls.__name__}.__init__"
        assert init_params["live_tokens_gating"].default is False
        assert "live_tokens" in call_params, f"{cls.__name__}.__call__"
        assert call_params["live_tokens"].default is None

    for fn in (
        run_encoded_projection_rope,
        run_mxfp8_projection_rope,
        ConcurrentAttentionAux.start,
    ):
        params = inspect.signature(fn).parameters
        assert "live_tokens" in params, f"{fn.__qualname__}"
        assert params["live_tokens"].default is None


def test_unquantized_projection_falls_back_when_b12x_lacks_live_tokens_gating() -> None:
    from b12x.gemm import bf16_gemv
    from hyperflare_recipes.components import linear

    seen_plan_kwargs: list[dict] = []
    seen_mm_kwargs: list[dict] = []

    class _FakePlan:
        def request(self, **kwargs):
            return kwargs

    def _legacy_plan(query):
        seen_plan_kwargs.append({"query": query})
        return _FakePlan()

    def _legacy_mm(a, b, *, out=None, plan=None, bias=None):
        seen_mm_kwargs.append({"out": out, "plan": plan, "bias": bias})
        return out

    linear._cached_accepts_kwarg.cache_clear()
    src = torch.zeros((256, 64), dtype=torch.bfloat16)
    weight = torch.zeros((128, 64), dtype=torch.bfloat16)
    out = torch.zeros((256, 128), dtype=torch.float32)
    live = torch.tensor([128], dtype=torch.int32)
    with (
        mock.patch.object(bf16_gemv, "plan", new=_legacy_plan),
        mock.patch.object(bf16_gemv, "mm", new=_legacy_mm),
        mock.patch.object(linear, "declare"),
    ):
        linear._cached_accepts_kwarg.cache_clear()
        proj = linear.UnquantizedProjection(
            src,
            weight,
            out,
            session=None,
            name="legacy_head",
            live_tokens_gating=True,
            benchmark_live_tokens=170,
        )
        assert proj.live_tokens_gating is False
        res = proj(src, live_tokens=live)
        assert res is out
        assert len(seen_plan_kwargs) == 1
        assert len(seen_mm_kwargs) == 1
    linear._cached_accepts_kwarg.cache_clear()


@pytest.mark.skipif(
    not (_is_sm12x_cuda() and _b12x_supports_all_live_tokens()),
    reason="requires SM12x CUDA GPU and b12x live_tokens_gating support",
)
def test_vocabulary_projection_live_tokens_cuda_graph_fp32_and_bf16() -> None:
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(17)
    m_cap, n_vocab, k = 768, 32320, 5120
    src = torch.randn((m_cap, k), dtype=torch.bfloat16, device=device) * 0.125
    weight = torch.randn((n_vocab, k), dtype=torch.bfloat16, device=device) * 0.125

    for out_dtype in (torch.float32, torch.bfloat16):
        local_out = torch.empty((m_cap, n_vocab), dtype=out_dtype, device=device)
        with PreparationSession(
            device=device, autotune=True, compile_workers=2
        ) as session:
            vocab = PreparedVocabularyProjection(
                src,
                weight,
                local_out,
                local_out,
                runtime=None,
                coordinator=None,
                session=session,
                name=f"head_{out_dtype}",
                gather=False,
                live_tokens_gating=True,
                benchmark_live_tokens=512,
            )
            session.freeze()
            assert vocab.projection.plan.selection.config.backend == "prefill"

            ref = vocab(src).clone()
            lt = torch.tensor([m_cap], dtype=torch.int32, device=device)
            vocab(src, live_tokens=lt)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = vocab(src, live_tokens=lt)

            for live_m in (0, 1, 128, 385, 590, m_cap):
                lt.fill_(live_m)
                local_out.fill_(-11.0)
                g.replay()
                torch.cuda.synchronize()
                if live_m > 0:
                    torch.testing.assert_close(
                        out[:live_m], ref[:live_m], rtol=0.0, atol=0.0
                    )
                tile_end = ((live_m + 127) // 128) * 128
                if tile_end < m_cap:
                    assert torch.all(out[tile_end:] == -11.0)


@pytest.mark.skipif(
    not (_is_sm12x_cuda() and _b12x_supports_all_live_tokens()),
    reason="requires SM12x CUDA GPU and b12x live_tokens_gating support",
)
def test_quantized_projection_and_mlp_live_tokens_cuda_graph() -> None:
    from b12x.gemm import blockscaled
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
    from hyperflare_recipes.components.weights import MLPWeights
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(29)
    m_cap, hidden, inter = 1024, 5120, 2304
    src = torch.randn((m_cap, hidden), dtype=torch.bfloat16, device=device) * 0.25

    def _pack_mxfp8(out_f: int, in_f: int):
        w_q = (torch.randn((out_f, in_f), device=device) * 0.25).to(
            torch.float8_e4m3fn
        )
        w_s = torch.randint(
            125, 130, (out_f, in_f // 32), dtype=torch.uint8, device=device
        )
        return blockscaled.pack_weight(w_q, w_s, recipe="mxfp8")

    weights = MLPWeights(
        gate_up=_pack_mxfp8(2 * inter, hidden),
        down=_pack_mxfp8(hidden, inter),
    )
    scratch = MLPScratch.allocate(m_cap, hidden, inter, device)
    arena = ScratchArena(device)
    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        mlp = PreparedMLP(
            src,
            weights,
            scratch.gate_up,
            scratch.intermediate,
            scratch.output,
            session=session,
            name="shared_live",
            workspace=arena,
            round_silu=False,
            activation_mode="auto",
            live_tokens_gating=True,
            benchmark_live_tokens=682,
        )
        session.freeze()

        assert mlp.up_projection.live_tokens_gating is True
        assert mlp.fused_swiglu_down is not None
        assert mlp.fused_swiglu_down.live_tokens_gating is True

        ref = mlp(src).clone()
        lt = torch.tensor([m_cap], dtype=torch.int32, device=device)
        mlp(src, live_tokens=lt)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = mlp(src, live_tokens=lt)

        for live_m in (0, 1, 128, 590, m_cap):
            lt.fill_(live_m)
            scratch.output.fill_(-13.0)
            g.replay()
            torch.cuda.synchronize()
            if live_m > 0:
                if live_m == m_cap:
                    torch.testing.assert_close(
                        out[:live_m], ref[:live_m], rtol=0.0, atol=0.0
                    )
                else:
                    torch.testing.assert_close(
                        out[:live_m], ref[:live_m], rtol=2e-2, atol=2e-2
                    )
            tile_end = ((live_m + 127) // 128) * 128
            if tile_end < m_cap:
                assert torch.all(out[tile_end:] == -13.0)


@pytest.mark.skipif(
    not (_is_sm12x_cuda() and _b12x_supports_all_live_tokens()),
    reason="requires SM12x CUDA GPU and b12x live_tokens_gating support",
)
def test_grouped_output_projection_live_tokens_cuda_graph() -> None:
    from b12x.gemm import wo_projection
    from b12x.gemm._shared.wo_mxfp8 import quantize_mxfp8_rows_torch
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.attention_output import (
        PreparedGroupedOutputProjection,
    )
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(41)
    m_cap, groups, group_width, rank, hidden = 1024, 8, 4096, 1024, 5120
    x = torch.randn((m_cap, group_width, groups), dtype=torch.bfloat16, device=device)
    x_q = quantize_mxfp8_rows_torch(x)
    w_a = (
        torch.randn((groups * rank, group_width), device=device)
        / (group_width**0.5)
    ).to(torch.float8_e4m3fn)
    s_a = torch.exp2(
        torch.randint(
            -2, 3, (groups * rank // 32, group_width // 32), device=device
        ).float()
    )
    w_b = (
        torch.randn((hidden, groups * rank), device=device)
        / ((groups * rank) ** 0.5)
    ).to(torch.float8_e4m3fn)
    s_b = torch.exp2(
        torch.randint(
            -2, 3, (hidden // 32, (groups * rank) // 32), device=device
        ).float()
    )
    weights = wo_projection.pack_weights(
        w_a,
        s_a,
        w_b,
        s_b,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        block_size=(32, 32),
    )
    out_buf = torch.empty((m_cap, hidden), dtype=torch.bfloat16, device=device)
    arena = ScratchArena(device)
    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        proj = PreparedGroupedOutputProjection(
            x_q,
            weights,
            out_buf,
            session=session,
            name="wo_live",
            workspace=arena,
            prequantized=True,
            live_tokens_gating=True,
            benchmark_live_tokens=682,
        )
        session.freeze()

        assert proj.live_tokens_gating is True
        ref = proj(x_q).clone()
        lt = torch.tensor([m_cap], dtype=torch.int32, device=device)
        proj(x_q, live_tokens=lt)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = proj(x_q, live_tokens=lt)

        for live_m in (0, 1, 128, 590, m_cap):
            lt.fill_(live_m)
            out_buf.fill_(-15.0)
            g.replay()
            torch.cuda.synchronize()
            if live_m > 0:
                if live_m == m_cap:
                    torch.testing.assert_close(
                        out[:live_m], ref[:live_m], rtol=0.0, atol=0.0
                    )
                else:
                    torch.testing.assert_close(
                        out[:live_m], ref[:live_m], rtol=2e-2, atol=2e-2
                    )
            tile_end = ((live_m + 127) // 128) * 128
            if tile_end < m_cap:
                assert torch.all(out[tile_end:] == -15.0)

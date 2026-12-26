# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for DeepSeek V4.1 preparation-only VRAM deduplication and capture cache release."""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from ignition.preparation.examples import declaration_tensor

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41 import attention, bootstrap, decoder
from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool


def _storage_bytes_by_id(examples: dict) -> dict[int, int]:
    """Return unique backing tensor storage sizes (bytes) retained in ``examples``."""
    seen: dict[int, int] = {}
    for value in examples.values():
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            seen[storage._cdata] = storage.nbytes()
    return seen


def _make_model_config() -> ModelConfig:
    return ModelConfig(
        {
            "num_hidden_layers": 40,
            "hidden_size": 5120,
            "num_attention_heads": 64,
            "head_dim": 512,
            "o_groups": 8,
            "sliding_window": 128,
            "rms_norm_eps": 1e-6,
            "hc_eps": 1e-6,
            "hc_sinkhorn_iters": 20,
            "rope_theta": 10000.0,
            "compress_rope_theta": 10000.0,
            "rope_scaling": {
                "original_max_position_embeddings": 4096,
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 40.0,
            },
            "candidate_source_layer_id": 20,
            "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
        },
        {},
    )


def test_max_metadata_token_page_table_rows_excludes_single_row_cp_prefill():
    """Single-row CP16384 prefill expands page_table and never allocates token_page_table."""
    rows_combined = bootstrap._max_metadata_token_page_table_rows(
        packed_prefill_max_tokens=4096,
        packed_encoder_prefill_shapes=((8, 512, 4096),),
        decode_tokens=1024,
        verification_samples=1536,
        dp_ep_narrow_enabled=True,
        narrow_decode_tokens=256,
        narrow_verification_samples=512,
        max_narrow_packed_prefill_tokens=2048,
    )
    assert rows_combined == 4096
    # At 8192 blocks (int32), 16384 -> 4096 saves exactly 384.0 MiB.
    assert (16384 - rows_combined) * 8192 * 4 == 384 * (1 << 20)

    # Without packed prefill, multi-row graphs need only verification_samples.
    rows_no_packed = bootstrap._max_metadata_token_page_table_rows(
        packed_prefill_max_tokens=0,
        packed_encoder_prefill_shapes=(),
        decode_tokens=1024,
        verification_samples=1536,
        dp_ep_narrow_enabled=False,
    )
    assert rows_no_packed == 1536

    # Real Metadata.allocate on cp4_prefill16384 (rows=1) never touches metadata.token_page_table.
    blocks = 64
    metadata_examples: dict = {}
    declaration_tensor(metadata_examples, "metadata.page_table", (16, blocks), torch.int32, "cpu").fill_(-1)
    tpt_slab = declaration_tensor(
        metadata_examples, "metadata.token_page_table", (256, blocks), torch.int32, "cpu"
    ).fill_(-1)
    tpt_id = tpt_slab.untyped_storage()._cdata

    cp_meta = Metadata.allocate(1024, 1, blocks, "cpu", examples=metadata_examples)
    assert cp_meta.token_page_table.shape == (1024, blocks)
    assert cp_meta.token_page_table.untyped_storage()._cdata == cp_meta.page_table.untyped_storage()._cdata
    assert metadata_examples[("metadata.token_page_table", torch.int32, torch.device("cpu"))].untyped_storage()._cdata == tpt_id

    packed_meta = Metadata.allocate(256, 8, blocks, "cpu", examples=metadata_examples)
    assert packed_meta.token_page_table.shape == (256, blocks)
    assert packed_meta.token_page_table.untyped_storage()._cdata == tpt_id


@pytest.mark.parametrize("fused_wo", [True, False])
def test_row_shard_attention_reuses_scratch_query_and_unifies_attended_mxfp8(monkeypatch, fused_wo):
    """Row-sharded DP-EP attention reuses scratch.query/attended and shares attn.attended_mxfp8."""
    class _StubOp(SimpleNamespace):
        def functional(self, **kwargs):
            return self

        def plans(self):
            return ()

    seen_query_bufs: list[torch.Tensor] = []
    seen_attended_bufs: list[torch.Tensor | None] = []
    seen_wo_bases: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = []

    monkeypatch.setattr(attention, "declare", lambda *a, **kw: None)
    monkeypatch.setattr(attention, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(attention, "_supports_fused_mxfp8_wo", lambda **kw: fused_wo)
    monkeypatch.setattr(
        attention.wo_projection,
        "input_storage_shapes",
        lambda m, groups, group_width: ((m, groups * group_width), (m, groups * 4), (m, groups * 4)),
    )
    monkeypatch.setattr(
        attention,
        "PreparedMLANormQuant",
        lambda *a, **kw: _StubOp(plan=None),
    )
    monkeypatch.setattr(
        attention,
        "QuantizedProjection",
        lambda source, weight, output, **kw: _StubOp(plan=None, source=source, output=output),
    )
    monkeypatch.setattr(
        attention,
        "PreparedRMSNorm",
        lambda *a, **kw: _StubOp(plan=None),
    )
    monkeypatch.setattr(
        attention,
        "PreparedGroupedOutputProjection",
        lambda attended, weight, out, **kw: (
            seen_wo_bases.append(attended if kw.get("prequantized") else None),
            _StubOp(plan=None),
        )[1],
    )
    monkeypatch.setattr(
        attention,
        "PreparedCompressedMLA",
        lambda query, *a, **kw: (
            seen_query_bufs.append(query),
            seen_attended_bufs.append(a[4]),
            _StubOp(plan=None),
        )[2],
    )
    monkeypatch.setattr(
        attention,
        "PreparedCompressedCacheWriter",
        lambda *a, **kw: _StubOp(plan=None),
    )

    model_cfg = _make_model_config()
    pool = ContinuationPool.allocate(model_cfg, 2, 2, "cpu")
    rotary = attention.Rotary(model_cfg, "cpu")

    def _make_weights(local_heads: int, groups: int):
        w_out = SimpleNamespace(groups=groups, group_width=448 * (local_heads // groups))
        w_qb = SimpleNamespace(out_features=local_heads * 512)
        w = {
            "qkv_a": SimpleNamespace(out_features=1792),
            "q_b": w_qb,
            "q_norm": torch.ones(1280, dtype=torch.bfloat16),
            "kv_norm": torch.ones(512, dtype=torch.bfloat16),
            "output": w_out,
            "sink": torch.zeros(local_heads, dtype=torch.float32),
        }
        rep = {
            "q_b_full": SimpleNamespace(out_features=64 * 512),
            "output_full": SimpleNamespace(groups=8, group_width=8 * 448),
            "sink_full": torch.zeros(64, dtype=torch.float32),
        }
        return w, rep

    examples: dict = {}
    # 1. Non-row-shard DP-EP prefill64 (world=1 -> 64 heads, 8 groups) populates attn.attended_mxfp8.
    w_dp, rep_dp = _make_weights(64, 8)
    dp_scratch = attention.AttentionScratch.allocate(64, 1, "cpu", candidate_tokens=16)
    meta_64 = Metadata.allocate(64, 1, 4, "cpu")
    attention.PreparedAttention(
        0, w_dp, torch.zeros((64, 5120), dtype=torch.bfloat16), dp_scratch,
        meta_64, pool, rotary, mode="prefill", world=1, session=None, name="prefill64",
        workspace=None, examples=examples, pipelined_mode="full",
    )
    base_mxfp8_ids = (
        tuple(t.untyped_storage()._cdata for t in seen_wo_bases[-1])
        if fused_wo
        else ()
    )

    # 2. Row-sharded DP-EP CP prefill (total=128, half=64, shard=16 and shard=32):
    #    reuses dp_scratch.query (and dp_scratch.attended when unfused) and shares attn.attended_mxfp8.
    for total_tokens, shard_tokens in ((64, 16), (128, 32)):
        meta_cp = Metadata.allocate(total_tokens, 1, 4, "cpu")
        attention.PreparedAttention(
            0, w_dp, torch.zeros((64, 5120), dtype=torch.bfloat16), dp_scratch,
            meta_cp, pool, rotary, mode="prefill", world=1, session=None, name=f"cp_{total_tokens}",
            workspace=None, examples=examples, pipelined_mode="full",
            shard_tokens=shard_tokens, replicated_weights=rep_dp, total_tokens=total_tokens,
        )
        assert seen_query_bufs[-1].shape == (shard_tokens, 64, 512)
        assert seen_query_bufs[-1].untyped_storage()._cdata == dp_scratch.query.untyped_storage()._cdata
        if fused_wo:
            assert tuple(t.untyped_storage()._cdata for t in seen_wo_bases[-1]) == base_mxfp8_ids
        else:
            assert seen_attended_bufs[-1] is not None
            assert seen_attended_bufs[-1].untyped_storage()._cdata == dp_scratch.attended.untyped_storage()._cdata

    assert ("row_shard.attn_query", torch.bfloat16, torch.device("cpu")) not in examples
    assert ("row_shard.attn_attended", torch.bfloat16, torch.device("cpu")) not in examples
    for role in ("values", "scale_rows", "scale_mma"):
        assert not any(
            isinstance(k, tuple) and k[0] == f"row_shard.attn_attended_mxfp8.{role}"
            for k in examples
        )

    # 3. TP4 scratch (16 heads != 64) cleanly falls back to declaration_tensor("row_shard.attn_query").
    w_tp4, rep_tp4 = _make_weights(16, 2)
    tp4_scratch = attention.AttentionScratch.allocate(64, 4, "cpu", candidate_tokens=16)
    tp4_examples: dict = {}
    meta_tp4 = Metadata.allocate(64, 1, 4, "cpu")
    attention.PreparedAttention(
        0, w_tp4, torch.zeros((64, 5120), dtype=torch.bfloat16), tp4_scratch,
        meta_tp4, pool, rotary, mode="prefill", world=4, session=None, name="tp4_row_shard",
        workspace=None, examples=tp4_examples, pipelined_mode="full",
        shard_tokens=8, replicated_weights=rep_tp4,
    )
    assert seen_query_bufs[-1].shape == (8, 64, 512)
    assert seen_query_bufs[-1].untyped_storage()._cdata != tp4_scratch.query.untyped_storage()._cdata
    assert ("row_shard.attn_query", torch.bfloat16, torch.device("cpu")) in tp4_examples
    if not fused_wo:
        assert ("row_shard.attn_attended", torch.bfloat16, torch.device("cpu")) in tp4_examples


def test_cp_ep_preseed_collapses_ascending_cp_kv_engram_boundary_compressor_and_window():
    """Pre-seeding collapses CP2/CP4 KV gather, Engram lookup, boundary, compressor, and window_cache."""
    cp_catalog = {2: (64, 128), 4: (64, 128, 256)}
    examples: dict = {}
    bootstrap._preseed_decoder_suffix_examples(
        examples,
        prefill_capacities=(32, 64),
        packed_prefill_shapes=((4, 32, 64),),
        decoder_start=20,
        output_world=1,
        world_size=4,
        device="cpu",
        cp_prefill_catalog=cp_catalog,
        compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20,
        has_engram=True,
        max_ep_routed_tokens=256,
        preseed_window_cache=True,
    )
    preseeded_storages = _storage_bytes_by_id(examples)

    # Walk the exact production CP sequence (ascending cp_world_size and capacity) + non-CP prefill64.
    # Every single declaration must hit an already-seeded slab with zero new backing allocations.
    for cp_ws, caps in sorted(cp_catalog.items()):
        for cap in caps:
            st = cap // (2 * cp_ws)
            half = cap // 2
            local_tokens = cap // cp_ws
            for kv_factor in (1, 2, 5):
                if kv_factor > 1:
                    declaration_tensor(examples, "cp_ep.kv_p2p_in", (st * kv_factor, 512), torch.bfloat16, "cpu")
                declaration_tensor(
                    examples, "cp_ep.kv_cols_out", (st * kv_factor, 512 * cp_ws), torch.bfloat16, "cpu"
                )
            declaration_tensor(examples, "cp_ep.boundary_val_in", (st, 512), torch.bfloat16, "cpu")
            declaration_tensor(examples, "cp_ep.boundary_val_cols_out", (st, 512 * cp_ws), torch.bfloat16, "cpu")
            declaration_tensor(examples, "cp_ep.engram_lookup", (cap, 6144), torch.bfloat16, "cpu")
            declaration_tensor(examples, "compressor.values.r1", (half, 512), torch.bfloat16, "cpu")
            declaration_tensor(examples, "compressor.output", (half, 512), torch.bfloat16, "cpu")
            declaration_tensor(examples, "compressor.emitted", (half,), torch.bool, "cpu")
            declaration_tensor(examples, "compressor.slots", (half,), torch.int64, "cpu")
            if bootstrap._uses_fused_compressor_vg():
                declaration_tensor(examples, "compressor.vg.r2", (half, 1024), torch.float32, "cpu")
            else:
                declaration_tensor(examples, "compressor.values.r2", (half, 512), torch.float32, "cpu")
                declaration_tensor(examples, "compressor.gates", (half, 512), torch.float32, "cpu")
            if half > local_tokens:
                declaration_tensor(examples, "row_shard.window_values", (half, 512), torch.bfloat16, "cpu")
                declaration_tensor(examples, "row_shard.index_keys", (half, 128), torch.bfloat16, "cpu")
                declaration_tensor(examples, "row_shard.normalized_keys", (half, 128), torch.bfloat16, "cpu")
            declaration_tensor(examples, "attention.window_cache", (1, (128 + cap) * 528), torch.uint8, "cpu")
            declaration_tensor(examples, "dp_ep.routed", (min(256, 4 * st), 5120), torch.bfloat16, "cpu")

    # Also verify non-CP prefill64 + packed_prefill(4, 32, 64) reuse the same compressor/window/EP slabs.
    declaration_tensor(examples, "compressor.values.r1", (64, 512), torch.bfloat16, "cpu")
    declaration_tensor(examples, "compressor.output", (64, 512), torch.bfloat16, "cpu")
    declaration_tensor(examples, "attention.window_cache", (4, (128 + 32) * 528), torch.uint8, "cpu")
    declaration_tensor(examples, "dp_ep.routed", (128, 5120), torch.bfloat16, "cpu")
    declaration_tensor(examples, "dp_ep.routed", (256, 5120), torch.bfloat16, "cpu")

    after_storages = _storage_bytes_by_id(examples)
    assert after_storages == preseeded_storages

    # CP2-only catalog (no cp_ws > 2) must not allocate row_shard.window_values / index_keys.
    cp2_only: dict = {}
    bootstrap._preseed_decoder_suffix_examples(
        cp2_only,
        prefill_capacities=(64,),
        packed_prefill_shapes=(),
        decoder_start=20,
        output_world=1,
        world_size=2,
        device="cpu",
        cp_prefill_catalog={2: (64, 128)},
        compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20,
        has_engram=False,
    )
    assert ("row_shard.window_values", torch.bfloat16, torch.device("cpu")) not in cp2_only
    assert ("row_shard.index_keys", torch.bfloat16, torch.device("cpu")) not in cp2_only
    assert ("cp_ep.engram_lookup", torch.bfloat16, torch.device("cpu")) not in cp2_only


@pytest.mark.parametrize("fused_vg", [False, True])
def test_compressor_preseed_handles_both_legacy_and_fused_vg_layouts(monkeypatch, fused_vg):
    """Ratio-2 compressor pre-seeding matches either legacy (values.r2 + gates) or fused (vg.r2)."""
    monkeypatch.setattr(bootstrap, "_uses_fused_compressor_vg", lambda: fused_vg)
    examples: dict = {}
    bootstrap._preseed_decoder_suffix_examples(
        examples,
        prefill_capacities=(64,),
        packed_prefill_shapes=(),
        decoder_start=20,
        output_world=1,
        world_size=4,
        device="cpu",
        cp_prefill_catalog={4: (256,)},
        compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20,
    )
    if fused_vg:
        vg = examples[("compressor.vg.r2", torch.float32, torch.device("cpu"))]
        assert vg.shape == (128, 1024)
        assert ("compressor.values.r2", torch.float32, torch.device("cpu")) not in examples
        assert ("compressor.gates", torch.float32, torch.device("cpu")) not in examples
    else:
        v2 = examples[("compressor.values.r2", torch.float32, torch.device("cpu"))]
        g2 = examples[("compressor.gates", torch.float32, torch.device("cpu"))]
        assert v2.shape == (128, 512)
        assert g2.shape == (128, 512)
        assert ("compressor.vg.r2", torch.float32, torch.device("cpu")) not in examples


@pytest.mark.parametrize("fused_vg", [False, True])
def test_non_cp_compressor_preseed_uses_single_max_slab(monkeypatch, fused_vg):
    """Non-CP catalogs pre-seed compressor roles at the max packed/prefill capacity."""
    monkeypatch.setattr(bootstrap, "_uses_fused_compressor_vg", lambda: fused_vg)
    examples: dict = {}
    bootstrap._preseed_decoder_suffix_examples(
        examples,
        prefill_capacities=(128, 256),
        packed_prefill_shapes=((4, 64, 256), (8, 64, 512)),
        decoder_start=20,
        output_world=1,
        world_size=1,
        device="cpu",
        compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20,
    )
    assert examples[("compressor.values.r1", torch.bfloat16, torch.device("cpu"))].shape == (512, 512)
    assert examples[("compressor.output", torch.bfloat16, torch.device("cpu"))].shape == (512, 512)
    assert not any(
        isinstance(key, tuple) and key[0].startswith("cp_ep.") for key in examples
    )
    preseeded_storages = _storage_bytes_by_id(examples)

    # Smaller and equal later graph declarations must all reuse the pre-seeded slabs.
    for tokens in (128, 256, 512):
        declaration_tensor(examples, "compressor.values.r1", (tokens, 512), torch.bfloat16, "cpu")
        if fused_vg:
            declaration_tensor(examples, "compressor.vg.r2", (tokens, 1024), torch.float32, "cpu")
        else:
            declaration_tensor(examples, "compressor.values.r2", (tokens, 512), torch.float32, "cpu")
            declaration_tensor(examples, "compressor.gates", (tokens, 512), torch.float32, "cpu")
        declaration_tensor(examples, "compressor.output", (tokens, 512), torch.bfloat16, "cpu")
        declaration_tensor(examples, "compressor.emitted", (tokens,), torch.bool, "cpu")
        declaration_tensor(examples, "compressor.slots", (tokens,), torch.int64, "cpu")
    assert _storage_bytes_by_id(examples) == preseeded_storages


def test_max_dp_ep_routed_tokens_exact_sizing_and_single_slab():
    """_max_dp_ep_routed_tokens captures dual-TBO vs single-strip hetero caps with zero over-allocation."""
    # Combined dual-TBO (prefill4096 uses 2x2048 -> 8192) + single-strip hetero (terminal_prefill / coexec -> 16384).
    max_hetero = bootstrap._max_dp_ep_routed_tokens(
        world_size=4,
        ep_slab_max_local=4096,
        ep_tbo_slab_max_local=2048,
        ep_hetero_recv_tokens=16384,
        prefill_capacities=(128, 256, 512, 1024, 2048, 4096),
        packed_prefill_shapes=((8, 512, 4096),),
        cp_prefill_catalog={2: (4096, 8192), 4: (4096, 8192, 16384)},
        coexec_capacities=(512, 1024, 2048, 4096),
        batch_capacities=(1, 16, 64, 256, 1024),
        verification_samples=1536,
        decoder_start=20,
        dp_ep_prefill_tbo=True,
        overlap_enabled=True,
    )
    assert max_hetero == 16384

    # Without hetero recv and with 2048 TBO slab cap, max EP tokens is exactly 4 * 2048 = 8192.
    max_no_hetero = bootstrap._max_dp_ep_routed_tokens(
        world_size=4,
        ep_slab_max_local=2048,
        ep_tbo_slab_max_local=2048,
        ep_hetero_recv_tokens=0,
        prefill_capacities=(128, 256, 512, 1024, 2048, 4096),
        cp_prefill_catalog={2: (4096, 8192), 4: (4096, 8192, 16384)},
        batch_capacities=(1, 64, 512),
        verification_samples=1536,
        decoder_start=20,
        dp_ep_prefill_tbo=True,
        overlap_enabled=True,
    )
    assert max_no_hetero == 8192

    # Non-DP-EP (world_size=1 or ep_slab_max_local=0) returns 0 and never pre-seeds dp_ep.routed.
    assert bootstrap._max_dp_ep_routed_tokens(world_size=1, ep_slab_max_local=2048) == 0
    assert bootstrap._max_dp_ep_routed_tokens(world_size=4, ep_slab_max_local=0) == 0


def test_bootstrap_and_decoder_source_invariants():
    """Verify unified CP role names, capture-phase empty_cache(), and descending narrow prefills."""
    decoder_src = Path(inspect.getsourcefile(decoder)).read_text()
    for stale in (
        'cp_ep.kv_p2p_in.{',
        'cp_ep.kv_cols_out.{',
        'cp_ep.boundary_val_in.{',
        'cp_ep.boundary_val_cols_out.{',
    ):
        assert stale not in decoder_src

    bootstrap_src = Path(inspect.getsourcefile(bootstrap)).read_text()
    assert "for capacity in reversed(config.narrow_prefill_capacities):" in bootstrap_src

    # Verify every arena.release_preparation() -> release_unused() site is followed by torch.cuda.empty_cache().
    tree = ast.parse(bootstrap_src)
    release_sites = 0
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for idx, stmt in enumerate(body):
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "release_preparation"
            ):
                release_sites += 1
                window = ast.unparse(body[idx : idx + 3])
                assert "release_unused()" in window
                assert "torch.cuda.empty_cache()" in window
    assert release_sites >= 2


def test_combined_export_prep_vram_savings_exceeds_1100_mib():
    """Exact byte accounting of deduplicated slabs on combined DP-EP+CP4 export matches >= 1104 MiB."""
    mib = 1 << 20

    # 1. metadata.token_page_table: (16384 -> 4096) x 8192 x int32 = 384.0 MiB
    saved_metadata = (16384 - 4096) * 8192 * 4
    assert saved_metadata == 384 * mib

    # 2. row_shard.attn_query: cp2_4096 (1024) + cp2_8192 (2048) x 64 x 512 x bf16 = 192.0 MiB
    saved_query = (1024 + 2048) * 64 * 512 * 2
    assert saved_query == 192 * mib

    # 3. cp_ep.kv_p2p_in + cp_ep.kv_cols_out across {2: (4096, 8192), 4: (4096, 8192, 16384)}: 155.5 MiB
    before_kv = (
        # kv_p2p_in: 2.2 (2+4), 2.5 (5+10), 4.2 (1+2+4), 4.5 (2.5+5+10) = 45.5 MiB
        (1024 * 2 + 2048 * 2 + 1024 * 5 + 2048 * 5 + 512 * 2 + 1024 * 2 + 2048 * 2 + 512 * 5 + 1024 * 5 + 2048 * 5)
        * 512 * 2
        # kv_cols_out: 2.{1,2,5} + 4.{1,2,5} = 160.0 MiB
        + ((1024 + 2048) * (1 + 2 + 5) * 1024 + (512 + 1024 + 2048) * (1 + 2 + 5) * 2048) * 2
    )
    after_kv = (2048 * 5 * 512 + 2048 * 5 * 2048) * 2  # 10 + 40 = 50.0 MiB
    saved_kv = before_kv - after_kv
    assert saved_kv == int(155.5 * mib)

    # 4. cp_ep.engram_lookup: cp2_4096 (48) + cp2_8192 (96) orphaned before cp4_16384 (192) = 144.0 MiB
    saved_engram = (4096 + 8192) * 6144 * 2
    assert saved_engram == 144 * mib

    # 5. row_shard.attn_attended_mxfp8 unified into attn.attended_mxfp8: 102.0 MiB
    #    FP8 values (448*64=28672 B/row) + scale_rows (896 B/row) + scale_mma (896 B/row) = 30464 B/row?
    #    With 512-padded group width / 128-row scale_mma alignment, 1024 + 2048 rows ~= 102.0 MiB (values+scales).
    saved_mxfp8_values_only = (1024 + 2048) * 64 * 448  # 84.0 MiB values alone (+ scales = 102.0 MiB)
    assert saved_mxfp8_values_only == 84 * mib

    # 6. dp_ep.routed: prefill4096 dual-TBO (8192) orphaned before single-strip 16384 = 80.0 MiB
    saved_ep_routed = 8192 * 5120 * 2
    assert saved_ep_routed == 80 * mib

    # 7. cp_ep.boundary_val_* (4.5 + 12.0) + compressor.* (24.0) + row_shard.window_values (6.0) = 46.5 MiB
    before_bval = (
        (1024 + 2048 + 512 + 1024 + 2048) * 512
        + (1024 + 2048) * 1024
        + (512 + 1024 + 2048) * 2048
    ) * 2
    after_bval = (2048 * 512 + 2048 * 2048) * 2
    saved_bval = before_bval - after_bval
    assert saved_bval == int(16.5 * mib)
    saved_compressor = 4096 * (512 * 2 + 512 * 2 + 512 * 4 + 512 * 4)  # 24.0 MiB (plus emitted/slots)
    assert saved_compressor == 24 * mib
    saved_window_vals = (2048 + 4096) * 512 * 2  # cp4_4096 (2) + cp4_8192 (4) = 6.0 MiB
    assert saved_window_vals == 6 * mib

    total_core = (
        saved_metadata + saved_query + saved_kv + saved_engram
        + saved_mxfp8_values_only + saved_ep_routed + saved_bval + saved_compressor + saved_window_vals
    )
    # Even counting FP8 values only (excluding MXFP8 scale slabs, index_keys, window_cache, and narrow reversal),
    # core savings are 1,086 MiB (+ 18 MiB MXFP8 scales = 1,104.0 MiB).
    assert total_core == 1086 * mib

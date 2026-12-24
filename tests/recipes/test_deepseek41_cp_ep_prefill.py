# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for opt-in DP-EP Context-Parallel prefill (CP4-EP4 & DP2-CP2-EP4)."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41 import (
    bootstrap as ds41_bootstrap,
    config as ds41_config,
    decoder as ds41_decoder,
    engram as ds41_engram,
    recipe as ds41_recipe,
)
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from ignition.parameters import ParameterContext
from ignition.planning import Gpu
from ignition.preparation.rebuild_manifest import _preparation_value
from ignition.preparation.scratch import ScratchArena
from qualify import deepseek41_dp_ep as dp_ep_qualify


def _make_cp_params(**overrides) -> DeepSeek41Parameters:
    kwargs = dict(
        dp_ep=True,
        max_concurrency_per_rank=64,
        prefill_chunk=4096,
        dp_ep_cp_prefill=True,
    )
    kwargs.update(overrides)
    return DeepSeek41Parameters(**kwargs)


def _sm120_gpus(count: int) -> tuple[Gpu, ...]:
    return tuple(
        Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 90 << 30, (12, 0))
        for i in range(count)
    )


def test_cp_prefill_parameter_validation_capacities_manifest_and_vram(monkeypatch):
    with pytest.raises(ValueError, match="--dp-ep-cp-prefill requires --dp-ep"):
        DeepSeek41Parameters(dp_ep=False, dp_ep_cp_prefill=True)

    for bad in (1, 0, "true", None):
        with pytest.raises(TypeError, match="dp_ep_cp_prefill must be a boolean"):
            DeepSeek41Parameters(dp_ep=True, max_concurrency_per_rank=64, dp_ep_cp_prefill=bad)

    params_tbo = _make_cp_params(dp_ep_prefill_tbo=True, ep_hetero_recv_tokens=2048)
    assert params_tbo.effective_cp_prefill_group_sizes(2) == (2,)
    assert params_tbo.effective_cp_prefill_group_sizes(4) == (2, 4)
    assert params_tbo.effective_cp_prefill_group_sizes(8) == (2, 4)
    assert params_tbo.effective_cp_prefill_capacities(world_size=4) == {
        2: (4096, 8192),
        4: (4096, 8192, 16384),
    }
    assert params_tbo.effective_cp_prefill_capacities(world_size=2) == {
        2: (4096, 8192),
    }
    # Small EP slab cap clamps CP capacities so st <= ep_slab_max_local is never violated.
    assert params_tbo.effective_cp_prefill_capacities(world_size=4, ep_max_local_tokens=1024) == {
        2: (4096,),
        4: (4096, 8192),
    }
    assert params_tbo.effective_cp_prefill_capacities(world_size=4, context=8192) == {
        2: (4096, 8192),
        4: (4096, 8192),
    }

    params_no_tbo = _make_cp_params(dp_ep_prefill_tbo=False)
    assert params_no_tbo.effective_cp_prefill_capacities(world_size=4) == {
        2: (4096, 8192),
        4: (4096, 8192, 16384),
    }

    params_off = _make_cp_params(dp_ep_cp_prefill=False)
    assert params_off.effective_cp_prefill_group_sizes(4) == ()
    assert params_off.effective_cp_prefill_capacities(world_size=4) == {}

    ctx_w4 = ParameterContext(
        recipe=ds41_recipe.RECIPE,
        checkpoint=ds41_recipe.RECIPE.checkpoints[0],
        root=params_tbo,
        defaults=ds41_recipe.RECIPE.parameters,
        gpus=_sm120_gpus(4),
        world_size=4,
    )
    manifest = {k: v for k, _, v in params_tbo._active_dp_ep_parameters(ctx_w4)}
    assert manifest["dp_ep_cp_prefill"] is True
    assert manifest["dp_ep_cp_zigzag"] is True
    assert manifest["dp_ep_cp_group_sizes"] == [2, 4]
    assert manifest["ep_cp_prefill_max_tokens"] == 16384
    # Confirm every manifest value serializes cleanly through Ignition's PreparationValue encoder.
    for key in ("dp_ep_cp_prefill", "dp_ep_cp_zigzag", "dp_ep_cp_group_sizes", "ep_cp_prefill_max_tokens"):
        encoded = _preparation_value(manifest[key])
        assert encoded
    assert _preparation_value(manifest["dp_ep_cp_group_sizes"]) == {
        "list_value": {"values": [{"uint_value": 2}, {"uint_value": 4}]}
    }

    manifest_off = {k: v for k, _, v in params_off._active_dp_ep_parameters(ctx_w4)}
    for key in ("dp_ep_cp_prefill", "dp_ep_cp_zigzag", "dp_ep_cp_group_sizes", "ep_cp_prefill_max_tokens"):
        assert key not in manifest_off

    # Zero extra weight VRAM and zero extra EP slab VRAM: delta equals exact DcpAllToAll IPC bytes.
    params_tbo_off = replace(params_tbo, dp_ep_cp_prefill=False)
    base_wb = ds41_recipe.RECIPE.weights_bytes(ds41_recipe.RECIPE.checkpoints[0], 4, params_tbo_off)
    cp_wb = ds41_recipe.RECIPE.weights_bytes(ds41_recipe.RECIPE.checkpoints[0], 4, params_tbo)
    expected_ipc = ds41_config.dp_ep_cp_collective_bytes({2: (4096, 8192), 4: (4096, 8192, 16384)})
    assert expected_ipc > 0
    assert cp_wb - base_wb == expected_ipc
    assert expected_ipc < 256 << 20

    # PreparationConfig properties and fail-closed TERMINAL_PREFILL guard.
    monkeypatch.setattr(ds41_bootstrap, "_has_terminal_prefill_op", lambda: True)
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    cfg_on = PreparationConfig(parameters=params_tbo, devices=(0, 1, 2, 3))
    assert cfg_on.dp_ep_cp_prefill is True
    assert cfg_on.cp_prefill_catalog == {2: (4096, 8192), 4: (4096, 8192, 16384)}
    assert cfg_on.max_cp_prefill_tokens == 16384

    monkeypatch.setattr(ds41_bootstrap, "_has_terminal_prefill_op", lambda: False)
    with pytest.raises(ValueError, match="TERMINAL_PREFILL"):
        PreparationConfig(parameters=params_tbo, devices=(0, 1, 2, 3))


def test_cp_prefill_tuning_payload_and_qualifier_stripping(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(ds41_bootstrap, "_has_terminal_prefill_op", lambda: True)
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    (tmp_path / "config.json").write_text("{}")
    manifest = SimpleNamespace(shards=[SimpleNamespace(header_sha256="abc")])
    shard = SimpleNamespace(world_size=4)

    cfg_off = PreparationConfig(parameters=_make_cp_params(dp_ep_cp_prefill=False), devices=(0, 1, 2, 3))
    cfg_on = PreparationConfig(parameters=_make_cp_params(dp_ep_cp_prefill=True), devices=(0, 1, 2, 3))
    p_off = ds41_bootstrap._build_tuning_payload(tmp_path, manifest, shard, cfg_off)
    p_on = ds41_bootstrap._build_tuning_payload(tmp_path, manifest, shard, cfg_on)
    assert "dp_ep_cp_prefill" not in p_off
    assert p_on["dp_ep_cp_prefill"] is True

    argv = [
        "--dp-ep",
        "--max-concurrency-per-rank", "64",
        "--dp-ep-cp-prefill",
        "--no-dp-ep-cp-prefill",
    ]
    ref_argv = dp_ep_qualify.build_model_subprocess_argv(
        argv, role="reference", gpus=("0", "1", "2", "3"),
        output_path=tmp_path / "ref.pt", trace_path=tmp_path / "ref.json",
    )
    cand_argv = dp_ep_qualify.build_model_subprocess_argv(
        argv, role="candidate", gpus=("0", "1", "2", "3"),
        output_path=tmp_path / "cand.pt", trace_path=tmp_path / "cand.json",
    )
    assert "--dp-ep-cp-prefill" not in ref_argv
    assert "--no-dp-ep-cp-prefill" not in ref_argv
    assert "--dp-ep-cp-prefill" in cand_argv


@pytest.mark.parametrize("cp_size,total_tokens", [(2, 4096), (2, 8192), (4, 4096), (4, 8192), (4, 16384)])
def test_cp_zigzag_partition_causal_balance_live_counts_and_unflip_exactness(cp_size: int, total_tokens: int):
    half_tokens = total_tokens // 2
    all_rows = []
    mean_positions = []
    offsets_a = []
    offsets_b = []

    for r in range(cp_size):
        st, s0_a, s0_b = ds41_decoder._cp_shard_offsets(half_tokens, r, cp_size, zigzag=True)
        assert st == total_tokens // (2 * cp_size)
        rows_a = torch.arange(s0_a, s0_a + st, dtype=torch.int64)
        rows_b = torch.arange(half_tokens + s0_b, half_tokens + s0_b + st, dtype=torch.int64)
        local = torch.cat((rows_a, rows_b))
        all_rows.append(local)
        mean_positions.append(local.float().mean().item())
        offsets_a.append(s0_a)
        offsets_b.append(half_tokens + s0_b)

    # Exact bijective partition of [0..total_tokens).
    combined = torch.sort(torch.cat(all_rows)).values
    assert torch.equal(combined, torch.arange(total_tokens, dtype=torch.int64))
    # Exact 0% causal imbalance: every rank has identical mean token position.
    expected_mean = (total_tokens - 1) / 2.0
    for m in mean_positions:
        assert m == pytest.approx(expected_mean)

    # Partial live_counts (including 0 for idle CP2 pair) sum identically to live_counts.
    for live in (0, 1, 137, half_tokens - 7, half_tokens, half_tokens + 333, total_tokens - 1, total_tokens):
        total_live = 0
        for r in range(cp_size):
            st = total_tokens // (2 * cp_size)
            va = max(0, min(st, live - offsets_a[r]))
            vb = max(0, min(st, live - offsets_b[r]))
            total_live += va + vb
        assert total_live == live

    # Simulated column AllGather + Zig-Zag un-flip reproduces chronological KV bit-for-bit
    # for both factor=1 (512 cols) and factor=5 (2560 cols, ratio-2 source layer).
    st = total_tokens // (2 * cp_size)
    # Use a compact token count with the same rank geometry to keep CPU runtime instant.
    small_h = cp_size * 8
    small_st = 8
    for kv_cols in (512, 2560):
        factor = kv_cols // 512
        full_a = torch.arange(small_h * kv_cols, dtype=torch.int32).fmod(997).to(torch.bfloat16).view(small_h, kv_cols)
        full_b = (
            (torch.arange(small_h * kv_cols, dtype=torch.int32) + 131)
            .fmod(991)
            .to(torch.bfloat16)
            .view(small_h, kv_cols)
        )
        # Each rank packs its own [small_st, kv_cols] viewed as [small_st * factor, 512],
        # then AllGather concatenates along columns [small_st * factor, cp_size * 512].
        rank_sends_a = []
        rank_sends_b = []
        for r in range(cp_size):
            _, s0_a, s0_b = ds41_decoder._cp_shard_offsets(small_h, r, cp_size, zigzag=True)
            rank_sends_a.append(full_a[s0_a:s0_a + small_st].view(small_st * factor, 512))
            rank_sends_b.append(full_b[s0_b:s0_b + small_st].view(small_st * factor, 512))
        gathered_a = torch.cat(rank_sends_a, dim=1)
        gathered_b = torch.cat(rank_sends_b, dim=1)

        out_a = ds41_decoder._unflip_cp_gathered_columns(
            gathered_a, shard_tokens=small_st, cp_world_size=cp_size,
            half_tokens=small_h, kv_cols=kv_cols, reverse_ranks=False,
        )
        out_b = ds41_decoder._unflip_cp_gathered_columns(
            gathered_b, shard_tokens=small_st, cp_world_size=cp_size,
            half_tokens=small_h, kv_cols=kv_cols, reverse_ranks=True,
        )
        wrong_b = ds41_decoder._unflip_cp_gathered_columns(
            gathered_b, shard_tokens=small_st, cp_world_size=cp_size,
            half_tokens=small_h, kv_cols=kv_cols, reverse_ranks=False,
        )
        assert torch.equal(out_a, full_a)
        assert torch.equal(out_b, full_b)
        assert not torch.equal(wrong_b, full_b)


def test_dp_ep_replicated_attention_view_is_zero_copy():
    q_b = object()
    output = object()
    sink = torch.zeros(64, dtype=torch.float32)
    view = ds41_decoder._dp_ep_replicated_attention_view({"q_b": q_b, "output": output, "sink": sink, "qkv_a": object()})
    assert view is not None
    assert view["q_b_full"] is q_b
    assert view["output_full"] is output
    assert view["sink_full"] is sink
    assert ds41_decoder._dp_ep_replicated_attention_view({"q_b": q_b, "output": output}) is None


def test_prepared_engram_local_row_shard_indices_matches_full_engram(monkeypatch):
    tokens = 16
    half = tokens // 2
    cp_size = 4
    st = half // cp_size  # 2 rows per half -> 4 local rows per rank

    torch.manual_seed(7)
    full_lookup = torch.randn((tokens, 6144), dtype=torch.bfloat16)
    proj_w = torch.randn((6144, 8), dtype=torch.bfloat16) * 0.01  # tiny mock projection

    class _FakeLookup:
        def __init__(self, *args, **kwargs):
            self.output_tokens = args[1].shape[0]

        def functional(self, *, session):
            return self

        def __call__(self, source, live_count):
            return full_lookup[:self.output_tokens]

    class _FakeProj:
        def __init__(self, source, weight, output, **kwargs):
            self.in_rows = source.shape[0]
            self.out_rows = output.shape[0]

        def functional(self, *, session):
            return self

        def __call__(self, x):
            assert x.shape[0] == self.in_rows
            return (x @ proj_w).repeat(1, 25600 // 8)

    mix_calls = []

    def _fake_run_engram_mix(src, projected, norm_w, *, eps, plan, out, token_mask):
        mix_calls.append((tuple(src.shape), tuple(projected.shape), token_mask.clone()))
        masked = torch.where(token_mask[:, None], projected[:, :src.shape[1]], torch.zeros_like(src))
        out.copy_(src + masked)

    monkeypatch.setattr(ds41_engram, "PreparedEngramLookup", _FakeLookup)
    monkeypatch.setattr(ds41_engram, "QuantizedProjection", _FakeProj)
    monkeypatch.setattr(ds41_engram, "readiness_barrier", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr("hyperflare_recipes.components.collectives.readiness_barrier", lambda *a, **kw: None)
    monkeypatch.setattr(ds41_engram.hyperconnection, "plan", lambda *a, **kw: SimpleNamespace(request=lambda **k: None))
    monkeypatch.setattr(ds41_engram.hyperconnection, "run_engram_mix", _fake_run_engram_mix)
    monkeypatch.setattr(ds41_engram, "declare", lambda *a, **kw: None)

    tables = SimpleNamespace(
        shard=SimpleNamespace(world_size=1, rank=0),
        columns=torch.arange(6144, dtype=torch.int64),
        inputs={1: SimpleNamespace(hashes=torch.zeros((tokens, 24), dtype=torch.int64))},
        token_map=(),
        geometry=None,
        readiness_runtime=None,
    )
    pool = SimpleNamespace(config=SimpleNamespace(text={"rms_norm_eps": 1e-20}))
    weights = {"projection": proj_w, "weight": torch.ones((4, 5120), dtype=torch.bfloat16)}
    metadata = SimpleNamespace(
        token_ids=torch.tensor([10, 129280, 12, 13, 14, 15, 16, 17, 18, 129281, 20, 21, 22, 23, 24, 25], dtype=torch.int64),
        positions=torch.arange(tokens, dtype=torch.int64),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
    )
    full_src = torch.randn((tokens, 4, 5120), dtype=torch.bfloat16)

    full_scratch = ds41_engram.EngramScratch.allocate(tokens, torch.device("cpu"), world=1)
    full_eng = ds41_engram.PreparedEngram(
        1, weights, tables, full_src, torch.zeros_like(full_src), metadata, pool,
        scratch=full_scratch, session=None, name="full", workspace=None,
    )
    full_out = full_eng(full_src, metadata)

    # Now run rank 2 of CP4 with Zig-Zag row_shard_indices on a compact 2*st-row scratch.
    _, s0_a, s0_b = ds41_decoder._cp_shard_offsets(half, 2, cp_size, zigzag=True)
    idx = torch.cat((
        torch.arange(s0_a, s0_a + st, dtype=torch.int64),
        torch.arange(half + s0_b, half + s0_b + st, dtype=torch.int64),
    ))
    compact_scratch = ds41_engram.EngramScratch.allocate(2 * st, torch.device("cpu"), world=1)
    sharded_src = torch.index_select(full_src, 0, idx)
    sharded_eng = ds41_engram.PreparedEngram(
        1, weights, tables, sharded_src, torch.zeros_like(sharded_src), metadata, pool,
        scratch=compact_scratch, session=None, name="cp_rank2", workspace=None,
        row_shard_indices=idx, examples={},
    )
    assert sharded_eng.projection.in_rows == 2 * st
    sharded_out = sharded_eng(sharded_src, metadata)
    assert torch.equal(sharded_out, torch.index_select(full_out, 0, idx))


def test_prepared_decoder_boundary_dp_ep_cp_unflips_zigzag_and_validates(monkeypatch):
    recorded_halves = {}

    class _FakeMHC:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, *inc, pre_mix, pre_out):
            x = inc[0]
            return x, pre_mix, torch.zeros((x.shape[0], 4, 4)), x[:, 0, :]

    class _FakeGlobalKV:
        def __init__(self, *args, **kwargs):
            self.ratio = 1
            self.compressor = SimpleNamespace(
                project_shard=lambda norm: (norm[:, :512].contiguous(), None)
            )

        def run_half(self, vals, gates, indexer, metadata, geometry, *, half_idx, angles=None):
            recorded_halves[half_idx] = vals.clone()
            return vals

    cp_size = 4
    tokens = 16
    h = tokens // 2
    st = h // cp_size  # 2
    full_a = torch.arange(h * 512, dtype=torch.int32).fmod(251).to(torch.bfloat16).view(h, 512)
    full_b = (torch.arange(h * 512, dtype=torch.int32) + 41).fmod(241).to(torch.bfloat16).view(h, 512)

    class _FakeAllGather:
        def __init__(self, src, out, *, name, **kwargs):
            self.single = False
            self.name = name

        def functional(self, *, session):
            return self

        def __call__(self, src, *, dependencies=()):
            if self.name.endswith(".0"):
                return torch.cat(
                    [full_a[r * st:(r + 1) * st] for r in range(cp_size)], dim=1
                )
            # Half B gathers rank r's Zig-Zag slice [(G - 1 - r)*st : (G - r)*st].
            return torch.cat(
                [full_b[(cp_size - 1 - r) * st:(cp_size - r) * st] for r in range(cp_size)], dim=1
            )

    monkeypatch.setattr(ds41_decoder, "PreparedMHC", _FakeMHC)
    monkeypatch.setattr(ds41_decoder, "PreparedGlobalKV", _FakeGlobalKV)
    monkeypatch.setattr(ds41_decoder, "PreparedAllGather", _FakeAllGather)
    monkeypatch.setattr(
        "hyperflare_recipes.components.mxfp4_indexer.PreparedMXFP4Indexer",
        lambda *a, **kw: SimpleNamespace(functional=lambda **k: None, plan=None),
    )

    pool = SimpleNamespace(
        config=SimpleNamespace(text={"compress_ratios": [0] * 20 + [1], "rms_norm_eps": 1e-20, "hc_eps": 1e-6, "hc_sinkhorn_iters": 20}),
        pages={"layer20.index_page": torch.zeros((4, 128), dtype=torch.uint8)},
    )
    weights = SimpleNamespace(
        residual={"attn_norm.weight": torch.ones(5120, dtype=torch.bfloat16), "attn_pre": torch.ones(4), "attn_post": torch.ones(4), "attn_comb": torch.ones(4, 4)},
        attention={},
    )
    monkeypatch.setattr(ds41_decoder, "_mhc_weights", lambda *a, **kw: object())
    source = SimpleNamespace(
        residual=torch.zeros((2 * st, 4, 5120), dtype=torch.bfloat16),
        pre_mix=torch.zeros((2 * st, 4), dtype=torch.float32),
        attn_mix=torch.zeros((2 * st, 4), dtype=torch.float32),
        mlp_output=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
        attention_hc=SimpleNamespace(
            normalized=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
            rows=lambda n: SimpleNamespace(normalized=torch.zeros((n, 5120), dtype=torch.bfloat16)),
        ),
        ffn_hc=SimpleNamespace(
            residual=torch.zeros((2 * st, 4, 5120), dtype=torch.bfloat16),
            post=torch.zeros((2 * st, 4), dtype=torch.float32),
            comb=torch.zeros((2 * st, 4, 4), dtype=torch.float32),
        ),
        attention=SimpleNamespace(
            output=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
            index_query=torch.zeros((2 * st, 32, 128), dtype=torch.bfloat16),
            index_weights=torch.zeros((2 * st, 32), dtype=torch.bfloat16),
            selected=torch.zeros((2 * st, 512), dtype=torch.int32),
            candidates=torch.zeros((2 * st, 16), dtype=torch.int32),
            candidate_counts=torch.zeros((2 * st,), dtype=torch.int32),
        ),
    )
    meta = SimpleNamespace(
        positions=torch.arange(tokens, dtype=torch.int64),
        token_page_table=torch.zeros((tokens, 2), dtype=torch.int32),
    )
    src_indices = SimpleNamespace(
        metadata=meta,
        angles=None,
        compressed=lambda r: SimpleNamespace(lengths=torch.zeros(tokens, dtype=torch.int32), active_width=torch.zeros(1, dtype=torch.int32)),
    )
    kv_rt = SimpleNamespace(world_size=cp_size, max_batch_size=32, heads_per_rank=8, query_head_dim=64)

    # Validation guards.
    with pytest.raises(ValueError, match="positive packed suffix capacity"):
        ds41_decoder.PreparedDecoderBoundary(
            20, weights, source, None, object(), pool, None,
            carry=False, session=None, name="b", workspace=None,
            window_metadata=None, source_indices=src_indices,
            dp_ep_cp=True, cp_world_size=4, cp_rank=0, kv_runtime=kv_rt, total_tokens=tokens,
        )
    with pytest.raises(ValueError, match="P2P kv_runtime"):
        ds41_decoder.PreparedDecoderBoundary(
            20, weights, source, None, None, pool, None,
            carry=False, session=None, name="b", workspace=None,
            window_metadata=None, source_indices=src_indices,
            dp_ep_cp=True, cp_world_size=4, cp_rank=0, kv_runtime=None, total_tokens=tokens,
        )

    boundary = ds41_decoder.PreparedDecoderBoundary(
        20, weights, source, None, None, pool, None,
        carry=False, session=None, name="b", workspace=None,
        window_metadata=None, source_indices=src_indices,
        dp_ep_cp=True, cp_world_size=cp_size, cp_rank=1, cp_zigzag=True,
        kv_runtime=kv_rt, total_tokens=tokens, examples={},
    )
    inc = (torch.zeros((st, 4, 5120), dtype=torch.bfloat16), torch.zeros((st, 4, 5120), dtype=torch.bfloat16))
    pre = (torch.zeros((st, 4), dtype=torch.float32), torch.zeros((st, 4), dtype=torch.float32))
    assert boundary(inc, pre, meta, src_indices) == (None, None, None)
    assert torch.equal(recorded_halves[0], full_a)
    assert torch.equal(recorded_halves[1], full_b)


@pytest.mark.parametrize("use_tbo", [False, True])
def test_prepared_layer_dp_ep_cp_runs_kv_gather_zigzag_and_ep_ffn(monkeypatch, use_tbo: bool):
    cp_size = 4
    tokens = 16
    h = tokens // 2
    st = h // cp_size  # 2
    cp_rank = 1
    events = []

    full_a = torch.arange(h * 512, dtype=torch.int32).fmod(199).to(torch.bfloat16).view(h, 512)
    full_b = (torch.arange(h * 512, dtype=torch.int32) + 73).fmod(197).to(torch.bfloat16).view(h, 512)

    class _FakeAllGather:
        def __init__(self, src, out, *, name, **kwargs):
            self.single = False
            self.name = name

        def functional(self, *, session):
            return self

        def __call__(self, src, *, dependencies=()):
            events.append(("kv_gather", self.name.rsplit(".", 1)[-1], len(dependencies)))
            if self.name.endswith(".0"):
                return torch.cat([full_a[r * st:(r + 1) * st] for r in range(cp_size)], dim=1)
            return torch.cat([full_b[(cp_size - 1 - r) * st:(cp_size - r) * st] for r in range(cp_size)], dim=1)

    class _FakeMHC:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, *inc, pre_mix, pre_out):
            x = inc[0] if len(inc) == 1 else inc[1]
            return x, pre_mix, torch.zeros((x.shape[0], 4, 4)), torch.ones((x.shape[0], 5120), dtype=torch.bfloat16)

    class _FakeAttention:
        def __init__(self, *args, **kwargs):
            self.mode = "prefill"
            self.kv_pack_cols = 512
            self.global_kv = None
            assert kwargs["shard_tokens"] == st
            assert kwargs["total_tokens"] == tokens
            assert kwargs["replicated_weights"]["q_b_full"] is not None

        def run_shard_qkv_q(self, norm_sh, *, indices, shard_rows, **kw):
            return torch.zeros((st, 64, 512), dtype=torch.bfloat16), torch.zeros((st, 512), dtype=torch.bfloat16), None

        def init_window_cache(self, metadata, device):
            return torch.zeros((1, 8), dtype=torch.uint8)

        def run_shard_mla_wo(self, q, wv_full, metadata, selection, *, half_idx, **kw):
            events.append(("mla_wo", half_idx, torch.equal(wv_full, full_a if half_idx == 0 else full_b)))
            return torch.zeros((st, 5120), dtype=torch.bfloat16)

        def commit(self, lengths, records, metadata):
            events.append(("attn_commit",))

    class _FakeRouterProj:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session):
            return self

        def __call__(self, norm):
            return torch.zeros((norm.shape[0], 8), dtype=torch.float32)

    class _FakeRouter:
        def __init__(self, *args, **kwargs):
            self.plan = None

        def functional(self, *, session):
            return self

        def __call__(self, logits, *, image_mask=None, num_valid_tokens=None):
            events.append(("router", int(num_valid_tokens.item()) if num_valid_tokens is not None else -1))
            return SimpleNamespace(
                ids=torch.zeros((logits.shape[0], 6), dtype=torch.int32),
                weights=torch.ones((logits.shape[0], 6), dtype=torch.float32),
            )

    class _FakeEpA2A:
        def __init__(self, runtime, **kw):
            self.tag = runtime.tag
            self.world_size = 4
            self.max_local_tokens = kw["max_local_tokens"]
            self.max_ep_tokens = 4 * self.max_local_tokens
            self.uses_prequantized_scales = kw["dispatch_codec"] in ("mxfp8", "mxfp4")
            self.ep_values = torch.zeros((self.max_ep_tokens, 5120), dtype=torch.float8_e4m3fn)
            self.ep_scales = torch.full((self.max_ep_tokens, 5120 // 32), 127, dtype=torch.uint8)
            self.ep_topk_ids = torch.zeros((self.max_ep_tokens, 6), dtype=torch.int32)
            self.ep_topk_weights = torch.zeros((self.max_ep_tokens, 6), dtype=torch.float32)
            self.ep_valid_tokens = torch.tensor([4], dtype=torch.int32)

        def start_dispatch(self, norm, ids, weights, *, live_local=None, dependencies=()):
            events.append(("ep_start", self.tag, int(live_local.item())))
            return (self.tag, norm)

        def finish_dispatch(self, pending, *, dependencies=()):
            events.append(("ep_finish", self.tag))
            return self.ep_values, self.ep_scales, self.ep_topk_ids, self.ep_topk_weights

        def combine(self, ep_out, *, addend=None, live_local=None):
            events.append(("ep_combine", self.tag, int(live_local.item())))
            return addend.clone()

    class _FakeExperts:
        def __init__(self, *args, **kwargs):
            self.out_shape = tuple(args[4].shape)

        def functional(self, *, session):
            return self

        def __call__(self, vals, ids, weights, *, a_scales=None, live_tokens=None):
            events.append(("experts",))
            return torch.zeros(self.out_shape, dtype=torch.bfloat16)

    class _FakeShared:
        def __init__(self, *args, **kwargs):
            self.accepts_live_tokens = True

        def functional(self, *, session):
            return self

        def __call__(self, norm, *, live_tokens=None):
            events.append(("shared", int(live_tokens.item()) if live_tokens is not None else -1))
            return torch.zeros_like(norm)

    class _FakePost:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, mlp, res, post, comb):
            return res

    monkeypatch.setattr(ds41_decoder, "PreparedAllGather", _FakeAllGather)
    monkeypatch.setattr(ds41_decoder, "PreparedMHC", _FakeMHC)
    monkeypatch.setattr(ds41_decoder, "PreparedAttention", _FakeAttention)
    monkeypatch.setattr(ds41_decoder, "UnquantizedProjection", _FakeRouterProj)
    monkeypatch.setattr(ds41_decoder, "PreparedRouter", _FakeRouter)
    monkeypatch.setattr(ds41_decoder, "PreparedEpAllToAll", _FakeEpA2A)
    monkeypatch.setattr(ds41_decoder, "PreparedRoutedExperts", _FakeExperts)
    monkeypatch.setattr(ds41_decoder, "PreparedMLP", _FakeShared)
    monkeypatch.setattr(ds41_decoder, "PreparedMHCPost", _FakePost)
    monkeypatch.setattr(ds41_decoder, "_mhc_weights", lambda *a, **kw: object())
    monkeypatch.setattr(ds41_decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr("b12x.norm.mhc.compile_readonly_fn_sinkhorn", lambda *a, **kw: None)
    monkeypatch.setattr("b12x.norm.mhc.supports_split_lagged", lambda *a, **kw: False)

    layer_weights = SimpleNamespace(
        engram=None,
        attention={"q_b": object(), "output": object(), "sink": torch.zeros(64, dtype=torch.float32)},
        residual={"attn_norm.weight": torch.ones(5120, dtype=torch.bfloat16)},
        experts=SimpleNamespace(
            router=torch.zeros((8, 5120)),
            correction=None,
            vision_correction=None,
            experts=SimpleNamespace(num_experts=96),
            shared=object(),
        ),
    )
    pool = SimpleNamespace(config=SimpleNamespace(text={
        "rms_norm_eps": 1e-20, "hc_eps": 1e-6, "hc_sinkhorn_iters": 20,
        "scoring_func": "sigmoid", "norm_topk_prob": True, "routed_scaling_factor": 1.0,
        "swiglu_limit": None,
    }))
    scratch = SimpleNamespace(
        residual=torch.zeros((2 * st, 4, 5120), dtype=torch.bfloat16),
        engram_residual=torch.zeros((2 * st, 4, 5120), dtype=torch.bfloat16),
        pre_mix=torch.zeros((2 * st, 4), dtype=torch.float32),
        attn_mix=torch.zeros((2 * st, 4), dtype=torch.float32),
        attention_hc=SimpleNamespace(
            normalized=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
            residual=torch.zeros((2 * st, 4, 5120), dtype=torch.bfloat16),
            post=torch.zeros((2 * st, 4), dtype=torch.float32),
            comb=torch.zeros((2 * st, 4, 4), dtype=torch.float32),
            rows=lambda n: SimpleNamespace(normalized=torch.zeros((n, 5120), dtype=torch.bfloat16)),
        ),
        ffn_hc=SimpleNamespace(
            normalized=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
            rows=lambda n: SimpleNamespace(
                normalized=torch.zeros((n, 5120), dtype=torch.bfloat16),
                residual=torch.zeros((n, 4, 5120), dtype=torch.bfloat16),
                post=torch.zeros((n, 4), dtype=torch.float32),
                comb=torch.zeros((n, 4, 4), dtype=torch.float32),
            ),
        ),
        attention=SimpleNamespace(
            output=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
            window_values=torch.zeros((2 * st, 512), dtype=torch.bfloat16),
        ),
        router_logits=torch.zeros((2 * st, 8), dtype=torch.float32),
        router=SimpleNamespace(rows=lambda n: SimpleNamespace(ids=torch.zeros((n, 6), dtype=torch.int32))),
        shared=SimpleNamespace(rows=lambda n: SimpleNamespace(gate_up=None, intermediate=None, output=None)),
        mlp_output=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
        engram=None,
    )
    # live_counts = 13: for cp_rank=1 (CP4 Zig-Zag):
    #   half_a slice is [2..4) -> valid_a = 2
    #   half_b slice is [8 + 4 .. 8 + 6) = [12..14) -> valid_b = clamp(13 - 12, 0, 2) = 1
    metadata = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        positions=torch.arange(tokens, dtype=torch.int64),
        lengths=torch.tensor([13], dtype=torch.int32),
        live_counts=torch.tensor([13, 1], dtype=torch.int32),
    )
    ep_rt0 = SimpleNamespace(max_local_tokens=2048, tag="ch0")
    ep_rt1 = SimpleNamespace(max_local_tokens=2048, tag="ch1") if use_tbo else None
    kv_rt = SimpleNamespace(world_size=cp_size, max_batch_size=32, heads_per_rank=8, query_head_dim=64)
    arena = ScratchArena("cpu", overlap=True)

    layer = ds41_decoder.PreparedLayer(
        0, layer_weights, None, scratch, metadata, pool, None,
        shard=SimpleNamespace(rank=1, world_size=4), mode="prefill",
        runtime=None, coordinator=None, session=None, name="cp4_prefill16.layer0",
        workspace=arena, carry=False, defer_post=True,
        dp_ep=True, ep_runtime=ep_rt0, ep_runtime_alt=ep_rt1,
        dp_ep_prefill_tbo=use_tbo, encoder_only=True,
        kv_runtime=kv_rt, dp_ep_cp=True, cp_world_size=cp_size, cp_rank=cp_rank,
        cp_zigzag=True, total_tokens=tokens, examples={},
    )
    assert layer.dp_ep_cp is True
    assert (layer.ep_a2a_alt is not None) is use_tbo

    inc = (torch.zeros((st, 4, 5120), dtype=torch.bfloat16), torch.zeros((st, 4, 5120), dtype=torch.bfloat16))
    pre = (torch.zeros((st, 4), dtype=torch.float32), torch.zeros((st, 4), dtype=torch.float32))
    out_inc, out_mix, _, _ = layer(inc, pre, metadata, None, ((None, None), None, None))
    assert len(out_inc) == 8  # defer_post=True carries both halves cleanly
    assert len(out_mix) == 2
    assert ("mla_wo", 0, True) in events
    assert ("mla_wo", 1, True) in events
    assert ("kv_gather", "0", 0) in events
    assert ("kv_gather", "1", 1) in events
    assert ("router", 2) in events
    assert ("router", 1) in events
    if use_tbo:
        assert ("ep_start", "ch0", 2) in events
        assert ("ep_start", "ch1", 1) in events
        # Dual-channel TBO starts ch1 dispatch BEFORE experts(ch0) finishes combine(ch0).
        assert events.index(("ep_start", "ch1", 1)) < events.index(("ep_combine", "ch0", 2))
    else:
        assert ("ep_start", "ch0", 2) in events
        assert ("ep_start", "ch0", 1) in events

    # Idle pair check (live_counts = 0): valid_a = 0 and valid_b = 0 on every rank, zero error.
    events.clear()
    idle_meta = SimpleNamespace(
        token_ids=metadata.token_ids,
        positions=metadata.positions,
        lengths=torch.tensor([0], dtype=torch.int32),
        live_counts=torch.tensor([0, 0], dtype=torch.int32),
    )
    layer(inc, pre, idle_meta, None, ((None, None), None, None))
    assert ("router", 0) in events
    assert ("ep_start", "ch0", 0) in events


def test_prepared_layer_dp_ep_cp2_mla_wo_source_layer_2560_cols_unflips_zigzag(monkeypatch):
    cp_size = 2
    tokens = 16
    h = tokens // 2  # 8
    st = h // cp_size  # 4
    kv_cols = 2560
    factor = kv_cols // 512  # 5
    seen = {}

    full_a = torch.arange(h * kv_cols, dtype=torch.int32).fmod(239).to(torch.bfloat16).view(h, kv_cols)
    full_b = (torch.arange(h * kv_cols, dtype=torch.int32) + 59).fmod(233).to(torch.bfloat16).view(h, kv_cols)

    class _FakeAllGather:
        def __init__(self, src, out, *, name, **kwargs):
            assert src.shape == (st * factor, 512)
            assert out.shape == (st * factor, 512 * cp_size)
            self.single = False
            self.name = name

        def functional(self, *, session):
            return self

        def __call__(self, src, *, dependencies=()):
            if self.name.endswith(".0"):
                return torch.cat(
                    [full_a[r * st:(r + 1) * st].view(st * factor, 512) for r in range(cp_size)], dim=1
                )
            return torch.cat(
                [full_b[(cp_size - 1 - r) * st:(cp_size - r) * st].view(st * factor, 512) for r in range(cp_size)],
                dim=1,
            )

    class _FakeMHC:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, *inc, pre_mix, pre_out):
            x = inc[0] if len(inc) == 1 else inc[1]
            return x, pre_mix, torch.zeros((x.shape[0], 4, 4)), torch.ones((x.shape[0], 5120), dtype=torch.bfloat16)

    class _FakeAttention:
        def __init__(self, *args, **kwargs):
            assert kwargs["pipelined_mode"] == "mla_wo"
            self.mode = "prefill"
            self.kv_pack_cols = kv_cols
            self.global_kv = SimpleNamespace(
                compressor=SimpleNamespace(init_pending=lambda m, d: {"pending": True})
            )

        def run_shard_mla_wo_local(self, norm_sh, *, indices, shard_rows, **kw):
            return (
                torch.zeros((st, 64, 512), dtype=torch.bfloat16),
                torch.zeros((st, kv_cols), dtype=torch.bfloat16),
                torch.zeros((st, 32, 128), dtype=torch.bfloat16),
                torch.zeros((st, 32), dtype=torch.bfloat16),
                None,
            )

        def init_window_cache(self, metadata, device):
            return torch.zeros((1, 8), dtype=torch.uint8)

        def run_shard_mla_wo_source(self, q, kv_full, iq, iw, metadata, selection, *, half_idx, **kw):
            seen[half_idx] = torch.equal(kv_full, full_a if half_idx == 0 else full_b)
            return torch.zeros((st, 5120), dtype=torch.bfloat16), torch.full((st, 512), half_idx, dtype=torch.int32)

        def commit(self, lengths, records, metadata):
            seen["commit"] = True

    class _FakeRouterProj:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session):
            return self

        def __call__(self, norm):
            return torch.zeros((norm.shape[0], 8), dtype=torch.float32)

    class _FakeRouter:
        def __init__(self, *args, **kwargs):
            self.plan = None

        def functional(self, *, session):
            return self

        def __call__(self, logits, *, image_mask=None, num_valid_tokens=None):
            return SimpleNamespace(
                ids=torch.zeros((logits.shape[0], 6), dtype=torch.int32),
                weights=torch.ones((logits.shape[0], 6), dtype=torch.float32),
            )

    class _FakeEpA2A:
        def __init__(self, runtime, **kw):
            self.world_size = 4
            self.max_local_tokens = kw["max_local_tokens"]
            self.max_ep_tokens = 4 * self.max_local_tokens
            self.uses_prequantized_scales = kw["dispatch_codec"] in ("mxfp8", "mxfp4")
            self.ep_values = torch.zeros((self.max_ep_tokens, 5120), dtype=torch.float8_e4m3fn)
            self.ep_scales = torch.full((self.max_ep_tokens, 5120 // 32), 127, dtype=torch.uint8)
            self.ep_topk_ids = torch.zeros((self.max_ep_tokens, 6), dtype=torch.int32)
            self.ep_topk_weights = torch.zeros((self.max_ep_tokens, 6), dtype=torch.float32)
            self.ep_valid_tokens = torch.tensor([8], dtype=torch.int32)

        def start_dispatch(self, norm, ids, weights, *, live_local=None, dependencies=()):
            return norm

        def finish_dispatch(self, pending, *, dependencies=()):
            return self.ep_values, self.ep_scales, self.ep_topk_ids, self.ep_topk_weights

        def combine(self, ep_out, *, addend=None, live_local=None):
            return addend.clone()

    class _FakeExperts:
        def __init__(self, *args, **kwargs):
            self.out_shape = tuple(args[4].shape)

        def functional(self, *, session):
            return self

        def __call__(self, vals, ids, weights, *, a_scales=None, live_tokens=None):
            return torch.zeros(self.out_shape, dtype=torch.bfloat16)

    class _FakeShared:
        def __init__(self, *args, **kwargs):
            self.accepts_live_tokens = True

        def functional(self, *, session):
            return self

        def __call__(self, norm, *, live_tokens=None):
            return torch.zeros_like(norm)

    class _FakePost:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, mlp, res, post, comb):
            return res

    monkeypatch.setattr(ds41_decoder, "PreparedAllGather", _FakeAllGather)
    monkeypatch.setattr(ds41_decoder, "PreparedMHC", _FakeMHC)
    monkeypatch.setattr(ds41_decoder, "PreparedAttention", _FakeAttention)
    monkeypatch.setattr(ds41_decoder, "UnquantizedProjection", _FakeRouterProj)
    monkeypatch.setattr(ds41_decoder, "PreparedRouter", _FakeRouter)
    monkeypatch.setattr(ds41_decoder, "PreparedEpAllToAll", _FakeEpA2A)
    monkeypatch.setattr(ds41_decoder, "PreparedRoutedExperts", _FakeExperts)
    monkeypatch.setattr(ds41_decoder, "PreparedMLP", _FakeShared)
    monkeypatch.setattr(ds41_decoder, "PreparedMHCPost", _FakePost)
    monkeypatch.setattr(ds41_decoder, "_mhc_weights", lambda *a, **kw: object())
    monkeypatch.setattr(ds41_decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr("b12x.norm.mhc.compile_readonly_fn_sinkhorn", lambda *a, **kw: None)
    monkeypatch.setattr("b12x.norm.mhc.supports_split_lagged", lambda *a, **kw: False)

    layer_weights = SimpleNamespace(
        engram=None,
        attention={
            "q_b": object(), "output": object(), "sink": torch.zeros(64, dtype=torch.float32),
            "compressor": object(), "index_q": object(),
        },
        residual={"attn_norm.weight": torch.ones(5120, dtype=torch.bfloat16)},
        experts=SimpleNamespace(
            router=torch.zeros((8, 5120)), correction=None, vision_correction=None,
            experts=SimpleNamespace(num_experts=96), shared=object(),
        ),
    )
    pool = SimpleNamespace(config=SimpleNamespace(text={
        "rms_norm_eps": 1e-20, "hc_eps": 1e-6, "hc_sinkhorn_iters": 20,
        "scoring_func": "sigmoid", "norm_topk_prob": True, "routed_scaling_factor": 1.0,
        "swiglu_limit": None,
    }))
    scratch = SimpleNamespace(
        residual=torch.zeros((2 * st, 4, 5120), dtype=torch.bfloat16),
        engram_residual=torch.zeros((2 * st, 4, 5120), dtype=torch.bfloat16),
        pre_mix=torch.zeros((2 * st, 4), dtype=torch.float32),
        attn_mix=torch.zeros((2 * st, 4), dtype=torch.float32),
        attention_hc=SimpleNamespace(
            normalized=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
            residual=torch.zeros((2 * st, 4, 5120), dtype=torch.bfloat16),
            post=torch.zeros((2 * st, 4), dtype=torch.float32),
            comb=torch.zeros((2 * st, 4, 4), dtype=torch.float32),
            rows=lambda n: SimpleNamespace(normalized=torch.zeros((n, 5120), dtype=torch.bfloat16)),
        ),
        ffn_hc=SimpleNamespace(
            normalized=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
            rows=lambda n: SimpleNamespace(
                normalized=torch.zeros((n, 5120), dtype=torch.bfloat16),
                residual=torch.zeros((n, 4, 5120), dtype=torch.bfloat16),
                post=torch.zeros((n, 4), dtype=torch.float32),
                comb=torch.zeros((n, 4, 4), dtype=torch.float32),
            ),
        ),
        attention=SimpleNamespace(
            output=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
            window_values=torch.zeros((2 * st, 512), dtype=torch.bfloat16),
        ),
        router_logits=torch.zeros((2 * st, 8), dtype=torch.float32),
        router=SimpleNamespace(rows=lambda n: SimpleNamespace(ids=torch.zeros((n, 6), dtype=torch.int32))),
        shared=SimpleNamespace(rows=lambda n: SimpleNamespace(gate_up=None, intermediate=None, output=None)),
        mlp_output=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
        engram=None,
    )
    metadata = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        positions=torch.arange(tokens, dtype=torch.int64),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
    )
    ep_rt = SimpleNamespace(max_local_tokens=2048)
    kv_rt = SimpleNamespace(world_size=2, max_batch_size=5 * st, heads_per_rank=8, query_head_dim=64)

    # DP2-CP2-EP4: global rank 3 is cp_rank 1 in subgroup (2, 3), sharing 4-rank EP4 MoE.
    layer = ds41_decoder.PreparedLayer(
        2, layer_weights, None, scratch, metadata, pool, None,
        shard=SimpleNamespace(rank=3, world_size=4), mode="prefill",
        runtime=None, coordinator=None, session=None, name="cp2_prefill16.layer2",
        workspace=ScratchArena("cpu", overlap=True), carry=False, defer_post=False,
        dp_ep=True, ep_runtime=ep_rt, encoder_only=True,
        kv_runtime=kv_rt, dp_ep_cp=True, cp_world_size=2, cp_rank=1,
        cp_zigzag=True, total_tokens=tokens, examples={},
    )
    inc = (torch.zeros((st, 4, 5120), dtype=torch.bfloat16), torch.zeros((st, 4, 5120), dtype=torch.bfloat16))
    pre = (torch.zeros((st, 4), dtype=torch.float32), torch.zeros((st, 4), dtype=torch.float32))
    out_inc, _, _, out_sel = layer(inc, pre, metadata, None, ((None, None), None, None))
    assert len(out_inc) == 2
    assert seen == {0: True, 1: True, "commit": True}
    assert isinstance(out_sel[0], tuple) and len(out_sel[0]) == 2
    assert torch.equal(out_sel[0][0], torch.zeros((st, 512), dtype=torch.int32))
    assert torch.equal(out_sel[0][1], torch.ones((st, 512), dtype=torch.int32))


def test_prepared_decoder_dp_ep_cp_wiring_validation_and_execution(monkeypatch):
    layer_init_kwargs = []
    boundary_init_kwargs = []
    exec_order = []
    seen_embed_tokens = []

    class _FakeTableRequests:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, metadata):
            return torch.zeros((1, 3), dtype=torch.int64)

        def commit(self, lengths, raw_history, metadata):
            exec_order.append("table_commit")

    class _FakeEmbedding:
        def __init__(self, weight, tokens, out, **kwargs):
            self.prepared_rows = out.shape[0]

        def functional(self, **kwargs):
            return self

        def __call__(self, *, token_ids, num_rows):
            seen_embed_tokens.append((token_ids.clone(), int(num_rows.item())))
            exec_order.append("embedding")
            return torch.zeros((token_ids.numel(), 16), dtype=torch.bfloat16)

    class _FakeIndices:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, metadata):
            return SimpleNamespace(angles={}, ratios={})

    class _FakeLayer:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.has_image_mask = False
            self.boundary = None
            self.engram = None
            self.row_shard_dma = False
            self.row_shard_roce = False
            self.dp_ep_cp = kwargs["dp_ep_cp"]
            layer_init_kwargs.append((index, dict(kwargs)))

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
            exec_order.append(f"cp_layer_{self.index}")
            assert len(incoming) == 2
            return incoming, pre_mix, None, selection

    class _FakeBoundary:
        def __init__(self, *args, **kwargs):
            boundary_init_kwargs.append(dict(kwargs))

        def __call__(self, incoming, pre_mix, metadata, indices):
            exec_order.append("encoder_boundary")

    monkeypatch.setattr(ds41_decoder, "PreparedTableRequests", _FakeTableRequests)
    monkeypatch.setattr(ds41_decoder, "PreparedEmbedding", _FakeEmbedding)
    monkeypatch.setattr(ds41_decoder, "Rotary", lambda *a, **kw: object())
    monkeypatch.setattr(ds41_decoder, "AttentionIndices", _FakeIndices)
    monkeypatch.setattr(ds41_decoder, "PreparedLayer", _FakeLayer)
    monkeypatch.setattr(ds41_decoder, "PreparedDecoderBoundary", _FakeBoundary)
    monkeypatch.setattr(ds41_decoder, "_link_fused_mhc_layers", lambda layers: None)
    monkeypatch.setattr(ds41_decoder, "register_finalizer", lambda *a, **kw: None)

    total_tokens = 16384
    cp_size = 4
    local_tokens = total_tokens // cp_size  # 4096 (fits inside prefill_storage!)
    weights = SimpleNamespace(
        shard=SimpleNamespace(rank=2, world_size=4),
        config=SimpleNamespace(decoder_start=2, sources=(), draft=None, text={"compress_ratios": [0, 0, 1, 1]}),
        embedding=torch.zeros((32, 16), dtype=torch.bfloat16),
        layers=[SimpleNamespace(engram=None, attention={}, experts=SimpleNamespace(experts=None)) for _ in range(4)],
        draft=None,
        replicated_attention=None,
        steering=None,
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros((local_tokens, 16), dtype=torch.bfloat16),
        residual=torch.zeros((local_tokens, 4, 16), dtype=torch.bfloat16),
        attention=SimpleNamespace(output=torch.zeros((local_tokens, 16), dtype=torch.bfloat16)),
        local_logits=torch.zeros((1, 32), dtype=torch.float32),
        logits=torch.zeros((1, 32), dtype=torch.float32),
        router=SimpleNamespace(ids=torch.zeros((local_tokens, 6), dtype=torch.int32)),
    )
    metadata = SimpleNamespace(
        starts=torch.zeros(1, dtype=torch.int64),
        lengths=torch.tensor([total_tokens], dtype=torch.int32),
        positions=torch.arange(total_tokens, dtype=torch.int64),
        token_ids=torch.arange(total_tokens, dtype=torch.int64),
        live_counts=torch.tensor([total_tokens, 1], dtype=torch.int32),
        max_query_tokens=total_tokens,
    )
    ep_rt = SimpleNamespace(max_local_tokens=2048)
    kv_rt = SimpleNamespace(world_size=4, max_batch_size=10240, heads_per_rank=8, query_head_dim=64)

    # Validation guards.
    with pytest.raises(ValueError, match="dp_ep=True"):
        ds41_decoder.PreparedDecoder(
            weights, None, scratch, metadata, None, mode="prefill", runtime=None,
            vocabulary_runtime=None, coordinator=None, session=None, name="bad", workspace=None,
            encoder_only=True, dp_ep=False, ep_runtime=ep_rt, kv_runtime=kv_rt, cp_world_size=4, cp_rank=2,
        )
    with pytest.raises(ValueError, match="coexec_ep_tail"):
        ds41_decoder.PreparedDecoder(
            weights, None, scratch, metadata, None, mode="prefill", runtime=None,
            vocabulary_runtime=None, coordinator=None, session=None, name="bad", workspace=None,
            encoder_only=True, dp_ep=True, ep_runtime=ep_rt, ep_hetero_recv_tokens=2048,
            coexec_ep_tail=True, kv_runtime=kv_rt, cp_world_size=4, cp_rank=2,
        )
    with pytest.raises(ValueError, match="P2P kv_runtime"):
        ds41_decoder.PreparedDecoder(
            weights, None, scratch, metadata, None, mode="prefill", runtime=None,
            vocabulary_runtime=None, coordinator=None, session=None, name="bad", workspace=None,
            encoder_only=True, dp_ep=True, ep_runtime=ep_rt, kv_runtime=None, cp_world_size=4, cp_rank=2,
        )
    with pytest.raises(ValueError, match="exceed ep_runtime max_local_tokens"):
        ds41_decoder.PreparedDecoder(
            weights, None, scratch, metadata, None, mode="prefill", runtime=None,
            vocabulary_runtime=None, coordinator=None, session=None, name="bad", workspace=None,
            encoder_only=True, dp_ep=True, ep_runtime=SimpleNamespace(max_local_tokens=1024),
            kv_runtime=kv_rt, cp_world_size=4, cp_rank=2,
        )

    with pytest.raises(ValueError, match="text-only"):
        ds41_decoder.PreparedDecoder(
            weights, None, scratch, metadata, None, mode="prefill", runtime=None,
            vocabulary_runtime=None, coordinator=None, session=None, name="cp4_vision", workspace=None,
            encoder_only=True, vision=object(), dp_ep=True, ep_runtime=ep_rt,
            kv_runtime=kv_rt, cp_world_size=4, cp_rank=2, cp_zigzag=True,
        )

    dec = ds41_decoder.PreparedDecoder(
        weights, None, scratch, metadata, None, mode="prefill", runtime=None,
        vocabulary_runtime=None, coordinator=None, session=None, name="cp4_prefill16384", workspace=None,
        encoder_only=True, vision=None, dp_ep=True, ep_runtime=ep_rt,
        kv_runtime=kv_rt, cp_world_size=4, cp_rank=2, cp_zigzag=True,
    )
    assert dec.dp_ep_cp is True
    assert dec.vision is None
    assert dec.embedding.prepared_rows == local_tokens
    assert [idx for idx, _ in layer_init_kwargs] == [0, 1]
    for _, kw in layer_init_kwargs:
        assert kw["dp_ep_cp"] is True
        assert kw["cp_world_size"] == 4
        assert kw["cp_rank"] == 2
        assert kw["cp_zigzag"] is True
        assert kw["kv_runtime"] is kv_rt
        assert kw["total_tokens"] == total_tokens
    assert len(boundary_init_kwargs) == 1
    assert boundary_init_kwargs[0]["dp_ep_cp"] is True
    assert boundary_init_kwargs[0]["cp_world_size"] == 4
    assert boundary_init_kwargs[0]["cp_rank"] == 2
    assert boundary_init_kwargs[0]["kv_runtime"] is kv_rt
    assert boundary_init_kwargs[0]["total_tokens"] == total_tokens

    res = dec(metadata)
    assert res[:3] == (None, None, None)
    assert exec_order == ["embedding", "cp_layer_0", "cp_layer_1", "encoder_boundary", "table_commit"]
    # Rank 2 in CP4 Zig-Zag owns [4096..6144) in half_a and [8192+2048 .. 8192+4096) in half_b.
    toks, nrows = seen_embed_tokens[0]
    assert nrows == local_tokens
    expected_toks = torch.cat((
        torch.arange(4096, 6144, dtype=torch.int64),
        torch.arange(10240, 12288, dtype=torch.int64),
    ))
    assert torch.equal(toks, expected_toks)


def test_cp_kv_gather_runtimes_allocates_full_world_and_subgroups(monkeypatch):
    import torch.distributed as dist

    registered_groups = []
    created_groups = []
    for_group_calls = []
    gather_calls = []

    def _fake_new_group(*, ranks, backend):
        g = SimpleNamespace(ranks=tuple(ranks), backend=backend)
        created_groups.append(tuple(ranks))
        return g

    class _FakePeerStorage:
        def for_group(self, g):
            for_group_calls.append(g.ranks)
            return SimpleNamespace(scoped_ranks=g.ranks)

    class _FakeCoordinator:
        spans_hosts = False

        def register_group(self, ranks, subgroup):
            registered_groups.append((ranks, subgroup.ranks))

    monkeypatch.setattr(dist, "new_group", _fake_new_group)
    monkeypatch.setattr(dist, "get_backend", lambda g: "gloo")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(multi_processor_count=128))
    monkeypatch.setattr(
        ds41_bootstrap,
        "create_all_gather_runtime",
        lambda grp, dev, *, max_rows, columns, ipc: (
            gather_calls.append((getattr(grp, "ranks", "full"), max_rows, columns, getattr(ipc, "scoped_ranks", "full")))
            or SimpleNamespace(max_rows=max_rows, columns=columns)
        ),
    )

    monkeypatch.setattr(ds41_bootstrap, "_has_terminal_prefill_op", lambda: True)
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    cfg = PreparationConfig(parameters=_make_cp_params(), devices=(0, 1, 2, 3))
    peer_storage = _FakePeerStorage()
    core_storage = SimpleNamespace(peer_storage=peer_storage)
    full_group = object()

    runtimes = ds41_bootstrap._cp_kv_gather_runtimes(
        cfg, full_group, torch.device("cpu"),
        coordinator=_FakeCoordinator(),
        core_storage=core_storage,
        cp_prefill_catalog={2: (4096, 8192), 4: (4096, 8192, 16384)},
        rank=3,
    )
    assert set(runtimes) == {2, 4}
    # Subgroup CP2 creates BOTH contiguous pairs [0,1] and [2,3] in global order,
    # registers both on coordinator, assigns rank 3 -> pair (2,3) with cp_rank=1, and scopes IPC.
    assert created_groups == [(0, 1), (2, 3)]
    assert registered_groups == [((0, 1), (0, 1)), ((2, 3), (2, 3))]
    assert for_group_calls == [(2, 3)]
    assert runtimes[2][1] == 1
    assert runtimes[4][1] == 3
    assert gather_calls == [
        ((2, 3), 5 * 2048, 512 * 2, (2, 3)),
        ("full", 5 * 2048, 512 * 4, "full"),
    ]


@pytest.mark.parametrize("pipelined_attn", ["qkv", "mla_wo"])
def test_prepared_layer_dp_ep_cp_overlaps_kv_gather_and_dual_channel_tbo_async_combine(
    monkeypatch, pipelined_attn: str
):
    cp_size = 4
    tokens = 16
    h = tokens // 2
    st = h // cp_size  # 2
    cp_rank = 1
    kv_cols = 2560 if pipelined_attn == "mla_wo" else 512
    factor = kv_cols // 512
    events = []
    dep_checks = {}

    full_a = torch.arange(h * kv_cols, dtype=torch.int32).fmod(199).to(torch.bfloat16).view(h, kv_cols)
    full_b = (torch.arange(h * kv_cols, dtype=torch.int32) + 73).fmod(197).to(torch.bfloat16).view(h, kv_cols)

    attn_plan = SimpleNamespace(tag="attn")
    attn_hc_plan = SimpleNamespace(tag="attn_hc")
    ffn_hc_plan = SimpleNamespace(tag="ffn_hc")

    class _FakeAllGather:
        def __init__(self, src, out, *, name, **kwargs):
            self.single = False
            self.roce = False
            self.name = name
            self.plan = SimpleNamespace(tag=name, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0))
            self.runtime = None
            self.functional_called = False

        def functional(self, *, session):
            self.functional_called = True
            return self

    class _FakeConcurrentAllGather:
        def __init__(self, gather, *, workspace, session, parallel_plans, send_buffer=None):
            self.gather = gather
            self.parallel_plans = tuple(parallel_plans)
            for p in self.parallel_plans:
                workspace.register_parallel(gather.plan, p)

        def functional(self, *, session):
            self.gather.functional(session=session)
            return self

        def start(self, source, *, dependencies=()):
            tag = self.gather.name.rsplit(".", 1)[-1]
            assert source.shape == (st * factor, 512)
            events.append((f"kv{tag}.start", len(dependencies)))
            if tag == "0":
                out = torch.cat(
                    [full_a[r * st:(r + 1) * st].view(st * factor, 512) for r in range(cp_size)], dim=1
                )
            else:
                out = torch.cat(
                    [full_b[(cp_size - 1 - r) * st:(cp_size - r) * st].view(st * factor, 512) for r in range(cp_size)],
                    dim=1,
                )
            return SimpleNamespace(source=source, output=out, dependencies=list(dependencies))

        def finish(self, pending, dependency):
            tag = self.gather.name.rsplit(".", 1)[-1]
            events.append((f"kv{tag}.finish",))
            dep_checks[f"kv{tag}_finish_dep"] = dependency
            return pending.output

    class _FakeMHC:
        def __init__(self, *args, name="", **kwargs):
            self.is_ffn = name.endswith(".ffn_hc")
            self.plan = ffn_hc_plan if self.is_ffn else attn_hc_plan
            self._call = 0

        def functional(self):
            return self

        def __call__(self, *inc, pre_mix, pre_out):
            half = "A" if self._call == 0 else "B"
            self._call += 1
            events.append(("ffn_hc" if self.is_ffn else "attn_hc", half))
            x = inc[0] if len(inc) == 1 else inc[1]
            norm = torch.full((x.shape[0], 5120), 1.0 if half == "A" else 2.0, dtype=torch.bfloat16)
            if self.is_ffn:
                dep_checks[f"ffn_norm_{half}"] = norm
            return x, pre_mix, torch.zeros((x.shape[0], 4, 4)), norm

    class _FakeAttention:
        def __init__(self, *args, **kwargs):
            self.mode = "prefill"
            self.kv_pack_cols = kv_cols
            self.global_kv = (
                SimpleNamespace(compressor=SimpleNamespace(init_pending=lambda m, d: {"pending": True}))
                if pipelined_attn == "mla_wo" else None
            )
            self._qkv_calls = 0

        def plans(self):
            return (attn_plan,)

        def run_shard_qkv_q(self, norm_sh, *, indices, shard_rows, **kw):
            half = "A" if self._qkv_calls == 0 else "B"
            self._qkv_calls += 1
            events.append(("qkv", half))
            wv = torch.full((st, kv_cols), 3.0 if half == "A" else 4.0, dtype=torch.bfloat16)
            dep_checks[f"kv_sh_{half}"] = wv
            return torch.zeros((st, 64, 512), dtype=torch.bfloat16), wv, None

        def run_shard_mla_wo_local(self, norm_sh, *, indices, shard_rows, **kw):
            half = "A" if self._qkv_calls == 0 else "B"
            self._qkv_calls += 1
            events.append(("qkv", half))
            kv = torch.full((st, kv_cols), 3.0 if half == "A" else 4.0, dtype=torch.bfloat16)
            dep_checks[f"kv_sh_{half}"] = kv
            return (
                torch.zeros((st, 64, 512), dtype=torch.bfloat16),
                kv,
                torch.zeros((st, 32, 128), dtype=torch.bfloat16),
                torch.zeros((st, 32), dtype=torch.bfloat16),
                None,
            )

        def init_window_cache(self, metadata, device):
            return torch.zeros((1, 8), dtype=torch.uint8)

        def run_shard_mla_wo(self, q, wv_full, metadata, selection, *, half_idx, **kw):
            events.append(("mla_wo", half_idx, torch.equal(wv_full, full_a if half_idx == 0 else full_b)))
            return torch.zeros((st, 5120), dtype=torch.bfloat16)

        def run_shard_mla_wo_source(self, q, kv_full, iq, iw, metadata, selection, *, half_idx, **kw):
            events.append(("mla_wo", half_idx, torch.equal(kv_full, full_a if half_idx == 0 else full_b)))
            return torch.zeros((st, 5120), dtype=torch.bfloat16), torch.zeros((st, 16), dtype=torch.int32)

        def commit(self, lengths, records, metadata):
            events.append(("attn_commit",))

    class _FakeRouterProj:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session):
            return self

        def __call__(self, norm):
            return torch.zeros((norm.shape[0], 8), dtype=torch.float32)

    class _FakeRouter:
        def __init__(self, *args, **kwargs):
            self.plan = None

        def functional(self, *, session):
            return self

        def __call__(self, logits, *, image_mask=None, num_valid_tokens=None):
            events.append(("router", int(num_valid_tokens.item()) if num_valid_tokens is not None else -1))
            return SimpleNamespace(
                ids=torch.zeros((logits.shape[0], 6), dtype=torch.int32),
                weights=torch.ones((logits.shape[0], 6), dtype=torch.float32),
            )

    class _FakeAsyncEpA2A:
        def __init__(self, runtime, **kw):
            self.tag = runtime.tag
            self.world_size = 4
            self.max_local_tokens = kw["max_local_tokens"]
            self.max_ep_tokens = 4 * self.max_local_tokens
            self.uses_prequantized_scales = kw["dispatch_codec"] in ("mxfp8", "mxfp4")
            self.supports_async_combine = True
            self._token = torch.zeros(1, dtype=torch.int64)
            self.ep_values = torch.zeros((self.max_ep_tokens, 5120), dtype=torch.float8_e4m3fn)
            self.ep_scales = torch.full((self.max_ep_tokens, 5120 // 32), 127, dtype=torch.uint8)
            self.ep_topk_ids = torch.zeros((self.max_ep_tokens, 6), dtype=torch.int32)
            self.ep_topk_weights = torch.zeros((self.max_ep_tokens, 6), dtype=torch.float32)
            self.ep_valid_tokens = torch.tensor([4], dtype=torch.int32)

        def start_dispatch(self, norm, ids, weights, *, live_local=None, dependencies=()):
            events.append(("ep_start", self.tag, int(live_local.item())))
            dep_checks[f"ep_start_{self.tag}_deps"] = tuple(dependencies)
            return (self.tag, norm)

        def finish_dispatch(self, pending, *, dependencies=()):
            events.append(("ep_finish", self.tag))
            dep_checks[f"ep_finish_{self.tag}_deps"] = tuple(dependencies)
            return self.ep_values, self.ep_scales, self.ep_topk_ids, self.ep_topk_weights

        def start_combine(self, ep_out, *, addend=None, live_local=None, dependencies=()):
            events.append(("ep_start_combine", self.tag, int(live_local.item())))
            dep_checks[f"ep_start_combine_{self.tag}_deps"] = tuple(dependencies)
            return (self.tag, addend.clone())

        def finish_combine(self, pending, *, dependencies=()):
            events.append(("ep_finish_combine", self.tag))
            dep_checks[f"ep_finish_combine_{self.tag}_deps"] = tuple(dependencies)
            return pending[1]

    class _FakeExperts:
        def __init__(self, *args, **kwargs):
            self.out_shape = tuple(args[4].shape)

        def functional(self, *, session):
            return self

        def __call__(self, vals, ids, weights, *, a_scales=None, live_tokens=None):
            events.append(("experts",))
            return torch.zeros(self.out_shape, dtype=torch.bfloat16)

    class _FakeShared:
        def __init__(self, *args, **kwargs):
            self.accepts_live_tokens = True

        def functional(self, *, session):
            return self

        def __call__(self, norm, *, live_tokens=None):
            events.append(("shared", int(live_tokens.item()) if live_tokens is not None else -1))
            out = torch.full_like(norm, float(live_tokens.item()))
            dep_checks[f"shared_{int(live_tokens.item())}"] = out
            return out

    monkeypatch.setattr(ds41_decoder, "PreparedAllGather", _FakeAllGather)
    monkeypatch.setattr(ds41_decoder, "ConcurrentAllGather", _FakeConcurrentAllGather)
    monkeypatch.setattr(ds41_decoder, "PreparedMHC", _FakeMHC)
    monkeypatch.setattr(ds41_decoder, "PreparedAttention", _FakeAttention)
    monkeypatch.setattr(ds41_decoder, "UnquantizedProjection", _FakeRouterProj)
    monkeypatch.setattr(ds41_decoder, "PreparedRouter", _FakeRouter)
    monkeypatch.setattr(ds41_decoder, "PreparedEpAllToAll", _FakeAsyncEpA2A)
    monkeypatch.setattr(ds41_decoder, "PreparedRoutedExperts", _FakeExperts)
    monkeypatch.setattr(ds41_decoder, "PreparedMLP", _FakeShared)
    monkeypatch.setattr(ds41_decoder, "_mhc_weights", lambda *a, **kw: object())
    monkeypatch.setattr(ds41_decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr("b12x.norm.mhc.compile_readonly_fn_sinkhorn", lambda *a, **kw: None)
    monkeypatch.setattr("b12x.norm.mhc.supports_split_lagged", lambda *a, **kw: False)

    layer_weights = SimpleNamespace(
        engram=None,
        attention={
            "q_b": object(), "output": object(), "sink": torch.zeros(64, dtype=torch.float32),
            **({"compressor": object()} if pipelined_attn == "mla_wo" else {}),
        },
        residual={"attn_norm.weight": torch.ones(5120, dtype=torch.bfloat16)},
        experts=SimpleNamespace(
            router=torch.zeros((8, 5120)),
            correction=None,
            vision_correction=None,
            experts=SimpleNamespace(num_experts=96),
            shared=object(),
        ),
    )
    pool = SimpleNamespace(config=SimpleNamespace(text={
        "rms_norm_eps": 1e-20, "hc_eps": 1e-6, "hc_sinkhorn_iters": 20,
        "scoring_func": "sigmoid", "norm_topk_prob": True, "routed_scaling_factor": 1.0,
        "swiglu_limit": None,
    }))
    scratch = SimpleNamespace(
        residual=torch.zeros((2 * st, 4, 5120), dtype=torch.bfloat16),
        engram_residual=torch.zeros((2 * st, 4, 5120), dtype=torch.bfloat16),
        pre_mix=torch.zeros((2 * st, 4), dtype=torch.float32),
        attn_mix=torch.zeros((2 * st, 4), dtype=torch.float32),
        attention_hc=SimpleNamespace(
            normalized=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
            residual=torch.zeros((2 * st, 4, 5120), dtype=torch.bfloat16),
            post=torch.zeros((2 * st, 4), dtype=torch.float32),
            comb=torch.zeros((2 * st, 4, 4), dtype=torch.float32),
            rows=lambda n: SimpleNamespace(normalized=torch.zeros((n, 5120), dtype=torch.bfloat16)),
        ),
        ffn_hc=SimpleNamespace(
            normalized=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
            rows=lambda n: SimpleNamespace(
                normalized=torch.zeros((n, 5120), dtype=torch.bfloat16),
                residual=torch.zeros((n, 4, 5120), dtype=torch.bfloat16),
                post=torch.zeros((n, 4), dtype=torch.float32),
                comb=torch.zeros((n, 4, 4), dtype=torch.float32),
            ),
        ),
        attention=SimpleNamespace(
            output=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
            window_values=torch.zeros((2 * st, 512), dtype=torch.bfloat16),
        ),
        router_logits=torch.zeros((2 * st, 8), dtype=torch.float32),
        router=SimpleNamespace(rows=lambda n: SimpleNamespace(ids=torch.zeros((n, 6), dtype=torch.int32))),
        shared=SimpleNamespace(rows=lambda n: SimpleNamespace(gate_up=None, intermediate=None, output=None)),
        mlp_output=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
        engram=None,
    )
    metadata = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        positions=torch.arange(tokens, dtype=torch.int64),
        lengths=torch.tensor([13], dtype=torch.int32),
        live_counts=torch.tensor([13, 1], dtype=torch.int32),
    )
    ep_rt0 = SimpleNamespace(max_local_tokens=2048, tag="ch0")
    ep_rt1 = SimpleNamespace(max_local_tokens=2048, tag="ch1")
    kv_rt = SimpleNamespace(world_size=cp_size, max_batch_size=32, heads_per_rank=8, query_head_dim=64)
    arena = ScratchArena("cpu", overlap=True)

    layer = ds41_decoder.PreparedLayer(
        0, layer_weights, None, scratch, metadata, pool, None,
        shard=SimpleNamespace(rank=1, world_size=4), mode="prefill",
        runtime=None, coordinator=None, session=None, name="cp4_prefill16.layer0",
        workspace=arena, carry=False, defer_post=True,
        dp_ep=True, ep_runtime=ep_rt0, ep_runtime_alt=ep_rt1,
        dp_ep_prefill_tbo=True, encoder_only=True,
        kv_runtime=kv_rt, dp_ep_cp=True, cp_world_size=cp_size, cp_rank=cp_rank,
        cp_zigzag=True, total_tokens=tokens, examples={},
        pipelined_attn=pipelined_attn,
    )
    assert layer.cr_kv_gather_0 is not None and layer.cr_kv_gather_1 is not None
    assert layer.kv_gather_0.functional_called and layer.kv_gather_1.functional_called
    assert (layer.kv_gather_0.plan, attn_plan) in arena._parallel_plans
    assert (layer.kv_gather_0.plan, attn_hc_plan) in arena._parallel_plans
    assert (layer.kv_gather_1.plan, attn_plan) in arena._parallel_plans
    assert (layer.kv_gather_1.plan, ffn_hc_plan) in arena._parallel_plans

    inc = (torch.zeros((st, 4, 5120), dtype=torch.bfloat16), torch.zeros((st, 4, 5120), dtype=torch.bfloat16))
    pre = (torch.zeros((st, 4), dtype=torch.float32), torch.zeros((st, 4), dtype=torch.float32))
    out_inc, out_mix, _, _ = layer(inc, pre, metadata, None, ((None, None), None, None))
    assert len(out_inc) == 8 and len(out_mix) == 2

    # 1. KV gather overlap ordering + Zig-Zag unflip parity.
    assert events[:13] == [
        ("attn_hc", "A"),
        ("qkv", "A"),
        ("kv0.start", 1),
        ("attn_hc", "B"),
        ("qkv", "B"),
        ("kv0.finish",),
        ("kv1.start", 1),
        ("mla_wo", 0, True),
        ("ffn_hc", "A"),
        ("kv1.finish",),
        ("mla_wo", 1, True),
        ("attn_commit",),
        ("ffn_hc", "B"),
    ]
    assert dep_checks["kv0_finish_dep"] is dep_checks["kv_sh_B"]
    assert dep_checks["kv1_finish_dep"] is dep_checks["ffn_norm_A"]

    # 2. Dual-channel TBO FFN overlap ordering: route(B) during dispatch(A), shared(B) ahead of ch0 finish_dispatch.
    assert events[13:] == [
        ("router", 2),
        ("ep_start", "ch0", 2),
        ("shared", 2),
        ("router", 1),
        ("ep_start", "ch1", 1),
        ("shared", 1),
        ("ep_finish", "ch0"),
        ("experts",),
        ("ep_start_combine", "ch0", 2),
        ("ep_finish", "ch1"),
        ("experts",),
        ("ep_start_combine", "ch1", 1),
        ("ep_finish_combine", "ch0"),
        ("ep_finish_combine", "ch1"),
    ]
    # Strict aux-stream & channel-token dependency chain.
    assert dep_checks["ep_start_ch0_deps"] == (dep_checks["ffn_norm_B"],)
    assert dep_checks["ep_start_ch1_deps"] == (layer.ep_a2a._token,)
    assert dep_checks["ep_finish_ch0_deps"] == (
        dep_checks["shared_2"],
        dep_checks["shared_1"],
        layer.ep_a2a_alt._token,
    )
    assert dep_checks["ep_start_combine_ch0_deps"] == (layer.ep_a2a_alt._token,)
    assert dep_checks["ep_finish_ch1_deps"] == (dep_checks["shared_1"], layer.ep_a2a._token)
    assert dep_checks["ep_start_combine_ch1_deps"] == (layer.ep_a2a._token,)
    assert dep_checks["ep_finish_combine_ch0_deps"] == (layer.ep_a2a_alt._token,)
    assert dep_checks["ep_finish_combine_ch1_deps"] == (out_inc[0],)


def test_prepared_decoder_boundary_dp_ep_cp_overlaps_val_gathers(monkeypatch):
    cp_size = 4
    tokens = 16
    h = tokens // 2
    st = h // cp_size
    full_a = torch.arange(h * 512, dtype=torch.int32).fmod(251).to(torch.bfloat16).view(h, 512)
    full_b = (torch.arange(h * 512, dtype=torch.int32) + 41).fmod(241).to(torch.bfloat16).view(h, 512)
    events = []
    recorded_halves = {}

    mhc_plan = SimpleNamespace(tag="boundary_mhc")
    proj_plan = SimpleNamespace(tag="boundary_proj")
    kv_plan = SimpleNamespace(tag="boundary_kv")
    indexer_plan = SimpleNamespace(tag="boundary_indexer")

    class _FakeMHC:
        def __init__(self, *args, **kwargs):
            self.plan = mhc_plan
            self._call = 0

        def functional(self):
            return self

        def __call__(self, *inc, pre_mix, pre_out):
            half = "A" if self._call == 0 else "B"
            self._call += 1
            events.append(("mhc", half))
            x = inc[0]
            return x, pre_mix, torch.zeros((x.shape[0], 4, 4)), x[:, 0, :]

    class _FakeGlobalKV:
        def __init__(self, *args, **kwargs):
            self.ratio = 1
            self._proj_call = 0
            self.compressor = SimpleNamespace(
                project_values=SimpleNamespace(plan=proj_plan),
                project_shard=self._project_shard,
            )

        def _project_shard(self, norm):
            half = "A" if self._proj_call == 0 else "B"
            self._proj_call += 1
            events.append(("proj", half))
            return norm[:, :512].contiguous(), None

        def plans(self):
            return (kv_plan,)

        def run_half(self, vals, gates, indexer, metadata, geometry, *, half_idx, angles=None):
            events.append(("run_half", half_idx))
            recorded_halves[half_idx] = vals.clone()
            return vals

    class _FakeAllGather:
        def __init__(self, src, out, *, name, **kwargs):
            self.single = False
            self.roce = False
            self.name = name
            self.runtime = None
            self.plan = SimpleNamespace(tag=name, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=0))

        def functional(self, *, session):
            return self

    class _FakeConcurrentAllGather:
        def __init__(self, gather, *, workspace, session, parallel_plans, send_buffer=None):
            self.gather = gather
            for p in parallel_plans:
                workspace.register_parallel(gather.plan, p)

        def functional(self, *, session):
            self.gather.functional(session=session)
            return self

        def start(self, source, *, dependencies=()):
            tag = self.gather.name.rsplit(".", 1)[-1]
            events.append((f"val{tag}.start", len(dependencies)))
            out = (
                torch.cat([full_a[r * st:(r + 1) * st] for r in range(cp_size)], dim=1)
                if tag == "0"
                else torch.cat([full_b[(cp_size - 1 - r) * st:(cp_size - r) * st] for r in range(cp_size)], dim=1)
            )
            return SimpleNamespace(source=source, output=out, dependencies=list(dependencies))

        def finish(self, pending, dependency):
            tag = self.gather.name.rsplit(".", 1)[-1]
            events.append((f"val{tag}.finish",))
            return pending.output

    monkeypatch.setattr(ds41_decoder, "PreparedMHC", _FakeMHC)
    monkeypatch.setattr(ds41_decoder, "PreparedGlobalKV", _FakeGlobalKV)
    monkeypatch.setattr(ds41_decoder, "PreparedAllGather", _FakeAllGather)
    monkeypatch.setattr(ds41_decoder, "ConcurrentAllGather", _FakeConcurrentAllGather)
    monkeypatch.setattr(ds41_decoder.collectives, "_collective_reserve_sms", lambda runtime: 2)
    monkeypatch.setattr(
        "hyperflare_recipes.components.mxfp4_indexer.PreparedMXFP4Indexer",
        lambda *a, **kw: SimpleNamespace(functional=lambda **k: SimpleNamespace(plan=indexer_plan)),
    )
    monkeypatch.setattr(ds41_decoder, "_mhc_weights", lambda *a, **kw: object())

    pool = SimpleNamespace(
        config=SimpleNamespace(text={"compress_ratios": [0] * 20 + [1], "rms_norm_eps": 1e-20, "hc_eps": 1e-6, "hc_sinkhorn_iters": 20}),
        pages={"layer20.index_page": torch.zeros((4, 128), dtype=torch.uint8)},
    )
    weights = SimpleNamespace(
        residual={"attn_norm.weight": torch.ones(5120, dtype=torch.bfloat16), "attn_pre": torch.ones(4), "attn_post": torch.ones(4), "attn_comb": torch.ones(4, 4)},
        attention={},
    )
    source = SimpleNamespace(
        residual=torch.zeros((2 * st, 4, 5120), dtype=torch.bfloat16),
        pre_mix=torch.zeros((2 * st, 4), dtype=torch.float32),
        attn_mix=torch.zeros((2 * st, 4), dtype=torch.float32),
        mlp_output=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
        attention_hc=SimpleNamespace(
            normalized=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
            rows=lambda n: SimpleNamespace(normalized=torch.zeros((n, 5120), dtype=torch.bfloat16)),
        ),
        ffn_hc=SimpleNamespace(
            residual=torch.zeros((2 * st, 4, 5120), dtype=torch.bfloat16),
            post=torch.zeros((2 * st, 4), dtype=torch.float32),
            comb=torch.zeros((2 * st, 4, 4), dtype=torch.float32),
        ),
        attention=SimpleNamespace(
            output=torch.zeros((2 * st, 5120), dtype=torch.bfloat16),
            index_query=torch.zeros((2 * st, 32, 128), dtype=torch.bfloat16),
            index_weights=torch.zeros((2 * st, 32), dtype=torch.bfloat16),
            selected=torch.zeros((2 * st, 512), dtype=torch.int32),
            candidates=torch.zeros((2 * st, 16), dtype=torch.int32),
            candidate_counts=torch.zeros((2 * st,), dtype=torch.int32),
        ),
    )
    meta = SimpleNamespace(
        positions=torch.arange(tokens, dtype=torch.int64),
        token_page_table=torch.zeros((tokens, 2), dtype=torch.int32),
    )
    src_indices = SimpleNamespace(
        metadata=meta,
        angles=None,
        compressed=lambda r: SimpleNamespace(lengths=torch.zeros(tokens, dtype=torch.int32), active_width=torch.zeros(1, dtype=torch.int32)),
    )
    kv_rt = SimpleNamespace(world_size=cp_size, max_batch_size=32, heads_per_rank=8, query_head_dim=64)
    arena = ScratchArena("cpu", overlap=True)

    boundary = ds41_decoder.PreparedDecoderBoundary(
        20, weights, source, None, None, pool, None,
        carry=False, session=None, name="b", workspace=arena,
        window_metadata=None, source_indices=src_indices,
        dp_ep_cp=True, cp_world_size=cp_size, cp_rank=1, cp_zigzag=True,
        kv_runtime=kv_rt, total_tokens=tokens, examples={},
    )
    assert boundary.cr_val_gather_0 is not None and boundary.cr_val_gather_1 is not None
    assert (boundary.val_gather_0.plan, mhc_plan) in arena._parallel_plans
    assert (boundary.val_gather_0.plan, proj_plan) in arena._parallel_plans
    assert (boundary.val_gather_1.plan, kv_plan) in arena._parallel_plans
    assert (boundary.val_gather_1.plan, indexer_plan) in arena._parallel_plans

    inc = (torch.zeros((st, 4, 5120), dtype=torch.bfloat16), torch.zeros((st, 4, 5120), dtype=torch.bfloat16))
    pre = (torch.zeros((st, 4), dtype=torch.float32), torch.zeros((st, 4), dtype=torch.float32))
    assert boundary(inc, pre, meta, src_indices) == (None, None, None)
    assert torch.equal(recorded_halves[0], full_a)
    assert torch.equal(recorded_halves[1], full_b)
    assert events == [
        ("mhc", "A"),
        ("proj", "A"),
        ("val0.start", 1),
        ("mhc", "B"),
        ("proj", "B"),
        ("val0.finish",),
        ("val1.start", 1),
        ("run_half", 0),
        ("val1.finish",),
        ("run_half", 1),
    ]


def test_prepared_layer_dp_ep_cp_make_fx_storage_dag_orders_kv_gather_and_dual_channel_tbo(monkeypatch):
    """Verify real flare::start/join_all_gather and EP TBO custom ops form a strict storage-DAG chain."""
    from torch.fx.experimental.proxy_tensor import make_fx
    from hyperflare_recipes.components import collectives as col_mod
    from ignition.preparation.compilation import _lower_storage

    cp_size = 2
    tokens = 8
    h = tokens // 2  # 4
    st = h // cp_size  # 2

    def _make_real_concurrent_gather(handle: int):
        g = SimpleNamespace(
            output=None,
            output_layout=((st, 512 * cp_size), (512 * cp_size, 1), torch.bfloat16),
            dependencies=(),
            handle=handle,
        )
        cr = col_mod.ConcurrentAllGather.__new__(col_mod.ConcurrentAllGather)
        cr.gather = g
        cr.stream_handle = 17
        return cr

    def _make_real_ep_a2a(handle: int):
        ep = col_mod.PreparedEpAllToAll.__new__(col_mod.PreparedEpAllToAll)
        ep.handle = handle
        ep.max_local_tokens = st
        ep.hidden_size = 5120
        ep.max_ep_tokens = st * 2
        ep.stream_handle = 17
        ep.handoff_ev = None
        ep.done_ev = None
        ep.combine_handoff_ev = None
        ep.combine_done_ev = None
        ep.runtime = SimpleNamespace(
            combine_start=lambda *a, **kw: None,
            combine_wait=lambda *a, **kw: None,
        )
        ep.dispatch_codec = "mxfp8"
        ep.has_addend = True
        ep.shadow_local_expert_id = None
        ep._default_live = torch.tensor([st], dtype=torch.int32)
        ep._token = torch.zeros(1, dtype=torch.int64)
        ep._dummy_scale = torch.empty(0, dtype=torch.uint8)
        ep._dummy_valid_tokens = torch.empty(0, dtype=torch.int32)
        ep.ep_valid_tokens = torch.tensor([st], dtype=torch.int32)
        ep.ep_values = torch.zeros((st * 2, 5120), dtype=torch.float8_e4m3fn)
        ep.ep_scales = torch.full((st * 2, 5120 // 32), 127, dtype=torch.uint8)
        ep.ep_topk_ids = torch.zeros((st * 2, 6), dtype=torch.int32)
        ep.ep_topk_weights = torch.ones((st * 2, 6), dtype=torch.float32)
        return ep

    layer = ds41_decoder.PreparedLayer.__new__(ds41_decoder.PreparedLayer)
    layer.dp_ep_cp = True
    layer.shard_tokens = st
    layer.half_tokens = h
    layer.cp_world_size = cp_size
    layer.world_size = cp_size
    layer.cp_zigzag = True
    layer.pipelined_attn = "qkv"
    layer.engram = None
    layer.steering = None
    layer.has_image_mask = False
    layer.has_valid_tokens = True
    layer.shard_offset_a = 0
    layer.shard_offset_b = h
    layer.shard_rows_a = torch.arange(0, st, dtype=torch.int64)
    layer.shard_rows_b = torch.arange(h, h + st, dtype=torch.int64)
    layer.post = None
    layer.cr_kv_gather_0 = _make_real_concurrent_gather(901)
    layer.cr_kv_gather_1 = _make_real_concurrent_gather(902)
    layer.ep_a2a = _make_real_ep_a2a(911)
    layer.ep_a2a_alt = _make_real_ep_a2a(912)
    layer.attention_hc = lambda *inc, pre_mix, pre_out: (
        inc[0], pre_mix, torch.zeros((st, 4, 4)), inc[0][:, 0, :] + 1.0
    )
    layer.ffn_hc = lambda att, res, post, comb, pre_mix, pre_out: (
        res, post, comb, att + 1.0
    )
    layer.attention = SimpleNamespace(
        mode="decode",
        run_shard_qkv_q=lambda norm, **kw: (norm[:, :512], norm[:, :512].contiguous(), None),
        init_window_cache=lambda m, d: torch.zeros((1, 8), dtype=torch.uint8),
        run_shard_mla_wo=lambda q, wv_full, *a, **kw: q.repeat(1, 10) + wv_full[:st, :1],
    )
    layer.router_projection = lambda norm: norm[:, :8].to(torch.float32)
    layer.router = lambda logits, **kw: SimpleNamespace(
        ids=torch.zeros((st, 6), dtype=torch.int32),
        weights=torch.ones((st, 6), dtype=torch.float32),
    )
    class _Shared:
        accepts_live_tokens = True

        def __call__(self, norm, **kw):
            return norm * 2.0

    layer.shared = _Shared()
    layer.experts = lambda vals, ids, weights, **kw: vals.to(torch.bfloat16)

    inc = (
        torch.ones((st, 4, 5120), dtype=torch.bfloat16),
        torch.ones((st, 4, 5120), dtype=torch.bfloat16),
    )
    pre = (
        torch.zeros((st, 4), dtype=torch.float32),
        torch.zeros((st, 4), dtype=torch.float32),
    )
    meta = SimpleNamespace(live_counts=torch.tensor([tokens, 1], dtype=torch.int32), lengths=torch.tensor([tokens]))

    def _run(inc_a, inc_b, pre_a, pre_b):
        out_inc, _, _, _ = layer._run_dp_ep_cp((inc_a, inc_b), (pre_a, pre_b), meta, None, None)
        return out_inc[0], out_inc[4]

    def _storage_root(node: torch.fx.Node) -> torch.fx.Node:
        cur = node
        while isinstance(cur, torch.fx.Node) and cur.op == "call_function":
            target = cur.target
            if isinstance(target, torch._ops.OpOverload):
                schema = target._schema
                if schema.is_mutable or any(a.alias_info is not None for a in schema.returns):
                    if cur.args and isinstance(cur.args[0], torch.fx.Node):
                        cur = cur.args[0]
                        continue
            break
        return cur

    gm = make_fx(
        _run, tracing_mode="fake", _allow_non_fake_inputs=True, _disable_torch_fn_metadata_mode=True
    )(inc[0], inc[1], pre[0], pre[1])
    calls = _lower_storage(gm)
    call_names = [
        inv.target._schema.name
        if isinstance(inv.target, torch._ops.OpOverload)
        else getattr(inv.target, "__name__", str(inv.target))
        for inv in calls
    ]
    # Build direct FX + storage read/write/anti-dependence graph over all nodes so both
    # tensor-data edges (e.g., join_all_gather -> unflip -> att_b -> ffn_norm_b -> ep_dispatch_start)
    # and storage-token edges (ch0._token / ch1._token) are verified together.
    fx_nodes = list(gm.graph.nodes)
    idx_of = {n: i for i, n in enumerate(fx_nodes)}
    adj = {i: set() for i in range(len(fx_nodes))}
    for n in fx_nodes:
        for inp in n.all_input_nodes:
            adj[idx_of[inp]].add(idx_of[n])
    storage_entries = []
    for i, n in enumerate(fx_nodes):
        if n.op == "call_function" and n.target is torch.ops.flare.storage_call.default:
            reads = {_storage_root(x) for x in n.args[0] if isinstance(x, torch.fx.Node)}
            writes = {_storage_root(x) for x in n.args[1] if isinstance(x, torch.fx.Node)}
            handle = int(n.args[2])
            storage_entries.append((i, handle, reads, writes))
    for a in range(len(storage_entries)):
        ia, _, ra, wa = storage_entries[a]
        for b in range(a + 1, len(storage_entries)):
            ib, _, rb, wb = storage_entries[b]
            if (wa & rb) or (wa & wb) or (ra & wb):
                adj[ia].add(ib)
        # In-place storage mutations also precede subsequent non-storage FX readers of the mutated root.
        for j in range(ia + 1, len(fx_nodes)):
            nj = fx_nodes[j]
            if nj.op == "call_function" and nj.target is torch.ops.flare.storage_call.default:
                continue
            if any(_storage_root(inp) in wa for inp in nj.all_input_nodes):
                adj[ia].add(j)

    def _reachable(src_i: int, dst_i: int) -> bool:
        seen, stack = set(), [src_i]
        while stack:
            cur = stack.pop()
            if cur == dst_i:
                return True
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(adj[cur])
        return False

    tracked_ops = {
        "flare::start_all_gather",
        "flare::join_all_gather",
        "flare::ep_dispatch_start",
        "flare::ep_dispatch_wait",
        "flare::ep_combine_start",
        "flare::ep_combine_wait",
    }
    tagged = [
        (call_names[h_idx], node_i)
        for node_i, h_idx, _, _ in storage_entries
        if call_names[h_idx] in tracked_ops
    ]

    expected_order = [
        "flare::start_all_gather",
        "flare::join_all_gather",
        "flare::start_all_gather",
        "flare::join_all_gather",
        "flare::ep_dispatch_start",
        "flare::ep_dispatch_start",
        "flare::ep_dispatch_wait",
        "flare::ep_combine_start",
        "flare::ep_dispatch_wait",
        "flare::ep_combine_start",
        "flare::ep_combine_wait",
        "flare::ep_combine_wait",
    ]
    assert [name for name, _ in tagged] == expected_order
    # Every adjacent step in the 12-op async pipeline must have a strict dependency path.
    for (n0, i0), (n1, i1) in zip(tagged, tagged[1:], strict=False):
        assert _reachable(i0, i1), f"missing dependency edge from {n0}@{i0} to {n1}@{i1}"

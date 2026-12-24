# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for opt-in DP-EP Context-Parallel Sharded-KV Decode (CP4 / DCP4)."""

from dataclasses import replace
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import paged_batch as paged_batch_mod
from hyperflare_recipes.components.paged_batch import (
    BatchInputs,
    Metadata,
    PreparedBatch,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import (
    bootstrap as ds41_bootstrap,
    config as ds41_config,
    dcp_decode as ds41_dcp,
    recipe as ds41_recipe,
)
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from ignition.components.sampling import DeviceRequestState, RUNNING
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, SpeculationParameters
from ignition.planning import Gpu
from ignition.preparation.rebuild_manifest import _preparation_value
from qualify import deepseek41_dp_ep as dp_ep_qualify


def _make_dcp_decode_params(**overrides) -> DeepSeek41Parameters:
    kwargs = dict(
        dp_ep=True,
        max_concurrency_per_rank=64,
        prefill_chunk=4096,
        dp_ep_narrow_max_fleet_concurrency=32,
        dp_ep_cp_prefill=True,
        dp_ep_cp_sharded_kv_decode=True,
        speculative_schedule="split",
        split_speculative_drafts=5,
        sa_extension_depth=10,
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=1536,
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=64,
        ),
    )
    kwargs.update(overrides)
    return DeepSeek41Parameters(**kwargs)


def _sm120_gpus(count: int) -> tuple[Gpu, ...]:
    return tuple(
        Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 90 << 30, (12, 0))
        for i in range(count)
    )


def test_cp_sharded_kv_decode_parameter_validation_capacities_manifest_and_vram(monkeypatch):
    with pytest.raises(ValueError, match="--dp-ep-cp-sharded-kv-decode requires --dp-ep"):
        DeepSeek41Parameters(dp_ep=False, dp_ep_cp_sharded_kv_decode=True)

    for bad in (1, 0, "true", None):
        with pytest.raises(TypeError, match="dp_ep_cp_sharded_kv_decode must be a boolean"):
            DeepSeek41Parameters(
                dp_ep=True,
                max_concurrency_per_rank=64,
                dp_ep_narrow_max_fleet_concurrency=32,
                dp_ep_cp_sharded_kv_decode=bad,
            )

    with pytest.raises(ValueError, match="--dp-ep-narrow-max-fleet-concurrency > 0"):
        DeepSeek41Parameters(
            dp_ep=True,
            max_concurrency_per_rank=64,
            dp_ep_narrow_max_fleet_concurrency=0,
            dp_ep_cp_sharded_kv_decode=True,
        )

    params = _make_dcp_decode_params()
    assert params.effective_cp_sharded_kv_decode_capacities(world_size=4) == (1, 2, 4)
    assert params.effective_cp_sharded_kv_decode_capacities(world_size=2) == (1, 2, 4)
    assert params.effective_cp_sharded_kv_decode_capacities(world_size=8) == ()
    assert params.effective_cp_sharded_kv_decode_max_tokens(world_size=4) == 64

    params_no_sa = _make_dcp_decode_params(sa_extension_depth=0)
    assert params_no_sa.effective_cp_sharded_kv_decode_max_tokens(world_size=4) == 24

    params_narrow1 = _make_dcp_decode_params(dp_ep_narrow_max_fleet_concurrency=1)
    assert params_narrow1.effective_cp_sharded_kv_decode_capacities(world_size=4) == (1,)
    assert params_narrow1.effective_cp_sharded_kv_decode_max_tokens(world_size=4) == 16

    params_narrow2 = _make_dcp_decode_params(dp_ep_narrow_max_fleet_concurrency=2)
    assert params_narrow2.effective_cp_sharded_kv_decode_capacities(world_size=4) == (1, 2)
    assert params_narrow2.effective_cp_sharded_kv_decode_max_tokens(world_size=4) == 32

    ctx_w4 = ParameterContext(
        recipe=ds41_recipe.RECIPE,
        checkpoint=ds41_recipe.RECIPE.checkpoints[0],
        root=params,
        defaults=ds41_recipe.RECIPE.parameters,
        gpus=_sm120_gpus(4),
        world_size=4,
    )
    assert params.filter_world_sizes((1, 2, 3, 4, 6, 8), ctx_w4) == (2, 4)

    ctx_w8 = replace(ctx_w4, gpus=_sm120_gpus(8), world_size=8)
    with pytest.raises(UsageError, match="--dp-ep-cp-sharded-kv-decode is supported only at world sizes 2 and 4"):
        params.validate(ctx_w8)

    manifest = {k: v for k, _, v in params._active_dp_ep_parameters(ctx_w4)}
    assert manifest["dp_ep_cp_sharded_kv_decode"] is True
    assert manifest["dp_ep_cp_sharded_kv_group_size"] == 4
    assert manifest["dp_ep_cp_sharded_kv_capacities"] == [1, 2, 4]
    for key in (
        "dp_ep_cp_sharded_kv_decode",
        "dp_ep_cp_sharded_kv_group_size",
        "dp_ep_cp_sharded_kv_capacities",
    ):
        assert _preparation_value(manifest[key])
    assert _preparation_value(manifest["dp_ep_cp_sharded_kv_capacities"]) == {
        "list_value": {"values": [{"uint_value": 1}, {"uint_value": 2}, {"uint_value": 4}]}
    }

    params_off = replace(params, dp_ep_cp_sharded_kv_decode=False)
    manifest_off = {k: v for k, _, v in params_off._active_dp_ep_parameters(ctx_w4)}
    for key in (
        "dp_ep_cp_sharded_kv_decode",
        "dp_ep_cp_sharded_kv_group_size",
        "dp_ep_cp_sharded_kv_capacities",
    ):
        assert key not in manifest_off

    base_wb = ds41_recipe.RECIPE.weights_bytes(ds41_recipe.RECIPE.checkpoints[0], 4, params_off)
    dcp_wb = ds41_recipe.RECIPE.weights_bytes(ds41_recipe.RECIPE.checkpoints[0], 4, params)
    expected_delta = ds41_config.dp_ep_cp_collective_bytes(
        {},
        sharded_kv_decode_world=4,
        sharded_kv_decode_max_tokens=64,
    )
    assert expected_delta > 0
    assert dcp_wb - base_wb == expected_delta
    assert expected_delta < 32 << 20

    monkeypatch.setattr(ds41_bootstrap, "_has_terminal_prefill_op", lambda: True)
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    cfg = PreparationConfig(parameters=params, devices=(0, 1, 2, 3))
    assert cfg.dp_ep_cp_sharded_kv_decode is True
    assert cfg.cp_sharded_kv_decode_group_size == 4
    assert cfg.cp_sharded_kv_decode_capacities == (1, 2, 4)
    assert cfg.cp_sharded_kv_decode_speculative_shapes == ((1, 1), (2, 1), (4, 1))
    assert cfg.cp_sharded_kv_decode_max_tokens == 64
    assert (1, 6) in cfg.cp_sharded_kv_decode_split_packed_speculative_shapes
    assert (1, 16) in cfg.cp_sharded_kv_decode_split_packed_speculative_shapes
    assert (4, 64) in cfg.cp_sharded_kv_decode_split_packed_speculative_shapes

    with pytest.raises(ValueError, match="requires 2 or 4 GPUs"):
        PreparationConfig(parameters=params, devices=(0, 1, 2, 3, 4, 5, 6, 7))


def test_cp_sharded_kv_decode_tuning_payload_and_qualifier_stripping(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(ds41_bootstrap, "_has_terminal_prefill_op", lambda: True)
    monkeypatch.setattr(DeepSeek41Parameters, "_pcie_ep_all_to_all_available", staticmethod(lambda: True))
    (tmp_path / "config.json").write_text("{}")
    manifest = SimpleNamespace(shards=[SimpleNamespace(header_sha256="abc")])
    shard = SimpleNamespace(world_size=4)

    cfg_off = PreparationConfig(
        parameters=_make_dcp_decode_params(dp_ep_cp_sharded_kv_decode=False),
        devices=(0, 1, 2, 3),
    )
    cfg_on = PreparationConfig(
        parameters=_make_dcp_decode_params(dp_ep_cp_sharded_kv_decode=True),
        devices=(0, 1, 2, 3),
    )
    assert "dp_ep_cp_sharded_kv_decode" not in ds41_bootstrap._build_tuning_payload(
        tmp_path, manifest, shard, cfg_off
    )
    assert (
        ds41_bootstrap._build_tuning_payload(tmp_path, manifest, shard, cfg_on)[
            "dp_ep_cp_sharded_kv_decode"
        ]
        is True
    )

    argv = [
        "--dp-ep",
        "--max-concurrency-per-rank", "64",
        "--dp-ep-narrow-max-fleet-concurrency", "32",
        "--dp-ep-cp-sharded-kv-decode",
        "--no-dp-ep-cp-sharded-kv-decode",
    ]
    ref_argv = dp_ep_qualify.build_model_subprocess_argv(
        argv, role="reference", gpus=("0", "1", "2", "3"),
        output_path=tmp_path / "ref.pt", trace_path=tmp_path / "ref.json",
    )
    cand_argv = dp_ep_qualify.build_model_subprocess_argv(
        argv, role="candidate", gpus=("0", "1", "2", "3"),
        output_path=tmp_path / "cand.pt", trace_path=tmp_path / "cand.json",
    )
    assert "--dp-ep-cp-sharded-kv-decode" not in ref_argv
    assert "--no-dp-ep-cp-sharded-kv-decode" not in ref_argv
    assert "--dp-ep-cp-sharded-kv-decode" in cand_argv
    assert "--no-dp-ep-cp-sharded-kv-decode" in cand_argv


@pytest.mark.parametrize("world_size", (2, 4))
@pytest.mark.parametrize("ratio", (1, 2))
def test_sharded_local_geometry_partition_and_ratio2_parity(world_size: int, ratio: int):
    positions = torch.arange(0, 1030, dtype=torch.int64)
    live = torch.ones_like(positions, dtype=torch.bool)
    live[-3:] = False

    lengths_by_rank = []
    owners_by_rank = []
    cols_by_rank = []
    for rank in range(world_size):
        r_idx = torch.tensor([rank], dtype=torch.int64)
        lengths, local_col, is_owner = ds41_dcp.sharded_local_geometry(
            positions,
            live,
            ratio=ratio,
            rank_index=r_idx,
            world_size=world_size,
        )
        lengths_by_rank.append(lengths)
        owners_by_rank.append(is_owner)
        cols_by_rank.append(local_col)

    owner_sum = torch.stack(owners_by_rank, dim=0).sum(dim=0)
    assert torch.equal(owner_sum, live.long())

    total_lengths = torch.stack(lengths_by_rank, dim=0).sum(dim=0)
    expected_lengths = torch.where(live, (positions + 1) // ratio, 0).to(torch.int32)
    assert torch.equal(total_lengths, expected_lengths)

    # Every ratio-2 pair (2k, 2k+1) lies on the exact same logical page, owner rank, and local column.
    if ratio == 2:
        for k in range(0, 512):
            p0, p1 = 2 * k, 2 * k + 1
            for rank in range(world_size):
                assert owners_by_rank[rank][p0].item() == owners_by_rank[rank][p1].item()
                assert cols_by_rank[rank][p0].item() == cols_by_rank[rank][p1].item()


@pytest.mark.parametrize("world_size", (2, 4))
@pytest.mark.parametrize("page_records", (64, 128))
def test_pack_and_merge_filter_local_top512_exact_global_parity(world_size: int, page_records: int):
    gen = torch.Generator().manual_seed(1000 + world_size * 10 + page_records)
    rows = 5
    topk = ds41_dcp.DCP_TOPK

    # Construct 5 diverse rows:
    # row 0: dense full 512 per rank, random FP32 scores
    # row 1: heavy score ties across ranks (verifies deterministic smallest global_rec tie-break)
    # row 2: sparse total (< 512 records across all ranks)
    # row 3: one rank owns 100% of records, other ranks completely empty (-1 / -inf)
    # row 4: negative finite scores, -0.0 / +0.0, and NaN invalid entries
    local_indices_per_rank = []
    local_scores_per_rank = []
    global_candidates_per_row: list[list[tuple[float, int]]] = [[] for _ in range(rows)]

    for rank in range(world_size):
        idx = torch.full((rows, topk), -1, dtype=torch.int32)
        sc = torch.full((rows, topk), float("-inf"), dtype=torch.float32)

        # Row 0: distinct local records with random scores
        perm0 = torch.randperm(topk * 3, generator=gen)[:topk].to(torch.int32)
        sc0 = torch.randn((topk,), generator=gen, dtype=torch.float32)
        idx[0] = perm0
        sc[0] = sc0

        # Row 1: tied quantized scores in {-1.0, 0.0, 1.0, 2.0}
        perm1 = torch.arange(topk, dtype=torch.int32)
        sc1 = torch.randint(-1, 3, (topk,), generator=gen).to(torch.float32)
        idx[1] = perm1
        sc[1] = sc1

        # Row 2: sparse (40 valid records per rank)
        n_sparse = 40
        idx[2, :n_sparse] = torch.arange(n_sparse, dtype=torch.int32) * 2
        sc[2, :n_sparse] = torch.linspace(-5.0, 5.0, n_sparse) + 0.1 * rank

        # Row 3: only rank == (world_size - 1) has records
        if rank == world_size - 1:
            idx[3, :100] = torch.arange(100, dtype=torch.int32)
            sc[3, :100] = torch.linspace(1.0, 10.0, 100)

        # Row 4: negative scores, +/-0.0, and NaNs that must be ignored
        idx[4, :200] = torch.arange(200, dtype=torch.int32)
        sc[4, :200] = torch.linspace(-10.0, 0.0, 200)
        sc[4, 199] = -0.0 if rank % 2 else 0.0
        sc[4, 5:10] = float("nan")

        local_indices_per_rank.append(idx)
        local_scores_per_rank.append(sc)
        for r in range(rows):
            for j in range(topk):
                lrec = int(idx[r, j].item())
                val = float(sc[r, j].item())
                if lrec >= 0 and not math.isnan(val):
                    grec = ((lrec // page_records) * world_size + rank) * page_records + (lrec % page_records)
                    global_candidates_per_row[r].append((val, grec))

    packed_per_rank = [
        ds41_dcp.pack_top512_candidates(
            local_indices_per_rank[r],
            local_scores_per_rank[r],
            torch.tensor([r], dtype=torch.int64),
            world_size=world_size,
            page_records=page_records,
        )
        for r in range(world_size)
    ]
    gathered = torch.cat(packed_per_rank, dim=1)

    merged_by_rank = [
        ds41_dcp.merge_filter_local_top512(
            gathered,
            torch.tensor([r], dtype=torch.int64),
            world_size=world_size,
            page_records=page_records,
        )
        for r in range(world_size)
    ]

    for r in range(rows):
        expected_pairs = sorted(
            global_candidates_per_row[r],
            key=lambda item: (-item[0], item[1]),
        )[:topk]
        expected_gids = {gid for _, gid in expected_pairs}

        recovered_gids: list[int] = []
        total_count = 0
        for rank in range(world_size):
            sel, cnt = merged_by_rank[rank]
            c = int(cnt[r].item())
            total_count += c
            row_sel = sel[r]
            assert (row_sel[:c] >= 0).all()
            assert (row_sel[c:] == -1).all()
            for lrec in row_sel[:c].tolist():
                grec = ((lrec // page_records) * world_size + rank) * page_records + (lrec % page_records)
                recovered_gids.append(grec)

        assert total_count == len(expected_gids)
        assert len(recovered_gids) == len(set(recovered_gids))
        assert set(recovered_gids) == expected_gids
    # Specifically confirm empty ranks on row 3 get exact count == 0
    for rank in range(world_size - 1):
        assert int(merged_by_rank[rank][1][3].item()) == 0


def test_shifted_sink_rank0_swa_and_lse_combine_exact_attention_parity():
    torch.manual_seed(42)
    world_size = 4
    heads = 64
    head_dim = 32
    scale = head_dim ** -0.5

    q = torch.randn((heads, head_dim), dtype=torch.float32)
    sink = torch.randn((heads,), dtype=torch.float32) * 2.0
    shifted_sink = ds41_dcp.shifted_attention_sink(sink, world_size)

    def _ref_attention(kv_swa: torch.Tensor, kv_global: torch.Tensor) -> torch.Tensor:
        keys = torch.cat((kv_swa, kv_global), dim=0)
        if keys.shape[0] == 0:
            return torch.zeros((heads, head_dim), dtype=torch.float32)
        logits = (q @ keys.T) * scale
        lse_kv = torch.logsumexp(logits, dim=-1)
        lse_tot = torch.logaddexp(lse_kv, sink)
        weights = torch.exp(logits - lse_tot[:, None])
        return weights @ keys

    def _dcp_attention(kv_swa: torch.Tensor, shards_global: list[torch.Tensor]) -> torch.Tensor:
        partials = []
        lses = []
        for rank in range(world_size):
            win_len = ds41_dcp.sharded_swa_lengths(
                torch.tensor([kv_swa.shape[0]], dtype=torch.int32),
                torch.tensor([rank], dtype=torch.int64),
            ).item()
            parts = []
            if win_len > 0:
                parts.append(kv_swa[:win_len])
            if shards_global[rank].shape[0] > 0:
                parts.append(shards_global[rank])
            if parts:
                keys = torch.cat(parts, dim=0)
                logits = (q @ keys.T) * scale
                lse_kv = torch.logsumexp(logits, dim=-1)
                lse_r = torch.logaddexp(lse_kv, shifted_sink)
                out_r = torch.exp(logits - lse_r[:, None]) @ keys
            else:
                # Empty shard: attention over empty KV + shifted_sink yields out=0, lse=shifted_sink.
                lse_r = shifted_sink.clone()
                out_r = torch.zeros((heads, head_dim), dtype=torch.float32)
            partials.append(out_r)
            lses.append(lse_r)
        # Exact natural-log LSE reduce-scatter merge across all W ranks.
        lse_stack = torch.stack(lses, dim=0)  # [W, H]
        out_stack = torch.stack(partials, dim=0)  # [W, H, D]
        lse_global = torch.logsumexp(lse_stack, dim=0)  # [H]
        w = torch.exp(lse_stack - lse_global[None, :])  # [W, H]
        return (w[:, :, None] * out_stack).sum(dim=0)

    kv_swa = torch.randn((37, head_dim), dtype=torch.float32)
    # Case 1: all 4 ranks have global winners
    shards_full = [torch.randn((n, head_dim), dtype=torch.float32) for n in (12, 19, 7, 25)]
    ref1 = _ref_attention(kv_swa, torch.cat(shards_full, dim=0))
    got1 = _dcp_attention(kv_swa, shards_full)
    assert (ref1 - got1).abs().max().item() < 1e-5

    # Case 2: uneven shards where ranks 1 and 3 have 0 global winners (empty shards!)
    shards_empty = [
        torch.randn((15, head_dim), dtype=torch.float32),
        torch.empty((0, head_dim), dtype=torch.float32),
        torch.randn((9, head_dim), dtype=torch.float32),
        torch.empty((0, head_dim), dtype=torch.float32),
    ]
    ref2 = _ref_attention(kv_swa, torch.cat(shards_empty, dim=0))
    got2 = _dcp_attention(kv_swa, shards_empty)
    assert (ref2 - got2).abs().max().item() < 1e-5

    # Case 3: SWA-only (zero global KV on every rank)
    shards_zero = [torch.empty((0, head_dim), dtype=torch.float32) for _ in range(world_size)]
    ref3 = _ref_attention(kv_swa, torch.empty((0, head_dim), dtype=torch.float32))
    got3 = _dcp_attention(kv_swa, shards_zero)
    assert (ref3 - got3).abs().max().item() < 1e-5


def test_paged_batch_sharded_page_table_validation(monkeypatch):
    class _StubTokenState:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self):
            return self

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(paged_batch_mod, "PreparedTokenState", _StubTokenState)
    device = torch.device("cpu")
    world = 4
    blocks = 8  # Supports up to 8 * 4 * 128 = 4096 tokens when sharded across 4 ranks.
    cap = 4
    pool = SimpleNamespace(memory_capacity=torch.tensor([16, 64], dtype=torch.int64, device=device))

    for rank in range(world):
        rank_tensor = torch.tensor([rank], dtype=torch.int64, device=device)
        requests = DeviceRequestState.allocate(device, vocab_size=1024, capacity=cap)
        inputs = BatchInputs.allocate(1, blocks, device, capacity=cap)
        meta = Metadata.allocate(1, 1, blocks, device)

        # Reject prefill mode with sharded_world > 1
        with pytest.raises(ValueError, match="requires decode mode"):
            PreparedBatch(
                inputs, requests, meta, mode="prefill", shard=TensorParallelShard(rank, world),
                pool=pool, sharded_world=world, shard_rank=rank_tensor,
            )

        batch = PreparedBatch(
            inputs, requests, meta, mode="decode", shard=TensorParallelShard(rank, world),
            pool=pool, sharded_world=world, shard_rank=rank_tensor,
        )

        # Slot 0 active, at pos=512 (end=513 -> total_pages=5 -> rank 0 needs 2 pages, ranks 1..3 need 1 page)
        requests.generation[0] = 7
        requests.status[0] = RUNNING
        requests.consumed_tokens[0] = 512
        requests.pending_token[0] = 42
        inputs.row_slot_ids[0] = 0
        inputs.row_generations[0] = 7
        inputs.live_rows[0] = 1
        inputs.request_state_rows[0, 0] = 1
        inputs.page_tables.fill_(-1)

        needed = (5 + world - 1 - rank) // world
        for col in range(needed):
            inputs.page_tables[0, col] = 10 + col
        val, present = batch.validate()
        assert bool(present[0].item()) is True
        assert val[0, 0].item() == 0.0  # Exact local pages pass with -1 trailing columns

        # Removing the last required local page fails validation closed.
        inputs.page_tables[0, needed - 1] = -1
        val_missing, _ = batch.validate()
        assert val_missing[0, 0].item() == 1.0

        # Context exceeding blocks * 128 (=1024) but <= blocks * world * 128 (=4096) passes with full local pages.
        requests.consumed_tokens[0] = 4095  # end = 4096 -> total_pages = 32 -> every rank needs 8 == blocks
        for col in range(blocks):
            inputs.page_tables[0, col] = col
        val_long, _ = batch.validate()
        assert val_long[0, 0].item() == 0.0

        # Exceeding blocks * world * 128 fails uniformly on ALL ranks.
        requests.consumed_tokens[0] = 4096  # end = 4097 > 4096
        val_oob, _ = batch.validate()
        assert val_oob[0, 0].item() == 1.0


def test_dcp_decode_context_guards():
    rank_ok = torch.tensor([0], dtype=torch.int64)
    dummy = object()
    ctx = ds41_dcp.DcpDecodeContext(
        world_size=4,
        rank=0,
        rank_index=rank_ok,
        head_exchange=dummy,
        candidate_exchange=dummy,
        coordinator=dummy,
        layer_sinks=(torch.zeros(64, dtype=torch.float32),),
        max_tokens=64,
    )
    assert ctx.heads_per_rank == 16
    assert ctx.layer_sink(0).shape == (64,)

    with pytest.raises(ValueError, match="world_size in"):
        ds41_dcp.DcpDecodeContext(
            world_size=8, rank=0, rank_index=rank_ok, head_exchange=dummy,
            candidate_exchange=dummy, coordinator=dummy, layer_sinks=(), max_tokens=64,
        )
    with pytest.raises(ValueError, match="rank_index"):
        ds41_dcp.DcpDecodeContext(
            world_size=4, rank=0, rank_index=torch.tensor([0], dtype=torch.int32),
            head_exchange=dummy, candidate_exchange=dummy, coordinator=dummy,
            layer_sinks=(), max_tokens=64,
        )


def test_three_catalog_split_proposal_storage_aliasing_forms_complete_clique():
    from hyperflare_recipes.components.packed_speculation import SplitProposalStorage

    device = torch.device("cpu")
    storages: list[SplitProposalStorage] = []
    wide = ds41_bootstrap._allocate_split_proposal_storage(
        SplitProposalStorage,
        max_batch=16,
        max_width=6,
        vocab_shard=128,
        device=device,
        probability_dtype=torch.bfloat16,
        scale_blocks=4,
        existing_storages=storages,
    )
    storages.append(wide)
    narrow = ds41_bootstrap._allocate_split_proposal_storage(
        SplitProposalStorage,
        max_batch=8,
        max_width=6,
        vocab_shard=128,
        device=device,
        probability_dtype=torch.bfloat16,
        scale_blocks=4,
        existing_storages=storages,
    )
    storages.append(narrow)
    dcp = ds41_bootstrap._allocate_split_proposal_storage(
        SplitProposalStorage,
        max_batch=4,
        max_width=6,
        vocab_shard=128,
        device=device,
        probability_dtype=torch.bfloat16,
        scale_blocks=4,
        existing_storages=storages,
    )
    storages.append(dcp)

    # All three catalogs alias the exact same backing storage (0 extra probability/scale VRAM).
    assert narrow.probabilities.data_ptr() == wide.probabilities.data_ptr()
    assert dcp.probabilities.data_ptr() == wide.probabilities.data_ptr()
    assert narrow.probability_block_scales.data_ptr() == wide.probability_block_scales.data_ptr()
    assert dcp.probability_block_scales.data_ptr() == wide.probability_block_scales.data_ptr()

    # Complete 3-clique: every catalog invalidates both siblings (including narrow <-> dcp).
    assert any(t is narrow.proposal_batch for t in wide.aliased_proposal_batches)
    assert any(t is dcp.proposal_batch for t in wide.aliased_proposal_batches)
    assert any(t is wide.proposal_batch for t in narrow.aliased_proposal_batches)
    assert any(t is dcp.proposal_batch for t in narrow.aliased_proposal_batches)
    assert any(t is wide.proposal_batch for t in dcp.aliased_proposal_batches)
    assert any(t is narrow.proposal_batch for t in dcp.aliased_proposal_batches)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for live_tokens_gating and narrow local_full_projection on PreparedEngram."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41 import engram as ds41_engram


class _FakeDmaRuntime:
    shard_capacity = 1024 * 6144 * 2
    max_bytes = 1024 * 6144 * 2


def _make_engram_env(
    monkeypatch,
    *,
    tokens: int,
    world: int,
    live: int,
    local_full: bool = False,
    use_all_gather: bool = False,
    row_shard=None,
    row_shard_indices=None,
    proj_supports_live_tokens: bool = True,
    inject_dead_nan: bool = False,
):
    from b12x.comm import pcie

    if use_all_gather:
        monkeypatch.setattr(pcie, "DmaAllReduce", _FakeDmaRuntime)

    proj_init_kwargs: list[dict] = []
    proj_weights_used: list[object] = []
    proj_call_live: list[torch.Tensor | None] = []

    class _FakeLookup:
        def __init__(self, *args, **kwargs):
            self.output_tokens = args[1].shape[0]
            self.output_cols = args[1].shape[1]

        def functional(self, *, session):
            return self

        def __call__(self, source, live_count):
            return torch.ones(
                (self.output_tokens, self.output_cols), dtype=torch.bfloat16
            )

    class _FakeAllGather:
        def __init__(self, src, dst, **kwargs):
            self.dst_shape = tuple(dst.shape)

        def functional(self, *, session):
            return self

        def __call__(self, x):
            return torch.ones(self.dst_shape, dtype=x.dtype)

    class _FakeAllReduce:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session):
            return self

        def __call__(self, x):
            return x

    class _FakeProjWithLive:
        def __init__(
            self,
            source,
            weight,
            output,
            *,
            live_tokens_gating: bool = False,
            benchmark_live_tokens: int | None = None,
            **kwargs,
        ):
            self.in_rows = source.shape[0]
            self.live_tokens_gating = bool(
                live_tokens_gating and proj_supports_live_tokens
            )
            proj_weights_used.append(weight)
            proj_init_kwargs.append(
                {
                    "live_tokens_gating": live_tokens_gating,
                    "benchmark_live_tokens": benchmark_live_tokens,
                    **kwargs,
                }
            )

        def functional(self, *, session):
            return self

        def __call__(self, x, live_tokens=None):
            assert x.shape[0] == self.in_rows
            proj_call_live.append(None if live_tokens is None else live_tokens.clone())
            out = torch.ones((x.shape[0], 25600), dtype=torch.bfloat16)
            if inject_dead_nan and live_tokens is not None:
                n_live = int(live_tokens.item())
                out[n_live:] = float("nan")
            return out

    class _FakeProjLegacy:
        def __init__(self, source, weight, output, **kwargs):
            self.in_rows = source.shape[0]
            proj_weights_used.append(weight)
            proj_init_kwargs.append(dict(kwargs))

        def functional(self, *, session):
            return self

        def __call__(self, x):
            assert x.shape[0] == self.in_rows
            proj_call_live.append(None)
            return torch.ones((x.shape[0], 25600), dtype=torch.bfloat16)

    def _fake_run_engram_mix(src, projected, norm_w, *, eps, plan, out, token_mask):
        # Mirrors _EngramMix's NaN-safe early mask exit: never read projected[t] when token_mask[t] is False.
        out.copy_(src)
        if bool(token_mask.any()):
            out[token_mask] = src[token_mask] + projected[token_mask, : src.shape[1]]

    monkeypatch.setattr(ds41_engram, "PreparedEngramLookup", _FakeLookup)
    monkeypatch.setattr(
        ds41_engram,
        "QuantizedProjection",
        _FakeProjWithLive if proj_supports_live_tokens else _FakeProjLegacy,
    )
    monkeypatch.setattr(ds41_engram, "PreparedAllGather", _FakeAllGather)
    monkeypatch.setattr(ds41_engram, "PreparedAllToAll", None)
    monkeypatch.setattr(ds41_engram, "PreparedChunkedAllReduce", _FakeAllReduce)
    monkeypatch.setattr(
        ds41_engram, "readiness_barrier", lambda *a, **kw: None, raising=False
    )
    monkeypatch.setattr(
        "hyperflare_recipes.components.collectives.readiness_barrier",
        lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        ds41_engram.hyperconnection,
        "plan",
        lambda *a, **kw: SimpleNamespace(request=lambda **k: None),
    )
    monkeypatch.setattr(
        ds41_engram.hyperconnection, "run_engram_mix", _fake_run_engram_mix
    )
    monkeypatch.setattr(ds41_engram, "declare", lambda *a, **kw: None)

    tables = SimpleNamespace(
        shard=SimpleNamespace(world_size=world, rank=0),
        columns=torch.arange(6144 // world, dtype=torch.int64),
        inputs={
            1: SimpleNamespace(hashes=torch.zeros((tokens, 24), dtype=torch.int64))
        },
        token_map=(),
        geometry=None,
        readiness_runtime=None,
    )
    pool = SimpleNamespace(config=SimpleNamespace(text={"rms_norm_eps": 1e-20}))
    weights = {
        "projection": "sharded_or_unsharded_proj",
        "weight": torch.ones((4, 5120), dtype=torch.bfloat16),
    }
    if local_full:
        weights["projection_full_local"] = "narrow_local_full_proj"
    if use_all_gather:
        weights["projection_full"] = "gathered_full_proj"

    positions = torch.full((tokens,), -1, dtype=torch.int64)
    positions[:live] = torch.arange(live, dtype=torch.int64)
    metadata = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        positions=positions,
        live_counts=torch.tensor([live, 1], dtype=torch.int32),
    )

    if row_shard_indices is not None:
        mix_rows = int(row_shard_indices.numel())
        scratch = ds41_engram.EngramScratch.allocate(
            mix_rows, torch.device("cpu"), world=1
        )
    elif row_shard is not None:
        mix_rows = 2 * row_shard[2] if len(row_shard) == 3 else row_shard[1]
        scratch = ds41_engram.EngramScratch.allocate(
            tokens, torch.device("cpu"), world=world
        )
    else:
        mix_rows = tokens
        scratch = ds41_engram.EngramScratch.allocate(
            tokens, torch.device("cpu"), world=world
        )

    src = torch.ones((mix_rows, 4, 5120), dtype=torch.bfloat16)
    runtime = _FakeDmaRuntime() if use_all_gather else (object() if world > 1 else None)
    eng = ds41_engram.PreparedEngram(
        1,
        weights,
        tables,
        src,
        torch.zeros_like(src),
        metadata,
        pool,
        scratch=scratch,
        session=None,
        name="engram",
        workspace=None,
        runtime=runtime,
        row_shard=row_shard,
        row_shard_indices=row_shard_indices,
        examples={} if row_shard_indices is not None else None,
    )
    return eng, src, metadata, proj_init_kwargs, proj_call_live, proj_weights_used


@pytest.mark.parametrize(
    ("tokens", "world", "live", "local_full"),
    [
        (65, 1, 20, False),
        (65, 4, 20, True),
        (96, 1, 41, False),
        (128, 4, 40, True),
        (192, 4, 41, True),
        (512, 4, 127, True),
        (256, 1, 73, False),
        (512, 1, 130, False),
    ],
)
def test_engram_projection_enables_live_tokens_gating_above_64_tokens(
    monkeypatch, tokens, world, live, local_full
):
    eng, src, metadata, init_kwargs, call_live, _ = _make_engram_env(
        monkeypatch,
        tokens=tokens,
        world=world,
        live=live,
        local_full=local_full,
        inject_dead_nan=True,
    )
    assert init_kwargs[0]["live_tokens_gating"] is True
    expected_benchmark = (
        min(tokens, max(1, (tokens * 2) // 3))
        if tokens <= 128
        else max(128, (tokens * 2) // 3)
    )
    assert init_kwargs[0]["benchmark_live_tokens"] == expected_benchmark
    assert init_kwargs[0]["benchmark_live_tokens"] <= tokens
    assert eng.projection_live_tokens_gating is True

    out = eng(src, metadata)
    assert len(call_live) == 1
    assert call_live[0] is not None
    assert tuple(call_live[0].shape) == (1,)
    assert int(call_live[0].item()) == live
    assert torch.isfinite(out).all()
    assert torch.equal(out[:live], torch.full_like(out[:live], 2.0))
    assert torch.equal(out[live:], torch.ones_like(out[live:]))


@pytest.mark.parametrize(
    ("tokens", "world", "live", "local_full", "use_all_gather"),
    [
        # Single 64-row M-tile shapes (<= 64) skip gemm_live compilation.
        (64, 1, 40, False, False),
        (64, 4, 40, True, False),
        # Sharded all-reduce path must keep all rows of self.partial initialized.
        (256, 4, 64, False, False),
        # Sharded all-gather path avoids unused gemm_live compiles for overlapped callers.
        (512, 4, 127, False, True),
    ],
)
def test_engram_projection_disables_live_tokens_gating_for_small_or_sharded_collective_paths(
    monkeypatch, tokens, world, live, local_full, use_all_gather
):
    eng, src, metadata, init_kwargs, call_live, _ = _make_engram_env(
        monkeypatch,
        tokens=tokens,
        world=world,
        live=live,
        local_full=local_full,
        use_all_gather=use_all_gather,
    )
    assert init_kwargs[0]["live_tokens_gating"] is False
    assert init_kwargs[0]["benchmark_live_tokens"] is None
    assert eng.projection_live_tokens_gating is False
    eng(src, metadata)
    assert call_live == [None]


def test_engram_projection_disables_live_tokens_gating_for_row_shards(monkeypatch):
    # Explicit row_shard_indices (CP-EP unsharded tables)
    idx = torch.tensor([0, 1, 8, 9], dtype=torch.int64)
    eng_idx, src_idx, meta_idx, init_idx, calls_idx, _ = _make_engram_env(
        monkeypatch, tokens=256, world=1, live=64, row_shard_indices=idx
    )
    assert init_idx[0]["live_tokens_gating"] is False
    assert eng_idx.projection_live_tokens_gating is False
    eng_idx(src_idx, meta_idx)
    assert calls_idx == [None]

    # Tuple row_shard=(rank, half_tokens, shard_rows) (DMA all-gather / A2A)
    eng_rs, src_rs, meta_rs, init_rs, calls_rs, _ = _make_engram_env(
        monkeypatch,
        tokens=512,
        world=4,
        live=100,
        use_all_gather=True,
        row_shard=(1, 256, 64),
    )
    assert init_rs[0]["live_tokens_gating"] is False
    assert eng_rs.projection_live_tokens_gating is False
    eng_rs(src_rs, meta_rs)
    assert calls_rs == [None]


def test_narrow_engram_local_full_projection_boundary_23_vs_24(monkeypatch):
    # Direct PreparedEngram runtime wiring test at the 23 vs 24 token gate (recipes#219 rev 9452 NOTE 2).
    eng_23, src_23, meta_23, _, _, weights_23 = _make_engram_env(
        monkeypatch, tokens=23, world=4, live=10, local_full=True
    )
    assert eng_23.local_full_projection is False
    assert eng_23.reduce is not None
    assert weights_23 == ["sharded_or_unsharded_proj"]
    eng_23(src_23, meta_23)

    eng_24, src_24, meta_24, _, _, weights_24 = _make_engram_env(
        monkeypatch, tokens=24, world=4, live=10, local_full=True
    )
    assert eng_24.local_full_projection is True
    assert eng_24.reduce is None
    assert weights_24 == ["narrow_local_full_proj"]
    eng_24(src_24, meta_24)


def test_engram_projection_legacy_mock_without_live_tokens_stays_compatible(
    monkeypatch,
):
    eng, src, metadata, init_kwargs, call_live, _ = _make_engram_env(
        monkeypatch,
        tokens=256,
        world=4,
        live=73,
        local_full=True,
        proj_supports_live_tokens=False,
    )
    assert eng.projection_live_tokens_gating is False
    eng(src, metadata)
    assert call_live == [None]

    class _StrictLegacyProj:
        def __init__(
            self,
            source,
            weight,
            output,
            *,
            session,
            name,
            workspace,
            activation_mode,
            examples,
            example_role,
        ):
            self.in_rows = source.shape[0]

        def functional(self, *, session):
            return self

        def __call__(self, x):
            return torch.ones((x.shape[0], 25600), dtype=torch.bfloat16)

    monkeypatch.setattr(ds41_engram, "QuantizedProjection", _StrictLegacyProj)
    assert ds41_engram._accepts_kwarg(_StrictLegacyProj, "live_tokens_gating") is False
    assert (
        ds41_engram._accepts_kwarg(_StrictLegacyProj, "benchmark_live_tokens") is False
    )
    assert ds41_engram._accepts_kwarg(lambda x, **kw: x, "live_tokens_gating") is True

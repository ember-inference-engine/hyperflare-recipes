# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for non-VP DSpark context overlap, quantized draft-head live_tokens gating,
PreparedContext live_tokens forwarding, and inactive-row skips in Markov/normalization kernels.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import torch


def test_non_vp_parallel_draft_prepare_enables_context_overlap_and_fallback(monkeypatch) -> None:
    """DP-EP Wide (non-VP) verify rounds wire overlap_context / overlap_context_main in prepare()."""
    from hyperflare_recipes.components import parallel_draft as pd_mod

    def _make_round(*, can_overlap: bool, can_overlap_main: bool):
        seen_runtimes: list[tuple] = []

        class _FakeContext:
            def can_overlap_with(self, *other_runtimes):
                seen_runtimes.append(other_runtimes)
                return can_overlap

            def can_overlap_main(self):
                return can_overlap_main

            def functional(self):
                return self

        class _FakeOp:
            def prepare(self):
                return None

            def functional(self, **kwargs):
                return self

        class _FakeTarget(_FakeOp):
            def __init__(self, *args, **kwargs):
                self.probabilities = torch.zeros((2, 2, 16), dtype=torch.float32)
                self.valid = torch.ones((2, 2), dtype=torch.bool)

        class _FakeVerify(_FakeOp):
            def __init__(self, *args, **kwargs):
                self.output = SimpleNamespace(emitted_count=torch.ones((2,), dtype=torch.int32))

        class _FakeCommit(_FakeOp):
            def __init__(self, *args, **kwargs):
                self.logprobs = None

        monkeypatch.setattr(pd_mod, "PreparedSpeculativeDistributions", _FakeTarget)
        monkeypatch.setattr(pd_mod, "PreparedStochasticVerification", _FakeVerify)
        monkeypatch.setattr(pd_mod, "PreparedSpeculativeCommit", _FakeCommit)
        monkeypatch.setattr(pd_mod, "prepare_sampling_broadcasts", lambda *args, **kwargs: None)

        r = pd_mod.PreparedParallelDraftRound.__new__(pd_mod.PreparedParallelDraftRound)
        r.operations = None
        r.name = "wide_verify"
        r.batch = 2
        r.width = 2
        r.target_token_capacity = 4
        r.vocabulary_parallel = False
        r.sparse_verification = False
        r.proposal_only = False
        r.generate_proposals = False
        r.use_compact_target_logits = False
        r.target_chunk_batch = None
        r.packed_grammar_mask = None
        r.block_scaled_probabilities = False
        r.reported_verification_width = 2
        r.verification_dummy = None
        r.draft = None
        r.selector = None
        r.shortlisted_selector = None
        r.markov = None
        r.full_proposal = None
        r.proposal_block = None
        r.staged_logprobs = None
        r.validator = _FakeOp()
        r.validation = _FakeOp()
        r.context = _FakeContext()
        r.probabilities = torch.zeros((2, 1, 16), dtype=torch.float32)
        r.drafts = torch.zeros((2, 1), dtype=torch.int64)
        r.valid = torch.ones((2, 1), dtype=torch.bool)
        r.candidates = torch.zeros((2, 2), dtype=torch.int64)
        r.decoder = SimpleNamespace(
            scratch=SimpleNamespace(logits=torch.zeros((4, 16), dtype=torch.float32)),
            release_outputs=lambda: None,
        )
        r.owner = SimpleNamespace(
            requests=SimpleNamespace(histogram=torch.zeros((1,), dtype=torch.int32), vocab_size=16),
            weights=SimpleNamespace(draft=SimpleNamespace(markov_head=None)),
            inputs=SimpleNamespace(
                row_slot_ids=torch.zeros((2,), dtype=torch.int32),
                row_generations=torch.zeros((2,), dtype=torch.int64),
                live_rows=torch.tensor([2], dtype=torch.int32),
                query_lengths=torch.full((2,), 2, dtype=torch.int32),
            ),
            collectives={"runtime": None, "vocabulary_runtime": None, "coordinator": None},
            sampling_runtime=None,
            logprob_runtime=None,
            result_runtime=None,
            rng=None,
            completion=None,
            frame=None,
            sequence=None,
            session=None,
        )
        r.prepare()
        return r, seen_runtimes

    r_full, seen = _make_round(can_overlap=True, can_overlap_main=True)
    assert r_full.overlap_context is True
    assert r_full.overlap_context_main is False
    assert len(seen) == 1 and len(seen[0]) == 6

    r_main, _ = _make_round(can_overlap=False, can_overlap_main=True)
    assert r_main.overlap_context is False
    assert r_main.overlap_context_main is True

    r_sync, _ = _make_round(can_overlap=False, can_overlap_main=False)
    assert r_sync.overlap_context is False
    assert r_sync.overlap_context_main is False


def test_deepseek41_draft_head_live_tokens_gating_allows_quantized_heads(monkeypatch) -> None:
    """PreparedDraft enables live_tokens_gating for BF16 and MXFP8/NVFP4 draft heads, but not TensorFP8."""
    from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight
    from hyperflare_recipes.recipes.deepseek41 import dspark as ds_dspark

    seen_calls: list[dict] = []

    class _FakeVocabProj:
        def __init__(self, *args, **kwargs):
            seen_calls.append(kwargs)

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(ds_dspark, "PreparedVocabularyProjection", _FakeVocabProj)
    monkeypatch.setattr(ds_dspark, "draft_head_activation_mode", lambda head: "a16")
    monkeypatch.setattr(ds_dspark, "register_finalizer", lambda session, fn: None)

    class _FakeQuantizedHead:
        out_features = 32
        in_features = 16

    def _build_draft(head_weight, *, rows: int):
        seen_calls.clear()
        backbone = ds_dspark.PreparedDraft.__new__(ds_dspark.PreparedDraft)
        backbone.head_hidden_shape = (rows, 16)
        backbone.embedding = None
        backbone.window_metadata = None
        backbone.layers = ()
        weights = SimpleNamespace(
            shard=SimpleNamespace(world_size=1, rank=0),
            head=head_weight,
            draft=SimpleNamespace(draft_head=head_weight),
        )
        backbone.weights = weights
        scratch = SimpleNamespace(
            hidden=torch.zeros((rows, 16), dtype=torch.bfloat16),
            local_logits=torch.zeros((rows, 32), dtype=torch.bfloat16),
            logits=torch.zeros((rows, 32), dtype=torch.bfloat16),
            embedding=torch.zeros((rows, 16), dtype=torch.bfloat16),
        )
        metadata = SimpleNamespace(
            live_counts=torch.tensor([rows, rows // 2], dtype=torch.int32),
            starts=torch.zeros((max(1, rows // 4),), dtype=torch.int64),
            positions=torch.zeros((rows,), dtype=torch.int64),
        )
        draft = ds_dspark.PreparedDraft(
            weights,
            scratch,
            metadata,
            None,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=None,
            name="draft",
            workspace=None,
            backbone=backbone,
        )
        return draft, seen_calls[-1]

    bf16_draft, bf16_kw = _build_draft(torch.zeros((32, 16), dtype=torch.bfloat16), rows=256)
    assert bf16_draft.head_live_tokens_gating is True
    assert bf16_kw.get("live_tokens_gating") is True
    assert bf16_kw.get("benchmark_live_tokens") == 170

    bf16_small_draft, bf16_small_kw = _build_draft(torch.zeros((32, 16), dtype=torch.bfloat16), rows=20)
    assert bf16_small_draft.head_live_tokens_gating is True
    assert bf16_small_kw.get("live_tokens_gating") is True
    assert bf16_small_kw.get("benchmark_live_tokens") == 13

    bf16_mid_draft, bf16_mid_kw = _build_draft(torch.zeros((32, 16), dtype=torch.bfloat16), rows=40)
    assert bf16_mid_draft.head_live_tokens_gating is False
    assert "live_tokens_gating" not in bf16_mid_kw

    bf16_128_draft, bf16_128_kw = _build_draft(torch.zeros((32, 16), dtype=torch.bfloat16), rows=128)
    assert bf16_128_draft.head_live_tokens_gating is False
    assert "live_tokens_gating" not in bf16_128_kw

    quant_draft, quant_kw = _build_draft(_FakeQuantizedHead(), rows=256)
    assert quant_draft.head_live_tokens_gating is True
    assert quant_kw.get("live_tokens_gating") is True
    assert quant_kw.get("benchmark_live_tokens") == 170

    fp8_weight = TensorFP8Weight.__new__(TensorFP8Weight)
    fp8_draft, fp8_kw = _build_draft(fp8_weight, rows=256)
    assert fp8_draft.head_live_tokens_gating is False
    assert "live_tokens_gating" not in fp8_kw

    mid_draft, mid_kw = _build_draft(_FakeQuantizedHead(), rows=128)
    assert mid_draft.head_live_tokens_gating is True
    assert mid_kw.get("live_tokens_gating") is True
    assert mid_kw.get("benchmark_live_tokens") == 85

    quant_40_draft, quant_40_kw = _build_draft(_FakeQuantizedHead(), rows=40)
    assert quant_40_draft.head_live_tokens_gating is True
    assert quant_40_kw.get("live_tokens_gating") is True
    assert quant_40_kw.get("benchmark_live_tokens") == 26

    small_draft, small_kw = _build_draft(_FakeQuantizedHead(), rows=8)
    assert small_draft.head_live_tokens_gating is False
    assert "live_tokens_gating" not in small_kw


def test_dspark_context_live_tokens_forwarding_and_async_snapshot_compat(monkeypatch) -> None:
    """PreparedContext forwards live_tokens when gated and preserves legacy signatures when off."""
    from hyperflare_recipes.components import collectives as collectives_mod
    from hyperflare_recipes.components import dspark as dspark_mod

    started: list[tuple] = []
    joined: list[tuple] = []
    snapped: list[torch.Tensor] = []

    monkeypatch.setattr(
        collectives_mod,
        "_materialize_async_input",
        lambda t: (snapped.append(t), t.clone())[1],
    )
    monkeypatch.setattr(dspark_mod, "_start_dspark_context", lambda *args: started.append(args))
    monkeypatch.setattr(dspark_mod, "_join_dspark_context", lambda *args: joined.append(args))

    ctx = dspark_mod.PreparedContext.__new__(dspark_mod.PreparedContext)
    ctx._overlap_supported = True
    ctx._overlap_buffer_layouts = [((4, 8), torch.bfloat16)]
    ctx._overlap_workspace_nbytes = 16
    ctx.stages = []
    ctx._gather_parts = []
    ctx._gather_starts = []
    ctx._gather_ends = []
    ctx._main_weights = (torch.empty(1), torch.empty(1))
    ctx._main_gain = None
    ctx._main_act_scale = None
    ctx._main_scale_kind = 0
    ctx._kv_weights = (torch.empty(1), torch.empty(1))
    ctx._kv_gain = None
    ctx._kv_act_scale = None
    ctx._kv_scale_kind = 0
    ctx.plans = (0, 1, 2)
    ctx.norm = SimpleNamespace(weight=torch.empty(1), eps=1e-6, zero_centered=False)
    ctx.kv_norm_weights = torch.empty(1)
    ctx.rotary = SimpleNamespace(frequencies={False: torch.empty(1)})
    ctx.eps = 1e-6
    ctx.stream_handle = 7
    ctx._main_live_tokens_gating = True
    ctx._kv_live_tokens_gating = True

    aux = torch.zeros((4, 8), dtype=torch.bfloat16)
    meta = SimpleNamespace(
        positions=torch.tensor([0, 1, -1, -1], dtype=torch.int64),
        starts=torch.zeros((1,), dtype=torch.int64),
        requests=torch.zeros((4,), dtype=torch.int64),
        state_rows=torch.zeros((1,), dtype=torch.int64),
        live_counts=torch.tensor([2, 1], dtype=torch.int32),
    )

    state = ctx.start_prepare(aux, meta)
    ctx.commit_prepared(state, torch.tensor([2], dtype=torch.int32), meta)
    # Two snapshots: positions and live_counts[:1].
    assert len(snapped) == 2
    assert len(started[0]) == 31
    assert started[0][29] is state[5]
    assert started[0][30] is state[5]
    assert len(joined[0]) == 8
    assert joined[0][7] is state[5]

    # When gating is disabled, preserve exact 29-arg start and 7-arg join with 1 snapshot.
    snapped.clear()
    started.clear()
    joined.clear()
    ctx._main_live_tokens_gating = False
    ctx._kv_live_tokens_gating = False
    state_off = ctx.start_prepare(aux, meta)
    ctx.commit_prepared(state_off, torch.tensor([2], dtype=torch.int32), meta)
    assert len(snapped) == 1
    assert len(started[0]) == 29
    assert len(joined[0]) == 7
    assert state_off[5] is None

    # Verify start_prepare_main / commit_prepared_main live_tokens forwarding & legacy signature parity.
    started_main: list[tuple] = []
    joined_main: list[tuple] = []
    kv_calls: list[dict] = []
    monkeypatch.setattr(dspark_mod, "_start_dspark_main_proj", lambda *args: started_main.append(args))
    monkeypatch.setattr(dspark_mod, "_join_dspark_main_proj", lambda *args: joined_main.append(args))

    ctx._main_overlap_supported = True
    ctx._main_output_layout = ((4, 8), torch.bfloat16)
    ctx._main_workspace_nbytes = 16
    ctx.gather = lambda x: x
    ctx.norm = lambda x: x
    ctx.context_projection = lambda x, **kw: (kv_calls.append(kw), x)[1]
    ctx._commit_kv = lambda kv, positions, slots: None

    snapped.clear()
    ctx._main_live_tokens_gating = True
    ctx._kv_live_tokens_gating = True
    state_main = ctx.start_prepare_main(aux, meta)
    ctx.commit_prepared_main(state_main, torch.tensor([2], dtype=torch.int32), meta)
    assert len(snapped) == 1
    assert len(state_main) == 4
    assert len(started_main[0]) == 11 and started_main[0][10] is state_main[3]
    assert len(joined_main[0]) == 7 and joined_main[0][6] is state_main[3]
    assert len(kv_calls) == 1 and kv_calls[0].get("live_tokens") is not None

    snapped.clear()
    started_main.clear()
    joined_main.clear()
    kv_calls.clear()
    state_main_legacy = ctx.start_prepare_main(aux)
    ctx.commit_prepared_main(state_main_legacy, torch.tensor([2], dtype=torch.int32), meta)
    assert len(snapped) == 0
    assert len(state_main_legacy) == 3
    assert len(started_main[0]) == 10
    assert len(joined_main[0]) == 6


def test_probability_normalization_and_markov_kernel_signatures() -> None:
    """Optional Valid arguments keep legacy positional kernel calls backwards-compatible."""
    from hyperflare_recipes.components import markov_sampling as ms_mod
    from hyperflare_recipes.components import probability_normalization as pn_mod

    maxima_params = list(inspect.signature(pn_mod._maxima.fn).parameters.values())
    assert maxima_params[-2].name == "Valid" and maxima_params[-2].default is None
    assert maxima_params[-1].name == "HAS_VALID" and maxima_params[-1].default is False

    filter_params = list(inspect.signature(pn_mod._filter.fn).parameters.values())
    assert filter_params[-2].name == "Valid" and filter_params[-2].default is None
    assert filter_params[-1].name == "HAS_VALID" and filter_params[-1].default is False

    # Verify live_rows gating guards exist in all updated Markov step/reduce/resolve kernels.
    for fn in (
        ms_mod._resolve_prev_kernel,
        ms_mod._reduce_lse_kernel,
        ms_mod._markov_step_batched,
        ms_mod._markov_step_batched4,
        ms_mod._markov_step_batched8,
        ms_mod._markov_step,
        ms_mod._normalize,
    ):
        src = inspect.getsource(fn.fn)
        assert "live_rows = tl.where((raw_live >= 0) & (raw_live <= BATCH), raw_live, 0)" in src


def test_prepared_context_and_draft_skip_live_tokens_kwargs_for_strict_mock_projections(monkeypatch) -> None:
    """Strict monkeypatched projection doubles without live_tokens_gating kwargs still work cleanly."""
    from hyperflare_recipes.components import dspark as dspark_mod
    from hyperflare_recipes.recipes.deepseek41 import dspark as ds_dspark

    seen_context_calls: list[dict] = []

    class _StrictLinearProjection:
        def __init__(self, source, weight, output, *, session, name, workspace, activation_mode="auto"):
            seen_context_calls.append({"name": name, "rows": source.shape[0], "activation_mode": activation_mode})

        def functional(self, *, session):
            return self

        def __call__(self, source):
            return source

    class _GatedLinearProjection:
        def __init__(
            self,
            source,
            weight,
            output,
            *,
            session,
            name,
            workspace,
            activation_mode="auto",
            live_tokens_gating=False,
            benchmark_live_tokens=None,
        ):
            self.live_tokens_gating = bool(live_tokens_gating)
            seen_context_calls.append(
                {
                    "name": name,
                    "live_tokens_gating": live_tokens_gating,
                    "benchmark_live_tokens": benchmark_live_tokens,
                }
            )

        def functional(self, *, session):
            return self

        def __call__(self, source, *, live_tokens=None):
            return source

    class _NoopNorm:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

    class _NoopRotary:
        def __init__(self, config, device):
            pass

    class _NoopWriter:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session):
            return self

    monkeypatch.setattr(dspark_mod, "PreparedRMSNorm", _NoopNorm)
    monkeypatch.setattr(dspark_mod, "Rotary", _NoopRotary)
    monkeypatch.setattr(dspark_mod, "PreparedCompressedCacheWriter", _NoopWriter)

    weights = SimpleNamespace(
        config=SimpleNamespace(text={"hidden_size": 16, "rms_norm_eps": 1e-6}),
        shard=SimpleNamespace(world_size=1),
        draft=SimpleNamespace(
            main_projection=torch.zeros((16, 8), dtype=torch.bfloat16),
            main_norm=torch.ones((16,), dtype=torch.bfloat16),
            context_kv=torch.zeros((512, 16), dtype=torch.bfloat16),
            layers=(SimpleNamespace(attention={"kv_norm": torch.ones((512,), dtype=torch.bfloat16)}),),
        ),
    )
    pool = SimpleNamespace(window=lambda idx, draft=True: torch.zeros((2, 128 * 528), dtype=torch.uint8))
    aux = torch.zeros((300, 8), dtype=torch.bfloat16)
    meta = SimpleNamespace(
        starts=torch.zeros((2,), dtype=torch.int64),
        positions=torch.arange(300, dtype=torch.int64),
        max_query_tokens=150,
        live_counts=torch.tensor([300, 2], dtype=torch.int32),
    )

    monkeypatch.setattr(dspark_mod, "QuantizedProjection", _StrictLinearProjection)
    ctx_strict = dspark_mod.PreparedContext(
        weights, aux, meta, pool, session=object(), name="strict_ctx", workspace=None
    )
    assert ctx_strict._main_live_tokens_gating is False
    assert ctx_strict._kv_live_tokens_gating is False
    assert [c["name"] for c in seen_context_calls] == ["strict_ctx.main", "strict_ctx.kv"]

    seen_context_calls.clear()
    monkeypatch.setattr(dspark_mod, "QuantizedProjection", _GatedLinearProjection)
    ctx_gated = dspark_mod.PreparedContext(
        weights, aux, meta, pool, session=object(), name="gated_ctx", workspace=None
    )
    assert ctx_gated._main_live_tokens_gating is True
    assert ctx_gated._kv_live_tokens_gating is True
    assert seen_context_calls == [
        {"name": "gated_ctx.main", "live_tokens_gating": True, "benchmark_live_tokens": 200},
        {"name": "gated_ctx.kv", "live_tokens_gating": True, "benchmark_live_tokens": 200},
    ]

    # Same contract for PreparedDraft when PreparedVocabularyProjection is mocked strictly.
    class _StrictVocabProj:
        def __init__(
            self,
            source,
            weight,
            local,
            output,
            *,
            runtime,
            coordinator,
            session,
            name,
            activation_mode="auto",
            workspace=None,
            gather=True,
        ):
            self.name = name

        def functional(self, *, session):
            return self

    monkeypatch.setattr(ds_dspark, "PreparedVocabularyProjection", _StrictVocabProj)
    monkeypatch.setattr(ds_dspark, "draft_head_activation_mode", lambda head: "a16")
    monkeypatch.setattr(ds_dspark, "register_finalizer", lambda session, fn: None)

    backbone = ds_dspark.PreparedDraft.__new__(ds_dspark.PreparedDraft)
    backbone.head_hidden_shape = (256, 16)
    backbone.embedding = None
    backbone.window_metadata = None
    backbone.layers = ()
    head_weight = torch.zeros((32, 16), dtype=torch.bfloat16)
    backbone.weights = SimpleNamespace(
        shard=SimpleNamespace(world_size=1, rank=0),
        head=head_weight,
        draft=SimpleNamespace(draft_head=head_weight),
    )
    scratch = SimpleNamespace(
        hidden=torch.zeros((256, 16), dtype=torch.bfloat16),
        local_logits=torch.zeros((256, 32), dtype=torch.bfloat16),
        logits=torch.zeros((256, 32), dtype=torch.bfloat16),
        embedding=torch.zeros((256, 16), dtype=torch.bfloat16),
    )
    draft_meta = SimpleNamespace(
        live_counts=torch.tensor([256, 128], dtype=torch.int32),
        starts=torch.zeros((64,), dtype=torch.int64),
        positions=torch.zeros((256,), dtype=torch.int64),
    )
    strict_draft = ds_dspark.PreparedDraft(
        backbone.weights,
        scratch,
        draft_meta,
        None,
        runtime=None,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name="strict_draft",
        workspace=None,
        backbone=backbone,
    )
    assert strict_draft.head_live_tokens_gating is False

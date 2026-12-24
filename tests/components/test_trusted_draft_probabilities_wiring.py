# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for trusted_draft_probabilities wiring on local block-scaled and
split/packed verification rounds while keeping external generate_proposals=False
callers fail-closed.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import torch


def _run_prepare_capture_verify_kwargs(
    monkeypatch,
    *,
    generate_proposals: bool,
    block_scaled: bool,
    trusted_draft_probabilities: bool | None = None,
    width: int = 3,
    probabilistic_drafts: int | None = None,
) -> dict:
    from hyperflare_recipes.components import parallel_draft as pd_mod

    captured: dict = {}

    class _FakeOp:
        def prepare(self):
            return None

        def functional(self, **kwargs):
            return self

    class _FakeTarget(_FakeOp):
        def __init__(self, *args, **kwargs):
            self.probabilities = torch.zeros((2, width, 16), dtype=torch.float32)
            self.valid = torch.ones((2, width), dtype=torch.bool)

    class _FakeVerify(_FakeOp):
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = dict(kwargs)
            self.output = SimpleNamespace(
                emitted_count=torch.ones((2,), dtype=torch.int32)
            )

    class _FakeCommit(_FakeOp):
        def __init__(self, *args, **kwargs):
            self.logprobs = None

    class _FakeDraftDist(_FakeOp):
        def __init__(self, *args, **kwargs):
            self.probabilities = torch.zeros((2, 16), dtype=torch.float32)
            self.valid = torch.ones((2,), dtype=torch.bool)

    monkeypatch.setattr(pd_mod, "PreparedSpeculativeDistributions", _FakeTarget)
    monkeypatch.setattr(pd_mod, "PreparedStochasticVerification", _FakeVerify)
    monkeypatch.setattr(pd_mod, "PreparedSpeculativeCommit", _FakeCommit)
    monkeypatch.setattr(pd_mod, "PreparedDraftDistribution", _FakeDraftDist)
    monkeypatch.setattr(
        pd_mod, "prepare_sampling_broadcasts", lambda *args, **kwargs: None
    )

    prob_d = width - 1 if probabilistic_drafts is None else probabilistic_drafts
    r = pd_mod.PreparedParallelDraftRound.__new__(pd_mod.PreparedParallelDraftRound)
    r.operations = None
    r.name = "test_round"
    r.batch = 2
    r.width = width
    r.probabilistic_drafts = prob_d
    r.target_token_capacity = 2 * width
    r.vocabulary_parallel = False
    r.sparse_verification = False
    r.proposal_only = False
    r.generate_proposals = generate_proposals
    if trusted_draft_probabilities is not None:
        r.trusted_draft_probabilities = bool(trusted_draft_probabilities)
    r.use_compact_target_logits = False
    r.target_chunk_batch = None
    r.packed_grammar_mask = None
    r.block_scaled_probabilities = block_scaled
    r.reported_verification_width = width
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
    r.context = None
    r.logits = torch.zeros((2, 16), dtype=torch.float32)
    r.seed = torch.zeros((2,), dtype=torch.int64)
    r.offset = torch.zeros((2,), dtype=torch.int64)
    r.sampled = torch.zeros((2,), dtype=torch.int64)
    r.probabilities = torch.zeros(
        (2, prob_d, 16),
        dtype=torch.bfloat16 if block_scaled else torch.float32,
    )
    r.probability_block_scales = (
        torch.ones((2, prob_d, 1), dtype=torch.float32) if block_scaled else None
    )
    r.drafts = torch.zeros((2, width - 1), dtype=torch.int64)
    r.valid = torch.ones((2, width - 1), dtype=torch.bool)
    r.candidates = torch.zeros((2, width), dtype=torch.int64)
    r.decoder = SimpleNamespace(
        scratch=SimpleNamespace(
            logits=torch.zeros((2 * width, 16), dtype=torch.float32)
        ),
        release_outputs=lambda: None,
    )
    r.owner = SimpleNamespace(
        requests=SimpleNamespace(
            histogram=torch.zeros((1,), dtype=torch.int32), vocab_size=16
        ),
        weights=SimpleNamespace(draft=SimpleNamespace(markov_head=None)),
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros((2,), dtype=torch.int32),
            row_generations=torch.zeros((2,), dtype=torch.int64),
            live_rows=torch.tensor([2], dtype=torch.int32),
            query_lengths=torch.full((2,), width, dtype=torch.int32),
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
        markov_runtime=None,
        logit_offset=0,
    )
    r.prepare()
    return captured["kwargs"]


def test_parallel_draft_trusted_draft_probabilities_signature_and_prepare(
    monkeypatch,
) -> None:
    """PreparedParallelDraftRound trusts local (including block-scaled) & wired split/packed
    draft producers while keeping external generate_proposals=False callers fail-closed.
    """
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    params = inspect.signature(PreparedParallelDraftRound.__init__).parameters
    assert "trusted_draft_probabilities" in params
    assert params["trusted_draft_probabilities"].default is None

    # External generate_proposals=False caller stays fail-closed by default.
    kw_ext = _run_prepare_capture_verify_kwargs(
        monkeypatch, generate_proposals=False, block_scaled=False
    )
    assert kw_ext["trusted_draft_probabilities"] is False
    assert kw_ext["trusted_target_probabilities"] is True

    kw_ext_bs = _run_prepare_capture_verify_kwargs(
        monkeypatch, generate_proposals=False, block_scaled=True
    )
    assert kw_ext_bs["trusted_draft_probabilities"] is False
    assert "draft_block_scales" in kw_ext_bs

    # Local generate_proposals=True trusts both dense FP32 and block-scaled BF16 drafts.
    kw_local_fp32 = _run_prepare_capture_verify_kwargs(
        monkeypatch, generate_proposals=True, block_scaled=False
    )
    assert kw_local_fp32["trusted_draft_probabilities"] is True

    kw_local_bs = _run_prepare_capture_verify_kwargs(
        monkeypatch, generate_proposals=True, block_scaled=True
    )
    assert kw_local_bs["trusted_draft_probabilities"] is True
    assert "draft_block_scales" in kw_local_bs

    # Explicitly wired split/packed verify rounds (including block-scaled + SA tail)
    # forward trusted_draft_probabilities=True.
    kw_split_bs = _run_prepare_capture_verify_kwargs(
        monkeypatch,
        generate_proposals=False,
        block_scaled=True,
        trusted_draft_probabilities=True,
        width=5,
        probabilistic_drafts=2,
    )
    assert kw_split_bs["trusted_draft_probabilities"] is True
    assert kw_split_bs["probabilistic_drafts"] == 2
    assert "draft_block_scales" in kw_split_bs

    # Explicit False overrides generate_proposals=True.
    kw_override_false = _run_prepare_capture_verify_kwargs(
        monkeypatch,
        generate_proposals=True,
        block_scaled=False,
        trusted_draft_probabilities=False,
    )
    assert kw_override_false["trusted_draft_probabilities"] is False


def test_bootstrap_wiring_trusted_draft_probabilities() -> None:
    """Recipe-owned packed/split verify targets pass trusted_draft_probabilities=True,
    while external verification variants remain fail-closed.
    """
    root = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes"

    def _pdr_calls(rel_path: str) -> list[dict[str, ast.AST]]:
        tree = ast.parse((root / rel_path).read_text(encoding="utf-8"))
        calls = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "PreparedParallelDraftRound"
            ):
                calls.append(
                    {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                )
        return calls

    # deepseek41: both generate_proposals=False verify targets (fused packed + split verify)
    # pass trusted_draft_probabilities=True.
    ds41_verify = [
        kw
        for kw in _pdr_calls("deepseek41/bootstrap.py")
        if isinstance(kw.get("generate_proposals"), ast.Constant)
        and kw["generate_proposals"].value is False
    ]
    assert len(ds41_verify) == 2
    for kw in ds41_verify:
        assert isinstance(kw.get("trusted_draft_probabilities"), ast.Constant)
        assert kw["trusted_draft_probabilities"].value is True

    # inkling2_parallax: packed verify target passes trusted_draft_probabilities=True.
    ink_verify = [
        kw
        for kw in _pdr_calls("inkling2_parallax/bootstrap.py")
        if isinstance(kw.get("generate_proposals"), ast.Constant)
        and kw["generate_proposals"].value is False
    ]
    assert len(ink_verify) == 1
    assert isinstance(ink_verify[0].get("trusted_draft_probabilities"), ast.Constant)
    assert ink_verify[0]["trusted_draft_probabilities"].value is True

    # minimax_m3: packed verify target passes trusted_draft_probabilities=True,
    # while _verification_variants (generate_proposals=kind == "speculative") stays fail-closed.
    mm_calls = _pdr_calls("minimax_m3/bootstrap.py")
    mm_packed_verify = [
        kw
        for kw in mm_calls
        if isinstance(kw.get("generate_proposals"), ast.Constant)
        and kw["generate_proposals"].value is False
    ]
    assert len(mm_packed_verify) == 1
    assert isinstance(
        mm_packed_verify[0].get("trusted_draft_probabilities"), ast.Constant
    )
    assert mm_packed_verify[0]["trusted_draft_probabilities"].value is True

    mm_external_verify = [
        kw
        for kw in mm_calls
        if "generate_proposals" in kw
        and not isinstance(kw["generate_proposals"], ast.Constant)
    ]
    assert len(mm_external_verify) == 1
    assert "trusted_draft_probabilities" not in mm_external_verify[0]


def test_trusted_block_scaled_verification_preserves_draft_valid_and_bounds(
    monkeypatch,
) -> None:
    """Trusted block-scaled verification still rejects draft_valid=False and invalid draft ids."""
    from hyperflare_recipes.components import speculation as spec_mod
    from hyperflare_recipes.components.speculation import (
        PreparedStochasticVerification,
        SpeculativeRngState,
    )
    from ignition.components.sampling import (
        DeviceRequestState,
        RUNNING,
    )

    batch, width, vocab = 4, 3, 16
    depth = width - 1
    exp_bf16 = torch.full((batch, depth, vocab), 1.0, dtype=torch.bfloat16)
    scales = torch.full((batch, depth, 1), 1.0 / vocab, dtype=torch.float32)
    # Row 0 has half mass (0.5): untrusted rejects it, trusted_draft skips mass scan -> True.
    scales[0, 0, 0] = 0.5 / vocab
    target_probs = torch.full((batch, width, vocab), 1.0 / vocab, dtype=torch.float32)
    draft_ids = torch.zeros((batch, depth), dtype=torch.int64)
    # Row 1: out-of-range draft token id; Row 2: draft_valid=False; Row 3: invalid token_limit=0.
    draft_ids[1, 0] = vocab + 5
    draft_valid = torch.ones((batch, depth), dtype=torch.bool)
    draft_valid[2, 1] = False
    token_limits = torch.tensor([width, width, width, 0], dtype=torch.int32)

    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=batch)
    state.generation.fill_(1)
    state.status.fill_(RUNNING)
    state.parameters[:, 0] = 1.0
    state.parameters[:, 1] = 1.0
    state.parameters[:, 3] = 1.0
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.ones(batch, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)

    def _stub_verify_chain(sd, sids, st, ind_acc, emitted, *, seed, offset):
        emitted.fill_(1)
        return torch.zeros((batch, width), dtype=torch.int64), ind_acc, emitted

    monkeypatch.setattr(spec_mod, "verify_chain", _stub_verify_chain)

    untrusted = PreparedStochasticVerification(
        exp_bf16.clone(),
        draft_ids,
        target_probs,
        state,
        slots,
        gens,
        live,
        rng=SpeculativeRngState.allocate("cpu", capacity=batch),
        draft_valid=draft_valid,
        token_limits=token_limits,
        draft_block_scales=scales,
        inplace_mask=True,
        trusted_draft_probabilities=False,
        trusted_target_probabilities=True,
    )
    assert untrusted.trusted_draft_probabilities is False
    untrusted._prepared = True
    assert untrusted().valid.tolist() == [False, False, False, False]

    op = PreparedStochasticVerification(
        exp_bf16.clone(),
        draft_ids,
        target_probs,
        state,
        slots,
        gens,
        live,
        rng=SpeculativeRngState.allocate("cpu", capacity=batch),
        draft_valid=draft_valid,
        token_limits=token_limits,
        draft_block_scales=scales,
        inplace_mask=True,
        trusted_draft_probabilities=True,
        trusted_target_probabilities=True,
    )
    assert op.trusted_draft_probabilities is True
    op._prepared = True
    out = op()
    assert out.valid.tolist() == [True, False, False, False]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TRITON_INTERPRET=1 parity and contract tests for vocabulary-parallel point-mass SA tail verification."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.runtime.interpreter import TensorHandle

import hyperflare_recipes.components.markov_sampling as _ms
from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from hyperflare_recipes.components.vocabulary_sampling import (
    PreparedVocabularyBlockVerification,
    PreparedVocabularySoftmax,
    SUMMARY_WORDS,
    _complete_block,
    _correction_records,
    _correction_tiles,
    _distribution_masses,
    _finish_distribution,
    _resolve_summary_words,
    _score_tiles,
    _selected_records,
    _softmax_records,
)


def _interp_log1p(x, _semantic=None):
    return tl.tensor(TensorHandle(np.log1p(x.handle.data.astype(np.float32)), tl.float32), tl.float32)


@pytest.fixture(autouse=True)
def _patch_libdevice_log1p(monkeypatch):
    """Triton's CPU interpreter lacks CUDA libdevice.log1p; install an exact FP32 shim for testing."""
    monkeypatch.setattr(libdevice, "log1p", _interp_log1p)
    monkeypatch.setattr(_ms.libdevice, "log1p", _interp_log1p)


def _run_vp_block_verify(
    *,
    target_probs_full: torch.Tensor,
    draft_probs_full: torch.Tensor,
    drafts: torch.Tensor,
    draft_valid: torch.Tensor,
    target_valid: torch.Tensor,
    limits: torch.Tensor | None,
    world: int,
    local: int,
    probabilistic_drafts: int,
    precomputed_masses: bool = True,
    compact_target: bool = False,
    seeds: torch.Tensor | None = None,
    block: int = 16,
    summary_words_override: int | None = None,
):
    """Simulate a `world`-rank vocabulary-parallel block verification round on CPU via TRITON_INTERPRET."""
    batch, width, vocab = target_probs_full.shape
    num_spec = width - 1
    assert local * (world - 1) < vocab <= local * world
    padded_vocab = local * world
    blocks = triton.cdiv(local, block)
    pad_blocks = max(1, triton.next_power_of_2(blocks))
    summary_words = (
        max(SUMMARY_WORDS, 4 * triton.next_power_of_2(width))
        if summary_words_override is None
        else int(summary_words_override)
    )
    positions_pad = triton.next_power_of_2(width)
    rank_pad = triton.next_power_of_2(world)
    pos_tile = min(width, 2)

    pad_cols = padded_vocab - vocab
    if pad_cols > 0:
        p_padded = torch.nn.functional.pad(target_probs_full, (0, pad_cols), value=0.0)
        q_padded = torch.nn.functional.pad(draft_probs_full, (0, pad_cols), value=0.0)
    else:
        p_padded = target_probs_full
        q_padded = draft_probs_full

    p_shards = [p_padded[:, :, r * local:(r + 1) * local].contiguous() for r in range(world)]
    q_shards = [q_padded[:, :, r * local:(r + 1) * local].contiguous() for r in range(world)]

    sample_indices = None
    sample_limits = None
    if compact_target:
        # Pack active rows per batch into a compact 2D [T_compact, local] buffer.
        lim_list = [int(limits[i].item()) for i in range(batch)] if limits is not None else [width] * batch
        total_compact = max(1, sum(lim_list))
        sample_indices = torch.zeros((batch * width,), dtype=torch.int64)
        sample_limits = torch.tensor(lim_list, dtype=torch.int32)
        compact_p_shards = [torch.zeros((total_compact, local), dtype=torch.float32) for _ in range(world)]
        cursor = 0
        for row in range(batch):
            for step in range(lim_list[row]):
                sample_indices[row * width + step] = cursor
                for r in range(world):
                    compact_p_shards[r][cursor].copy_(p_shards[r][row, step])
                cursor += 1
        p_exec_shards = compact_p_shards
    else:
        p_exec_shards = p_shards

    p_masses = []
    q_masses = []
    for r in range(world):
        pm = torch.zeros((batch, width, blocks), dtype=torch.float32)
        for t in range(blocks):
            lo, hi = t * block, min((t + 1) * block, local)
            pm[:, :, t] = p_shards[r][:, :, lo:hi].sum(dim=-1)
        p_masses.append(pm)
        if probabilistic_drafts > 0:
            qm = torch.zeros((batch, probabilistic_drafts, blocks), dtype=torch.float32)
            for t in range(blocks):
                lo, hi = t * block, min((t + 1) * block, local)
                qm[:, :, t] = q_shards[r][:, :, lo:hi].sum(dim=-1)
        else:
            qm = torch.empty((batch, 0, blocks), dtype=torch.float32)
        q_masses.append(qm)

    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.ones((batch,), dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    req_gen = torch.ones((batch,), dtype=torch.int64)
    status = torch.ones((batch,), dtype=torch.int32)
    seeds_t = torch.arange(100, 100 + batch, dtype=torch.int64) if seeds is None else seeds
    rng_gen = torch.ones((batch,), dtype=torch.int64)
    rng_off = torch.arange(batch, dtype=torch.int64) * 7
    has_limits = limits is not None
    dummy_i32 = torch.zeros((1,), dtype=torch.int32)

    sel_summaries = []
    partials_by_rank = []
    for r in range(world):
        v_off = torch.tensor([r * local], dtype=torch.int32)
        partials = torch.zeros((batch, width, 3, blocks), dtype=torch.float32)
        q_arg = p_exec_shards[r] if probabilistic_drafts == 0 else q_shards[r]
        q_mass_arg = p_masses[r] if (precomputed_masses and probabilistic_drafts == 0) else q_masses[r]
        if not precomputed_masses:
            assert not compact_target
            _distribution_masses[(blocks, batch * width)](
                p_exec_shards[r],
                q_arg,
                partials,
                limits if has_limits else dummy_i32,
                LOCAL=local,
                WIDTH=width,
                BLOCKS=blocks,
                BLOCK=block,
                HAS_LIMITS=has_limits,
                PROBABILISTIC_DRAFTS=probabilistic_drafts,
            )
        sel_sum = torch.zeros((batch, summary_words), dtype=torch.float32)
        _selected_records[(batch,)](
            v_off,
            p_exec_shards[r],
            q_arg,
            drafts,
            partials,
            p_masses[r],
            q_mass_arg,
            sel_sum,
            limits if has_limits else dummy_i32,
            sample_indices if compact_target else dummy_i32,
            sample_limits if compact_target else dummy_i32,
            LOCAL=local,
            WIDTH=width,
            BLOCKS=blocks,
            PAD=pad_blocks,
            WORDS=summary_words,
            PRECOMPUTED_MASSES=precomputed_masses,
            HAS_LIMITS=has_limits,
            HAS_INDICES=compact_target,
            PROBABILISTIC_DRAFTS=probabilistic_drafts,
            VOCAB=vocab,
        )
        sel_summaries.append(sel_sum)
        partials_by_rank.append(partials)

    selected_gathered = torch.stack(sel_summaries, dim=1).contiguous()

    res_summaries = []
    for r in range(world):
        v_off = torch.tensor([r * local], dtype=torch.int32)
        corr_partials = torch.zeros((batch * width, 3, blocks), dtype=torch.float32)
        q_arg = p_exec_shards[r] if probabilistic_drafts == 0 else q_shards[r]
        _correction_tiles[(blocks, batch, triton.cdiv(width, pos_tile))](
            v_off,
            p_exec_shards[r],
            q_arg,
            selected_gathered,
            corr_partials,
            limits if has_limits else dummy_i32,
            seeds_t,
            rng_gen,
            rng_off,
            slots,
            generations,
            sample_indices if compact_target else dummy_i32,
            sample_limits if compact_target else dummy_i32,
            drafts,
            CAPACITY=batch,
            LOCAL=local,
            VOCAB=vocab,
            WIDTH=width,
            POS_PAD=pos_tile,
            WORLD=world,
            RANK_PAD=rank_pad,
            BLOCKS=blocks,
            BLOCK=block,
            HAS_LIMITS=has_limits,
            WORDS=summary_words,
            HAS_INDICES=compact_target,
            PROBABILISTIC_DRAFTS=probabilistic_drafts,
        )
        res_sum = torch.zeros((batch * width, summary_words), dtype=torch.float32)
        _correction_records[(batch * width,)](
            corr_partials,
            res_sum,
            BLOCKS=blocks,
            PAD=pad_blocks,
            WORDS=summary_words,
        )
        res_summaries.append(res_sum)

    residual_gathered = torch.stack(res_summaries, dim=1).contiguous()

    out_tokens = torch.full((batch, width), -1, dtype=torch.int64)
    out_count = torch.zeros((batch,), dtype=torch.int32)
    out_accepted = torch.zeros((batch,), dtype=torch.int32)
    out_offered = torch.zeros((batch,), dtype=torch.int32)
    out_valid = torch.zeros((batch,), dtype=torch.bool)
    out_inc = torch.zeros((batch,), dtype=torch.int64)
    out_surv = torch.full((batch, num_spec), -1.0, dtype=torch.float32)
    draw_res = 4 * ((width + 1 + 3) // 4)

    _complete_block[(batch,)](
        selected_gathered,
        residual_gathered,
        drafts,
        draft_valid,
        target_valid,
        limits if has_limits else dummy_i32,
        slots,
        generations,
        live_rows,
        req_gen,
        status,
        seeds_t,
        rng_gen,
        rng_off,
        out_tokens,
        out_count,
        out_accepted,
        out_offered,
        out_valid,
        out_inc,
        out_surv,
        WIDTH=width,
        WORLD=world,
        RANK_PAD=rank_pad,
        CAPACITY=batch,
        BATCH=batch,
        VOCAB=vocab,
        RUNNING=1,
        RESERVATION=draw_res,
        HAS_LIMITS=has_limits,
        WORDS=summary_words,
        SURVIVAL=num_spec,
        POSITIONS=positions_pad,
    )
    return out_tokens, out_count, out_accepted, out_offered, out_valid, out_surv


@pytest.mark.parametrize(
    "world,local,vocab,width,prob_d,precomputed,compact",
    [
        # Straddles POS_PAD=2 tile boundary (prob_d=3 -> positions [2, 3] mix prob and point-mass).
        (2, 32, 64, 8, 3, True, False),
        # Non-divisible vocab with shard padding slots [53, 64) on rank 3.
        (4, 16, 53, 8, 3, False, False),
        # Exact DeepSeek-V4.1 Narrow TP4 SA-extended geometry: DSpark[1..5] + SA[6..16], compact target.
        (4, 16, 61, 16, 5, True, True),
        # Pure point-mass verification (probabilistic_drafts=0).
        (2, 16, 32, 6, 0, True, False),
        # Single-rank VP path.
        (1, 32, 32, 8, 2, True, True),
    ],
)
def test_vp_pointmass_sa_tail_matches_dense_onehot_bit_for_bit(
    world, local, vocab, width, prob_d, precomputed, compact
):
    """Vocabulary-parallel point-mass SA tail verification with `[B, prob_d, local]` DraftProbs
    matches a dense `[B, width - 1, local]` control with explicit one-hot SA rows bit-for-bit.
    """
    torch.manual_seed(2334 + world * 17 + width * 3 + prob_d)
    batch = 6
    num_spec = width - 1

    target_probs = torch.softmax(torch.randn((batch, width, vocab)) * 1.3, dim=-1).contiguous()
    drafts = torch.randint(0, vocab, (batch, num_spec), dtype=torch.int64)
    # Row 0: high-mass match through the SA tail with a mid-tail mismatch to test both tail accept and rejection.
    for s in range(num_spec):
        d_tok = int(drafts[0, s].item())
        target_probs[0, s].fill_(0.05 / (vocab - 1))
        target_probs[0, s, d_tok] = 0.95 if s < num_spec - 2 else 0.10
        target_probs[0, s] /= target_probs[0, s].sum()
    # Row 1: exact 1.0 match across all steps (full acceptance through the SA tail).
    for s in range(num_spec):
        target_probs[1, s].zero_()
        target_probs[1, s, int(drafts[1, s].item())] = 1.0
    # Row 2: zero probability on an SA tail draft token (exercises log(0) -> -inf prefix collapse).
    if prob_d < num_spec:
        target_probs[2, prob_d, int(drafts[2, prob_d].item())] = 0.0
        target_probs[2, prob_d] /= target_probs[2, prob_d].sum()

    prob_draft_probs = (
        torch.softmax(torch.randn((batch, prob_d, vocab)) * 1.1, dim=-1).contiguous()
        if prob_d > 0
        else torch.empty((batch, 0, vocab), dtype=torch.float32)
    )
    # Build dense control where trailing [prob_d..num_spec-1] are explicit one-hot vectors.
    dense_draft_probs = torch.zeros((batch, num_spec, vocab), dtype=torch.float32)
    if prob_d > 0:
        dense_draft_probs[:, :prob_d].copy_(prob_draft_probs)
    for row in range(batch):
        for s in range(prob_d, num_spec):
            dense_draft_probs[row, s, int(drafts[row, s].item())] = 1.0

    draft_valid = torch.ones((batch, num_spec), dtype=torch.bool)
    target_valid = torch.ones((batch, width), dtype=torch.bool)
    # Cover limit=1 (no drafts), limit=prob_d+1 (prob only), mid-tail, and full width.
    limits = torch.tensor(
        [width, width, width, max(1, prob_d + 1), 1, max(1, min(width, prob_d + 2))],
        dtype=torch.int32,
    )

    ref = _run_vp_block_verify(
        target_probs_full=target_probs,
        draft_probs_full=dense_draft_probs,
        drafts=drafts,
        draft_valid=draft_valid,
        target_valid=target_valid,
        limits=limits,
        world=world,
        local=local,
        probabilistic_drafts=num_spec,
        precomputed_masses=precomputed,
        compact_target=compact,
    )
    got = _run_vp_block_verify(
        target_probs_full=target_probs,
        draft_probs_full=prob_draft_probs,
        drafts=drafts,
        draft_valid=draft_valid,
        target_valid=target_valid,
        limits=limits,
        world=world,
        local=local,
        probabilistic_drafts=prob_d,
        precomputed_masses=precomputed,
        compact_target=compact,
    )

    ref_tokens, ref_count, ref_acc, ref_off, ref_valid, ref_surv = ref
    got_tokens, got_count, got_acc, got_off, got_valid, got_surv = got

    assert torch.equal(got_valid, ref_valid)
    assert got_valid.all().item()
    assert torch.equal(got_tokens, ref_tokens)
    assert torch.equal(got_count, ref_count)
    assert torch.equal(got_acc, ref_acc)
    assert torch.equal(got_off, ref_off)
    torch.testing.assert_close(got_surv, ref_surv, atol=0.0, rtol=0.0)
    # Confirm row 1 actually traversed the full SA tail (not a degenerate acceptance=0 test).
    assert int(got_acc[1].item()) == num_spec


def test_vp_pointmass_sa_tail_fails_closed_on_oob_padding_and_invalid_drafts():
    """Out-of-range SA draft tokens (negative, == vocab, or inside shard padding [vocab, local*world))
    and draft_valid=False must fail closed on the affected lane without corrupting valid sibling lanes.
    """
    torch.manual_seed(99)
    batch, width, prob_d = 5, 8, 3
    world, local, vocab = 4, 16, 53  # Rank 3 has padding IDs [53..63].
    num_spec = width - 1

    target_probs = torch.softmax(torch.randn((batch, width, vocab)), dim=-1).contiguous()
    prob_draft_probs = torch.softmax(torch.randn((batch, prob_d, vocab)), dim=-1).contiguous()
    drafts = torch.randint(0, vocab, (batch, num_spec), dtype=torch.int64)
    # Lane 0: valid control.
    # Lane 1: negative SA draft ID.
    drafts[1, prob_d] = -1
    # Lane 2: SA draft ID == vocab (first padding slot on rank 3!).
    drafts[2, prob_d] = vocab
    # Lane 3: SA draft ID deep inside rank 3 padding [vocab, local*world).
    drafts[3, prob_d + 1] = local * world - 1
    # Lane 4: valid ID but draft_valid=False on SA tail step.
    draft_valid = torch.ones((batch, num_spec), dtype=torch.bool)
    draft_valid[4, prob_d] = False
    target_valid = torch.ones((batch, width), dtype=torch.bool)
    limits = torch.full((batch,), width, dtype=torch.int32)

    tokens, count, accepted, _, valid, _ = _run_vp_block_verify(
        target_probs_full=target_probs,
        draft_probs_full=prob_draft_probs,
        drafts=drafts,
        draft_valid=draft_valid,
        target_valid=target_valid,
        limits=limits,
        world=world,
        local=local,
        probabilistic_drafts=prob_d,
        precomputed_masses=True,
        compact_target=False,
    )
    assert valid.tolist() == [True, False, False, False, False]
    assert count[1:].tolist() == [0, 0, 0, 0]
    assert accepted[1:].tolist() == [0, 0, 0, 0]
    assert (tokens[1:] == -1).all().item()
    assert int(count[0].item()) >= 1


def test_vp_block_verification_probabilistic_drafts_validation():
    """PreparedVocabularyBlockVerification enforces exact shape & range invariants on probabilistic_drafts."""
    b, w, local, vocab = 2, 16, 32, 64
    prob_d = 5
    rng = SimpleNamespace(
        generation=torch.ones((4,), dtype=torch.int64),
        target_offset=torch.zeros((4,), dtype=torch.int64),
    )
    requests = SimpleNamespace(
        capacity=4,
        vocab_size=vocab,
        generation=torch.ones((4,), dtype=torch.int64),
        status=torch.ones((4,), dtype=torch.int32),
        seed=torch.zeros((4,), dtype=torch.int64),
        histogram=torch.zeros((4, vocab), dtype=torch.int32),
        parameters=torch.zeros((4, 6), dtype=torch.float32),
        top_k=torch.zeros((4,), dtype=torch.int32),
        grammar_mask=torch.zeros((4, 2), dtype=torch.int32),
        grammar_enabled=torch.zeros((4,), dtype=torch.int32),
    )
    slots = torch.arange(b, dtype=torch.int32)
    gens = torch.ones((b,), dtype=torch.int64)
    live = torch.tensor([b], dtype=torch.int32)
    target_probs = torch.full((b, w, local), 1.0 / vocab)
    drafts = torch.zeros((b, w - 1), dtype=torch.int64)
    draft_valid = torch.ones((b, w - 1), dtype=torch.bool)
    target_valid = torch.ones((b, w), dtype=torch.bool)
    runtime = SimpleNamespace(world_size=2, max_rows=b * w, columns=256)

    # Reject bool / out-of-range probabilistic_drafts.
    for bad in (-1, w, True):
        with pytest.raises(ValueError, match="probabilistic_drafts"):
            PreparedVocabularyBlockVerification(
                torch.zeros((b, prob_d, local)),
                drafts,
                target_probs,
                requests,
                slots,
                gens,
                live,
                start=0,
                runtime=runtime,
                session=None,
                coordinator=None,
                name="test",
                rng=rng,
                draft_valid=draft_valid,
                target_valid=target_valid,
                probabilistic_drafts=bad,
            )

    # Reject mismatched draft_probs shape when probabilistic_drafts < w - 1.
    with pytest.raises(ValueError, match="proposal probabilities"):
        PreparedVocabularyBlockVerification(
            torch.zeros((b, w - 1, local)),
            drafts,
            target_probs,
            requests,
            slots,
            gens,
            live,
            start=0,
            runtime=runtime,
            session=None,
            coordinator=None,
            name="test",
            rng=rng,
            draft_valid=draft_valid,
            target_valid=target_valid,
            probabilistic_drafts=prob_d,
        )


def test_parallel_draft_round_allows_vp_pointmass_tail_and_sizes_masses_to_prob_d(monkeypatch):
    """PreparedParallelDraftRound allows vocabulary_parallel target-only SA tail verification,
    sizes probabilities & draft_tile_masses strictly to probabilistic_drafts (0 B extra VRAM),
    and forwards probabilistic_drafts to PreparedVocabularyBlockVerification.
    """
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.state import StateLayout

    import hyperflare_recipes.components.paged_batch as batch_module
    import hyperflare_recipes.components.parallel_draft as pd_mod
    from hyperflare_recipes.components.paged_batch import BatchInputs

    bad_vp_owner = SimpleNamespace(
        vocabulary_parallel_sampling=True,
        vocabulary_top_k=None,
    )
    # Reject proposal-generating rounds with point-mass tail even under vocabulary_parallel.
    with pytest.raises(ValueError, match="full-vocabulary target-only"):
        PreparedParallelDraftRound(
            bad_vp_owner,
            batch=2,
            width=16,
            name="bad",
            generate_proposals=True,
            probabilistic_drafts=5,
        )

    owner_sparse = SimpleNamespace(vocabulary_parallel_sampling=False, vocabulary_top_k=16)
    with pytest.raises(ValueError, match="full-vocabulary target-only"):
        PreparedParallelDraftRound(
            owner_sparse,
            batch=2,
            width=16,
            name="bad-sparse",
            generate_proposals=False,
            probabilistic_drafts=5,
        )

    # Positive end-to-end target-only VP round construction + prepare() forwarding.
    monkeypatch.setattr(
        pd_mod,
        "PreparedAllReduce",
        lambda *args, **kwargs: SimpleNamespace(functional=lambda **kw: None),
    )

    class _StubTokenState:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self):
            return self

        def functional(self):
            return self

    monkeypatch.setattr(batch_module, "PreparedTokenState", _StubTokenState)
    captured_vp_kwargs = {}

    class _StubVpDist:
        def __init__(self, *args, **kwargs):
            self.probabilities = torch.full((2, 16, 32), 1.0 / 128.0, dtype=torch.float32)
            self.valid = torch.ones((2, 16), dtype=torch.bool)
            self.tile_masses = torch.ones((2, 16, 1), dtype=torch.float32)
            self.layout = {}

        def prepare(self):
            return self

        def functional(self, **kwargs):
            return self

    class _StubVpVerify:
        def __init__(self, draft_probs, drafts, target_probs, *args, **kwargs):
            captured_vp_kwargs["draft_probs_shape"] = tuple(draft_probs.shape)
            captured_vp_kwargs["drafts_shape"] = tuple(drafts.shape)
            captured_vp_kwargs["target_probs_shape"] = tuple(target_probs.shape)
            captured_vp_kwargs["draft_tile_masses_shape"] = tuple(kwargs["draft_tile_masses"].shape)
            captured_vp_kwargs["probabilistic_drafts"] = kwargs.get("probabilistic_drafts")
            self.output = SimpleNamespace()
            self.layout = {}

        def prepare(self):
            return self

        def functional(self, **kwargs):
            return self

    class _StubCommit:
        def __init__(self, *args, **kwargs):
            self.logprobs = None

        def prepare(self):
            return self

        def functional(self, **kwargs):
            return self

    import hyperflare_recipes.components.vocabulary_logprobs as vl_mod
    import hyperflare_recipes.components.vocabulary_sampling as vs_mod

    monkeypatch.setattr(vs_mod, "PreparedVocabularySoftmax", _StubVpDist)
    monkeypatch.setattr(vs_mod, "PreparedVocabularyBlockVerification", _StubVpVerify)
    monkeypatch.setattr(vl_mod, "PreparedVocabularyParallelLogprobs", lambda *args, **kwargs: None)
    monkeypatch.setattr(pd_mod, "PreparedSpeculativeCommit", _StubCommit)
    monkeypatch.setattr(pd_mod, "prepare_sampling_broadcasts", lambda *args, **kwargs: None)

    batch, width, prob_d, world, local, vocab = 2, 16, 5, 4, 32, 128
    layout = StateLayout.from_specs((("rotary_offset", (1,), torch.int64),))
    pool = SimpleNamespace(
        layout=layout,
        backing=torch.zeros((batch, 1)),
        memory_capacity=torch.tensor([5, 16]),
    )
    decoder = SimpleNamespace(
        local_logits=torch.zeros((batch * width, local), dtype=torch.float32),
        logits=torch.zeros((batch * width, local), dtype=torch.float32),
        scratch=SimpleNamespace(logits=torch.zeros((batch * width, local), dtype=torch.float32)),
        auxiliary=SimpleNamespace(),
        release_outputs=lambda: None,
    )
    sampling_rt = SimpleNamespace(world_size=world, max_rows=batch * width, columns=128 * world)
    owner = SimpleNamespace(
        vocabulary_parallel_sampling=True,
        vocabulary_top_k=None,
        block_scaled_probabilities=False,
        pool=pool,
        inputs=BatchInputs.allocate(batch * width, 1, "cpu", capacity=batch),
        requests=DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=batch),
        weights=SimpleNamespace(
            shard=SimpleNamespace(world_size=world, rank=0),
            config=SimpleNamespace(draft=SimpleNamespace(noise_token=0)),
        ),
        tables=None,
        scratch=SimpleNamespace(
            rows=lambda *a, **kw: None,
            local_logits=torch.zeros((batch * width, local), dtype=torch.float32),
        ),
        draft_scratch=None,
        workspace=None,
        rng=SimpleNamespace(
            generation=torch.ones((batch,), dtype=torch.int64),
            target_offset=torch.zeros((batch,), dtype=torch.int64),
        ),
        completion=SimpleNamespace(),
        frame=SimpleNamespace(),
        sequence=SimpleNamespace(),
        forwards=SimpleNamespace(
            decoder=lambda *a, **kw: decoder,
            context=lambda *a, **kw: SimpleNamespace(functional=lambda: None),
            markov=None,
        ),
        sampling_runtime=sampling_rt,
        logprob_runtime=None,
        result_runtime=None,
        collectives={
            "runtime": None,
            "coordinator": None,
            "vocabulary_runtime": None,
            "sampling_runtime": sampling_rt,
        },
        session=None,
        page_tokens=64,
        block_size=4,
    )
    round_op = PreparedParallelDraftRound(
        owner,
        batch,
        width,
        "vp_sa_target_round",
        generate_proposals=False,
        target_token_capacity=batch * width,
        probabilistic_drafts=prob_d,
    )
    assert round_op.probabilistic_drafts == prob_d
    assert round_op.probability_shape == (batch, prob_d, local)
    assert tuple(round_op.probabilities.shape) == (batch, prob_d, local)
    assert round_op.draft_mass_shape == (batch, prob_d, 1)
    assert tuple(round_op.draft_tile_masses.shape) == (batch, prob_d, 1)
    round_op.prepare()
    assert captured_vp_kwargs == {
        "draft_probs_shape": (batch, prob_d, local),
        "drafts_shape": (batch, width - 1),
        "target_probs_shape": (batch, width, local),
        "draft_tile_masses_shape": (batch, prob_d, 1),
        "probabilistic_drafts": prob_d,
    }


def test_shared_widened_sampling_runtime_satisfies_prepared_all_gather_across_all_widths(monkeypatch):
    """A single widened PCIe DcpAllToAll sampling runtime (128 BF16 cols/rank for W=16) satisfies
    real PreparedAllGather exact-column checks for PreparedVocabularySoftmax (proposal & target)
    and PreparedVocabularyBlockVerification across all narrower and wider graph widths (W=1,6,8,16).
    """
    import torch.distributed as dist
    from b12x.comm import pcie
    from ignition.components.sampling import DeviceRequestState

    import hyperflare_recipes.components.collectives as coll_mod

    monkeypatch.setattr(coll_mod, "_roce", lambda _r: False)
    monkeypatch.setattr(pcie, "query_from_runtime", lambda rt, **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        pcie,
        "plan",
        lambda query, runtime=None: SimpleNamespace(request=lambda **kw: kw),
    )
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda _g: [0, 1, 2, 3])
    monkeypatch.setattr(coll_mod, "declare", lambda *a, **kw: None)

    world, local, vocab = 4, 32, 128
    batch = 4
    # Exact DcpAllToAll geometry produced by create_all_gather_runtime(..., columns=128 * 4).
    widened_rt = SimpleNamespace(
        world_size=world,
        max_batch_size=32 * 16,
        heads_per_rank=2,
        total_heads=2 * world,
        query_head_dim=64,
        device=torch.device("cpu"),
        exchange_group=object(),
    )
    narrow_rt = SimpleNamespace(
        world_size=world,
        max_batch_size=32 * 8,
        heads_per_rank=1,
        total_heads=1 * world,
        query_head_dim=64,
        device=torch.device("cpu"),
        exchange_group=object(),
    )
    bad_nonpow2_rt = SimpleNamespace(
        world_size=world,
        max_batch_size=32 * 16,
        heads_per_rank=3,
        total_heads=3 * world,
        query_head_dim=64,
        device=torch.device("cpu"),
        exchange_group=object(),
    )

    requests = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=batch)
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.ones((batch,), dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    rng = SimpleNamespace(
        generation=torch.ones((batch,), dtype=torch.int64),
        target_offset=torch.zeros((batch,), dtype=torch.int64),
    )

    # Proposal softmax (sample=True, w=6) and target softmax (sample=False, w in {1, 6, 8, 16})
    # all adopt summary_words=64 (128 BF16 cols/rank) and pass PreparedAllGather without ValueError.
    for width, sample in ((6, True), (1, False), (6, False), (8, False), (16, False)):
        probs = torch.zeros((batch, width, local), dtype=torch.float32)
        logits = torch.zeros((batch, width, local), dtype=torch.float32)
        valid = torch.ones((batch, width), dtype=torch.bool)
        cands = torch.zeros((batch, width if sample else width - 1), dtype=torch.int64)
        extra = (
            dict(
                seeds=torch.zeros((batch,), dtype=torch.int64),
                offsets=torch.zeros((batch,), dtype=torch.int64),
                tokens=torch.zeros((batch, width), dtype=torch.int64),
            )
            if sample
            else {}
        )
        sm = PreparedVocabularySoftmax(
            logits,
            probs,
            valid,
            requests,
            slots,
            gens,
            live,
            cands,
            start=0,
            runtime=widened_rt,
            session=None,
            coordinator=None,
            name=f"sm_w{width}_{sample}",
            **extra,
        )
        assert sm.summary_words == 64
        assert tuple(sm.scratch["summary"].shape) == (batch if sample else batch * width, 64)
        assert tuple(sm.scratch["gathered"].shape) == (batch if sample else batch * width, 64 * world)

    # Block verification across W=1, 6, 8, and SA-extended W=16 (prob_d=5) all align to summary_words=64.
    for width, prob_d in ((1, 0), (6, 5), (8, 7), (16, 5)):
        bv = PreparedVocabularyBlockVerification(
            torch.zeros((batch, prob_d, local), dtype=torch.float32),
            torch.zeros((batch, width - 1), dtype=torch.int64),
            torch.full((batch, width, local), 1.0 / vocab, dtype=torch.float32),
            requests,
            slots,
            gens,
            live,
            start=0,
            runtime=widened_rt,
            session=None,
            coordinator=None,
            name=f"bv_w{width}",
            rng=rng,
            draft_valid=torch.ones((batch, width - 1), dtype=torch.bool),
            target_valid=torch.ones((batch, width), dtype=torch.bool),
            probabilistic_drafts=prob_d,
        )
        assert bv.summary_words == 64
        assert tuple(bv.scratch["selected_summary"].shape) == (batch, 64)
        assert tuple(bv.scratch["residual_summary"].shape) == (batch * width, 64)

    # Negative control 1: narrow 64-col/rank runtime still fails closed in PreparedAllGather for W=16.
    with pytest.raises(ValueError, match="matching its collective channel"):
        PreparedVocabularyBlockVerification(
            torch.zeros((batch, 5, local), dtype=torch.float32),
            torch.zeros((batch, 15), dtype=torch.int64),
            torch.full((batch, 16, local), 1.0 / vocab, dtype=torch.float32),
            requests,
            slots,
            gens,
            live,
            start=0,
            runtime=narrow_rt,
            session=None,
            coordinator=None,
            name="bv_too_narrow",
            rng=rng,
            draft_valid=torch.ones((batch, 15), dtype=torch.bool),
            target_valid=torch.ones((batch, 16), dtype=torch.bool),
            probabilistic_drafts=5,
        )

    # Negative control 2: non-power-of-two runtime width fails closed cleanly.
    with pytest.raises(ValueError, match="power of two"):
        _resolve_summary_words(SUMMARY_WORDS, bad_nonpow2_rt)


def test_widened_words64_softmax_and_narrow_block_verify_match_words32_bit_for_bit():
    """Executing PreparedVocabularySoftmax and W=6 block verification with WORDS=64 on a shared
    widened runtime produces bit-identical results to WORDS=32 in TRITON_INTERPRET=1.
    """
    from ignition.components.sampling import DeviceRequestState, RUNNING

    torch.manual_seed(2334)
    batch, width, world, local = 3, 6, 4, 16
    vocab = 61  # non-divisible across 4 ranks
    block = 16
    blocks = triton.cdiv(local, block)
    pad_blocks = max(1, triton.next_power_of_2(blocks))
    rank_pad = triton.next_power_of_2(world)

    logits_full = torch.randn((batch, width, vocab), dtype=torch.float32)
    logits_padded = torch.nn.functional.pad(logits_full, (0, world * local - vocab), value=-1e9)
    requests = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=batch)
    requests.status[:] = RUNNING
    requests.generation[:] = 1
    requests.parameters[:, 0] = 0.8  # temperature
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.ones((batch,), dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    cands = torch.randint(0, vocab, (batch, width - 1), dtype=torch.int64)
    limits = torch.tensor([width, 4, 1], dtype=torch.int32)

    def _run_vp_softmax(words: int):
        summary_rows = batch * width
        probs_shards = []
        valid_shards = []
        mass_shards = []
        summaries = []
        for r in range(world):
            vocab_off = torch.tensor([r * local], dtype=torch.int32)
            l_shard = logits_padded[:, :, r * local:(r + 1) * local].contiguous()
            p_shard = torch.zeros((batch, width, local), dtype=torch.float32)
            partials = torch.empty((summary_rows, 6, blocks), dtype=torch.float32)
            summary = torch.empty((summary_rows, words), dtype=torch.float32)
            _score_tiles[(blocks, summary_rows, 1)](
                vocab_off,
                l_shard,
                p_shard,
                partials,
                None,
                None,
                None,
                None,
                cands,
                requests.histogram,
                slots,
                gens,
                live,
                requests.generation,
                requests.status,
                requests.parameters,
                requests.top_k,
                requests.grammar_mask,
                requests.grammar_enabled,
                None,
                None,
                None,
                limits,
                None,
                None,
                None,
                l_shard.stride(0),
                l_shard.stride(1),
                requests.histogram.stride(0),
                requests.grammar_mask.stride(0),
                LOCAL=local,
                VOCAB=vocab,
                WIDTH=width,
                DRAFTS=width - 1,
                PREFIX=width - 1,
                BLOCKS=blocks,
                CAPACITY=batch,
                BATCH=batch,
                RUNNING=RUNNING,
                MARKOV=False,
                RANK=64,
                FP8=False,
                SAMPLE=False,
                STEP=0,
                BLOCK=block,
                HAS_LIMITS=True,
                HAS_GATE=False,
                HAS_INDICES=False,
                GRAMMAR_WIDTH=0,
            )
            _softmax_records[(summary_rows, 1, 1)](
                partials,
                summary,
                None,
                BLOCKS=blocks,
                PAD=pad_blocks,
                HAS_GATE=False,
                WORDS=words,
            )
            probs_shards.append(p_shard)
            summaries.append(summary)
        gathered = torch.cat(summaries, dim=-1).contiguous()
        for r in range(world):
            vocab_off = torch.tensor([r * local], dtype=torch.int32)
            valid = torch.zeros((batch, width), dtype=torch.bool)
            tile_masses = torch.zeros((batch, width, blocks), dtype=torch.float32)
            _finish_distribution[(blocks, summary_rows, 1)](
                vocab_off,
                probs_shards[r],
                gathered,
                valid,
                None,
                tile_masses,
                None,
                limits,
                slots,
                gens,
                live,
                requests.generation,
                requests.status,
                requests.parameters,
                None,
                None,
                None,
                LOCAL=local,
                VOCAB=vocab,
                WIDTH=width,
                STEP=0,
                WORLD=world,
                CAPACITY=batch,
                BATCH=batch,
                RUNNING=RUNNING,
                SAMPLE=False,
                BLOCK=block,
                BLOCKS=blocks,
                RANK_PAD=rank_pad,
                HAS_MASSES=True,
                HAS_LIMITS=True,
                HAS_CONFIDENCE=False,
                HAS_INDICES=False,
                HAS_GATE=False,
                WORDS=words,
            )
            valid_shards.append(valid)
            mass_shards.append(tile_masses)
        return probs_shards, valid_shards, mass_shards

    p32, v32, m32 = _run_vp_softmax(32)
    p64, v64, m64 = _run_vp_softmax(64)
    for r in range(world):
        torch.testing.assert_close(p64[r], p32[r], atol=0.0, rtol=0.0)
        assert torch.equal(v64[r], v32[r])
        torch.testing.assert_close(m64[r], m32[r], atol=0.0, rtol=0.0)

    # Also verify W=6 block verification with WORDS=64 matches WORDS=32 bit-for-bit.
    target_probs = torch.softmax(torch.randn((batch, width, vocab)), dim=-1).contiguous()
    draft_probs = torch.softmax(torch.randn((batch, width - 1, vocab)), dim=-1).contiguous()
    ref32 = _run_vp_block_verify(
        target_probs_full=target_probs,
        draft_probs_full=draft_probs,
        drafts=cands,
        draft_valid=torch.ones((batch, width - 1), dtype=torch.bool),
        target_valid=torch.ones((batch, width), dtype=torch.bool),
        limits=limits,
        world=world,
        local=local,
        probabilistic_drafts=width - 1,
        summary_words_override=32,
    )
    got64 = _run_vp_block_verify(
        target_probs_full=target_probs,
        draft_probs_full=draft_probs,
        drafts=cands,
        draft_valid=torch.ones((batch, width - 1), dtype=torch.bool),
        target_valid=torch.ones((batch, width), dtype=torch.bool),
        limits=limits,
        world=world,
        local=local,
        probabilistic_drafts=width - 1,
        summary_words_override=64,
    )
    for a, b_t in zip(got64, ref32, strict=True):
        if a.is_floating_point():
            torch.testing.assert_close(a, b_t, atol=0.0, rtol=0.0)
        else:
            assert torch.equal(a, b_t)

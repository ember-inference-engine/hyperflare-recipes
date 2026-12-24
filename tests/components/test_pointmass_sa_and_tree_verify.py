# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TRITON_INTERPRET=1 verification for zero-DraftProbs point-mass SA tail
extensions (`PROBABILISTIC_DRAFTS`) and Narrow multi-branch tree verification.
"""

from types import SimpleNamespace

import pytest
import torch
import triton

from hyperflare_recipes.components.packed_speculation import (
    PreparedSplitVerifyRound,
    SplitProposalStorage,
)
from hyperflare_recipes.components.speculation import (
    _verify_chain_prefix_kernel,
    _verify_chain_residual_sample_kernel,
    _verify_chain_residual_sum_kernel,
)
from hyperflare_recipes.components.tree_speculation import (
    TreeSpeculationTopology,
    verify_tree_triton,
)


def _run_chain_triton(
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    safe_ids: torch.Tensor,
    valid: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    *,
    probabilistic_drafts: int,
    token_limits: torch.Tensor | None = None,
    block: int = 32,
):
    batch, width, vocab = target_probs.shape
    num_spec = width - 1
    chunks = triton.cdiv(vocab, block)
    chunks_pad = max(16, triton.next_power_of_2(chunks))
    ro_i32 = torch.zeros((batch,), dtype=torch.int32)
    pos_buf = torch.zeros((batch,), dtype=torch.int32)
    u_buf = torch.zeros((batch,), dtype=torch.float32)
    ind_acc = torch.zeros((batch,), dtype=torch.int32)
    emitted = torch.zeros((batch,), dtype=torch.int32)
    out_tokens = torch.full((batch, width), -1, dtype=torch.int64)
    out_accepted = torch.zeros((batch,), dtype=torch.int32)
    out_proposed = torch.zeros((batch,), dtype=torch.int32)
    out_offered = torch.zeros((batch,), dtype=torch.int32)
    out_rng_inc = torch.zeros((batch,), dtype=torch.int64)
    out_survival = torch.full((batch, num_spec), -1.0, dtype=torch.float32)
    tile_sums = torch.zeros((batch, chunks), dtype=torch.float32)
    tile_last = torch.full((batch, chunks), -1, dtype=torch.int32)

    limited = token_limits is not None
    tl_arg = token_limits if limited else ro_i32
    draft_arg = target_probs if probabilistic_drafts == 0 else draft_probs

    _verify_chain_prefix_kernel[(batch,)](
        draft_arg,
        target_probs,
        target_probs,
        safe_ids,
        valid,
        seeds,
        ro_i32,
        tl_arg,
        target_probs,
        seeds,
        offsets,
        pos_buf,
        u_buf,
        ind_acc,
        emitted,
        out_tokens,
        out_accepted,
        out_proposed,
        out_offered,
        out_rng_inc,
        out_survival,
        COMPACT_ROWS=1,
        WIDTH=width,
        VOCAB=vocab,
        DRAW_RES=4 * ((width + 4) // 4),
        COMPACT_TARGET=False,
        LIMITED=limited,
        HAS_DUMMY=False,
        HAS_DRAFT_SCALES=False,
        PROBABILISTIC_DRAFTS=probabilistic_drafts,
    )
    _verify_chain_residual_sum_kernel[(batch, chunks)](
        draft_arg,
        target_probs,
        target_probs,
        seeds,
        ro_i32,
        tl_arg,
        target_probs,
        pos_buf,
        tile_sums,
        tile_last,
        safe_ids,
        COMPACT_ROWS=1,
        WIDTH=width,
        VOCAB=vocab,
        CHUNKS=chunks,
        BLOCK=block,
        COMPACT_TARGET=False,
        LIMITED=limited,
        HAS_DUMMY=False,
        HAS_DRAFT_SCALES=False,
        PROBABILISTIC_DRAFTS=probabilistic_drafts,
    )
    _verify_chain_residual_sample_kernel[(batch,)](
        draft_arg,
        target_probs,
        target_probs,
        seeds,
        ro_i32,
        tl_arg,
        target_probs,
        pos_buf,
        u_buf,
        tile_sums,
        tile_last,
        out_tokens,
        safe_ids,
        COMPACT_ROWS=1,
        WIDTH=width,
        VOCAB=vocab,
        CHUNKS=chunks,
        CHUNKS_PAD=chunks_pad,
        BLOCK=block,
        COMPACT_TARGET=False,
        LIMITED=limited,
        HAS_DUMMY=False,
        HAS_DRAFT_SCALES=False,
        PROBABILISTIC_DRAFTS=probabilistic_drafts,
    )
    return out_tokens, out_accepted, out_offered, out_survival


@pytest.mark.parametrize("limited", [False, True])
def test_pointmass_sa_tail_matches_dense_onehot_bit_for_bit(limited):
    """Hybrid `DSpark[1..2] + Point-Mass SA[3..5]` with `[B, 2, V]` DraftProbs
    must produce bit-identical tokens, acceptance counts, and survival ratios
    to a dense `[B, 5, V]` control with explicit one-hot SA rows.
    """
    torch.manual_seed(2334)
    batch, width, vocab = 16, 6, 48
    prob_d = 2
    num_spec = width - 1

    target_probs = torch.softmax(torch.randn((batch, width, vocab)) * 1.4, dim=-1).contiguous()
    # Make row 0 greedy/peaked so the chain reaches the SA tail and exercises tail rejections/accepts.
    target_probs[0].zero_()
    for pos in range(width):
        target_probs[0, pos, (pos + 3) % vocab] = 1.0
    target_probs[1, 0].zero_()
    target_probs[1, 0, 5] = 1.0
    target_probs[1, 1].zero_()
    target_probs[1, 1, 6] = 1.0
    # At pos=2 (first SA tail slot), put 0.65 on token 7 and 0.35 on token 8 so residual sampling triggers.
    target_probs[1, 2].zero_()
    target_probs[1, 2, 7] = 0.65
    target_probs[1, 2, 8] = 0.35

    compact_draft_probs = torch.softmax(torch.randn((batch, prob_d, vocab)), dim=-1).contiguous()
    compact_draft_probs[0, 0].zero_()
    compact_draft_probs[0, 0, 3] = 1.0
    compact_draft_probs[0, 1].zero_()
    compact_draft_probs[0, 1, 4] = 1.0
    compact_draft_probs[1, 0].zero_()
    compact_draft_probs[1, 0, 5] = 1.0
    compact_draft_probs[1, 1].zero_()
    compact_draft_probs[1, 1, 6] = 1.0

    safe_ids = torch.randint(0, vocab, (batch, num_spec), dtype=torch.int32)
    safe_ids[0] = torch.tensor([3, 4, 5, 6, 7], dtype=torch.int32)
    safe_ids[1] = torch.tensor([5, 6, 7, 9, 10], dtype=torch.int32)

    # Dense control materializes explicit one-hot distributions for positions 2..4.
    onehot_tail = torch.nn.functional.one_hot(safe_ids[:, prob_d:].long(), vocab).to(torch.float32)
    dense_draft_probs = torch.cat((compact_draft_probs, onehot_tail), dim=1).contiguous()

    valid = torch.ones((batch,), dtype=torch.bool)
    valid[-1] = False
    seeds = torch.arange(100, 100 + batch, dtype=torch.int64)
    offsets = torch.arange(batch, dtype=torch.int64) * 16
    token_limits = (
        torch.tensor([6, 6, 4, 3, 2, 5, 6, 1, 6, 5, 4, 6, 3, 6, 5, 6], dtype=torch.int32)
        if limited
        else None
    )

    got_toks, got_acc, got_off, got_surv = _run_chain_triton(
        compact_draft_probs,
        target_probs,
        safe_ids,
        valid,
        seeds,
        offsets,
        probabilistic_drafts=prob_d,
        token_limits=token_limits,
    )
    want_toks, want_acc, want_off, want_surv = _run_chain_triton(
        dense_draft_probs,
        target_probs,
        safe_ids,
        valid,
        seeds,
        offsets,
        probabilistic_drafts=num_spec,
        token_limits=token_limits,
    )

    assert torch.equal(got_toks, want_toks)
    assert torch.equal(got_acc, want_acc)
    assert torch.equal(got_off, want_off)
    assert torch.allclose(got_surv, want_surv, atol=1e-6)
    # Row 0 must accept all 5 drafts (2 DSpark + 3 SA) and emit bonus token 8.
    assert int(got_acc[0]) == 5
    assert got_toks[0].tolist() == [3, 4, 5, 6, 7, 8]


def test_pure_pointmass_sa_zero_draft_probs_exact_distribution():
    """PROBABILISTIC_DRAFTS=0 (zero DraftProbs VRAM) must match dense one-hot
    control bit-for-bit and sample from the exact target distribution P at temp > 0.
    """
    vocab = 8
    width = 4
    trials = 512
    p0 = torch.tensor([0.30, 0.25, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02], dtype=torch.float32)
    target_probs = p0.view(1, 1, vocab).expand(trials, width, vocab).contiguous()
    safe_ids = torch.zeros((trials, width - 1), dtype=torch.int32)
    safe_ids[:, 0] = 0  # point-mass SA proposes token 0 (p=0.30)
    safe_ids[:, 1] = 1
    safe_ids[:, 2] = 2
    valid = torch.ones((trials,), dtype=torch.bool)
    seeds = torch.arange(1, trials + 1, dtype=torch.int64) * 0x9E3779B9
    offsets = torch.zeros((trials,), dtype=torch.int64)
    empty_draft_probs = torch.empty((trials, 0, vocab), dtype=torch.float32)

    out_toks, out_acc, out_off, out_surv = _run_chain_triton(
        empty_draft_probs,
        target_probs,
        safe_ids,
        valid,
        seeds,
        offsets,
        probabilistic_drafts=0,
        block=16,
    )
    # Bit-for-bit parity against dense one-hot DraftProbs on first 32 rows:
    onehot_all = torch.nn.functional.one_hot(safe_ids[:32].long(), vocab).to(torch.float32).contiguous()
    ref_toks, ref_acc, ref_off, ref_surv = _run_chain_triton(
        onehot_all,
        target_probs[:32],
        safe_ids[:32],
        valid[:32],
        seeds[:32],
        offsets[:32],
        probabilistic_drafts=width - 1,
        block=16,
    )
    assert torch.equal(out_toks[:32], ref_toks)
    assert torch.equal(out_acc[:32], ref_acc)
    assert torch.equal(out_off[:32], ref_off)
    assert torch.allclose(out_surv[:32], ref_surv, atol=1e-6)

    emp = torch.bincount(out_toks[:, 0], minlength=vocab).float() / trials
    tvd = 0.5 * (emp - p0).abs().sum().item()
    assert tvd < 0.06, f"pure point-mass SA TVD too high: {tvd:.4f} (emp={emp.tolist()})"


def test_split_verify_round_sa_extension_zero_extra_draft_probs_vram(monkeypatch):
    """PreparedSplitVerifyRound extends admitted query_lengths and drafts using
    host-staged SA tokens while keeping SplitProposalStorage.probabilities at
    prop_d columns and clamping strictly to target_token_capacity.
    """
    import hyperflare_recipes.components.packed_speculation as packed_mod

    batch, prop_w, sa_ext_d, vocab = 3, 6, 4, 32
    prop_d = prop_w - 1
    total_w = prop_w + sa_ext_d  # 10

    storage = SplitProposalStorage.allocate(batch, prop_w, vocab, device="cpu")
    storage.proposal_batch.fill_(batch)
    storage.live_rows.fill_(batch)
    storage.slots.copy_(torch.tensor([0, 1, 2], dtype=torch.int64))
    storage.generations.fill_(1)
    storage.submitted.fill_(True)
    storage.source_valid.fill_(True)
    storage.active.fill_(True)
    storage.valid.fill_(True)
    storage.candidates.copy_(torch.arange(prop_w, dtype=torch.int64).unsqueeze(0).expand(batch, -1))
    storage.drafts.copy_(torch.arange(1, prop_w, dtype=torch.int64).unsqueeze(0).expand(batch, -1))
    storage.confidence.fill_(0.95)

    query_lengths = torch.zeros((batch,), dtype=torch.int32)
    prefix_limits = torch.tensor([10, 9, 4], dtype=torch.int32)
    sa_drafts = torch.tensor(
        [
            [20, 21, 22, 23],
            [11, 12, 13, -1],
            [15, 16, 17, 18],
        ],
        dtype=torch.int32,
    )
    sa_lens = torch.tensor([4, 3, 4], dtype=torch.int32)

    captured = {}

    class _RealTritonAlloc:
        """Runs the real `causal_prefix._allocate` Triton kernel on CPU via TRITON_INTERPRET=1
        so `limit > D + 1` rejection and greedy causal allocation are genuinely exercised.
        """

        def __init__(self, confidence, slots, submitted, source_valid, limits, lengths, valid, *, token_capacity, request_capacity):
            self.token_capacity = int(token_capacity)
            self.request_capacity = int(request_capacity)
            self.depth = int(confidence.shape[1])

        def functional(self):
            return self

        def __call__(self, conf, slots, submitted, source_valid, limits, ql):
            from hyperflare_recipes.components.causal_prefix import _allocate

            b = int(conf.shape[0])
            block = max(16, triton.next_power_of_2(b))
            valid_out = torch.zeros((b,), dtype=torch.bool)
            _allocate[(1,)](
                conf,
                slots,
                submitted,
                source_valid,
                limits,
                ql,
                valid_out,
                ROW_STRIDE=conf.stride(0),
                COLUMN_STRIDE=conf.stride(1),
                B=b,
                D=self.depth,
                P=self.token_capacity,
                CAPACITY=self.request_capacity,
                BLOCK=block,
            )
            return valid_out

    monkeypatch.setattr(packed_mod, "PreparedCausalPrefixAllocation", _RealTritonAlloc)

    owner = SimpleNamespace(
        inputs=SimpleNamespace(
            query_lengths=query_lengths,
            row_slot_ids=torch.tensor([0, 1, 2], dtype=torch.int32),
            row_generations=torch.ones((batch,), dtype=torch.int64),
            live_rows=torch.tensor([batch], dtype=torch.int32),
        ),
        requests=SimpleNamespace(
            capacity=batch,
            vocab_size=vocab,
            generation=torch.ones((batch,), dtype=torch.int64),
            status=torch.ones((batch,), dtype=torch.int32),
        ),
        pool=SimpleNamespace(backing=torch.empty(0)),
        weights=SimpleNamespace(shard=SimpleNamespace(world_size=1)),
        collectives={"runtime": None, "coordinator": None},
        session=None,
    )

    def _fake_verify(admitted, *, probabilities, proposal):
        captured["probabilities_shape"] = tuple(probabilities.shape)
        captured["candidates"] = proposal.candidates.clone()
        captured["drafts"] = proposal.drafts.clone()
        captured["valid"] = proposal.valid.clone()
        captured["query_lengths"] = owner.inputs.query_lengths.clone()
        return admitted

    # Packed budget = 21 tokens: base DSpark allocates 6 + 6 + 4 = 16 -> 5 tokens
    # remaining for SA tail! Row 0 wants 4 (gets 4 -> 10), Row 1 wants 3 (clamped
    # to remaining 1 -> 7), Row 2 was below prop_w (4 < 6 -> gets 0 -> 4).
    target = SimpleNamespace(
        owner=owner,
        batch=batch,
        width=total_w,
        probabilistic_drafts=prop_d,
        target_token_capacity=21,
        verify=_fake_verify,
    )

    # Mismatched or missing target.probabilistic_drafts must fail closed at init.
    bad_target = SimpleNamespace(
        owner=owner,
        batch=batch,
        width=total_w,
        target_token_capacity=21,
        verify=_fake_verify,
    )
    with pytest.raises(ValueError, match="probabilistic_drafts"):
        PreparedSplitVerifyRound(
            bad_target,
            prefix_limits,
            storage,
            proposal_width=prop_w,
            name="bad_sa_split_verify",
            sa_extension_drafts=sa_drafts,
            sa_extension_lengths=sa_lens,
        )

    round_op = PreparedSplitVerifyRound(
        target,
        prefix_limits,
        storage,
        proposal_width=prop_w,
        name="sa_split_verify",
        sa_extension_drafts=sa_drafts,
        sa_extension_lengths=sa_lens,
    )
    round_op()

    # Zero extra DraftProbs columns allocated, and real causal_prefix._allocate accepted
    # prefix_limits > prop_w without rejecting rows!
    assert captured["probabilities_shape"] == (batch, prop_d, vocab)
    assert captured["candidates"].shape == (batch, total_w)
    assert captured["drafts"].shape == (batch, total_w - 1)
    assert captured["query_lengths"].tolist() == [10, 7, 4]
    assert captured["query_lengths"].sum().item() <= target.target_token_capacity
    assert captured["drafts"][0, prop_d:].tolist() == [20, 21, 22, 23]
    assert captured["valid"][1].all().item()  # unused slot 3 (-1) stays valid

    # Out-of-range prefix_limits (> total_w) must fail closed through real _allocate.
    storage.proposal_batch.fill_(batch)
    prefix_limits[0] = total_w + 1
    round_op()
    assert captured["query_lengths"].tolist() == [0, 0, 0]


def test_tree_speculation_presets_and_triton_lossless_distribution():
    """Verify preset ancestor bitmasks and prove Triton multi-branch tree
    verification (probabilistic DSpark + deterministic runner-up + SA branch)
    samples from the exact target distribution P with zero extra DraftProbs VRAM.
    """
    straggler = TreeSpeculationTopology.wide_root_straggler_tree()
    assert straggler.width <= 16
    assert straggler.num_probabilistic_nodes == 4  # only primary DSpark chain!
    assert straggler.ancestor_masks[0] == 1
    for i in range(1, straggler.width):
        p = straggler.parents[i]
        assert straggler.ancestor_masks[i] == (straggler.ancestor_masks[p] | (1 << i))

    deep = TreeSpeculationTopology.deep_hybrid_chain()
    assert deep.width == 16
    assert deep.num_probabilistic_nodes == 5  # 0 extra DraftProbs for 10 point-mass nodes!

    # Multi-branch tree:
    #   node 0: root
    #   node 1: parent 0, probabilistic DSpark draft (prob slot 0)
    #   node 2: parent 0, deterministic runner-up fork (token 2)
    #   node 3: parent 0, deterministic SA root branch (token 3)
    #   node 4: parent 3, deterministic SA continuation (token 1)
    topo = TreeSpeculationTopology.from_parents(
        [-1, 0, 0, 0, 3],
        [False, True, False, False, False],
    )
    assert topo.num_probabilistic_nodes == 1
    assert topo.ancestor_masks == (0b00001, 0b00011, 0b00101, 0b01001, 0b11001)

    vocab = 6
    trials = 512
    p_root = torch.tensor([0.15, 0.20, 0.25, 0.25, 0.10, 0.05], dtype=torch.float32)
    q_root = torch.tensor([0.45, 0.15, 0.10, 0.15, 0.10, 0.05], dtype=torch.float32)
    p_c3 = torch.tensor([0.05, 0.65, 0.10, 0.10, 0.05, 0.05], dtype=torch.float32)
    p_unif = torch.full((vocab,), 1.0 / vocab, dtype=torch.float32)

    target_probs = torch.empty((trials, topo.width, vocab), dtype=torch.float32)
    target_probs[:, 0] = p_root
    target_probs[:, 1] = p_unif
    target_probs[:, 2] = p_unif
    target_probs[:, 3] = p_c3
    target_probs[:, 4] = p_unif

    # DraftProbs only stores the 1 probabilistic node (NOT the 3 point-mass nodes!).
    draft_probs = q_root.view(1, 1, vocab).expand(trials, 1, vocab).contiguous()
    torch.manual_seed(7)
    d1_draws = torch.multinomial(q_root, trials, replacement=True)
    node_ids = torch.zeros((trials, topo.width), dtype=torch.int64)
    node_ids[:, 1] = d1_draws
    node_ids[:, 2] = 2
    node_ids[:, 3] = 3
    node_ids[:, 4] = 1

    seeds = torch.arange(1, trials + 1, dtype=torch.int64) * 0x517CC1B7
    offsets = torch.zeros((trials,), dtype=torch.int64)

    out_toks, out_path, out_acc = verify_tree_triton(
        topo,
        draft_probs,
        target_probs,
        node_ids,
        seeds=seeds,
        offsets=offsets,
        block_size=16,
    )

    emp_root = torch.bincount(out_toks[:, 0], minlength=vocab).float() / trials
    root_tvd = 0.5 * (emp_root - p_root).abs().sum().item()
    assert root_tvd < 0.06, f"Triton tree root TVD too high: {root_tvd:.4f}"

    # Verify child 3 continuation distribution whenever tree descended to node 3.
    took_c3 = out_path[:, 1] == 3
    assert took_c3.sum().item() > 25
    emp_c3 = torch.bincount(out_toks[took_c3, 1], minlength=vocab).float() / took_c3.sum().float()
    c3_tvd = 0.5 * (emp_c3 - p_c3).abs().sum().item()
    assert c3_tvd < 0.12, f"Triton tree child-3 TVD too high: {c3_tvd:.4f}"
    # Multi-branch tree must achieve > 1.75 tokens/step on average.
    assert (out_acc.float().mean().item() + 1.0) > 1.75


def test_tree_triton_pure_pointmass_and_duplicate_siblings():
    """Pure point-mass tree (num_probabilistic_nodes == 0) with duplicate
    sibling tokens must never double-count probability mass and must respect
    inactive `node_valid` masks.
    """
    topo = TreeSpeculationTopology.from_parents([-1, 0, 0, 0], [False, False, False, False])
    vocab = 4
    trials = 512
    p_root = torch.tensor([0.40, 0.30, 0.20, 0.10], dtype=torch.float32)
    target_probs = p_root.view(1, 1, vocab).expand(trials, topo.width, vocab).contiguous()
    # Deliberately duplicate token 0 on siblings 1 and 2, and deactivate sibling 3!
    node_ids = torch.tensor([[0, 0, 0, 1]], dtype=torch.int64).expand(trials, -1).contiguous()
    node_valid = torch.tensor([[True, True, True, False]]).expand(trials, -1).contiguous()
    empty_draft_probs = torch.empty((trials, 0, vocab), dtype=torch.float32)
    seeds = torch.arange(1, trials + 1, dtype=torch.int64) * 1000003
    offsets = torch.zeros((trials,), dtype=torch.int64)

    out_toks, out_path, _ = verify_tree_triton(
        topo,
        empty_draft_probs,
        target_probs,
        node_ids,
        node_valid=node_valid,
        seeds=seeds,
        offsets=offsets,
        block_size=16,
    )
    # Sibling 2 (duplicate of token 0) and sibling 3 (masked invalid) must NEVER be taken.
    assert not (out_path[:, 1] == 2).any().item()
    assert not (out_path[:, 1] == 3).any().item()
    emp = torch.bincount(out_toks[:, 0], minlength=vocab).float() / trials
    tvd = 0.5 * (emp - p_root).abs().sum().item()
    assert tvd < 0.06, f"pure point-mass duplicate-sibling TVD too high: {tvd:.4f}"


def test_prepared_stochastic_verification_probabilistic_drafts_admission(monkeypatch):
    """PreparedStochasticVerification enforces compact [B, probabilistic_drafts, V]
    draft probability storage and rejects out-of-range probabilistic_drafts values.
    """
    import hyperflare_recipes.components.speculation as spec_mod
    from hyperflare_recipes.components.speculation import PreparedStochasticVerification

    batch, width, vocab = 2, 6, 16
    requests = SimpleNamespace(
        capacity=batch,
        vocab_size=vocab,
        generation=torch.ones((batch,), dtype=torch.int64),
        status=torch.ones((batch,), dtype=torch.int32),
        seed=torch.zeros((batch,), dtype=torch.int64),
    )
    rng = SimpleNamespace(
        generation=torch.ones((batch,), dtype=torch.int64),
        target_offset=torch.zeros((batch,), dtype=torch.int64),
    )
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.ones((batch,), dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    draft_ids = torch.zeros((batch, width - 1), dtype=torch.int64)
    target_probs = torch.full((batch, width, vocab), 1.0 / vocab, dtype=torch.float32)

    compact_dp = torch.full((batch, 2, vocab), 1.0 / vocab, dtype=torch.float32)
    verifier = PreparedStochasticVerification(
        compact_dp,
        draft_ids,
        target_probs,
        requests,
        slots,
        generations,
        live_rows,
        rng=rng,
        probabilistic_drafts=2,
    )
    assert verifier.probabilistic_drafts == 2
    assert verifier.probability_masks == ()

    zero_dp = torch.empty((batch, 0, vocab), dtype=torch.float32)
    zero_verifier = PreparedStochasticVerification(
        zero_dp,
        draft_ids,
        target_probs,
        requests,
        slots,
        generations,
        live_rows,
        rng=rng,
        probabilistic_drafts=0,
    )
    assert zero_verifier.probabilistic_drafts == 0

    for bad_prob_d in (-1, width):
        with pytest.raises(ValueError, match="probabilistic_drafts"):
            PreparedStochasticVerification(
                compact_dp,
                draft_ids,
                target_probs,
                requests,
                slots,
                generations,
                live_rows,
                rng=rng,
                probabilistic_drafts=bad_prob_d,
            )

    # Full-width draft_probs must be rejected when probabilistic_drafts=2.
    full_dp = torch.full((batch, width - 1, vocab), 1.0 / vocab, dtype=torch.float32)
    with pytest.raises(ValueError, match="draft_probs"):
        PreparedStochasticVerification(
            full_dp,
            draft_ids,
            target_probs,
            requests,
            slots,
            generations,
            live_rows,
            rng=rng,
            probabilistic_drafts=2,
        )

    # Exercise PreparedStochasticVerification.run() on CPU for both prob_d=2 and prob_d=0,
    # verifying implicit one-hot expansion for positions >= prob_d without indexing probability_masks.
    captured_draft_probs = []

    def _fake_chain(dp, safe_ids, tp, ind_acc, emit_d, *, seed, offset):
        captured_draft_probs.append(dp.clone())
        emit_d.fill_(width - 1)
        return torch.zeros((batch, width), dtype=torch.int64), ind_acc, emit_d

    monkeypatch.setattr(spec_mod, "verify_chain", _fake_chain)
    for ver, exp_prob_d in ((verifier, 2), (zero_verifier, 0)):
        ver._prepared = True
        scratch = {name: getattr(ver, name) for name in ver.layout}
        draft_ids_row = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.int64)
        ver.drafts = draft_ids_row
        out = ver.run(scratch, ver.draft_probs, target_probs, ver.target_valid)
        assert out.valid.all().item()
        dp_seen = captured_draft_probs[-1]
        assert dp_seen.shape == (batch, width - 1, vocab)
        expected_tail = torch.nn.functional.one_hot(draft_ids_row[:, exp_prob_d:], vocab).to(torch.float32)
        assert torch.equal(dp_seen[:, exp_prob_d:, :], expected_tail)


def test_tree_triton_input_validation_and_fail_closed():
    """verify_tree_triton validates tensor shapes/dtypes (including draft_probs when
    num_prob == 0) and fails closed per row on inactive root, out-of-range IDs,
    or unnormalized/NaN probability distributions.
    """
    topo = TreeSpeculationTopology.from_parents([-1, 0, 0], [False, False, False])
    batch, vocab = 4, 8
    p_good = torch.full((vocab,), 1.0 / vocab, dtype=torch.float32)
    target_probs = p_good.view(1, 1, vocab).expand(batch, topo.width, vocab).clone().contiguous()
    empty_dp = torch.empty((batch, 0, vocab), dtype=torch.float32)
    node_ids = torch.tensor([[0, 1, 2]] * batch, dtype=torch.int64)
    node_valid = torch.ones((batch, topo.width), dtype=torch.bool)
    seeds = torch.arange(1, batch + 1, dtype=torch.int64)
    offsets = torch.zeros((batch,), dtype=torch.int64)

    # Wrong draft_probs shape when num_prob == 0 must raise ValueError.
    with pytest.raises(ValueError, match="draft_probs"):
        verify_tree_triton(
            topo,
            torch.zeros((batch, 1, vocab), dtype=torch.float32),
            target_probs,
            node_ids,
            node_valid=node_valid,
            seeds=seeds,
            offsets=offsets,
            block_size=16,
        )

    # Wrong node_token_ids dtype must raise ValueError.
    with pytest.raises(ValueError, match="node_token_ids"):
        verify_tree_triton(
            topo,
            empty_dp,
            target_probs,
            node_ids.to(torch.int32),
            node_valid=node_valid,
            seeds=seeds,
            offsets=offsets,
            block_size=16,
        )

    # Row 0: valid; Row 1: inactive root; Row 2: out-of-range active draft ID; Row 3: NaN prob.
    node_valid[1, 0] = False
    node_ids[2, 1] = vocab + 5
    target_probs[3, 0, 0] = float("nan")
    out_toks, _out_path, out_acc = verify_tree_triton(
        topo,
        empty_dp,
        target_probs,
        node_ids,
        node_valid=node_valid,
        seeds=seeds,
        offsets=offsets,
        block_size=16,
    )
    assert out_toks[0, 0].item() >= 0
    for bad_row in (1, 2, 3):
        assert (out_toks[bad_row] == -1).all().item()
        assert int(out_acc[bad_row]) == 0


def test_tree_32_node_ancestor_masks_int64_and_bf16_draft_mass_tolerance():
    """Review 9306 follow-up: 32-node trees must not overflow int32 on bit 31 in
    `to_device_tables`, and valid uniform BF16 `draft_probs` over a large vocab
    must not fail closed under FP32 1e-4 tolerance.
    """
    parents = [-1] + list(range(31))
    is_prob = [False] * 32
    topo32 = TreeSpeculationTopology.from_parents(parents, is_prob)
    tables = topo32.to_device_tables("cpu")
    assert tables["ancestor_masks"].dtype == torch.int64
    assert int(tables["ancestor_masks"][31]) == (1 << 32) - 1

    # Uniform BF16 distribution over a non-power-of-two vocab drifts by >1e-4 after BF16 rounding.
    topo_bf16 = TreeSpeculationTopology.from_parents([-1, 0], [False, True])
    vocab = 1000
    p_fp32 = torch.full((1, 1, vocab), 1.0 / vocab, dtype=torch.float32)
    dp_bf16 = p_fp32.to(torch.bfloat16).contiguous()
    assert abs(dp_bf16.float().sum().item() - 1.0) > 1e-4
    tp = torch.full((1, 2, vocab), 1.0 / vocab, dtype=torch.float32).contiguous()
    node_ids = torch.tensor([[0, 5]], dtype=torch.int64)
    out_toks, _, _ = verify_tree_triton(
        topo_bf16,
        dp_bf16,
        tp,
        node_ids,
        seeds=torch.tensor([7], dtype=torch.int64),
        offsets=torch.tensor([0], dtype=torch.int64),
        block_size=256,
    )
    assert out_toks[0, 0].item() >= 0


def test_parallel_draft_round_probabilistic_drafts_validation_and_compact_storage(monkeypatch):
    """PreparedParallelDraftRound enforces target-only full-vocab admission for
    `probabilistic_drafts < width - 1`, sizes `probability_shape` /
    `probabilities` strictly to `[B, probabilistic_drafts, V]`, and forwards
    `probabilistic_drafts` to `PreparedStochasticVerification`.
    """
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.state import StateLayout

    import hyperflare_recipes.components.paged_batch as batch_module
    import hyperflare_recipes.components.parallel_draft as pd_mod
    from hyperflare_recipes.components.paged_batch import BatchInputs
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    dummy_owner = SimpleNamespace(
        vocabulary_parallel_sampling=False,
        vocabulary_top_k=None,
    )
    # Must fail closed on proposal-generating or proposal-only rounds.
    with pytest.raises(ValueError, match="full-vocabulary target-only"):
        PreparedParallelDraftRound(
            dummy_owner, 2, 10, "bad_gen", generate_proposals=True, probabilistic_drafts=5
        )
    with pytest.raises(ValueError, match="full-vocabulary target-only"):
        PreparedParallelDraftRound(
            dummy_owner, 2, 10, "bad_prop", generate_proposals=False, proposal_only=True, probabilistic_drafts=5
        )
    with pytest.raises(ValueError, match="probabilistic_drafts"):
        PreparedParallelDraftRound(
            dummy_owner, 2, 10, "bad_range", generate_proposals=False, probabilistic_drafts=10
        )

    sparse_owner = SimpleNamespace(vocabulary_parallel_sampling=False, vocabulary_top_k=16)
    with pytest.raises(ValueError, match="full-vocabulary target-only"):
        PreparedParallelDraftRound(
            sparse_owner, 2, 10, "bad_sparse", generate_proposals=False, probabilistic_drafts=5
        )

    # Positive end-to-end target-only round construction + prepare() forwarding.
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
    captured_verify_kwargs = {}

    class _StubTargetDist:
        def __init__(self, *args, **kwargs):
            self.probabilities = torch.full((2, 16, 16), 1.0 / 16.0, dtype=torch.float32)
            self.valid = torch.ones((2, 16), dtype=torch.bool)
            self.layout = {}

        def prepare(self):
            return self

        def functional(self, **kwargs):
            return self

    class _StubVerify:
        def __init__(self, draft_probs, drafts, target_probs, *args, **kwargs):
            captured_verify_kwargs["draft_probs_shape"] = tuple(draft_probs.shape)
            captured_verify_kwargs["drafts_shape"] = tuple(drafts.shape)
            captured_verify_kwargs["probabilistic_drafts"] = kwargs.get("probabilistic_drafts")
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

    monkeypatch.setattr(pd_mod, "PreparedSpeculativeDistributions", _StubTargetDist)
    monkeypatch.setattr(pd_mod, "PreparedStochasticVerification", _StubVerify)
    monkeypatch.setattr(pd_mod, "PreparedSpeculativeCommit", _StubCommit)
    monkeypatch.setattr(pd_mod, "prepare_sampling_broadcasts", lambda *args, **kwargs: None)

    batch, width, prob_d, vocab = 2, 16, 5, 16
    layout = StateLayout.from_specs((("rotary_offset", (1,), torch.int64),))
    pool = SimpleNamespace(
        layout=layout,
        backing=torch.zeros((batch, 1)),
        memory_capacity=torch.tensor([5, 16]),
    )
    decoder = SimpleNamespace(
        local_logits=torch.zeros((batch * width, vocab), dtype=torch.float32),
        logits=torch.zeros((batch * width, vocab), dtype=torch.float32),
        scratch=SimpleNamespace(logits=torch.zeros((batch * width, vocab), dtype=torch.float32)),
        auxiliary=SimpleNamespace(),
        release_outputs=lambda: None,
    )
    owner = SimpleNamespace(
        pool=pool,
        inputs=BatchInputs.allocate(batch * width, 1, "cpu", capacity=batch),
        requests=DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=batch),
        weights=SimpleNamespace(
            shard=SimpleNamespace(world_size=1, rank=0),
            config=SimpleNamespace(draft=SimpleNamespace(noise_token=0)),
        ),
        tables=None,
        scratch=SimpleNamespace(rows=lambda *a, **kw: None),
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
        collectives={"runtime": None, "coordinator": None, "vocabulary_runtime": None},
        session=None,
        page_tokens=64,
        block_size=4,
    )
    round_op = PreparedParallelDraftRound(
        owner,
        batch,
        width,
        "sa_target_round",
        generate_proposals=False,
        target_token_capacity=batch * width,
        probabilistic_drafts=prob_d,
    )
    assert round_op.probabilistic_drafts == prob_d
    assert round_op.probability_shape == (batch, prob_d, vocab)
    assert tuple(round_op.probabilities.shape) == (batch, prob_d, vocab)
    round_op.prepare()
    assert captured_verify_kwargs == {
        "draft_probs_shape": (batch, prob_d, vocab),
        "drafts_shape": (batch, width - 1),
        "probabilistic_drafts": prob_d,
    }

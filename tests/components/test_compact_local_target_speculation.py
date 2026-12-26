# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and Triton-interpreter tests for compact local full-vocab target speculation."""

from functools import partial
import os
from types import SimpleNamespace

import pytest
import torch
import triton

import hyperflare_recipes.components.parallel_draft as parallel_draft_mod
import hyperflare_recipes.components.speculation as spec_mod
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
    _expand_compact_probabilities,
    _mark_compact_target_used,
    _target_scores_compact_finish,
    _target_scores_compact_kernel,
    _target_scores_finish,
    _target_scores_kernel,
    _validate_compact_target_blocks,
    _validate_compact_target_finish,
)
from hyperflare_recipes.recipes.deepseek41 import decoder as ds_decoder_mod
from hyperflare_recipes.recipes.ergo import decoder as ergo_decoder_mod
from hyperflare_recipes.recipes.inkling2 import decoder as inkling_decoder_mod
from hyperflare_recipes.recipes.inkling2 import mini_decoder as inkling_mini_decoder_mod
from ignition.components.sampling import DeviceRequestState, RUNNING


def _pack_metadata(sample_limits: list[int], width: int, compact_rows: int):
    batch = len(sample_limits)
    token_requests = torch.zeros((compact_rows,), dtype=torch.int64)
    query_start_loc = torch.zeros((batch + 1,), dtype=torch.int32)
    sample_indices = torch.zeros((batch, width), dtype=torch.int64)
    cursor = 0
    for row, lim in enumerate(sample_limits):
        query_start_loc[row] = cursor
        for col in range(lim):
            token_requests[cursor] = row
            sample_indices[row, col] = cursor
            cursor += 1
    query_start_loc[batch] = cursor
    return (
        token_requests,
        query_start_loc,
        sample_indices.reshape(-1).contiguous(),
        torch.tensor(sample_limits, dtype=torch.int32),
    )


def _expand_logits(compact_logits: torch.Tensor, sample_indices: torch.Tensor, sample_limits: torch.Tensor, width: int):
    batch = sample_limits.shape[0]
    vocab = compact_logits.shape[1]
    out = torch.full((batch, width, vocab), -9.0, dtype=compact_logits.dtype)
    idx = sample_indices.view(batch, width)
    for row in range(batch):
        for col in range(int(sample_limits[row].item())):
            out[row, col] = compact_logits[int(idx[row, col].item())]
    return out


def _make_request_state(batch: int, vocab: int, *, capacity: int | None = None):
    cap = max(batch, capacity or batch)
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=cap)
    state.status[:batch] = RUNNING
    state.generation[:batch] = 1
    state.top_k[:batch] = 0
    state.parameters[:batch] = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.ones((batch,), dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    return state, slots, generations, live_rows


def _alloc_layout(layout):
    return {name: torch.empty(shape, dtype=dtype) for name, (shape, dtype) in layout.items()}


def test_compact_distribution_and_verification_validation():
    batch, width, vocab, compact_rows = 4, 4, 32, 7
    state, slots, generations, live_rows = _make_request_state(batch, vocab)
    candidates = torch.zeros((batch, width), dtype=torch.int64)
    token_requests, query_start_loc, sample_indices, sample_limits = _pack_metadata([3, 0, 2, 1], width, compact_rows)
    compact_logits = torch.randn((compact_rows, vocab), dtype=torch.float32)

    with pytest.raises(ValueError, match="positive integer"):
        PreparedSpeculativeDistributions.scratch_layout(batch, width, vocab, compact_rows=0)
    with pytest.raises(ValueError, match="chunk_width"):
        PreparedSpeculativeDistributions.scratch_layout(batch, width, vocab, chunk_width=2, compact_rows=compact_rows)
    with pytest.raises(ValueError, match="together"):
        PreparedSpeculativeDistributions(
            compact_logits, state, slots, generations, live_rows, candidates,
            compact_batch=batch, compact_width=width,
        )
    with pytest.raises(ValueError, match="chunk_width"):
        PreparedSpeculativeDistributions(
            compact_logits, state, slots, generations, live_rows, candidates,
            chunk_width=2,
            compact_batch=batch, compact_width=width,
            token_requests=token_requests, query_start_loc=query_start_loc,
            sample_indices=sample_indices, sample_limits=sample_limits,
        )
    with pytest.raises(ValueError, match="sample_indices"):
        PreparedSpeculativeDistributions(
            compact_logits, state, slots, generations, live_rows, candidates,
            compact_batch=batch, compact_width=width,
            token_requests=token_requests, query_start_loc=query_start_loc,
            sample_indices=sample_indices.to(torch.int32), sample_limits=sample_limits,
        )

    compact_dist = PreparedSpeculativeDistributions(
        compact_logits, state, slots, generations, live_rows, candidates,
        compact_batch=batch, compact_width=width,
        token_requests=token_requests, query_start_loc=query_start_loc,
        sample_indices=sample_indices, sample_limits=sample_limits,
    )
    compact_dist._prepared = True
    compact_dist.release_scratch()
    with pytest.raises(ValueError, match="token_requests"):
        compact_dist._run(_alloc_layout(compact_dist.layout), compact_logits, lambda *a: None)

    dense_logits = torch.randn((batch, width, vocab), dtype=torch.float32)
    dense_dist = PreparedSpeculativeDistributions(dense_logits, state, slots, generations, live_rows, candidates)
    dense_dist._prepared = True
    with pytest.raises(ValueError, match="compact logits"):
        dense_dist._run(
            _alloc_layout(dense_dist.layout), dense_logits, lambda *a: None,
            sample_indices=sample_indices,
        )

    layout = PreparedStochasticVerification.scratch_layout(batch, width, vocab, consume_inputs=True, compact_target=True)
    assert "safe_draft_probs" not in layout
    assert layout["safe_target_probs"] == ((batch, width, vocab), torch.float32)

    rng = SpeculativeRngState.allocate("cpu", capacity=batch)
    draft_probs = torch.full((batch, width - 1, vocab), 1.0 / vocab)
    draft_ids = torch.zeros((batch, width - 1), dtype=torch.int64)
    target_probs = torch.full((compact_rows, vocab), 1.0 / vocab)
    with pytest.raises(ValueError, match="together"):
        PreparedStochasticVerification(
            draft_probs, draft_ids, target_probs, state, slots, generations, live_rows,
            rng=rng, sample_indices=sample_indices,
        )
    verify = PreparedStochasticVerification(
        draft_probs, draft_ids, target_probs, state, slots, generations, live_rows,
        rng=rng, sample_indices=sample_indices, sample_limits=sample_limits,
    )
    assert len(verify.probability_masks) == 1
    verify._prepared = True
    verify.release_scratch()
    assert verify.sample_indices is None and verify.sample_limits is None
    with pytest.raises(ValueError, match="sample_indices and sample_limits"):
        verify.run(
            _alloc_layout(verify.layout), draft_probs, target_probs,
            torch.ones((batch, width), dtype=torch.bool),
        )

    dense_verify = PreparedStochasticVerification(
        draft_probs, draft_ids, torch.full((batch, width, vocab), 1.0 / vocab),
        state, slots, generations, live_rows, rng=rng,
    )
    dense_verify._prepared = True
    with pytest.raises(ValueError, match="compact target_probs"):
        dense_verify.run(
            _alloc_layout(dense_verify.layout), draft_probs,
            torch.full((batch, width, vocab), 1.0 / vocab),
            torch.ones((batch, width), dtype=torch.bool),
            sample_indices=sample_indices, sample_limits=sample_limits,
        )


@pytest.mark.parametrize("filter_batch", [None, 4])
@pytest.mark.parametrize("reuses_scores", [False, True])
def test_compact_distributions_cpu_parity(filter_batch, reuses_scores):
    torch.manual_seed(17)
    batch, width, vocab, compact_rows = 4, 4, 64, 9
    state, slots, generations, live_rows = _make_request_state(batch, vocab)
    state.histogram[0, 3] = 2
    state.histogram[2, 7] = 1
    state.parameters[0] = torch.tensor([0.75, 1.0, 0.0, 1.25, 0.3, 0.15])
    state.parameters[1] = torch.tensor([1.1, 1.0, 0.0, 1.0, 0.0, 0.0])
    state.parameters[2] = torch.tensor([0.5, 1.0, 0.0, 1.4, 0.2, 0.05])
    state.parameters[3] = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    candidates = torch.tensor([
        [3, 5, 3, 1],
        [0, 1, 2, 3],
        [7, 8, 9, 10],
        [2, 2, 4, 6],
    ], dtype=torch.int64)
    sample_limits_list = [4, 0, 2, 1]  # sum=7 < compact_rows=9 leaves 2 unpacked tail rows
    token_limits = torch.tensor([3, 2, 2, 1], dtype=torch.int32)
    token_requests, query_start_loc, sample_indices, sample_limits = _pack_metadata(
        sample_limits_list, width, compact_rows,
    )
    compact_logits = torch.randn((compact_rows, vocab), dtype=torch.float32)
    compact_logits[6, 11] = float("nan")  # row 3 col 0 NaN
    compact_logits[7:] = float("nan")  # corrupt trailing unpacked rows must stay harmless
    dense_logits = _expand_logits(compact_logits, sample_indices, sample_limits, width)

    words = (vocab + 31) // 32
    packed_grammar = torch.full((batch, width, words), -1, dtype=torch.int32)
    packed_grammar[0, 1, 0] = 0b10110111
    packed_grammar[2, 0, 1] = 0x0F0F0F0F

    compact_dist = PreparedSpeculativeDistributions(
        compact_logits, state, slots, generations, live_rows, candidates,
        packed_grammar_mask=packed_grammar, token_limits=token_limits,
        filter_batch=filter_batch,
        compact_batch=batch, compact_width=width,
        token_requests=token_requests, query_start_loc=query_start_loc,
        sample_indices=sample_indices, sample_limits=sample_limits,
    )
    dense_dist = PreparedSpeculativeDistributions(
        dense_logits, state, slots, generations, live_rows, candidates,
        packed_grammar_mask=packed_grammar, token_limits=token_limits,
    )
    compact_dist._prepared = True
    dense_dist._prepared = True
    compact_dist.library_scratch = None
    dense_dist.library_scratch = None

    def fake_filter(scores, _top_k, _top_p, _lib0, _lib1, out, _ws):
        probs = torch.softmax(scores, dim=-1)
        if reuses_scores:
            scores.copy_(probs)
            return scores
        out.copy_(probs)
        return out

    def fake_norm_compact(inp, _params, out, valid):
        out.copy_(inp)
        # Clear row index 1 of whichever slice includes global compact row 4 (batch row 2, col 0) via exact match.
        if inp.shape[0] == compact_rows:
            valid[4, 0] = False
        elif out.data_ptr() == compact_scratch["probabilities"][4:].data_ptr():
            valid[0, 0] = False

    def fake_norm_dense(inp, _params, out, valid):
        out.copy_(inp)
        valid[2, 0] = False

    compact_scratch = _alloc_layout(compact_dist.layout)
    dense_scratch = _alloc_layout(dense_dist.layout)
    compact_dist.normalization = SimpleNamespace(run=fake_norm_compact, functional=lambda: None)
    dense_dist.normalization = SimpleNamespace(run=fake_norm_dense, functional=lambda: None)

    compact_probs = compact_dist._run(compact_scratch, compact_logits, fake_filter, reuses_scores=reuses_scores)
    dense_probs = dense_dist._run(dense_scratch, dense_logits, fake_filter, reuses_scores=reuses_scores)

    idx_2d = sample_indices.view(batch, width)
    for row in range(batch):
        for col in range(width):
            if col < sample_limits_list[row]:
                assert compact_scratch["valid"][row, col].item() == dense_scratch["valid"][row, col].item()
                if compact_scratch["valid"][row, col].item():
                    t = int(idx_2d[row, col].item())
                    torch.testing.assert_close(compact_probs[t], dense_probs[row, col], atol=1e-6, rtol=1e-6)
            else:
                assert not compact_scratch["valid"][row, col].item()
    assert not compact_scratch["valid"][2, 0].item()  # re-scattered after normalization cleared compact_valid[4]
    assert not compact_scratch["valid"][3, 0].item()  # NaN logit rejected
    assert not compact_scratch["compact_valid"][7].item()
    assert not compact_scratch["compact_valid"][8].item()


def test_compact_stochastic_verification_cpu_parity(monkeypatch):
    torch.manual_seed(23)
    batch, width, vocab, compact_rows = 4, 4, 32, 9
    state, slots, generations, live_rows = _make_request_state(batch, vocab)
    rng = SpeculativeRngState.allocate("cpu", capacity=batch)
    draft_probs = torch.softmax(torch.randn((batch, width - 1, vocab)), dim=-1)
    draft_ids = torch.randint(0, vocab, (batch, width - 1), dtype=torch.int64)
    sample_limits_list = [3, 1, 2, 1]  # row 1 short-packed relative to token_limits=2 -> fail-closed
    token_limits = torch.tensor([3, 2, 2, 1], dtype=torch.int32)
    token_requests, query_start_loc, sample_indices, sample_limits = _pack_metadata(
        sample_limits_list, width, compact_rows,
    )
    compact_target = torch.softmax(torch.randn((compact_rows, vocab)), dim=-1)
    compact_target[6] = -1.0  # row 3 col 0 invalid probability distribution
    compact_target[7:] = float("nan")  # unused tail row must be ignored
    dense_target = torch.full((batch, width, vocab), 1.0 / vocab)
    idx_2d = sample_indices.view(batch, width)
    for row, lim in enumerate(sample_limits_list):
        for col in range(lim):
            dense_target[row, col] = compact_target[int(idx_2d[row, col].item())]
    target_valid = torch.ones((batch, width), dtype=torch.bool)
    dense_target_valid = target_valid.clone()
    dense_target_valid[1, 1] = False

    captured = {}

    def _capture(tag):
        def _fake_verify_chain(sd, sids, st, ind_acc, emitted, *, seed, offset):
            captured[tag] = (sd.clone(), st.clone(), sids.clone())
            emitted.zero_()
            return torch.zeros((batch, width), dtype=torch.int64), None, None

        return _fake_verify_chain

    def _cpu_mask(source, destination, valid, limits, dummy):
        cols = torch.arange(source.shape[1])
        keep = valid[:, None] & (cols[None, :] < limits[:, None] - 1)
        destination.copy_(torch.where(keep[:, :, None], source, dummy))

    dummy = (torch.arange(vocab) == 5).float()
    compact_verify = PreparedStochasticVerification(
        draft_probs, draft_ids, compact_target, state, slots, generations, live_rows,
        rng=rng, target_valid=target_valid, token_limits=token_limits, dummy=dummy,
        sample_indices=sample_indices, sample_limits=sample_limits,
    )
    dense_verify = PreparedStochasticVerification(
        draft_probs, draft_ids, dense_target, state, slots, generations, live_rows,
        rng=rng, target_valid=dense_target_valid, token_limits=token_limits, dummy=dummy,
    )
    compact_verify._prepared = True
    dense_verify._prepared = True
    compact_verify.probability_masks[0].run_disjoint = _cpu_mask
    dense_verify.probability_masks[0].run_disjoint = _cpu_mask
    dense_verify.probability_masks[1].run_disjoint = lambda s, d, v, l, dm: d.copy_(
        torch.where((v[:, None] & (torch.arange(s.shape[1])[None, :] < l[:, None]))[:, :, None], s, dm)
    )

    monkeypatch.setattr(spec_mod, "verify_chain", _capture("compact"))
    c_out = compact_verify.run(_alloc_layout(compact_verify.layout), draft_probs, compact_target, target_valid, disjoint=True)
    monkeypatch.setattr(spec_mod, "verify_chain", _capture("dense"))
    d_out = dense_verify.run(_alloc_layout(dense_verify.layout), draft_probs, dense_target, dense_target_valid, disjoint=True)

    assert c_out.valid.tolist() == [True, False, True, False]
    assert torch.equal(c_out.valid, d_out.valid)
    torch.testing.assert_close(captured["compact"][0], captured["dense"][0])
    torch.testing.assert_close(captured["compact"][1], captured["dense"][1])
    assert torch.equal(captured["compact"][2], captured["dense"][2])


def test_triton_compact_kernels_interpret():
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("run with TRITON_INTERPRET=1 to interpret Triton compact target kernels on CPU")
    torch.manual_seed(31)
    # Keep DeviceRequestState capacity <= 64 so the end-to-end kernel parity test
    # also runs under uv.lock's pinned ignition (MAX_CONCURRENCY = 64).
    batch, width, vocab, block = 64, 3, 96, 64
    blocks = triton.cdiv(vocab, block)
    block_count = max(16, triton.next_power_of_2(blocks))
    state, slots, generations, live_rows = _make_request_state(batch, vocab, capacity=batch)
    slots[37] = slots[3]
    state.histogram[0, 4] = 2
    state.parameters[0] = torch.tensor([0.8, 0.9, 0.0, 1.3, 0.25, 0.1])
    state.top_k[0] = 12
    candidates = torch.randint(0, vocab, (batch, width), dtype=torch.int64)
    sample_limits_list = [0] * batch
    sample_limits_list[0] = 3
    sample_limits_list[3] = 2
    sample_limits_list[37] = 1
    sample_limits_list[63] = 2
    compact_rows = sum(sample_limits_list) + 2
    token_limits = torch.ones((batch,), dtype=torch.int32)
    token_limits[0] = 2  # col 2 >= token_limits[0]
    token_limits[3] = 2
    token_limits[37] = 1
    token_limits[63] = 2
    token_requests, query_start_loc, sample_indices, sample_limits = _pack_metadata(
        sample_limits_list, width, compact_rows,
    )
    compact_logits = torch.randn((compact_rows, vocab), dtype=torch.float32)
    compact_logits[7, 13] = float("nan")  # row 63 col 1 NaN
    compact_logits[8:] = float("nan")
    dense_logits = _expand_logits(compact_logits, sample_indices, sample_limits, width)
    words = (vocab + 31) // 32
    packed_grammar = torch.full((batch, width, words), -1, dtype=torch.int32)
    packed_grammar[0, 1, 0] = 0x55555555

    c_scores = torch.zeros((compact_rows, vocab), dtype=torch.float32)
    c_bmax = torch.zeros((compact_rows, blocks), dtype=torch.float32)
    c_max = torch.empty((compact_rows,), dtype=torch.float32)
    c_valid = torch.empty((compact_rows,), dtype=torch.bool)
    c_topk = torch.empty((compact_rows,), dtype=torch.int32)
    c_topp = torch.empty((compact_rows,), dtype=torch.float32)
    _target_scores_compact_kernel[(compact_rows, blocks)](
        compact_logits, state.histogram, candidates, slots, state.parameters,
        state.grammar_mask, state.grammar_enabled, c_scores, c_bmax, packed_grammar,
        token_requests, query_start_loc, token_limits,
        state.histogram.stride(0), state.grammar_mask.stride(0), 0, candidates.stride(0),
        packed_grammar.stride(0), packed_grammar.stride(1),
        CAPACITY=state.capacity, BATCH=batch, WIDTH=width, V=vocab,
        PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
        HAS_3D_GRAMMAR=False, HAS_PACKED_GRAMMAR=True, HAS_TOKEN_LIMITS=True,
        BLOCK=block, BLOCKS=blocks,
    )
    _target_scores_compact_finish[(compact_rows,)](
        c_bmax, candidates, slots, generations, live_rows,
        state.generation, state.status, state.top_k, state.parameters,
        state.grammar_enabled, slots, token_limits, token_requests, query_start_loc,
        c_max, c_valid, c_topk, c_topp,
        candidates.stride(0), CAPACITY=state.capacity, BATCH=batch,
        WIDTH=width, V=vocab, PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
        HAS_3D_GRAMMAR=False, GRAMMAR_ROWS=0, HAS_PACKED_GRAMMAR=True,
        HAS_TOKEN_LIMITS=True, BLOCKS=blocks, BLOCK_COUNT=block_count,
        RUNNING_STATE=RUNNING,
    )

    d_scores = torch.zeros((batch, width, vocab), dtype=torch.float32)
    d_bmax = torch.zeros((batch * width, blocks), dtype=torch.float32)
    d_max = torch.empty((batch, width), dtype=torch.float32)
    d_valid = torch.empty((batch, width), dtype=torch.bool)
    d_topk = torch.empty((batch * width,), dtype=torch.int32)
    d_topp = torch.empty((batch * width,), dtype=torch.float32)
    _target_scores_kernel[(batch * width, blocks)](
        dense_logits, state.histogram, candidates, slots, state.parameters,
        state.grammar_mask, state.grammar_enabled, d_scores, d_bmax, packed_grammar,
        state.histogram.stride(0), state.grammar_mask.stride(0), 0, candidates.stride(0),
        packed_grammar.stride(0), packed_grammar.stride(1),
        CAPACITY=state.capacity, WIDTH=width, V=vocab,
        PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
        HAS_3D_GRAMMAR=False, HAS_PACKED_GRAMMAR=True, BLOCK=block, BLOCKS=blocks,
    )
    _target_scores_finish[(batch * width,)](
        d_bmax, candidates, slots, generations, live_rows,
        state.generation, state.status, state.top_k, state.parameters,
        state.grammar_enabled, slots, token_limits,
        d_max, d_valid, d_topk, d_topp,
        candidates.stride(0), CAPACITY=state.capacity, BATCH=batch,
        WIDTH=width, V=vocab, PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
        HAS_3D_GRAMMAR=False, GRAMMAR_ROWS=0, HAS_PACKED_GRAMMAR=True,
        HAS_TOKEN_LIMITS=True, BLOCKS=blocks, BLOCK_COUNT=block_count,
        RUNNING_STATE=RUNNING, COL_OFFSET=0, TOTAL_WIDTH=width,
    )

    idx_2d = sample_indices.view(batch, width)
    for row in (0, 3, 37, 63):
        for col in range(sample_limits_list[row]):
            t = int(idx_2d[row, col].item())
            assert c_valid[t].item() == d_valid[row, col].item()
            if col < int(token_limits[row].item()):
                torch.testing.assert_close(c_scores[t], d_scores[row, col], equal_nan=True)
                torch.testing.assert_close(c_max[t], d_max[row, col], equal_nan=True)
                assert c_topk[t].item() == d_topk[row * width + col].item()
                assert c_topp[t].item() == d_topp[row * width + col].item()
    assert c_valid[0].item() and c_valid[1].item() and not c_valid[2].item()
    assert not c_valid[3].item() and not c_valid[4].item() and not c_valid[5].item()  # dup slots 3 & 37
    assert c_valid[6].item() and not c_valid[7].item()  # row 63 col 1 NaN
    assert not c_valid[8].item() and not c_valid[9].item()

    # Validate + expand compact target probabilities (including out-of-range index and short sample_limit).
    vb, vw, vc = 4, 3, 6
    _, _, v_idx, v_slim = _pack_metadata([2, 1, 2, 1], vw, vc)
    v_idx = v_idx.clone()
    v_idx[3 * vw + 0] = 99  # out-of-range compact index on row 3 col 0 -> fail closed
    v_tlim = torch.tensor([2, 2, 2, 1], dtype=torch.int32)  # row 1 col 1 >= sample_limit=1 -> fail closed
    c_probs = torch.softmax(torch.randn((vc, vocab), dtype=torch.float32), dim=-1)
    c_probs[4] = 0.25  # row 2 col 1 bad mass -> fail closed
    c_probs[5] = float("nan")  # unreferenced compact row -> skipped cleanly
    compact_used = torch.zeros((vc,), dtype=torch.int32)
    _mark_compact_target_used[(1,)](
        v_idx, v_slim, v_tlim, compact_used,
        BATCH=vb, COMPACT_ROWS=vc, WIDTH=vw, LIMITED=True, BLOCK=32,
    )
    assert compact_used.tolist() == [1, 1, 1, 1, 1, 0]
    bvalid = torch.empty((vc, blocks), dtype=torch.int32)
    bmass = torch.empty((vc, blocks), dtype=torch.float32)
    valid_rows = torch.ones((vb,), dtype=torch.bool)
    _validate_compact_target_blocks[(vc, blocks)](
        c_probs, compact_used, bvalid, bmass, V=vocab, BLOCK=block, BLOCKS=blocks,
    )
    _validate_compact_target_finish[(vb,)](
        bvalid, bmass, v_idx, v_slim, v_tlim, valid_rows,
        COMPACT_ROWS=vc, WIDTH=vw, LIMITED=True, BLOCKS=blocks, BLOCK_COUNT=block_count,
    )
    assert valid_rows.tolist() == [True, False, False, False]

    dummy = (torch.arange(vocab) == 7).float()
    for has_dummy, expected_dummy in ((True, dummy), (False, (torch.arange(vocab) == 0).float())):
        expanded = torch.full((vb, vw, vocab), -1.0, dtype=torch.float32)
        _expand_compact_probabilities[(vb * vw, blocks)](
            c_probs, expanded, valid_rows, v_idx, v_slim, v_tlim,
            dummy if has_dummy else c_probs,
            COMPACT_ROWS=vc, WIDTH=vw, VOCAB=vocab,
            LIMITED=True, HAS_DUMMY=has_dummy, BLOCK=block,
        )
        torch.testing.assert_close(expanded[0, 0], c_probs[0])
        torch.testing.assert_close(expanded[0, 1], c_probs[1])
        torch.testing.assert_close(expanded[0, 2], expected_dummy)
        for row in (1, 2, 3):
            for col in range(vw):
                torch.testing.assert_close(expanded[row, col], expected_dummy)


@pytest.mark.parametrize(
    ("dp_ep", "vp", "world_size", "vocab_rt", "requested", "expected"),
    [
        (True, False, 4, None, True, True),
        (False, False, 1, None, True, True),
        (False, True, 4, object(), True, True),
        (False, False, 4, None, True, False),
        (True, False, 4, None, False, False),
    ],
)
def test_deepseek41_prepare_head_compact_logits_gate(monkeypatch, dp_ep, vp, world_size, vocab_rt, requested, expected):
    calls = []

    class _FakeProjection:
        def __init__(self, hidden, weight, local_out, out, **kwargs):
            calls.append((tuple(hidden.shape), tuple(local_out.shape), tuple(out.shape), kwargs))
            self.output = out

        def functional(self, **kwargs):
            self.functional_kwargs = kwargs

    monkeypatch.setattr(ds_decoder_mod, "PreparedVocabularyProjection", _FakeProjection)
    tokens, samples, hidden_dim, vocab = 5, 8, 16, 32
    decoder = ds_decoder_mod.PreparedDecoder.__new__(ds_decoder_mod.PreparedDecoder)
    decoder.scratch = SimpleNamespace(
        hidden=torch.zeros((samples, hidden_dim)),
        local_logits=torch.zeros((tokens, vocab)),
        logits=torch.zeros((samples, vocab)),
    )
    decoder.output_metadata = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        sample_indices=torch.zeros((samples,), dtype=torch.int64),
    )
    decoder.weights = SimpleNamespace(head=object(), shard=SimpleNamespace(world_size=world_size))
    decoder._compact_logits_requested = requested
    decoder.dp_ep = dp_ep
    decoder._prepare_head(
        vocabulary_parallel=vp,
        vocabulary_runtime=vocab_rt,
        coordinator=object(),
        session=object(),
        name="target",
    )
    assert decoder.compact_logits is expected
    assert len(calls) == 1
    hidden_shape, local_shape, out_shape, kwargs = calls[0]
    assert hidden_shape == (tokens, hidden_dim)
    assert local_shape == (tokens, vocab)
    if expected:
        assert out_shape == (tokens, vocab)
        assert kwargs["row_indices"] is None
        assert kwargs["gather"] is False
        assert tuple(decoder.local_logits.shape) == (tokens, vocab)
        if dp_ep:
            assert kwargs["runtime"] is None
    else:
        assert out_shape == (samples, vocab)
        assert kwargs["row_indices"] is not None


def test_local_compact_logits_opt_in_excludes_vp_only_decoders():
    assert parallel_draft_mod._supports_local_compact_logits(ds_decoder_mod.PreparedDecoder)
    assert parallel_draft_mod._supports_local_compact_logits(partial(ds_decoder_mod.PreparedDecoder, dp_ep=True))
    assert not parallel_draft_mod._supports_local_compact_logits(ergo_decoder_mod.PreparedDecoder)
    assert not parallel_draft_mod._supports_local_compact_logits(inkling_decoder_mod.PreparedDecoder)
    assert not parallel_draft_mod._supports_local_compact_logits(inkling_mini_decoder_mod.PreparedLoopDecoder)


def test_parallel_draft_round_verify_passes_compact_metadata_and_keeps_safe_target_probs(monkeypatch):
    batch, width, tokens, vocab, hidden_dim = 4, 4, 6, 32, 8
    round_obj = parallel_draft_mod.PreparedParallelDraftRound.__new__(parallel_draft_mod.PreparedParallelDraftRound)
    round_obj.batch = batch
    round_obj.width = width
    round_obj.target_token_capacity = tokens
    round_obj.vocabulary_parallel = False
    round_obj.sparse_verification = False
    round_obj.use_compact_target_logits = True
    round_obj.context = None
    round_obj.overlap_context = False
    round_obj.overlap_context_main = False

    hidden = torch.zeros((tokens, hidden_dim), dtype=torch.bfloat16)
    logits = torch.zeros((tokens, vocab), dtype=torch.float32)
    class _FakeDecoder:
        def __call__(self, metadata):
            return hidden, logits, None, None

        def commit(self, counts, records, metadata):
            return None

    round_obj.decoder = _FakeDecoder()
    saved = {}
    round_obj.owner = SimpleNamespace(
        requests=SimpleNamespace(capacity=batch),
        inputs=SimpleNamespace(
            row_slot_ids=torch.arange(batch, dtype=torch.int32),
            query_lengths=torch.full((batch,), width, dtype=torch.int32),
            request_state_rows=torch.arange(batch, dtype=torch.int32).unsqueeze(1),
            page_tables=torch.zeros((batch, 1), dtype=torch.int32),
            live_rows=torch.tensor([batch], dtype=torch.int32),
        ),
        pool=SimpleNamespace(last_hidden=torch.zeros((batch, hidden_dim), dtype=torch.bfloat16)),
        weights=SimpleNamespace(config=SimpleNamespace(text={"hidden_size": hidden_dim})),
    )

    class _FakeTarget:
        layout = {"probabilities": ((tokens, vocab), torch.float32), "valid": ((batch, width), torch.bool)}

        def run(self, scratch, inp, **kwargs):
            saved["target_shape"] = tuple(inp.shape)
            saved["target_kwargs"] = kwargs

    class _FakeVerify(PreparedStochasticVerification):
        def __init__(self):
            self.layout = PreparedStochasticVerification.scratch_layout(
                batch, width, vocab, compact_target=True,
            )

        def run(self, scratch, draft_probs, target_probs, target_valid, **kwargs):
            saved["verify_scratch_keys"] = set(scratch.keys())
            saved["verify_target_shape"] = tuple(target_probs.shape)
            saved["verify_kwargs"] = kwargs
            return SimpleNamespace(valid=torch.ones((batch,), dtype=torch.bool))

    def _fake_commit(inp, **kwargs):
        saved["commit_shape"] = tuple(inp.shape)
        saved["commit_kwargs"] = kwargs
        return SimpleNamespace(emitted_count=torch.ones((batch,), dtype=torch.int32))

    round_obj.operations = (_FakeTarget(), (), _FakeVerify(), _fake_commit)
    token_requests, query_start_loc, sample_indices, sample_limits = _pack_metadata([2, 1, 2, 1], width, tokens)
    metadata = SimpleNamespace(
        requests=token_requests,
        query_start_loc=query_start_loc,
        sample_indices=sample_indices,
        lengths=sample_limits,
        state_rows=torch.arange(batch, dtype=torch.int32),
        starts=torch.zeros((batch,), dtype=torch.int32),
    )
    monkeypatch.setattr(parallel_draft_mod.Metadata, "pack", staticmethod(lambda *a, **kw: metadata))
    proposal = SimpleNamespace(
        active=torch.ones((batch,), dtype=torch.bool),
        early_embed_prefetched=False,
        before=torch.zeros((batch,), dtype=torch.int32),
        rotary_offsets=torch.zeros((batch,), dtype=torch.int32),
        drafts=torch.zeros((batch, width - 1), dtype=torch.int64),
        valid=torch.ones((batch, width - 1), dtype=torch.bool),
        candidates=torch.zeros((batch, width), dtype=torch.int64),
    )
    probabilities = torch.full((batch, width - 1, vocab), 1.0 / vocab)
    round_obj.verify(probabilities=probabilities, proposal=proposal, token_limits=sample_limits)

    assert saved["target_shape"] == (tokens, vocab)
    assert saved["target_kwargs"]["token_requests"] is token_requests
    assert saved["target_kwargs"]["query_start_loc"] is query_start_loc
    assert saved["target_kwargs"]["sample_indices"] is sample_indices
    assert saved["target_kwargs"]["sample_limits"] is sample_limits
    assert "safe_draft_probs" not in saved["verify_scratch_keys"]
    assert "safe_target_probs" in saved["verify_scratch_keys"]
    assert saved["verify_target_shape"] == (tokens, vocab)
    assert saved["verify_kwargs"]["consume_inputs"] is True
    assert saved["verify_kwargs"]["sample_indices"] is sample_indices
    assert saved["verify_kwargs"]["sample_limits"] is sample_limits
    assert saved["commit_shape"] == (tokens, vocab)
    assert saved["commit_kwargs"]["sample_indices"] is sample_indices


def test_triton_compact_finish_cross_tile_duplicate_slot_interpret():
    """Exercise the 64-row tiling loop in _target_scores_compact_finish with plain tensors.

    Avoids DeviceRequestState.allocate(capacity=130) because uv.lock's pinned ignition caps
    request capacity at 64 while wider serving runtimes invoke BATCH > 64 (e.g. 128).
    """
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("run with TRITON_INTERPRET=1 to interpret Triton compact target kernels on CPU")
    batch, width, vocab, blocks, block_count = 130, 3, 64, 2, 16
    slots = torch.arange(batch, dtype=torch.int32)
    slots[70] = slots[3]
    generations = torch.ones((batch,), dtype=torch.int64)
    generation = torch.ones((batch,), dtype=torch.int64)
    status = torch.full((batch,), RUNNING, dtype=torch.int32)
    top_k = torch.zeros((batch,), dtype=torch.int32)
    params = torch.tensor([1.0, 0.9, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32).repeat(batch, 1)
    grammar_enabled = torch.zeros((batch,), dtype=torch.int32)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    candidates = torch.zeros((batch, width), dtype=torch.int64)
    sample_limits_list = [0] * batch
    sample_limits_list[0] = 1
    sample_limits_list[3] = 2
    sample_limits_list[70] = 1
    sample_limits_list[129] = 1
    compact_rows = sum(sample_limits_list) + 1
    token_limits = torch.full((batch,), width, dtype=torch.int32)
    token_requests, query_start_loc, sample_indices, _ = _pack_metadata(
        sample_limits_list, width, compact_rows,
    )
    c_bmax = torch.linspace(0.5, 2.5, compact_rows * blocks, dtype=torch.float32).view(compact_rows, blocks)
    d_bmax = torch.zeros((batch * width, blocks), dtype=torch.float32)
    idx_2d = sample_indices.view(batch, width)
    for row in (0, 3, 70, 129):
        for col in range(sample_limits_list[row]):
            d_bmax[row * width + col] = c_bmax[int(idx_2d[row, col].item())]
    c_max = torch.empty((compact_rows,), dtype=torch.float32)
    c_valid = torch.empty((compact_rows,), dtype=torch.bool)
    c_topk = torch.empty((compact_rows,), dtype=torch.int32)
    c_topp = torch.empty((compact_rows,), dtype=torch.float32)
    _target_scores_compact_finish[(compact_rows,)](
        c_bmax, candidates, slots, generations, live_rows,
        generation, status, top_k, params, grammar_enabled, slots,
        token_limits, token_requests, query_start_loc,
        c_max, c_valid, c_topk, c_topp,
        candidates.stride(0), CAPACITY=batch, BATCH=batch,
        WIDTH=width, V=vocab, PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
        HAS_3D_GRAMMAR=False, GRAMMAR_ROWS=0, HAS_PACKED_GRAMMAR=False,
        HAS_TOKEN_LIMITS=True, BLOCKS=blocks, BLOCK_COUNT=block_count,
        RUNNING_STATE=RUNNING,
    )
    d_max = torch.empty((batch, width), dtype=torch.float32)
    d_valid = torch.empty((batch, width), dtype=torch.bool)
    d_topk = torch.empty((batch * width,), dtype=torch.int32)
    d_topp = torch.empty((batch * width,), dtype=torch.float32)
    _target_scores_finish[(batch * width,)](
        d_bmax, candidates, slots, generations, live_rows,
        generation, status, top_k, params, grammar_enabled, slots, token_limits,
        d_max, d_valid, d_topk, d_topp,
        candidates.stride(0), CAPACITY=batch, BATCH=batch,
        WIDTH=width, V=vocab, PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
        HAS_3D_GRAMMAR=False, GRAMMAR_ROWS=0, HAS_PACKED_GRAMMAR=False,
        HAS_TOKEN_LIMITS=True, BLOCKS=blocks, BLOCK_COUNT=block_count,
        RUNNING_STATE=RUNNING, COL_OFFSET=0, TOTAL_WIDTH=width,
    )
    assert c_valid.tolist() == [True, False, False, False, True, False]
    for row in (0, 3, 70, 129):
        for col in range(sample_limits_list[row]):
            t = int(idx_2d[row, col].item())
            assert c_valid[t].item() == d_valid[row, col].item()
            torch.testing.assert_close(c_max[t], d_max[row, col])


def test_compact_verification_consume_inputs_cpu_and_missing_scratch(monkeypatch):
    batch, width, vocab, compact_rows = 2, 3, 16, 4
    state, slots, generations, live_rows = _make_request_state(batch, vocab)
    rng = SpeculativeRngState.allocate("cpu", capacity=batch)
    draft_probs = torch.softmax(torch.randn((batch, width - 1, vocab)), dim=-1)
    draft_ids = torch.zeros((batch, width - 1), dtype=torch.int64)
    token_limits = torch.tensor([2, 2], dtype=torch.int32)
    _, _, sample_indices, sample_limits = _pack_metadata([2, 1], width, compact_rows)
    compact_target = torch.softmax(torch.randn((compact_rows, vocab)), dim=-1)
    target_valid = torch.ones((batch, width), dtype=torch.bool)
    dummy = (torch.arange(vocab) == 3).float()
    verify = PreparedStochasticVerification(
        draft_probs, draft_ids, compact_target, state, slots, generations, live_rows,
        rng=rng, target_valid=target_valid, token_limits=token_limits, dummy=dummy,
        sample_indices=sample_indices, sample_limits=sample_limits,
    )
    verify._prepared = True
    seen = {}

    def _fake_verify_chain(sd, sids, st, ind_acc, emitted, *, seed, offset):
        seen["sd"] = sd.clone()
        emitted.zero_()
        return torch.zeros((batch, width), dtype=torch.int64), None, None

    monkeypatch.setattr(spec_mod, "verify_chain", _fake_verify_chain)
    consume_layout = PreparedStochasticVerification.scratch_layout(
        batch, width, vocab, consume_inputs=True, compact_target=True,
    )
    assert "safe_draft_probs" not in consume_layout
    with pytest.raises(ValueError, match="safe_draft_probs"):
        verify.run(_alloc_layout(consume_layout), draft_probs.clone(), compact_target, target_valid, disjoint=False, consume_inputs=True)
    draft_in = draft_probs.clone()
    out = verify.run(_alloc_layout(consume_layout), draft_in, compact_target, target_valid, disjoint=True, consume_inputs=True)
    assert out.valid.tolist() == [True, False]
    torch.testing.assert_close(seen["sd"][0, 0], draft_probs[0, 0])
    torch.testing.assert_close(seen["sd"][0, 1], dummy)
    torch.testing.assert_close(seen["sd"][1, 0], dummy)
    torch.testing.assert_close(seen["sd"][1, 1], dummy)


@pytest.mark.parametrize(
    ("dp_ep", "vp", "world_size", "vocab_rt", "requested", "has_scoring", "expected"),
    [
        (True, False, 4, None, True, False, True),
        (False, False, 1, None, True, False, True),
        (False, True, 4, object(), True, False, True),
        (True, False, 4, None, True, True, False),
        (True, False, 4, None, False, False, False),
        (False, False, 4, None, True, False, False),
    ],
)
def test_deepseek41_prepare_head_compact_equal_tokens_and_scoring_guard(
    monkeypatch, dp_ep, vp, world_size, vocab_rt, requested, has_scoring, expected
):
    calls = []

    class _FakeProjection:
        def __init__(self, hidden, weight, local_out, out, **kwargs):
            calls.append((tuple(hidden.shape), tuple(local_out.shape), tuple(out.shape), kwargs))
            self.output = out

        def functional(self, **kwargs):
            self.functional_kwargs = kwargs

    monkeypatch.setattr(ds_decoder_mod, "PreparedVocabularyProjection", _FakeProjection)
    tokens, samples, hidden_dim, vocab = 512, 512, 16, 32
    decoder = ds_decoder_mod.PreparedDecoder.__new__(ds_decoder_mod.PreparedDecoder)
    decoder.mode = "verify"
    decoder.scoring = object() if has_scoring else None
    decoder.scratch = SimpleNamespace(
        hidden=torch.zeros((samples, hidden_dim)),
        local_logits=torch.zeros((tokens, vocab)),
        logits=torch.zeros((samples, vocab)),
    )
    decoder.output_metadata = SimpleNamespace(
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        sample_indices=torch.zeros((samples,), dtype=torch.int64),
        live_counts=torch.tensor([192, 32], dtype=torch.int32),
    )
    decoder.weights = SimpleNamespace(
        head=torch.zeros((vocab, hidden_dim), dtype=torch.bfloat16),
        shard=SimpleNamespace(world_size=world_size),
    )
    decoder._compact_logits_requested = requested
    decoder._head_chunk_rows_requested = 256 if (dp_ep and not vp) else None
    decoder.head_chunk_rows = None
    decoder.dp_ep = dp_ep
    decoder._prepare_head(
        vocabulary_parallel=vp,
        vocabulary_runtime=vocab_rt,
        coordinator=object(),
        session=object(),
        name="target",
    )
    assert decoder.compact_head is expected
    assert decoder.compact_logits is expected
    assert len(calls) == 1
    hidden_shape, local_shape, out_shape, kwargs = calls[0]
    if expected:
        assert decoder.head_chunk_rows is None
        assert decoder.head_live_tokens_gating is True
        assert hidden_shape == (tokens, hidden_dim)
        assert local_shape == (tokens, vocab)
        assert out_shape == (tokens, vocab)
        assert kwargs["row_indices"] is None
        assert kwargs["gather"] is False
        assert kwargs["live_tokens_gating"] is True
        assert kwargs["benchmark_live_tokens"] == max(128, (tokens * 2) // 3)
    elif dp_ep and not vp:
        assert decoder.head_chunk_rows == 256
        assert decoder.head_live_tokens_gating is True
        assert hidden_shape == (256, hidden_dim)
        assert kwargs["live_tokens_gating"] is True
        assert kwargs["benchmark_live_tokens"] == min(256, max(128, (256 * 2) // 3))


@pytest.mark.parametrize("chunk_rows", [128, 256, 384])
def test_deepseek41_prepare_head_chunked_live_tokens_gating_and_project_head(monkeypatch, chunk_rows):
    calls = []
    proj_calls = []

    class _FakeProjection:
        def __init__(self, hidden, weight, local_out, out, **kwargs):
            calls.append((tuple(hidden.shape), tuple(local_out.shape), kwargs))
            self.output = out

        def projection(self, hidden_chunk, *, output=None, live_tokens=None):
            proj_calls.append((tuple(hidden_chunk.shape), None if live_tokens is None else live_tokens.tolist()))
            return output

        def functional(self, **kwargs):
            self.functional_kwargs = kwargs

    monkeypatch.setattr(ds_decoder_mod, "PreparedVocabularyProjection", _FakeProjection)
    total_rows = chunk_rows * 3
    hidden_dim, vocab = 16, 32
    decoder = ds_decoder_mod.PreparedDecoder.__new__(ds_decoder_mod.PreparedDecoder)
    decoder.mode = "verify"
    decoder.scoring = None
    decoder.scratch = SimpleNamespace(
        hidden=torch.zeros((total_rows, hidden_dim)),
        local_logits=torch.zeros((total_rows, vocab)),
        logits=torch.zeros((total_rows, vocab)),
    )
    decoder.output_metadata = SimpleNamespace(
        token_ids=torch.zeros((total_rows,), dtype=torch.int64),
        sample_indices=torch.zeros((total_rows,), dtype=torch.int64),
        live_counts=torch.tensor([chunk_rows + 12, 16], dtype=torch.int32),
    )
    decoder.weights = SimpleNamespace(
        head=torch.zeros((vocab, hidden_dim), dtype=torch.bfloat16),
        shard=SimpleNamespace(world_size=4),
    )
    decoder._compact_logits_requested = False
    decoder._head_chunk_rows_requested = chunk_rows
    decoder.head_chunk_rows = None
    decoder.dp_ep = True
    decoder._prepare_head(
        vocabulary_parallel=False,
        vocabulary_runtime=None,
        coordinator=object(),
        session=object(),
        name="target",
    )
    assert decoder.compact_head is False
    assert decoder.compact_logits is False
    assert decoder.head_chunk_rows == chunk_rows
    assert decoder.head_live_tokens_gating is True
    assert len(calls) == 1
    assert calls[0][0] == (chunk_rows, hidden_dim)
    assert calls[0][2]["live_tokens_gating"] is True
    assert calls[0][2]["benchmark_live_tokens"] == ds_decoder_mod._target_head_benchmark_live_rows(chunk_rows)

    chunk_h = torch.zeros((chunk_rows, hidden_dim), dtype=torch.bfloat16)
    chunk_out = torch.zeros((chunk_rows, vocab), dtype=torch.float32)
    live = torch.tensor([64], dtype=torch.int32)
    decoder.project_head(chunk_h, output=chunk_out, live_tokens=live)
    decoder.project_head(chunk_h, output=chunk_out)
    decoder.head_live_tokens_gating = False
    decoder.project_head(chunk_h, output=chunk_out, live_tokens=live)
    assert proj_calls == [
        ((chunk_rows, hidden_dim), [64]),
        ((chunk_rows, hidden_dim), None),
        ((chunk_rows, hidden_dim), None),
    ]


@pytest.mark.parametrize(
    ("head_rows", "expect_gating", "expect_bench"),
    [
        (4, False, None),
        (8, False, None),
        (12, True, 8),
        (24, True, 16),
        (32, True, 21),
        (48, False, None),
        (64, False, None),
        (80, False, None),
        (128, False, None),
        (160, True, 106),
        (192, True, 128),
    ],
)
def test_deepseek41_prepare_head_small_and_mid_verify_live_tokens_gating(
    monkeypatch, head_rows, expect_gating, expect_bench
):
    calls = []

    class _FakeProjection:
        def __init__(self, hidden, weight, local_out, out, **kwargs):
            calls.append((tuple(hidden.shape), kwargs))
            self.output = out

        def functional(self, **kwargs):
            self.functional_kwargs = kwargs

    monkeypatch.setattr(ds_decoder_mod, "PreparedVocabularyProjection", _FakeProjection)
    hidden_dim, vocab = 16, 32
    decoder = ds_decoder_mod.PreparedDecoder.__new__(ds_decoder_mod.PreparedDecoder)
    decoder.mode = "verify"
    decoder.scoring = None
    decoder.scratch = SimpleNamespace(
        hidden=torch.zeros((head_rows, hidden_dim)),
        local_logits=torch.zeros((head_rows, vocab)),
        logits=torch.zeros((head_rows, vocab)),
    )
    decoder.output_metadata = SimpleNamespace(
        token_ids=torch.zeros((head_rows,), dtype=torch.int64),
        sample_indices=torch.zeros((head_rows,), dtype=torch.int64),
        live_counts=torch.tensor([max(1, head_rows // 2), 4], dtype=torch.int32),
    )
    decoder.weights = SimpleNamespace(
        head=torch.zeros((vocab, hidden_dim), dtype=torch.bfloat16),
        shard=SimpleNamespace(world_size=4),
    )
    decoder._compact_logits_requested = True
    decoder._head_chunk_rows_requested = None
    decoder._compact_head_chunk_rows_requested = None
    decoder.head_chunk_rows = None
    decoder.dp_ep = True
    decoder._prepare_head(
        vocabulary_parallel=False,
        vocabulary_runtime=None,
        coordinator=object(),
        session=object(),
        name="target",
    )
    assert decoder.head_live_tokens_gating is expect_gating
    assert len(calls) == 1
    assert calls[0][0] == (head_rows, hidden_dim)
    if expect_gating:
        assert calls[0][1]["live_tokens_gating"] is True
        assert calls[0][1]["benchmark_live_tokens"] == expect_bench
    else:
        assert "live_tokens_gating" not in calls[0][1]
        assert "benchmark_live_tokens" not in calls[0][1]


@pytest.mark.parametrize(
    ("vp", "batch", "width", "tokens", "prob_d", "expect_compact"),
    [
        (False, 64, 16, 1024, 5, True),
        (False, 32, 16, 512, 5, True),
        (False, 16, 16, 256, 5, True),
        (True, 32, 16, 512, 5, True),
        (False, 64, 16, 1024, 15, False),
        (False, 64, 6, 384, 5, False),
    ],
)
def test_parallel_draft_round_sa_equal_capacity_selects_compact(
    monkeypatch, vp, batch, width, tokens, prob_d, expect_compact
):
    from ignition.components.state import StateLayout

    import hyperflare_recipes.components.paged_batch as batch_module
    from hyperflare_recipes.components.paged_batch import BatchInputs

    monkeypatch.setattr(
        parallel_draft_mod,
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
    decoder_calls = []

    class _FakeDecoderFactory:
        supports_local_compact_logits = True
        supports_chunked_head = True

        def __init__(
            self,
            weights,
            tables,
            scratch,
            metadata,
            pool,
            *,
            mode="verify",
            session=None,
            name="",
            workspace=None,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            vocabulary_parallel=False,
            compact_logits=False,
            head_chunk_rows=None,
        ):
            decoder_calls.append(
                {
                    "vocabulary_parallel": vocabulary_parallel,
                    "compact_logits": compact_logits,
                    "head_chunk_rows": head_chunk_rows,
                }
            )
            self.auxiliary = None
            self.compact_logits = bool(compact_logits)
            self.head_chunk_rows = head_chunk_rows

    vocab = 32
    layout = StateLayout.from_specs((("rotary_offset", (1,), torch.int64),))
    pool = SimpleNamespace(
        layout=layout,
        backing=torch.zeros((batch, 1)),
        memory_capacity=torch.tensor([5, 16]),
    )
    owner = SimpleNamespace(
        vocabulary_parallel_sampling=vp,
        vocabulary_top_k=None,
        pool=pool,
        inputs=BatchInputs.allocate(tokens, 1, "cpu", capacity=batch),
        requests=DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=batch),
        weights=SimpleNamespace(
            shard=SimpleNamespace(world_size=4 if vp else 1, rank=0),
            config=SimpleNamespace(draft=SimpleNamespace(noise_token=0)),
        ),
        tables=None,
        scratch=SimpleNamespace(
            rows=lambda *a, **kw: None,
            local_logits=torch.zeros((tokens, vocab // 4 if vp else vocab), dtype=torch.float32),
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
            decoder=_FakeDecoderFactory,
            context=lambda *a, **kw: SimpleNamespace(functional=lambda: None),
            markov=None,
        ),
        collectives={
            "runtime": object() if vp else None,
            "coordinator": None,
            "vocabulary_runtime": object() if vp else None,
        },
        session=None,
        page_tokens=64,
        block_size=4,
    )
    round_op = parallel_draft_mod.PreparedParallelDraftRound(
        owner,
        batch,
        width,
        "sa_compact_select",
        generate_proposals=False,
        target_token_capacity=tokens,
        probabilistic_drafts=prob_d,
    )
    assert round_op.use_compact_target_logits is expect_compact
    assert len(decoder_calls) == 1
    assert decoder_calls[0]["compact_logits"] is expect_compact
    if expect_compact:
        assert round_op.target_chunk_batch is None
        assert decoder_calls[0]["head_chunk_rows"] is None


def test_parallel_draft_round_chunked_verify_passes_per_chunk_live_tokens(monkeypatch):
    batch, width, chunk_batch, vocab, hidden_dim = 8, 6, 2, 16, 8
    round_obj = parallel_draft_mod.PreparedParallelDraftRound.__new__(parallel_draft_mod.PreparedParallelDraftRound)
    round_obj.batch = batch
    round_obj.width = width
    round_obj.target_token_capacity = batch * width
    round_obj.vocabulary_parallel = False
    round_obj.sparse_verification = False
    round_obj.use_compact_target_logits = False
    round_obj.use_inplace_compact_target = False
    round_obj.target_chunk_batch = chunk_batch
    round_obj.staged_logprobs = None
    round_obj.context = None
    round_obj.overlap_context = False
    round_obj.overlap_context_main = False

    hidden = torch.zeros((batch * width, hidden_dim), dtype=torch.bfloat16)
    seen_live = []

    class _FakeDecoder:
        head_live_tokens_gating = True

        def __call__(self, metadata, **kwargs):
            assert kwargs.get("defer_head") is True
            return hidden, None, None, ()

        def project_head(self, hidden_chunk, *, output=None, live_tokens=None):
            assert tuple(hidden_chunk.shape) == (chunk_batch * width, hidden_dim)
            seen_live.append(None if live_tokens is None else (tuple(live_tokens.shape), live_tokens.dtype, live_tokens.tolist()))
            output.zero_()
            return output

        def commit(self, counts, records, metadata):
            pass

    class _FakeTarget:
        def __init__(self):
            self.layout = {
                "probabilities": ((chunk_batch, width, vocab), torch.float32),
                "valid": ((chunk_batch, width), torch.bool),
            }

        def run_chunk(self, scratch, chunk_logits, row_offset, **kwargs):
            scratch["probabilities"].zero_()
            scratch["valid"].zero_()

    class _FakeVerify:
        def __init__(self):
            self.layout = {}

        def run_chunk(self, scratch, probs, target_probs, target_valid, *, row_offset, out, **kwargs):
            return SimpleNamespace(token_ids=out.token_ids[row_offset:row_offset + chunk_batch])

    round_obj.decoder = _FakeDecoder()
    round_obj.operations = (
        _FakeTarget(),
        (),
        _FakeVerify(),
        lambda logits, **kw: SimpleNamespace(emitted_count=torch.ones((batch,), dtype=torch.int32)),
    )
    live_rows = torch.tensor([5], dtype=torch.int32)
    round_obj.owner = SimpleNamespace(
        requests=SimpleNamespace(capacity=batch, vocab_size=vocab),
        inputs=SimpleNamespace(
            row_slot_ids=torch.arange(batch, dtype=torch.int32),
            query_lengths=torch.full((batch,), width, dtype=torch.int32),
            request_state_rows=torch.zeros((batch, 1), dtype=torch.int64),
            page_tables=torch.zeros((batch, 1), dtype=torch.int32),
            live_rows=live_rows,
        ),
        pool=SimpleNamespace(last_hidden=torch.zeros((batch, hidden_dim), dtype=torch.bfloat16)),
        weights=SimpleNamespace(config=SimpleNamespace(text={"hidden_size": hidden_dim})),
    )
    fake_meta = SimpleNamespace(state_rows=torch.arange(batch, dtype=torch.int64))
    monkeypatch.setattr(parallel_draft_mod.Metadata, "pack", classmethod(lambda cls, *a, **kw: fake_meta))
    monkeypatch.setattr(parallel_draft_mod, "save_hidden", lambda *a, **kw: None)

    proposal = SimpleNamespace(
        before=torch.zeros((batch,), dtype=torch.int64),
        active=torch.ones((batch,), dtype=torch.bool),
        candidates=torch.zeros((batch, width), dtype=torch.int64),
        drafts=torch.zeros((batch, width - 1), dtype=torch.int64),
        valid=torch.ones((batch, width - 1), dtype=torch.bool),
        rotary_offsets=None,
        features=None,
        confidence=None,
        early_embed_prefetched=False,
    )
    probs = torch.zeros((batch, width - 1, vocab), dtype=torch.float32)

    for lr_val, expected_chunks in (
        (5, [12, 12, 6, 0]),
        (0, [0, 0, 0, 0]),
        (-1, [0, 0, 0, 0]),
        (12, [12, 12, 12, 12]),
    ):
        live_rows.fill_(lr_val)
        seen_live.clear()
        round_obj.verify(probabilities=probs, proposal=proposal)
        assert seen_live == [((1,), torch.int32, [c]) for c in expected_chunks]


def test_target_scores_skip_dead_rows_contract_and_interpret_parity(monkeypatch):
    batch, width, vocab = 4, 3, 32
    state, slots, generations, live_rows = _make_request_state(batch, vocab)
    live_rows.fill_(2)
    candidates = torch.zeros((batch, width - 1), dtype=torch.int64)
    token_limits = torch.tensor([3, 2, 3, 1], dtype=torch.int32)
    logits = torch.randn((batch, width, vocab), dtype=torch.float32)
    dist = PreparedSpeculativeDistributions(
        logits, state, slots, generations, live_rows, candidates, token_limits=token_limits,
    )
    dist._prepared = True
    dist.library_scratch = None
    dist.normalization = SimpleNamespace(run=lambda *a, **kw: None)
    seen_flags = []
    orig_prepare = dist._prepare_scores

    def _spy_prepare(*args, **kwargs):
        seen_flags.append(bool(kwargs.get("skip_dead_rows", False)))
        return orig_prepare(*args, **kwargs)

    monkeypatch.setattr(dist, "_prepare_scores", _spy_prepare)
    dist.prepare_scores()
    dist._run(_alloc_layout(dist.layout), logits, lambda *a: None)
    assert seen_flags == [False, True]

    if os.environ.get("TRITON_INTERPRET") != "1":
        return
    blocks = triton.cdiv(vocab, spec_mod._SCORE_BLOCK)
    block_count = max(16, triton.next_power_of_2(blocks))
    ref_scores = torch.zeros((batch, width, vocab), dtype=torch.float32)
    ref_bmax = torch.zeros((batch * width, blocks), dtype=torch.float32)
    ref_max = torch.empty((batch, width), dtype=torch.float32)
    ref_valid = torch.empty((batch, width), dtype=torch.bool)
    ref_topk = torch.empty((batch * width,), dtype=torch.int32)
    ref_topp = torch.empty((batch * width,), dtype=torch.float32)
    _target_scores_kernel[(batch * width, blocks)](
        logits, state.histogram, candidates, slots, state.parameters,
        state.grammar_mask, state.grammar_enabled, ref_scores, ref_bmax, slots,
        state.histogram.stride(0), state.grammar_mask.stride(0), 0, candidates.stride(0), 0, 0,
        CAPACITY=state.capacity, WIDTH=width, V=vocab, PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
        HAS_3D_GRAMMAR=False, HAS_PACKED_GRAMMAR=False, BLOCK=spec_mod._SCORE_BLOCK, BLOCKS=blocks,
    )
    _target_scores_finish[(batch * width,)](
        ref_bmax, candidates, slots, generations, live_rows,
        state.generation, state.status, state.top_k, state.parameters,
        state.grammar_enabled, slots, token_limits,
        ref_max, ref_valid, ref_topk, ref_topp,
        candidates.stride(0), CAPACITY=state.capacity, BATCH=batch,
        WIDTH=width, V=vocab, PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
        HAS_3D_GRAMMAR=False, GRAMMAR_ROWS=0, HAS_PACKED_GRAMMAR=False,
        HAS_TOKEN_LIMITS=True, BLOCKS=blocks, BLOCK_COUNT=block_count, RUNNING_STATE=RUNNING,
    )
    spec_mod._mask_invalid_scores[(batch * width, blocks)](
        ref_scores, ref_valid, V=vocab, BLOCK=spec_mod._SCORE_BLOCK,
    )

    poisoned_logits = logits.clone()
    poisoned_logits[2:] = float("nan")
    poisoned_logits[1, 2:] = float("nan")
    got_scores = torch.full((batch, width, vocab), float("nan"), dtype=torch.float32)
    got_bmax = torch.full((batch * width, blocks), float("nan"), dtype=torch.float32)
    got_max = torch.empty((batch, width), dtype=torch.float32)
    got_valid = torch.empty((batch, width), dtype=torch.bool)
    got_topk = torch.empty((batch * width,), dtype=torch.int32)
    got_topp = torch.empty((batch * width,), dtype=torch.float32)
    _target_scores_kernel[(batch * width, blocks)](
        poisoned_logits, state.histogram, candidates, slots, state.parameters,
        state.grammar_mask, state.grammar_enabled, got_scores, got_bmax, slots,
        state.histogram.stride(0), state.grammar_mask.stride(0), 0, candidates.stride(0), 0, 0,
        CAPACITY=state.capacity, WIDTH=width, V=vocab, PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
        HAS_3D_GRAMMAR=False, HAS_PACKED_GRAMMAR=False, BLOCK=spec_mod._SCORE_BLOCK, BLOCKS=blocks,
        LiveRows=live_rows, TokenLimits=token_limits,
        row_offset=0, BATCH=batch, FULL_BATCH=0, COL_OFFSET=0,
        HAS_LIVE_GATE=True, HAS_TOKEN_LIMITS=True,
    )
    assert torch.isnan(got_scores[2:]).all()
    assert torch.isnan(got_scores[1, 2:]).all()
    _target_scores_finish[(batch * width,)](
        got_bmax, candidates, slots, generations, live_rows,
        state.generation, state.status, state.top_k, state.parameters,
        state.grammar_enabled, slots, token_limits,
        got_max, got_valid, got_topk, got_topp,
        candidates.stride(0), CAPACITY=state.capacity, BATCH=batch,
        WIDTH=width, V=vocab, PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
        HAS_3D_GRAMMAR=False, GRAMMAR_ROWS=0, HAS_PACKED_GRAMMAR=False,
        HAS_TOKEN_LIMITS=True, BLOCKS=blocks, BLOCK_COUNT=block_count, RUNNING_STATE=RUNNING,
    )
    spec_mod._mask_invalid_scores[(batch * width, blocks)](
        got_scores, got_valid, V=vocab, BLOCK=spec_mod._SCORE_BLOCK,
    )
    assert torch.equal(got_valid, ref_valid)
    assert torch.equal(got_scores, ref_scores)


def test_deepseek41_decoder_call_chunked_head_forwards_per_chunk_live_tokens(monkeypatch):
    batch, width, chunk_rows, hidden_dim, vocab = 8, 6, 12, 8, 16
    total_rows = batch * width
    decoder = ds_decoder_mod.PreparedDecoder.__new__(ds_decoder_mod.PreparedDecoder)
    decoder.mode = "verify"
    decoder.encoder_only = False
    decoder.dp_ep_cp = False
    decoder.vision = None
    decoder.scoring = None
    decoder.compact_head = False
    decoder.compact_logits = False
    decoder.head_chunk_rows = chunk_rows
    decoder.head_live_tokens_gating = True
    class _TableReq:
        def __call__(self, meta):
            return torch.zeros((1,), dtype=torch.int32)

        def commit(self, *a, **kw):
            pass

    decoder.table_requests = _TableReq()
    decoder.embedding = lambda *, token_ids, num_rows: torch.zeros((total_rows, hidden_dim), dtype=torch.bfloat16)
    decoder.layers = []
    decoder.index_capture_layers = ()
    decoder.engram_consumers = {}
    decoder.engram_overlaps = {}
    decoder.ffn_engram_overlaps = {}
    decoder.engram_projects = {}
    decoder.staging_shape = None
    decoder.layer_staging_shape = None
    decoder.weights = SimpleNamespace(
        embedding=torch.zeros((vocab, hidden_dim), dtype=torch.bfloat16),
        norm=torch.ones((hidden_dim,), dtype=torch.bfloat16),
        head=torch.zeros((vocab, hidden_dim), dtype=torch.bfloat16),
        config=SimpleNamespace(text={"rms_norm_eps": 1e-6}, decoder_start=1),
        steering=None,
    )
    seen_chunks = []
    decoder.head = SimpleNamespace(
        projection=lambda hidden_chunk, *, output=None, live_tokens=None: (
            seen_chunks.append(None if live_tokens is None else live_tokens.tolist()),
            output.zero_(),
        )[1]
    )
    monkeypatch.setattr(ds_decoder_mod, "normalize", lambda src, w, dst, eps: dst.copy_(src))
    decoder.prepare_inputs = lambda meta: None

    # Stub the minimal decoder.__call__ preamble attributes.
    decoder.window_metadata = lambda meta: None
    decoder.suffix_window_metadata = None
    decoder.packing = None
    decoder.dfly2_indices = False
    decoder.aux_layers = ()
    decoder.auxiliary_shape = (1,)
    decoder.auxiliary_dtype = torch.bfloat16
    decoder.row_shard_dma = False
    decoder.row_shard_roce = False
    decoder.shard_prepare = None
    decoder._offload_runtime = None
    decoder.defer_l15_engram_publish = False

    meta = SimpleNamespace(
        token_ids=torch.zeros((total_rows,), dtype=torch.int64),
        sample_indices=torch.arange(total_rows, dtype=torch.int64),
        starts=torch.zeros((batch,), dtype=torch.int64),
        lengths=torch.full((batch,), width, dtype=torch.int32),
        live_counts=torch.tensor([30, 5], dtype=torch.int32),
    )

    class _DummyLayer:
        has_image_mask = False
        boundary = None

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kw):
            return (
                (torch.zeros((total_rows, 4, hidden_dim), dtype=torch.bfloat16),),
                torch.ones((total_rows, 4), dtype=torch.float32),
                (None, None),
                selection,
            )

    decoder.layers = [_DummyLayer()]
    decoder.window_metadata = lambda m: (None, None)
    # Run the non-deferred chunked head loop directly by stubbing normalize + layer output.
    hidden_out, logits_out, _, _ = decoder(meta)
    assert tuple(hidden_out.shape) == (total_rows, hidden_dim)
    assert tuple(logits_out.shape) == (total_rows, vocab)
    # live_counts[1] = 5 rows * width 6 = 30 live rows across 4 chunks of 12 -> [12, 12, 6, 0].
    assert seen_chunks == [[12], [12], [6], [0]]


# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys

import pytest
import torch

from hyperflare_recipes.components import speculation
from hyperflare_recipes.components.speculation import PreparedSpeculativeDistributions
from ignition.components.sampling import DeviceRequestState, RUNNING


def _make_state(capacity: int, vocab: int) -> DeviceRequestState:
    state = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=vocab, capacity=capacity)
    state.status.fill_(RUNNING)
    state.generation.fill_(3)
    state.top_k.fill_(vocab)
    state.parameters[:, 0] = 1.0  # temperature
    state.parameters[:, 1] = 1.0  # top_p
    state.parameters[:, 2] = 0.0  # min_p
    state.parameters[:, 3] = 1.0  # repetition_penalty
    state.parameters[:, 4] = 0.0  # presence_penalty
    state.parameters[:, 5] = 0.0  # frequency_penalty
    return state


def test_filter_batch_layout_validation_and_shrink(monkeypatch):
    monkeypatch.setattr(speculation, "probability_filter_workspace_size", lambda rows, vocab: rows * 16)
    full = PreparedSpeculativeDistributions.scratch_layout(128, 8, 128)
    chunked = PreparedSpeculativeDistributions.scratch_layout(128, 8, 128, filter_batch=32)
    assert full["scores"] == ((128, 8, 128), torch.float32)
    assert chunked["scores"] == ((32, 8, 128), torch.float32)
    assert chunked["probabilities"] == full["probabilities"]
    assert chunked["top_p_workspace"] == ((32 * 8 * 16,), torch.uint8)

    with pytest.raises(ValueError, match="filter_batch must be a positive integer"):
        PreparedSpeculativeDistributions.scratch_layout(8, 4, 64, filter_batch=0)
    with pytest.raises(ValueError, match="cannot both slice below full geometry"):
        PreparedSpeculativeDistributions.scratch_layout(8, 4, 64, chunk_width=2, filter_batch=4)


@pytest.mark.parametrize("reuses_scores", [True, False])
def test_filter_batch_matches_full_batch_with_tail_slice(monkeypatch, reuses_scores):
    monkeypatch.setattr(speculation, "probability_filter_workspace_size", lambda rows, vocab: max(64, rows * 16))
    batch, width, vocab = 8, 4, 32
    torch.manual_seed(42)
    logits = torch.randn((batch, width, vocab), dtype=torch.float32)
    state = _make_state(capacity=16, vocab=vocab)
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.full((batch,), 3, dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    candidates = torch.zeros((batch, width), dtype=torch.int64)

    def fake_filter(scores_flat, top_k, top_p, row_states, softmax_ws, out_flat, top_p_ws):
        probs = torch.softmax(scores_flat, dim=-1)
        out_flat.copy_(probs)
        if reuses_scores:
            scores_flat.copy_(probs)

    def run_case(filter_batch):
        op = PreparedSpeculativeDistributions(
            logits.clone(), state, slots, generations, live_rows, candidates,
            filter_batch=filter_batch,
        )
        op._prepared = True
        op.library_scratch = (torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8))
        calls = []
        orig_prepare = op._prepare_scores

        def counted_prepare(*args, **kwargs):
            calls.append(kwargs.get("scores_out") is not None)
            return orig_prepare(*args, **kwargs)

        monkeypatch.setattr(op, "_prepare_scores", counted_prepare)
        chunk_rows = []

        def counted_filter(scores_flat, *rest):
            chunk_rows.append(scores_flat.shape[0])
            return fake_filter(scores_flat, *rest)

        monkeypatch.setattr(
            op.normalization,
            "run",
            lambda src, params, dst, valid: dst.copy_(
                torch.where(valid[:, :, None], src / src.sum(dim=-1, keepdim=True), 0.0)
            ),
        )
        scratch = {name: getattr(op, name) for name in op.layout}
        out = op._run(scratch, logits.clone(), counted_filter, reuses_scores=reuses_scores)
        return out.clone(), calls, chunk_rows

    ref, ref_calls, ref_chunks = run_case(None)
    got, got_calls, got_chunks = run_case(3)
    assert ref_calls == [False]
    assert got_calls == [True]
    assert ref_chunks == [batch * width]
    assert got_chunks == [3 * width, 3 * width, 2 * width]
    assert torch.equal(got, ref)


def test_tiled_markov_row_live_across_tile_boundary_in_interpreter():
    script = """
import torch
import triton
import triton.language as tl
from hyperflare_recipes.components.markov_sampling import _row_live

@triton.jit
def _probe(Slots, Generations, LiveRows, Generation, Status, Out,
           CAPACITY: tl.constexpr, BATCH: tl.constexpr, RUNNING: tl.constexpr):
    row = tl.program_id(0)
    live = _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    tl.store(Out + row, live.to(tl.int32))

batch, cap, running = 130, 256, 1
slots = torch.arange(batch, dtype=torch.int32)
slots[70] = 5    # duplicate across 64-row tile boundary
slots[129] = 5   # past live_rows (ignored)
slots[10] = 2
generation = torch.full((cap,), 9, dtype=torch.int64)
req_gen = torch.full((batch,), 9, dtype=torch.int64)
req_gen[10] = 8  # stale generation (ignored)
status = torch.full((cap,), running, dtype=torch.int32)
live_rows = torch.tensor(129, dtype=torch.int32)
out = torch.empty(batch, dtype=torch.int32)
_probe[(batch,)](slots, req_gen, live_rows, generation, status, out, CAPACITY=cap, BATCH=batch, RUNNING=running)
assert int(out[5]) == 0
assert int(out[70]) == 0
assert int(out[2]) == 1
assert int(out[10]) == 0
assert int(out[12]) == 1
assert int(out[128]) == 1
assert int(out[129]) == 0
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_chunk_batch_and_inplace_compact_layouts_and_dense_chunk_policy(monkeypatch):
    from hyperflare_recipes.components.parallel_draft import _dense_head_chunk_batch

    monkeypatch.setattr(speculation, "probability_filter_workspace_size", lambda rows, vocab: rows * 16)

    # Dense batch-chunked layout shrinks both probabilities and scores to chunk_batch (and filter_batch <= chunk_batch).
    chunked = PreparedSpeculativeDistributions.scratch_layout(
        256, 8, 129280, chunk_batch=64, filter_batch=8,
    )
    assert chunked["probabilities"] == ((64, 8, 129280), torch.float32)
    assert chunked["scores"] == ((8, 8, 129280), torch.float32)
    assert chunked["valid"] == ((64, 8), torch.bool)
    assert chunked["top_p_workspace"] == ((8 * 8 * 16,), torch.uint8)

    # Compact in-place layout omits probabilities completely and sizes scores to filter_batch rows.
    inplace = PreparedSpeculativeDistributions.scratch_layout(
        256, 8, 129280, compact_rows=1536, inplace_probabilities=True, filter_batch=64,
    )
    assert "probabilities" not in inplace
    assert inplace["scores"] == ((64, 129280), torch.float32)
    assert inplace["valid"] == ((256, 8), torch.bool)
    assert inplace["top_p_workspace"] == ((64 * 16,), torch.uint8)

    # Invalid combinations are rejected cleanly.
    with pytest.raises(ValueError, match="chunk_batch"):
        PreparedSpeculativeDistributions.scratch_layout(256, 8, 128, chunk_batch=60)
    with pytest.raises(ValueError, match="compact_rows"):
        PreparedSpeculativeDistributions.scratch_layout(256, 8, 128, compact_rows=128, chunk_batch=64)
    with pytest.raises(ValueError, match="inplace_probabilities"):
        PreparedSpeculativeDistributions.scratch_layout(256, 8, 128, inplace_probabilities=True)

    # Dense head chunk policy stays >= 128 rows (0-ULP bit-exact bf16_gemv.mm threshold).
    assert _dense_head_chunk_batch(256, 8) == 64   # 512 rows
    assert _dense_head_chunk_batch(128, 8) == 32   # 256 rows
    assert _dense_head_chunk_batch(256, 6) == 64   # 384 rows (D=5 / W=6)
    assert _dense_head_chunk_batch(64, 8) == 32    # 256 rows
    assert _dense_head_chunk_batch(32, 8) is None  # 256 rows total: no chunking needed
    assert _dense_head_chunk_batch(1, 8) is None


def test_inplace_distributions_prepare_no_clone_and_prepare_scores_and_chunk_broadcast_guard(monkeypatch):
    """#160 rev=8482 Notes 2, 5, 6: no clone spike in __call__, prepare_scores inplace, run_chunk broadcast guard."""
    from types import SimpleNamespace

    from hyperflare_recipes.components.parallel_draft import prepare_sampling_broadcasts
    from hyperflare_recipes.components.speculation import PreparedStochasticVerification

    # PreparedStochasticVerification.run_chunk fails closed on non-local result broadcasts
    # (including opaque broadcast stubs without `.single`) and rejects non-local broadcast
    # wiring at prepare_broadcast without mutating self.broadcast.
    v = object.__new__(PreparedStochasticVerification)
    v._prepared = True
    v.broadcast = SimpleNamespace(single=False)
    v.chunk_batch = 4
    v._direct_cuda = True
    with pytest.raises(ValueError, match="broadcast"):
        v.run_chunk({}, None, None, None, row_offset=0, out=None)

    v.broadcast = object()
    with pytest.raises(ValueError, match="broadcast"):
        v.run_chunk({}, None, None, None, row_offset=0, out=None)

    v.broadcast = None
    v.output = SimpleNamespace(token_ids=torch.zeros(1, dtype=torch.int32))
    with pytest.raises(ValueError, match="broadcast"):
        prepare_sampling_broadcasts(
            (), v,
            collectives={"vocabulary_runtime": None, "coordinator": None},
            session=None, name="verify", result_runtime=object(),
        )
    assert v.broadcast is None

    # The chunked path is only selected without vocabulary/result runtimes, where the verify wiring
    # still attaches a rank-local (single) broadcast; run_chunk must accept it before and after
    # broadcast.functional().
    prepare_sampling_broadcasts((), v, collectives={"vocabulary_runtime": None, "coordinator": None},
        session=None, name="verify")
    assert v.broadcast.single is True
    assert v.broadcast.functional(session=None) is v.broadcast
    assert v.broadcast.single is True
    v.chunk_batch = None
    with pytest.raises(RuntimeError, match="requires chunk_batch"):
        v.run_chunk({}, None, None, None, row_offset=0, out=None)

    # Notes 5 & 6: PreparedSpeculativeDistributions(inplace_probabilities=True) must:
    # - pass `self.logits` directly (no `.clone()`) in `__call__()`, and
    # - resolve `scores_out = self.logits` in `prepare_scores()` instead of KeyError('probabilities').
    op = object.__new__(PreparedSpeculativeDistributions)
    op.layout = {"scores": ((4, 32), torch.float32)}
    op.scores = torch.zeros((4, 32), dtype=torch.float32)
    op.logits = torch.zeros((16, 32), dtype=torch.float32)
    op.compact_rows = 16
    op.filter_batch = 4
    op.inplace_probabilities = True
    op.chunk_batch = None

    seen_run = {}

    def fake_run(scratch, logits, *, probabilities_out=None):
        seen_run["same_ptr"] = (probabilities_out is op.logits)
        return "ok"

    seen_scores = {}

    def fake_prepare_scores_compact(scratch, logits, *, scores_out=None):
        seen_scores["same_ptr"] = (scores_out is op.logits)
        return "scores_ok"

    op.run = fake_run
    op._prepare_scores_compact = fake_prepare_scores_compact

    assert op() == "ok"
    assert seen_run["same_ptr"] is True
    assert op.prepare_scores() == "scores_ok"
    assert seen_scores["same_ptr"] is True


def test_staged_logprobs_and_run_chunk_validation_and_cand_tiles():
    """Verify #414 hardening: PreparedStagedLogprobs guards, cand_tiles, run_chunk bounds, inplace probabilities_out."""
    from types import SimpleNamespace
    import triton
    from hyperflare_recipes.components.speculation import (
        PreparedSpeculativeDistributions,
        PreparedStochasticVerification,
        _slice_chunk_rows,
    )
    from hyperflare_recipes.components.vocabulary_logprobs import (
        PreparedStagedLogprobs,
        _CANDIDATE_STEP,
        _CANDIDATE_TILE,
        _finalize_staged_logprobs,
    )
    from ignition.components.completion import CompletionOutputs, LOGPROB_FIELDS

    # 1. PreparedStagedLogprobs constructor, cand_tiles trailing-vocab coverage, stage_chunk/stage_compact/finalize guards
    comp = CompletionOutputs.allocate((2, 4, 24), device="cpu")
    slots = torch.arange(4, dtype=torch.int32)
    epochs = torch.ones(4, dtype=torch.int64)
    live = torch.tensor([4], dtype=torch.int32)
    frame = torch.tensor([0], dtype=torch.int32)

    with pytest.raises(ValueError, match="cannot combine compact_rows with chunk_batch"):
        PreparedStagedLogprobs(comp, slots, epochs, live, frame, batch=4, width=4, vocabulary=1024, chunk_batch=2, compact_rows=8, hidden_dim=16)
    with pytest.raises(ValueError, match="positive compact_rows"):
        PreparedStagedLogprobs(comp, slots, epochs, live, frame, batch=4, width=4, vocabulary=1024, compact_rows=0, hidden_dim=16)
    with pytest.raises(ValueError, match="positive hidden_dim"):
        PreparedStagedLogprobs(comp, slots, epochs, live, frame, batch=4, width=4, vocabulary=1024, compact_rows=8, hidden_dim=0)

    # Trailing vocab boundary: V = _CANDIDATE_TILE + 1 must allocate 2 candidate tiles covering the last token.
    vocab_edge = _CANDIDATE_TILE + 1
    staged_op = PreparedStagedLogprobs(comp, slots, epochs, live, frame, batch=4, width=2, vocabulary=vocab_edge, chunk_batch=2)
    assert staged_op.cand_tiles == triton.cdiv(vocab_edge, _CANDIDATE_STEP)
    assert staged_op.cand_tiles * _CANDIDATE_STEP >= vocab_edge

    # stage_chunk rejects out-of-bounds row_offset
    with pytest.raises(ValueError, match="stage_chunk row_offset"):
        staged_op.stage_chunk(None, None, -1, None, (None, None, None, None))
    with pytest.raises(ValueError, match="stage_chunk row_offset"):
        staged_op.stage_chunk(None, None, 3, None, (None, None, None, None))

    # stage_compact rejected on non-compact staged_op
    with pytest.raises(ValueError, match="stage_compact requires compact_rows"):
        staged_op.stage_compact(None, None, None, None, None, None, (None, None, None, None))

    # dynamic_inputs=True fails closed on missing slots/live_rows/generations
    staged_op.functional(dynamic_inputs=True)
    with pytest.raises(ValueError, match="require slots"):
        staged_op.stage_chunk(None, None, 0, None, (None, None, None, None))
    with pytest.raises(ValueError, match="generations"):
        staged_op.finalize(torch.zeros((4, 2, LOGPROB_FIELDS), dtype=torch.int32), slots=slots, live_rows=live)

    # compact finalize() rejects missing/non-contiguous/wrong-shape/wrong-dtype operands and staged bounds
    compact_op = PreparedStagedLogprobs(comp, slots, epochs, live, frame, batch=4, width=2, vocabulary=256, compact_rows=6, hidden_dim=16)
    good_staged = torch.zeros((4, 2, LOGPROB_FIELDS), dtype=torch.int32)
    good_lse = torch.zeros((4, 2), dtype=torch.float32)
    good_drafts = torch.zeros((4, 1), dtype=torch.int64)
    good_dlogits = torch.zeros((4, 1), dtype=torch.float32)
    good_hidden = torch.zeros((6, 16), dtype=torch.bfloat16)
    good_head = torch.zeros((256, 16), dtype=torch.bfloat16)
    good_idx = torch.zeros((8,), dtype=torch.int64)
    with pytest.raises(ValueError, match="staged tensor"):
        compact_op.finalize(torch.zeros((3, 2, LOGPROB_FIELDS), dtype=torch.int32))
    with pytest.raises(ValueError, match="staged tensor"):
        compact_op.finalize(torch.zeros((4, 2, LOGPROB_FIELDS), dtype=torch.float32))
    with pytest.raises(ValueError, match="gate tensor"):
        compact_op.finalize(good_staged, gate=torch.zeros((1,), dtype=torch.int64))
    with pytest.raises(ValueError, match="requires contiguous lse_out"):
        compact_op.finalize(good_staged)
    with pytest.raises(ValueError, match="lse_out"):
        compact_op.finalize(
            good_staged, lse_out=torch.zeros((4, 3), dtype=torch.float32),
            drafts=good_drafts, draft_logits_out=good_dlogits,
            hidden=good_hidden, head_weight=good_head, sample_indices=good_idx,
        )
    with pytest.raises(ValueError, match="drafts"):
        compact_op.finalize(
            good_staged, lse_out=good_lse, drafts=torch.zeros((3, 1), dtype=torch.int64),
            draft_logits_out=good_dlogits, hidden=good_hidden, head_weight=good_head, sample_indices=good_idx,
        )
    with pytest.raises(ValueError, match="draft_logits_out"):
        compact_op.finalize(
            good_staged, lse_out=good_lse, drafts=good_drafts,
            draft_logits_out=torch.zeros((4, 2), dtype=torch.float32),
            hidden=good_hidden, head_weight=good_head, sample_indices=good_idx,
        )
    with pytest.raises(ValueError, match="hidden"):
        compact_op.finalize(
            good_staged, lse_out=good_lse, drafts=good_drafts, draft_logits_out=good_dlogits,
            hidden=torch.zeros((5, 16), dtype=torch.bfloat16), head_weight=good_head, sample_indices=good_idx,
        )
    with pytest.raises(ValueError, match="head_weight"):
        compact_op.finalize(
            good_staged, lse_out=good_lse, drafts=good_drafts, draft_logits_out=good_dlogits,
            hidden=good_hidden, head_weight=torch.zeros((255, 16), dtype=torch.bfloat16), sample_indices=good_idx,
        )
    with pytest.raises(ValueError, match="sample_indices"):
        compact_op.finalize(
            good_staged, lse_out=good_lse, drafts=good_drafts, draft_logits_out=good_dlogits,
            hidden=good_hidden, head_weight=good_head, sample_indices=torch.zeros((7,), dtype=torch.int64),
        )

    # 2. PreparedSpeculativeDistributions.run_chunk & _run_compact inplace_probabilities guards
    dist = object.__new__(PreparedSpeculativeDistributions)
    dist.chunk_batch = None
    dist.full_batch = 8
    dist._use_reuse_filter = False
    with pytest.raises(ValueError, match="requires chunk_batch"):
        dist.run_chunk({}, None, 0)
    dist.chunk_batch = 4
    with pytest.raises(ValueError, match="run_chunk row_offset"):
        dist.run_chunk({}, None, -1)
    with pytest.raises(ValueError, match="run_chunk row_offset"):
        dist.run_chunk({}, None, 5)
    # _slice_chunk_rows supports both full-batch and chunk-local overrides at row_offset > 0
    full_cands = torch.arange(8 * 3).view(8, 3)
    chunk_cands = torch.arange(4 * 3).view(4, 3) + 100
    assert torch.equal(_slice_chunk_rows(full_cands, 4, 8, 4, "candidates"), full_cands[4:8])
    assert _slice_chunk_rows(chunk_cands, 4, 8, 4, "candidates") is chunk_cands
    with pytest.raises(ValueError, match="candidates batch dim 6"):
        _slice_chunk_rows(torch.zeros((6, 3)), 4, 8, 4, "candidates")

    dist_ip = object.__new__(PreparedSpeculativeDistributions)
    dist_ip.compact_rows = 8
    dist_ip.state = SimpleNamespace(vocab_size=32)
    dist_ip.inplace_probabilities = True
    with pytest.raises(ValueError, match="inplace_probabilities requires probabilities_out"):
        dist_ip._run_compact({"scores": torch.zeros((4, 32))}, torch.zeros((8, 32)), None)

    # 3. PreparedStochasticVerification.run_chunk bounds check
    ver = object.__new__(PreparedStochasticVerification)
    ver._prepared = True
    ver.broadcast = None
    ver.chunk_batch = 4
    ver._direct_cuda = True
    ver.batch_size = 4
    ver.verify_width = 2
    ver.vocab_size = 32
    ver.full_batch = 8
    with pytest.raises(ValueError, match="run_chunk row_offset"):
        ver.run_chunk({}, None, None, None, row_offset=-1, out=None)
    with pytest.raises(ValueError, match="run_chunk row_offset"):
        ver.run_chunk({}, None, None, None, row_offset=5, out=None)

    # 4. Duplicate token_ids in _finalize_staged_logprobs must not sum duplicate chosen logprobs (TRITON_INTERPRET=1)
    import os
    import subprocess
    import sys

    script = """
import torch
from hyperflare_recipes.components.vocabulary_logprobs import _finalize_staged_logprobs
from ignition.components.completion import LOGPROB_FIELDS, LOGPROB_PAIR_FIELDS, MAX_LOGPROB_TOKEN_IDS, MAX_TOP_LOGPROBS

records = torch.zeros((1, 2, 24), dtype=torch.int64)
records[0, 0, 0] = 1
records[0, 0, 8] = 1
records[0, 0, 16] = 42
frame = torch.tensor([0], dtype=torch.int32)
requested = torch.tensor([True, False], dtype=torch.bool)
slots = torch.tensor([0], dtype=torch.int32)
gens = torch.tensor([1], dtype=torch.int64)
live = torch.tensor([1], dtype=torch.int32)
counts = torch.tensor([3, 0], dtype=torch.int32)
staged = torch.zeros((1, 1, LOGPROB_FIELDS), dtype=torch.int32)
lp_bits = torch.tensor([-1.25], dtype=torch.float32).view(torch.int32).item()
# Put token 42 twice in cached pairs to trigger duplicate-lane match!
for lane in (0, 1, 2):
    staged[0, 0, (1 + lane) * LOGPROB_PAIR_FIELDS] = 42 if lane < 2 else 7
    staged[0, 0, (1 + lane) * LOGPROB_PAIR_FIELDS + 1] = lp_bits
out_lp = torch.zeros((1, 2, 1, LOGPROB_FIELDS), dtype=torch.int32)
gate = torch.tensor([1], dtype=torch.int32)
dummy = torch.zeros((1,), dtype=torch.int32)
_finalize_staged_logprobs[(1, 1)](
    records, frame, requested, slots, gens, live, counts, staged, out_lp, gate,
    torch.zeros((1, 1), dtype=torch.float32),
    torch.zeros((1, 1), dtype=torch.int64),
    torch.zeros((1, 1), dtype=torch.float32),
    torch.zeros((1, 4), dtype=torch.bfloat16),
    torch.zeros((64, 4), dtype=torch.bfloat16),
    torch.zeros((1,), dtype=torch.int64),
    WIDTH=1, SLOTS=2, FIELDS=24, TOP=MAX_TOP_LOGPROBS, IDS=MAX_LOGPROB_TOKEN_IDS,
    OUTPUT_TOKENS=1, OUTPUT_FIELDS=LOGPROB_FIELDS, PAIR_FIELDS=LOGPROB_PAIR_FIELDS,
    HIDDEN_DIM=4, COMPACT_ROWS=1, HAS_PRECOMPUTED_CHOSEN=False, num_warps=4,
)
got = out_lp[0, 0, 0, 1].view(torch.float32).item()
assert got == -1.25, f"expected -1.25 (first match), got {got} (duplicate summed!)"
"""
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    subprocess.run([sys.executable, "-c", script], env=env, check=True)


def test_speculative_filter_batch_targets_l2_64_rows():
    from hyperflare_recipes.components.parallel_draft import _speculative_filter_batch

    assert _speculative_filter_batch(1536, 6, compact=True) == 64
    assert _speculative_filter_batch(1024, 8, compact=True) == 64
    assert _speculative_filter_batch(65, 8, compact=True) == 64
    assert _speculative_filter_batch(64, 8, compact=True) is None
    assert _speculative_filter_batch(8, 8, compact=True) is None

    assert _speculative_filter_batch(64, 8, compact=False) == 8
    assert _speculative_filter_batch(64, 16, compact=False) == 4
    assert _speculative_filter_batch(64, 6, compact=False) == 10
    assert _speculative_filter_batch(4, 16, compact=False) is None
    assert _speculative_filter_batch(2, 128, compact=False) == 1


def test_target_scores_compact_row_offset_strip_parity_in_interpreter():
    """Fused compact score strip loop with row_offset matches full-pass _target_scores_compact bitwise."""
    for kernel in (
        speculation._target_scores_kernel,
        speculation._target_scores_finish,
        speculation._target_scores_compact_kernel,
        speculation._target_scores_compact_finish,
    ):
        assert "row_offset" in set(kernel.do_not_specialize)

    script = """
import torch
import triton
from hyperflare_recipes.components.speculation import (
    _SCORE_BLOCK,
    _target_scores_compact_finish,
    _target_scores_compact_kernel,
)
from ignition.components.sampling import DeviceRequestState, RUNNING

torch.manual_seed(2026)
batch, width, vocab = 5, 3, 64
compact_rows = 10
blocks = triton.cdiv(vocab, _SCORE_BLOCK)
block_count = max(16, triton.next_power_of_2(blocks))

state = DeviceRequestState.allocate(torch.device("cpu"), vocab_size=vocab, capacity=batch)
state.status.fill_(RUNNING)
state.generation.fill_(7)
state.top_k.copy_(torch.tensor([vocab, 12, 0, 8, vocab], dtype=torch.int32))
state.parameters[:, 0] = torch.tensor([1.0, 0.8, 1.2, 1.0, 0.7])
state.parameters[:, 1] = torch.tensor([1.0, 0.9, 0.95, 1.0, 0.85])
state.parameters[:, 2] = 0.0
state.parameters[:, 3] = torch.tensor([1.0, 1.2, 1.0, 1.1, 1.0])
state.parameters[:, 4] = torch.tensor([0.0, 0.2, 0.0, 0.1, 0.0])
state.parameters[:, 5] = torch.tensor([0.0, 0.1, 0.0, 0.05, 0.0])
state.histogram[1, 5] = 2

slots = torch.tensor([0, 1, 2, 3, 2], dtype=torch.int32)  # rows 2 & 4 duplicate slot 2
generations = torch.full((batch,), 7, dtype=torch.int64)
live_rows = torch.tensor([batch], dtype=torch.int32)
candidates = torch.randint(0, vocab, (batch, width), dtype=torch.int64)
sample_limits = torch.tensor([3, 2, 1, 2, 0], dtype=torch.int32)
token_limits = torch.tensor([2, 2, 1, 2, 1], dtype=torch.int32)
query_start_loc = torch.zeros((batch + 1,), dtype=torch.int32)
query_start_loc[1:] = torch.cumsum(sample_limits, 0)
token_requests = torch.full((compact_rows,), -1, dtype=torch.int64)
cursor = 0
for r in range(batch):
    for _ in range(int(sample_limits[r].item())):
        token_requests[cursor] = r
        cursor += 1
packed_grammar = torch.full((batch, width, (vocab + 31) // 32), -1, dtype=torch.int32)
packed_grammar[0, 1, 0] = 0x55555555

logits = torch.randn((compact_rows, vocab), dtype=torch.float32)
logits[6, 11] = float("nan")
logits[8:] = float("nan")

ref_scores = torch.zeros((compact_rows, vocab), dtype=torch.float32)
ref_bmax = torch.zeros((compact_rows, blocks), dtype=torch.float32)
ref_max = torch.empty((compact_rows,), dtype=torch.float32)
ref_valid = torch.empty((compact_rows,), dtype=torch.bool)
ref_topk = torch.empty((compact_rows,), dtype=torch.int32)
ref_topp = torch.empty((compact_rows,), dtype=torch.float32)
_target_scores_compact_kernel[(compact_rows, blocks)](
    logits, state.histogram, candidates, slots, state.parameters,
    state.grammar_mask, state.grammar_enabled, ref_scores, ref_bmax, packed_grammar,
    token_requests, query_start_loc, token_limits,
    state.histogram.stride(0), state.grammar_mask.stride(0), 0, candidates.stride(0),
    packed_grammar.stride(0), packed_grammar.stride(1),
    CAPACITY=state.capacity, BATCH=batch, WIDTH=width, V=vocab,
    PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
    HAS_3D_GRAMMAR=False, HAS_PACKED_GRAMMAR=True, HAS_TOKEN_LIMITS=True,
    BLOCK=_SCORE_BLOCK, BLOCKS=blocks,
)
_target_scores_compact_finish[(compact_rows,)](
    ref_bmax, candidates, slots, generations, live_rows,
    state.generation, state.status, state.top_k, state.parameters,
    state.grammar_enabled, slots, token_limits, token_requests, query_start_loc,
    ref_max, ref_valid, ref_topk, ref_topp,
    candidates.stride(0), CAPACITY=state.capacity, BATCH=batch,
    WIDTH=width, V=vocab, PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
    HAS_3D_GRAMMAR=False, GRAMMAR_ROWS=0, HAS_PACKED_GRAMMAR=True,
    HAS_TOKEN_LIMITS=True, BLOCKS=blocks, BLOCK_COUNT=block_count,
    RUNNING_STATE=RUNNING,
)

got_scores = torch.zeros((compact_rows, vocab), dtype=torch.float32)
got_max = torch.empty((compact_rows,), dtype=torch.float32)
got_valid = torch.empty((compact_rows,), dtype=torch.bool)
got_topk = torch.empty((compact_rows,), dtype=torch.int32)
got_topp = torch.empty((compact_rows,), dtype=torch.float32)
fb = 4
strip_bmax = torch.empty((fb, blocks), dtype=torch.float32)
for r0 in range(0, compact_rows, fb):
    r1 = min(r0 + fb, compact_rows)
    cb = r1 - r0
    _target_scores_compact_kernel[(cb, blocks)](
        logits, state.histogram, candidates, slots, state.parameters,
        state.grammar_mask, state.grammar_enabled, got_scores[r0:r1], strip_bmax[:cb], packed_grammar,
        token_requests, query_start_loc, token_limits,
        state.histogram.stride(0), state.grammar_mask.stride(0), 0, candidates.stride(0),
        packed_grammar.stride(0), packed_grammar.stride(1),
        CAPACITY=state.capacity, BATCH=batch, WIDTH=width, V=vocab,
        PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
        HAS_3D_GRAMMAR=False, HAS_PACKED_GRAMMAR=True, HAS_TOKEN_LIMITS=True,
        BLOCK=_SCORE_BLOCK, BLOCKS=blocks, row_offset=r0,
    )
    _target_scores_compact_finish[(cb,)](
        strip_bmax[:cb], candidates, slots, generations, live_rows,
        state.generation, state.status, state.top_k, state.parameters,
        state.grammar_enabled, slots, token_limits, token_requests, query_start_loc,
        got_max, got_valid, got_topk, got_topp,
        candidates.stride(0), CAPACITY=state.capacity, BATCH=batch,
        WIDTH=width, V=vocab, PREFIX_OFFSET=0, MAX_PREFIX=width - 1,
        HAS_3D_GRAMMAR=False, GRAMMAR_ROWS=0, HAS_PACKED_GRAMMAR=True,
        HAS_TOKEN_LIMITS=True, BLOCKS=blocks, BLOCK_COUNT=block_count,
        RUNNING_STATE=RUNNING, row_offset=r0,
    )

torch.testing.assert_close(got_scores, ref_scores, rtol=0, atol=0, equal_nan=True)
torch.testing.assert_close(got_max, ref_max, rtol=0, atol=0, equal_nan=True)
assert torch.equal(got_valid, ref_valid)
assert torch.equal(got_topk, ref_topk)
assert torch.equal(got_topp, ref_topp)
"""
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    subprocess.run([sys.executable, "-c", script], env=env, check=True)


def test_trusted_verification_skips_mass_scan_and_keeps_compact_index_bounds(monkeypatch):
    """Trusted probability verification skips redundant full-vocab scans while enforcing compact index bounds."""
    from hyperflare_recipes.components.speculation import (
        PreparedStochasticVerification,
        SpeculativeRngState,
    )

    batch, width, vocab, compact_rows = 4, 3, 16, 6
    state = _make_state(capacity=batch, vocab=vocab)
    rng = SpeculativeRngState.allocate(torch.device("cpu"), capacity=batch)
    rng.generation.fill_(3)
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.full((batch,), 3, dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    draft_ids = torch.zeros((batch, width - 1), dtype=torch.int64)
    draft_probs = torch.full((batch, width - 1, vocab), 1.0 / vocab, dtype=torch.float32)
    target_probs = torch.full((compact_rows, vocab), 1.0 / vocab, dtype=torch.float32)
    # Row 0's compact target slot 0 has mass 0.5 (not 1.0): untrusted rejects it, trusted accepts it.
    target_probs[0].fill_(0.5 / vocab)
    # Row 2's draft has mass 0.5: untrusted rejects it, trusted_draft accepts it.
    draft_probs[2, 0].fill_(0.5 / vocab)
    # Row 1 has out-of-range compact sample_index (-1) for active col 1: BOTH untrusted and trusted MUST reject it!
    # Row 3 has sample_limit 1 < token_limit 2: BOTH untrusted and trusted MUST reject it!
    sample_indices = torch.tensor([
        0, 1, -1,
        2, -1, -1,
        3, 4, -1,
        5, 5, -1,
    ], dtype=torch.int64)
    sample_limits = torch.tensor([2, 2, 2, 1], dtype=torch.int32)
    token_limits = torch.tensor([2, 2, 2, 2], dtype=torch.int32)

    def _stub_verify_chain(draft_p, ids, target_p, indep, emitted, *, seed, offset):
        emitted.fill_(0)
        return torch.zeros((batch, width), dtype=torch.int64), indep, emitted

    monkeypatch.setattr(speculation, "verify_chain", _stub_verify_chain)

    untrusted = PreparedStochasticVerification(
        draft_probs.clone(), draft_ids, target_probs, state, slots, generations, live_rows,
        rng=rng, token_limits=token_limits, sample_indices=sample_indices, sample_limits=sample_limits,
        inplace_mask=True,
    )
    assert untrusted.trusted_draft_probabilities is False
    assert untrusted.trusted_target_probabilities is False
    assert untrusted.probability_masks == ()
    untrusted._prepared = True
    assert untrusted().valid.tolist() == [False, False, False, False]

    # Target-only trust: row 0 skips target mass scan -> True; row 2 still fails
    # untrusted draft mass scan -> False; rows 1 & 3 fail compact index/limit bounds -> False.
    trusted_target_only = PreparedStochasticVerification(
        draft_probs.clone(), draft_ids, target_probs, state, slots, generations, live_rows,
        rng=rng, token_limits=token_limits, sample_indices=sample_indices, sample_limits=sample_limits,
        inplace_mask=True, trusted_target_probabilities=True,
    )
    assert trusted_target_only.trusted_draft_probabilities is False
    assert trusted_target_only.trusted_target_probabilities is True
    trusted_target_only._prepared = True
    assert trusted_target_only().valid.tolist() == [True, False, False, False]

    trusted = PreparedStochasticVerification(
        draft_probs.clone(), draft_ids, target_probs, state, slots, generations, live_rows,
        rng=rng, token_limits=token_limits, sample_indices=sample_indices, sample_limits=sample_limits,
        inplace_mask=True, trusted_draft_probabilities=True, trusted_target_probabilities=True,
    )
    assert trusted.trusted_draft_probabilities is True
    assert trusted.trusted_target_probabilities is True
    trusted._prepared = True
    # Rows 0 & 2 skip mass scan -> True; rows 1 & 3 fail compact index/limit bounds -> False.
    assert trusted().valid.tolist() == [True, False, True, False]

    # Verify _validate_compact_target_indices matches _validate_compact_target_finish on bounds (TRITON_INTERPRET=1).
    script = """
import torch
from hyperflare_recipes.components.speculation import _validate_compact_target_indices

batch, width, compact_rows = 5, 3, 6
sample_indices = torch.tensor([
    0, 1, 2,   # row 0: valid (lim=2, sample_lim=2)
    3, -1, 0,  # row 1: negative index at active col 1 -> False
    4, 6, 0,   # row 2: index == compact_rows at active col 1 -> False
    5, 5, 0,   # row 3: sample_lim=1 < tok_lim=2 -> False
    0, -1, 99, # row 4: tok_lim=1 -> inactive cols 1,2 ignored -> True
], dtype=torch.int64)
sample_limits = torch.tensor([2, 2, 2, 1, 1], dtype=torch.int32)
token_limits = torch.tensor([2, 2, 2, 2, 1], dtype=torch.int32)
valid = torch.ones((batch,), dtype=torch.bool)
_validate_compact_target_indices[(batch,)](
    sample_indices, sample_limits, token_limits, valid,
    COMPACT_ROWS=compact_rows, WIDTH=width, LIMITED=True,
)
assert valid.tolist() == [True, False, False, False, True], valid.tolist()

# Pre-existing False must remain False even when indices are valid.
valid_pre = torch.tensor([False, True, True, True, True], dtype=torch.bool)
_validate_compact_target_indices[(batch,)](
    sample_indices, sample_limits, token_limits, valid_pre,
    COMPACT_ROWS=compact_rows, WIDTH=width, LIMITED=True,
)
assert valid_pre.tolist() == [False, False, False, False, True], valid_pre.tolist()

# Unlimited mode checks all WIDTH columns.
valid_unlim = torch.ones((batch,), dtype=torch.bool)
_validate_compact_target_indices[(batch,)](
    sample_indices, torch.tensor([3, 3, 3, 3, 3], dtype=torch.int32), token_limits, valid_unlim,
    COMPACT_ROWS=compact_rows, WIDTH=width, LIMITED=False,
)
assert valid_unlim.tolist() == [True, False, False, True, False], valid_unlim.tolist()
"""
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    subprocess.run([sys.executable, "-c", script], env=env, check=True)

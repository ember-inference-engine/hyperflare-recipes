# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 distributions and speculative block correction on vocabulary shards.

Each rank retains its probabilities and exchanges compact reduction records.
Proposal scores occupy their probability destination until normalization; only
reduction records need separate scratch. Correction tiles evaluate all prepared
positions together, sharing the selected-token prefix calculation.
"""

import torch
import triton
import triton.language as tl

from ignition.preparation.scratch import bind_scratch
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from hyperflare_recipes.components.collectives import PreparedAllGather
from .markov_sampling import _row_live, _score_max_and_bad, _token_noise, _transition_bias, RowScaledFP8MarkovWeight
from .speculation import SpeculativeAcceptance, TARGET_RNG_DOMAIN, _geometry, _metadata, _tensor

SUMMARY_WORDS = 32
_WORDS = tl.constexpr(SUMMARY_WORDS)


def _resolve_summary_words(required_words: int, runtime) -> int:
    """Align per-rank FP32 summary width to a wider PCIe DcpAllToAll channel when shared across widths."""
    if runtime is None:
        return required_words
    heads = getattr(runtime, "heads_per_rank", None)
    head_dim = getattr(runtime, "query_head_dim", None)
    if type(heads) is int and type(head_dim) is int and heads > 0 and head_dim > 0:
        bf16_cols = heads * head_dim
        if bf16_cols % 2 == 0:
            runtime_words = bf16_cols // 2
            if runtime_words > required_words:
                if runtime_words & (runtime_words - 1) != 0:
                    raise ValueError(
                        f"vocabulary sampling summary runtime width ({runtime_words} FP32 words) must be a power of two"
                    )
                return runtime_words
    return required_words
_TARGET_DOMAIN = tl.constexpr(TARGET_RNG_DOMAIN)

# High-byte diagnostic bitmask encoded as (detail << 8) | INVALID_DISTRIBUTION
# when _complete_block rejects a row.
DIST_ERR_LIVENESS = 1
DIST_ERR_TARGET_INVALID = 2
DIST_ERR_TARGET_MASS = 4
DIST_ERR_DRAFT_INVALID = 8
DIST_ERR_DRAFT_MASS = 16
DIST_ERR_DRAFT_PROB = 32
DIST_ERR_DRAFT_TOKEN = 64
DIST_ERR_NO_WINNER = 128

_DIST_ERR_LIVENESS = tl.constexpr(DIST_ERR_LIVENESS)
_DIST_ERR_TARGET_INVALID = tl.constexpr(DIST_ERR_TARGET_INVALID)
_DIST_ERR_TARGET_MASS = tl.constexpr(DIST_ERR_TARGET_MASS)
_DIST_ERR_DRAFT_INVALID = tl.constexpr(DIST_ERR_DRAFT_INVALID)
_DIST_ERR_DRAFT_MASS = tl.constexpr(DIST_ERR_DRAFT_MASS)
_DIST_ERR_DRAFT_PROB = tl.constexpr(DIST_ERR_DRAFT_PROB)
_DIST_ERR_DRAFT_TOKEN = tl.constexpr(DIST_ERR_DRAFT_TOKEN)
_DIST_ERR_NO_WINNER = tl.constexpr(DIST_ERR_NO_WINNER)


@triton.jit
def _prepare_proposal_step_gates(
    Limits,
    Valid,
    Tokens,
    Confidence,
    StepGates,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    ACTIVE_STEPS: tl.constexpr,
    BATCH_PAD: tl.constexpr,
    STEP_PAD: tl.constexpr,
    CAPACITY: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_LIVENESS: tl.constexpr = False,
):
    """Compute per-step proposal execution gates and clear inactive slots.

    When ``HAS_LIVENESS`` is set, non-live rows (``row >= LiveRows``, invalid
    or duplicate slots, generation mismatch, or ``Status != RUNNING``) are
    masked to zero limits (zero drafts) even if stale nonzero values remain in
    ``Limits``. Callers must still zero inactive ``token_limits`` passed to
    downstream verification so skipped proposal buffers are never read.
    """
    row = tl.arange(0, BATCH_PAD)
    step = tl.arange(0, STEP_PAD)
    row_ok = row < BATCH
    if HAS_LIVENESS:
        live_rows = tl.load(LiveRows)
        slot = tl.load(Slots + row, row_ok, other=-1).to(tl.int64)
        safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
        selected = (
            row_ok
            & (row < live_rows)
            & (live_rows >= 0)
            & (live_rows <= BATCH)
            & (slot >= 0)
            & (slot < CAPACITY)
        )
        selected = selected & (
            tl.load(Generation + safe, row_ok, other=-1) == tl.load(Generations + row, row_ok, other=-2)
        )
        if BATCH_PAD <= 64:
            sharing = tl.sum((selected[None, :] & (slot[:, None] == slot[None, :])).to(tl.int32), 1)
        else:
            sharing = tl.zeros((BATCH_PAD,), dtype=tl.int32)
            for j in range(BATCH):
                slot_j = tl.load(Slots + j).to(tl.int64)
                safe_j = tl.minimum(tl.maximum(slot_j, 0), CAPACITY - 1)
                sel_j = (
                    (j < live_rows)
                    & (live_rows >= 0)
                    & (live_rows <= BATCH)
                    & (slot_j >= 0)
                    & (slot_j < CAPACITY)
                    & (tl.load(Generation + safe_j) == tl.load(Generations + j))
                )
                sharing += (sel_j & (slot == slot_j)).to(tl.int32)
        row_live = selected & (sharing <= 1) & (tl.load(Status + safe, row_ok, other=-1) == RUNNING)
    else:
        row_live = row_ok
    limits = tl.where(row_live, tl.load(Limits + row, row_ok, other=0), 0)
    drafts = tl.minimum(tl.maximum(limits - 1, 0), ACTIVE_STEPS)
    max_drafts = tl.max(tl.where(row_ok, drafts, 0), 0)
    gate_val = tl.where(step < max_drafts, 1, 0).to(tl.int32)
    # 4-int32 (16-byte) stride keeps every per-step gate view 16-byte aligned.
    tl.store(StepGates + step * 4, gate_val, step < ACTIVE_STEPS)
    inactive = row_ok[:, None] & (step[None, :] < WIDTH) & (step[None, :] >= drafts[:, None])
    idx = row[:, None] * WIDTH + step[None, :]
    tl.store(Valid + idx, False, mask=inactive)
    tl.store(Tokens + idx, 0, mask=inactive)
    if HAS_CONFIDENCE:
        tl.store(Confidence + idx, 0.0, mask=inactive)


@triton.jit
def _score_max_and_bad_with_index(score):
    """Single-pass FP32 max, left-tie-break argmax, and NaN/+inf invalidity flag.

    Normalizes -0.0 to +0.0 before order-preserving IEEE bit mapping so IEEE
    -0.0 == +0.0 left tie-breaking matches ``tl.max(..., return_indices_tie_break_left=True)``.
    """
    bits = score.to(tl.int32, bitcast=True)
    bits = tl.where(score == 0.0, 0, bits)
    flip = tl.full((), 0x7FFFFFFF, tl.int32)
    qnan = tl.full((), 0x7FC00000, tl.int32)
    pos_inf = tl.full((), 0x7F800000, tl.int32)
    key = tl.where(score != score, qnan, tl.where(bits < 0, bits ^ flip, bits))
    max_key, winner = tl.max(key, 0, return_indices=True, return_indices_tie_break_left=True)
    maximum = tl.where(max_key < 0, max_key ^ flip, max_key).to(tl.float32, bitcast=True)
    return maximum, winner, max_key >= pos_inf


@triton.jit
def _score_tiles(
    VocabularyOffset,
    Logits,
    Probabilities,
    Partials,
    Embedding,
    Head,
    HeadScale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    Grammar,
    GrammarEnabled,
    PackedGrammar,
    Seeds,
    Offsets,
    Limits,
    SampleIndices,
    SampleLimits,
    Gate,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    mask_stride,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    DRAFTS: tl.constexpr,
    PREFIX: tl.constexpr,
    BLOCKS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    MARKOV: tl.constexpr,
    RANK: tl.constexpr,
    FP8: tl.constexpr,
    SAMPLE: tl.constexpr,
    STEP: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
    GRAMMAR_WIDTH: tl.constexpr = 0,
    HAS_CONFIDENCE: tl.constexpr = True,
):
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    tile, lane_row = tl.program_id(0), tl.program_id(1)
    position = STEP if SAMPLE else lane_row % WIDTH
    request_row = lane_row if SAMPLE else lane_row // WIDTH
    partial = Partials + lane_row * 6 * BLOCKS + tile
    raw_live = tl.load(LiveRows)
    live_rows = tl.where((raw_live >= 0) & (raw_live <= BATCH), raw_live, 0)
    if request_row >= live_rows:
        tl.store(partial, -float("inf"))
        tl.store(partial + BLOCKS, 0.0)
        tl.store(partial + 2 * BLOCKS, -float("inf"))
        tl.store(partial + 3 * BLOCKS, 0.0)
        tl.store(partial + 4 * BLOCKS, 1.0)
        if HAS_CONFIDENCE:
            tl.store(partial + 5 * BLOCKS, 0.0)
        return
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + request_row)
        if position >= sample_limit:
            tl.store(partial, -float("inf"))
            tl.store(partial + BLOCKS, 0.0)
            tl.store(partial + 2 * BLOCKS, -float("inf"))
            tl.store(partial + 3 * BLOCKS, 0.0)
            tl.store(partial + 4 * BLOCKS, 1.0)
            if HAS_CONFIDENCE:
                tl.store(partial + 5 * BLOCKS, 0.0)
            return
    if HAS_LIMITS:
        limit = tl.load(Limits + request_row)
        active = (position < limit - 1) if SAMPLE else (position < limit)
        if not active:
            tl.store(partial, -float("inf"))
            tl.store(partial + BLOCKS, 0.0)
            tl.store(partial + 2 * BLOCKS, -float("inf"))
            tl.store(partial + 3 * BLOCKS, 0.0)
            tl.store(partial + 4 * BLOCKS, 1.0)
            if HAS_CONFIDENCE:
                tl.store(partial + 5 * BLOCKS, 0.0)
            return
    vocab_offset = tl.load(VocabularyOffset)
    local_id = tile * BLOCK + tl.arange(0, BLOCK)
    global_id = vocab_offset + local_id
    present = (local_id < LOCAL) & (global_id < VOCAB)
    phys = tl.load(SampleIndices + lane_row) if HAS_INDICES else (request_row * WIDTH + position)
    if HAS_INDICES:
        value = tl.load(
            Logits + phys * logit_row_stride + local_id,
            present,
            other=0,
            eviction_policy="evict_first",
        ).to(tl.float32)
    else:
        value = tl.load(
            Logits + request_row * logit_row_stride + position * logit_step_stride + local_id,
            present,
            other=0,
            eviction_policy="evict_first",
        ).to(tl.float32)
    if MARKOV:
        predecessor = tl.load(Pending + request_row) if STEP == 0 else tl.load(Drafts + request_row * DRAFTS + STEP - 1)
        predecessor = tl.minimum(tl.maximum(predecessor, 0), VOCAB - 1)
        value += _transition_bias(
            Embedding, Head, HeadScale, predecessor, local_id, present, RANK, 64, BLOCK, FP8
        )
    slot = tl.minimum(tl.maximum(tl.load(Slots + request_row).to(tl.int64), 0), CAPACITY - 1)
    temperature = tl.load(Params + slot * 6)
    repeat = tl.load(Params + slot * 6 + 3)
    presence = tl.load(Params + slot * 6 + 4)
    frequency = tl.load(Params + slot * 6 + 5)
    if (repeat != 1) | (presence.to(tl.int32, bitcast=True) != 0) | (frequency.to(tl.int32, bitcast=True) != 0):
        count = tl.load(Histogram + slot * hist_stride + global_id, present, other=0)
        for preceding in tl.static_range(PREFIX):
            if preceding < position:
                count += (global_id == tl.load(Drafts + request_row * DRAFTS + preceding)).to(tl.int32)
        repeated = tl.where(value > 0, tl.div_rn(value, repeat), value * repeat)
        value = tl.where(count > 0, repeated, value)
        value -= (count > 0).to(tl.float32) * presence
        value -= count.to(tl.float32) * frequency
    eff_temp = tl.where(temperature > 0, temperature, 1.0)
    if eff_temp != 1.0:
        value = tl.div_rn(value, eff_temp)
    if GRAMMAR_WIDTH:
        # Compact logit rows and request slots can differ from the proposal row;
        # index conditional per-position allowances strictly by request_row,
        # replacing the 2-D position-0 slot mask across all verification positions.
        words: tl.constexpr = (VOCAB + 31) // 32
        plane = (request_row.to(tl.int64) * GRAMMAR_WIDTH + position) * words
        allowed = tl.load(PackedGrammar + plane + global_id // 32, present, other=0)
        present &= ((allowed >> (global_id % 32)) & 1) != 0
    elif tl.load(GrammarEnabled + slot) != 0:
        allowed = tl.load(Grammar + slot * mask_stride + global_id // 32, present, other=0)
        present &= ((allowed >> (global_id % 32)) & 1) != 0
    value = tl.where(present, value, -float("inf"))
    if SAMPLE:
        if temperature > 0:
            maximum, invalid = _score_max_and_bad(value, 0)
            choice = value + _token_noise(
                tl.load(Seeds + request_row), tl.load(Offsets + request_row) + 4 * STEP, global_id
            )
            choice_max, winner = tl.max(choice, 0, return_indices=True, return_indices_tie_break_left=True)
        else:
            maximum, winner, invalid = _score_max_and_bad_with_index(value)
            choice_max = maximum
    else:
        maximum, winner, invalid = _score_max_and_bad_with_index(value)
        choice_max = maximum
    if tile == 0:
        invalid |= ~_row_live(Slots, Generations, LiveRows, Generation, Status, request_row, CAPACITY, BATCH, RUNNING)
    if not SAMPLE:
        top_k = tl.load(TopK + slot)
        invalid |= (top_k > 0) & (top_k < VOCAB)
        invalid |= (tl.load(Params + slot * 6 + 1) != 1) | (tl.load(Params + slot * 6 + 2) != 0)
    if HAS_CONFIDENCE:
        stable_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
        exp_val = tl.exp(value - stable_max)
        mass = tl.sum(exp_val, 0)
        mass2 = tl.sum(exp_val * exp_val, 0)
    else:
        if temperature > 0:
            stable_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
            exp_val = tl.exp(value - stable_max)
            mass = tl.sum(exp_val, 0)
        else:
            mass = tl.where(
                tl.abs(maximum) < float("inf"),
                tl.full((), 1.0, tl.float32),
                tl.full((), 0.0, tl.float32),
            )
    # Scores are consumed before this same region becomes retained probabilities;
    # greedy (temperature <= 0) writes exact one-hot probabilities directly in
    # _finish_distribution without reading back scores.
    if temperature > 0:
        tl.store(Probabilities + phys * LOCAL + local_id, value, local_id < LOCAL)
    tl.store(partial, maximum)
    tl.store(partial + BLOCKS, mass)
    tl.store(partial + 2 * BLOCKS, choice_max)
    tl.store(partial + 3 * BLOCKS, (vocab_offset + tile * BLOCK + winner).to(tl.float32))
    tl.store(partial + 4 * BLOCKS, invalid.to(tl.float32))
    if HAS_CONFIDENCE:
        tl.store(partial + 5 * BLOCKS, mass2)


@triton.jit
def _score_tiles_markov_batched(
    VocabularyOffset,
    Logits,
    Probabilities,
    Partials,
    Embedding,
    Head,
    HeadScale,
    Pending,
    Drafts,
    Histogram,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    TopK,
    Grammar,
    GrammarEnabled,
    Seeds,
    Offsets,
    Limits,
    Gate,
    logit_row_stride,
    logit_step_stride,
    hist_stride,
    mask_stride,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    DRAFTS: tl.constexpr,
    PREFIX: tl.constexpr,
    BLOCKS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    MARKOV: tl.constexpr,
    RANK: tl.constexpr,
    FP8: tl.constexpr,
    SAMPLE: tl.constexpr,
    STEP: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    HAS_LIMITS: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = True,
):
    """Multi-row Tensor-Core Markov proposal scorer sharing Head loads across ROWS_PER_CTA requests."""
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    tile = tl.program_id(0)
    r_base = tl.program_id(1) * ROWS_PER_CTA
    raw_live = tl.load(LiveRows)
    live_rows = tl.where((raw_live >= 0) & (raw_live <= BATCH), raw_live, 0)
    if r_base >= live_rows:
        for i in tl.static_range(ROWS_PER_CTA):
            row = r_base + i
            if row < BATCH:
                partial = Partials + row * 6 * BLOCKS + tile
                tl.store(partial, -float("inf"))
                tl.store(partial + BLOCKS, 0.0)
                tl.store(partial + 2 * BLOCKS, -float("inf"))
                tl.store(partial + 3 * BLOCKS, 0.0)
                tl.store(partial + 4 * BLOCKS, 1.0)
                if HAS_CONFIDENCE:
                    tl.store(partial + 5 * BLOCKS, 0.0)
        return
    cols = tl.arange(0, 16)
    r_idx = tl.minimum(r_base + cols, BATCH - 1)
    r_valid = (cols < ROWS_PER_CTA) & (r_base + cols < live_rows)
    if HAS_LIMITS:
        row_limits = tl.load(Limits + r_idx, r_valid, other=0)
        any_active = tl.sum((r_valid & (STEP < row_limits - 1)).to(tl.int32), 0) != 0
        if not any_active:
            for i in tl.static_range(ROWS_PER_CTA):
                row = r_base + i
                if row < BATCH:
                    partial = Partials + row * 6 * BLOCKS + tile
                    tl.store(partial, -float("inf"))
                    tl.store(partial + BLOCKS, 0.0)
                    tl.store(partial + 2 * BLOCKS, -float("inf"))
                    tl.store(partial + 3 * BLOCKS, 0.0)
                    tl.store(partial + 4 * BLOCKS, 1.0)
                    if HAS_CONFIDENCE:
                        tl.store(partial + 5 * BLOCKS, 0.0)
            return

    vocab_offset = tl.load(VocabularyOffset)
    local_id = tile * BLOCK + tl.arange(0, BLOCK)
    global_id = vocab_offset + local_id
    present_base = (local_id < LOCAL) & (global_id < VOCAB)

    if STEP == 0:
        preds = tl.load(Pending + r_idx, r_valid, other=0)
    else:
        preds = tl.load(Drafts + r_idx * DRAFTS + STEP - 1, r_valid, other=0)
    preds = tl.minimum(tl.maximum(preds, 0), VOCAB - 1).to(tl.int64)

    acc = tl.zeros((BLOCK, 16), dtype=tl.float32)
    for start in tl.static_range(0, RANK, 64):
        col_k = start + tl.arange(0, 64)
        w = tl.load(
            Head + local_id[:, None].to(tl.int64) * RANK + col_k[None, :],
            present_base[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.bfloat16)
        e_rows = tl.load(
            Embedding + preds[:, None] * RANK + col_k[None, :],
            r_valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        acc = tl.dot(w, tl.trans(e_rows), acc, out_dtype=tl.float32)

    if FP8:
        scale = tl.load(HeadScale + local_id, present_base, other=0.0).to(tl.float32)
        acc = acc * scale[:, None]

    for i in tl.static_range(ROWS_PER_CTA):
        request_row = r_base + i
        if request_row < BATCH:
            partial = Partials + request_row * 6 * BLOCKS + tile
            row_active = request_row < live_rows
            if HAS_LIMITS:
                row_active = row_active & (STEP < tl.load(Limits + request_row) - 1)
            if not row_active:
                tl.store(partial, -float("inf"))
                tl.store(partial + BLOCKS, 0.0)
                tl.store(partial + 2 * BLOCKS, -float("inf"))
                tl.store(partial + 3 * BLOCKS, 0.0)
                tl.store(partial + 4 * BLOCKS, 1.0)
                if HAS_CONFIDENCE:
                    tl.store(partial + 5 * BLOCKS, 0.0)
            else:
                present = present_base
                bias = tl.sum(tl.where(cols[None, :] == i, acc, 0.0), axis=1)
                value = (
                    tl.load(
                        Logits + request_row * logit_row_stride + STEP * logit_step_stride + local_id,
                        present,
                        other=0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    + bias
                )
                slot = tl.minimum(tl.maximum(tl.load(Slots + request_row).to(tl.int64), 0), CAPACITY - 1)
                temperature = tl.load(Params + slot * 6)
                repeat = tl.load(Params + slot * 6 + 3)
                presence = tl.load(Params + slot * 6 + 4)
                frequency = tl.load(Params + slot * 6 + 5)
                if (
                    (repeat != 1)
                    | (presence.to(tl.int32, bitcast=True) != 0)
                    | (frequency.to(tl.int32, bitcast=True) != 0)
                ):
                    count = tl.load(Histogram + slot * hist_stride + global_id, present, other=0)
                    for preceding in tl.static_range(PREFIX):
                        if preceding < STEP:
                            count += (global_id == tl.load(Drafts + request_row * DRAFTS + preceding)).to(tl.int32)
                    repeated = tl.where(value > 0, tl.div_rn(value, repeat), value * repeat)
                    value = tl.where(count > 0, repeated, value)
                    value -= (count > 0).to(tl.float32) * presence
                    value -= count.to(tl.float32) * frequency
                eff_temp = tl.where(temperature > 0, temperature, 1.0)
                if eff_temp != 1.0:
                    value = tl.div_rn(value, eff_temp)
                if tl.load(GrammarEnabled + slot) != 0:
                    allowed = tl.load(Grammar + slot * mask_stride + global_id // 32, present, other=0)
                    present = present & (((allowed >> (global_id % 32)) & 1) != 0)
                value = tl.where(present, value, -float("inf"))
                if SAMPLE:
                    if temperature > 0:
                        maximum, invalid = _score_max_and_bad(value, 0)
                        choice = value + _token_noise(
                            tl.load(Seeds + request_row), tl.load(Offsets + request_row) + 4 * STEP, global_id
                        )
                        choice_max, winner = tl.max(
                            choice, 0, return_indices=True, return_indices_tie_break_left=True
                        )
                    else:
                        maximum, winner, invalid = _score_max_and_bad_with_index(value)
                        choice_max = maximum
                else:
                    maximum, winner, invalid = _score_max_and_bad_with_index(value)
                    choice_max = maximum
                if tile == 0:
                    invalid |= ~_row_live(
                        Slots, Generations, LiveRows, Generation, Status, request_row, CAPACITY, BATCH, RUNNING
                    )
                if HAS_CONFIDENCE:
                    stable_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
                    exp_val = tl.exp(value - stable_max)
                    mass = tl.sum(exp_val, 0)
                    mass2 = tl.sum(exp_val * exp_val, 0)
                else:
                    if temperature > 0:
                        stable_max = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
                        exp_val = tl.exp(value - stable_max)
                        mass = tl.sum(exp_val, 0)
                    else:
                        mass = tl.where(
                            tl.abs(maximum) < float("inf"),
                            tl.full((), 1.0, tl.float32),
                            tl.full((), 0.0, tl.float32),
                        )
                if temperature > 0:
                    tl.store(
                        Probabilities + (request_row * WIDTH + STEP) * LOCAL + local_id,
                        value,
                        local_id < LOCAL,
                    )
                tl.store(partial, maximum)
                tl.store(partial + BLOCKS, mass)
                tl.store(partial + 2 * BLOCKS, choice_max)
                tl.store(partial + 3 * BLOCKS, (vocab_offset + tile * BLOCK + winner).to(tl.float32))
                tl.store(partial + 4 * BLOCKS, invalid.to(tl.float32))
                if HAS_CONFIDENCE:
                    tl.store(partial + 5 * BLOCKS, mass2)


@triton.jit
def _softmax_records(
    Partials,
    Summary,
    Gate,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    HAS_GATE: tl.constexpr = False,
    WORDS: tl.constexpr = _WORDS,
    HAS_CONFIDENCE: tl.constexpr = True,
):
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    row = tl.program_id(0)
    tile = tl.arange(0, PAD)
    base = Partials + row * 6 * BLOCKS + tile
    maxima = tl.load(base, tile < BLOCKS, other=-float("inf"))
    weights = tl.load(base + BLOCKS, tile < BLOCKS, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    mass = tl.sum(weights * scale, 0)
    if HAS_CONFIDENCE:
        weights2 = tl.load(base + 5 * BLOCKS, tile < BLOCKS, other=0.0)
        mass2 = tl.sum(weights2 * scale * scale, 0)
    else:
        mass2 = tl.full((), 0.0, tl.float32)
    candidates = tl.load(base + 2 * BLOCKS, tile < BLOCKS, other=-float("inf"))
    cand_max, selected = tl.max(candidates, 0, return_indices=True, return_indices_tie_break_left=True)
    ids = tl.load(base + 3 * BLOCKS, tile < BLOCKS, other=0.0)
    identifier = tl.sum(tl.where(tile == selected, ids, 0.0), 0)
    bad = tl.sum(tl.load(base + 4 * BLOCKS, tile < BLOCKS, other=0.0), 0)
    word = tl.arange(0, WORDS)
    record = tl.where(
        word == 0,
        maximum,
        tl.where(
            word == 1,
            mass,
            tl.where(
                word == 2,
                cand_max,
                tl.where(
                    word == 3,
                    identifier,
                    tl.where(word == 4, bad, tl.where(word == 5, mass2, 0.0)),
                ),
            ),
        ),
    )
    tl.store(Summary + row * WORDS + word, record)


@triton.jit
def _finish_distribution(
    VocabularyOffset,
    Probabilities,
    Gathered,
    Valid,
    Tokens,
    TileMass,
    Confidence,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Params,
    SampleIndices,
    SampleLimits,
    Gate,
    LOCAL: tl.constexpr,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    STEP: tl.constexpr,
    WORLD: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    RUNNING: tl.constexpr,
    SAMPLE: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
    RANK_PAD: tl.constexpr,
    HAS_MASSES: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
    WORDS: tl.constexpr = _WORDS,
):
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    tile, distribution = tl.program_id(0), tl.program_id(1)
    row = distribution if SAMPLE else distribution // WIDTH
    position = STEP if SAMPLE else distribution % WIDTH
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + row)
        if position >= sample_limit:
            if HAS_MASSES:
                tl.store(TileMass + (row * WIDTH + position) * BLOCKS + tile, 0.0)
            if tile == 0:
                tl.store(Valid + row * WIDTH + position, False)
                if HAS_CONFIDENCE:
                    tl.store(Confidence + row * WIDTH + position, 0.0)
            return
    if HAS_LIMITS:
        limit = tl.load(Limits + row)
        active = (position < limit - 1) if SAMPLE else (position < limit)
        if not active:
            if HAS_MASSES:
                tl.store(TileMass + (row * WIDTH + position) * BLOCKS + tile, 0.0)
            if tile == 0:
                tl.store(Valid + row * WIDTH + position, False)
                if SAMPLE:
                    tl.store(Tokens + row * WIDTH + position, 0)
                if HAS_CONFIDENCE:
                    tl.store(Confidence + row * WIDTH + position, 0.0)
            return
    rank = tl.arange(0, RANK_PAD)
    records = Gathered + (distribution * WORLD + rank) * WORDS
    maxima = tl.load(records, rank < WORLD, other=-float("inf"))
    masses = tl.load(records + 1, rank < WORLD, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    total = tl.sum(masses * scale, 0)
    invalid = tl.sum(tl.load(records + 4, rank < WORLD, other=0.0), 0)
    # _score_tiles and _score_tiles_markov_batched already fold ~_row_live(...)
    # into tile 0's invalid slot (word 4) on every rank, so checking (invalid == 0)
    # enforces liveness without re-running an O(BATCH) scan in every tile CTA.
    valid = (tl.abs(maximum) < float("inf")) & (total > 0) & (total < float("inf")) & (invalid == 0)
    winners = tl.load(records + 2, rank < WORLD, other=-float("inf"))
    winning_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(records + 3, rank < WORLD, other=0.0)
    token = tl.sum(tl.where(rank == winning_rank, ids, 0.0), 0).to(tl.int64)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    token_id = tl.load(VocabularyOffset) + col
    prob_row = tl.load(SampleIndices + distribution) if HAS_INDICES else (row * WIDTH + position)
    destination = Probabilities + prob_row * LOCAL + col
    final_prob = (token_id == 0).to(tl.float32)
    if valid:
        slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
        if tl.load(Params + slot * 6) > 0:
            score = tl.load(destination, col < LOCAL, other=-float("inf"))
            final_prob = tl.exp(score - maximum) / total
        else:
            final_prob = (token_id == token).to(tl.float32)
    tl.store(destination, final_prob, col < LOCAL)
    if HAS_MASSES:
        masked_prob = tl.where(col < LOCAL, final_prob, 0.0)
        bad_prob = (
            tl.sum(
                ((masked_prob < 0) | (masked_prob != masked_prob) | (masked_prob == float("inf"))).to(tl.int32), 0
            )
            != 0
        )
        tl.store(
            TileMass + (row * WIDTH + position) * BLOCKS + tile,
            tl.where(bad_prob, float("nan"), tl.sum(masked_prob, 0)),
        )
    if tile == 0:
        tl.store(Valid + row * WIDTH + position, valid)
        if SAMPLE:
            tl.store(Tokens + row * WIDTH + position, tl.where(valid, token, 0))
        if HAS_CONFIDENCE:
            masses2 = tl.load(records + 5, rank < WORLD, other=0.0)
            total2 = tl.sum(masses2 * scale * scale, 0)
            denom = tl.where(total > 0.0, total * total, 1.0)
            conf = tl.minimum(tl.maximum(total2 / denom, 0.0), 1.0)
            tl.store(Confidence + row * WIDTH + position, tl.where(valid, conf, 0.0))


@triton.jit
def _commit_proposal_step_meta(
    Gathered,
    StepMeta,
    Valid,
    Tokens,
    Confidence,
    Limits,
    Gate,
    WIDTH: tl.constexpr,
    STEP: tl.constexpr,
    WORLD: tl.constexpr,
    BATCH: tl.constexpr,
    RANK_PAD: tl.constexpr,
    HAS_LIMITS: tl.constexpr = False,
    HAS_CONFIDENCE: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
    WORDS: tl.constexpr = _WORDS,
):
    """Commit scalar proposal step token/valid/confidence and stash (max, total, token, valid).

    Grid ``(BATCH, 1, 1)`` with ``num_warps=1`` immediately publishes ``Tokens[:, STEP]``
    for the next Markov step without blocking on full-vocabulary probability writes.
    """
    if HAS_GATE:
        if tl.load(Gate) == 0:
            return
    row = tl.program_id(0)
    meta_base = StepMeta + (STEP * BATCH + row) * 4
    if HAS_LIMITS:
        limit = tl.load(Limits + row)
        if STEP >= limit - 1:
            tl.store(Valid + row * WIDTH + STEP, False)
            tl.store(Tokens + row * WIDTH + STEP, 0)
            if HAS_CONFIDENCE:
                tl.store(Confidence + row * WIDTH + STEP, 0.0)
            tl.store(meta_base, -float("inf"))
            tl.store(meta_base + 1, 0.0)
            tl.store(meta_base + 2, 0.0)
            tl.store(meta_base + 3, 0.0)
            return
    rank = tl.arange(0, RANK_PAD)
    records = Gathered + (row * WORLD + rank) * WORDS
    maxima = tl.load(records, rank < WORLD, other=-float("inf"))
    masses = tl.load(records + 1, rank < WORLD, other=0.0)
    maximum = tl.max(maxima, 0)
    origin = tl.where(tl.abs(maximum) < float("inf"), maximum, 0.0)
    scale = tl.exp(maxima - origin)
    total = tl.sum(masses * scale, 0)
    invalid = tl.sum(tl.load(records + 4, rank < WORLD, other=0.0), 0)
    valid = (tl.abs(maximum) < float("inf")) & (total > 0) & (total < float("inf")) & (invalid == 0)
    winners = tl.load(records + 2, rank < WORLD, other=-float("inf"))
    winning_rank = tl.argmax(winners, 0, tie_break_left=True)
    ids = tl.load(records + 3, rank < WORLD, other=0.0)
    token_f = tl.sum(tl.where(rank == winning_rank, ids, 0.0), 0)
    token = token_f.to(tl.int64)
    tl.store(Valid + row * WIDTH + STEP, valid)
    tl.store(Tokens + row * WIDTH + STEP, tl.where(valid, token, 0))
    if HAS_CONFIDENCE:
        masses2 = tl.load(records + 5, rank < WORLD, other=0.0)
        total2 = tl.sum(masses2 * scale * scale, 0)
        denom = tl.where(total > 0.0, total * total, 1.0)
        conf = tl.minimum(tl.maximum(total2 / denom, 0.0), 1.0)
        tl.store(Confidence + row * WIDTH + STEP, tl.where(valid, conf, 0.0))
    tl.store(meta_base, maximum)
    tl.store(meta_base + 1, total)
    tl.store(meta_base + 2, token_f)
    tl.store(meta_base + 3, valid.to(tl.float32))


@triton.jit
def _finish_distribution_batched(
    VocabularyOffset,
    Probabilities,
    StepMeta,
    TileMass,
    Limits,
    Slots,
    Params,
    StepGates,
    LOCAL: tl.constexpr,
    WIDTH: tl.constexpr,
    ACTIVE_STEPS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BATCH: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
    HAS_MASSES: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_GATE: tl.constexpr = False,
):
    """Normalize all deferred Markov proposal steps in one batched grid ``(BLOCKS, BATCH * ACTIVE_STEPS)``."""
    tile, dist = tl.program_id(0), tl.program_id(1)
    row = dist // ACTIVE_STEPS
    step = dist % ACTIVE_STEPS
    if HAS_GATE:
        if tl.load(StepGates + step * 4) == 0:
            return
    if HAS_LIMITS:
        limit = tl.load(Limits + row)
        if step >= limit - 1:
            if HAS_MASSES:
                tl.store(TileMass + (row * WIDTH + step) * BLOCKS + tile, 0.0)
            return
    meta_base = StepMeta + (step * BATCH + row) * 4
    maximum = tl.load(meta_base)
    total = tl.load(meta_base + 1)
    token = tl.load(meta_base + 2).to(tl.int64)
    valid = tl.load(meta_base + 3) != 0.0
    col = tile * BLOCK + tl.arange(0, BLOCK)
    token_id = tl.load(VocabularyOffset) + col
    destination = Probabilities + (row * WIDTH + step) * LOCAL + col
    final_prob = (token_id == 0).to(tl.float32)
    if valid:
        slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
        if tl.load(Params + slot * 6) > 0:
            score = tl.load(destination, col < LOCAL, other=-float("inf"))
            final_prob = tl.exp(score - maximum) / total
        else:
            final_prob = (token_id == token).to(tl.float32)
    tl.store(destination, final_prob, col < LOCAL)
    if HAS_MASSES:
        masked_prob = tl.where(col < LOCAL, final_prob, 0.0)
        bad_prob = (
            tl.sum(
                ((masked_prob < 0) | (masked_prob != masked_prob) | (masked_prob == float("inf"))).to(tl.int32), 0
            )
            != 0
        )
        tl.store(
            TileMass + (row * WIDTH + step) * BLOCKS + tile,
            tl.where(bad_prob, float("nan"), tl.sum(masked_prob, 0)),
        )


@triton.jit
def _distribution_masses(
    P, Q, Partials, Limits, LOCAL: tl.constexpr, WIDTH: tl.constexpr,
    BLOCKS: tl.constexpr, BLOCK: tl.constexpr, HAS_LIMITS: tl.constexpr = False,
    PROBABILISTIC_DRAFTS: tl.constexpr = -1,
    PARTIAL_SLOTS: tl.constexpr = 3,
):
    tile, distribution = tl.program_id(0), tl.program_id(1)
    row, step = distribution // WIDTH, distribution % WIDTH
    col = tile * BLOCK + tl.arange(0, BLOCK)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    step_active = (step < limit) if HAS_LIMITS else True
    p = tl.load(P + distribution * LOCAL + col, (col < LOCAL) & step_active, other=0.0)
    q = tl.full((BLOCK,), 0.0, tl.float32)
    prob_d: tl.constexpr = (WIDTH - 1) if PROBABILISTIC_DRAFTS < 0 else PROBABILISTIC_DRAFTS
    if prob_d > 0:
        draft_active = (step < prob_d) & ((step < limit - 1) if HAS_LIMITS else True)
        if draft_active:
            q = tl.load(Q + (row * prob_d + step) * LOCAL + col, col < LOCAL, other=0.0)
    invalid = (
        tl.sum(((p < 0) | (q < 0) | (p != p) | (q != q) | (p == float("inf")) | (q == float("inf"))).to(tl.int32), 0)
        != 0
    )
    base = Partials + distribution * PARTIAL_SLOTS * BLOCKS + tile
    tl.store(base, tl.where(invalid, float("nan"), tl.sum(p, 0)))
    tl.store(base + BLOCKS, tl.where(invalid, float("nan"), tl.sum(q, 0)))


@triton.jit
def _selected_records(
    VocabularyOffset,
    P,
    Q,
    Drafts,
    Partials,
    PMass,
    QMass,
    Summary,
    Limits,
    SampleIndices,
    SampleLimits,
    LOCAL: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    WORDS: tl.constexpr,
    PRECOMPUTED_MASSES: tl.constexpr = False,
    HAS_LIMITS: tl.constexpr = False,
    HAS_INDICES: tl.constexpr = False,
    PROBABILISTIC_DRAFTS: tl.constexpr = -1,
    VOCAB: tl.constexpr = 0,
    PARTIAL_SLOTS: tl.constexpr = 3,
):
    row = tl.program_id(0)
    word = tl.arange(0, WORDS)
    tl.store(Summary + row * WORDS + word, 0.0)
    tile = tl.arange(0, PAD)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    sample_limit = tl.load(SampleLimits + row) if HAS_INDICES else limit
    prob_d: tl.constexpr = (WIDTH - 1) if PROBABILISTIC_DRAFTS < 0 else PROBABILISTIC_DRAFTS
    for step in tl.static_range(WIDTH):
        if ((not HAS_LIMITS) or (step < limit)) and ((not HAS_INDICES) or (step < sample_limit)):
            if PRECOMPUTED_MASSES:
                pmass = tl.sum(tl.load(PMass + (row * WIDTH + step) * BLOCKS + tile, tile < BLOCKS, other=0.0), 0)
            else:
                base = Partials + (row * WIDTH + step) * PARTIAL_SLOTS * BLOCKS + tile
                pmass = tl.sum(tl.load(base, tile < BLOCKS, other=0.0), 0)
            tl.store(Summary + row * WORDS + 2 * (WORDS // 4) + step, pmass)
            if step < WIDTH - 1:
                if ((not HAS_LIMITS) or (step < limit - 1)) and ((not HAS_INDICES) or (step < sample_limit - 1)):
                    global_token = tl.load(Drafts + row * (WIDTH - 1) + step)
                    local_token = global_token - tl.load(VocabularyOffset)
                    present = (local_token >= 0) & (local_token < LOCAL)
                    if VOCAB > 0:
                        present = present & (global_token < VOCAB)
                    p_row = tl.load(SampleIndices + row * WIDTH + step) if HAS_INDICES else (row * WIDTH + step)
                    p = tl.load(P + p_row * LOCAL + local_token, present, other=0.0)
                    if step < prob_d:
                        if PRECOMPUTED_MASSES:
                            qmass = tl.sum(
                                tl.load(QMass + (row * prob_d + step) * BLOCKS + tile, tile < BLOCKS, other=0.0), 0
                            )
                        else:
                            base = Partials + (row * WIDTH + step) * PARTIAL_SLOTS * BLOCKS + tile
                            qmass = tl.sum(tl.load(base + BLOCKS, tile < BLOCKS, other=0.0), 0)
                        q = tl.load(Q + (row * prob_d + step) * LOCAL + local_token, present, other=0.0)
                    else:
                        # Point-mass suffix tail: Q(v) = 1_{v == draft_id}, so exactly the unique
                        # shard owning global_token in [0, VOCAB) contributes q = 1 and qmass = 1;
                        # out-of-range draft IDs contribute 0 on every rank and fail closed in _complete_block.
                        q = present.to(tl.float32)
                        qmass = present.to(tl.float32)
                    tl.store(Summary + row * WORDS + 3 * (WORDS // 4) + step, qmass)
                    tl.store(Summary + row * WORDS + step, p)
                    tl.store(Summary + row * WORDS + WORDS // 4 + step, q)


@triton.jit
def _correction_tiles(
    VocabularyOffset,
    P,
    Q,
    Selected,
    Partials,
    Limits,
    Seeds,
    RngGeneration,
    RngOffset,
    Slots,
    Generations,
    SampleIndices,
    SampleLimits,
    Drafts=None,
    CAPACITY: tl.constexpr = 1,
    LOCAL: tl.constexpr = 1,
    VOCAB: tl.constexpr = 1,
    WIDTH: tl.constexpr = 1,
    POS_PAD: tl.constexpr = 1,
    WORLD: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    BLOCKS: tl.constexpr = 1,
    BLOCK: tl.constexpr = 1,
    HAS_LIMITS: tl.constexpr = False,
    WORDS: tl.constexpr = 32,
    HAS_INDICES: tl.constexpr = False,
    PROBABILISTIC_DRAFTS: tl.constexpr = -1,
    PARTIAL_SLOTS: tl.constexpr = 3,
):
    tile, row = tl.program_id(0), tl.program_id(1)
    first_position = tl.program_id(2) * POS_PAD
    position = first_position + tl.arange(0, POS_PAD)
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    if HAS_LIMITS:
        if first_position >= limit:
            base = Partials + (row * WIDTH + position) * PARTIAL_SLOTS * BLOCKS + tile
            tl.store(base, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            tl.store(base + BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
            tl.store(base + 2 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            if PARTIAL_SLOTS >= 5:
                tl.store(base + 3 * BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
                tl.store(base + 4 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            return
    rank = tl.arange(0, RANK_PAD)
    selected = Selected + (row * WORLD + rank) * WORDS
    log_prefix = tl.full((), 0.0, tl.float32)
    prefix = tl.full((POS_PAD,), 0.0, tl.float32)
    for step in tl.static_range(WIDTH):
        if (step >= first_position) & (step < first_position + POS_PAD):
            prefix = tl.where(position == step, tl.exp(log_prefix), prefix)
        if step < WIDTH - 1:
            if step < first_position + POS_PAD - 1:
                p_chosen = tl.sum(tl.load(selected + step, rank < WORLD, other=0.0), 0)
                q_chosen = tl.sum(tl.load(selected + WORDS // 4 + step, rank < WORLD, other=0.0), 0)
                log_prefix = tl.minimum(log_prefix + tl.log(p_chosen) - tl.log(q_chosen), 0.0)
    active_pos = (position < limit) if HAS_LIMITS else (position < WIDTH)
    # When an earlier draft already collapsed prefix to exact 0.0 across every active
    # position in this block (only possible when first_position > 0; NaN != 0.0 stays
    # on the full path), _complete_block can never accept >= first_position.
    if first_position > 0:
        any_prefix_nonzero = tl.sum((active_pos & (position < WIDTH) & (prefix != 0.0)).to(tl.int32), 0) != 0
        if not any_prefix_nonzero:
            base = Partials + (row * WIDTH + position) * PARTIAL_SLOTS * BLOCKS + tile
            tl.store(base, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            tl.store(base + BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
            tl.store(base + 2 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            if PARTIAL_SLOTS >= 5:
                tl.store(base + 3 * BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
                tl.store(base + 4 * BLOCKS, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
            return
    local = tile * BLOCK + tl.arange(0, BLOCK)
    vocab_offset = tl.load(VocabularyOffset)
    token = vocab_offset + local
    inside = active_pos[:, None] & (position[:, None] < WIDTH) & (local[None, :] < LOCAL) & (token[None, :] < VOCAB)
    if HAS_INDICES:
        sample_limit = tl.load(SampleLimits + row)
        p_pos = active_pos & (position < sample_limit) & (position < WIDTH)
        p_row = tl.load(SampleIndices + row * WIDTH + position, p_pos, other=0)
        p = tl.load(
            P + p_row[:, None] * LOCAL + local[None, :],
            inside & (position[:, None] < sample_limit),
            other=0.0,
            eviction_policy="evict_first",
        )
        q_mask = inside & (position[:, None] < limit - 1) & (position[:, None] < sample_limit - 1) & (position[:, None] < WIDTH - 1)
    else:
        p = tl.load(
            P + (row * WIDTH + position[:, None]) * LOCAL + local[None, :],
            inside,
            other=0.0,
            eviction_policy="evict_first",
        )
        q_mask = inside & (position[:, None] < limit - 1) & (position[:, None] < WIDTH - 1)
    prob_d: tl.constexpr = (WIDTH - 1) if PROBABILISTIC_DRAFTS < 0 else PROBABILISTIC_DRAFTS
    if prob_d == WIDTH - 1:
        q = tl.load(
            Q + (row * (WIDTH - 1) + position[:, None]) * LOCAL + local[None, :],
            q_mask,
            other=0.0,
            eviction_policy="evict_first",
        )
    else:
        if prob_d > 0:
            prob_pos = position < prob_d
            safe_q_pos = tl.where(prob_pos, position, 0)
            q_prob = tl.load(
                Q + (row * prob_d + safe_q_pos[:, None]) * LOCAL + local[None, :],
                q_mask & prob_pos[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
        else:
            q_prob = tl.full((POS_PAD, BLOCK), 0.0, tl.float32)
        point_pos = (position >= prob_d) & (position < WIDTH - 1)
        safe_d_pos = tl.where(point_pos, position, 0)
        draft_id = tl.load(Drafts + row * (WIDTH - 1) + safe_d_pos, point_pos, other=-1)
        q_point = (q_mask & point_pos[:, None] & (token[None, :] == draft_id[:, None])).to(tl.float32)
        q = tl.where(point_pos[:, None], q_point, q_prob)
    correction = tl.where(position[:, None] < limit - 1, tl.maximum(prefix[:, None] * p - q, 0.0), p)
    base = Partials + (row * WIDTH + position) * PARTIAL_SLOTS * BLOCKS + tile
    zero_id = tl.full((POS_PAD,), 0.0, tl.float32) + (vocab_offset + tile * BLOCK).to(tl.float32)
    # Zero-work tile fast path: if every inside element has correction == 0 and p == 0
    # (NaN != 0.0 stays on the full path), skip all Philox RNG + log1p + log + reductions.
    has_work = tl.sum(tl.sum((inside & ((correction != 0.0) | (p != 0.0))).to(tl.int32), axis=1), axis=0) != 0
    if not has_work:
        tl.store(base, tl.full((POS_PAD,), 0.0, tl.float32), position < WIDTH)
        tl.store(base + BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
        tl.store(base + 2 * BLOCKS, zero_id, position < WIDTH)
        if PARTIAL_SLOTS >= 5:
            tl.store(base + 3 * BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
            tl.store(base + 4 * BLOCKS, zero_id, position < WIDTH)
        return
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    seed = tl.load(Seeds + slot).to(tl.int64) ^ _TARGET_DOMAIN
    offset = tl.where(tl.load(RngGeneration + slot) == tl.load(Generations + row), tl.load(RngOffset + slot), 0)
    noise = _token_noise(seed, offset + position[:, None], token[None, :])
    score = tl.log(correction) + noise
    score = tl.where(inside & (correction > 0) & (score == score), score, -float("inf"))
    score_max, selected_local = tl.max(score, 1, return_indices=True, return_indices_tie_break_left=True)
    tl.store(base, tl.sum(correction, 1), position < WIDTH)
    tl.store(base + BLOCKS, score_max, position < WIDTH)
    tl.store(
        base + 2 * BLOCKS, (vocab_offset + tile * BLOCK + selected_local).to(tl.float32), position < WIDTH
    )
    if PARTIAL_SLOTS >= 5:
        # _complete_block only reads target_max/target_token when has_residual is False
        # across all tiles of all ranks; skip tl.log(p) + 2nd tl.max whenever every active
        # position in this tile already has positive residual score_max > -inf.
        need_target = tl.sum((active_pos & (position < WIDTH) & (score_max == -float("inf"))).to(tl.int32), 0) != 0
        if need_target:
            target_score = tl.log(p) + noise
            target_score = tl.where(
                inside & (p > 0) & (p < float("inf")) & (target_score == target_score),
                target_score,
                -float("inf"),
            )
            target_max, target_local = tl.max(
                target_score, 1, return_indices=True, return_indices_tie_break_left=True
            )
            tl.store(base + 3 * BLOCKS, target_max, position < WIDTH)
            tl.store(
                base + 4 * BLOCKS, (vocab_offset + tile * BLOCK + target_local).to(tl.float32), position < WIDTH
            )
        else:
            tl.store(base + 3 * BLOCKS, tl.full((POS_PAD,), -float("inf"), tl.float32), position < WIDTH)
            tl.store(base + 4 * BLOCKS, zero_id, position < WIDTH)


@triton.jit
def _correction_records(
    Partials,
    Summary,
    BLOCKS: tl.constexpr,
    PAD: tl.constexpr,
    WORDS: tl.constexpr,
    PARTIAL_SLOTS: tl.constexpr = 3,
):
    distribution = tl.program_id(0)
    tile = tl.arange(0, PAD)
    base = Partials + distribution * PARTIAL_SLOTS * BLOCKS + tile
    masses = tl.load(base, tile < BLOCKS, other=0.0)
    scores = tl.load(base + BLOCKS, tile < BLOCKS, other=-float("inf"))
    ids = tl.load(base + 2 * BLOCKS, tile < BLOCKS, other=0.0)
    score_max, winner = tl.max(scores, 0, return_indices=True, return_indices_tie_break_left=True)
    token = tl.sum(tl.where(tile == winner, ids, 0.0), 0)
    word = tl.arange(0, WORDS)
    if PARTIAL_SLOTS >= 5:
        target_scores = tl.load(base + 3 * BLOCKS, tile < BLOCKS, other=-float("inf"))
        target_ids = tl.load(base + 4 * BLOCKS, tile < BLOCKS, other=0.0)
        target_max, target_winner = tl.max(
            target_scores, 0, return_indices=True, return_indices_tie_break_left=True
        )
        target_token = tl.sum(tl.where(tile == target_winner, target_ids, 0.0), 0)
        has_target = (target_max > -float("inf")).to(tl.float32)
        record = tl.where(
            word == 0,
            tl.sum(masses, 0),
            tl.where(
                word == 1,
                score_max,
                tl.where(
                    word == 2,
                    token,
                    tl.where(
                        word == 3,
                        target_max,
                        tl.where(word == 4, target_token, tl.where(word == 5, has_target, 0.0)),
                    ),
                ),
            ),
        )
    else:
        record = tl.where(
            word == 0, tl.sum(masses, 0), tl.where(word == 1, score_max, tl.where(word == 2, token, 0.0))
        )
    tl.store(Summary + distribution * WORDS + word, record)


@triton.jit
def _complete_block(
    Selected,
    Residual,
    Drafts,
    DraftValid,
    TargetValid,
    Limits,
    Slots,
    Generations,
    LiveRows,
    Generation,
    Status,
    Seeds,
    RngGeneration,
    RngOffset,
    Tokens,
    Count,
    Accepted,
    Offered,
    Valid,
    Increment,
    Survival,
    ErrorDetail=None,
    WIDTH: tl.constexpr = 1,
    WORLD: tl.constexpr = 1,
    RANK_PAD: tl.constexpr = 1,
    CAPACITY: tl.constexpr = 1,
    BATCH: tl.constexpr = 1,
    VOCAB: tl.constexpr = 1,
    RUNNING: tl.constexpr = 1,
    RESERVATION: tl.constexpr = 1,
    HAS_LIMITS: tl.constexpr = False,
    WORDS: tl.constexpr = 32,
    SURVIVAL: tl.constexpr = 1,
    POSITIONS: tl.constexpr = 1,
    HAS_ERROR_DETAIL: tl.constexpr = False,
):
    row = tl.program_id(0)
    rank = tl.arange(0, RANK_PAD)
    records = Selected + (row * WORLD + rank) * WORDS
    limit = tl.load(Limits + row) if HAS_LIMITS else WIDTH
    live_ok = (
        (limit >= 1)
        & (limit <= WIDTH)
        & _row_live(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
    )
    valid = live_ok
    if HAS_ERROR_DETAIL:
        detail = tl.full((), 0, tl.int32)
        detail = tl.where(live_ok, detail, detail | _DIST_ERR_LIVENESS)
    slot = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    seed = tl.load(Seeds + slot).to(tl.int64) ^ _TARGET_DOMAIN
    offset = tl.where(tl.load(RngGeneration + slot) == tl.load(Generations + row), tl.load(RngOffset + slot), 0)
    log_prefix = tl.full((), 0.0, tl.float32)
    accepted = tl.full((), 0, tl.int32)
    step_ids = tl.arange(0, POSITIONS)
    probs = tl.full((POSITIONS,), 0.0, tl.float32)
    survivals = tl.full((POSITIONS,), -1.0, tl.float32)
    for step in tl.static_range(WIDTH):
        if step < limit:
            mass = tl.sum(tl.load(records + 2 * (WORDS // 4) + step, rank < WORLD, other=0.0), 0)
            target_ok = tl.load(TargetValid + row * WIDTH + step)
            mass_ok = tl.abs(mass - 1) <= 1e-4
            valid &= mass_ok & target_ok
            if HAS_ERROR_DETAIL:
                detail = tl.where(target_ok, detail, detail | _DIST_ERR_TARGET_INVALID)
                detail = tl.where(mass_ok, detail, detail | _DIST_ERR_TARGET_MASS)
            if step < WIDTH - 1:
                if step < limit - 1:
                    qmass = tl.sum(tl.load(records + 3 * (WORDS // 4) + step, rank < WORLD, other=0.0), 0)
                    token = tl.load(Drafts + row * (WIDTH - 1) + step)
                    q = tl.sum(tl.load(records + WORDS // 4 + step, rank < WORLD, other=0.0), 0)
                    p = tl.sum(tl.load(records + step, rank < WORLD, other=0.0), 0)
                    draft_ok = tl.load(DraftValid + row * (WIDTH - 1) + step)
                    qmass_ok = tl.abs(qmass - 1) <= 1e-4
                    q_ok = q > 0
                    token_ok = (token >= 0) & (token < VOCAB)
                    valid &= qmass_ok & q_ok & token_ok & draft_ok
                    if HAS_ERROR_DETAIL:
                        detail = tl.where(draft_ok, detail, detail | _DIST_ERR_DRAFT_INVALID)
                        detail = tl.where(qmass_ok, detail, detail | _DIST_ERR_DRAFT_MASS)
                        detail = tl.where(q_ok, detail, detail | _DIST_ERR_DRAFT_PROB)
                        detail = tl.where(token_ok, detail, detail | _DIST_ERR_DRAFT_TOKEN)
                    log_prefix = tl.minimum(log_prefix + tl.log(p) - tl.log(q), 0.0)
                    prefix = tl.exp(log_prefix)
                    probability = prefix
                    if step < limit - 2:
                        next_record = Residual + ((row * WIDTH + step + 1) * WORLD + rank) * WORDS
                        mass = tl.sum(tl.load(next_record, rank < WORLD, other=0.0), 0)
                        denominator = mass + 1.0 - prefix
                        probability = tl.where(denominator > 0, mass / denominator, 1.0)
                    counter = (offset + step).to(tl.uint64)
                    bits, _, _, _ = tl.philox(seed, counter.to(tl.uint32), (counter >> 32).to(tl.uint32), 0, 0)
                    draw = (bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10
                    accepted = tl.where(draw <= probability, step + 1, accepted)
                    clamped_prob = tl.where(
                        probability == probability, tl.minimum(tl.maximum(probability, 0.0), 1.0), 0.0
                    )
                    probs = tl.where(step_ids == step, clamped_prob, probs)
    # Block verification accepts prefix >= s + 1 iff at least one independent test
    # k in s..(limit - 1) satisfies draw_k <= h_k, giving conditional survival
    # P(accepted >= s + 1 | drafts) = 1 - prod_{k=s}^{limit - 2} (1 - h_k).
    # Evaluating backward via S_s = S_{s+1} + h_s * (1 - S_{s+1}) preserves FP32
    # monotonicity and avoids catastrophic cancellation near 0.
    suffix = tl.full((), 0.0, tl.float32)
    for back in tl.static_range(WIDTH - 1):
        step = WIDTH - 2 - back
        if step < limit - 1:
            h = tl.sum(tl.where(step_ids == step, probs, 0.0), 0)
            suffix = tl.minimum(suffix + h * (1.0 - suffix), 1.0)
            survivals = tl.where(step_ids == step, suffix, survivals)
    correction = Residual + ((row * WIDTH + accepted) * WORLD + rank) * WORDS
    winners = tl.load(correction + 1, rank < WORLD, other=-float("inf"))
    winner_max, selected_rank = tl.max(winners, 0, return_indices=True, return_indices_tie_break_left=True)
    ids = tl.load(correction + 2, rank < WORLD, other=0.0)
    next_token = tl.sum(tl.where(rank == selected_rank, ids, 0.0), 0).to(tl.int64)
    has_residual = winner_max > -float("inf")
    # Fall back to the target-only Gumbel-Max winner (words 3..5) when FP32 rounding
    # yields zero positive residual mass across all vocabulary shards at a valid step.
    target_present = (rank < WORLD) & (tl.load(correction + 5, rank < WORLD, other=0.0) != 0.0)
    target_winners = tl.where(
        target_present, tl.load(correction + 3, rank < WORLD, other=-float("inf")), -float("inf")
    )
    target_max, target_rank = tl.max(
        target_winners, 0, return_indices=True, return_indices_tie_break_left=True
    )
    target_ids = tl.load(correction + 4, rank < WORLD, other=0.0)
    target_token = tl.sum(tl.where(rank == target_rank, target_ids, 0.0), 0).to(tl.int64)
    next_token = tl.where(has_residual, next_token, target_token)
    winner_ok = has_residual | (target_max > -float("inf"))
    valid &= winner_ok
    if HAS_ERROR_DETAIL:
        detail = tl.where(winner_ok, detail, detail | _DIST_ERR_NO_WINNER)
    draft = tl.load(Drafts + row * (WIDTH - 1) + step_ids, step_ids < WIDTH - 1, other=-1)
    output = tl.where(step_ids < accepted, draft, next_token)
    tl.store(Tokens + row * WIDTH + step_ids, tl.where(valid & (step_ids <= accepted), output, -1), step_ids < WIDTH)
    tl.store(Survival + row * SURVIVAL + step_ids, tl.where(valid, survivals, -1.0), step_ids < SURVIVAL)
    tl.store(Valid + row, valid)
    if HAS_ERROR_DETAIL:
        tl.store(ErrorDetail + row, tl.where(valid, 0, detail))
    tl.store(Offered + row, tl.minimum(tl.maximum(limit - 1, 0), WIDTH - 1))
    tl.store(Accepted + row, tl.where(valid, accepted, 0))
    tl.store(Count + row, tl.where(valid, accepted + 1, 0))
    tl.store(Increment + row, tl.where(valid, RESERVATION, 0))


class PreparedVocabularySoftmax:
    """Full-softmax or greedy target distributions, retaining only local FP32 p.

    Top-k, top-p and min-p filters must be disabled in the declared serving
    policy. Unexpected device filter state invalidates the row. Penalties,
    temperature and grammar use global token IDs and the committed histogram.
    Optional packed grammar masks `[batch, width, words]` unconditionally
    mask each submission row and verification position (replacing the 2-D
    per-slot `sampling_grammar_mask` across all positions), including the
    position preceding the bonus token.
    """

    def __init__(
        self,
        logits,
        probabilities,
        valid,
        requests,
        slots,
        generations,
        live_rows,
        candidates,
        *,
        start,
        runtime,
        session,
        coordinator,
        name,
        workspace=None,
        embedding=None,
        head=None,
        pending=None,
        seeds=None,
        offsets=None,
        tokens=None,
        tile_masses=None,
        token_limits=None,
        confidence=None,
        sample_indices=None,
        sample_limits=None,
        active_steps=None,
        packed_grammar_mask=None,
    ):
        sample = tokens is not None
        has_indices = sample_indices is not None
        if has_indices:
            if sample:
                raise ValueError("indexed compact vocabulary logits apply only to target softmax")
            if token_limits is None or sample_limits is None:
                raise ValueError("indexed compact vocabulary logits require token_limits and sample_limits")
            if (
                logits.ndim != 2
                or logits.dtype not in (torch.bfloat16, torch.float32)
                or logits.stride(-1) != 1
                or valid.ndim != 2
            ):
                raise ValueError("indexed vocabulary logits require 2D BF16/FP32 [tokens,local vocabulary] and 2D valid")
            b, w = valid.shape
            local = logits.shape[1]
            prob_shape = tuple(logits.shape)
        else:
            if logits.ndim != 3 or logits.dtype not in (torch.bfloat16, torch.float32) or logits.stride(-1) != 1:
                raise ValueError("vocabulary logits require BF16/FP32 [batch,width,local vocabulary]")
            b, w, local = logits.shape
            prob_shape = (b, w, local)
        _geometry(b, w + 1 if sample else w)
        world = 1 if runtime is None else runtime.world_size
        if (
            type(start) is not int
            or start < 0
            or start % local
            or start + local > local * world
            or not (local * (world - 1) < requests.vocab_size <= local * world)
            or requests.vocab_size > 2**24
        ):
            raise ValueError("vocabulary shards require equal contiguous partitions covering exactly the vocabulary")
        device = logits.device
        _metadata(requests, slots, generations, live_rows, b, device)
        _tensor(probabilities, prob_shape, torch.float32, device, "local probabilities")
        _tensor(valid, (b, w), torch.bool, device, "distribution validity")
        _tensor(candidates, (b, w if sample else w - 1), torch.int64, device, "candidate prefix IDs")
        self.packed_grammar_mask = packed_grammar_mask
        if packed_grammar_mask is not None:
            if sample:
                raise ValueError("packed grammar masks apply only to the target distribution")
            if packed_grammar_mask.ndim != 3 or packed_grammar_mask.shape[1] < w:
                raise ValueError("packed grammar mask must cover every verification position")
            _tensor(
                packed_grammar_mask,
                (b, packed_grammar_mask.shape[1], triton.cdiv(requests.vocab_size, 32)),
                torch.int32,
                device,
                "packed grammar mask",
            )
        if has_indices:
            _tensor(sample_indices, (b * w,), torch.int64, device, "sample indices")
            _tensor(sample_limits, (b,), torch.int32, device, "sample limits")
        if active_steps is not None:
            if not sample or type(active_steps) is not int or not 0 <= active_steps <= w:
                raise ValueError("active_steps must be an integer within 0..=width for proposal sampling")
        self.active_steps = w if (not sample or active_steps is None) else active_steps
        self.sample_indices, self.sample_limits, self.has_indices = sample_indices, sample_limits, has_indices
        blocks = triton.cdiv(local, 256)
        if tile_masses is not None:
            _tensor(tile_masses, (b, w, blocks), torch.float32, device, "tile probability masses")
        if token_limits is not None:
            _tensor(token_limits, (b,), torch.int32, device, "token limits")
        if confidence is not None:
            _tensor(confidence, (b, w), torch.float32, device, "distribution confidence")
        self.markov = embedding is not None
        fp8 = isinstance(head, RowScaledFP8MarkovWeight)
        values = head.values if fp8 else head
        scale = head.scale if fp8 else None
        if sample:
            _tensor(tokens, (b, w), torch.int64, device, "proposal tokens")
            _tensor(seeds, (b,), torch.int64, device, "proposal seeds")
            _tensor(offsets, (b,), torch.int64, device, "proposal offsets")
            if self.markov:
                if (
                    embedding.dtype != torch.bfloat16
                    or embedding.ndim != 2
                    or embedding.shape[0] != requests.vocab_size
                    or not embedding.is_contiguous()
                    or values.shape != (local, embedding.shape[1])
                    or not values.is_contiguous()
                    or values.dtype != (torch.float8_e4m3fn if fp8 else torch.bfloat16)
                    or embedding.shape[1] % 64
                    or values.device != device
                    or embedding.device != device
                ):
                    raise ValueError(
                        "Markov proposals require replicated BF16 embeddings and a contiguous BF16/E4M3 head shard"
                    )
                _tensor(pending, (b,), torch.int64, device, "pending tokens")
                if fp8:
                    record_numeric_tensor(values)
                    record_numeric_tensor(scale)
        elif self.markov:
            raise ValueError("target softmax cannot attach proposal Markov weights")
        self.logits, self.probabilities, self.valid = logits, probabilities, valid
        self.tile_masses, self.has_masses = tile_masses, tile_masses is not None
        self.limits, self.has_token_limits = token_limits, token_limits is not None
        self.confidence, self.has_confidence = confidence, confidence is not None
        self.state, self.slots, self.generations, self.live_rows = requests, slots, generations, live_rows
        self.candidates, self.start, self.world, self.batch, self.width, self.local = (
            candidates,
            start,
            world,
            b,
            w,
            local,
        )
        # Rank-local vocabulary placement is a binding, so TP peers reuse the
        # same compiled computation while retaining their own global token IDs.
        self.vocabulary_offset = persistent_copy(torch.tensor([start], dtype=torch.int32, device=device))
        self.embedding, self.head, self.scale, self.pending = embedding, values, scale, pending
        self.seeds, self.offsets, self.tokens, self.sample = seeds, offsets, tokens, sample
        self.step_gated = bool(sample and self.has_token_limits and self.width > 1)
        # Enable Tensor-Core Markov scoring for b >= 1 (including C=1 narrow/DCP4 tails),
        # replacing spilling FP32 _transition_bias (127 CTAs) with 253 CTAs of tl.dot.
        self.use_batched_markov = bool(self.markov and sample and b >= 1 and values.shape[1] >= 64)
        self.defer_markov_finish = bool(self.markov and sample and self.active_steps > 1)
        self.score_block = 128 if self.use_batched_markov else 256
        score_blocks = triton.cdiv(local, self.score_block)
        summary_rows = b if sample else b * w
        self.summary_words = _resolve_summary_words(SUMMARY_WORDS, runtime)
        scratch_spec = dict(
            partials=((summary_rows, 6, score_blocks), torch.float32),
            summary=((summary_rows, self.summary_words), torch.float32),
            gathered=((summary_rows, world * self.summary_words), torch.float32),
        )
        if self.defer_markov_finish:
            scratch_spec["step_meta"] = ((self.active_steps, b, 4), torch.float32)
        if self.step_gated:
            scratch_spec["step_gates"] = ((self.width, 4), torch.int32)
        self.scratch = bind_scratch(
            scratch_spec,
            device=device,
            workspace=workspace,
        )
        self._step_gate_views = (
            tuple(self.scratch["step_gates"][i, :1] for i in range(self.active_steps))
            if self.step_gated
            else ()
        )
        self.gather = PreparedAllGather(
            self.scratch["summary"],
            self.scratch["gathered"],
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".statistics",
            has_gate=self.step_gated,
        )
        self.step_gate_kernel = None
        self.steps = None
        self.commit_meta_steps = ()
        self.batched_normalize = None

    def prepare(self):
        from ignition.components.sampling import RUNNING

        b, w, local, s, state = self.batch, self.width, self.local, self.scratch, self.state
        blocks = triton.cdiv(local, 256)
        use_batched_markov = self.use_batched_markov
        score_block = self.score_block
        score_blocks = triton.cdiv(local, score_block)
        rows_per_cta = min(b, 8) if use_batched_markov else 1
        if self.step_gated:
            self.step_gate_kernel = prepare_triton(
                _prepare_proposal_step_gates,
                (
                    self.limits,
                    self.valid,
                    self.tokens,
                    self.confidence,
                    s["step_gates"],
                    self.slots,
                    self.generations,
                    self.live_rows,
                    state.generation,
                    state.status,
                ),
                (1, 1, 1),
                BATCH=b,
                WIDTH=w,
                ACTIVE_STEPS=self.active_steps,
                BATCH_PAD=triton.next_power_of_2(b),
                STEP_PAD=triton.next_power_of_2(w),
                CAPACITY=state.capacity,
                RUNNING=RUNNING,
                HAS_CONFIDENCE=self.has_confidence,
                HAS_LIVENESS=True,
                num_warps=4,
            )
        steps = []
        commit_metas = []
        logit_step_stride = 0 if self.has_indices else self.logits.stride(1)
        for step in range(self.active_steps if self.sample else 1):
            summary_rows = b if self.sample else b * w
            step_gate_arg = self._step_gate_views[step] if self.step_gated else None
            score_prefix_args = (
                self.vocabulary_offset,
                self.logits,
                self.probabilities,
                s["partials"],
                self.embedding,
                self.head,
                self.scale,
                self.pending,
                self.candidates,
                state.histogram,
                self.slots,
                self.generations,
                self.live_rows,
                state.generation,
                state.status,
                state.parameters,
                state.top_k,
                state.grammar_mask,
                state.grammar_enabled,
            )
            stream_args = (self.seeds, self.offsets, self.limits)
            score_stride_args = (
                self.logits.stride(0),
                logit_step_stride,
                state.histogram.stride(0),
                state.grammar_mask.stride(0),
            )
            score_kwargs = dict(
                LOCAL=local,
                VOCAB=state.vocab_size,
                WIDTH=w,
                DRAFTS=self.candidates.shape[1],
                PREFIX=step if self.sample else w - 1,
                BLOCKS=score_blocks,
                CAPACITY=state.capacity,
                BATCH=b,
                RUNNING=RUNNING,
                MARKOV=self.markov,
                RANK=64 if self.head is None else self.head.shape[1],
                FP8=self.scale is not None,
                SAMPLE=self.sample,
                STEP=step,
                BLOCK=score_block,
                HAS_LIMITS=self.has_token_limits,
                HAS_GATE=self.step_gated,
                HAS_CONFIDENCE=self.has_confidence,
                num_warps=4,
                enable_fp_fusion=False,
            )
            if use_batched_markov:
                score = prepare_triton(
                    _score_tiles_markov_batched,
                    (*score_prefix_args, *stream_args, step_gate_arg, *score_stride_args),
                    (score_blocks, triton.cdiv(b, rows_per_cta), 1),
                    ROWS_PER_CTA=rows_per_cta,
                    **score_kwargs,
                )
            else:
                score = prepare_triton(
                    _score_tiles,
                    (*score_prefix_args, self.packed_grammar_mask, *stream_args, self.sample_indices,
                     self.sample_limits, step_gate_arg, *score_stride_args),
                    (score_blocks, summary_rows, 1),
                    HAS_INDICES=self.has_indices,
                    GRAMMAR_WIDTH=0 if self.packed_grammar_mask is None else self.packed_grammar_mask.shape[1],
                    **score_kwargs,
                )
            summary = prepare_triton(
                _softmax_records,
                (s["partials"], s["summary"], step_gate_arg),
                (summary_rows, 1, 1),
                BLOCKS=score_blocks,
                PAD=triton.next_power_of_2(score_blocks),
                HAS_GATE=self.step_gated,
                WORDS=self.summary_words,
                HAS_CONFIDENCE=self.has_confidence,
                num_warps=4,
            )
            normalize = prepare_triton(
                _finish_distribution,
                (
                    self.vocabulary_offset,
                    self.probabilities,
                    s["gathered"],
                    self.valid,
                    self.tokens,
                    self.tile_masses,
                    self.confidence,
                    self.limits,
                    self.slots,
                    self.generations,
                    self.live_rows,
                    state.generation,
                    state.status,
                    state.parameters,
                    self.sample_indices,
                    self.sample_limits,
                    step_gate_arg,
                ),
                (blocks, summary_rows, 1),
                LOCAL=local,
                VOCAB=state.vocab_size,
                WIDTH=w,
                STEP=step,
                WORLD=self.world,
                CAPACITY=state.capacity,
                BATCH=b,
                RUNNING=RUNNING,
                SAMPLE=self.sample,
                BLOCK=256,
                BLOCKS=blocks,
                RANK_PAD=triton.next_power_of_2(self.world),
                HAS_MASSES=self.has_masses,
                HAS_LIMITS=self.has_token_limits,
                HAS_CONFIDENCE=self.has_confidence,
                HAS_INDICES=self.has_indices,
                HAS_GATE=self.step_gated,
                WORDS=self.summary_words,
                num_warps=4,
                enable_fp_fusion=False,
            )
            steps.append((score, summary, normalize))
            if self.defer_markov_finish:
                commit_meta = prepare_triton(
                    _commit_proposal_step_meta,
                    (
                        s["gathered"],
                        s["step_meta"],
                        self.valid,
                        self.tokens,
                        self.confidence,
                        self.limits,
                        step_gate_arg,
                    ),
                    (b, 1, 1),
                    WIDTH=w,
                    STEP=step,
                    WORLD=self.world,
                    BATCH=b,
                    RANK_PAD=triton.next_power_of_2(self.world),
                    HAS_LIMITS=self.has_token_limits,
                    HAS_CONFIDENCE=self.has_confidence,
                    HAS_GATE=self.step_gated,
                    WORDS=self.summary_words,
                    num_warps=1,
                    enable_fp_fusion=False,
                )
                commit_metas.append(commit_meta)
        self.steps = tuple(steps)
        self.commit_meta_steps = tuple(commit_metas)
        if self.defer_markov_finish:
            self.batched_normalize = prepare_triton(
                _finish_distribution_batched,
                (
                    self.vocabulary_offset,
                    self.probabilities,
                    s["step_meta"],
                    self.tile_masses,
                    self.limits,
                    self.slots,
                    state.parameters,
                    s["step_gates"] if self.step_gated else None,
                ),
                (blocks, b * self.active_steps, 1),
                LOCAL=local,
                WIDTH=w,
                ACTIVE_STEPS=self.active_steps,
                CAPACITY=state.capacity,
                BATCH=b,
                BLOCK=256,
                BLOCKS=blocks,
                HAS_MASSES=self.has_masses,
                HAS_LIMITS=self.has_token_limits,
                HAS_GATE=self.step_gated,
                num_warps=4,
                enable_fp_fusion=False,
            )

    def functional(self, *, session):
        if self.steps is None:
            raise RuntimeError("vocabulary distributions require preparation before functional conversion")
        values = dict(self.scratch, logits=self.logits, probabilities=self.probabilities,
            valid=self.valid, candidates=self.candidates, pending=self.pending,
            seeds=self.seeds, offsets=self.offsets, tokens=self.tokens,
            tile_masses=self.tile_masses, limits=self.limits, confidence=self.confidence,
            sample_indices=self.sample_indices, sample_limits=self.sample_limits,
            packed_grammar_mask=self.packed_grammar_mask)
        self.local_layout = {name: (tuple(value.shape), value.dtype) for name, value in values.items()
                             if value is not None}
        names = {id(value): name for name, value in values.items() if value is not None}
        for i, view in enumerate(self._step_gate_views):
            names[id(view)] = f"step_gate_{i}"
        if self.step_gate_kernel is not None:
            op = self.step_gate_kernel
            op.local_slots = tuple((index, names[id(value)]) for index, value in enumerate(op.args)
                                   if id(value) in names)
            op.args = tuple(None if id(value) in names else value for value in op.args)
        for operations in self.steps:
            for operation in operations:
                operation.local_slots = tuple((index, names[id(value)]) for index, value in enumerate(operation.args)
                                              if id(value) in names)
                operation.args = tuple(None if id(value) in names else value for value in operation.args)
        for operation in self.commit_meta_steps:
            operation.local_slots = tuple((index, names[id(value)]) for index, value in enumerate(operation.args)
                                          if id(value) in names)
            operation.args = tuple(None if id(value) in names else value for value in operation.args)
        if self.batched_normalize is not None:
            op = self.batched_normalize
            op.local_slots = tuple((index, names[id(value)]) for index, value in enumerate(op.args)
                                   if id(value) in names)
            op.args = tuple(None if id(value) in names else value for value in op.args)
        self.gather.functional(session=session)
        self.logits = self.probabilities = self.valid = self.candidates = self.pending = None
        self.seeds = self.offsets = self.tokens = self.scratch = self.tile_masses = self.limits = self.confidence = None
        self.sample_indices = self.sample_limits = self.packed_grammar_mask = None
        self._step_gate_views = ()
        return self

    def prepare_proposal_step_gates(self, token_limits, *, valid, tokens, confidence=None):
        """Compute per-step proposal execution gates and clear inactive slots once per round."""
        if not self.step_gated:
            return None
        if self.step_gate_kernel is None:
            raise RuntimeError("vocabulary distributions require preparation")
        if token_limits is None:
            raise ValueError("vocabulary distribution token limits must match the prepared mask contract")
        if self.has_confidence and confidence is None:
            raise ValueError("vocabulary distribution requires caller-owned confidence when prepared with confidence")
        if self.scratch is not None:
            self.step_gate_kernel()
            return self.scratch["step_gates"]
        shape, dtype = self.local_layout["step_gates"]
        step_gates = torch.empty(shape, dtype=dtype, device=token_limits.device)
        local = {
            "limits": token_limits,
            "valid": valid,
            "tokens": tokens,
            "confidence": confidence,
            "step_gates": step_gates,
        }
        op = self.step_gate_kernel
        args = list(op.args)
        for index, name in op.local_slots:
            args[index] = local[name]
        launch_triton(op.kernel, op.compiled, tuple(args), op.grid, **op.options)
        return step_gates

    def run(self, logits, candidates, *, pending=None, seeds=None, offsets=None,
            probabilities=None, valid=None, tokens=None, tile_masses=None, token_limits=None,
            confidence=None, sample_indices=None, sample_limits=None,
            step_gates=None, packed_grammar_mask=None):
        return self._run_steps(self.steps, logits, candidates, pending=pending, seeds=seeds,
            offsets=offsets, probabilities=probabilities, valid=valid, tokens=tokens,
            tile_masses=tile_masses, token_limits=token_limits,
            confidence=confidence,
            sample_indices=sample_indices, sample_limits=sample_limits,
            step_gates=step_gates, start_step=0, packed_grammar_mask=packed_grammar_mask)

    def run_step(self, step, logits, candidates, *, pending=None, seeds=None, offsets=None,
                 probabilities=None, valid=None, tokens=None, tile_masses=None, token_limits=None,
                 confidence=None, sample_indices=None, sample_limits=None,
                 step_gates=None):
        """Draw one prepared position after its recurrent correction becomes available."""
        if not self.sample or not 0 <= step < self.active_steps:
            raise ValueError("a proposal step must select one prepared sampling position")
        return self._run_steps(self.steps[step:step + 1], logits, candidates, pending=pending,
            seeds=seeds, offsets=offsets, probabilities=probabilities, valid=valid, tokens=tokens,
            tile_masses=tile_masses, token_limits=token_limits,
            confidence=confidence,
            sample_indices=sample_indices, sample_limits=sample_limits,
            step_gates=step_gates, start_step=step)

    def _run_steps(self, steps, logits, candidates, *, pending, seeds, offsets, probabilities, valid, tokens,
                   tile_masses=None, token_limits=None, confidence=None,
                   sample_indices=None, sample_limits=None, step_gates=None, start_step=0, packed_grammar_mask=None):
        if (packed_grammar_mask is not None) != ("packed_grammar_mask" in self.local_layout):
            raise ValueError("packed grammar mask must match the prepared target distribution")
        if packed_grammar_mask is not None:
            _tensor(
                packed_grammar_mask,
                self.local_layout["packed_grammar_mask"][0],
                torch.int32,
                logits.device,
                "packed grammar mask",
            )
        if (token_limits is not None) != self.has_token_limits:
            raise ValueError("vocabulary distribution token limits must match the prepared mask contract")
        if self.has_masses and tile_masses is None:
            raise ValueError("vocabulary distribution requires caller-owned tile_masses when prepared with masses")
        if self.has_confidence and confidence is None:
            raise ValueError("vocabulary distribution requires caller-owned confidence when prepared with confidence")
        if (sample_indices is not None) != self.has_indices or (sample_limits is not None) != self.has_indices:
            raise ValueError("vocabulary distribution sample indices must match the prepared compact contract")
        if step_gates is not None and not self.step_gated:
            raise ValueError("proposal step gates require a step-gated proposal distribution")
        skip = {
            "logits", "candidates", "pending", "seeds", "offsets", "limits",
            "tile_masses", "confidence",
            "sample_indices", "sample_limits", "packed_grammar_mask",
        }
        if step_gates is not None:
            skip.add("step_gates")
        local = {name: torch.empty(shape, dtype=dtype, device=logits.device)
                 for name, (shape, dtype) in self.local_layout.items()
                 if name not in skip}
        local.update(logits=logits, candidates=candidates, pending=pending, seeds=seeds, offsets=offsets,
                     limits=token_limits, packed_grammar_mask=packed_grammar_mask,
                     sample_indices=sample_indices, sample_limits=sample_limits)
        for name, value in (("probabilities", probabilities), ("valid", valid), ("tokens", tokens),
                            ("tile_masses", tile_masses), ("confidence", confidence)):
            if value is not None:
                local[name] = value
        if self.step_gate_kernel is not None:
            if step_gates is not None:
                _tensor(
                    step_gates,
                    self.local_layout["step_gates"][0],
                    torch.int32,
                    logits.device,
                    "proposal step gates",
                )
                local["step_gates"] = step_gates
            else:
                op = self.step_gate_kernel
                args = list(op.args)
                for index, name in op.local_slots:
                    args[index] = local[name]
                launch_triton(op.kernel, op.compiled, tuple(args), op.grid, **op.options)
            gates_tensor = local["step_gates"]
            for offset in range(len(steps)):
                idx = start_step + offset
                local[f"step_gate_{idx}"] = gates_tensor[idx, :1]
        use_deferred = (
            self.defer_markov_finish
            and start_step == 0
            and len(steps) == self.active_steps
            and self.batched_normalize is not None
        )
        for offset, (score, summary, normalize) in enumerate(steps):
            step_idx = start_step + offset
            step_gate = local[f"step_gate_{step_idx}"] if self.step_gated else None
            for operation in (score, summary):
                args = list(operation.args)
                for index, name in operation.local_slots:
                    args[index] = local[name]
                launch_triton(operation.kernel, operation.compiled, tuple(args), operation.grid, **operation.options)
            local["gathered"] = self.gather(local["summary"], gate=step_gate)
            post_op = self.commit_meta_steps[step_idx] if use_deferred else normalize
            args = list(post_op.args)
            for index, name in post_op.local_slots:
                args[index] = local[name]
            launch_triton(post_op.kernel, post_op.compiled, tuple(args), post_op.grid, **post_op.options)
        if use_deferred:
            op = self.batched_normalize
            args = list(op.args)
            for index, name in op.local_slots:
                args[index] = local[name]
            launch_triton(op.kernel, op.compiled, tuple(args), op.grid, **op.options)
        return local["probabilities"], local["valid"], local.get("tokens")

    def __call__(self):
        if self.steps is None:
            raise RuntimeError("vocabulary distributions require preparation")
        if self.step_gate_kernel is not None:
            self.step_gate_kernel()
        if self.defer_markov_finish and self.batched_normalize is not None:
            for step_idx, (score, summary, _normalize) in enumerate(self.steps):
                step_gate = self._step_gate_views[step_idx] if self.step_gated else None
                score()
                summary()
                self.gather(self.scratch["summary"], gate=step_gate)
                self.commit_meta_steps[step_idx]()
            self.batched_normalize()
            return self.probabilities
        for step_idx, (score, summary, normalize) in enumerate(self.steps):
            step_gate = self._step_gate_views[step_idx] if self.step_gated else None
            score()
            summary()
            self.gather(self.scratch["summary"], gate=step_gate)
            normalize()
        return self.probabilities


class PreparedVocabularyBlockVerification:
    """Speculative block acceptance with local FP32 proposal and target probabilities.

    For target probabilities p_i and the actual conditional proposals q_i, the
    block recurrence starts with r_0=1 and updates
    r_(i+1)=min(r_i*p_i(x_i)/q_i(x_i),1). Correction i has unnormalized mass
    d_i(x)=max(r_i*p_i(x)-q_i(x),0). The decision after draft i uses
    h_i=sum(d_(i+1))/(sum(d_(i+1))+1-r_(i+1)) when another draft follows,
    and h_i=r_(i+1) otherwise. The last successful decision selects the emitted
    prefix; its correction is sampled from d_i, or from p at the bonus position.
    The last successful decision determines the prefix; stopping at its first failed decision would
    implement a different algorithm. Log-domain recurrence preserves zero
    prefixes without overflow in a later p/q ratio.

    Normalized p and q remain on their vocabulary owner. Selected-token
    probabilities and residual winners cross ranks in fixed-size summaries.
    Each residual summary also carries the per-position target-only Gumbel-Max
    winner (words 3..5) so a valid step whose FP32 residual is identically zero
    across all ranks still draws from the target distribution p rather than
    invalidating the row. Scalar acceptance and token-wise residual draws use
    the request's target seed domain and complete 64-bit offsets; no batch
    coordinate enters RNG. The seeded trace differs from FlashInfer's
    serial-chain CDF sampling.
    """

    def __init__(
        self,
        draft_probs,
        drafts,
        target_probs,
        requests,
        slots,
        generations,
        live_rows,
        *,
        start,
        runtime,
        session,
        coordinator,
        name,
        rng,
        draft_valid,
        target_valid,
        token_limits=None,
        output=None,
        workspace=None,
        draft_tile_masses=None,
        target_tile_masses=None,
        sample_indices=None,
        sample_limits=None,
        probabilistic_drafts=None,
    ):
        has_indices = sample_indices is not None
        if has_indices:
            if target_probs.ndim != 2 or target_valid.ndim != 2:
                raise ValueError("indexed block verification requires 2D [tokens,local] target_probs and 2D target_valid")
            if token_limits is None or sample_limits is None:
                raise ValueError("indexed block verification requires token_limits and sample_limits")
            if draft_tile_masses is None or target_tile_masses is None:
                raise ValueError("indexed block verification requires precomputed tile masses")
            b, w = target_valid.shape
            local = target_probs.shape[1]
            target_prob_shape = tuple(target_probs.shape)
        else:
            b, w, local = target_probs.shape
            target_prob_shape = (b, w, local)
        _geometry(b, w)
        if probabilistic_drafts is None:
            prob_d = w - 1
        else:
            if type(probabilistic_drafts) is not int or not 0 <= probabilistic_drafts <= w - 1:
                raise ValueError(
                    f"probabilistic_drafts ({probabilistic_drafts!r}) must be an integer in [0, {w - 1}]"
                )
            prob_d = probabilistic_drafts
        device = target_probs.device
        world = 1 if runtime is None else runtime.world_size
        if (
            type(start) is not int
            or start < 0
            or start % local
            or start + local > local * world
            or not local * (world - 1) < requests.vocab_size <= local * world
        ):
            raise ValueError("block verification requires equal contiguous vocabulary partitions")
        for value, shape, dtype, label in (
            (draft_probs, (b, prob_d, local), torch.float32, "proposal probabilities"),
            (target_probs, target_prob_shape, torch.float32, "target probabilities"),
            (drafts, (b, w - 1), torch.int64, "draft tokens"),
            (draft_valid, (b, w - 1), torch.bool, "draft validity"),
            (target_valid, (b, w), torch.bool, "target validity"),
            (rng.generation, (requests.capacity,), torch.int64, "RNG generation"),
            (rng.target_offset, (requests.capacity,), torch.int64, "RNG offset"),
        ):
            _tensor(value, shape, dtype, device, label)
        _metadata(requests, slots, generations, live_rows, b, device)
        if token_limits is not None:
            _tensor(token_limits, (b,), torch.int32, device, "token limits")
        if has_indices:
            _tensor(sample_indices, (b * w,), torch.int64, device, "sample indices")
            _tensor(sample_limits, (b,), torch.int32, device, "sample limits")
        self.sample_indices, self.sample_limits, self.has_indices = sample_indices, sample_limits, has_indices
        blocks = triton.cdiv(local, 256)
        if (draft_tile_masses is None) != (target_tile_masses is None):
            raise ValueError("precomputed tile masses require both draft and target tensors")
        if draft_tile_masses is not None:
            _tensor(draft_tile_masses, (b, prob_d, blocks), torch.float32, device, "proposal tile masses")
            _tensor(target_tile_masses, (b, w, blocks), torch.float32, device, "target tile masses")
        self.probabilistic_drafts = prob_d
        self.p, self.q, self.drafts = target_probs, draft_probs, drafts
        self.draft_tile_masses, self.target_tile_masses = draft_tile_masses, target_tile_masses
        self.precomputed_masses = draft_tile_masses is not None
        self.state, self.slots, self.generations, self.live_rows, self.rng = (
            requests,
            slots,
            generations,
            live_rows,
            rng,
        )
        self.draft_valid, self.target_valid, self.limits = draft_valid, target_valid, token_limits
        self.has_token_limits = token_limits is not None
        self.batch, self.width, self.local, self.start, self.world = b, w, local, start, world
        # Rank-local vocabulary placement is a binding, so TP peers reuse the
        # same compiled computation while retaining their own global token IDs.
        self.vocabulary_offset = persistent_copy(torch.tensor([start], dtype=torch.int32, device=device))
        self.output = SpeculativeAcceptance.allocate(b, w, device) if output is None else output
        if getattr(self.output, "error_detail", None) is None:
            self.output.error_detail = torch.zeros((b,), dtype=torch.int32, device=device)
        self.output.validate(b, w, device)
        self.draw_reservation = 4 * ((w + 1 + 3) // 4)
        self.summary_words = _resolve_summary_words(max(SUMMARY_WORDS, 4 * triton.next_power_of_2(w)), runtime)
        self.scratch = bind_scratch(
            dict(
                partials=((b, w, 5, blocks), torch.float32),
                selected_summary=((b, self.summary_words), torch.float32),
                selected=((b, world * self.summary_words), torch.float32),
                residual_summary=((b * w, self.summary_words), torch.float32),
                residual=((b * w, world * self.summary_words), torch.float32),
            ),
            device=device,
            workspace=workspace,
        )
        self.selected_gather = PreparedAllGather(
            self.scratch["selected_summary"],
            self.scratch["selected"],
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".selected",
        )
        self.residual_gather = PreparedAllGather(
            self.scratch["residual_summary"],
            self.scratch["residual"],
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".residual",
        )
        self.kernels = None

    def prepare(self):
        from ignition.components.sampling import RUNNING

        b, w, local, state, s, out = self.batch, self.width, self.local, self.state, self.scratch, self.output
        blocks = triton.cdiv(local, 256)
        prob_d = self.probabilistic_drafts
        # Pass non-empty dummy pointers when prob_d == 0 so Triton never sees a 0-byte null storage
        # (all Q / QMass loads are statically eliminated under PROBABILISTIC_DRAFTS == 0).
        q_arg = self.p if prob_d == 0 else self.q
        q_mass_arg = self.target_tile_masses if (self.precomputed_masses and prob_d == 0) else self.draft_tile_masses
        partials = (
            None
            if self.precomputed_masses
            else prepare_triton(
                _distribution_masses,
                (self.p, q_arg, s["partials"], self.limits),
                (blocks, b * w, 1),
                LOCAL=local,
                WIDTH=w,
                BLOCKS=blocks,
                BLOCK=256,
                HAS_LIMITS=self.limits is not None,
                PROBABILISTIC_DRAFTS=prob_d,
                PARTIAL_SLOTS=5,
                num_warps=4,
            )
        )
        selected = prepare_triton(
            _selected_records,
            (
                self.vocabulary_offset,
                self.p,
                q_arg,
                self.drafts,
                s["partials"],
                self.target_tile_masses,
                q_mass_arg,
                s["selected_summary"],
                self.limits,
                self.sample_indices,
                self.sample_limits,
            ),
            (b, 1, 1),
            LOCAL=local,
            WIDTH=w,
            BLOCKS=blocks,
            PAD=triton.next_power_of_2(blocks),
            WORDS=self.summary_words,
            PRECOMPUTED_MASSES=self.precomputed_masses,
            HAS_LIMITS=self.has_token_limits,
            HAS_INDICES=self.has_indices,
            PROBABILISTIC_DRAFTS=prob_d,
            VOCAB=state.vocab_size,
            PARTIAL_SLOTS=5,
            num_warps=4,
        )
        # Two positions share prefix work while retaining enough independent
        # vocabulary tiles to occupy the GPU for a single request.
        positions = min(w, 2)
        residual = prepare_triton(
            _correction_tiles,
            (
                self.vocabulary_offset,
                self.p,
                q_arg,
                s["selected"],
                s["partials"],
                self.limits,
                state.seed,
                self.rng.generation,
                self.rng.target_offset,
                self.slots,
                self.generations,
                self.sample_indices,
                self.sample_limits,
                self.drafts,
            ),
            (blocks, b, triton.cdiv(w, positions)),
            CAPACITY=state.capacity,
            LOCAL=local,
            VOCAB=state.vocab_size,
            WIDTH=w,
            POS_PAD=positions,
            WORLD=self.world,
            RANK_PAD=triton.next_power_of_2(self.world),
            BLOCKS=blocks,
            BLOCK=256,
            HAS_LIMITS=self.limits is not None,
            WORDS=self.summary_words,
            HAS_INDICES=self.has_indices,
            PROBABILISTIC_DRAFTS=prob_d,
            PARTIAL_SLOTS=5,
            num_warps=4,
            enable_fp_fusion=False,
        )
        summary = prepare_triton(
            _correction_records,
            (s["partials"], s["residual_summary"]),
            (b * w, 1, 1),
            BLOCKS=blocks,
            PAD=triton.next_power_of_2(blocks),
            WORDS=self.summary_words,
            PARTIAL_SLOTS=5,
            num_warps=4,
        )
        finish = prepare_triton(
            _complete_block,
            (
                s["selected"],
                s["residual"],
                self.drafts,
                self.draft_valid,
                self.target_valid,
                self.limits,
                self.slots,
                self.generations,
                self.live_rows,
                state.generation,
                state.status,
                state.seed,
                self.rng.generation,
                self.rng.target_offset,
                out.token_ids,
                out.proposed_count,
                out.accepted_drafts,
                out.offered_drafts,
                out.valid,
                out.rng_increment,
                out.survival,
                out.error_detail,
            ),
            (b, 1, 1),
            WIDTH=w,
            WORLD=self.world,
            RANK_PAD=triton.next_power_of_2(self.world),
            CAPACITY=state.capacity,
            BATCH=b,
            VOCAB=state.vocab_size,
            RUNNING=RUNNING,
            RESERVATION=self.draw_reservation,
            HAS_LIMITS=self.limits is not None,
            WORDS=self.summary_words,
            SURVIVAL=out.survival.shape[1],
            POSITIONS=triton.next_power_of_2(max(w, out.survival.shape[1])),
            HAS_ERROR_DETAIL=True,
            num_warps=4,
            enable_fp_fusion=False,
        )
        self.kernels = partials, selected, residual, summary, finish

    def functional(self, *, session):
        if self.kernels is None:
            raise RuntimeError("vocabulary verification requires preparation before functional conversion")
        values = dict(self.scratch, p=self.p, q=self.q, drafts=self.drafts,
            draft_valid=self.draft_valid, target_valid=self.target_valid)
        if self.has_token_limits:
            values["limits"] = self.limits
        if self.precomputed_masses:
            values["draft_tile_masses"] = self.draft_tile_masses
            values["target_tile_masses"] = self.target_tile_masses
        if self.has_indices:
            values["sample_indices"] = self.sample_indices
            values["sample_limits"] = self.sample_limits
        values.update({"output." + name: getattr(self.output, name) for name in self.output.__dataclass_fields__})
        values["output.error_detail"] = self.output.error_detail
        self.local_layout = {name: (tuple(value.shape), value.dtype) for name, value in values.items()}
        names = {id(value): name for name, value in values.items()}
        for operation in self.kernels:
            if operation is None:
                continue
            operation.local_slots = tuple((index, names[id(value)]) for index, value in enumerate(operation.args)
                                          if id(value) in names)
            operation.args = tuple(None if id(value) in names else value for value in operation.args)
        self.selected_gather.functional(session=session)
        self.residual_gather.functional(session=session)
        self.p = self.q = self.drafts = self.draft_valid = self.target_valid = self.output = self.scratch = self.limits = None
        self.draft_tile_masses = self.target_tile_masses = self.sample_indices = self.sample_limits = None
        return self

    def run(self, draft_probs, drafts, target_probs, draft_valid, target_valid, *, token_limits=None,
            draft_tile_masses=None, target_tile_masses=None, sample_indices=None, sample_limits=None):
        if (token_limits is not None) != self.has_token_limits:
            raise ValueError("vocabulary verification token limits must match the prepared mask contract")
        if (draft_tile_masses is not None) != self.precomputed_masses or (
            target_tile_masses is not None
        ) != self.precomputed_masses:
            raise ValueError("vocabulary verification tile masses must match the prepared contract")
        if (sample_indices is not None) != self.has_indices or (sample_limits is not None) != self.has_indices:
            raise ValueError("vocabulary verification sample indices must match the prepared compact contract")
        if token_limits is not None:
            _tensor(token_limits, (self.batch,), torch.int32, target_probs.device, "token limits")
        out = SpeculativeAcceptance.allocate(self.batch, self.width, target_probs.device)
        out.error_detail = torch.zeros((self.batch,), dtype=torch.int32, device=target_probs.device)
        local = {name: torch.empty(shape, dtype=dtype, device=target_probs.device)
                 for name, (shape, dtype) in self.local_layout.items()
                 if name not in ("p", "q", "drafts", "draft_valid", "target_valid", "limits",
                                 "draft_tile_masses", "target_tile_masses",
                                 "sample_indices", "sample_limits") and not name.startswith("output.")}
        local.update(p=target_probs, q=draft_probs, drafts=drafts,
                     draft_valid=draft_valid, target_valid=target_valid, limits=token_limits,
                     draft_tile_masses=draft_tile_masses, target_tile_masses=target_tile_masses,
                     sample_indices=sample_indices, sample_limits=sample_limits)
        local.update({"output." + name: getattr(out, name) for name in out.__dataclass_fields__})
        local["output.error_detail"] = out.error_detail
        partials, selected, residual, summary, finish = self.kernels
        for operation in (partials, selected, residual, summary, finish):
            if operation is None:
                continue
            if operation is residual:
                local["selected"] = self.selected_gather(local["selected_summary"])
            if operation is finish:
                local["residual"] = self.residual_gather(local["residual_summary"])
            args = list(operation.args)
            for index, name in operation.local_slots:
                args[index] = local[name]
            launch_triton(operation.kernel, operation.compiled, tuple(args), operation.grid, **operation.options)
        return out

    def __call__(self):
        if self.kernels is None:
            raise RuntimeError("vocabulary block verification requires preparation")
        partials, selected, residual, summary, finish = self.kernels
        if partials is not None:
            partials()
        selected()
        self.selected_gather(self.scratch["selected_summary"])
        residual()
        summary()
        self.residual_gather(self.scratch["residual_summary"])
        finish()
        return self.output

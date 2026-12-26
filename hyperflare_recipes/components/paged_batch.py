# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed request metadata for windowed and compressed-history attention."""

from dataclasses import dataclass, field, replace
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from ignition.components.sampling import ERROR, RUNNING
from ignition.components.state import gather_rows, scatter_rows
from ignition.preparation import compilation as _compilation  # noqa: F401 (registers flare::snapshot)
from hyperflare_recipes.components.steering import gather_token_steering_scale
from hyperflare_recipes.components.token_state import PreparedTokenState
from hyperflare_recipes.components.paged_batch_zero_roles import select_zero_initialized_tensors

PAGE_TOKENS = 128
ROTARY_OFFSET = "rotary_offset"

# Paged-batch validation failure base code and high-byte reason bitmask:
# ErrorCode = (detail << 8) | PAGED_BATCH_ERR_BASE.
PAGED_BATCH_ERR_BASE = 32
PAGED_BATCH_ERR_VALIDATION = 1
PAGED_BATCH_ERR_PARTICIPATION = 2

_PAGED_BATCH_ERR_BASE = tl.constexpr(PAGED_BATCH_ERR_BASE)
_PAGED_BATCH_ERR_VALIDATION = tl.constexpr(PAGED_BATCH_ERR_VALIDATION)
_PAGED_BATCH_ERR_PARTICIPATION = tl.constexpr(PAGED_BATCH_ERR_PARTICIPATION)


class EngramMetadata(NamedTuple):
    """Dynamo-traceable packed metadata subset consumed by early Engram table publication."""

    token_ids: torch.Tensor
    query_start_loc: torch.Tensor
    state_rows: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    live_counts: torch.Tensor


def _supports_pdl(device) -> bool:
    """Return True when ``device`` is a live Hopper/Blackwell CUDA GPU (SM90+)."""
    if getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return major >= 9


@triton.jit
def _qsl_binary_search(
    QueryStartLoc,
    t,
    ROWS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    LOG2_R: tl.constexpr,
):
    """Return largest row index lo in [0, ROWS-1] with QueryStartLoc[lo] <= t.

    Matches ``(offsets[:, None] >= ends[None, :]).sum(1).clamp(max=ROWS - 1)``
    bit-for-bit across active, zero-length, and dead-tail tokens.
    """
    lo = (t * 0).to(tl.int32)
    for step in tl.static_range(LOG2_R):
        mid = lo + (BLOCK_R >> (step + 1))
        in_m = mid < ROWS
        q_mid = tl.load(QueryStartLoc + mid, mask=in_m, other=0).to(tl.int32)
        lo = tl.where(in_m & (q_mid <= t), mid, lo)
    return lo


@triton.jit
def _paged_batch_validate_decode_rows_kernel(
    RowSlotIds,
    RowGenerations,
    LiveRows,
    QueryLengths,
    PageTables,
    ReqStateRows,
    Generation,
    ConsumedTokens,
    Status,
    PendingToken,
    MemCap,
    ShardRank,
    RowSlotsOut,
    RowFlagsOut,
    RowOfferedOut,
    PAGE_STRIDE,
    STATE_STRIDE,
    VOCAB_SIZE,
    ROWS: tl.constexpr,
    CAP: tl.constexpr,
    BLOCKS: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    VERIF_WIDTH: tl.constexpr,
    USE_QUERY_LENGTHS: tl.constexpr,
    RUNNING_VAL: tl.constexpr,
    SHARDED_WORLD: tl.constexpr = 1,
    BLOCK_B: tl.constexpr = 256,
    USE_PDL: tl.constexpr = False,
):
    """Per-row decode validation with early skip before bounded page_tables scanning."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0)
    live_n = tl.load(LiveRows).to(tl.int64)
    slot = tl.load(RowSlotIds + row).to(tl.int64)
    in_bounds = (row < live_n) & (slot >= 0) & (slot < CAP)

    out_slot = tl.full((), -1, tl.int32)
    out_flags = tl.full((), 0, tl.int32)
    out_offered = tl.full((), 0, tl.int64)

    if in_bounds:
        row_gen = tl.load(RowGenerations + row).to(tl.int64)
        req_gen = tl.load(Generation + slot).to(tl.int64)
        if row_gen == req_gen:
            out_slot = slot.to(tl.int32)
            status = tl.load(Status + slot).to(tl.int64)
            if status == RUNNING_VAL:
                if USE_QUERY_LENGTHS:
                    length_i64 = tl.load(QueryLengths + row).to(tl.int64)
                else:
                    length_i64 = tl.full((), 1, tl.int64)
                out_offered = tl.maximum(length_i64, 0)
                live_rows_valid = (live_n >= 0) & (live_n <= ROWS)
                pos = tl.load(ConsumedTokens + slot).to(tl.int64)
                end = pos + length_i64
                state = tl.load(ReqStateRows + slot * STATE_STRIDE).to(tl.int64)
                state_cap = tl.load(MemCap).to(tl.int64)
                page_cap = tl.load(MemCap + 1).to(tl.int64)
                pending = tl.load(PendingToken + slot).to(tl.int64)
                scalar_ok = (
                    live_rows_valid
                    & (length_i64 > 0)
                    & (length_i64 <= VERIF_WIDTH)
                    & (pos >= 0)
                    & (end <= BLOCKS * SHARDED_WORLD * PAGE_TOKENS)
                    & (state > 0)
                    & (state < state_cap)
                    & (pending >= 0)
                    & (pending < VOCAB_SIZE)
                )
                if scalar_ok:
                    total_pages = (end + PAGE_TOKENS - 1) // PAGE_TOKENS
                    if SHARDED_WORLD > 1:
                        shard_rank = tl.load(ShardRank).to(tl.int64)
                        needed_blocks = ((total_pages + SHARDED_WORLD - 1 - shard_rank) // SHARDED_WORLD).to(tl.int32)
                    else:
                        needed_blocks = total_pages.to(tl.int32)
                    b_offs = tl.arange(0, BLOCK_B)
                    pages_bad = tl.full((), 0, tl.int32)
                    row_page_base = PageTables + slot * PAGE_STRIDE
                    for blk0 in range(0, needed_blocks, BLOCK_B):
                        col = blk0 + b_offs
                        in_need = col < needed_blocks
                        pg = tl.load(row_page_base + col, mask=in_need, other=0).to(tl.int64)
                        bad_blk = in_need & ((pg < 0) | (pg >= page_cap))
                        pages_bad |= tl.max(bad_blk.to(tl.int32), axis=0)
                    out_flags = tl.where(pages_bad == 0, 3, 1).to(tl.int32)
                else:
                    out_flags = tl.full((), 1, tl.int32)

    tl.store(RowSlotsOut + row, out_slot)
    tl.store(RowFlagsOut + row, out_flags)
    tl.store(RowOfferedOut + row, out_offered)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _paged_batch_validate_decode_slots_kernel(
    RowSlots,
    RowFlags,
    RowOffered,
    ValidationOut,
    PresentSlotsOut,
    TARGET_TOKEN_CAP,
    ROWS: tl.constexpr,
    CAP: tl.constexpr,
    VAL_WIDTH: tl.constexpr,
    BLOCK_C: tl.constexpr = 64,
    ROW_TILE: tl.constexpr = 32,
    USE_PDL: tl.constexpr = False,
):
    """Per-slot decode validation reduction: duplicate detection, capacity check, and bf16 pack."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    s = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    in_c = s < CAP
    s_i32 = s.to(tl.int32)

    total_offered = tl.full((), 0, tl.int64)
    res_cnt = tl.zeros((BLOCK_C,), dtype=tl.int32)
    pres_cnt = tl.zeros((BLOCK_C,), dtype=tl.int32)
    bad_cnt = tl.zeros((BLOCK_C,), dtype=tl.int32)

    r_tile = tl.arange(0, ROW_TILE)
    for r0 in range(0, ROWS, ROW_TILE):
        r = r0 + r_tile
        in_r = r < ROWS
        r_slot = tl.load(RowSlots + r, mask=in_r, other=-1).to(tl.int32)
        r_flags = tl.load(RowFlags + r, mask=in_r, other=0).to(tl.int32)
        r_off = tl.load(RowOffered + r, mask=in_r, other=0).to(tl.int64)
        total_offered += tl.sum(r_off, axis=0)

        r_pres = (r_flags & 1) != 0
        r_invalid = r_pres & ((r_flags & 2) == 0)
        match = in_r[None, :] & (r_slot[None, :] == s_i32[:, None])
        res_cnt += tl.sum(match.to(tl.int32), axis=1)
        pres_cnt += tl.sum((match & r_pres[None, :]).to(tl.int32), axis=1)
        bad_cnt += tl.sum((match & r_invalid[None, :]).to(tl.int32), axis=1)

    cap_ok = total_offered <= TARGET_TOKEN_CAP
    pres = in_c & (pres_cnt > 0)
    bad = pres & ((res_cnt > 1) | (~cap_ok) | (bad_cnt > 0))
    tl.store(ValidationOut + s, tl.where(bad, 1.0, 0.0).to(tl.bfloat16), mask=in_c)
    tl.store(ValidationOut + CAP + s, tl.where(pres, 1.0, 0.0).to(tl.bfloat16), mask=in_c)
    tl.store(PresentSlotsOut + s, pres, mask=in_c)
    if VAL_WIDTH > 2 * CAP:
        if pid == 0:
            tail = tl.arange(0, 8)
            in_tail = (tail >= 2 * CAP) & (tail < VAL_WIDTH)
            tl.store(ValidationOut + tail, tl.zeros((8,), dtype=tl.bfloat16), mask=in_tail)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _paged_batch_update_status_kernel(
    Totals,
    Present,
    Status,
    ErrorCode,
    CAP: tl.constexpr,
    BLOCK_CAP: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    ERROR_CODE: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """1-warp in-place status/error update (replaces 2 MEMCPY copy_() launches, 0 B stack)."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    col = tl.arange(0, BLOCK_CAP)
    in_c = col < CAP
    pres = tl.load(Present + col, mask=in_c, other=0) != 0
    bad_tot = tl.load(Totals + col, mask=in_c, other=0.0).to(tl.float32)
    part = tl.load(Totals + CAP + col, mask=in_c, other=0.0).to(tl.float32)
    bad_val = bad_tot > 0.0
    bad_part = (part > 0.0) & (part < WORLD_SIZE)
    bad = in_c & pres & (bad_val | bad_part)
    detail = (
        bad_val.to(tl.int32) * _PAGED_BATCH_ERR_VALIDATION
        | bad_part.to(tl.int32) * _PAGED_BATCH_ERR_PARTICIPATION
    )
    code = (detail << 8) | _PAGED_BATCH_ERR_BASE
    st = tl.load(Status + col, mask=in_c, other=0)
    ec = tl.load(ErrorCode + col, mask=in_c, other=0)
    tl.store(Status + col, tl.where(bad, ERROR_CODE, st), mask=in_c)
    tl.store(ErrorCode + col, tl.where(bad, code, ec), mask=in_c)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _paged_batch_begin_decode_meta_kernel(
    Active,
    RowSlotIds,
    ReqStateRows,
    PendingTokens,
    Positions,
    LiveRows,
    SteeringScales,
    TokenIdsOut,
    SampleIndicesOut,
    QueryStartLocOut,
    StateRowsOut,
    LengthsOut,
    RequestsOut,
    PositionsOut,
    LiveCountsOut,
    SteeringOut,
    SafeSlotsOut,
    STATE_STRIDE,
    ROWS: tl.constexpr,
    TOKENS: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_STEERING: tl.constexpr,
    LOG2_R: tl.constexpr = 6,
    USE_PDL: tl.constexpr = False,
):
    """1-warp fused decode Metadata construction for PreparedBatch.begin() (0 B stack)."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    r = tl.arange(0, BLOCK_R)
    in_r = r < ROWS
    act = tl.load(Active + r, mask=in_r, other=0) != 0
    raw_slot = tl.load(RowSlotIds + r, mask=in_r, other=-1).to(tl.int64)
    safe = tl.minimum(tl.maximum(raw_slot, 0), CAP - 1)
    len_r = tl.where(in_r & act, 1, 0).to(tl.int32)
    end_r = tl.cumsum(len_r, axis=0)
    total_toks = tl.sum(len_r, axis=0)

    tl.store(LengthsOut + r, len_r, mask=in_r)
    tl.store(SafeSlotsOut + r, safe, mask=in_r)
    sr = tl.load(ReqStateRows + safe * STATE_STRIDE, mask=in_r, other=0).to(tl.int64)
    tl.store(StateRowsOut + r, tl.where(act, sr, 0), mask=in_r)
    tl.store(SampleIndicesOut + r, tl.maximum(end_r - 1, 0).to(tl.int64), mask=in_r)
    tl.store(QueryStartLocOut + r + 1, end_r, mask=in_r)
    tl.store(QueryStartLocOut, 0)
    live_n = tl.minimum(tl.maximum(tl.load(LiveRows).to(tl.int32), 0), ROWS)
    tl.store(LiveCountsOut, total_toks)
    tl.store(LiveCountsOut + 1, live_n)

    tl.debug_barrier()
    t = tl.arange(0, BLOCK_T)
    in_t = t < TOKENS
    req_t = _qsl_binary_search(QueryStartLocOut, t, ROWS, BLOCK_R, LOG2_R).to(tl.int64)
    live = in_t & (t < total_toks)
    # len_r is binary (0/1), so QueryStartLocOut[req_t] == t for every live token (col_t == 0).
    pos_r = tl.load(Positions + req_t, mask=live, other=0).to(tl.int64)
    tok_pos = tl.where(live, pos_r, -1)
    pend_r = tl.load(PendingTokens + req_t, mask=live, other=0).to(tl.int64)
    tl.store(RequestsOut + t, req_t, mask=in_t)
    tl.store(PositionsOut + t, tok_pos, mask=in_t)
    tl.store(TokenIdsOut + t, tl.where(live, pend_r, 0), mask=in_t)
    if HAS_STEERING:
        sc = tl.load(SteeringScales + req_t, mask=in_t, other=0.0)
        tl.store(SteeringOut + t, tl.where(tok_pos >= 0, sc, 0.0), mask=in_t)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _metadata_pack_kernel(
    Starts,
    Lengths,
    StateRows,
    Tokens,
    LiveRows,
    RotaryOffset,
    SteeringScales,
    TokenIdsOut,
    SampleIndicesOut,
    QueryStartLocOut,
    StateRowsOut,
    StartsOut,
    LengthsOut,
    RequestsOut,
    PositionsOut,
    LiveCountsOut,
    RotaryOut,
    SteeringOut,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    TOKENS: tl.constexpr,
    SAMPLE_COLS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_ROTARY: tl.constexpr,
    HAS_STEERING: tl.constexpr,
    LOG2_R: tl.constexpr = 6,
    USE_PDL: tl.constexpr = False,
):
    """1-warp fused Metadata.pack() for decode/verify (0 B SM120 stack, 0 MEMCPY)."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    r = tl.arange(0, BLOCK_R)
    in_r = r < ROWS
    len_r = tl.load(Lengths + r, mask=in_r, other=0).to(tl.int32)
    start_r = tl.load(Starts + r, mask=in_r, other=0).to(tl.int64)
    sr_r = tl.load(StateRows + r, mask=in_r, other=0).to(tl.int64)
    end_r = tl.cumsum(len_r, axis=0)
    beg_r = end_r - len_r
    total_toks = tl.sum(len_r, axis=0)

    tl.store(StartsOut + r, start_r, mask=in_r)
    tl.store(LengthsOut + r, len_r, mask=in_r)
    tl.store(StateRowsOut + r, tl.where(len_r > 0, sr_r, 0), mask=in_r)
    tl.store(QueryStartLocOut + r + 1, end_r, mask=in_r)
    tl.store(QueryStartLocOut, 0)
    live_n = tl.minimum(tl.maximum(tl.load(LiveRows).to(tl.int32), 0), ROWS)
    tl.store(LiveCountsOut, total_toks)
    tl.store(LiveCountsOut + 1, live_n)
    for c in tl.static_range(SAMPLE_COLS):
        s_idx = tl.minimum(tl.maximum(beg_r + c, 0), TOKENS - 1).to(tl.int64)
        tl.store(SampleIndicesOut + r * SAMPLE_COLS + c, s_idx, mask=in_r)

    tl.debug_barrier()
    t = tl.arange(0, BLOCK_T)
    in_t = t < TOKENS
    lo = _qsl_binary_search(QueryStartLocOut, t, ROWS, BLOCK_R, LOG2_R)
    beg_t = tl.load(QueryStartLocOut + lo, mask=in_t, other=0).to(tl.int32)
    req_t = lo.to(tl.int64)
    live = in_t & (t < total_toks)
    col_t = (t - beg_t).to(tl.int64)
    st_t = tl.load(Starts + req_t, mask=live, other=0).to(tl.int64)
    pos_t = tl.where(live, st_t + col_t, -1)
    tok_idx = tl.minimum(tl.maximum(req_t * WIDTH + col_t, 0), ROWS * WIDTH - 1)
    tok_t = tl.where(live, tl.load(Tokens + tok_idx, mask=live, other=0).to(tl.int64), 0)
    tl.store(RequestsOut + t, req_t, mask=in_t)
    tl.store(PositionsOut + t, pos_t, mask=in_t)
    tl.store(TokenIdsOut + t, tok_t, mask=in_t)
    if HAS_ROTARY:
        rot_t = tl.load(RotaryOffset + req_t, mask=live, other=0).to(tl.int64)
        tl.store(RotaryOut + t, tl.where(pos_t >= 0, pos_t + rot_t, -1), mask=in_t)
    if HAS_STEERING:
        sc = tl.load(SteeringScales + req_t, mask=in_t, other=0.0)
        tl.store(SteeringOut + t, tl.where(pos_t >= 0, sc, 0.0), mask=in_t)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _metadata_pack_pages_kernel(
    SrcPages,
    RowIndices,
    ActiveMask,
    Requests,
    PackedPagesOut,
    TokenPagesOut,
    SRC_STRIDE,
    BLOCKS: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_ROW_INDICES: tl.constexpr,
    HAS_ACTIVE_MASK: tl.constexpr,
    WRITE_TOKEN_PAGES: tl.constexpr,
    BLOCK_B: tl.constexpr = 256,
    USE_PDL: tl.constexpr = False,
):
    """Coalesced gather of page_table + token_page_table (replaces copy_ + indexing, 0 B stack)."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    col = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    in_b = col < BLOCKS
    pid_r = tl.program_id(1)
    if pid_r < ROWS:
        src_r = tl.load(RowIndices + pid_r).to(tl.int64) if HAS_ROW_INDICES else pid_r.to(tl.int64)
        load_mask = tl.where(tl.load(ActiveMask + pid_r).to(tl.int32) != 0, in_b, False) if HAS_ACTIVE_MASK else in_b
        vals = tl.load(SrcPages + src_r * SRC_STRIDE + col, mask=load_mask, other=-1).to(tl.int32)
        tl.store(PackedPagesOut + pid_r * BLOCKS + col, vals, mask=in_b)
    elif WRITE_TOKEN_PAGES:
        tok = pid_r - ROWS
        req = tl.load(Requests + tok).to(tl.int64)
        src_r = tl.load(RowIndices + req).to(tl.int64) if HAS_ROW_INDICES else req
        load_mask = tl.where(tl.load(ActiveMask + req).to(tl.int32) != 0, in_b, False) if HAS_ACTIVE_MASK else in_b
        vals = tl.load(SrcPages + src_r * SRC_STRIDE + col, mask=load_mask, other=-1).to(tl.int32)
        tl.store(TokenPagesOut + tok * BLOCKS + col, vals, mask=in_b)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _pack_engram_metadata_kernel(
    RowSlotIds,
    ProposalActive,
    Admitted,
    QueryLengths,
    ReqStateRows,
    Starts,
    Candidates,
    LiveRows,
    TokenIdsOut,
    QueryStartLocOut,
    StateRowsOut,
    StartsOut,
    LengthsOut,
    LiveCountsOut,
    STATE_STRIDE,
    ROWS: tl.constexpr,
    CAND_WIDTH: tl.constexpr,
    TOKENS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_T: tl.constexpr,
    LOG2_R: tl.constexpr = 6,
    USE_PDL: tl.constexpr = False,
):
    """1-warp lightweight Engram metadata pack for post-validation early L1 publish (0 B stack)."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    r = tl.arange(0, BLOCK_R)
    in_r = r < ROWS
    slot = tl.load(RowSlotIds + r, mask=in_r, other=0).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    act = (
        in_r
        & (tl.load(ProposalActive + r, mask=in_r, other=0) != 0)
        & (tl.load(Admitted + r, mask=in_r, other=0) != 0)
    )
    qlen = tl.load(QueryLengths + r, mask=in_r, other=0).to(tl.int32)
    len_r = tl.where(act, qlen, 0).to(tl.int32)
    start_r = tl.load(Starts + r, mask=in_r, other=0).to(tl.int64)
    sr_r = tl.load(ReqStateRows + safe * STATE_STRIDE, mask=in_r, other=0).to(tl.int64)
    end_r = tl.cumsum(len_r, axis=0)
    total_toks = tl.sum(len_r, axis=0)

    tl.store(StartsOut + r, start_r, mask=in_r)
    tl.store(LengthsOut + r, len_r, mask=in_r)
    tl.store(StateRowsOut + r, tl.where(len_r > 0, sr_r, 0), mask=in_r)
    tl.store(QueryStartLocOut + r + 1, end_r, mask=in_r)
    tl.store(QueryStartLocOut, 0)
    live_n = tl.minimum(tl.maximum(tl.load(LiveRows).to(tl.int32), 0), ROWS)
    tl.store(LiveCountsOut, total_toks)
    tl.store(LiveCountsOut + 1, live_n)

    tl.debug_barrier()
    t = tl.arange(0, BLOCK_T)
    in_t = t < TOKENS
    lo = _qsl_binary_search(QueryStartLocOut, t, ROWS, BLOCK_R, LOG2_R)
    beg_t = tl.load(QueryStartLocOut + lo, mask=in_t, other=0).to(tl.int32)
    req_t = lo.to(tl.int64)
    live = in_t & (t < total_toks)
    col_t = (t - beg_t).to(tl.int64)
    c_in = live & (col_t < CAND_WIDTH)
    tok_idx = tl.minimum(tl.maximum(req_t * CAND_WIDTH + col_t, 0), ROWS * CAND_WIDTH - 1)
    tok_t = tl.where(c_in, tl.load(Candidates + tok_idx, mask=c_in, other=0).to(tl.int64), 0)
    tl.store(TokenIdsOut + t, tok_t, mask=in_t)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _paged_batch_begin_decode_rows_kernel(
    Active,
    RowSlotIds,
    ReqStateRows,
    LiveRows,
    SampleIndicesOut,
    QueryStartLocOut,
    StateRowsOut,
    LengthsOut,
    LiveCountsOut,
    SafeSlotsOut,
    STATE_STRIDE,
    ROWS: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Row-prefix stage for large-batch fused decode Metadata construction."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    r = tl.arange(0, BLOCK_R)
    in_r = r < ROWS
    act = tl.load(Active + r, mask=in_r, other=0) != 0
    raw_slot = tl.load(RowSlotIds + r, mask=in_r, other=-1).to(tl.int64)
    safe = tl.minimum(tl.maximum(raw_slot, 0), CAP - 1)
    len_r = tl.where(in_r & act, 1, 0).to(tl.int32)
    end_r = tl.cumsum(len_r, axis=0)
    total_toks = tl.sum(len_r, axis=0)

    tl.store(LengthsOut + r, len_r, mask=in_r)
    tl.store(SafeSlotsOut + r, safe, mask=in_r)
    sr = tl.load(ReqStateRows + safe * STATE_STRIDE, mask=in_r, other=0).to(tl.int64)
    tl.store(StateRowsOut + r, tl.where(act, sr, 0), mask=in_r)
    tl.store(SampleIndicesOut + r, tl.maximum(end_r - 1, 0).to(tl.int64), mask=in_r)
    tl.store(QueryStartLocOut + r + 1, end_r, mask=in_r)
    tl.store(QueryStartLocOut, 0)
    live_n = tl.minimum(tl.maximum(tl.load(LiveRows).to(tl.int32), 0), ROWS)
    tl.store(LiveCountsOut, total_toks)
    tl.store(LiveCountsOut + 1, live_n)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _paged_batch_begin_decode_tokens_kernel(
    QueryStartLoc,
    LiveCounts,
    PendingTokens,
    Positions,
    SteeringScales,
    TokenIdsOut,
    RequestsOut,
    PositionsOut,
    SteeringOut,
    ROWS: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    LOG2_R: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_STEERING: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Multi-CTA O(log ROWS) binary-search token pack for PreparedBatch.begin()."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    in_t = t < TOKENS
    total_toks = tl.load(LiveCounts).to(tl.int32)
    req_t = _qsl_binary_search(QueryStartLoc, t, ROWS, BLOCK_R, LOG2_R).to(tl.int64)
    live = in_t & (t < total_toks)
    # len_r is binary (0/1), so QueryStartLoc[req_t] == t for every live token (col_t == 0).
    pos_r = tl.load(Positions + req_t, mask=live, other=0).to(tl.int64)
    tok_pos = tl.where(live, pos_r, -1)
    pend_r = tl.load(PendingTokens + req_t, mask=live, other=0).to(tl.int64)
    tl.store(RequestsOut + t, req_t, mask=in_t)
    tl.store(PositionsOut + t, tok_pos, mask=in_t)
    tl.store(TokenIdsOut + t, tl.where(live, pend_r, 0), mask=in_t)
    if HAS_STEERING:
        sc = tl.load(SteeringScales + req_t, mask=in_t, other=0.0)
        tl.store(SteeringOut + t, tl.where(tok_pos >= 0, sc, 0.0), mask=in_t)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _metadata_pack_rows_kernel(
    Starts,
    Lengths,
    StateRows,
    LiveRows,
    SampleIndicesOut,
    QueryStartLocOut,
    StateRowsOut,
    StartsOut,
    LengthsOut,
    LiveCountsOut,
    ROWS: tl.constexpr,
    TOKENS: tl.constexpr,
    SAMPLE_COLS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Row-prefix stage for large-batch fused Metadata.pack()."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    r = tl.arange(0, BLOCK_R)
    in_r = r < ROWS
    len_r = tl.load(Lengths + r, mask=in_r, other=0).to(tl.int32)
    start_r = tl.load(Starts + r, mask=in_r, other=0).to(tl.int64)
    sr_r = tl.load(StateRows + r, mask=in_r, other=0).to(tl.int64)
    end_r = tl.cumsum(len_r, axis=0)
    beg_r = end_r - len_r
    total_toks = tl.sum(len_r, axis=0)

    tl.store(StartsOut + r, start_r, mask=in_r)
    tl.store(LengthsOut + r, len_r, mask=in_r)
    tl.store(StateRowsOut + r, tl.where(len_r > 0, sr_r, 0), mask=in_r)
    tl.store(QueryStartLocOut + r + 1, end_r, mask=in_r)
    tl.store(QueryStartLocOut, 0)
    live_n = tl.minimum(tl.maximum(tl.load(LiveRows).to(tl.int32), 0), ROWS)
    tl.store(LiveCountsOut, total_toks)
    tl.store(LiveCountsOut + 1, live_n)
    for c in tl.static_range(SAMPLE_COLS):
        s_idx = tl.minimum(tl.maximum(beg_r + c, 0), TOKENS - 1).to(tl.int64)
        tl.store(SampleIndicesOut + r * SAMPLE_COLS + c, s_idx, mask=in_r)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _metadata_pack_tokens_kernel(
    QueryStartLoc,
    LiveCounts,
    Starts,
    Tokens,
    RotaryOffset,
    SteeringScales,
    TokenIdsOut,
    RequestsOut,
    PositionsOut,
    RotaryOut,
    SteeringOut,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    LOG2_R: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_ROTARY: tl.constexpr,
    HAS_STEERING: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Multi-CTA O(log ROWS) binary-search token pack for Metadata.pack()."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    in_t = t < TOKENS
    total_toks = tl.load(LiveCounts).to(tl.int32)
    lo = _qsl_binary_search(QueryStartLoc, t, ROWS, BLOCK_R, LOG2_R)
    beg_t = tl.load(QueryStartLoc + lo, mask=in_t, other=0).to(tl.int32)
    req_t = lo.to(tl.int64)
    live = in_t & (t < total_toks)
    col_t = (t - beg_t).to(tl.int64)
    st_t = tl.load(Starts + req_t, mask=live, other=0).to(tl.int64)
    pos_t = tl.where(live, st_t + col_t, -1)
    tok_idx = tl.minimum(tl.maximum(req_t * WIDTH + col_t, 0), ROWS * WIDTH - 1)
    tok_t = tl.where(live, tl.load(Tokens + tok_idx, mask=live, other=0).to(tl.int64), 0)
    tl.store(RequestsOut + t, req_t, mask=in_t)
    tl.store(PositionsOut + t, pos_t, mask=in_t)
    tl.store(TokenIdsOut + t, tok_t, mask=in_t)
    if HAS_ROTARY:
        rot_t = tl.load(RotaryOffset + req_t, mask=live, other=0).to(tl.int64)
        tl.store(RotaryOut + t, tl.where(pos_t >= 0, pos_t + rot_t, -1), mask=in_t)
    if HAS_STEERING:
        sc = tl.load(SteeringScales + req_t, mask=in_t, other=0.0)
        tl.store(SteeringOut + t, tl.where(pos_t >= 0, sc, 0.0), mask=in_t)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _pack_engram_rows_kernel(
    RowSlotIds,
    ProposalActive,
    Admitted,
    QueryLengths,
    ReqStateRows,
    Starts,
    LiveRows,
    QueryStartLocOut,
    StateRowsOut,
    StartsOut,
    LengthsOut,
    LiveCountsOut,
    STATE_STRIDE,
    ROWS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Row-prefix stage for large-batch fused pack_engram_metadata()."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    r = tl.arange(0, BLOCK_R)
    in_r = r < ROWS
    slot = tl.load(RowSlotIds + r, mask=in_r, other=0).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    act = (
        in_r
        & (tl.load(ProposalActive + r, mask=in_r, other=0) != 0)
        & (tl.load(Admitted + r, mask=in_r, other=0) != 0)
    )
    qlen = tl.load(QueryLengths + r, mask=in_r, other=0).to(tl.int32)
    len_r = tl.where(act, qlen, 0).to(tl.int32)
    start_r = tl.load(Starts + r, mask=in_r, other=0).to(tl.int64)
    sr_r = tl.load(ReqStateRows + safe * STATE_STRIDE, mask=in_r, other=0).to(tl.int64)
    end_r = tl.cumsum(len_r, axis=0)
    total_toks = tl.sum(len_r, axis=0)

    tl.store(StartsOut + r, start_r, mask=in_r)
    tl.store(LengthsOut + r, len_r, mask=in_r)
    tl.store(StateRowsOut + r, tl.where(len_r > 0, sr_r, 0), mask=in_r)
    tl.store(QueryStartLocOut + r + 1, end_r, mask=in_r)
    tl.store(QueryStartLocOut, 0)
    live_n = tl.minimum(tl.maximum(tl.load(LiveRows).to(tl.int32), 0), ROWS)
    tl.store(LiveCountsOut, total_toks)
    tl.store(LiveCountsOut + 1, live_n)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _pack_engram_tokens_kernel(
    QueryStartLoc,
    LiveCounts,
    Candidates,
    TokenIdsOut,
    ROWS: tl.constexpr,
    CAND_WIDTH: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    LOG2_R: tl.constexpr,
    BLOCK_T: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Multi-CTA O(log ROWS) binary-search token pack for pack_engram_metadata()."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    in_t = t < TOKENS
    total_toks = tl.load(LiveCounts).to(tl.int32)
    lo = _qsl_binary_search(QueryStartLoc, t, ROWS, BLOCK_R, LOG2_R)
    beg_t = tl.load(QueryStartLoc + lo, mask=in_t, other=0).to(tl.int32)
    req_t = lo.to(tl.int64)
    live = in_t & (t < total_toks)
    col_t = (t - beg_t).to(tl.int64)
    c_in = live & (col_t < CAND_WIDTH)
    tok_idx = tl.minimum(tl.maximum(req_t * CAND_WIDTH + col_t, 0), ROWS * CAND_WIDTH - 1)
    tok_t = tl.where(c_in, tl.load(Candidates + tok_idx, mask=c_in, other=0).to(tl.int64), 0)
    tl.store(TokenIdsOut + t, tok_t, mask=in_t)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def pack_engram_metadata(
    row_slot_ids,
    proposal_active,
    admitted,
    query_lengths,
    request_state_rows,
    starts,
    candidates,
    live_rows,
    *,
    token_capacity: int,
    capacity: int,
    fuse_decode_prologue: bool = False,
):
    """Build lightweight Engram metadata (token_ids, query_start_loc, state_rows, starts, lengths, live_counts)."""
    rows, cand_width = candidates.shape
    device = candidates.device
    if (
        fuse_decode_prologue
        and device.type == "cuda"
        and 0 < rows <= 1024
        and 0 < token_capacity <= 4096
        and row_slot_ids.is_contiguous()
        and proposal_active.is_contiguous()
        and admitted.is_contiguous()
        and query_lengths.is_contiguous()
        and starts.is_contiguous()
        and candidates.is_contiguous()
        and live_rows.is_contiguous()
    ):
        token_ids = torch.empty((token_capacity,), dtype=torch.int64, device=device)
        qsl = torch.empty((rows + 1,), dtype=torch.int32, device=device)
        state_rows = torch.empty((rows,), dtype=torch.int64, device=device)
        starts_out = torch.empty((rows,), dtype=torch.int64, device=device)
        lengths_out = torch.empty((rows,), dtype=torch.int32, device=device)
        live_counts = torch.empty((2,), dtype=torch.int32, device=device)
        block_r = max(16, triton.next_power_of_2(rows))
        log2_r = block_r.bit_length() - 1
        use_pdl = _supports_pdl(device)
        if rows <= 64 and token_capacity <= 96:
            torch.library.wrap_triton(_pack_engram_metadata_kernel)[(1,)](
                row_slot_ids,
                proposal_active,
                admitted,
                query_lengths,
                request_state_rows,
                starts,
                candidates,
                live_rows,
                token_ids,
                qsl,
                state_rows,
                starts_out,
                lengths_out,
                live_counts,
                request_state_rows.stride(0),
                ROWS=rows,
                CAND_WIDTH=cand_width,
                TOKENS=token_capacity,
                CAPACITY=capacity,
                BLOCK_R=block_r,
                BLOCK_T=max(16, triton.next_power_of_2(token_capacity)),
                LOG2_R=log2_r,
                USE_PDL=use_pdl,
                num_warps=1,
                launch_pdl=use_pdl,
            )
        else:
            torch.library.wrap_triton(_pack_engram_rows_kernel)[(1,)](
                row_slot_ids,
                proposal_active,
                admitted,
                query_lengths,
                request_state_rows,
                starts,
                live_rows,
                qsl,
                state_rows,
                starts_out,
                lengths_out,
                live_counts,
                request_state_rows.stride(0),
                ROWS=rows,
                CAPACITY=capacity,
                BLOCK_R=block_r,
                USE_PDL=use_pdl,
                num_warps=1 if block_r <= 256 else 4,
                launch_pdl=use_pdl,
            )
            torch.library.wrap_triton(_pack_engram_tokens_kernel)[(triton.cdiv(token_capacity, 256),)](
                qsl,
                live_counts,
                candidates,
                token_ids,
                ROWS=rows,
                CAND_WIDTH=cand_width,
                TOKENS=token_capacity,
                BLOCK_R=block_r,
                LOG2_R=log2_r,
                BLOCK_T=256,
                USE_PDL=use_pdl,
                num_warps=4,
                launch_pdl=use_pdl,
            )
        return EngramMetadata(
            token_ids=token_ids,
            query_start_loc=qsl,
            state_rows=state_rows,
            starts=starts_out,
            lengths=lengths_out,
            live_counts=live_counts,
        )
    safe = row_slot_ids.long().clamp(0, capacity - 1)
    lengths = torch.where(proposal_active & admitted, query_lengths, 0).to(torch.int32)
    ends = lengths.cumsum(0, dtype=torch.int32)
    begins = ends - lengths
    offsets = torch.arange(token_capacity, device=device)
    request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=rows - 1)
    column = offsets - begins[request]
    live = offsets < ends[-1]
    c_in = live & (column < cand_width)
    indices = (request * cand_width + column).clamp(0, candidates.numel() - 1)
    token_ids = torch.where(c_in, candidates.reshape(-1)[indices], 0).to(torch.int64)
    qsl = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), ends))
    state_rows = torch.where(lengths > 0, request_state_rows[safe, 0], 0).to(torch.int64)
    live_counts = torch.cat((ends[-1:], live_rows.clamp(0, rows).reshape(1).to(torch.int32)))
    return EngramMetadata(
        token_ids=token_ids,
        query_start_loc=qsl,
        state_rows=state_rows,
        starts=starts.to(torch.int64),
        lengths=lengths,
        live_counts=live_counts,
    )


def rotary_offset_region(pool):
    """Continuation region holding each row's rotary offset, or None for token indices.

    A pool declares the region by naming it in its state layout's ``rotary_region``.
    A layout that names none, and a storage object without a state layout, hold no
    offsets: their batches and draft rounds rotate at token indices.
    """
    declared = getattr(getattr(pool, "layout", None), "rotary_region", None)
    if declared is None:
        return None
    return getattr(pool, "reserved_region", pool.region)(declared)


def gather_rotary_offset(region, state_rows):
    """Read each request's rotary offset from its continuation row."""
    offset = region.new_empty((state_rows.numel(), 1))
    return gather_rows(region, state_rows, offset).view(-1)


def rotary_positions(metadata):
    """Per-token rotary positions in one column per declared axis, or token indices."""
    positions = getattr(metadata, "rotary_positions", None)
    return metadata.positions if positions is None else positions


def row_rotary_offsets(metadata):
    """Each row's rotary offset in the decode metadata of a `RotaryBatch`, or None."""
    positions = getattr(metadata, "rotary_positions", None)
    if positions is None:
        return None
    first = metadata.query_start_loc[:-1].long().clamp(max=metadata.positions.numel() - 1)
    return torch.where(metadata.lengths > 0, positions[first, 0] - metadata.starts, 0)


@dataclass(frozen=True)
class BatchInputs:
    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    query_lengths: torch.Tensor
    token_ids: torch.Tensor
    page_tables: torch.Tensor
    sample_enabled: torch.Tensor
    prefill_row: torch.Tensor | None = field(default=None, kw_only=True)
    steering_scales: torch.Tensor | None = field(default=None, kw_only=True)

    @classmethod
    def allocate(cls, tokens, blocks, device, *, capacity, steering=False, mixed=False):
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            zeros((capacity, 8), torch.int64),
            zeros(capacity) - 1,
            zeros(capacity, torch.int64),
            zeros(1),
            zeros(capacity),
            zeros(tokens, torch.int64),
            zeros((capacity, blocks)) - 1,
            zeros(capacity),
            prefill_row=zeros(1) - 1 if mixed else None,
            steering_scales=zeros(capacity, torch.float32) if steering else None,
        )

    def buffers(self):
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if getattr(self, name) is not None
        }

    def zero_initialized_tensors(self):
        """Return upload-only buffers whose exported initial state is all zeros."""
        return select_zero_initialized_tensors(self)


@dataclass(frozen=True)
class RotaryBatchInputs(BatchInputs):
    """Uploads of a three-axis frontend: per-axis prompt positions for each prefill token."""
    prefill_positions: torch.Tensor

    @classmethod
    def allocate(cls, tokens, blocks, device, *, capacity, mixed=False):
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=capacity, mixed=mixed)
        return cls(**inputs.buffers(),
            prefill_positions=torch.zeros((tokens, 3), dtype=torch.int64, device=device))

    def buffers(self):
        """Upload buffers in graph input order: prompt positions follow the token ids."""
        buffers = {}
        for name, value in super().buffers().items():
            if name != "prefill_positions":
                buffers[name] = value
            if name == "token_ids":
                buffers["prefill_positions"] = self.prefill_positions
        return buffers


@dataclass(frozen=True)
class Metadata:
    token_ids: torch.Tensor
    sample_indices: torch.Tensor
    query_start_loc: torch.Tensor
    state_rows: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    requests: torch.Tensor
    positions: torch.Tensor
    page_table: torch.Tensor
    token_page_table: torch.Tensor
    live_counts: torch.Tensor
    max_query_tokens: int
    rotary_positions: torch.Tensor | None = None
    steering_scale: torch.Tensor | None = field(default=None, kw_only=True)

    @classmethod
    def allocate(cls, tokens, rows, blocks, device, *, samples=None, buffers=None, max_query_tokens=None,
                 steering=False, examples=None):
        query_capacity = (tokens + rows - 1) // rows if max_query_tokens is None else max_query_tokens
        if type(query_capacity) is not int or query_capacity < 1:
            raise ValueError("per-request query capacity must be a positive integer")
        def zeros(shape, dtype=torch.int32):
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)

        if buffers is None and examples is not None:
            from ignition.preparation.examples import declaration_tensor
            pages = declaration_tensor(examples, "metadata.page_table", (rows, blocks), torch.int32, device).fill_(-1)
            per_token = (
                pages.expand(tokens, -1)
                if rows == 1
                else declaration_tensor(examples, "metadata.token_page_table", (tokens, blocks), torch.int32, device).fill_(-1)
            )
        else:
            pages = zeros((rows, blocks)).fill_(-1)
            per_token = pages.expand(tokens, -1) if rows == 1 else zeros((tokens, blocks)).fill_(-1)
        return cls(
            zeros(tokens, torch.int64),
            zeros(rows if samples is None else samples, torch.int64),
            zeros(rows + 1),
            zeros(rows, torch.int64),
            zeros(rows, torch.int64),
            zeros(rows),
            zeros(tokens, torch.int64),
            zeros(tokens, torch.int64).fill_(-1),
            pages,
            per_token,
            zeros(2),
            query_capacity,
            steering_scale=zeros((tokens, 1), torch.float32) if steering else None,
        )

    def set(self, starts, lengths, state_rows, pages, tokens, live_rows, *, steering_scales=None):
        rows, width = tokens.shape
        offsets = torch.arange(self.token_ids.numel(), device=tokens.device)
        ends = lengths.cumsum(0)
        begins = ends - lengths
        request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=rows - 1)
        column = offsets - begins[request]
        live = offsets < ends[-1]
        self.query_start_loc[0].zero_()
        self.query_start_loc[1:].copy_(ends)
        self.lengths.copy_(lengths)
        self.starts.copy_(starts)
        self.state_rows.copy_(torch.where(lengths > 0, state_rows, 0))
        self.page_table.copy_(pages)
        if rows > 1:
            self.token_page_table.copy_(pages[request])
        self.live_counts[0:1].copy_(ends[-1:])
        self.live_counts[1:].copy_(live_rows.clamp(0, rows))
        self.requests.copy_(request)
        self.positions.copy_(torch.where(live, starts[request] + column, -1))
        indices = (request * width + column).clamp(0, tokens.numel() - 1)
        self.token_ids.copy_(torch.where(live, tokens.reshape(-1)[indices], 0))
        columns = torch.arange(self.sample_indices.numel() // rows, device=tokens.device)
        self.sample_indices.copy_(
            (begins[:, None] + columns).clamp(0, self.token_ids.numel() - 1).reshape(-1)
        )
        if self.steering_scale is not None:
            if steering_scales is None:
                raise ValueError("steering metadata requires submission-row steering scales")
            self.steering_scale.copy_(
                gather_token_steering_scale(steering_scales, request, self.positions >= 0)
            )

    @classmethod
    def pack(
        cls,
        starts,
        lengths,
        state_rows,
        pages,
        tokens,
        live_rows,
        *,
        token_capacity,
        sample_count=None,
        max_query_tokens=None,
        rotary_offset=None,
        steering_scales=None,
        page_row_indices=None,
        fuse_decode_prologue: bool = False,
    ):
        """Return packed metadata with forward-local destinations.

        ``rotary_offset`` supplies each row's rotary offset from its token index,
        which three-axis models keep in continuation state.
        """
        rows, width = tokens.shape
        if rows < 1 or width < 1 or type(token_capacity) is not int or token_capacity < 1:
            raise ValueError("packed metadata requires positive row, token, and input capacities")
        if rotary_offset is not None and tuple(rotary_offset.shape) != (rows,):
            raise ValueError("packed rotary offsets require one value per row")
        sample_count = rows if sample_count is None else sample_count
        if type(sample_count) is not int or sample_count < 0 or sample_count % rows:
            raise ValueError("packed sample capacity must contain an equal number of columns per row")
        query_capacity = ((token_capacity + rows - 1) // rows
                          if max_query_tokens is None else max_query_tokens)
        if type(query_capacity) is not int or query_capacity < 1:
            raise ValueError("per-request query capacity must be a positive integer")
        if (
            page_row_indices is None
            and tokens.is_cuda
            and rows <= 64
            and starts.dtype == torch.int64
            and state_rows.dtype == torch.int64
            and pages.dtype == torch.int32
            and tokens.dtype == torch.int64
            and lengths.dtype in (torch.int32, torch.int64)
            and live_rows.dtype in (torch.int32, torch.int64)
            and (rotary_offset is None or rotary_offset.dtype == torch.int64)
        ):
            from hyperflare_recipes.components.sm103_inkling2_seams_kernel import loaded_if_ready

            seams = loaded_if_ready(tokens.device)
            if seams is not None:
                device = tokens.device
                blocks = int(pages.shape[1])
                out_token_ids = torch.empty((token_capacity,), dtype=torch.int64, device=device)
                out_sample_indices = torch.empty((sample_count,), dtype=torch.int64, device=device)
                out_query_start_loc = torch.empty((rows + 1,), dtype=torch.int32, device=device)
                out_state_rows = torch.empty((rows,), dtype=torch.int64, device=device)
                out_starts = torch.empty((rows,), dtype=torch.int64, device=device)
                out_lengths = torch.empty((rows,), dtype=torch.int32, device=device)
                out_requests = torch.empty((token_capacity,), dtype=torch.int64, device=device)
                out_positions = torch.empty((token_capacity,), dtype=torch.int64, device=device)
                out_page_table = torch.empty((rows, blocks), dtype=torch.int32, device=device)
                out_token_page_table = (
                    None if rows == 1 else torch.empty((token_capacity, blocks), dtype=torch.int32, device=device)
                )
                out_live_counts = torch.empty((2,), dtype=torch.int32, device=device)
                out_rotary_positions = (
                    None if rotary_offset is None else torch.empty((token_capacity, 1), dtype=torch.int64, device=device)
                )
                seams.launch_fused_metadata_pack_pdl(
                    starts.contiguous(),
                    lengths.contiguous(),
                    state_rows.contiguous(),
                    pages if pages.stride(1) == 1 else pages.contiguous(),
                    tokens.contiguous(),
                    live_rows.contiguous(),
                    None if rotary_offset is None else rotary_offset.contiguous(),
                    out_token_ids,
                    out_sample_indices,
                    out_query_start_loc,
                    out_state_rows,
                    out_starts,
                    out_lengths,
                    out_requests,
                    out_positions,
                    out_page_table,
                    out_token_page_table,
                    out_live_counts,
                    out_rotary_positions,
                )
                packed = cls(
                    out_token_ids,
                    out_sample_indices,
                    out_query_start_loc,
                    out_state_rows,
                    out_starts,
                    out_lengths,
                    out_requests,
                    out_positions,
                    out_page_table,
                    out_page_table.expand(token_capacity, -1) if rows == 1 else out_token_page_table,
                    out_live_counts,
                    query_capacity,
                    rotary_positions=out_rotary_positions,
                )
                return cls._with_steering_scale(packed, steering_scales)
        device = tokens.device
        sample_cols = sample_count // rows
        can_fuse = bool(
            fuse_decode_prologue
            and device.type == "cuda"
            and 0 < rows <= 1024
            and 0 < token_capacity <= 4096
            and 0 < sample_cols <= 32
            and starts.is_contiguous()
            and lengths.is_contiguous()
            and state_rows.is_contiguous()
            and tokens.is_contiguous()
            and live_rows.is_contiguous()
            and pages.stride(1) == 1
            and (page_row_indices is None or page_row_indices.is_contiguous())
            and (rotary_offset is None or rotary_offset.is_contiguous())
            and (
                steering_scales is None
                or (steering_scales.ndim == 1 and steering_scales.shape[0] >= rows and steering_scales.is_contiguous())
            )
        )
        if can_fuse:
            blocks = pages.shape[1]
            token_ids = torch.empty((token_capacity,), dtype=torch.int64, device=device)
            sample_indices = torch.empty((sample_count,), dtype=torch.int64, device=device)
            query_start_loc = torch.empty((rows + 1,), dtype=torch.int32, device=device)
            state_rows_out = torch.empty((rows,), dtype=torch.int64, device=device)
            starts_out = torch.empty((rows,), dtype=torch.int64, device=device)
            lengths_out = torch.empty((rows,), dtype=torch.int32, device=device)
            request = torch.empty((token_capacity,), dtype=torch.int64, device=device)
            token_positions = torch.empty((token_capacity,), dtype=torch.int64, device=device)
            live_counts = torch.empty((2,), dtype=torch.int32, device=device)
            rotary_out = (
                torch.empty((token_capacity, 1), dtype=torch.int64, device=device)
                if rotary_offset is not None
                else token_positions
            )
            steering_out = (
                torch.empty((token_capacity, 1), dtype=torch.float32, device=device)
                if steering_scales is not None
                else token_positions
            )
            block_r = max(16, triton.next_power_of_2(rows))
            log2_r = block_r.bit_length() - 1
            use_pdl = _supports_pdl(device)
            if rows <= 64 and token_capacity <= 96 and sample_cols <= 16:
                torch.library.wrap_triton(_metadata_pack_kernel)[(1,)](
                    starts,
                    lengths,
                    state_rows,
                    tokens,
                    live_rows,
                    starts if rotary_offset is None else rotary_offset,
                    starts if steering_scales is None else steering_scales,
                    token_ids,
                    sample_indices,
                    query_start_loc,
                    state_rows_out,
                    starts_out,
                    lengths_out,
                    request,
                    token_positions,
                    live_counts,
                    rotary_out,
                    steering_out,
                    ROWS=rows,
                    WIDTH=width,
                    TOKENS=token_capacity,
                    SAMPLE_COLS=sample_cols,
                    BLOCK_R=block_r,
                    BLOCK_T=max(16, triton.next_power_of_2(token_capacity)),
                    HAS_ROTARY=rotary_offset is not None,
                    HAS_STEERING=steering_scales is not None,
                    LOG2_R=log2_r,
                    USE_PDL=use_pdl,
                    num_warps=1,
                    launch_pdl=use_pdl,
                )
            else:
                torch.library.wrap_triton(_metadata_pack_rows_kernel)[(1,)](
                    starts,
                    lengths,
                    state_rows,
                    live_rows,
                    sample_indices,
                    query_start_loc,
                    state_rows_out,
                    starts_out,
                    lengths_out,
                    live_counts,
                    ROWS=rows,
                    TOKENS=token_capacity,
                    SAMPLE_COLS=sample_cols,
                    BLOCK_R=block_r,
                    USE_PDL=use_pdl,
                    num_warps=1 if block_r <= 256 else 4,
                    launch_pdl=use_pdl,
                )
                torch.library.wrap_triton(_metadata_pack_tokens_kernel)[(triton.cdiv(token_capacity, 256),)](
                    query_start_loc,
                    live_counts,
                    starts,
                    tokens,
                    starts if rotary_offset is None else rotary_offset,
                    starts if steering_scales is None else steering_scales,
                    token_ids,
                    request,
                    token_positions,
                    rotary_out,
                    steering_out,
                    ROWS=rows,
                    WIDTH=width,
                    TOKENS=token_capacity,
                    BLOCK_R=block_r,
                    LOG2_R=log2_r,
                    BLOCK_T=256,
                    HAS_ROTARY=rotary_offset is not None,
                    HAS_STEERING=steering_scales is not None,
                    USE_PDL=use_pdl,
                    num_warps=4,
                    launch_pdl=use_pdl,
                )
            packed_pages = torch.empty((rows, blocks), dtype=torch.int32, device=device)
            token_pages = (
                torch.empty((token_capacity, blocks), dtype=torch.int32, device=device) if rows > 1 else packed_pages
            )
            grid_rows = rows + (token_capacity if rows > 1 else 0)
            block_b = 512 if blocks >= 512 else 256
            torch.library.wrap_triton(_metadata_pack_pages_kernel)[(triton.cdiv(blocks, block_b), grid_rows)](
                pages,
                request if page_row_indices is None else page_row_indices,
                request,
                request,
                packed_pages,
                token_pages,
                pages.stride(0),
                BLOCKS=blocks,
                ROWS=rows,
                HAS_ROW_INDICES=page_row_indices is not None,
                HAS_ACTIVE_MASK=False,
                WRITE_TOKEN_PAGES=rows > 1,
                BLOCK_B=block_b,
                USE_PDL=use_pdl,
                num_warps=4,
                launch_pdl=use_pdl,
            )
            if rows == 1:
                packed_pages = torch.ops.flare.snapshot(packed_pages)
                token_pages = packed_pages.expand(token_capacity, -1)
            return cls(
                token_ids,
                sample_indices,
                query_start_loc,
                state_rows_out,
                starts_out,
                lengths_out,
                request,
                token_positions,
                packed_pages,
                token_pages,
                live_counts,
                query_capacity,
                rotary_positions=rotary_out if rotary_offset is not None else None,
                steering_scale=steering_out if steering_scales is not None else None,
            )
        offsets = torch.arange(token_capacity, device=tokens.device)
        ends = lengths.cumsum(0)
        begins = ends - lengths
        request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=rows - 1)
        column = offsets - begins[request]
        live = offsets < ends[-1]
        indices = (request * width + column).clamp(0, tokens.numel() - 1)
        columns = torch.arange(sample_count // rows, device=tokens.device)
        blocks = pages.shape[1]
        grid_rows = rows + (token_capacity if rows > 1 else 0)
        if (
            pages.is_cuda
            and blocks > 0
            and grid_rows <= 65535
            and pages.stride(1) == 1
        ):
            row_idx_c = request if page_row_indices is None else page_row_indices.contiguous()
            req_c = request.contiguous()
            packed_pages = torch.empty((rows, blocks), dtype=torch.int32, device=pages.device)
            token_pages = (
                torch.empty((token_capacity, blocks), dtype=torch.int32, device=pages.device)
                if rows > 1
                else packed_pages
            )
            block_b = 512 if blocks >= 512 else 256
            use_pdl = _supports_pdl(pages.device)
            torch.library.wrap_triton(_metadata_pack_pages_kernel)[(triton.cdiv(blocks, block_b), grid_rows)](
                pages,
                row_idx_c,
                req_c,
                req_c,
                packed_pages,
                token_pages,
                pages.stride(0),
                BLOCKS=blocks,
                ROWS=rows,
                HAS_ROW_INDICES=page_row_indices is not None,
                HAS_ACTIVE_MASK=False,
                WRITE_TOKEN_PAGES=rows > 1,
                BLOCK_B=block_b,
                USE_PDL=use_pdl,
                num_warps=4,
                launch_pdl=use_pdl,
            )
            if rows == 1:
                packed_pages = torch.ops.flare.snapshot(packed_pages)
                token_pages = packed_pages.expand(token_capacity, -1)
        else:
            src_pages = pages[page_row_indices] if page_row_indices is not None else pages
            packed_pages = src_pages.to(dtype=torch.int32, copy=True)
            if packed_pages.is_cuda:
                packed_pages = torch.ops.flare.snapshot(packed_pages)
            token_pages = packed_pages.expand(token_capacity, -1) if rows == 1 else packed_pages[request]
            if rows > 1 and token_pages.is_cuda:
                token_pages = torch.ops.flare.snapshot(token_pages)
        packed = cls(
            torch.where(live, tokens.reshape(-1)[indices], 0).to(torch.int64),
            (begins[:, None] + columns).clamp(0, token_capacity - 1).reshape(-1).to(torch.int64),
            torch.cat((torch.zeros(1, dtype=torch.int32, device=tokens.device), ends.to(torch.int32))),
            torch.where(lengths > 0, state_rows, 0).to(torch.int64),
            starts.to(dtype=torch.int64, copy=True),
            lengths.to(dtype=torch.int32, copy=True),
            request,
            torch.where(live, starts[request] + column, -1).to(torch.int64),
            packed_pages,
            token_pages,
            torch.cat((ends[-1:].to(torch.int32), live_rows.clamp(0, rows).reshape(1).to(torch.int32))),
            query_capacity,
        )
        packed = cls._with_steering_scale(packed, steering_scales)
        if rotary_offset is None:
            return packed
        positions = packed.positions
        return replace(packed, rotary_positions=torch.where(
            positions >= 0, positions + rotary_offset[request], -1)[:, None])

    @staticmethod
    def _with_steering_scale(packed: "Metadata", steering_scales: torch.Tensor | None) -> "Metadata":
        if steering_scales is None:
            return packed
        return replace(
            packed,
            steering_scale=gather_token_steering_scale(steering_scales, packed.requests, packed.positions >= 0),
        )


class PreparedBatch:
    _has_steering: bool = False
    fuse_decode_prologue: bool = False

    def __init__(
        self,
        inputs,
        requests,
        metadata,
        *,
        mode,
        shard,
        pool,
        verification_width=1,
        target_token_capacity=None,
        input_vocabulary=None,
        validate_prefill=None,
        page_tokens=PAGE_TOKENS,
        buffers=None,
        fuse_decode_prologue: bool = False,
        sharded_world: int = 1,
        shard_rank: torch.Tensor | None = None,
    ):
        self.inputs, self.requests, self.metadata, self.shard = inputs, requests, metadata, shard
        self.rows, self.tokens, self.mode = metadata.starts.numel(), metadata.token_ids.numel(), mode
        self.sample_count = metadata.sample_indices.numel()
        self.max_query_tokens = metadata.max_query_tokens
        self._has_steering = getattr(metadata, "steering_scale", None) is not None
        self.fuse_decode_prologue = bool(fuse_decode_prologue)
        if type(sharded_world) is not int or sharded_world < 1:
            raise ValueError(f"sharded_world must be a positive integer, got {sharded_world!r}")
        if sharded_world > 1:
            if mode != "decode":
                raise ValueError("sharded page-table validation requires decode mode")
            if (
                not isinstance(shard_rank, torch.Tensor)
                or tuple(shard_rank.shape) != (1,)
                or shard_rank.dtype != torch.int64
            ):
                raise ValueError("sharded page-table validation requires shard_rank as a 1-element int64 tensor")
        self.sharded_world = sharded_world
        self.shard_rank = shard_rank if sharded_world > 1 else None
        if mode not in ("prefill", "decode"):
            raise ValueError("Paged batch requires prefill or decode mode")
        if mode == "prefill" and self.rows != 1:
            if validate_prefill is not None:
                raise ValueError("Packed multi-request prefill does not support vision prefill validation")
            if self.sample_count != self.rows:
                raise ValueError("Packed multi-request prefill requires one sample index per request row")
        self.pool = pool
        self.page_tokens = page_tokens
        self.verification_width = verification_width
        self.target_token_capacity = self.rows * verification_width if target_token_capacity is None else target_token_capacity
        if not self.rows <= self.target_token_capacity <= self.rows * verification_width:
            raise ValueError("target token capacity must fit the request rows and verification width")
        self.input_vocabulary = requests.vocab_size if input_vocabulary is None else input_vocabulary
        self.validate_prefill = validate_prefill
        device, capacity = metadata.token_ids.device, requests.capacity
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)
        self.validation_input = zeros((1, max(8, 2 * capacity)), torch.bfloat16)
        self.validation_sum = zeros(self.validation_input.shape, torch.bfloat16)
        self.token_state = PreparedTokenState(
            requests,
            metadata.token_ids,
            metadata.query_start_loc,
            inputs.row_slot_ids[: self.rows],
            inputs.row_generations[: self.rows],
            inputs.live_rows,
            buffers=buffers,
        )
        self.token_state.prepare()
        self.token_state.functional()

    def functional(self, *, dynamic_inputs: bool = False):
        """Return validation and packed metadata as local forward values."""
        if self.metadata is not None:
            self.metadata = self.validation_input = self.validation_sum = None
        if dynamic_inputs:
            self.token_state.functional(dynamic_inputs=True)
            self.inputs = None
        return self

    def validate(self, inputs=None):
        b = self.inputs if inputs is None else inputs
        if b is None:
            raise ValueError("dynamic prepared batch requires runtime inputs")
        r = self.requests
        device = r.generation.device
        fuse_pro = bool(getattr(self, "fuse_decode_prologue", False))
        mem_cap = getattr(self.pool, "memory_capacity", None)
        use_qlen = self.verification_width > 1
        blocks = b.page_tables.shape[1]
        sharded_world = int(getattr(self, "sharded_world", 1))
        shard_rank = getattr(self, "shard_rank", None)
        can_fuse_validate = bool(
            fuse_pro
            and self.mode == "decode"
            and device.type == "cuda"
            and 0 < self.rows <= 1024
            and 0 < r.capacity <= 4096
            and blocks > 0
            and self.page_tokens > 0
            and (
                sharded_world == 1
                or (
                    isinstance(shard_rank, torch.Tensor)
                    and shard_rank.device == device
                    and shard_rank.is_contiguous()
                )
            )
            and b.row_slot_ids.is_contiguous()
            and b.row_generations.is_contiguous()
            and b.live_rows.is_contiguous()
            and (not use_qlen or b.query_lengths.is_contiguous())
            and b.page_tables.ndim == 2
            and b.page_tables.stride(1) == 1
            and b.request_state_rows.ndim == 2
            and b.request_state_rows.shape[0] >= r.capacity
            and b.request_state_rows.shape[1] >= 1
            and r.generation.is_contiguous()
            and r.consumed_tokens.ndim == 1
            and r.consumed_tokens.is_contiguous()
            and r.status.is_contiguous()
            and r.pending_token.is_contiguous()
            and isinstance(mem_cap, torch.Tensor)
            and mem_cap.device == device
            and mem_cap.ndim == 1
            and mem_cap.numel() >= 2
            and mem_cap.is_contiguous()
        )
        if can_fuse_validate:
            val_width = max(8, 2 * r.capacity)
            row_slots = torch.empty((self.rows,), dtype=torch.int32, device=device)
            row_flags = torch.empty((self.rows,), dtype=torch.int32, device=device)
            row_offered = torch.empty((self.rows,), dtype=torch.int64, device=device)
            validation = torch.empty((1, val_width), dtype=torch.bfloat16, device=device)
            present_slots = torch.empty((r.capacity,), dtype=torch.bool, device=device)
            use_pdl = _supports_pdl(device)
            torch.library.wrap_triton(_paged_batch_validate_decode_rows_kernel)[(self.rows,)](
                b.row_slot_ids,
                b.row_generations,
                b.live_rows,
                b.query_lengths if use_qlen else b.row_slot_ids,
                b.page_tables,
                b.request_state_rows,
                r.generation,
                r.consumed_tokens,
                r.status,
                r.pending_token,
                mem_cap,
                shard_rank if sharded_world > 1 else mem_cap,
                row_slots,
                row_flags,
                row_offered,
                b.page_tables.stride(0),
                b.request_state_rows.stride(0),
                int(r.vocab_size),
                ROWS=self.rows,
                CAP=r.capacity,
                BLOCKS=blocks,
                PAGE_TOKENS=self.page_tokens,
                VERIF_WIDTH=self.verification_width,
                USE_QUERY_LENGTHS=use_qlen,
                RUNNING_VAL=RUNNING,
                SHARDED_WORLD=sharded_world,
                BLOCK_B=256,
                USE_PDL=use_pdl,
                num_warps=4,
                launch_pdl=use_pdl,
            )
            block_c = 64
            torch.library.wrap_triton(_paged_batch_validate_decode_slots_kernel)[(triton.cdiv(r.capacity, block_c),)](
                row_slots,
                row_flags,
                row_offered,
                validation,
                present_slots,
                int(self.target_token_capacity),
                ROWS=self.rows,
                CAP=r.capacity,
                VAL_WIDTH=val_width,
                BLOCK_C=block_c,
                ROW_TILE=32,
                USE_PDL=use_pdl,
                num_warps=4,
                launch_pdl=use_pdl,
            )
            return validation, present_slots
        row_ids = torch.arange(self.rows, device=device)
        slot_ids = torch.arange(r.capacity, device=device)
        block_ids = torch.arange(b.page_tables.shape[1], device=device)
        slots = b.row_slot_ids[: self.rows].long()
        safe = slots.clamp(0, r.capacity - 1)
        submitted = row_ids < b.live_rows
        resident = submitted & (slots >= 0) & (slots < r.capacity)
        resident &= b.row_generations[: self.rows] == r.generation[safe]
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        lengths = (
            b.query_lengths[: self.rows]
            if self.mode == "prefill" or self.verification_width > 1
            else torch.ones_like(safe)
        )
        lengths_i64 = lengths.long()
        nonneg_lengths = lengths_i64.clamp_min(0)
        position = r.consumed_tokens[safe]
        end = position + lengths_i64
        capacity = (
            self.max_query_tokens
            if self.mode == "prefill" and self.rows > 1
            else (self.tokens if self.mode == "prefill" else self.verification_width)
        )
        live_rows_valid = (b.live_rows >= 0) & (b.live_rows <= self.rows)
        valid = ~duplicate & live_rows_valid & (lengths_i64 > 0) & (lengths_i64 <= capacity)
        if self.mode == "decode":
            offered = torch.where(resident & (r.status[safe] == RUNNING), nonneg_lengths, 0)
            valid &= offered.sum() <= self.target_token_capacity
        elif self.rows > 1:
            source_lengths = torch.where(submitted, nonneg_lengths, 0)
            source_ends = source_lengths.cumsum(0)
            source_starts = source_ends - source_lengths
            framing_ok = (
                live_rows_valid
                & ~(submitted & (lengths_i64 < 0)).any()
                & (source_ends[-1] <= self.tokens)
            )
            valid &= framing_ok
        valid &= (position >= 0) & (end <= b.page_tables.shape[1] * sharded_world * self.page_tokens)
        pages = b.page_tables[safe]
        total_pages = (end[:, None] + self.page_tokens - 1) // self.page_tokens
        needed_blocks = (
            (total_pages + sharded_world - 1 - shard_rank) // sharded_world
            if sharded_world > 1
            else total_pages
        )
        valid &= (
            ((pages >= 0) & (pages < self.pool.memory_capacity[1]))
            | (block_ids >= needed_blocks)
        ).all(1)
        state = b.request_state_rows[safe, 0]
        valid &= (state > 0) & (state < self.pool.memory_capacity[0])
        pending, tokens = r.pending_token[safe], b.token_ids[: self.tokens]
        if self.mode == "prefill":
            token_invalid = (tokens < 0) | (tokens >= self.input_vocabulary)
            if self.rows > 1:
                bad_prefix = torch.cat(
                    (torch.zeros(1, dtype=torch.int32, device=device), token_invalid.to(torch.int32).cumsum(0))
                )
                s_clamped = source_starts.clamp(0, self.tokens)
                e_clamped = source_ends.clamp(0, self.tokens)
                lane_invalid = bad_prefix[e_clamped] > bad_prefix[s_clamped]
                valid &= (pending < 0) & ~lane_invalid
            else:
                offsets = torch.arange(self.tokens, device=device)
                invalid = token_invalid & (offsets < nonneg_lengths[0])
                valid &= (pending < 0) & ~invalid.any()
            if self.validate_prefill is not None:
                valid &= self.validate_prefill(tokens, lengths)
        else:
            valid &= (pending >= 0) & (pending < r.vocab_size)
        present = resident & (r.status[safe] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        present_slots = ((slot_ids[:, None] == slots[None, :]) & present[None, :]).any(1)
        validation = torch.zeros((1, max(8, 2 * r.capacity)), dtype=torch.bfloat16, device=device)
        validation[0, :r.capacity].copy_(bad_slots)
        validation[0, r.capacity:2 * r.capacity].copy_(present_slots)
        return validation, present_slots

    def _begin(self, totals, *, present, inputs=None):
        b = self.inputs if inputs is None else inputs
        if b is None:
            raise ValueError("dynamic prepared batch requires runtime inputs")
        r, t = self.requests, self.token_state
        device = r.generation.device
        fuse_pro = bool(getattr(self, "fuse_decode_prologue", False))
        can_fuse_status = bool(
            fuse_pro
            and device.type == "cuda"
            and 0 < r.capacity <= 4096
            and totals.is_contiguous()
            and present.is_contiguous()
            and r.status.is_contiguous()
            and r.error_code.is_contiguous()
        )
        if can_fuse_status:
            block_cap = max(16, triton.next_power_of_2(r.capacity))
            use_pdl = _supports_pdl(device)
            torch.library.wrap_triton(_paged_batch_update_status_kernel)[(1,)](
                totals,
                present,
                r.status,
                r.error_code,
                CAP=r.capacity,
                BLOCK_CAP=block_cap,
                WORLD_SIZE=self.shard.world_size,
                ERROR_CODE=ERROR,
                USE_PDL=use_pdl,
                num_warps=1 if block_cap <= 256 else 4,
                launch_pdl=use_pdl,
            )
        else:
            bad_val = totals[0, : r.capacity] > 0
            participants = totals[0, r.capacity : 2 * r.capacity]
            bad_part = (participants > 0) & (participants < self.shard.world_size)
            bad = present & (bad_val | bad_part)
            detail = (
                bad_val.to(r.error_code.dtype) * PAGED_BATCH_ERR_VALIDATION
                | bad_part.to(r.error_code.dtype) * PAGED_BATCH_ERR_PARTICIPATION
            )
            code = (detail << 8) | PAGED_BATCH_ERR_BASE
            r.status.copy_(torch.where(bad, ERROR, r.status))
            r.error_code.copy_(torch.where(bad, code, r.error_code))
        if inputs is None:
            pending_tokens, positions, _, active = t.gather()
        else:
            pending_tokens, positions, _, active = t.gather(
                b.row_slot_ids[: self.rows],
                b.row_generations[: self.rows],
                b.live_rows,
            )
        steering_scales = getattr(b, "steering_scales", None)
        can_fuse_decode_meta = bool(
            fuse_pro
            and self.mode == "decode"
            and device.type == "cuda"
            and 0 < self.rows <= 1024
            and 0 < self.tokens <= 4096
            and active.is_contiguous()
            and b.row_slot_ids.is_contiguous()
            and pending_tokens.is_contiguous()
            and positions.is_contiguous()
            and b.live_rows.is_contiguous()
            and b.page_tables.stride(1) == 1
            and (
                not self._has_steering
                or (
                    steering_scales is not None
                    and steering_scales.ndim == 1
                    and steering_scales.shape[0] >= self.rows
                    and steering_scales.is_contiguous()
                )
            )
        )
        if can_fuse_decode_meta:
            blocks = b.page_tables.shape[1]
            token_ids = torch.empty((self.tokens,), dtype=torch.int64, device=device)
            sample_indices_rows = torch.empty((self.rows,), dtype=torch.int64, device=device)
            query_start_loc = torch.empty((self.rows + 1,), dtype=torch.int32, device=device)
            state_rows = torch.empty((self.rows,), dtype=torch.int64, device=device)
            lengths = torch.empty((self.rows,), dtype=torch.int32, device=device)
            request = torch.empty((self.tokens,), dtype=torch.int64, device=device)
            token_positions = torch.empty((self.tokens,), dtype=torch.int64, device=device)
            live_counts = torch.empty((2,), dtype=torch.int32, device=device)
            safe_slots = torch.empty((self.rows,), dtype=torch.int64, device=device)
            steering_out = (
                torch.empty((self.tokens, 1), dtype=torch.float32, device=device)
                if self._has_steering
                else token_positions
            )
            block_r = max(16, triton.next_power_of_2(self.rows))
            log2_r = block_r.bit_length() - 1
            use_pdl = _supports_pdl(device)
            if self.rows <= 64 and self.tokens <= 96:
                torch.library.wrap_triton(_paged_batch_begin_decode_meta_kernel)[(1,)](
                    active,
                    b.row_slot_ids,
                    b.request_state_rows,
                    pending_tokens,
                    positions,
                    b.live_rows,
                    positions if not self._has_steering else steering_scales,
                    token_ids,
                    sample_indices_rows,
                    query_start_loc,
                    state_rows,
                    lengths,
                    request,
                    token_positions,
                    live_counts,
                    steering_out,
                    safe_slots,
                    b.request_state_rows.stride(0),
                    ROWS=self.rows,
                    TOKENS=self.tokens,
                    CAP=r.capacity,
                    BLOCK_R=block_r,
                    BLOCK_T=max(16, triton.next_power_of_2(self.tokens)),
                    HAS_STEERING=self._has_steering,
                    LOG2_R=log2_r,
                    USE_PDL=use_pdl,
                    num_warps=1,
                    launch_pdl=use_pdl,
                )
            else:
                torch.library.wrap_triton(_paged_batch_begin_decode_rows_kernel)[(1,)](
                    active,
                    b.row_slot_ids,
                    b.request_state_rows,
                    b.live_rows,
                    sample_indices_rows,
                    query_start_loc,
                    state_rows,
                    lengths,
                    live_counts,
                    safe_slots,
                    b.request_state_rows.stride(0),
                    ROWS=self.rows,
                    CAP=r.capacity,
                    BLOCK_R=block_r,
                    USE_PDL=use_pdl,
                    num_warps=1 if block_r <= 256 else 4,
                    launch_pdl=use_pdl,
                )
                torch.library.wrap_triton(_paged_batch_begin_decode_tokens_kernel)[(triton.cdiv(self.tokens, 256),)](
                    query_start_loc,
                    live_counts,
                    pending_tokens,
                    positions,
                    positions if not self._has_steering else steering_scales,
                    token_ids,
                    request,
                    token_positions,
                    steering_out,
                    ROWS=self.rows,
                    TOKENS=self.tokens,
                    BLOCK_R=block_r,
                    LOG2_R=log2_r,
                    BLOCK_T=256,
                    HAS_STEERING=self._has_steering,
                    USE_PDL=use_pdl,
                    num_warps=4,
                    launch_pdl=use_pdl,
                )
            pages = torch.empty((self.rows, blocks), dtype=torch.int32, device=device)
            token_pages = (
                torch.empty((self.tokens, blocks), dtype=torch.int32, device=device) if self.rows > 1 else pages
            )
            grid_rows = self.rows + (self.tokens if self.rows > 1 else 0)
            block_b = 512 if blocks >= 512 else 256
            torch.library.wrap_triton(_metadata_pack_pages_kernel)[(triton.cdiv(blocks, block_b), grid_rows)](
                b.page_tables,
                safe_slots,
                active,
                request,
                pages,
                token_pages,
                b.page_tables.stride(0),
                BLOCKS=blocks,
                ROWS=self.rows,
                HAS_ROW_INDICES=True,
                HAS_ACTIVE_MASK=True,
                WRITE_TOKEN_PAGES=self.rows > 1,
                BLOCK_B=block_b,
                USE_PDL=use_pdl,
                num_warps=4,
                launch_pdl=use_pdl,
            )
            if self.rows == 1:
                pages = torch.ops.flare.snapshot(pages)
                token_pages = pages.expand(self.tokens, -1)
            return Metadata(
                token_ids,
                sample_indices_rows.expand(self.sample_count),
                query_start_loc,
                state_rows,
                positions,
                lengths,
                request,
                token_positions,
                pages,
                token_pages,
                live_counts,
                self.max_query_tokens,
                steering_scale=steering_out if self._has_steering else None,
            ), None
        active = active.bool()
        slots = b.row_slot_ids[: self.rows].long().clamp(0, r.capacity - 1)
        raw_lengths = (
            b.query_lengths[: self.rows]
            if self.mode == "prefill"
            else torch.ones((self.rows,), dtype=torch.int32, device=device)
        )
        lengths = torch.where(active, raw_lengths, 0)
        ends = lengths.cumsum(0, dtype=torch.int32)
        starts = ends - lengths
        offsets = torch.arange(self.tokens, device=device)
        request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=self.rows - 1)
        live = offsets < ends[-1]
        blocks = b.page_tables.shape[1]
        grid_rows = self.rows + (self.tokens if self.rows > 1 else 0)
        if (
            device.type == "cuda"
            and blocks > 0
            and grid_rows <= 65535
            and b.page_tables.stride(1) == 1
            and b.page_tables.dtype == torch.int32
        ):
            pages = torch.empty((self.rows, blocks), dtype=torch.int32, device=device)
            token_pages = (
                torch.empty((self.tokens, blocks), dtype=torch.int32, device=device)
                if self.rows > 1
                else pages
            )
            block_b = 512 if blocks >= 512 else 256
            use_pdl = _supports_pdl(device)
            torch.library.wrap_triton(_metadata_pack_pages_kernel)[(triton.cdiv(blocks, block_b), grid_rows)](
                b.page_tables,
                slots.contiguous(),
                active.contiguous(),
                request.contiguous(),
                pages,
                token_pages,
                b.page_tables.stride(0),
                BLOCKS=blocks,
                ROWS=self.rows,
                HAS_ROW_INDICES=True,
                HAS_ACTIVE_MASK=True,
                WRITE_TOKEN_PAGES=self.rows > 1,
                BLOCK_B=block_b,
                USE_PDL=use_pdl,
                num_warps=4,
                launch_pdl=use_pdl,
            )
            if self.rows == 1:
                pages = torch.ops.flare.snapshot(pages)
                token_pages = pages.expand(self.tokens, -1)
        else:
            pages = torch.where(active[:, None], b.page_tables[slots], -1)
            if pages.is_cuda:
                pages = torch.ops.flare.snapshot(pages)
            token_pages = pages.expand(self.tokens, -1) if self.rows == 1 else pages[request]
            if self.rows > 1 and token_pages.is_cuda:
                token_pages = torch.ops.flare.snapshot(token_pages)
        within = offsets - starts[request]
        source_offsets = None
        if self.mode == "prefill":
            if self.rows > 1:
                row_ids = torch.arange(self.rows, device=device)
                source_lengths = torch.where(row_ids < b.live_rows, raw_lengths.long().clamp_min(0), 0)
                source_starts = source_lengths.cumsum(0) - source_lengths
                source_offsets = (source_starts[request] + within).clamp(0, self.tokens - 1)
                tokens = b.token_ids[source_offsets]
            else:
                tokens = b.token_ids[: self.tokens]
        else:
            tokens = pending_tokens[request]
        token_positions = torch.where(live, positions[request] + within, -1)
        if self._has_steering:
            if steering_scales is None:
                raise ValueError("steering metadata requires submission-row steering scales")
            steering_scale = gather_token_steering_scale(steering_scales, request, token_positions >= 0)
        else:
            steering_scale = None
        metadata = Metadata(
            torch.where(live, tokens, 0),
            (ends - 1).clamp(0, self.tokens - 1).to(torch.int64).expand(self.sample_count),
            torch.cat((torch.zeros(1, dtype=torch.int32, device=ends.device), ends)),
            torch.where(active, b.request_state_rows[slots, 0], 0),
            positions,
            lengths,
            request,
            token_positions,
            pages,
            token_pages,
            torch.cat((ends[-1:], b.live_rows.clamp(0, self.rows))),
            self.max_query_tokens,
            steering_scale=steering_scale,
        )
        return metadata, source_offsets

    def begin(self, totals, *, present, inputs=None):
        return self._begin(totals, present=present, inputs=inputs)[0]

    def finish(self, metadata, *, inputs=None):
        if inputs is None:
            self.token_state.consume(metadata.token_ids, metadata.query_start_loc)
        else:
            self.token_state.consume(
                metadata.token_ids,
                metadata.query_start_loc,
                row_slot_ids=inputs.row_slot_ids[: self.rows],
                row_generations=inputs.row_generations[: self.rows],
                live_rows=inputs.live_rows,
            )


class RotaryBatch(PreparedBatch):
    """Packed metadata for a pool whose layout declares a rotary offset region.

    Prefill takes per-axis rotary positions from the uploaded prompt positions and
    commits each request's offset to its continuation row. Decode rotates at the
    token index plus that offset.
    """

    def __init__(self, inputs, requests, metadata, *, pool, **options):
        super().__init__(inputs, requests, metadata, pool=pool, **options)
        self.rotary_offset = rotary_offset_region(pool)
        if (self.rotary_offset is None or self.rotary_offset.shape[1:] != (1,)
                or self.rotary_offset.dtype != torch.int64):
            raise ValueError("three-axis batches require one int64 rotary offset per continuation row")
        if self.mode == "prefill" and not isinstance(inputs, RotaryBatchInputs):
            raise ValueError("three-axis prefill requires uploaded prompt positions")

    def begin(self, totals, *, present, inputs=None):
        b = self.inputs if inputs is None else inputs
        if b is None:
            raise ValueError("dynamic rotary batch requires runtime inputs")
        metadata, source_offsets = self._begin(totals, present=present, inputs=inputs)
        if self.mode == "prefill":
            live = torch.arange(self.tokens, device=metadata.positions.device) < metadata.live_counts[0]
            uploaded = (
                b.prefill_positions[: self.tokens]
                if source_offsets is None
                else b.prefill_positions[source_offsets]
            )
            rope = torch.where(live[:, None], uploaded, -1)
        else:
            # `state_rows` is zero for rows that are inactive or failed validation.
            offset = gather_rotary_offset(self.rotary_offset, metadata.state_rows)
            logical = metadata.positions
            rope = torch.where(logical >= 0, logical + offset[metadata.requests], -1)[:, None]
        return replace(metadata, rotary_positions=rope)

    def finish(self, metadata, *, inputs=None):
        if self.mode == "prefill":
            self.commit_rotary(metadata)
        super().finish(metadata, inputs=inputs)

    def commit_rotary(self, metadata):
        """Continue each request's rotary positions past the prompt's largest axis.

        Text continues at the token index, so its offset stays zero. Image
        positions occupy a rectangular grid; the next token continues from the
        largest axis position plus one.
        """
        if metadata.rotary_positions is None:
            raise ValueError("committing rotary offsets requires per-axis prompt positions")
        offsets = torch.arange(metadata.token_ids.numel(), device=metadata.starts.device)
        live = offsets < metadata.live_counts[0]
        if metadata.starts.numel() == 1:
            maximum = torch.where(live[:, None], metadata.rotary_positions, -1).max()
        else:
            row_max = torch.where(live[:, None], metadata.rotary_positions, -1).amax(dim=1)
            row_ids = torch.arange(metadata.starts.numel(), device=metadata.starts.device)
            maximum = torch.where(
                live[:, None] & (metadata.requests[:, None] == row_ids[None, :]),
                row_max[:, None],
                -1,
            ).amax(dim=0)
        previous = gather_rotary_offset(self.rotary_offset, metadata.state_rows)
        endpoint = metadata.starts + metadata.lengths
        delta = torch.maximum(metadata.starts + previous, maximum + 1) - endpoint
        scatter_rows(
            delta[:, None], metadata.state_rows, self.rotary_offset, metadata.lengths > 0,
            memory_capacity=self.pool.memory_capacity,
        )


def prepare_batch(inputs, requests, metadata, *, pool, **options):
    """The batch for ``pool``: a `RotaryBatch` when its layout declares a rotary offset region."""
    batch = RotaryBatch if rotary_offset_region(pool) is not None else PreparedBatch
    return batch(inputs, requests, metadata, pool=pool, **options)

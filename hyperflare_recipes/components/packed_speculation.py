# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One captured proposal, bounded causal allocation, and target commit.

The host supplies immutable per-request prefix ceilings and reserves their cache
extents before submission. Only the admitted lengths are device-owned; the
cohort, physical target capacity, page tables, and request epochs cannot change
inside the round.
"""

from dataclasses import dataclass, field, replace

import torch
import triton
import triton.language as tl

from .causal_prefix import PreparedCausalPrefixAllocation
from hyperflare_recipes.components.collectives import PreparedAllReduce, PreparedBroadcast
from .paged_batch import pack_engram_metadata
from .parallel_draft import DraftProposalState
from .shortlist_topk import _supports_pdl
from .split_draft import PreparedDraftConfidence
from .split_verify_limits import split_verify_limit_geometry

_MISSING = object()


def _reduction_num_warps(block_size: int) -> int:
    if block_size <= 64:
        return 1
    if block_size <= 256:
        return 2
    return 4


@triton.jit
def _packed_round_prologue_kernel(
    RowSlotIds,
    RowGenerations,
    LiveRows,
    ReqGeneration,
    ReqStatus,
    PrefixLimits,
    SlotsOut,
    SubmittedOut,
    QueryLengthsOut,
    B: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK_B: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Multi-CTA single-warp fused packed-round prologue (0 B SM120 stack)."""
    row = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    in_b = row < B
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    slot = tl.load(RowSlotIds + row, mask=in_b, other=-1).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    in_cap = (slot >= 0) & (slot < CAPACITY)
    row_gen = tl.load(RowGenerations + row, mask=in_b, other=0).to(tl.int64)
    req_gen = tl.load(ReqGeneration + safe, mask=in_b & in_cap, other=-1).to(tl.int64)
    req_st = tl.load(ReqStatus + safe, mask=in_b & in_cap, other=0)
    terminal = in_cap & (row_gen == req_gen) & ((req_st == 2) | (req_st == 3))
    live = tl.load(LiveRows).to(tl.int64)
    submitted = (row.to(tl.int64) < live) & (~terminal)
    prefix_lim = tl.load(PrefixLimits + row, mask=in_b, other=0)
    tl.store(SlotsOut + row, slot, mask=in_b)
    tl.store(SubmittedOut + row, submitted, mask=in_b)
    tl.store(QueryLengthsOut + row, prefix_lim, mask=in_b)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _exclude_errored_submitted_kernel(
    SubmittedIn,
    RowSlotIds,
    RowGenerations,
    ReqGeneration,
    ReqStatus,
    SubmittedOut,
    B: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK_B: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Multi-CTA single-warp post-proposal filter excluding errored slots from submitted."""
    row = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    in_b = row < B
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    sub = tl.load(SubmittedIn + row, mask=in_b, other=0) != 0
    slot = tl.load(RowSlotIds + row, mask=in_b, other=-1).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    in_cap = (slot >= 0) & (slot < CAPACITY)
    row_gen = tl.load(RowGenerations + row, mask=in_b, other=0).to(tl.int64)
    req_gen = tl.load(ReqGeneration + safe, mask=in_b & in_cap, other=-1).to(tl.int64)
    req_st = tl.load(ReqStatus + safe, mask=in_b & in_cap, other=0)
    errored = in_cap & (row_gen == req_gen) & (req_st == 3)
    tl.store(SubmittedOut + row, sub & (~errored), mask=in_b)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _build_validation_buf_kernel(
    Admitted,
    Out,
    B: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK_CAP: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Multi-CTA build of [2, CAP] BF16 validation buffer (replaces memset + copy_, 0 B stack)."""
    col = tl.program_id(0) * BLOCK_CAP + tl.arange(0, BLOCK_CAP)
    in_cap = col < CAP
    in_b = col < B
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    adm = tl.load(Admitted + col, mask=in_b, other=0) != 0
    val0 = tl.where(in_b & adm, 1.0, 0.0).to(tl.bfloat16)
    z = tl.full((BLOCK_CAP,), 0.0, tl.bfloat16)
    tl.store(Out + col, val0, mask=in_cap)
    tl.store(Out + CAP + col, z, mask=in_cap)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _apply_validation_agreement_kernel(
    AdmittedIn,
    Submitted,
    AgreementRow,
    QueryLengths,
    AdmittedOut,
    B: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK_B: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Single-CTA fused validation agreement & query_lengths mask (0 B SM120 stack)."""
    row = tl.arange(0, BLOCK_B)
    in_b = row < B
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    adm = tl.load(AdmittedIn + row, mask=in_b, other=0) != 0
    sub = tl.load(Submitted + row, mask=in_b, other=0) != 0
    agr = tl.load(AgreementRow + row, mask=in_b, other=0.0).to(tl.float32)
    bad = in_b & sub & (agr != float(WORLD))
    all_ok = tl.sum(bad.to(tl.int32), 0) == 0
    new_adm = adm & all_ok
    qlen = tl.load(QueryLengths + row, mask=in_b, other=0)
    tl.store(AdmittedOut + row, new_adm, mask=in_b)
    tl.store(QueryLengths + row, tl.where(new_adm, qlen, 0), mask=in_b)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _apply_single_rank_validation_kernel(
    AdmittedIn,
    Submitted,
    QueryLengths,
    AdmittedOut,
    B: tl.constexpr,
    BLOCK_B: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Single-CTA fused single-rank validation agreement & query_lengths mask (0 B SM120 stack).

    With ``world == 1`` the validation all-reduce returns the rank's own admitted
    vector, so agreement over all submitted rows is exactly ``all(sub -> adm)``.
    Reading ``AdmittedIn`` directly avoids building the ``[2, cap]`` BF16 buffer and
    its single-rank ``copy_`` before applying the same admitted/query-length mask.
    """
    row = tl.arange(0, BLOCK_B)
    in_b = row < B
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    adm = tl.load(AdmittedIn + row, mask=in_b, other=0) != 0
    sub = tl.load(Submitted + row, mask=in_b, other=0) != 0
    bad = in_b & sub & (~adm)
    all_ok = tl.sum(bad.to(tl.int32), 0) == 0
    new_adm = adm & all_ok
    qlen = tl.load(QueryLengths + row, mask=in_b, other=0)
    tl.store(AdmittedOut + row, new_adm, mask=in_b)
    tl.store(QueryLengths + row, tl.where(new_adm, qlen, 0), mask=in_b)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _mask_and_publish_confidence_kernel(
    ConfIn,
    Active,
    Submitted,
    Frame,
    ConfOut,
    ValidOut,
    ConfFrameOut,
    CONF_STRIDE,
    B: tl.constexpr,
    D: tl.constexpr,
    CAP: tl.constexpr,
    OUT_D: tl.constexpr,
    BLOCK_CAP: tl.constexpr,
    COMPUTE_VALID: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    row = (tl.program_id(0) * BLOCK_CAP + tl.arange(0, BLOCK_CAP)).to(tl.int64)
    in_cap = row < CAP
    in_b = row < B
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    sub = tl.load(Submitted + row, mask=in_b, other=0) != 0
    ok = tl.load(Active + row, mask=in_b, other=0) != 0
    frame = tl.load(Frame).to(tl.int64)
    frame_base = ConfFrameOut + frame * (CAP * OUT_D)
    for c in tl.static_range(OUT_D):
        if c < D:
            val = tl.load(ConfIn + row * CONF_STRIDE + c, mask=in_b, other=0.0)
            if COMPUTE_VALID:
                ok &= (val >= 0.0) & (val <= 1.0)
            masked = tl.where(sub, val, 0.0)
            tl.store(ConfOut + row * D + c, masked, mask=in_b)
            tl.store(frame_base + row * OUT_D + c, tl.where(in_b, masked, 0.0), mask=in_cap)
        else:
            tl.store(frame_base + row * OUT_D + c, 0.0, mask=in_cap)
    if COMPUTE_VALID:
        tl.store(ValidOut + row, ok, mask=in_b)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _publish_split_proposal_cohort_kernel(
    BeforeIn,
    ActiveIn,
    SlotsIn,
    GensIn,
    SubmittedIn,
    SourceValidIn,
    LiveRowsIn,
    RotaryIn,
    ConfIn,
    StBefore,
    StActive,
    StSlots,
    StGens,
    StSubmitted,
    StSourceValid,
    StLiveRows,
    StProposalBatch,
    StRotary,
    StConf,
    CandidatesIn,
    DraftsIn,
    ValidIn,
    StCandidates,
    StDrafts,
    StValid,
    ST_CONF_STRIDE,
    ST_CANDIDATES_STRIDE,
    ST_DRAFTS_STRIDE,
    ST_VALID_STRIDE,
    B: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    BLOCK_B: tl.constexpr,
    HAS_ROTARY_DST: tl.constexpr,
    HAS_ROTARY_SRC: tl.constexpr,
    COPY_CONF: tl.constexpr,
    COPY_DRAFTS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Multi-CTA fused publication of split-proposal cohort vectors and replay stamps."""
    pid = tl.program_id(0)
    row = (pid * BLOCK_B + tl.arange(0, BLOCK_B)).to(tl.int64)
    in_b = row < B
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    tl.store(StBefore + row, tl.load(BeforeIn + row, mask=in_b, other=0).to(tl.int64), mask=in_b)
    tl.store(StActive + row, tl.load(ActiveIn + row, mask=in_b, other=0) != 0, mask=in_b)
    tl.store(StSlots + row, tl.load(SlotsIn + row, mask=in_b, other=0).to(tl.int64), mask=in_b)
    tl.store(StGens + row, tl.load(GensIn + row, mask=in_b, other=0).to(tl.int64), mask=in_b)
    tl.store(StSubmitted + row, tl.load(SubmittedIn + row, mask=in_b, other=0) != 0, mask=in_b)
    tl.store(StSourceValid + row, tl.load(SourceValidIn + row, mask=in_b, other=0) != 0, mask=in_b)
    if HAS_ROTARY_DST:
        if HAS_ROTARY_SRC:
            rot = tl.load(RotaryIn + row, mask=in_b, other=0).to(tl.int64)
        else:
            rot = tl.zeros((BLOCK_B,), dtype=tl.int64)
        tl.store(StRotary + row, rot, mask=in_b)
    if COPY_CONF:
        for c in tl.static_range(D):
            val = tl.load(ConfIn + row * D + c, mask=in_b, other=0.0)
            tl.store(StConf + row * ST_CONF_STRIDE + c, val, mask=in_b)
    row_i64 = row.to(tl.int64)
    for c in tl.static_range(W):
        candidate = tl.load(CandidatesIn + row_i64 * W + c, mask=in_b, other=0).to(tl.int64)
        tl.store(StCandidates + row_i64 * ST_CANDIDATES_STRIDE + c, candidate, mask=in_b)
    if COPY_DRAFTS:
        for c in tl.static_range(D):
            draft = tl.load(DraftsIn + row_i64 * D + c, mask=in_b, other=0).to(tl.int64)
            tl.store(StDrafts + row_i64 * ST_DRAFTS_STRIDE + c, draft, mask=in_b)
    for c in tl.static_range(D):
        valid = tl.load(ValidIn + row_i64 * D + c, mask=in_b, other=0) != 0
        tl.store(StValid + row_i64 * ST_VALID_STRIDE + c, valid, mask=in_b)
    if pid == 0:
        live_val = tl.load(LiveRowsIn).to(tl.int32)
        tl.store(StLiveRows, live_val)
        tl.store(StProposalBatch, tl.full((), B, tl.int32))
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _split_verify_cohort_prologue_kernel(
    RowSlotIds,
    RowGens,
    LiveRows,
    ReqGen,
    ReqStatus,
    StProposalBatch,
    StLiveRows,
    StSubmitted,
    StSlots,
    StGens,
    StSourceValid,
    RawLimits,
    SlotsOut,
    SubmittedOut,
    SourceValidOut,
    AllocLimitsOut,
    B: tl.constexpr,
    CAPACITY: tl.constexpr,
    PROPOSAL_WIDTH: tl.constexpr,
    TARGET_WIDTH: tl.constexpr,
    BLOCK_B: tl.constexpr,
    CLAMP_LIMITS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Single-CTA fused split-verify cohort check, proposal_batch clear, and prefix-limit clamp."""
    row = tl.arange(0, BLOCK_B)
    in_b = row < B
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    cur_slots = tl.load(RowSlotIds + row, mask=in_b, other=-1).to(tl.int64)
    cur_gens = tl.load(RowGens + row, mask=in_b, other=0).to(tl.int64)
    cur_live = tl.load(LiveRows).to(tl.int64)
    active_rows = in_b & (row.to(tl.int64) < cur_live)
    safe = tl.minimum(tl.maximum(cur_slots, 0), CAPACITY - 1)
    in_cap = (cur_slots >= 0) & (cur_slots < CAPACITY)
    req_gen = tl.load(ReqGen + safe, mask=in_b & in_cap, other=-1).to(tl.int64)
    req_st = tl.load(ReqStatus + safe, mask=in_b & in_cap, other=0)
    terminal = in_cap & (cur_gens == req_gen) & ((req_st == 2) | (req_st == 3))
    cur_submitted = active_rows & (~terminal)

    prop_batch = tl.load(StProposalBatch).to(tl.int64)
    st_live = tl.load(StLiveRows).to(tl.int64)
    st_sub = tl.load(StSubmitted + row, mask=in_b, other=0) != 0
    st_slots = tl.load(StSlots + row, mask=in_b, other=-1).to(tl.int64)
    st_gens = tl.load(StGens + row, mask=in_b, other=0).to(tl.int64)
    st_sv = tl.load(StSourceValid + row, mask=in_b, other=0) != 0

    row_bad = in_b & (
        (st_sub != cur_submitted)
        | (active_rows & ((st_slots != cur_slots) | (st_gens != cur_gens)))
    )
    cohort_match = (prop_batch == B) & (st_live == cur_live) & (tl.sum(row_bad.to(tl.int32), 0) == 0)
    tl.store(StProposalBatch, tl.full((), 0, tl.int32))

    sv = st_sv & cohort_match
    if CLAMP_LIMITS:
        raw_lim = tl.load(RawLimits + row, mask=in_b, other=0)
        sv = sv & (raw_lim <= TARGET_WIDTH)
        alloc_lim = tl.where(raw_lim > PROPOSAL_WIDTH, PROPOSAL_WIDTH, raw_lim).to(raw_lim.dtype)
        tl.store(AllocLimitsOut + row, alloc_lim, mask=in_b)

    tl.store(SlotsOut + row, cur_slots, mask=in_b)
    tl.store(SubmittedOut + row, cur_submitted, mask=in_b)
    tl.store(SourceValidOut + row, sv, mask=in_b)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _split_verify_sa_grant_kernel(
    Admitted,
    PrefixLimits,
    QueryLengths,
    SaDrafts,
    SaLens,
    SrcCandidates,
    SrcDrafts,
    SrcValid,
    OutCandidates,
    OutDrafts,
    OutValid,
    B: tl.constexpr,
    SA_EXT_D: tl.constexpr,
    SA_EXT_STRIDE: tl.constexpr,
    PROP_W: tl.constexpr,
    PROP_D: tl.constexpr,
    TARGET_W: tl.constexpr,
    TARGET_D: tl.constexpr,
    CAND_STRIDE: tl.constexpr,
    DRAFT_STRIDE: tl.constexpr,
    VALID_STRIDE: tl.constexpr,
    TARGET_CAP: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_B: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Single-CTA fused SA grant, token validation, and extended proposal copy."""
    row = tl.arange(0, BLOCK_B)
    in_b = row < B
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    adm = tl.load(Admitted + row, mask=in_b, other=0) != 0
    raw_ql = tl.load(QueryLengths + row, mask=in_b, other=0)
    cur_ql = raw_ql.to(tl.int64)
    pref_lim = tl.load(PrefixLimits + row, mask=in_b, other=0).to(tl.int64)
    raw_sa_len = tl.load(SaLens + row, mask=in_b, other=0).to(tl.int64)
    sa_len = tl.minimum(tl.maximum(raw_sa_len, 0), SA_EXT_D)

    lim_extra = tl.minimum(tl.maximum(pref_lim - PROP_W, 0), SA_EXT_D)
    want_extra = tl.where(in_b & adm & (cur_ql == PROP_W), tl.minimum(lim_extra, sa_len), 0).to(tl.int32)
    used_cap = tl.sum(tl.where(in_b, cur_ql, 0), axis=0)
    rem_cap = tl.maximum(TARGET_CAP - used_cap, 0)
    cum_extra = tl.cumsum(want_extra, axis=0)
    prev_extra = cum_extra - want_extra
    grant_extra = tl.minimum(want_extra.to(tl.int64), tl.maximum(rem_cap - prev_extra.to(tl.int64), 0))
    tl.store(QueryLengths + row, (cur_ql + grant_extra).to(raw_ql.dtype), mask=in_b)

    row_i64 = row.to(tl.int64)
    for c in tl.static_range(PROP_W):
        cand = tl.load(SrcCandidates + row_i64 * CAND_STRIDE + c, mask=in_b, other=0).to(tl.int64)
        tl.store(OutCandidates + row_i64 * TARGET_W + c, cand, mask=in_b)
    for c in tl.static_range(PROP_D):
        draft = tl.load(SrcDrafts + row_i64 * DRAFT_STRIDE + c, mask=in_b, other=0).to(tl.int64)
        tl.store(OutDrafts + row_i64 * TARGET_D + c, draft, mask=in_b)
        ok = tl.load(SrcValid + row_i64 * VALID_STRIDE + c, mask=in_b, other=0) != 0
        tl.store(OutValid + row_i64 * TARGET_D + c, ok, mask=in_b)
    for c in tl.static_range(SA_EXT_D):
        used = c < sa_len
        d_tok = tl.load(SaDrafts + row_i64 * SA_EXT_STRIDE + c, mask=in_b, other=0).to(tl.int64)
        ok = (~used) | ((d_tok >= 0) & (d_tok < VOCAB_SIZE))
        safe_tok = tl.where(used, tl.minimum(tl.maximum(d_tok, 0), VOCAB_SIZE - 1), 0).to(tl.int64)
        tl.store(OutCandidates + row_i64 * TARGET_W + PROP_W + c, safe_tok, mask=in_b)
        tl.store(OutDrafts + row_i64 * TARGET_D + PROP_D + c, safe_tok, mask=in_b)
        tl.store(OutValid + row_i64 * TARGET_D + PROP_D + c, ok, mask=in_b)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _can_defer_early_embed_prefetch(source) -> bool:
    """Return True only when source has an active early-embed prefetcher to defer."""
    if not callable(getattr(source, "run_deferred_early_embed_prefetch", None)):
        return False
    prefetcher = getattr(source, "_early_embed_prefetcher", _MISSING)
    if prefetcher is not _MISSING:
        return prefetcher is not None
    return True


_PACK_PROPOSAL_MAX_W = 32
_PACK_PROPOSAL_MAX_D = 32


@triton.jit(do_not_specialize=("cand_stride", "draft_stride", "valid_stride", "conf_stride"))
def _pack_proposal_tensors_kernel(
    ActiveIn,
    Admitted,
    CandIn,
    DraftIn,
    ValidIn,
    ConfIn,
    ActiveOut,
    CandOut,
    DraftOut,
    ValidOut,
    ConfOut,
    cand_stride,
    draft_stride,
    valid_stride,
    conf_stride,
    B: tl.constexpr,
    SRC_W: tl.constexpr,
    DST_W: tl.constexpr,
    SRC_D: tl.constexpr,
    SRC_CONF_D: tl.constexpr,
    DST_D: tl.constexpr,
    BLOCK_B: tl.constexpr,
    COPY_CAND: tl.constexpr,
    COPY_DRAFTS: tl.constexpr,
    COPY_VALID: tl.constexpr,
    COPY_CONF: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Multi-CTA fused proposal slice/pad of candidates/drafts/valid/confidence + active & admitted."""
    pid = tl.program_id(0)
    row = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    in_b = row < B
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row_i64 = row.to(tl.int64)
    act = (tl.load(ActiveIn + row_i64, mask=in_b, other=0) != 0) & (
        tl.load(Admitted + row_i64, mask=in_b, other=0) != 0
    )
    tl.store(ActiveOut + row_i64, act, mask=in_b)

    if COPY_CAND:
        c_stride = tl.full((), 0, tl.int64) + cand_stride
        for c in tl.static_range(DST_W):
            if c < SRC_W:
                val = tl.load(CandIn + row_i64 * c_stride + c, mask=in_b, other=0).to(tl.int64)
            else:
                val = tl.zeros((BLOCK_B,), dtype=tl.int64)
            tl.store(CandOut + row_i64 * DST_W + c, val, mask=in_b)

    if COPY_DRAFTS:
        d_stride = tl.full((), 0, tl.int64) + draft_stride
        for c in tl.static_range(DST_D):
            if c < SRC_D:
                val = tl.load(DraftIn + row_i64 * d_stride + c, mask=in_b, other=0).to(tl.int64)
            else:
                val = tl.zeros((BLOCK_B,), dtype=tl.int64)
            tl.store(DraftOut + row_i64 * DST_D + c, val, mask=in_b)

    if COPY_VALID:
        v_stride = tl.full((), 0, tl.int64) + valid_stride
        for c in tl.static_range(DST_D):
            if c < SRC_D:
                val = tl.load(ValidIn + row_i64 * v_stride + c, mask=in_b, other=0) != 0
            else:
                val = tl.zeros((BLOCK_B,), dtype=tl.int8) != 0
            tl.store(ValidOut + row_i64 * DST_D + c, val, mask=in_b)

    if COPY_CONF:
        f_stride = tl.full((), 0, tl.int64) + conf_stride
        for c in tl.static_range(DST_D):
            if c < SRC_CONF_D:
                val = tl.load(ConfIn + row_i64 * f_stride + c, mask=in_b, other=0.0).to(tl.float32)
            else:
                val = tl.zeros((BLOCK_B,), dtype=tl.float32)
            tl.store(ConfOut + row_i64 * DST_D + c, val, mask=in_b)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _can_fuse_pack_proposal_tensors(
    active_in,
    admitted,
    cand_src,
    draft_src,
    valid_src,
    conf_src,
    *,
    dst_w: int,
    dst_d: int,
    allow_fuse: bool,
) -> bool:
    """Return whether proposal slice/pad + ``active & admitted`` fits the fused Triton kernel."""
    if not allow_fuse:
        return False
    tensors = (active_in, admitted, cand_src, draft_src, valid_src, conf_src)
    if not all(isinstance(t, torch.Tensor) and t.is_cuda for t in tensors):
        return False
    device = active_in.device
    if any(t.device != device for t in tensors[1:]):
        return False
    if active_in.ndim != 1 or admitted.ndim != 1:
        return False
    batch = active_in.shape[0]
    if not (0 < batch <= 1024 and admitted.shape == (batch,)):
        return False
    if active_in.dtype != torch.bool or admitted.dtype != torch.bool:
        return False
    if not (
        active_in.is_contiguous()
        and admitted.is_contiguous()
        and (batch <= 1 or (active_in.stride(0) == 1 and admitted.stride(0) == 1))
    ):
        return False
    if not (0 < dst_w <= _PACK_PROPOSAL_MAX_W and 0 <= dst_d <= _PACK_PROPOSAL_MAX_D):
        return False
    if any(t.ndim != 2 or t.shape[0] != batch for t in (cand_src, draft_src, valid_src, conf_src)):
        return False
    if (
        cand_src.dtype != torch.int64
        or draft_src.dtype != torch.int64
        or valid_src.dtype != torch.bool
        or conf_src.dtype != torch.float32
    ):
        return False
    src_w = cand_src.shape[1]
    src_d = draft_src.shape[1]
    src_conf_d = conf_src.shape[1]
    if not (
        0 < src_w <= _PACK_PROPOSAL_MAX_W
        and 0 <= src_d <= _PACK_PROPOSAL_MAX_D
        and 0 <= src_conf_d <= _PACK_PROPOSAL_MAX_D
    ):
        return False
    if valid_src.shape[1] != src_d:
        return False
    for t in (cand_src, draft_src, valid_src, conf_src):
        if t.shape[1] > 0 and (t.stride(1) != 1 or t.stride(0) < t.shape[1]):
            return False
    return True


def _slice_or_pad_2d(tensor: torch.Tensor, dst_cols: int) -> torch.Tensor:
    src_cols = tensor.shape[1]
    if src_cols >= dst_cols:
        return tensor[:, :dst_cols].contiguous()
    return torch.nn.functional.pad(tensor, (0, dst_cols - src_cols))


def _pack_proposal_tensors(
    active_in,
    admitted,
    cand_src,
    draft_src,
    valid_src,
    conf_src,
    *,
    dst_w: int,
    dst_d: int,
    allow_fuse: bool,
    use_pdl: bool,
):
    """Slice or zero-pad proposal tensors and compute ``active_in & admitted`` in one kernel on CUDA."""
    if _can_fuse_pack_proposal_tensors(
        active_in, admitted, cand_src, draft_src, valid_src, conf_src,
        dst_w=dst_w, dst_d=dst_d, allow_fuse=allow_fuse,
    ):
        batch = int(active_in.shape[0])
        src_w = int(cand_src.shape[1])
        src_d = int(draft_src.shape[1])
        src_conf_d = int(conf_src.shape[1])
        cand_view = cand_src[:, :dst_w] if src_w >= dst_w else None
        draft_view = draft_src[:, :dst_d] if src_d >= dst_d else None
        valid_view = valid_src[:, :dst_d] if src_d >= dst_d else None
        conf_view = conf_src[:, :dst_d] if src_conf_d >= dst_d else None
        copy_cand = cand_view is None or not cand_view.is_contiguous()
        copy_drafts = dst_d > 0 and (draft_view is None or not draft_view.is_contiguous())
        copy_valid = dst_d > 0 and (valid_view is None or not valid_view.is_contiguous())
        copy_conf = dst_d > 0 and (conf_view is None or not conf_view.is_contiguous())
        if not (copy_cand or copy_drafts or copy_valid or copy_conf):
            return (
                active_in & admitted,
                cand_view,
                draft_view,
                valid_view,
                conf_view,
            )
        device = active_in.device
        active_out = torch.empty((batch,), dtype=torch.bool, device=device)
        cand_out = torch.empty((batch, dst_w), dtype=torch.int64, device=device) if copy_cand else cand_view
        draft_out = torch.empty((batch, dst_d), dtype=torch.int64, device=device) if copy_drafts else draft_view
        valid_out = torch.empty((batch, dst_d), dtype=torch.bool, device=device) if copy_valid else valid_view
        conf_out = torch.empty((batch, dst_d), dtype=torch.float32, device=device) if copy_conf else conf_view
        block_b = min(64, max(16, triton.next_power_of_2(batch)))
        num_warps = 1 if (dst_w <= 8 and dst_d <= 8) else 2
        torch.library.wrap_triton(_pack_proposal_tensors_kernel)[(triton.cdiv(batch, block_b),)](
            active_in,
            admitted,
            cand_src,
            draft_src,
            valid_src,
            conf_src,
            active_out,
            cand_out,
            draft_out,
            valid_out,
            conf_out,
            int(cand_src.stride(0)),
            int(draft_src.stride(0)),
            int(valid_src.stride(0)),
            int(conf_src.stride(0)),
            B=batch,
            SRC_W=src_w,
            DST_W=int(dst_w),
            SRC_D=src_d,
            SRC_CONF_D=src_conf_d,
            DST_D=int(dst_d),
            BLOCK_B=block_b,
            COPY_CAND=copy_cand,
            COPY_DRAFTS=copy_drafts,
            COPY_VALID=copy_valid,
            COPY_CONF=copy_conf,
            USE_PDL=use_pdl,
            num_warps=num_warps,
            launch_pdl=use_pdl,
        )
        return active_out, cand_out, draft_out, valid_out, conf_out

    return (
        active_in & admitted,
        _slice_or_pad_2d(cand_src, dst_w),
        _slice_or_pad_2d(draft_src, dst_d),
        _slice_or_pad_2d(valid_src, dst_d),
        _slice_or_pad_2d(conf_src, dst_d),
    )


def _validate_prefix_limits(owner, batch: int, prefix_limits: torch.Tensor) -> torch.Tensor:
    if (prefix_limits.shape != (owner.requests.capacity,) or prefix_limits.dtype != torch.int32
            or prefix_limits.device != owner.pool.backing.device or not prefix_limits.is_contiguous()):
        raise ValueError("prefix limits must be contiguous int32 values for every request lane")
    query_lengths = owner.inputs.query_lengths[:batch]
    prefix_begin, query_begin = prefix_limits.data_ptr(), query_lengths.data_ptr()
    if (prefix_begin < query_begin + query_lengths.numel() * query_lengths.element_size()
            and query_begin < prefix_begin + prefix_limits.numel() * prefix_limits.element_size()):
        raise ValueError("host prefix limits must not overlap device-owned query lengths")
    return query_lengths


def _validate_confidence_output(owner, width: int, confidence_output: torch.Tensor) -> None:
    if (confidence_output.ndim != 3 or confidence_output.shape[0] != 2
            or confidence_output.shape[1] != owner.requests.capacity or confidence_output.shape[2] < width - 1
            or confidence_output.dtype != torch.float32 or confidence_output.device != owner.pool.backing.device
            or not confidence_output.is_contiguous()):
        raise ValueError("confidence output requires two contiguous FP32 request frames covering draft depth")


class PreparedPackedSpeculativeRound:
    """Compose proposal and target tensors within one captured round."""

    fuse_decode_prologue: bool = False
    early_engram_publish: bool = False

    def __init__(
        self,
        source,
        target,
        prefix_limits,
        confidence_output,
        *,
        name,
        fuse_decode_prologue: bool | None = None,
        early_engram_publish: bool | None = None,
    ):
        s, t = source, target
        if (s.batch != t.batch or s.owner.inputs is not t.owner.inputs
                or s.owner.requests is not t.owner.requests or not 1 < s.width <= t.width):
            raise ValueError("packed rounds require matching proposal and target inputs")
        if (getattr(s, "probability_dtype", torch.float32) != getattr(t, "probability_dtype", torch.float32)
                or (getattr(s, "probability_scale_shape", None) is not None)
                != (getattr(t, "probability_scale_shape", None) is not None)):
            raise ValueError("packed rounds require matching proposal and target probability contracts")
        o, b = s.owner, s.batch
        query_lengths = _validate_prefix_limits(o, b, prefix_limits)
        _validate_confidence_output(o, s.width, confidence_output)
        self.source, self.target, self.prefix_limits = s, t, prefix_limits
        self.confidence_output = confidence_output
        device = o.pool.backing.device
        confidence = torch.empty((b, s.width - 1), dtype=torch.float32, device=device)
        if getattr(o.weights.draft, "confidence_head", None) is not None:
            self.confidence_head = PreparedDraftConfidence(s, o.weights.draft.confidence_head, confidence,
                name=name + ".confidence_head", bias=getattr(o.weights.draft, "confidence_bias", None))
        else:
            if not getattr(s, "distribution_confidence", False):
                raise ValueError("packed GPU verification without a confidence head requires vocabulary-parallel distribution confidence")
            self.confidence_head = None
        validation_input = torch.empty((2, o.requests.capacity), dtype=torch.bfloat16, device=device)
        self.validation_shape = tuple(validation_input.shape)
        self.validation = PreparedAllReduce(validation_input, torch.empty_like(validation_input),
            runtime=o.collectives["runtime"], coordinator=o.collectives["coordinator"],
            session=o.session, name=name + ".allocation_validation").functional(session=o.session)
        self.world = (
            1
            if getattr(self.validation, "single", o.collectives["runtime"] is None)
            else o.weights.shard.world_size
        )
        slots = torch.empty((b,), dtype=torch.int64, device=device)
        submitted, source_valid, admitted = (torch.empty((b,), dtype=torch.bool, device=device) for _ in range(3))
        self.allocator = PreparedCausalPrefixAllocation(confidence, slots, submitted, source_valid,
            prefix_limits[:b], query_lengths, admitted, token_capacity=t.target_token_capacity,
            request_capacity=o.requests.capacity).functional()
        if self.confidence_head is not None:
            runtime = getattr(o, "result_runtime", None)
            if runtime is None:
                runtime = o.collectives["vocabulary_runtime"]
            self.broadcast = PreparedBroadcast((confidence,), runtime=runtime, session=o.session,
                coordinator=o.collectives["coordinator"], name=name + ".confidence").functional(session=o.session)
        else:
            # Vocabulary-parallel distribution confidence is reduced identically on every rank
            # from the gathered softmax summary records, so no rank-0 broadcast is needed.
            self.broadcast = None
        self._can_defer_early_prefetch = _can_defer_early_embed_prefetch(s)
        owner_pol = getattr(o, "policy", None)
        decode_pol = None if owner_pol is None else getattr(owner_pol, "decode", None)
        default_fuse_decode_prologue = bool(getattr(decode_pol, "fuse_decode_prologue", False))
        self.fuse_decode_prologue = (
            bool(fuse_decode_prologue)
            if fuse_decode_prologue is not None
            else default_fuse_decode_prologue
        )
        self.early_engram_publish = (
            bool(early_engram_publish)
            if early_engram_publish is not None
            else default_fuse_decode_prologue
        )

    def _maybe_publish_early_engram(self, proposal, admitted, row_slots, q_lengths):
        if not getattr(self, "early_engram_publish", False):
            return None
        t = self.target
        if not getattr(t, "supports_early_engram_publish", False):
            return None
        decoder = getattr(t, "decoder", None)
        table_requests = None if decoder is None else getattr(decoder, "table_requests", None)
        if table_requests is None:
            return None
        o = self.source.owner
        early_meta = pack_engram_metadata(
            row_slots,
            proposal.active,
            admitted,
            q_lengths,
            o.inputs.request_state_rows,
            proposal.before,
            proposal.candidates,
            o.inputs.live_rows,
            token_capacity=t.target_token_capacity,
            capacity=o.requests.capacity,
            fuse_decode_prologue=bool(getattr(self, "fuse_decode_prologue", False)),
        )
        if getattr(decoder, "defer_l15_engram_publish", False) and hasattr(table_requests, "publish_first_layer"):
            return table_requests.publish_first_layer(early_meta)
        return table_requests(early_meta)

    def __call__(self):
        s, t = self.source, self.target
        o, batch = s.owner, s.batch
        row_slots = o.inputs.row_slot_ids[:batch]
        row_gens = o.inputs.row_generations[:batch]
        prefix_lim = self.prefix_limits[:batch]
        q_lengths = o.inputs.query_lengths[:batch]
        can_fuse_prologue = bool(
            getattr(self, "fuse_decode_prologue", False)
            and row_slots.is_cuda
            and 0 < batch <= 1024
            and row_slots.is_contiguous()
            and row_gens.is_contiguous()
            and prefix_lim.is_contiguous()
            and q_lengths.is_contiguous()
            and o.inputs.live_rows.is_contiguous()
            and o.requests.generation.is_contiguous()
            and o.requests.status.is_contiguous()
        )
        block_b = min(64, max(16, triton.next_power_of_2(batch)))
        red_block_b = max(16, triton.next_power_of_2(batch))
        use_pdl = _supports_pdl(row_slots.device)
        if can_fuse_prologue:
            slots = torch.empty((batch,), dtype=torch.int64, device=row_slots.device)
            submitted = torch.empty((batch,), dtype=torch.bool, device=row_slots.device)
            torch.library.wrap_triton(_packed_round_prologue_kernel)[(triton.cdiv(batch, block_b),)](
                row_slots,
                row_gens,
                o.inputs.live_rows,
                o.requests.generation,
                o.requests.status,
                prefix_lim,
                slots,
                submitted,
                q_lengths,
                B=batch,
                CAPACITY=o.requests.capacity,
                BLOCK_B=block_b,
                USE_PDL=use_pdl,
                num_warps=1,
                launch_pdl=use_pdl,
            )
        else:
            slots = row_slots.long()
            safe = slots.clamp(0, o.requests.capacity - 1)
            req_st = o.requests.status[safe]
            terminal = (
                (slots >= 0)
                & (slots < o.requests.capacity)
                & (row_gens == o.requests.generation[safe])
                & ((req_st == 2) | (req_st == 3))
            )
            submitted = (torch.arange(batch, device=slots.device) < o.inputs.live_rows) & ~terminal
            q_lengths.copy_(prefix_lim)
        prob_dtype = getattr(s, "probability_dtype", torch.float32)
        probabilities = torch.empty(s.probability_shape, dtype=prob_dtype, device=slots.device)
        can_defer = bool(getattr(self, "_can_defer_early_prefetch", False))
        if can_defer:
            proposal = s.propose(advance_rng=False, probabilities=probabilities, defer_early_embed_prefetch=True)
        else:
            proposal = s.propose(advance_rng=False, probabilities=probabilities)
        s.commit_draft_rng(proposal=proposal)
        # Exclude slots transitioned to ERROR during proposal batch validation so one
        # rejected lane does not collapse query lengths for healthy siblings.
        if can_fuse_prologue:
            post_submitted = torch.empty((batch,), dtype=torch.bool, device=slots.device)
            torch.library.wrap_triton(_exclude_errored_submitted_kernel)[(triton.cdiv(batch, block_b),)](
                submitted,
                row_slots,
                row_gens,
                o.requests.generation,
                o.requests.status,
                post_submitted,
                B=batch,
                CAPACITY=o.requests.capacity,
                BLOCK_B=block_b,
                USE_PDL=use_pdl,
                num_warps=1,
                launch_pdl=use_pdl,
            )
            submitted = post_submitted
        else:
            errored = (
                (slots >= 0)
                & (slots < o.requests.capacity)
                & (row_gens == o.requests.generation[safe])
                & (o.requests.status[safe] == 3)
            )
            submitted = submitted & ~errored
        confidence = proposal.confidence if self.confidence_head is None else self.confidence_head(proposal)
        depth = confidence.shape[1]
        cap, out_d = self.confidence_output.shape[1], self.confidence_output.shape[2]
        can_fuse_conf = bool(
            can_fuse_prologue
            and 0 < cap <= 4096
            and 0 < depth <= out_d <= 32
            and confidence.stride(1) == 1
            and proposal.active.is_contiguous()
            and self.confidence_output.is_contiguous()
            and o.frame.is_contiguous()
        )
        conf_block_cap = min(64, max(16, triton.next_power_of_2(cap)))
        val_block_cap = min(256, max(16, triton.next_power_of_2(cap)))
        if self.broadcast is None:
            if slots.is_cuda and can_fuse_conf:
                masked_conf = torch.empty((batch, depth), dtype=torch.float32, device=slots.device)
                source_valid = torch.empty((batch,), dtype=torch.bool, device=slots.device)
                torch.library.wrap_triton(_mask_and_publish_confidence_kernel)[(triton.cdiv(cap, conf_block_cap),)](
                    confidence,
                    proposal.active,
                    submitted,
                    o.frame,
                    masked_conf,
                    source_valid,
                    self.confidence_output,
                    confidence.stride(0),
                    B=batch,
                    D=depth,
                    CAP=cap,
                    OUT_D=out_d,
                    BLOCK_CAP=conf_block_cap,
                    COMPUTE_VALID=True,
                    USE_PDL=use_pdl,
                    num_warps=4,
                    launch_pdl=use_pdl,
                )
                confidence = masked_conf
            else:
                source_valid = (
                    proposal.active
                    & torch.isfinite(confidence).all(1)
                    & (confidence >= 0).all(1)
                    & (confidence <= 1).all(1)
                )
                confidence = confidence.masked_fill(~submitted[:, None], 0.0)
                self.confidence_output.index_copy_(
                    0,
                    o.frame.to(torch.int64),
                    torch.nn.functional.pad(
                        confidence,
                        (0, out_d - confidence.shape[1], 0, cap - batch),
                    ).unsqueeze(0),
                )
        else:
            source_valid = (
                proposal.active
                & torch.isfinite(confidence).all(1)
                & (confidence >= 0).all(1)
                & (confidence <= 1).all(1)
            )
            self.broadcast((confidence,))
            if slots.is_cuda and can_fuse_conf:
                masked_conf = torch.empty((batch, depth), dtype=torch.float32, device=slots.device)
                torch.library.wrap_triton(_mask_and_publish_confidence_kernel)[(triton.cdiv(cap, conf_block_cap),)](
                    confidence,
                    proposal.active,
                    submitted,
                    o.frame,
                    masked_conf,
                    source_valid,
                    self.confidence_output,
                    confidence.stride(0),
                    B=batch,
                    D=depth,
                    CAP=cap,
                    OUT_D=out_d,
                    BLOCK_CAP=conf_block_cap,
                    COMPUTE_VALID=False,
                    USE_PDL=use_pdl,
                    num_warps=4,
                    launch_pdl=use_pdl,
                )
                confidence = masked_conf
            else:
                confidence = confidence.masked_fill(~submitted[:, None], 0.0)
                self.confidence_output.index_copy_(
                    0,
                    o.frame.to(torch.int64),
                    torch.nn.functional.pad(
                        confidence,
                        (0, out_d - confidence.shape[1], 0, cap - batch),
                    ).unsqueeze(0),
                )
        admitted = self.allocator(confidence, slots, submitted, source_valid, prefix_lim, q_lengths)
        early_prefetched = bool(getattr(proposal, "early_embed_prefetched", False))
        if can_defer:
            admitted_lengths = torch.where(admitted & proposal.active, q_lengths, 0)
            early_prefetched = bool(
                s.run_deferred_early_embed_prefetch(
                    proposal,
                    confidence=confidence,
                    query_lengths=admitted_lengths,
                )
            )
        single_rank_validation = bool(
            can_fuse_prologue
            and self.world == 1
            and getattr(self.validation, "single", False)
            and admitted.is_contiguous()
            and submitted.is_contiguous()
            and q_lengths.is_contiguous()
        )
        if single_rank_validation:
            new_admitted = torch.empty((batch,), dtype=torch.bool, device=slots.device)
            torch.library.wrap_triton(_apply_single_rank_validation_kernel)[(1,)](
                admitted,
                submitted,
                q_lengths,
                new_admitted,
                B=batch,
                BLOCK_B=red_block_b,
                USE_PDL=use_pdl,
                num_warps=_reduction_num_warps(red_block_b),
                launch_pdl=use_pdl,
            )
            admitted = new_admitted
        else:
            if can_fuse_prologue and 0 < cap <= 4096 and self.validation_shape == (2, cap) and admitted.is_contiguous():
                validation = torch.empty(self.validation_shape, dtype=torch.bfloat16, device=slots.device)
                torch.library.wrap_triton(_build_validation_buf_kernel)[(triton.cdiv(cap, val_block_cap),)](
                    admitted,
                    validation,
                    B=batch,
                    CAP=cap,
                    BLOCK_CAP=val_block_cap,
                    USE_PDL=use_pdl,
                    num_warps=1 if val_block_cap <= 64 else 4,
                    launch_pdl=use_pdl,
                )
            else:
                validation = torch.zeros(self.validation_shape, dtype=torch.bfloat16, device=slots.device)
                validation[0, :batch].copy_(admitted)
            agreement = self.validation(validation)
            agr_row = agreement[0, :batch]
            if can_fuse_prologue and agr_row.is_contiguous() and admitted.is_contiguous():
                new_admitted = torch.empty((batch,), dtype=torch.bool, device=slots.device)
                torch.library.wrap_triton(_apply_validation_agreement_kernel)[(1,)](
                    admitted,
                    submitted,
                    agr_row,
                    q_lengths,
                    new_admitted,
                    B=batch,
                    WORLD=self.world,
                    BLOCK_B=red_block_b,
                    USE_PDL=use_pdl,
                    num_warps=_reduction_num_warps(red_block_b),
                    launch_pdl=use_pdl,
                )
                admitted = new_admitted
            else:
                admitted = admitted & (~submitted | (agr_row == self.world)).all()
                q_lengths.copy_(torch.where(admitted, q_lengths, 0))
        prepublished_raw_history = self._maybe_publish_early_engram(proposal, admitted, row_slots, q_lengths)
        pad = t.width - s.width
        if pad:
            t_prob_d = getattr(t, "probabilistic_drafts", t.width - 1)
            prob_pad = max(0, t_prob_d - probabilities.shape[1])
            tile_masses = (
                None
                if proposal.tile_masses is None
                else (
                    proposal.tile_masses
                    if prob_pad == 0
                    else torch.nn.functional.pad(proposal.tile_masses, (0, 0, 0, prob_pad))
                )
            )
            prob_block_scales = (
                None
                if getattr(proposal, "probability_block_scales", None) is None
                else (
                    proposal.probability_block_scales
                    if prob_pad == 0
                    else torch.nn.functional.pad(proposal.probability_block_scales, (0, 0, 0, prob_pad))
                )
            )
            active_out, cand_padded, drafts_padded, valid_padded, conf_padded = _pack_proposal_tensors(
                proposal.active,
                admitted,
                proposal.candidates,
                proposal.drafts,
                proposal.valid,
                confidence,
                dst_w=proposal.candidates.shape[1] + pad,
                dst_d=proposal.drafts.shape[1] + pad,
                allow_fuse=can_fuse_prologue and confidence.shape[1] == proposal.drafts.shape[1],
                use_pdl=use_pdl,
            )
            if confidence.shape[1] != proposal.drafts.shape[1]:
                conf_padded = torch.nn.functional.pad(confidence, (0, pad))
            proposal = replace(proposal, active=active_out,
                candidates=cand_padded,
                drafts=drafts_padded,
                valid=valid_padded,
                tile_masses=tile_masses,
                confidence=conf_padded,
                early_embed_prefetched=early_prefetched,
                probability_block_scales=prob_block_scales)
            if prob_pad:
                probabilities = torch.nn.functional.pad(probabilities, (0, 0, 0, prob_pad))
        else:
            proposal = replace(
                proposal,
                active=proposal.active & admitted,
                confidence=confidence,
                early_embed_prefetched=early_prefetched,
            )
        if prepublished_raw_history is not None:
            return t.verify(
                admitted,
                probabilities=probabilities,
                proposal=proposal,
                prepublished_raw_history=prepublished_raw_history,
            )
        return t.verify(admitted, probabilities=probabilities, proposal=proposal)


@dataclass(frozen=True)
class SplitProposalStorage:
    """Persistent zero-initialized device tensors shared between split proposal and verify graphs.

    Allocated outside per-graph TorchInductor scratch pools so a captured `packed-verify` graph
    reads the outputs written by the immediately preceding `packed-proposal` graph.
    """

    probabilities: torch.Tensor
    candidates: torch.Tensor
    drafts: torch.Tensor
    valid: torch.Tensor
    before: torch.Tensor
    active: torch.Tensor
    confidence: torch.Tensor
    slots: torch.Tensor
    generations: torch.Tensor
    submitted: torch.Tensor
    source_valid: torch.Tensor
    live_rows: torch.Tensor
    proposal_batch: torch.Tensor
    tile_masses: torch.Tensor | None = None
    rotary_offsets: torch.Tensor | None = None
    # FP32 per-block scales [max_batch, depth, scale_blocks] for block-scaled BF16 probabilities.
    # Inactive steps and invalid rows zero scales without zeroing BF16 mantissas in `probabilities`;
    # consumers only treat mantissas as meaningful where `probability_block_scales` is nonzero.
    probability_block_scales: torch.Tensor | None = None
    # Sibling proposal_batch stamps sharing aliased probability/scale backing storage; excluded
    # from `tensors`/`nbytes` because each sibling owns its own stamp tensor.
    aliased_proposal_batches: list[torch.Tensor] = field(default_factory=list, repr=False, compare=False)

    def register_alias(self, other: "SplitProposalStorage") -> None:
        """Link two storages sharing aliased buffers so either proposal invalidates the sibling."""
        if self is other:
            return
        if not any(t is other.proposal_batch for t in self.aliased_proposal_batches):
            self.aliased_proposal_batches.append(other.proposal_batch)
        if not any(t is self.proposal_batch for t in other.aliased_proposal_batches):
            other.aliased_proposal_batches.append(self.proposal_batch)

    @property
    def tensors(self) -> tuple[torch.Tensor, ...]:
        """All allocated persistent device tensors in this split proposal storage."""
        return tuple(
            tensor
            for tensor in (
                self.probabilities,
                self.candidates,
                self.drafts,
                self.valid,
                self.before,
                self.active,
                self.confidence,
                self.slots,
                self.generations,
                self.submitted,
                self.source_valid,
                self.live_rows,
                self.proposal_batch,
                self.tile_masses,
                self.rotary_offsets,
                self.probability_block_scales,
            )
            if tensor is not None
        )

    @property
    def nbytes(self) -> int:
        """Total device bytes across all persistent split proposal tensors."""
        return sum(tensor.nbytes for tensor in self.tensors)

    @classmethod
    def allocate(
        cls,
        max_batch: int,
        max_width: int,
        vocab_shard: int,
        *,
        device,
        mass_blocks: int | None = None,
        has_rotary_offsets: bool = False,
        probability_dtype: torch.dtype = torch.float32,
        scale_blocks: int | None = None,
        probabilities: torch.Tensor | None = None,
        probability_block_scales: torch.Tensor | None = None,
    ) -> "SplitProposalStorage":
        if type(max_batch) is not int or max_batch < 1:
            raise ValueError("split proposal storage requires a positive maximum batch capacity")
        if type(max_width) is not int or max_width < 2:
            raise ValueError("split proposal storage requires a verification width of at least two")
        if type(vocab_shard) is not int or vocab_shard < 1:
            raise ValueError("split proposal storage requires a positive vocabulary shard width")
        if mass_blocks is not None and (type(mass_blocks) is not int or mass_blocks < 1):
            raise ValueError("split proposal storage tile mass block count must be positive")
        if probability_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("split proposal storage probabilities must be float32 or bfloat16")
        if scale_blocks is not None and (type(scale_blocks) is not int or scale_blocks < 1):
            raise ValueError("split proposal storage scale block count must be positive")
        if (probability_dtype == torch.bfloat16) != (scale_blocks is not None):
            raise ValueError("bfloat16 split proposal storage requires scale_blocks and vice versa")
        if scale_blocks is not None and mass_blocks is not None:
            raise ValueError("block-scaled split proposal storage cannot be combined with tile masses")
        depth = max_width - 1
        target_device = torch.device(device)
        if probabilities is not None:
            if (
                tuple(probabilities.shape) != (max_batch, depth, vocab_shard)
                or probabilities.dtype != probability_dtype
                or probabilities.device != target_device
                or not probabilities.is_contiguous()
            ):
                raise ValueError("aliased split proposal probabilities must match shape, dtype, device, and contiguity")
            probs_tensor = probabilities
        else:
            probs_tensor = torch.zeros((max_batch, depth, vocab_shard), dtype=probability_dtype, device=target_device)
        if scale_blocks is None:
            if probability_block_scales is not None:
                raise ValueError("aliased probability_block_scales requires scale_blocks")
            scales_tensor = None
        elif probability_block_scales is not None:
            if (
                tuple(probability_block_scales.shape) != (max_batch, depth, scale_blocks)
                or probability_block_scales.dtype != torch.float32
                or probability_block_scales.device != target_device
                or not probability_block_scales.is_contiguous()
            ):
                raise ValueError("aliased split proposal block scales must match shape, dtype, device, and contiguity")
            scales_tensor = probability_block_scales
        else:
            scales_tensor = torch.zeros((max_batch, depth, scale_blocks), dtype=torch.float32, device=target_device)
        return cls(
            probabilities=probs_tensor,
            candidates=torch.zeros((max_batch, max_width), dtype=torch.int64, device=target_device),
            drafts=torch.zeros((max_batch, depth), dtype=torch.int64, device=target_device),
            valid=torch.zeros((max_batch, depth), dtype=torch.bool, device=target_device),
            before=torch.zeros((max_batch,), dtype=torch.int64, device=target_device),
            active=torch.zeros((max_batch,), dtype=torch.bool, device=target_device),
            confidence=torch.zeros((max_batch, depth), dtype=torch.float32, device=target_device),
            slots=torch.zeros((max_batch,), dtype=torch.int64, device=target_device),
            generations=torch.zeros((max_batch,), dtype=torch.int64, device=target_device),
            submitted=torch.zeros((max_batch,), dtype=torch.bool, device=target_device),
            source_valid=torch.zeros((max_batch,), dtype=torch.bool, device=target_device),
            live_rows=torch.zeros((1,), dtype=torch.int32, device=target_device),
            proposal_batch=torch.zeros((1,), dtype=torch.int32, device=target_device),
            tile_masses=(
                None
                if mass_blocks is None
                else torch.zeros((max_batch, depth, mass_blocks), dtype=torch.float32, device=target_device)
            ),
            rotary_offsets=(
                torch.zeros((max_batch,), dtype=torch.int64, device=target_device)
                if has_rotary_offsets
                else None
            ),
            probability_block_scales=scales_tensor,
        )


_PUBLISH_DRAFTS_BLOCK = 256


@triton.jit
def _publish_packed_grammar_drafts(
    Drafts, VerifyDrafts, HostDrafts, count, BLOCK: tl.constexpr, USE_PDL: tl.constexpr = False
):
    """Write identical drafted token IDs to device verification storage and the mapped host buffer."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    token = tl.load(Drafts + i, i < count, other=0)
    tl.store(VerifyDrafts + i, token, i < count)
    tl.store(HostDrafts + i, token.to(tl.int32), i < count)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _validate_split_cohort_storage(storage: SplitProposalStorage, batch: int, device) -> None:
    for tensor, dtype in (
        (storage.slots, torch.int64),
        (storage.generations, torch.int64),
        (storage.submitted, torch.bool),
        (storage.source_valid, torch.bool),
    ):
        if (tensor.ndim != 1 or tensor.shape[0] < batch or tensor.dtype != dtype
                or tensor.device != device or not tensor.is_contiguous()):
            raise ValueError("split storage cohort vectors must cover batch on device")
    for scalar in (storage.live_rows, storage.proposal_batch):
        if (scalar.shape != (1,) or scalar.dtype != torch.int32
                or scalar.device != device or not scalar.is_contiguous()):
            raise ValueError("split storage replay stamps must be contiguous int32[1] on device")


class PreparedSplitProposalRound:
    """Proposal graph for split speculation: draft tokens, publish confidence, and retain state."""

    fuse_decode_prologue: bool = False

    def __init__(
        self,
        source,
        prefix_limits,
        confidence_output,
        storage,
        *,
        name,
        packed_grammar_drafts=None,
        fuse_decode_prologue: bool | None = None,
    ):
        s = source
        o, b = s.owner, s.batch
        if s.width <= 1:
            raise ValueError("split proposal rounds require positive draft depth")
        if getattr(s, "sparse_verification", False):
            raise ValueError("split proposal rounds do not support sparse verification storage")
        _validate_prefix_limits(o, b, prefix_limits)
        _validate_confidence_output(o, s.width, confidence_output)
        device = o.pool.backing.device
        if (storage.candidates.shape[0] < b or storage.candidates.shape[1] < s.width
                or storage.probabilities.shape[0] < b or storage.probabilities.shape[1] < s.width - 1
                or storage.drafts.shape[0] < b or storage.drafts.shape[1] < s.width - 1):
            raise ValueError("split proposal storage must cover batch and proposal width")
        expected_prob_dtype = getattr(s, "probability_dtype", torch.float32)
        expected_scale_shape = getattr(s, "probability_scale_shape", None)
        if storage.probabilities.dtype != expected_prob_dtype:
            raise ValueError("split proposal storage probabilities dtype must match proposal source")
        if (storage.probability_block_scales is not None) != (expected_scale_shape is not None):
            raise ValueError("split proposal storage block scales must match proposal source")
        if expected_scale_shape is not None:
            bs = storage.probability_block_scales
            if (bs.ndim != 3 or bs.shape[0] < b or bs.shape[1] < s.width - 1
                    or bs.shape[2] != expected_scale_shape[2] or bs.dtype != torch.float32
                    or bs.device != device or not bs.is_contiguous()):
                raise ValueError("split proposal storage block scales must cover batch and proposal width")
        _validate_split_cohort_storage(storage, b, device)
        if packed_grammar_drafts is not None and (
                packed_grammar_drafts.shape != (b, s.width - 1)
                or packed_grammar_drafts.dtype != torch.int32
                or packed_grammar_drafts.device != prefix_limits.device
                or not packed_grammar_drafts.is_contiguous()
                or storage.drafts.shape[1] != s.width - 1
                or not storage.drafts.is_contiguous()
                or storage.drafts.dtype != torch.int64):
            raise ValueError("split grammar output must be contiguous int32[batch, proposal depth]")
        self.packed_grammar_drafts = packed_grammar_drafts
        self.source, self.prefix_limits = s, prefix_limits
        self.confidence_output, self.storage = confidence_output, storage
        confidence = torch.empty((b, s.width - 1), dtype=torch.float32, device=device)
        if getattr(o.weights.draft, "confidence_head", None) is not None:
            self.confidence_head = PreparedDraftConfidence(s, o.weights.draft.confidence_head, confidence,
                name=name + ".confidence_head", bias=getattr(o.weights.draft, "confidence_bias", None))
        else:
            if not getattr(s, "distribution_confidence", False):
                raise ValueError("split GPU proposal without a confidence head requires vocabulary-parallel distribution confidence")
            self.confidence_head = None
        if self.confidence_head is not None:
            runtime = getattr(o, "result_runtime", None)
            if runtime is None:
                runtime = o.collectives["vocabulary_runtime"]
            self.broadcast = PreparedBroadcast((confidence,), runtime=runtime, session=o.session,
                coordinator=o.collectives["coordinator"], name=name + ".confidence").functional(session=o.session)
        else:
            self.broadcast = None
        self._can_defer_early_prefetch = _can_defer_early_embed_prefetch(s)
        owner_pol = getattr(o, "policy", None)
        decode_pol = None if owner_pol is None else getattr(owner_pol, "decode", None)
        default_fuse_decode_prologue = bool(getattr(decode_pol, "fuse_decode_prologue", False))
        self.fuse_decode_prologue = (
            bool(fuse_decode_prologue)
            if fuse_decode_prologue is not None
            else default_fuse_decode_prologue
        )

    def __call__(self):
        s, st = self.source, self.storage
        o, batch, width, depth = s.owner, s.batch, s.width, s.width - 1
        row_slots = o.inputs.row_slot_ids[:batch]
        generations = o.inputs.row_generations[:batch]
        prefix_lim = self.prefix_limits[:batch]
        q_lengths = o.inputs.query_lengths[:batch]
        live_rows = o.inputs.live_rows.reshape(1)
        can_fuse_prologue = bool(
            getattr(self, "fuse_decode_prologue", False)
            and row_slots.is_cuda
            and 0 < batch <= 1024
            and row_slots.is_contiguous()
            and generations.is_contiguous()
            and prefix_lim.is_contiguous()
            and q_lengths.is_contiguous()
            and o.inputs.live_rows.is_contiguous()
            and o.requests.generation.is_contiguous()
            and o.requests.status.is_contiguous()
        )
        block_b = min(64, max(16, triton.next_power_of_2(batch)))
        use_pdl = _supports_pdl(row_slots.device)
        if can_fuse_prologue:
            slots = torch.empty((batch,), dtype=torch.int64, device=row_slots.device)
            submitted = torch.empty((batch,), dtype=torch.bool, device=row_slots.device)
            torch.library.wrap_triton(_packed_round_prologue_kernel)[(triton.cdiv(batch, block_b),)](
                row_slots,
                generations,
                o.inputs.live_rows,
                o.requests.generation,
                o.requests.status,
                prefix_lim,
                slots,
                submitted,
                q_lengths,
                B=batch,
                CAPACITY=o.requests.capacity,
                BLOCK_B=block_b,
                USE_PDL=use_pdl,
                num_warps=1,
                launch_pdl=use_pdl,
            )
        else:
            slots = row_slots.long()
            safe = slots.clamp(0, o.requests.capacity - 1)
            req_st = o.requests.status[safe]
            terminal = (
                (slots >= 0)
                & (slots < o.requests.capacity)
                & (generations == o.requests.generation[safe])
                & ((req_st == 2) | (req_st == 3))
            )
            submitted = (torch.arange(batch, device=slots.device) < live_rows) & ~terminal
            q_lengths.copy_(prefix_lim)
        prob_dtype = getattr(s, "probability_dtype", torch.float32)
        scale_shape = getattr(s, "probability_scale_shape", None)
        write_direct = (
            st.probabilities.shape[1] == depth
            and st.probabilities.is_contiguous()
            and st.probabilities.dtype == prob_dtype
        )
        probabilities = (
            st.probabilities[:batch]
            if write_direct
            else torch.empty(s.probability_shape, dtype=prob_dtype, device=slots.device)
        )
        write_scales_direct = (
            scale_shape is not None
            and st.probability_block_scales is not None
            and st.probability_block_scales.shape[1] == depth
            and st.probability_block_scales.is_contiguous()
        )
        scale_kwargs = {}
        if scale_shape is not None:
            scale_kwargs["probability_block_scales"] = (
                st.probability_block_scales[:batch]
                if write_scales_direct
                else torch.empty(scale_shape, dtype=torch.float32, device=slots.device)
            )
        if getattr(self, "_can_defer_early_prefetch", False):
            proposal = s.propose(
                advance_rng=False,
                probabilities=probabilities,
                defer_early_embed_prefetch=True,
                **scale_kwargs,
            )
        else:
            proposal = s.propose(advance_rng=False, probabilities=probabilities, **scale_kwargs)
        s.commit_draft_rng(proposal=proposal)
        # Exclude slots transitioned to ERROR during proposal batch validation so the
        # published cohort matches post-proposal status in split verification.
        if can_fuse_prologue:
            post_submitted = torch.empty((batch,), dtype=torch.bool, device=slots.device)
            torch.library.wrap_triton(_exclude_errored_submitted_kernel)[(triton.cdiv(batch, block_b),)](
                submitted,
                row_slots,
                generations,
                o.requests.generation,
                o.requests.status,
                post_submitted,
                B=batch,
                CAPACITY=o.requests.capacity,
                BLOCK_B=block_b,
                USE_PDL=use_pdl,
                num_warps=1,
                launch_pdl=use_pdl,
            )
            submitted = post_submitted
        else:
            errored = (
                (slots >= 0)
                & (slots < o.requests.capacity)
                & (generations == o.requests.generation[safe])
                & (o.requests.status[safe] == 3)
            )
            submitted = submitted & ~errored
        confidence = proposal.confidence if self.confidence_head is None else self.confidence_head(proposal)
        conf_depth = confidence.shape[1]
        cap, out_d = self.confidence_output.shape[1], self.confidence_output.shape[2]
        can_fuse_conf = bool(
            can_fuse_prologue
            and 0 < cap <= 4096
            and 0 < conf_depth <= out_d <= 32
            and confidence.stride(1) == 1
            and proposal.active.is_contiguous()
            and self.confidence_output.is_contiguous()
            and o.frame.is_contiguous()
        )
        conf_block_cap = min(64, max(16, triton.next_power_of_2(cap)))
        if self.broadcast is None:
            if slots.is_cuda and can_fuse_conf:
                masked_conf = torch.empty((batch, conf_depth), dtype=torch.float32, device=slots.device)
                source_valid = torch.empty((batch,), dtype=torch.bool, device=slots.device)
                torch.library.wrap_triton(_mask_and_publish_confidence_kernel)[(triton.cdiv(cap, conf_block_cap),)](
                    confidence,
                    proposal.active,
                    submitted,
                    o.frame,
                    masked_conf,
                    source_valid,
                    self.confidence_output,
                    confidence.stride(0),
                    B=batch,
                    D=conf_depth,
                    CAP=cap,
                    OUT_D=out_d,
                    BLOCK_CAP=conf_block_cap,
                    COMPUTE_VALID=True,
                    USE_PDL=use_pdl,
                    num_warps=4,
                    launch_pdl=use_pdl,
                )
                confidence = masked_conf
            else:
                source_valid = (
                    proposal.active
                    & torch.isfinite(confidence).all(1)
                    & (confidence >= 0).all(1)
                    & (confidence <= 1).all(1)
                )
                confidence = confidence.masked_fill(~submitted[:, None], 0.0)
                self.confidence_output.index_copy_(
                    0,
                    o.frame.to(torch.int64),
                    torch.nn.functional.pad(
                        confidence,
                        (0, out_d - conf_depth, 0, cap - batch),
                    ).unsqueeze(0),
                )
        else:
            source_valid = (
                proposal.active
                & torch.isfinite(confidence).all(1)
                & (confidence >= 0).all(1)
                & (confidence <= 1).all(1)
            )
            self.broadcast((confidence,))
            if slots.is_cuda and can_fuse_conf:
                masked_conf = torch.empty((batch, conf_depth), dtype=torch.float32, device=slots.device)
                torch.library.wrap_triton(_mask_and_publish_confidence_kernel)[(triton.cdiv(cap, conf_block_cap),)](
                    confidence,
                    proposal.active,
                    submitted,
                    o.frame,
                    masked_conf,
                    source_valid,
                    self.confidence_output,
                    confidence.stride(0),
                    B=batch,
                    D=conf_depth,
                    CAP=cap,
                    OUT_D=out_d,
                    BLOCK_CAP=conf_block_cap,
                    COMPUTE_VALID=False,
                    USE_PDL=use_pdl,
                    num_warps=4,
                    launch_pdl=use_pdl,
                )
                confidence = masked_conf
            else:
                confidence = confidence.masked_fill(~submitted[:, None], 0.0)
                self.confidence_output.index_copy_(
                    0,
                    o.frame.to(torch.int64),
                    torch.nn.functional.pad(
                        confidence,
                        (0, out_d - conf_depth, 0, cap - batch),
                    ).unsqueeze(0),
                )
        if not write_direct:
            st.probabilities[:batch, :depth].copy_(probabilities)
        if (st.probability_block_scales is not None
                and getattr(proposal, "probability_block_scales", None) is not None
                and not write_scales_direct):
            st.probability_block_scales[:batch, :depth].copy_(proposal.probability_block_scales)
        has_rotary_dst = st.rotary_offsets is not None
        has_rotary_src = has_rotary_dst and proposal.rotary_offsets is not None
        copy_conf_fused = bool(
            confidence.is_contiguous()
            and conf_depth == depth
            and 0 < depth <= 32
            and st.confidence.stride(1) == 1
        )
        copy_drafts_fused = bool(
            self.packed_grammar_drafts is None
            and 0 < depth <= 32
            and proposal.drafts.shape == (batch, depth)
            and proposal.drafts.dtype == torch.int64
            and proposal.drafts.device == row_slots.device
            and proposal.drafts.is_contiguous()
            and proposal.drafts.stride(1) == 1
            and proposal.drafts.stride(0) == depth
            and st.drafts.shape[0] >= batch
            and st.drafts.shape[1] >= depth
            and st.drafts.dtype == torch.int64
            and st.drafts.device == row_slots.device
            and st.drafts.stride(1) == 1
            and st.drafts.stride(0) >= depth
        )
        copy_proposal_tensors_fused = bool(
            0 < width <= 16
            and 0 < depth <= 32
            and proposal.candidates.shape == (batch, width)
            and proposal.candidates.dtype == torch.int64
            and proposal.candidates.device == row_slots.device
            and proposal.candidates.is_contiguous()
            and proposal.candidates.stride(1) == 1
            and proposal.candidates.stride(0) == width
            and proposal.valid.shape == (batch, depth)
            and proposal.valid.dtype == torch.bool
            and proposal.valid.device == row_slots.device
            and proposal.valid.is_contiguous()
            and proposal.valid.stride(1) == 1
            and proposal.valid.stride(0) == depth
            and st.candidates.shape[0] >= batch
            and st.candidates.shape[1] >= width
            and st.candidates.dtype == torch.int64
            and st.candidates.device == row_slots.device
            and st.candidates.stride(1) == 1
            and st.candidates.stride(0) >= width
            and st.valid.shape[0] >= batch
            and st.valid.shape[1] >= depth
            and st.valid.dtype == torch.bool
            and st.valid.device == row_slots.device
            and st.valid.stride(1) == 1
            and st.valid.stride(0) >= depth
            and (self.packed_grammar_drafts is not None or copy_drafts_fused)
        )
        can_fuse_cohort = bool(
            can_fuse_prologue
            and proposal.before.is_contiguous()
            and proposal.active.is_contiguous()
            and source_valid.is_contiguous()
            and st.before.is_contiguous()
            and st.active.is_contiguous()
            and st.slots.is_contiguous()
            and st.generations.is_contiguous()
            and st.submitted.is_contiguous()
            and st.source_valid.is_contiguous()
            and st.live_rows.is_contiguous()
            and st.proposal_batch.is_contiguous()
            and (not has_rotary_dst or st.rotary_offsets.is_contiguous())
            and (not has_rotary_src or proposal.rotary_offsets.is_contiguous())
            and copy_proposal_tensors_fused
        )
        if not can_fuse_cohort:
            st.candidates[:batch, :width].copy_(proposal.candidates)
            if self.packed_grammar_drafts is None:
                st.drafts[:batch, :depth].copy_(proposal.drafts)
            st.valid[:batch, :depth].copy_(proposal.valid)
        if self.packed_grammar_drafts is not None:
            count = batch * depth
            torch.library.wrap_triton(_publish_packed_grammar_drafts)[
                (triton.cdiv(count, _PUBLISH_DRAFTS_BLOCK),)
            ](
                proposal.drafts.contiguous(),
                st.drafts,
                self.packed_grammar_drafts,
                count,
                BLOCK=_PUBLISH_DRAFTS_BLOCK,
                USE_PDL=use_pdl,
                num_warps=4,
                launch_pdl=use_pdl,
            )
        if can_fuse_cohort:
            # Invalidate any sibling catalog storage that aliases probabilities/scales before
            # stamping st.proposal_batch = batch so cross-catalog interleaving fails closed.
            for sibling_batch in st.aliased_proposal_batches:
                sibling_batch.zero_()
            torch.library.wrap_triton(_publish_split_proposal_cohort_kernel)[(triton.cdiv(batch, block_b),)](
                proposal.before,
                proposal.active,
                slots,
                generations,
                submitted,
                source_valid,
                live_rows,
                proposal.rotary_offsets if has_rotary_src else slots,
                confidence,
                st.before,
                st.active,
                st.slots,
                st.generations,
                st.submitted,
                st.source_valid,
                st.live_rows,
                st.proposal_batch,
                st.rotary_offsets if has_rotary_dst else st.slots,
                st.confidence,
                proposal.candidates,
                proposal.drafts,
                proposal.valid,
                st.candidates,
                st.drafts,
                st.valid,
                st.confidence.stride(0),
                st.candidates.stride(0),
                st.drafts.stride(0),
                st.valid.stride(0),
                B=batch,
                D=depth,
                W=width,
                BLOCK_B=block_b,
                HAS_ROTARY_DST=has_rotary_dst,
                HAS_ROTARY_SRC=has_rotary_src,
                COPY_CONF=copy_conf_fused,
                COPY_DRAFTS=copy_drafts_fused,
                USE_PDL=use_pdl,
                num_warps=1 if (not copy_conf_fused or depth <= 8) else 2,
                launch_pdl=use_pdl,
            )
            if not copy_conf_fused:
                st.confidence[:batch, :depth].copy_(confidence)
        else:
            st.before[:batch].copy_(proposal.before)
            st.active[:batch].copy_(proposal.active)
            st.confidence[:batch, :depth].copy_(confidence)
            st.slots[:batch].copy_(slots)
            st.generations[:batch].copy_(generations)
            st.submitted[:batch].copy_(submitted)
            st.source_valid[:batch].copy_(source_valid)
            st.live_rows.copy_(live_rows)
            # Invalidate any sibling catalog storage that aliases probabilities/scales so
            # cross-catalog interleaving cannot consume overwritten bytes.
            for sibling_batch in st.aliased_proposal_batches:
                sibling_batch.zero_()
            st.proposal_batch.fill_(batch)
            if st.rotary_offsets is not None:
                if proposal.rotary_offsets is not None:
                    st.rotary_offsets[:batch].copy_(proposal.rotary_offsets)
                else:
                    st.rotary_offsets[:batch].zero_()
        if st.tile_masses is not None:
            if proposal.tile_masses is not None:
                st.tile_masses[:batch, :depth].copy_(proposal.tile_masses)
            else:
                st.tile_masses[:batch, :depth].zero_()


class PreparedSplitVerifyRound:
    """Verification graph for split speculation: allocate causal prefixes and run target verify and commit."""

    fuse_decode_prologue: bool = False

    def __init__(
        self,
        target,
        prefix_limits,
        storage,
        *,
        proposal_width,
        name,
        sa_extension_drafts=None,
        sa_extension_lengths=None,
        fuse_decode_prologue: bool | None = None,
    ):
        t = target
        o, b = t.owner, t.batch
        if proposal_width <= 1 or t.width <= 1:
            raise ValueError("split verify rounds require positive draft depth")
        if getattr(t, "sparse_verification", False):
            raise ValueError("split verify rounds do not support sparse verification storage")
        query_lengths = _validate_prefix_limits(o, b, prefix_limits)
        device = o.pool.backing.device
        if (sa_extension_drafts is None) != (sa_extension_lengths is None):
            raise ValueError("sa_extension_drafts and sa_extension_lengths must be provided together")
        sa_ext_d = 0
        if sa_extension_drafts is not None:
            if (
                sa_extension_drafts.ndim != 2
                or sa_extension_drafts.shape[0] < b
                or sa_extension_drafts.shape[1] < 1
                or sa_extension_drafts.dtype != torch.int32
                or sa_extension_drafts.device != device
                or not sa_extension_drafts.is_contiguous()
            ):
                raise ValueError("sa_extension_drafts must be contiguous int32[>=batch, >=1] on device")
            if (
                sa_extension_lengths.ndim != 1
                or sa_extension_lengths.shape[0] < b
                or sa_extension_lengths.dtype != torch.int32
                or sa_extension_lengths.device != device
                or not sa_extension_lengths.is_contiguous()
            ):
                raise ValueError("sa_extension_lengths must be contiguous int32[>=batch] on device")
            available_sa_d = int(sa_extension_drafts.shape[1])
            sa_ext_d = t.width - proposal_width
            if sa_ext_d < 1 or sa_ext_d > available_sa_d:
                raise ValueError(
                    f"SA-extended split verify target width ({t.width}) must lie in "
                    f"[{proposal_width + 1}, {proposal_width + available_sa_d}]"
                )
            target_prob_d = getattr(t, "probabilistic_drafts", None)
            if target_prob_d != proposal_width - 1:
                raise ValueError(
                    f"SA-extended split verify target must expose probabilistic_drafts == proposal_width - 1 ({proposal_width - 1}), got {target_prob_d}"
                )
        elif t.width > proposal_width:
            raise ValueError("split verify target width must not exceed proposal width")
        self.sa_extension_drafts = sa_extension_drafts
        self.sa_extension_lengths = sa_extension_lengths
        self.sa_extension_depth = sa_ext_d
        prop_d = proposal_width - 1
        if (storage.candidates.shape[0] < b or storage.candidates.shape[1] < proposal_width
                or storage.probabilities.shape[0] < b or storage.probabilities.shape[1] < prop_d
                or storage.drafts.shape[0] < b or storage.drafts.shape[1] < prop_d
                or storage.confidence.ndim != 2 or storage.confidence.shape[0] < b
                or storage.confidence.shape[1] < prop_d or storage.confidence.dtype != torch.float32
                or storage.confidence.device != device or storage.confidence.stride(0) <= 0
                or storage.confidence.stride(1) != 1):
            raise ValueError("split verify storage must cover batch and proposal width")
        expected_prob_dtype = getattr(t, "probability_dtype", torch.float32)
        expected_scale_shape = getattr(t, "probability_scale_shape", None)
        if storage.probabilities.dtype != expected_prob_dtype:
            raise ValueError("split verify storage probabilities dtype must match target")
        if (storage.probability_block_scales is not None) != (expected_scale_shape is not None):
            raise ValueError("split verify storage block scales must match target")
        if expected_scale_shape is not None:
            bs = storage.probability_block_scales
            if (bs.ndim != 3 or bs.shape[0] < b or bs.shape[1] < prop_d
                    or bs.shape[2] != expected_scale_shape[2] or bs.dtype != torch.float32
                    or bs.device != device or not bs.is_contiguous()):
                raise ValueError("split verify storage block scales must cover batch and proposal width")
        _validate_split_cohort_storage(storage, b, device)
        self.target, self.prefix_limits, self.storage = t, prefix_limits, storage
        self.proposal_width = proposal_width
        self.limit_geometry = split_verify_limit_geometry(
            proposal_width=proposal_width,
            target_width=t.width,
            reported_verification_width=getattr(t, "reported_verification_width", None),
            sa_extension_depth=sa_ext_d,
        )
        validation_input = torch.empty((2, o.requests.capacity), dtype=torch.bfloat16, device=device)
        self.validation_shape = tuple(validation_input.shape)
        self.validation = PreparedAllReduce(validation_input, torch.empty_like(validation_input),
            runtime=o.collectives["runtime"], coordinator=o.collectives["coordinator"],
            session=o.session, name=name + ".allocation_validation").functional(session=o.session)
        self.world = (
            1
            if getattr(self.validation, "single", o.collectives["runtime"] is None)
            else o.weights.shard.world_size
        )
        admitted = torch.empty((b,), dtype=torch.bool, device=device)
        self.allocator = PreparedCausalPrefixAllocation(
            storage.confidence[:b, :prop_d],
            storage.slots[:b],
            storage.submitted[:b],
            storage.source_valid[:b],
            prefix_limits[:b],
            query_lengths,
            admitted,
            token_capacity=t.target_token_capacity,
            request_capacity=o.requests.capacity,
        ).functional()
        owner_pol = getattr(o, "policy", None)
        decode_pol = None if owner_pol is None else getattr(owner_pol, "decode", None)
        default_fuse_decode_prologue = bool(getattr(decode_pol, "fuse_decode_prologue", False))
        self.fuse_decode_prologue = (
            bool(fuse_decode_prologue)
            if fuse_decode_prologue is not None
            else default_fuse_decode_prologue
        )

    def __call__(self):
        t, st = self.target, self.storage
        o, batch, prop_d = t.owner, t.batch, self.proposal_width - 1
        row_slots = o.inputs.row_slot_ids[:batch]
        cur_generations = o.inputs.row_generations[:batch]
        q_lengths = o.inputs.query_lengths[:batch]
        raw_limits = self.prefix_limits[:batch]
        sa_ext_d = getattr(self, "sa_extension_depth", 0)
        limit_geometry = self.limit_geometry
        clamp_limits = limit_geometry.clamp_limits
        published_width = limit_geometry.published_width
        can_fuse_prologue = bool(
            getattr(self, "fuse_decode_prologue", False)
            and row_slots.is_cuda
            and 0 < batch <= 1024
            and row_slots.is_contiguous()
            and cur_generations.is_contiguous()
            and q_lengths.is_contiguous()
            and raw_limits.is_contiguous()
            and o.inputs.live_rows.is_contiguous()
            and o.requests.generation.is_contiguous()
            and o.requests.status.is_contiguous()
            and st.proposal_batch.is_contiguous()
            and st.live_rows.is_contiguous()
            and st.submitted.is_contiguous()
            and st.slots.is_contiguous()
            and st.generations.is_contiguous()
            and st.source_valid.is_contiguous()
        )
        red_block_b = max(16, triton.next_power_of_2(batch))
        use_pdl = _supports_pdl(row_slots.device)
        if can_fuse_prologue:
            slots = torch.empty((batch,), dtype=torch.int64, device=row_slots.device)
            submitted = torch.empty((batch,), dtype=torch.bool, device=row_slots.device)
            source_valid = torch.empty((batch,), dtype=torch.bool, device=row_slots.device)
            alloc_limits = torch.empty_like(raw_limits) if clamp_limits else raw_limits
            alloc_limits_out = alloc_limits if clamp_limits else st.proposal_batch
            torch.library.wrap_triton(_split_verify_cohort_prologue_kernel)[(1,)](
                row_slots,
                cur_generations,
                o.inputs.live_rows,
                o.requests.generation,
                o.requests.status,
                st.proposal_batch,
                st.live_rows,
                st.submitted,
                st.slots,
                st.generations,
                st.source_valid,
                raw_limits,
                slots,
                submitted,
                source_valid,
                alloc_limits_out,
                B=batch,
                CAPACITY=o.requests.capacity,
                PROPOSAL_WIDTH=self.proposal_width,
                TARGET_WIDTH=published_width,
                BLOCK_B=red_block_b,
                CLAMP_LIMITS=clamp_limits,
                USE_PDL=use_pdl,
                num_warps=_reduction_num_warps(red_block_b),
                launch_pdl=use_pdl,
            )
        else:
            cur_slots = row_slots.long()
            cur_live = o.inputs.live_rows.reshape(1)
            active_rows = torch.arange(batch, device=cur_slots.device) < cur_live
            safe = cur_slots.clamp(0, o.requests.capacity - 1)
            req_st = o.requests.status[safe]
            terminal = (
                (cur_slots >= 0)
                & (cur_slots < o.requests.capacity)
                & (cur_generations == o.requests.generation[safe])
                & ((req_st == 2) | (req_st == 3))
            )
            cur_submitted = active_rows & ~terminal
            # Fail closed unless this verify launch consumes an immediately preceding proposal for the same cohort.
            cohort_match = (
                (st.proposal_batch == batch).all()
                & (st.live_rows == cur_live).all()
                & (st.submitted[:batch] == cur_submitted).all()
                & (
                    ~active_rows
                    | ((st.slots[:batch] == cur_slots) & (st.generations[:batch] == cur_generations))
                ).all()
            )
            st.proposal_batch.zero_()
            slots = cur_slots
            submitted = cur_submitted
            source_valid = st.source_valid[:batch] & cohort_match
            if clamp_limits:
                source_valid = source_valid & (raw_limits <= published_width)
                # PreparedCausalPrefixAllocation validates 1 <= limit <= proposal_width
                # (matching confidence depth D = proposal_width - 1). Clamp only upper
                # limits in (proposal_width, published_width] for the probabilistic
                # prefix phase while keeping < 1 invalid limits intact so the allocator
                # rejects them.
                alloc_limits = torch.where(raw_limits > self.proposal_width, self.proposal_width, raw_limits)
            else:
                alloc_limits = raw_limits
        confidence = st.confidence[:batch, :prop_d]
        admitted = self.allocator(confidence, slots, submitted, source_valid, alloc_limits, q_lengths)
        cap = o.requests.capacity
        if can_fuse_prologue and 0 < cap <= 4096 and self.validation_shape == (2, cap) and admitted.is_contiguous():
            val_block_cap = min(256, max(16, triton.next_power_of_2(cap)))
            validation = torch.empty(self.validation_shape, dtype=torch.bfloat16, device=slots.device)
            torch.library.wrap_triton(_build_validation_buf_kernel)[(triton.cdiv(cap, val_block_cap),)](
                admitted,
                validation,
                B=batch,
                CAP=cap,
                BLOCK_CAP=val_block_cap,
                USE_PDL=use_pdl,
                num_warps=1 if val_block_cap <= 64 else 4,
                launch_pdl=use_pdl,
            )
        else:
            validation = torch.zeros(self.validation_shape, dtype=torch.bfloat16, device=slots.device)
            validation[0, :batch].copy_(admitted)
        agreement = self.validation(validation)
        agr_row = agreement[0, :batch]
        if can_fuse_prologue and agr_row.is_contiguous() and admitted.is_contiguous():
            new_admitted = torch.empty((batch,), dtype=torch.bool, device=slots.device)
            torch.library.wrap_triton(_apply_validation_agreement_kernel)[(1,)](
                admitted,
                submitted,
                agr_row,
                q_lengths,
                new_admitted,
                B=batch,
                WORLD=self.world,
                BLOCK_B=red_block_b,
                USE_PDL=use_pdl,
                num_warps=_reduction_num_warps(red_block_b),
                launch_pdl=use_pdl,
            )
            admitted = new_admitted
        else:
            admitted = admitted & (~submitted | (agr_row == self.world)).all()
            q_lengths.copy_(torch.where(admitted, q_lengths, 0))
        eff_w, eff_d = t.width, t.width - 1
        if sa_ext_d > 0:
            prop_w = self.proposal_width
            if (
                can_fuse_prologue
                and 0 < sa_ext_d <= 16
                and o.requests.vocab_size >= 1
                and admitted.is_contiguous()
                and self.sa_extension_drafts.is_contiguous()
                and self.sa_extension_lengths.is_contiguous()
                and st.candidates.dtype == torch.int64
                and st.drafts.dtype == torch.int64
                and st.valid.dtype == torch.bool
                and st.candidates.stride(1) == 1
                and st.drafts.stride(1) == 1
                and st.valid.stride(1) == 1
            ):
                candidates = torch.empty((batch, t.width), dtype=torch.int64, device=slots.device)
                drafts = torch.empty((batch, t.width - 1), dtype=torch.int64, device=slots.device)
                valid = torch.empty((batch, t.width - 1), dtype=torch.bool, device=slots.device)
                torch.library.wrap_triton(_split_verify_sa_grant_kernel)[(1,)](
                    admitted,
                    raw_limits,
                    q_lengths,
                    self.sa_extension_drafts[:batch],
                    self.sa_extension_lengths[:batch],
                    st.candidates,
                    st.drafts,
                    st.valid,
                    candidates,
                    drafts,
                    valid,
                    B=batch,
                    SA_EXT_D=sa_ext_d,
                    SA_EXT_STRIDE=int(self.sa_extension_drafts.stride(0)),
                    PROP_W=prop_w,
                    PROP_D=prop_d,
                    TARGET_W=int(t.width),
                    TARGET_D=int(t.width - 1),
                    CAND_STRIDE=int(st.candidates.stride(0)),
                    DRAFT_STRIDE=int(st.drafts.stride(0)),
                    VALID_STRIDE=int(st.valid.stride(0)),
                    TARGET_CAP=int(t.target_token_capacity),
                    VOCAB_SIZE=int(o.requests.vocab_size),
                    BLOCK_B=red_block_b,
                    USE_PDL=use_pdl,
                    num_warps=_reduction_num_warps(red_block_b),
                    launch_pdl=use_pdl,
                )
            else:
                sa_drafts = self.sa_extension_drafts[:batch, :sa_ext_d].to(torch.int64)
                sa_lens = self.sa_extension_lengths[:batch].clamp(0, sa_ext_d)
                sa_cols = torch.arange(sa_ext_d, device=slots.device)
                sa_used = sa_cols[None, :] < sa_lens[:, None]
                sa_ok = (~sa_used) | ((sa_drafts >= 0) & (sa_drafts < o.requests.vocab_size))
                safe_sa = torch.where(sa_used, sa_drafts.clamp(0, o.requests.vocab_size - 1), 0)
                # Extend admitted query_lengths only for lanes that won the full
                # probabilistic DSpark chain and carry host-staged SA tail tokens,
                # preserving the hard packed token budget `t.target_token_capacity`.
                cur_ql = q_lengths
                want_extra = torch.where(
                    admitted & (cur_ql == prop_w),
                    torch.minimum(
                        (raw_limits - prop_w).clamp(0, sa_ext_d),
                        sa_lens,
                    ),
                    0,
                )
                rem_cap = (t.target_token_capacity - cur_ql.sum()).clamp(min=0)
                cum_extra = want_extra.cumsum(0)
                prev_extra = cum_extra - want_extra
                grant_extra = (rem_cap - prev_extra).clamp(min=0)
                grant_extra = torch.minimum(want_extra, grant_extra).to(cur_ql.dtype)
                q_lengths.copy_(cur_ql + grant_extra)
                candidates = torch.cat((st.candidates[:batch, :prop_w], safe_sa), dim=1).contiguous()
                drafts = torch.cat((st.drafts[:batch, :prop_d], safe_sa), dim=1).contiguous()
                valid = torch.cat((st.valid[:batch, :prop_d], sa_ok), dim=1).contiguous()
            probabilities = st.probabilities[:batch, :prop_d]
            tile_masses = None if st.tile_masses is None else st.tile_masses[:batch, :prop_d].contiguous()
            prob_block_scales = (
                None
                if st.probability_block_scales is None
                else st.probability_block_scales[:batch, :prop_d]
            )
            if getattr(t, "vocabulary_parallel", False):
                probabilities = probabilities.contiguous()
                if prob_block_scales is not None:
                    prob_block_scales = prob_block_scales.contiguous()
            proposal_confidence = confidence[:, :prop_d].contiguous()
            active = st.active[:batch] & admitted
        else:
            active, candidates, drafts, valid, proposal_confidence = _pack_proposal_tensors(
                st.active[:batch],
                admitted,
                st.candidates[:batch],
                st.drafts[:batch],
                st.valid[:batch],
                confidence,
                dst_w=eff_w,
                dst_d=eff_d,
                allow_fuse=can_fuse_prologue,
                use_pdl=use_pdl,
            )
            probabilities = st.probabilities[:batch, :eff_d]
            tile_masses = None if st.tile_masses is None else st.tile_masses[:batch, :eff_d].contiguous()
            prob_block_scales = (
                None
                if st.probability_block_scales is None
                else st.probability_block_scales[:batch, :eff_d]
            )
            if getattr(t, "vocabulary_parallel", False):
                probabilities = probabilities.contiguous()
                if prob_block_scales is not None:
                    prob_block_scales = prob_block_scales.contiguous()
        rotary_offsets = None if st.rotary_offsets is None else st.rotary_offsets[:batch]
        proposal = DraftProposalState(
            before=st.before[:batch],
            active=active,
            candidates=candidates,
            drafts=drafts,
            valid=valid,
            base_offset=None,
            metadata=None,
            features=None,
            rotary_offsets=rotary_offsets,
            tile_masses=tile_masses,
            confidence=proposal_confidence,
            probability_block_scales=prob_block_scales,
        )
        return t.verify(admitted, probabilities=probabilities, proposal=proposal)

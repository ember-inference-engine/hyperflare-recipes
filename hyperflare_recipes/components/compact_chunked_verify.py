# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compact request-chunked LM-head & verification helpers for local full-vocab packed-verify (B6-203).

In local full-vocabulary compact verification (e.g., DP4-EP4 ``packed-verify``
``b=256, w=8, T=1536`` or SA-16 ``b=256, w=16, T=2048..4096``), each request
``r in [0, b)`` occupies a contiguous token slice
``[query_start_loc[r], query_start_loc[r + 1])`` of length at most ``w``.
Partitioning the batch into fixed chunks of ``cb`` requests keeps every request
atomic inside one chunk while bounding the per-chunk token slice to at most
``chunk_rows = min(T, cb * w)`` tokens (e.g. ``512`` rows instead of ``1536``
or ``4096``), reusing a single ``(chunk_rows, V)`` FP32 logits/probabilities
buffer in place with zero extra LM-head GEMM tokens via ``live_tokens`` gating
and exact full-batch duplicate-slot masking.
"""

from __future__ import annotations

try:
    import torch
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - pure-stdlib CPU test cells
    torch = None
    triton = None
    tl = None


def compact_head_chunk_plan(batch: int, width: int, token_capacity: int) -> tuple[int, int] | None:
    """Choose ``(chunk_batch, chunk_rows)`` for compact full-vocab verification, or ``None``.

    Matches ``_dense_head_chunk_batch``'s SM120 roofline target (512 rows for
    ``batch * width >= 1536``, 256 rows for smaller multi-hundred-token rungs;
    ``>= 128`` rows for bit-exact, compute-bound LM-head GEMM) and only chunks
    when ``chunk_rows < token_capacity`` strictly reduces peak FP32 logits VRAM.
    Small latency-sensitive batches (``token_capacity <= 256``) return ``None``.
    """
    if (
        type(batch) is not int
        or type(width) is not int
        or type(token_capacity) is not int
        or token_capacity <= 256
        or batch <= 1
        or width < 1
    ):
        return None
    target_rows = 512 if batch * width >= 1536 else 256
    best_cb: int | None = None
    for cb in range(1, batch):
        if batch % cb == 0:
            rows = cb * width
            if 128 <= rows <= target_rows:
                best_cb = cb
    if best_cb is None:
        return None
    chunk_rows = min(token_capacity, best_cb * width)
    if chunk_rows < 128 or chunk_rows >= token_capacity:
        return None
    return best_cb, chunk_rows


if triton is not None and tl is not None:

    @triton.jit(do_not_specialize=("b0",))
    def _slice_compact_chunk_meta_kernel(
        QueryStartLoc,
        TokenRequests,
        SampleIndices,
        FullSlots,
        FullLiveMask,
        FullLiveRows,
        OutQStart,
        OutLiveTokens,
        OutLiveRows,
        OutSlots,
        OutQsl,
        OutTokenRequests,
        OutSampleIndices,
        b0,
        B: tl.constexpr,
        CB: tl.constexpr,
        W: tl.constexpr,
        T: tl.constexpr,
        CHUNK_ROWS: tl.constexpr,
        TILE: tl.constexpr = 256,
        USE_PDL: tl.constexpr = False,
    ):
        """Single-CTA graph-safe compact chunk metadata slicer (zero D2H sync, 0 B stack)."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        b0_i32 = tl.full((), 0, tl.int32) + b0
        b0_i64 = b0_i32.to(tl.int64)
        q_raw_start = tl.load(QueryStartLoc + b0_i32).to(tl.int32)
        q_raw_end = tl.load(QueryStartLoc + b0_i32 + CB).to(tl.int32)
        q_start = tl.minimum(tl.maximum(q_raw_start, 0), T)
        q_end = tl.minimum(tl.maximum(q_raw_end, q_start), T)
        n_chunk = tl.minimum(q_end - q_start, CHUNK_ROWS)
        tl.store(OutQStart, q_start)
        tl.store(OutLiveTokens, n_chunk)

        raw_live = tl.load(FullLiveRows).to(tl.int32)
        live_ok = (raw_live >= 0) & (raw_live <= B)
        chunk_live_rows = tl.where(live_ok, tl.minimum(tl.maximum(raw_live - b0_i32, 0), CB), 0)
        tl.store(OutLiveRows, chunk_live_rows)

        offs = tl.arange(0, TILE)
        neg1_i32 = tl.full((), -1, tl.int32)
        neg1_i64 = tl.full((), -1, tl.int64)

        for r0 in range(0, CB, TILE):
            r = r0 + offs
            in_r = r < CB
            is_live = tl.load(FullLiveMask + b0_i32 + r, mask=in_r, other=0) != 0
            slot = tl.load(FullSlots + b0_i32 + r, mask=in_r & is_live, other=-1).to(tl.int32)
            tl.store(OutSlots + r, tl.where(is_live, slot, neg1_i32), mask=in_r)

        for r0 in range(0, CB + 1, TILE):
            r = r0 + offs
            in_r = r <= CB
            q_r = tl.load(QueryStartLoc + b0_i32 + r, mask=in_r, other=q_start).to(tl.int32)
            q_clamped = tl.minimum(tl.maximum(q_r, q_start), q_start + n_chunk)
            tl.store(OutQsl + r, q_clamped - q_start, mask=in_r)

        for i0 in range(0, CHUNK_ROWS, TILE):
            i = i0 + offs
            in_i = i < CHUNK_ROWS
            active = in_i & (i < n_chunk)
            src_t = tl.minimum(tl.maximum(q_start + i, 0), T - 1)
            req_g = tl.load(TokenRequests + src_t, mask=active, other=-1).to(tl.int64)
            req_ok = active & (req_g >= b0_i64) & (req_g < b0_i64 + CB)
            tl.store(OutTokenRequests + i, tl.where(req_ok, req_g - b0_i64, neg1_i64), mask=in_i)

        total_s: tl.constexpr = CB * W
        b0_w = b0_i64 * W
        q_start_i64 = q_start.to(tl.int64)
        q_stop_i64 = (q_start + n_chunk).to(tl.int64)
        for s0 in range(0, total_s, TILE):
            s = s0 + offs
            in_s = s < total_s
            raw_si = tl.load(SampleIndices + b0_w + s, mask=in_s & (n_chunk > 0), other=-1).to(tl.int64)
            si_ok = in_s & (raw_si >= q_start_i64) & (raw_si < q_stop_i64)
            tl.store(OutSampleIndices + s, tl.where(si_ok, raw_si - q_start_i64, neg1_i64), mask=in_s)

        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _gather_compact_hidden_chunk_kernel(
        Hidden,
        ChunkQStart,
        ChunkLiveTokens,
        HiddenChunk,
        h_stride,
        out_stride,
        T: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr = 512,
        ZERO_TAIL: tl.constexpr = True,
        USE_PDL: tl.constexpr = False,
    ):
        """Gather active chunk hidden rows and optionally zero inactive tail rows (graph-safe).

        When the downstream vocabulary projection uses live-token gating, rows at or above
        ``ChunkLiveTokens`` are skipped by every M tile and request rows above
        ``ChunkLiveRows`` early-return in the verification scorer, so the tail does not need
        to be cleared (``ZERO_TAIL=False``) and an empty chunk performs no stores.
        """
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        row = tl.program_id(0).to(tl.int32)
        col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        in_h = col < H
        n_chunk = tl.load(ChunkLiveTokens).to(tl.int32)
        out_ptr = HiddenChunk + row.to(tl.int64) * out_stride + col
        if row < n_chunk:
            q_start = tl.load(ChunkQStart).to(tl.int32)
            src_row = tl.minimum(tl.maximum(q_start + row, 0), T - 1).to(tl.int64)
            vals = tl.load(Hidden + src_row * h_stride + col, mask=in_h, other=0.0)
            tl.store(out_ptr, vals, mask=in_h)
        elif ZERO_TAIL:
            zeros = tl.zeros((BLOCK_H,), dtype=tl.float32).to(HiddenChunk.dtype.element_ty)
            tl.store(out_ptr, zeros, mask=in_h)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit(do_not_specialize=("b0",))
    def _copy_acceptance_chunk_kernel(
        SrcTokens,
        SrcProposed,
        SrcAccepted,
        SrcOffered,
        SrcValid,
        SrcRngInc,
        SrcSurvival,
        DstTokens,
        DstProposed,
        DstAccepted,
        DstOffered,
        DstValid,
        DstRngInc,
        DstSurvival,
        b0,
        CB: tl.constexpr,
        W: tl.constexpr,
        TILE: tl.constexpr = 128,
        USE_PDL: tl.constexpr = False,
    ):
        """Single-CTA fused copy of all 7 SpeculativeAcceptance fields (1 launch/chunk vs 7)."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        b0_i64 = tl.full((), 0, tl.int64) + b0
        offs = tl.arange(0, TILE)
        for r0 in range(0, CB, TILE):
            r = (r0 + offs).to(tl.int64)
            in_r = r < CB
            dst_r = b0_i64 + r
            tl.store(DstProposed + dst_r, tl.load(SrcProposed + r, mask=in_r, other=0), mask=in_r)
            tl.store(DstAccepted + dst_r, tl.load(SrcAccepted + r, mask=in_r, other=0), mask=in_r)
            tl.store(DstOffered + dst_r, tl.load(SrcOffered + r, mask=in_r, other=0), mask=in_r)
            tl.store(DstValid + dst_r, tl.load(SrcValid + r, mask=in_r, other=0) != 0, mask=in_r)
            tl.store(DstRngInc + dst_r, tl.load(SrcRngInc + r, mask=in_r, other=0), mask=in_r)
        total_t: tl.constexpr = CB * W
        b0_w = b0_i64 * W
        for t0 in range(0, total_t, TILE):
            t = (t0 + offs).to(tl.int64)
            in_t = t < total_t
            tl.store(DstTokens + b0_w + t, tl.load(SrcTokens + t, mask=in_t, other=-1), mask=in_t)
        if W > 1:
            total_s: tl.constexpr = CB * (W - 1)
            b0_s = b0_i64 * (W - 1)
            for s0 in range(0, total_s, TILE):
                s = (s0 + offs).to(tl.int64)
                in_s = s < total_s
                tl.store(DstSurvival + b0_s + s, tl.load(SrcSurvival + s, mask=in_s, other=-1.0), mask=in_s)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def allocate_compact_chunk_buffers(
    *,
    chunk_batch: int,
    width: int,
    chunk_rows: int,
    hidden_dim: int,
    hidden_dtype,
    device,
):
    """Allocate reusable per-chunk staging tensors for compact chunked verification."""
    return {
        "q_start": torch.empty((1,), dtype=torch.int32, device=device),
        "live_tokens": torch.empty((1,), dtype=torch.int32, device=device),
        "live_rows": torch.empty((1,), dtype=torch.int32, device=device),
        "slots": torch.empty((chunk_batch,), dtype=torch.int32, device=device),
        "query_start_loc": torch.empty((chunk_batch + 1,), dtype=torch.int32, device=device),
        "token_requests": torch.empty((chunk_rows,), dtype=torch.int64, device=device),
        "sample_indices": torch.empty((chunk_batch * width,), dtype=torch.int64, device=device),
        "hidden": torch.empty((chunk_rows, hidden_dim), dtype=hidden_dtype, device=device),
    }


def slice_compact_verify_chunk(
    *,
    hidden,
    query_start_loc,
    token_requests,
    sample_indices,
    full_slots,
    full_live_mask,
    full_live_rows,
    b0: int,
    batch: int,
    chunk_batch: int,
    width: int,
    token_capacity: int,
    chunk_rows: int,
    buffers: dict,
    zero_tail: bool = True,
) -> None:
    """Slice request chunk ``[b0, b0 + chunk_batch)`` metadata & hidden rows into ``buffers``.

    ``zero_tail=False`` is valid only when the consumer gates live rows (``head_live_tokens``)
    and skips inactive request rows; it avoids clearing up to ``chunk_rows * hidden_dim``
    hidden elements for clipped/empty chunks.
    """
    b0 = int(b0)
    if b0 < 0 or b0 + chunk_batch > batch:
        raise ValueError(f"compact chunk [{b0}:{b0 + chunk_batch}] exceeds batch={batch}")
    if type(zero_tail) is not bool:
        raise TypeError("zero_tail must be a boolean")
    if hidden.device.type == "cuda":
        from .shortlist_topk import _supports_pdl

        use_pdl = _supports_pdl(hidden.device)
        torch.library.wrap_triton(_slice_compact_chunk_meta_kernel)[(1,)](
            query_start_loc,
            token_requests,
            sample_indices,
            full_slots,
            full_live_mask,
            full_live_rows,
            buffers["q_start"],
            buffers["live_tokens"],
            buffers["live_rows"],
            buffers["slots"],
            buffers["query_start_loc"],
            buffers["token_requests"],
            buffers["sample_indices"],
            b0,
            B=batch,
            CB=chunk_batch,
            W=width,
            T=token_capacity,
            CHUNK_ROWS=chunk_rows,
            TILE=256,
            USE_PDL=use_pdl,
            num_warps=4,
            launch_pdl=use_pdl,
        )
        hidden_dim = int(hidden.shape[1])
        block_h = 512
        torch.library.wrap_triton(_gather_compact_hidden_chunk_kernel)[(chunk_rows, triton.cdiv(hidden_dim, block_h))](
            hidden,
            buffers["q_start"],
            buffers["live_tokens"],
            buffers["hidden"],
            hidden.stride(0),
            buffers["hidden"].stride(0),
            T=token_capacity,
            H=hidden_dim,
            BLOCK_H=block_h,
            ZERO_TAIL=zero_tail,
            USE_PDL=use_pdl,
            num_warps=4,
            launch_pdl=use_pdl,
        )
        return

    # Pure-PyTorch CPU reference path for deterministic unit testing.
    q_start = int(query_start_loc[b0].clamp(0, token_capacity).item())
    q_end = int(query_start_loc[b0 + chunk_batch].clamp(q_start, token_capacity).item())
    n_chunk = min(q_end - q_start, chunk_rows)
    buffers["q_start"].fill_(q_start)
    buffers["live_tokens"].fill_(n_chunk)
    raw_live = int(full_live_rows.reshape(-1)[0].item())
    live_c = min(max(raw_live - b0, 0), chunk_batch) if 0 <= raw_live <= batch else 0
    buffers["live_rows"].fill_(live_c)
    buffers["slots"].copy_(
        torch.where(full_live_mask[b0 : b0 + chunk_batch], full_slots[b0 : b0 + chunk_batch].to(torch.int32), -1)
    )
    q_slice = query_start_loc[b0 : b0 + chunk_batch + 1].to(torch.int32).clamp(q_start, q_start + n_chunk)
    buffers["query_start_loc"].copy_(q_slice - q_start)
    buffers["token_requests"].fill_(-1)
    if n_chunk > 0:
        req_slice = token_requests[q_start : q_start + n_chunk].to(torch.int64)
        req_ok = (req_slice >= b0) & (req_slice < b0 + chunk_batch)
        buffers["token_requests"][:n_chunk].copy_(torch.where(req_ok, req_slice - b0, -1))
    raw_si = sample_indices[b0 * width : (b0 + chunk_batch) * width].to(torch.int64)
    si_ok = (raw_si >= q_start) & (raw_si < q_start + n_chunk)
    buffers["sample_indices"].copy_(torch.where(si_ok, raw_si - q_start, -1))
    if zero_tail:
        buffers["hidden"].zero_()
    if n_chunk > 0:
        buffers["hidden"][:n_chunk].copy_(hidden[q_start : q_start + n_chunk])


def copy_acceptance_chunk(out, chunk, row_offset: int, chunk_batch: int) -> None:
    """Copy a chunk's ``SpeculativeAcceptance`` fields into ``out[row_offset:row_offset+chunk_batch]``."""
    b0, cb = int(row_offset), int(chunk_batch)
    width = int(chunk.token_ids.shape[1])
    if out.token_ids.device.type == "cuda" and triton is not None:
        from .shortlist_topk import _supports_pdl

        use_pdl = _supports_pdl(out.token_ids.device)
        src_surv = chunk.survival if width > 1 else chunk.proposed_count
        dst_surv = out.survival if width > 1 else out.proposed_count
        torch.library.wrap_triton(_copy_acceptance_chunk_kernel)[(1,)](
            chunk.token_ids,
            chunk.proposed_count,
            chunk.accepted_drafts,
            chunk.offered_drafts,
            chunk.valid,
            chunk.rng_increment,
            src_surv,
            out.token_ids,
            out.proposed_count,
            out.accepted_drafts,
            out.offered_drafts,
            out.valid,
            out.rng_increment,
            dst_surv,
            b0,
            CB=cb,
            W=width,
            TILE=128,
            USE_PDL=use_pdl,
            num_warps=4,
            launch_pdl=use_pdl,
        )
        return
    b1 = b0 + cb
    out.token_ids[b0:b1].copy_(chunk.token_ids)
    out.proposed_count[b0:b1].copy_(chunk.proposed_count)
    out.accepted_drafts[b0:b1].copy_(chunk.accepted_drafts)
    out.offered_drafts[b0:b1].copy_(chunk.offered_drafts)
    out.valid[b0:b1].copy_(chunk.valid)
    out.rng_increment[b0:b1].copy_(chunk.rng_increment)
    out.survival[b0:b1].copy_(chunk.survival)


__all__ = [
    "allocate_compact_chunk_buffers",
    "compact_head_chunk_plan",
    "copy_acceptance_chunk",
    "slice_compact_verify_chunk",
]

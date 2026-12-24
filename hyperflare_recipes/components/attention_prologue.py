# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch fused attention prologue (window indices + compression geometry + split RoPE)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def _supports_pdl(device) -> bool:
    """Return True when ``device`` is a live Hopper/Blackwell CUDA GPU (SM90+)."""
    if getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return major >= 9


@triton.jit(do_not_specialize=("PT_STRIDE", "PT_COLS"))
def _pack_attention_prologue_kernel(
    Positions,
    Requests,
    StateRows,
    Starts,
    MetaLengths,
    ReplayStart,
    ImgLeft,
    ImgRight,
    PageTable,
    FreqU0,
    FreqC0,
    WindowSlotsOut,
    WindowIndicesOut,
    WindowLengthsOut,
    PosOut,
    R1SlotsOut,
    R1LengthsOut,
    R1IdxLengthsOut,
    R1PosOut,
    R1ActiveWidthOut,
    R2SlotsOut,
    R2LengthsOut,
    R2IdxLengthsOut,
    R2PosOut,
    R2ActiveWidthOut,
    AngU0Out,
    AngC0Out,
    AngC2Out,
    PT_STRIDE,
    PT_COLS,
    TOKENS: tl.constexpr,
    WIDTH: tl.constexpr,
    WINDOW_PAGE_SIZE: tl.constexpr,
    IS_DECODE: tl.constexpr,
    IS_DRAFT: tl.constexpr,
    HAS_REPLAY_START: tl.constexpr,
    HAS_VISIBLE: tl.constexpr,
    HAS_RATIO1: tl.constexpr,
    HAS_RATIO2: tl.constexpr,
    HAS_ANG_U0: tl.constexpr,
    HAS_ANG_C0: tl.constexpr,
    HAS_ANG_C2: tl.constexpr,
    BLOCK_W: tl.constexpr = 256,
    BLOCK_T: tl.constexpr = 256,
    USE_PDL: tl.constexpr = False,
):
    """Fused 1-launch materialization of DeepSeek V4.1 attention prologue tensors.

    Combines ``_pack_window_indices_kernel``, non-DCP ratio-1/ratio-2 compression
    geometry (including exact ``active_width = floor(max_t(live*(pos+1)) / ratio)``
    via one dedicated reduction CTA at ``tok == TOKENS`` with zero ``torch.zeros``
    or ``atomic_max``), and all three distinct split FP32 RoPE tables ``(False, 0)``,
    ``(True, 0)`` (aliased by ``(True, 1)``), and ``(True, 2)``.
    """
    pid_w = tl.program_id(0)
    tok = tl.program_id(1).to(tl.int64)
    pair = tl.arange(0, 32)
    if HAS_ANG_U0:
        freq_u0 = tl.load(FreqU0 + pair)
    if HAS_ANG_C0 or HAS_ANG_C2:
        freq_c0 = tl.load(FreqC0 + pair)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    if (HAS_RATIO1 or HAS_RATIO2) and (tok == TOKENS):
        if pid_w == 0:
            acc = tl.zeros((BLOCK_T,), dtype=tl.int64)
            for base_t in range(0, TOKENS, BLOCK_T):
                idx = base_t + tl.arange(0, BLOCK_T)
                raw = tl.load(Positions + idx, mask=idx < TOKENS, other=-1).to(tl.int64)
                val = tl.where(raw >= 0, raw + 1, 0)
                acc = tl.maximum(acc, val)
            max_pos1 = tl.max(acc, 0)
            if HAS_RATIO1:
                tl.store(R1ActiveWidthOut, max_pos1.to(tl.int32))
            if HAS_RATIO2:
                tl.store(R2ActiveWidthOut, (max_pos1 >> 1).to(tl.int32))
    else:
        col = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        in_w = col < WIDTH
        raw_pos = tl.load(Positions + tok).to(tl.int64)
        if raw_pos < 0:
            tl.store(
                WindowIndicesOut + tok * WIDTH + col,
                tl.full((BLOCK_W,), -1, dtype=tl.int32),
                mask=in_w,
            )
            if pid_w == 0:
                tl.store(WindowSlotsOut + tok, tl.full((), -1, dtype=tl.int64))
                tl.store(WindowLengthsOut + tok, tl.full((), 0, dtype=tl.int32))
                tl.store(PosOut + tok, tl.full((), 0, dtype=tl.int64))
                if HAS_RATIO1:
                    tl.store(R1LengthsOut + tok, tl.full((), 0, dtype=tl.int32))
                    tl.store(R1IdxLengthsOut + tok, tl.full((), 0, dtype=tl.int32))
                    tl.store(R1SlotsOut + tok, tl.full((), -1, dtype=tl.int64))
                    tl.store(R1PosOut + tok, tl.full((), 0, dtype=tl.int64))
                if HAS_RATIO2:
                    tl.store(R2LengthsOut + tok, tl.full((), 0, dtype=tl.int32))
                    tl.store(R2IdxLengthsOut + tok, tl.full((), 0, dtype=tl.int32))
                    tl.store(R2SlotsOut + tok, tl.full((), -1, dtype=tl.int64))
                    tl.store(R2PosOut + tok, tl.full((), -2, dtype=tl.int64))
                zero_f = tl.zeros((), dtype=tl.float32)
                if HAS_ANG_U0:
                    a = zero_f * freq_u0
                    tl.store(AngU0Out + tok * 64 + pair, tl.cos(a))
                    tl.store(AngU0Out + tok * 64 + 32 + pair, tl.sin(a))
                if HAS_ANG_C0:
                    a = zero_f * freq_c0
                    tl.store(AngC0Out + tok * 64 + pair, tl.cos(a))
                    tl.store(AngC0Out + tok * 64 + 32 + pair, tl.sin(a))
                if HAS_ANG_C2:
                    a = zero_f * freq_c0
                    tl.store(AngC2Out + tok * 64 + pair, tl.cos(a))
                    tl.store(AngC2Out + tok * 64 + 32 + pair, tl.sin(a))
        else:
            col64 = col.to(tl.int64)
            pos = raw_pos
            req = tl.load(Requests + tok).to(tl.int64)

            if HAS_REPLAY_START:
                rep = tl.load(ReplayStart + req).to(tl.int64)
                avail = tl.minimum(tl.maximum(pos + 1 - rep, 0), 128)
                left = pos - avail + 1
            else:
                left = tl.maximum(pos - 127, 0)
            right = pos
            if HAS_VISIBLE:
                img_l = tl.load(ImgLeft + tok).to(tl.int64)
                img_r = tl.load(ImgRight + tok).to(tl.int64)
                left = tl.minimum(left, pos - img_l)
                right = pos + img_r

            if IS_DECODE:
                row_sr = tl.load(StateRows + req).to(tl.int64)
                length = right - left + 1
                slot = row_sr * 128 + (pos & 127)
                pos_c = left + col64
                idx = row_sr * 128 + (pos_c & 127)
            else:
                start = tl.load(Starts + req).to(tl.int64)
                base = req * WINDOW_PAGE_SIZE
                slot = base + 128 + pos - start
                if IS_DRAFT:
                    ctx = tl.minimum(start, 128)
                    req_len = tl.load(MetaLengths + req).to(tl.int64)
                    length = ctx + req_len
                    idx = base + tl.where(col64 < ctx, col64, 128 + col64 - ctx)
                else:
                    length = right - left + 1
                    pos_c = left + col64
                    idx = base + tl.where(pos_c < start, pos_c & 127, 128 + pos_c - start)

            out_idx = tl.where(col64 < length, idx, -1).to(tl.int32)
            tl.store(WindowIndicesOut + tok * WIDTH + col, out_idx, mask=in_w)

            if pid_w == 0:
                tl.store(WindowSlotsOut + tok, slot.to(tl.int64))
                tl.store(WindowLengthsOut + tok, length.to(tl.int32))
                tl.store(PosOut + tok, pos)
                if HAS_RATIO1 or HAS_RATIO2:
                    pt_cols64 = tl.zeros((), dtype=tl.int64) + PT_COLS
                    pt_stride64 = tl.zeros((), dtype=tl.int64) + PT_STRIDE
                    page_col = tl.minimum(pos >> 7, pt_cols64 - 1)
                    page_id = tl.load(PageTable + req * pt_stride64 + page_col).to(tl.int64)
                    pos_in_page = pos & 127
                    if HAS_RATIO1:
                        len1 = (pos + 1).to(tl.int32)
                        tl.store(R1LengthsOut + tok, len1)
                        tl.store(R1IdxLengthsOut + tok, tl.minimum(len1, 512))
                        tl.store(R1SlotsOut + tok, page_id * 128 + pos_in_page)
                        tl.store(R1PosOut + tok, pos)
                    if HAS_RATIO2:
                        half_p1 = (pos + 1) >> 1
                        len2 = half_p1.to(tl.int32)
                        r2_pos = (half_p1 << 1) - 2
                        tl.store(R2LengthsOut + tok, len2)
                        tl.store(R2IdxLengthsOut + tok, tl.minimum(len2, 512))
                        tl.store(R2SlotsOut + tok, page_id * 64 + (pos_in_page >> 1))
                        tl.store(R2PosOut + tok, r2_pos)
                pos_f = pos.to(tl.float32)
                if HAS_ANG_U0:
                    a = pos_f * freq_u0
                    tl.store(AngU0Out + tok * 64 + pair, tl.cos(a))
                    tl.store(AngU0Out + tok * 64 + 32 + pair, tl.sin(a))
                if HAS_ANG_C0:
                    a = pos_f * freq_c0
                    tl.store(AngC0Out + tok * 64 + pair, tl.cos(a))
                    tl.store(AngC0Out + tok * 64 + 32 + pair, tl.sin(a))
                if HAS_ANG_C2:
                    r2_pos_ang = (((pos + 1) >> 1) << 1) - 2
                    p2_f = tl.maximum(r2_pos_ang, 0).to(tl.float32)
                    a2 = p2_f * freq_c0
                    tl.store(AngC2Out + tok * 64 + pair, tl.cos(a2))
                    tl.store(AngC2Out + tok * 64 + 32 + pair, tl.sin(a2))

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


_SUPPORTED_ANGLE_KEYS = frozenset(((False, 0), (True, 0), (True, 1), (True, 2)))


def can_fuse_attention_prologue(
    metadata,
    *,
    mode: str,
    width: int,
    ratio_ids: tuple[int, ...],
    dcp_world_size: int,
    angles: dict[tuple[bool, int], object],
    visible=None,
    replay_start=None,
) -> bool:
    """Return True when AttentionIndices can execute in one fused Triton launch."""
    m = metadata
    if dcp_world_size != 1 or not m.positions.is_cuda or m.positions.ndim != 1:
        return False
    tokens = int(m.positions.shape[0])
    if not (0 < tokens <= 65534) or width <= 0:
        return False
    if (
        not m.positions.is_contiguous()
        or not m.requests.is_contiguous()
        or not m.state_rows.is_contiguous()
        or not m.starts.is_contiguous()
        or (mode == "draft" and not m.lengths.is_contiguous())
    ):
        return False
    if replay_start is not None and (replay_start.ndim != 1 or not replay_start.is_contiguous()):
        return False
    if visible is not None and (
        visible[0].ndim != 1
        or visible[1].ndim != 1
        or visible[0].shape[0] != tokens
        or visible[1].shape[0] != tokens
        or not visible[0].is_contiguous()
        or not visible[1].is_contiguous()
    ):
        return False
    if ratio_ids:
        if any(r not in (1, 2) for r in ratio_ids):
            return False
        if (
            m.page_table.ndim != 2
            or m.page_table.shape[1] <= 0
            or m.page_table.stride(1) != 1
            or not m.page_table.is_cuda
        ):
            return False
    c_freqs = None
    for key, op in angles.items():
        if key not in _SUPPORTED_ANGLE_KEYS:
            return False
        if not getattr(op, "split", False):
            return False
        freqs = getattr(op, "frequencies", None)
        if (
            freqs is None
            or not freqs.is_cuda
            or freqs.dtype != torch.float32
            or freqs.ndim != 1
            or freqs.shape[0] != 32
            or not freqs.is_contiguous()
        ):
            return False
        if key[0]:
            if c_freqs is None:
                c_freqs = freqs
            elif freqs is not c_freqs:
                return False
    return True


def run_attention_prologue(
    metadata,
    *,
    mode: str,
    width: int,
    window_page_size: int,
    ratio_ids: tuple[int, ...],
    angles: dict[tuple[bool, int], object],
    visible=None,
    replay_start=None,
):
    """Run the fused 1-launch attention prologue and return raw tensors for AttentionGeometry."""
    m = metadata
    device = m.positions.device
    tokens = int(m.positions.shape[0])
    has_r1 = 1 in ratio_ids
    has_r2 = 2 in ratio_ids
    has_u0 = (False, 0) in angles
    has_c0 = (True, 0) in angles or (True, 1) in angles
    has_c2 = (True, 2) in angles

    window_slots = torch.empty((tokens,), dtype=torch.int64, device=device)
    window_indices = torch.empty((tokens, width), dtype=torch.int32, device=device)
    window_lengths = torch.empty((tokens,), dtype=torch.int32, device=device)
    position = torch.empty((tokens,), dtype=torch.int64, device=device)

    # Distinct 1-element scratch buffers for disabled outputs keep wrap_triton's static
    # mutation scanner completely alias-free under torch.compile(fullgraph=True).
    r1_slots = torch.empty((tokens,), dtype=torch.int64, device=device) if has_r1 else torch.empty((1,), dtype=torch.int64, device=device)
    r1_lengths = torch.empty((tokens,), dtype=torch.int32, device=device) if has_r1 else torch.empty((1,), dtype=torch.int32, device=device)
    r1_idx_lengths = torch.empty((tokens,), dtype=torch.int32, device=device) if has_r1 else torch.empty((1,), dtype=torch.int32, device=device)
    r1_pos = torch.empty((tokens,), dtype=torch.int64, device=device) if has_r1 else torch.empty((1,), dtype=torch.int64, device=device)
    r1_active = torch.empty((1,), dtype=torch.int32, device=device)

    r2_slots = torch.empty((tokens,), dtype=torch.int64, device=device) if has_r2 else torch.empty((1,), dtype=torch.int64, device=device)
    r2_lengths = torch.empty((tokens,), dtype=torch.int32, device=device) if has_r2 else torch.empty((1,), dtype=torch.int32, device=device)
    r2_idx_lengths = torch.empty((tokens,), dtype=torch.int32, device=device) if has_r2 else torch.empty((1,), dtype=torch.int32, device=device)
    r2_pos = torch.empty((tokens,), dtype=torch.int64, device=device) if has_r2 else torch.empty((1,), dtype=torch.int64, device=device)
    r2_active = torch.empty((1,), dtype=torch.int32, device=device)

    ang_u0 = torch.empty((tokens, 64), dtype=torch.float32, device=device) if has_u0 else torch.empty((1,), dtype=torch.float32, device=device)
    ang_c0 = torch.empty((tokens, 64), dtype=torch.float32, device=device) if has_c0 else torch.empty((1,), dtype=torch.float32, device=device)
    ang_c2 = torch.empty((tokens, 64), dtype=torch.float32, device=device) if has_c2 else torch.empty((1,), dtype=torch.float32, device=device)

    freq_u0_t = angles[(False, 0)].frequencies if has_u0 else None
    freq_c0_t = (
        angles[(True, 0)].frequencies
        if (True, 0) in angles
        else (
            angles[(True, 1)].frequencies
            if (True, 1) in angles
            else (angles[(True, 2)].frequencies if has_c2 else None)
        )
    )
    dummy_freq = (
        freq_u0_t
        if freq_u0_t is not None
        else (freq_c0_t if freq_c0_t is not None else torch.empty((1,), dtype=torch.float32, device=device))
    )

    block_w = 256 if width >= 256 else 128
    grid_y = tokens + (1 if (has_r1 or has_r2) else 0)
    use_pdl = _supports_pdl(device)
    pt_stride = int(m.page_table.stride(0)) if (has_r1 or has_r2) else 1
    pt_cols = int(m.page_table.shape[1]) if (has_r1 or has_r2) else 1

    torch.library.wrap_triton(_pack_attention_prologue_kernel)[
        (triton.cdiv(width, block_w), grid_y)
    ](
        m.positions,
        m.requests,
        m.state_rows,
        m.starts,
        m.lengths,
        m.starts if replay_start is None else replay_start,
        m.positions if visible is None else visible[0],
        m.positions if visible is None else visible[1],
        m.page_table,
        dummy_freq if freq_u0_t is None else freq_u0_t,
        dummy_freq if freq_c0_t is None else freq_c0_t,
        window_slots,
        window_indices,
        window_lengths,
        position,
        r1_slots,
        r1_lengths,
        r1_idx_lengths,
        r1_pos,
        r1_active,
        r2_slots,
        r2_lengths,
        r2_idx_lengths,
        r2_pos,
        r2_active,
        ang_u0,
        ang_c0,
        ang_c2,
        pt_stride,
        pt_cols,
        TOKENS=tokens,
        WIDTH=width,
        WINDOW_PAGE_SIZE=window_page_size,
        IS_DECODE=mode == "decode",
        IS_DRAFT=mode == "draft",
        HAS_REPLAY_START=replay_start is not None,
        HAS_VISIBLE=visible is not None,
        HAS_RATIO1=has_r1,
        HAS_RATIO2=has_r2,
        HAS_ANG_U0=has_u0,
        HAS_ANG_C0=has_c0,
        HAS_ANG_C2=has_c2,
        BLOCK_W=block_w,
        BLOCK_T=256,
        USE_PDL=use_pdl,
        num_warps=4 if block_w >= 256 else 2,
        launch_pdl=use_pdl,
    )

    ratio_out = {}
    if has_r1:
        ratio_out[1] = (r1_slots, r1_lengths, r1_idx_lengths, r1_active, r1_pos)
    if has_r2:
        ratio_out[2] = (r2_slots, r2_lengths, r2_idx_lengths, r2_active, r2_pos)

    angle_out = {}
    if has_u0:
        angle_out[(False, 0)] = ang_u0
    if (True, 0) in angles:
        angle_out[(True, 0)] = ang_c0
    if (True, 1) in angles:
        angle_out[(True, 1)] = ang_c0
    if has_c2:
        angle_out[(True, 2)] = ang_c2

    return window_slots, window_indices, window_lengths, position, ratio_out, angle_out

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Read-only window-cache addresses shared by attention layers of one forward."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from ignition.preparation import compilation as _compilation  # noqa: F401 (registers flare::snapshot)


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
def _pack_window_indices_kernel(
    Positions,
    Requests,
    StateRows,
    Starts,
    MetaLengths,
    ReplayStart,
    ImgLeft,
    ImgRight,
    WindowSlotsOut,
    WindowIndicesOut,
    WindowLengthsOut,
    WIDTH: tl.constexpr,
    WINDOW_PAGE_SIZE: tl.constexpr,
    IS_DECODE: tl.constexpr,
    IS_DRAFT: tl.constexpr,
    HAS_REPLAY_START: tl.constexpr,
    HAS_VISIBLE: tl.constexpr,
    BLOCK_W: tl.constexpr = 256,
    USE_PDL: tl.constexpr = False,
):
    """Coalesced 1-launch window_slots / window_indices / window_lengths materialization."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    pid_w = tl.program_id(0)
    tok = tl.program_id(1)
    col = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    in_w = col < WIDTH

    raw_pos = tl.load(Positions + tok).to(tl.int64)
    if raw_pos < 0:
        if pid_w == 0:
            tl.store(WindowSlotsOut + tok, tl.full((), -1, tl.int64))
            tl.store(WindowLengthsOut + tok, tl.full((), 0, tl.int32))
        tl.store(WindowIndicesOut + tok * WIDTH + col, tl.full((BLOCK_W,), -1, tl.int32), mask=in_w)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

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

    if pid_w == 0:
        tl.store(WindowSlotsOut + tok, slot.to(tl.int64))
        tl.store(WindowLengthsOut + tok, length.to(tl.int32))
    out_idx = tl.where(col64 < length, idx, -1).to(tl.int32)
    tl.store(WindowIndicesOut + tok * WIDTH + col, out_idx, mask=in_w)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@dataclass(frozen=True)
class WindowIndices:
    window_slots: torch.Tensor
    window_indices: torch.Tensor
    window_lengths: torch.Tensor
    window_page_size: int


class PreparedWindowIndices:
    """Refresh window addresses after their packed request metadata is produced.

    Layers may share these buffers while metadata, visibility, and replay bounds
    remain unchanged. Cache payloads and cache writes remain layer-specific.
    ``page_size`` is the cache's physical token extent, independent of the total
    packed row capacity. Draft blocks expose every live query to every other
    query in its request; other modes use causal windows.
    """

    def __init__(self, metadata, *, mode, tokens, page_size, width, visible=None,
                 replay_start=None, buffers=None):
        if mode not in ("decode", "verify", "prefill", "draft"):
            raise ValueError("window indices require a supported attention mode")
        if tokens != metadata.positions.numel() or page_size < 128 or width < 128:
            raise ValueError("window indices must match the packed rows and cache extent")
        if mode == "decode" and page_size != 128:
            raise ValueError("decode window indices require 128-token cache pages")
        self.metadata, self.mode, self.visible = metadata, mode, visible
        self.replay_start, self.window_page_size = replay_start, page_size
        self.width = width
        self.offsets = torch.arange(width, device=metadata.positions.device)
        if buffers is None:
            device = metadata.positions.device
            self.window_slots = torch.full((tokens,), -1, dtype=torch.int64, device=device)
            self.window_indices = torch.full((tokens, width), -1, dtype=torch.int32, device=device)
            self.window_lengths = torch.zeros(tokens, dtype=torch.int32, device=device)
        else:
            self.window_slots = buffers.full((tokens,), -1, torch.int64)
            self.window_indices = buffers.full((tokens, width), -1, torch.int32)
            self.window_lengths = buffers.zeros((tokens,), torch.int32)

    def functional(self):
        self.metadata = self.visible = self.replay_start = self.offsets = None
        self.window_slots = self.window_indices = self.window_lengths = None
        return self

    def __call__(self, metadata, visible=None, replay_start=None):
        m = metadata
        tokens = int(m.positions.shape[0]) if m.positions.ndim == 1 else 0
        can_fuse = bool(
            m.positions.is_cuda
            and 0 < tokens <= 65535
            and self.width > 0
            and m.positions.is_contiguous()
            and m.requests.is_contiguous()
            and m.state_rows.is_contiguous()
            and m.starts.is_contiguous()
            and (self.mode != "draft" or m.lengths.is_contiguous())
            and (replay_start is None or (replay_start.ndim == 1 and replay_start.is_contiguous()))
            and (
                visible is None
                or (
                    visible[0].ndim == 1
                    and visible[1].ndim == 1
                    and visible[0].shape[0] == tokens
                    and visible[1].shape[0] == tokens
                    and visible[0].is_contiguous()
                    and visible[1].is_contiguous()
                )
            )
        )
        if can_fuse:
            device = m.positions.device
            window_slots = torch.empty((tokens,), dtype=torch.int64, device=device)
            window_indices = torch.empty((tokens, self.width), dtype=torch.int32, device=device)
            window_lengths = torch.empty((tokens,), dtype=torch.int32, device=device)
            block_w = 256 if self.width >= 256 else 128
            use_pdl = _supports_pdl(device)
            torch.library.wrap_triton(_pack_window_indices_kernel)[
                (triton.cdiv(self.width, block_w), tokens)
            ](
                m.positions,
                m.requests,
                m.state_rows,
                m.starts,
                m.lengths,
                m.starts if replay_start is None else replay_start,
                m.positions if visible is None else visible[0],
                m.positions if visible is None else visible[1],
                window_slots,
                window_indices,
                window_lengths,
                WIDTH=self.width,
                WINDOW_PAGE_SIZE=self.window_page_size,
                IS_DECODE=self.mode == "decode",
                IS_DRAFT=self.mode == "draft",
                HAS_REPLAY_START=replay_start is not None,
                HAS_VISIBLE=visible is not None,
                BLOCK_W=block_w,
                USE_PDL=use_pdl,
                num_warps=4 if block_w >= 256 else 2,
                launch_pdl=use_pdl,
            )
            return WindowIndices(window_slots, window_indices, window_lengths, self.window_page_size)
        offsets = torch.arange(self.width, device=m.positions.device)
        live, position = m.positions >= 0, m.positions.clamp_min(0)
        rows, starts = m.state_rows[m.requests], m.starts[m.requests]
        left = (position - 127).clamp_min(0)
        if replay_start is not None:
            available = position + 1 - replay_start[m.requests]
            left = position - available.clamp(0, 128) + 1
        right = position
        if visible is not None:
            image_left, image_right = visible
            left = torch.minimum(left, position - image_left)
            right = position + image_right
        lengths = torch.where(live, right - left + 1, 0)
        positions = left[:, None] + offsets
        if self.mode == "decode":
            slots = rows * 128 + position % 128
            indices = rows[:, None] * 128 + positions % 128
        else:
            base = m.requests * self.window_page_size
            slots = base + 128 + position - starts
            indices = torch.where(
                positions < starts[:, None], positions % 128, 128 + positions - starts[:, None])
            indices = indices + base[:, None]
            if self.mode == "draft":
                context = starts.clamp(max=128)
                lengths = torch.where(live, context + m.lengths[m.requests], 0)
                indices = base[:, None] + torch.where(
                    offsets < context[:, None], offsets, 128 + offsets - context[:, None])
        window_slots = torch.where(live, slots, -1)
        window_indices = torch.where(offsets < lengths[:, None], indices, -1).to(torch.int32)
        window_lengths = lengths.to(torch.int32)
        if window_indices.is_cuda:
            window_slots = torch.ops.flare.snapshot(window_slots)
            window_indices = torch.ops.flare.snapshot(window_indices)
            window_lengths = torch.ops.flare.snapshot(window_lengths)
        return WindowIndices(window_slots, window_indices, window_lengths, self.window_page_size)

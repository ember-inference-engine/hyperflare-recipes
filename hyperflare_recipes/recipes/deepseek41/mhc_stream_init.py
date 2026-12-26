# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused 4-stream hyperconnection residual and ``pre_mix`` initialization."""

from __future__ import annotations

try:
    import torch
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - pure-stdlib test environments
    torch = None
    triton = None
    tl = None

MHC_STREAMS = 4
MHC_STREAM_INIT_BLOCK_H = 512
MHC_STREAM_INIT_MAX_HIDDEN = 65536


def _positive_int(value: int, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _nonnegative_int(value: int, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def mhc_stream_init_grid(
    rows: int,
    hidden: int,
    *,
    block_h: int = MHC_STREAM_INIT_BLOCK_H,
) -> tuple[int, int]:
    """Return the ``(rows, hidden_blocks)`` Triton grid for fused mHC stream init."""
    rows = _positive_int(rows, label="rows")
    hidden = _positive_int(hidden, label="hidden")
    block_h = _positive_int(block_h, label="block_h")
    return rows, (hidden + block_h - 1) // block_h


def mhc_stream_init_read_bytes_saved(
    rows: int,
    hidden: int,
    *,
    elem_bytes: int = 2,
    indexed: bool = False,
) -> int:
    """Return embedding read + intermediate traffic saved by fusing 4-stream init.

    Eager ``embedding[:, None, :].expand(-1, 4, -1).contiguous()`` reads each
    embedding element once per output stream (4 reads per element), and indexed
    row-sharded paths first materialize an ``index_select`` copy (+2 passes).
    The fused kernel loads each source element once into registers and stores
    all four streams plus ``pre_mix = [1, 0, 0, 0]``.
    """
    rows = _nonnegative_int(rows, label="rows")
    hidden = _positive_int(hidden, label="hidden")
    elem_bytes = _positive_int(elem_bytes, label="elem_bytes")
    saved_passes = (MHC_STREAMS - 1) + (2 if indexed else 0)
    return rows * hidden * elem_bytes * saved_passes


def can_fuse_mhc_stream_init(embedding, row_indices=None) -> bool:
    """Return whether ``embedding`` (and optional ``row_indices``) fits the fused Triton kernel."""
    if torch is None or triton is None or tl is None:
        return False
    if not (
        isinstance(embedding, torch.Tensor)
        and embedding.is_cuda
        and embedding.ndim == 2
        and embedding.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and embedding.shape[0] > 0
        and 0 < embedding.shape[1] <= MHC_STREAM_INIT_MAX_HIDDEN
        and embedding.stride(1) == 1
        and embedding.stride(0) >= embedding.shape[1]
    ):
        return False
    if row_indices is not None:
        if not (
            isinstance(row_indices, torch.Tensor)
            and row_indices.is_cuda
            and row_indices.device == embedding.device
            and row_indices.ndim == 1
            and row_indices.shape[0] > 0
            and row_indices.is_contiguous()
            and row_indices.dtype in (torch.int32, torch.int64)
        ):
            return False
    return True


if triton is not None and tl is not None:

    @triton.jit(do_not_specialize=("emb_row_stride", "src_rows"))
    def _init_mhc_streams_kernel(
        Embedding,
        RowIndices,
        Residual,
        PreMix,
        emb_row_stride,
        src_rows,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_INDICES: tl.constexpr,
        USE_PDL: tl.constexpr = False,
    ):
        """Broadcast ``embedding`` (with optional row gather) to 4 streams and write ``pre_mix=[1,0,0,0]``."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        row = tl.program_id(0).to(tl.int64)
        col_block = tl.program_id(1).to(tl.int64)
        if HAS_INDICES:
            raw_src = tl.load(RowIndices + row).to(tl.int64)
            src_rows_i64 = tl.full((), 0, tl.int64) + src_rows
            src_row = tl.minimum(tl.maximum(raw_src, 0), src_rows_i64 - 1)
        else:
            src_row = row
        cols = col_block * BLOCK_H + tl.arange(0, BLOCK_H)
        in_h = cols < H
        emb_stride_i64 = tl.full((), 0, tl.int64) + emb_row_stride
        val = tl.load(Embedding + src_row * emb_stride_i64 + cols, mask=in_h, other=0.0)
        h_i64 = tl.full((), H, tl.int64)
        dst_base = Residual + row * (4 * h_i64)
        tl.store(dst_base + cols, val, mask=in_h)
        tl.store(dst_base + h_i64 + cols, val, mask=in_h)
        tl.store(dst_base + 2 * h_i64 + cols, val, mask=in_h)
        tl.store(dst_base + 3 * h_i64 + cols, val, mask=in_h)
        if col_block == 0:
            pm_cols = tl.arange(0, 4)
            pm_vals = tl.where(pm_cols == 0, 1.0, 0.0).to(tl.float32)
            tl.store(PreMix + row * 4 + pm_cols, pm_vals)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def init_mhc_streams(embedding, *, row_indices=None):
    """Initialize 4-stream residual ``(rows, 4, H)`` and ``pre_mix`` ``(rows, 4)`` in one kernel on CUDA.

    Falls back to the eager broadcast/zero/fill sequence for CPU tensors, empty
    batches, or non-standard layouts while maintaining 0-ULP bitwise parity.
    """
    if can_fuse_mhc_stream_init(embedding, row_indices=row_indices):
        from hyperflare_recipes.components.shortlist_topk import _supports_pdl

        src_rows = int(embedding.shape[0])
        hidden = int(embedding.shape[1])
        rows = src_rows if row_indices is None else int(row_indices.shape[0])
        residual = torch.empty((rows, MHC_STREAMS, hidden), dtype=embedding.dtype, device=embedding.device)
        pre_mix = torch.empty((rows, MHC_STREAMS), dtype=torch.float32, device=embedding.device)
        use_pdl = _supports_pdl(embedding.device)
        launch_kwargs = {"num_warps": 2, "launch_pdl": True} if use_pdl else {"num_warps": 2}
        grid = mhc_stream_init_grid(rows, hidden, block_h=MHC_STREAM_INIT_BLOCK_H)
        torch.library.wrap_triton(_init_mhc_streams_kernel)[grid](
            embedding,
            embedding if row_indices is None else row_indices,
            residual,
            pre_mix,
            int(embedding.stride(0)),
            src_rows,
            H=hidden,
            BLOCK_H=MHC_STREAM_INIT_BLOCK_H,
            HAS_INDICES=row_indices is not None,
            USE_PDL=use_pdl,
            **launch_kwargs,
        )
        return residual, pre_mix

    src = embedding if row_indices is None else torch.index_select(embedding, 0, row_indices)
    residual = src[:, None, :].expand(-1, MHC_STREAMS, -1).contiguous()
    pre_mix = torch.zeros((residual.shape[0], MHC_STREAMS), dtype=torch.float32, device=embedding.device)
    pre_mix[:, 0].fill_(1)
    return residual, pre_mix

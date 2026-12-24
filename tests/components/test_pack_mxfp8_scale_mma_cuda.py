# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Small synthetic-tensor CUDA parity, edge-case & torch.compile tests for pack_mxfp8_scale_mma."""

from __future__ import annotations

import os
import pytest
import torch

from hyperflare_recipes.components import mhc_overlap
from hyperflare_recipes.components.mhc_overlap import pack_mxfp8_scale_mma


pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)


def _reference_pack_mxfp8_scale_mma(scale_rows: torch.Tensor, hidden: int) -> torch.Tensor:
    hidden = int(hidden)
    rows = scale_rows.shape[0]
    padded_rows = ((rows + 127) // 128) * 128
    if padded_rows != rows:
        padded = torch.full(
            (padded_rows, scale_rows.shape[1]),
            127,
            dtype=scale_rows.dtype,
            device=scale_rows.device,
        )
        padded[:rows].copy_(scale_rows)
        scale_rows = padded
    m_tiles, k_tiles = padded_rows // 128, hidden // 128
    return (
        scale_rows.view(m_tiles, 4, 32, k_tiles, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(1, m_tiles, k_tiles, 32, 4, 4)
    )


def _make_distinct_scales(rows: int, hidden: int, device: torch.device) -> torch.Tensor:
    cols = hidden // 32
    r = torch.arange(rows, device=device, dtype=torch.int64)[:, None]
    c = torch.arange(cols, device=device, dtype=torch.int64)[None, :]
    return ((r * 37 + c * 13 + 5) & 0xFF).to(torch.uint8).contiguous()


class _LibraryProxy:
    def __init__(self, orig_library, launches: list):
        self._orig = orig_library
        self._launches = launches

    def wrap_triton(self, fn):
        wrapped = self._orig.wrap_triton(fn)

        def _grid_proxy(grid):
            launcher = wrapped[grid]

            def _call(*args, **kwargs):
                self._launches.append((fn.__name__, grid, kwargs.get("K_BLOCK"), kwargs.get("launch_pdl")))
                return launcher(*args, **kwargs)

            return _call

        class _Subscriptable:
            def __getitem__(self, grid):
                return _grid_proxy(grid)

        return _Subscriptable()

    def __getattr__(self, name):
        return getattr(self._orig, name)


class _TorchProxy:
    def __init__(self, orig_torch, launches: list):
        self._orig = orig_torch
        self.library = _LibraryProxy(orig_torch.library, launches)

    def __getattr__(self, name):
        return getattr(self._orig, name)


def test_pack_mxfp8_scale_mma_cuda_parity_and_edge_cases(monkeypatch):
    device = torch.device("cuda")

    # 1. Exact bit-for-bit parity across decode, verify, boundary rows 31/32/127/128,
    #    non-mult-4 k_tiles (hidden=384), and K_BLOCK=4 prefill (rows=641, hidden=512).
    for rows, hidden in (
        (1, 128),
        (6, 5120),
        (31, 5120),
        (32, 5120),
        (33, 384),
        (127, 256),
        (128, 256),
        (129, 5120),
        (641, 512),
        (641, 384),
    ):
        scales = _make_distinct_scales(rows, hidden, device)
        got = pack_mxfp8_scale_mma(scales, hidden)
        ref = _reference_pack_mxfp8_scale_mma(scales, hidden)
        assert got.shape == ref.shape
        assert got.dtype == torch.uint8
        assert got.is_contiguous()
        assert torch.equal(got, ref), f"mismatch for rows={rows}, hidden={hidden}"

    # 2. Contiguous-but-byte-offset-1 slice: raw[1:].view(M, H // 32) (unaligned base ptr).
    for rows, hidden in ((1, 5120), (17, 5120), (130, 384), (641, 512)):
        cols = hidden // 32
        raw = torch.full((rows * cols + 7,), 0xEE, dtype=torch.uint8, device=device)
        vals = _make_distinct_scales(rows, hidden, device)
        raw[1 : 1 + rows * cols].copy_(vals.reshape(-1))
        offset_view = raw[1 : 1 + rows * cols].view(rows, cols)
        assert offset_view.is_contiguous()
        assert offset_view.storage_offset() == 1
        assert torch.equal(pack_mxfp8_scale_mma(offset_view, hidden), _reference_pack_mxfp8_scale_mma(offset_view, hidden))

    # 3. M == 1 with arbitrary odd stride(0) (allowed by is_contiguous()) on aligned and offset-1 backing,
    #    plus M > 1 with odd row-padded stride(0) and stride(1) == 1.
    hidden = 5120
    cols = hidden // 32
    backing = torch.full((2048,), 0xDD, dtype=torch.uint8, device=device)
    row0 = _make_distinct_scales(1, hidden, device).reshape(-1)
    backing[:cols].copy_(row0)
    m1_odd_stride = torch.as_strided(backing, (1, cols), (999, 1), storage_offset=0)
    assert m1_odd_stride.is_contiguous()
    assert torch.equal(pack_mxfp8_scale_mma(m1_odd_stride, hidden), _reference_pack_mxfp8_scale_mma(m1_odd_stride, hidden))

    backing[1 : 1 + cols].copy_(row0)
    m1_odd_offset = torch.as_strided(backing, (1, cols), (999, 1), storage_offset=1)
    assert m1_odd_offset.is_contiguous()
    assert torch.equal(pack_mxfp8_scale_mma(m1_odd_offset, hidden), _reference_pack_mxfp8_scale_mma(m1_odd_offset, hidden))

    padded_odd = torch.full((35, cols + 1), 0xCC, dtype=torch.uint8, device=device)
    padded_odd[:, :cols].copy_(_make_distinct_scales(35, hidden, device))
    odd_row_slice = padded_odd[:, :cols]
    assert odd_row_slice.stride() == (cols + 1, 1)
    assert torch.equal(pack_mxfp8_scale_mma(odd_row_slice, hidden), _reference_pack_mxfp8_scale_mma(odd_row_slice, hidden))

    # 4. Module-local spy (never mutates global torch.library.wrap_triton):
    #    - M > 0 CUDA uint8 issues exactly 1 wrap_triton launch
    #    - M == 0 issues 0 launches
    #    - Non-uint8 dtypes & column-strided inputs fall back cleanly with 0 Triton launches
    launches: list = []
    with monkeypatch.context() as mp:
        mp.setattr(mhc_overlap, "torch", _TorchProxy(torch, launches))

        s6 = _make_distinct_scales(6, 5120, device)
        out6 = pack_mxfp8_scale_mma(s6, 5120)
        assert len(launches) == 1
        assert launches[0][0] == "_pack_mxfp8_scale_mma_kernel"
        assert launches[0][1] == (40, 1)
        assert launches[0][2] == 1
        assert torch.equal(out6, _reference_pack_mxfp8_scale_mma(s6, 5120))

        launches.clear()
        s641 = _make_distinct_scales(641, 512, device)
        out641 = pack_mxfp8_scale_mma(s641, 512)
        assert len(launches) == 1
        assert launches[0][1] == (1, 6)
        assert launches[0][2] == 4
        assert torch.equal(out641, _reference_pack_mxfp8_scale_mma(s641, 512))

        launches.clear()
        s0 = torch.empty((0, 160), dtype=torch.uint8, device=device)
        out0 = pack_mxfp8_scale_mma(s0, 5120)
        assert len(launches) == 0
        assert out0.shape == (1, 0, 40, 32, 4, 4)
        assert out0.dtype == torch.uint8

        # Non-byte dtype (int32) and transposed (stride(1) != 1) take ATen fallback with 0 Triton launches.
        launches.clear()
        s_i32 = torch.randint(0, 256, (10, 8), dtype=torch.int32, device=device)
        out_i32 = pack_mxfp8_scale_mma(s_i32, 256)
        assert len(launches) == 0
        assert torch.equal(out_i32, _reference_pack_mxfp8_scale_mma(s_i32, 256))

        launches.clear()
        s_trans = _make_distinct_scales(16, 256, device).t()  # shape (8, 16), stride (1, 8)
        out_trans = pack_mxfp8_scale_mma(s_trans, 512)
        assert len(launches) == 0
        assert torch.equal(out_trans, _reference_pack_mxfp8_scale_mma(s_trans, 512))

    # 5. torch.compile(fullgraph=True) parity on aligned, byte-offset-1, and M=1 odd-stride inputs.
    compiled_pack = torch.compile(pack_mxfp8_scale_mma, fullgraph=True)
    for rows, hidden in ((12, 5120), (130, 384), (641, 512)):
        s = _make_distinct_scales(rows, hidden, device)
        assert torch.equal(compiled_pack(s, hidden), _reference_pack_mxfp8_scale_mma(s, hidden))

    raw_c = torch.full((17 * 160 + 3,), 0xAA, dtype=torch.uint8, device=device)
    raw_c[1 : 1 + 17 * 160].copy_(_make_distinct_scales(17, 5120, device).reshape(-1))
    s_off_c = raw_c[1 : 1 + 17 * 160].view(17, 160)
    assert torch.equal(compiled_pack(s_off_c, 5120), _reference_pack_mxfp8_scale_mma(s_off_c, 5120))
    assert torch.equal(compiled_pack(m1_odd_stride, 5120), _reference_pack_mxfp8_scale_mma(m1_odd_stride, 5120))

# SPDX-License-Identifier: Apache-2.0

"""Prepared score selection with deterministic cutoff ties and input-position order."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.row_topk import PreparedRowTopK

_TILE = 512


@lru_cache(maxsize=16)
def _device_supports_pdl(device_index: int) -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device_index)
    return major >= 9


def _supports_pdl(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    return _device_supports_pdl(index)


@triton.jit
def _ordered_key(bits):
    bits = bits.to(tl.uint32)
    return tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)


@triton.jit
def _radix_cutoff_counts_impl(
    Scores, Indices, Lengths, Cutoffs, Greater, Ties, OutScores, OutIndices,
    WIDTH: tl.constexpr, K: tl.constexpr, TILES: tl.constexpr,
    BLOCK: tl.constexpr, ROW_BLOCK: tl.constexpr, BITS: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Resolve the K-th ordered key and per-tile counts in one program per row."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0)
    length = tl.load(Lengths + row)
    if length > K:
        bins = tl.arange(0, 1 << BITS).to(tl.int64)
        remaining = length * 0 + K
        prefix = (length * 0).to(tl.uint32)
        resolved = length * 0
        CHUNK: tl.constexpr = 8192
        TILES_PER_CHUNK: tl.constexpr = CHUNK // BLOCK
        if ROW_BLOCK <= 16384:
            col = tl.arange(0, ROW_BLOCK)
            live = (col < length) & (col < WIDTH)
            bits = tl.load(Scores + row * WIDTH + col, mask=live, other=0.0).to(tl.uint32, bitcast=True)
            key = _ordered_key(bits)
            for p in tl.static_range(32 // BITS):
                if resolved == 0:
                    match = live if p == 0 else (live & ((key >> (32 - p * BITS)) == prefix))
                    digit = ((key >> (32 - (p + 1) * BITS)) & ((1 << BITS) - 1)).to(tl.int32)
                    hist = tl.histogram(digit, 1 << BITS, mask=match)
                    at_least = tl.cumsum(hist, 0, reverse=True)
                    packed = tl.max(tl.where(at_least >= remaining,
                                             (bins << 40) | ((at_least - hist).to(tl.int64) << 20) | hist.to(tl.int64),
                                             -1), 0)
                    above = ((packed >> 20) & 0xFFFFF).to(tl.int32)
                    remaining = remaining - above
                    prefix = (prefix << BITS) | (packed >> 40).to(tl.uint32)
                    if (packed & 0xFFFFF).to(tl.int32) == remaining:
                        resolved = length * 0 + (p + 1) * BITS
            if resolved == 0:
                resolved = length * 0 + 32
            lower = prefix << (32 - resolved).to(tl.uint32)
            cutoff = tl.min(tl.where(live & (key >= lower), key, 0xffffffff), 0)
            tl.store(Cutoffs + row, cutoff.to(tl.int32))
            greater = tl.sum(tl.reshape((live & (key > cutoff)).to(tl.int32), (ROW_BLOCK // BLOCK, BLOCK)), 1)
            ties = tl.sum(tl.reshape((live & (key == cutoff)).to(tl.int32), (ROW_BLOCK // BLOCK, BLOCK)), 1)
            tiles = tl.arange(0, ROW_BLOCK // BLOCK)
            tl.store(Greater + row * TILES + tiles, greater, mask=tiles < TILES)
            tl.store(Ties + row * TILES + tiles, ties, mask=tiles < TILES)
        else:
            # Stream 8192-element chunks for ROW_BLOCK > 16384 to eliminate 1,008 B/thread stack spills.
            for p in tl.static_range(32 // BITS):
                if resolved == 0:
                    hist = tl.zeros((1 << BITS,), dtype=tl.int32)
                    for base in range(0, ROW_BLOCK, CHUNK):
                        if base < length:
                            col = base + tl.arange(0, CHUNK)
                            live = (col < length) & (col < WIDTH)
                            bits = tl.load(Scores + row * WIDTH + col, mask=live, other=0.0).to(tl.uint32, bitcast=True)
                            key = _ordered_key(bits)
                            match = live if p == 0 else (live & ((key >> (32 - p * BITS)) == prefix))
                            digit = ((key >> (32 - (p + 1) * BITS)) & ((1 << BITS) - 1)).to(tl.int32)
                            hist += tl.histogram(digit, 1 << BITS, mask=match)
                    at_least = tl.cumsum(hist, 0, reverse=True)
                    packed = tl.max(tl.where(at_least >= remaining,
                                             (bins << 40) | ((at_least - hist).to(tl.int64) << 20) | hist.to(tl.int64),
                                             -1), 0)
                    above = ((packed >> 20) & 0xFFFFF).to(tl.int32)
                    remaining = remaining - above
                    prefix = (prefix << BITS) | (packed >> 40).to(tl.uint32)
                    if (packed & 0xFFFFF).to(tl.int32) == remaining:
                        resolved = length * 0 + (p + 1) * BITS
            if resolved == 0:
                resolved = length * 0 + 32
            lower = prefix << (32 - resolved).to(tl.uint32)
            cutoff = tl.full((), 0xffffffff, dtype=tl.uint32)
            for base in range(0, ROW_BLOCK, CHUNK):
                if base < length:
                    col = base + tl.arange(0, CHUNK)
                    live = (col < length) & (col < WIDTH)
                    bits = tl.load(Scores + row * WIDTH + col, mask=live, other=0.0).to(tl.uint32, bitcast=True)
                    key = _ordered_key(bits)
                    cutoff = tl.minimum(cutoff, tl.min(tl.where(live & (key >= lower), key, 0xffffffff), 0))
            tl.store(Cutoffs + row, cutoff.to(tl.int32))
            for base in range(0, ROW_BLOCK, CHUNK):
                tile_base = base // BLOCK
                tiles = tile_base + tl.arange(0, TILES_PER_CHUNK)
                if base < length:
                    col = base + tl.arange(0, CHUNK)
                    live = (col < length) & (col < WIDTH)
                    bits = tl.load(Scores + row * WIDTH + col, mask=live, other=0.0).to(tl.uint32, bitcast=True)
                    key = _ordered_key(bits)
                    greater = tl.sum(tl.reshape((live & (key > cutoff)).to(tl.int32), (TILES_PER_CHUNK, BLOCK)), 1)
                    ties = tl.sum(tl.reshape((live & (key == cutoff)).to(tl.int32), (TILES_PER_CHUNK, BLOCK)), 1)
                    tl.store(Greater + row * TILES + tiles, greater, mask=tiles < TILES)
                    tl.store(Ties + row * TILES + tiles, ties, mask=tiles < TILES)
                else:
                    z = tl.zeros((TILES_PER_CHUNK,), dtype=tl.int32)
                    tl.store(Greater + row * TILES + tiles, z, mask=tiles < TILES)
                    tl.store(Ties + row * TILES + tiles, z, mask=tiles < TILES)
    elif length <= 0:
        kcol = tl.arange(0, K)
        tl.store(OutScores + row * K + kcol, tl.full((K,), -float("inf"), dtype=tl.float32))
        tl.store(OutIndices + row * K + kcol, tl.full((K,), -1, dtype=tl.int32))
    else:
        kcol = tl.arange(0, K)
        underfull = (kcol < length) & (kcol < WIDTH)
        ids = tl.load(Indices + row * WIDTH + kcol, mask=underfull, other=-1)
        values = tl.load(Scores + row * WIDTH + kcol, mask=underfull, other=-float("inf"))
        tl.store(OutScores + row * K + kcol, values)
        tl.store(OutIndices + row * K + kcol, tl.maximum(ids, -1))
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _radix_cutoff_counts(Scores, Indices, Lengths, Cutoffs, Greater, Ties, OutScores, OutIndices,
                         WIDTH: tl.constexpr, K: tl.constexpr, TILES: tl.constexpr,
                         BLOCK: tl.constexpr, ROW_BLOCK: tl.constexpr, BITS: tl.constexpr):
    _radix_cutoff_counts_impl(
        Scores, Indices, Lengths, Cutoffs, Greater, Ties, OutScores, OutIndices,
        WIDTH=WIDTH, K=K, TILES=TILES, BLOCK=BLOCK, ROW_BLOCK=ROW_BLOCK, BITS=BITS, USE_PDL=False,
    )


@triton.jit
def _radix_cutoff_counts_pdl(Scores, Indices, Lengths, Cutoffs, Greater, Ties, OutScores, OutIndices,
                             WIDTH: tl.constexpr, K: tl.constexpr, TILES: tl.constexpr,
                             BLOCK: tl.constexpr, ROW_BLOCK: tl.constexpr, BITS: tl.constexpr):
    _radix_cutoff_counts_impl(
        Scores, Indices, Lengths, Cutoffs, Greater, Ties, OutScores, OutIndices,
        WIDTH=WIDTH, K=K, TILES=TILES, BLOCK=BLOCK, ROW_BLOCK=ROW_BLOCK, BITS=BITS, USE_PDL=True,
    )


@triton.jit
def _cutoff_impl(Selected, Lengths, Cutoffs, K: tl.constexpr, BLOCK: tl.constexpr, USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0)
    cutoff = tl.full((), 0, tl.uint32)
    if tl.load(Lengths + row) > K:
        col = tl.arange(0, BLOCK)
        if K == BLOCK:
            bits = tl.load(Selected + row * K + col)
            keys = _ordered_key(bits)
        else:
            bits = tl.load(Selected + row * K + col, col < K, other=0)
            keys = tl.where(col < K, _ordered_key(bits), 0xffffffff)
        cutoff = tl.min(keys, 0)
    tl.store(Cutoffs + row, cutoff.to(tl.int32))
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _cutoff(Selected, Lengths, Cutoffs, K: tl.constexpr, BLOCK: tl.constexpr):
    _cutoff_impl(Selected, Lengths, Cutoffs, K=K, BLOCK=BLOCK, USE_PDL=False)


@triton.jit
def _cutoff_pdl(Selected, Lengths, Cutoffs, K: tl.constexpr, BLOCK: tl.constexpr):
    _cutoff_impl(Selected, Lengths, Cutoffs, K=K, BLOCK=BLOCK, USE_PDL=True)


@triton.jit
def _counts_impl(
    Scores, Lengths, Cutoffs, Greater, Ties,
    WIDTH: tl.constexpr, K: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row, tile = tl.program_id(0), tl.program_id(1)
    length = tl.load(Lengths + row)
    if (length <= K) | (tile * BLOCK >= length):
        tl.store(Greater + row * TILES + tile, 0)
        tl.store(Ties + row * TILES + tile, 0)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    col = tile * BLOCK + tl.arange(0, BLOCK)
    live = (col < length) & (col < WIDTH)
    bits = tl.load(Scores + row * WIDTH + col, live, other=0)
    cutoff = tl.load(Cutoffs + row).to(tl.uint32)
    keys = _ordered_key(bits)
    tl.store(Greater + row * TILES + tile, tl.sum((live & (keys > cutoff)).to(tl.int32), 0))
    tl.store(Ties + row * TILES + tile, tl.sum((live & (keys == cutoff)).to(tl.int32), 0))
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _counts(Scores, Lengths, Cutoffs, Greater, Ties,
            WIDTH: tl.constexpr, K: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    _counts_impl(Scores, Lengths, Cutoffs, Greater, Ties, WIDTH=WIDTH, K=K, TILES=TILES, BLOCK=BLOCK, USE_PDL=False)


@triton.jit
def _counts_pdl(Scores, Lengths, Cutoffs, Greater, Ties,
                WIDTH: tl.constexpr, K: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    _counts_impl(Scores, Lengths, Cutoffs, Greater, Ties, WIDTH=WIDTH, K=K, TILES=TILES, BLOCK=BLOCK, USE_PDL=True)


@triton.jit
def _emit_impl(
    Scores, Indices, Lengths, Cutoffs, Greater, Ties, OutScores, OutIndices,
    WIDTH: tl.constexpr, K: tl.constexpr, TILES: tl.constexpr,
    BLOCK: tl.constexpr, COUNT_BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row, tile = tl.program_id(0), tl.program_id(1)
    length = tl.load(Lengths + row)
    if (length <= K) | (tile * BLOCK >= length):
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    tile_gt = tl.load(Greater + row * TILES + tile)
    tile_eq = tl.load(Ties + row * TILES + tile)
    if (tile_gt == 0) & (tile_eq == 0):
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    bins = tl.arange(0, COUNT_BLOCK)
    in_tiles = bins < TILES
    greater = tl.load(Greater + row * TILES + bins, in_tiles, other=0)
    ties = tl.load(Ties + row * TILES + bins, in_tiles, other=0)
    before = bins < tile
    greater_before = tl.sum(tl.where(before, greater, 0), 0)
    ties_before = tl.sum(tl.where(before, ties, 0), 0)
    needed = K - tl.sum(greater, 0)
    if (tile_gt == 0) & (ties_before >= needed):
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    cutoff = tl.load(Cutoffs + row).to(tl.uint32)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    live = (col < length) & (col < WIDTH)
    bits = tl.load(Scores + row * WIDTH + col, live, other=0)
    keys = _ordered_key(bits)
    gt = live & (keys > cutoff)
    if (tile_eq > 0) & (ties_before < needed):
        eq = live & (keys == cutoff)
        tie_prefix = ties_before + tl.cumsum(eq.to(tl.int32), 0)
        accepted = gt | (eq & (tie_prefix <= needed))
    else:
        accepted = gt
    prefix = greater_before + tl.minimum(ties_before, needed)
    destination = prefix + tl.cumsum(accepted.to(tl.int32), 0) - 1
    ids = tl.load(Indices + row * WIDTH + col, accepted, other=-1)
    # The selector cutoff guarantees G <= K <= G + E, hence exactly K
    # disjoint destinations. Negative IDs consume slots and map to -1.
    bounded = accepted & (destination >= 0) & (destination < K)
    tl.store(OutScores + row * K + destination, bits, bounded)
    tl.store(OutIndices + row * K + destination, tl.where(ids >= 0, ids, -1), bounded)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _emit(Scores, Indices, Lengths, Cutoffs, Greater, Ties, OutScores, OutIndices,
          WIDTH: tl.constexpr, K: tl.constexpr, TILES: tl.constexpr,
          BLOCK: tl.constexpr, COUNT_BLOCK: tl.constexpr):
    _emit_impl(
        Scores, Indices, Lengths, Cutoffs, Greater, Ties, OutScores, OutIndices,
        WIDTH=WIDTH, K=K, TILES=TILES, BLOCK=BLOCK, COUNT_BLOCK=COUNT_BLOCK, USE_PDL=False,
    )


@triton.jit
def _emit_pdl(Scores, Indices, Lengths, Cutoffs, Greater, Ties, OutScores, OutIndices,
              WIDTH: tl.constexpr, K: tl.constexpr, TILES: tl.constexpr,
              BLOCK: tl.constexpr, COUNT_BLOCK: tl.constexpr):
    _emit_impl(
        Scores, Indices, Lengths, Cutoffs, Greater, Ties, OutScores, OutIndices,
        WIDTH=WIDTH, K=K, TILES=TILES, BLOCK=BLOCK, COUNT_BLOCK=COUNT_BLOCK, USE_PDL=True,
    )


def validate_ordered_topk(scores, lengths, indices, output_scores, output_indices, cutoffs, greater, ties):
    if scores.ndim != 2 or output_indices.ndim != 2:
        raise ValueError('ordered row top-k requires score and output matrices')
    rows, width = scores.shape
    topk = output_indices.shape[1]
    if min(rows, width) <= 0 or topk not in (512, 1024, 2048) or max(rows * width, rows * topk) >= 2**31:
        raise ValueError('ordered row top-k requires supported positive int32 geometry')
    tiles = triton.cdiv(width, _TILE)
    expected = ((scores, (rows, width), torch.float32), (lengths, (rows,), torch.int32),
        (indices, (rows, width), torch.int32), (output_scores, (rows, topk), torch.float32),
        (output_indices, (rows, topk), torch.int32), (cutoffs, (rows,), torch.int32),
        (greater, (rows, tiles), torch.int32), (ties, (rows, tiles), torch.int32))
    for value, shape, dtype in expected:
        if value.shape != shape or value.dtype != dtype or value.device != scores.device or not value.is_contiguous():
            raise ValueError('ordered row top-k tensors require matching contiguous shapes, dtypes and devices')
    spans = [(value.untyped_storage()._cdata, value.storage_offset() * value.element_size(),
              value.numel() * value.element_size()) for value, _, _ in expected]
    for index, (storage, begin, size) in enumerate(spans[3:], 3):
        if any(storage == other and begin < offset + extent and offset < begin + size
               for other, offset, extent in spans[:index]):
            raise ValueError('ordered row top-k outputs and metadata must be disjoint from all live operands')


class PreparedOrderedRowTopK:
    """Select positions by FP32 bit-key rank, breaking cutoff ties by input position.

    Selected score bits and mapped IDs are emitted together in input order.
    Lengths must lie in [0,width]. IDs do not affect ranking; selected negative
    IDs map to -1. Signed zeros and NaN payloads retain the selector's ordered
    UInt32 keys. Rows with length <= K retain the selector's input-order copy
    and (-inf,-1) padding. Replicas agree when their input bytes are identical.

    The caller owns all metadata through ``buffers``. Serial invocations may
    reuse it; overlapping invocations require separate storage.
    """

    def __init__(self, scores, lengths, indices, output_scores, output_indices, *, session, name, buffers, radix=None):
        rows, width = scores.shape
        self.rows, self.width, self.topk = rows, width, output_indices.shape[1]
        self.radix = width <= 32768 if radix is None else radix
        if type(self.radix) is not bool or self.radix and width > 32768:
            raise ValueError("radix ordered top-k requires widths through 32768")
        self.tiles = triton.cdiv(width, _TILE)
        self.cutoffs = buffers.zeros((rows,), torch.int32)
        self.greater = buffers.zeros((rows, self.tiles), torch.int32)
        self.ties = buffers.zeros((rows, self.tiles), torch.int32)
        validate_ordered_topk(scores, lengths, indices, output_scores, output_indices,
                              self.cutoffs, self.greater, self.ties)
        self.scores, self.lengths, self.indices = scores, lengths, indices
        self.output_scores, self.output = output_scores, output_indices
        self.selection = PreparedRowTopK(scores, lengths, indices, output_scores, output_indices,
                                         session=session, name=name)
        self.plan = self.selection.plan

    def functional(self, *, session):
        self.selection.functional(session=session)
        self.scores = self.lengths = self.indices = self.output_scores = self.output = None
        self.cutoffs = self.greater = self.ties = None
        return self

    def __call__(self, scores=None, lengths=None, indices=None):
        return self._run(scores, lengths, indices)[0]

    def _run(self, scores=None, lengths=None, indices=None):
        if scores is None:
            scores, lengths, indices = self.scores, self.lengths, self.indices
            output_scores, output = self.output_scores, self.output
            cutoffs, greater, ties = self.cutoffs, self.greater, self.ties
        else:
            output_scores = torch.empty((self.rows, self.topk), dtype=torch.float32, device=scores.device)
            output = torch.empty_like(output_scores, dtype=torch.int32)
            cutoffs = torch.empty((self.rows,), dtype=torch.int32, device=scores.device)
            greater = torch.empty((self.rows, self.tiles), dtype=torch.int32, device=scores.device)
            ties = torch.empty_like(greater)
        use_pdl = _supports_pdl(scores.device)
        pdl_kw = {"launch_pdl": True} if use_pdl else {}
        if self.radix:
            k_radix = _radix_cutoff_counts_pdl if use_pdl else _radix_cutoff_counts
            torch.library.wrap_triton(k_radix)[(self.rows,)](
                scores, indices, lengths, cutoffs, greater, ties, output_scores, output,
                WIDTH=self.width, K=self.topk, TILES=self.tiles, BLOCK=_TILE,
                ROW_BLOCK=max(_TILE, triton.next_power_of_2(self.width)), BITS=8, num_warps=16, **pdl_kw)
        else:
            self.selection(scores, lengths, indices, output_scores, output)
            k_cutoff = _cutoff_pdl if use_pdl else _cutoff
            k_counts = _counts_pdl if use_pdl else _counts
            torch.library.wrap_triton(k_cutoff)[(self.rows,)](
                output_scores.view(torch.int32), lengths, cutoffs,
                K=self.topk, BLOCK=triton.next_power_of_2(self.topk), num_warps=4, **pdl_kw)
            torch.library.wrap_triton(k_counts)[(self.rows, self.tiles)](
                scores.view(torch.int32), lengths, cutoffs, greater, ties,
                WIDTH=self.width, K=self.topk, TILES=self.tiles, BLOCK=_TILE, num_warps=4, **pdl_kw)
        k_emit = _emit_pdl if use_pdl else _emit
        torch.library.wrap_triton(k_emit)[(self.rows, self.tiles)](
            scores.view(torch.int32), indices, lengths, cutoffs, greater, ties,
            output_scores.view(torch.int32), output, WIDTH=self.width, K=self.topk,
            TILES=self.tiles, BLOCK=_TILE, COUNT_BLOCK=triton.next_power_of_2(self.tiles), num_warps=4, **pdl_kw)
        return output, output_scores

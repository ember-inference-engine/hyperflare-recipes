# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Commit accepted token prefixes from packed staging into multiple byte rings."""

import torch
import triton
import triton.language as tl

from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.persistent import persistent_copy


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
def _commit(Staged, Backing, Offsets, Rows, Starts, Lengths, ROW_STRIDE: tl.constexpr,
            STAGED_STRIDE: tl.constexpr, REGION_STRIDE: tl.constexpr,
            ROWS_STRIDE: tl.constexpr, STARTS_STRIDE: tl.constexpr, LENGTHS_STRIDE: tl.constexpr,
            WINDOW: tl.constexpr, RECORD: tl.constexpr, BLOCK: tl.constexpr,
            STAGED_OFFSET: tl.constexpr = 0, IS_POW2_WINDOW: tl.constexpr = False,
            USE_PDL: tl.constexpr = False, CAN_VEC8: tl.constexpr = False,
            BLOCK_I64: tl.constexpr = 16):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    item = tl.program_id(0).to(tl.int64)
    request = tl.program_id(1).to(tl.int64)
    region = tl.program_id(2).to(tl.int64)
    row = tl.load(Rows + request * ROWS_STRIDE).to(tl.int64)
    length = tl.load(Lengths + request * LENGTHS_STRIDE).to(tl.int64)
    token = tl.maximum(0, length - WINDOW) + item
    if (row > 0) & (token < length):
        start = tl.load(Starts + request * STARTS_STRIDE).to(tl.int64)
        offset = tl.load(Offsets + region).to(tl.int64)
        pos = start + token
        if IS_POW2_WINDOW:
            ring_slot = tl.where(pos >= 0, pos & (WINDOW - 1), pos % WINDOW)
        else:
            ring_slot = pos % WINDOW
        src_byte_off = (
            region * REGION_STRIDE
            + request * STAGED_STRIDE
            + (STAGED_OFFSET + token) * RECORD
        )
        dst_byte_off = row * ROW_STRIDE + offset + ring_slot * RECORD
        if CAN_VEC8:
            src_ptr = Staged + src_byte_off
            dst_ptr = Backing + dst_byte_off
            # Check exact device base-pointer 8-byte alignment on GPU so even a
            # post-functional() runtime staging view with storage_offset % 8 != 0
            # under torch.compile(fullgraph=True) safely falls back to bytes.
            base_misaligned = (
                tl.cast(Staged, tl.uint64).to(tl.int64)
                | tl.cast(Backing, tl.uint64).to(tl.int64)
            ) & 7
            if base_misaligned == 0:
                lane8 = tl.arange(0, BLOCK_I64)
                in_rec8 = lane8 < (RECORD // 8)
                val8 = tl.load(
                    src_ptr.to(tl.pointer_type(tl.int64)) + lane8,
                    mask=in_rec8,
                    other=0,
                    eviction_policy="evict_first",
                )
                tl.store(
                    dst_ptr.to(tl.pointer_type(tl.int64)) + lane8,
                    val8,
                    mask=in_rec8,
                )
            else:
                for base_b in tl.static_range(0, RECORD, BLOCK_I64):
                    lane_b = base_b + tl.arange(0, BLOCK_I64)
                    in_rec_b = lane_b < RECORD
                    val_b = tl.load(
                        src_ptr + lane_b,
                        mask=in_rec_b,
                        other=0,
                        eviction_policy="evict_first",
                    )
                    tl.store(dst_ptr + lane_b, val_b, mask=in_rec_b)
        else:
            lane = tl.arange(0, BLOCK)
            in_rec = lane < RECORD
            value = tl.load(
                Staged + src_byte_off + lane,
                mask=in_rec,
                other=0,
                eviction_policy="evict_first",
            )
            tl.store(Backing + dst_byte_off + lane, value, mask=in_rec)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


class PreparedRingCommit:
    """Commit per-region staging produced inside a speculative forward.

    Admission validates distinct positive destination rows and bounds accepted
    counts by token_capacity. Row zero and unaccepted ring records are preserved.
    The complete backing tensor exposes mutations to forward compilation.
    """

    def __init__(self, backing, offsets, rows, starts, *, token_capacity, window_tokens, record_bytes,
                 staging=None, compact_staging=False):
        if (backing.device.type != "cuda" or backing.dtype != torch.uint8 or backing.ndim != 2
                or backing.stride(1) != 1 or backing.stride(0) < backing.shape[1]
                or rows.ndim != 1 or rows.numel() == 0 or starts.shape != rows.shape
                or rows.dtype != torch.int64 or starts.dtype != torch.int64
                or any(value.device != backing.device for value in (rows, starts))):
            raise ValueError("ring commits require byte rows and matching int64 row/position vectors")
        if any(type(value) is not int or value <= 0 for value in (token_capacity, window_tokens, record_bytes)):
            raise ValueError("ring and staging capacities must be positive integers")
        if compact_staging and token_capacity > window_tokens:
            raise ValueError("compact ring staging requires token_capacity <= window_tokens")
        offsets = tuple(offsets)
        size = window_tokens * record_bytes
        if (not offsets or any(type(offset) is not int or offset < 0 or offset + size > backing.shape[1]
                               for offset in offsets)
                or any(first + size > second for first, second in zip(sorted(offsets), sorted(offsets)[1:]))):
            raise ValueError("ring regions must be distinct non-overlapping fields within each backing row")
        self.backing, self.rows, self.starts = backing, rows, starts
        self.offsets = persistent_copy(torch.tensor(offsets, dtype=torch.int64, device=backing.device))
        record_numeric_tensor(self.offsets)
        from ignition.preparation.scratch import bind_scratch

        staged_tokens = token_capacity if compact_staging else window_tokens + token_capacity
        shape = (len(offsets), rows.numel(), staged_tokens * record_bytes)
        self.staging_shape, self.rows_shape = shape, tuple(rows.shape)
        self.compact_staging = bool(compact_staging)
        self.staged_offset = 0 if self.compact_staging else window_tokens
        self.staging = bind_scratch({"staging": (shape, torch.uint8)}, device=backing.device,
            workspace=None if staging is None else {"staging": staging})["staging"]
        self.staging.zero_()
        self.window_tokens, self.record_bytes = window_tokens, record_bytes
        self.grid = (min(token_capacity, window_tokens), rows.numel(), len(offsets))
        # Record whether all constant region offsets and record widths are 8-byte
        # multiples so _commit can use vectorized int64 loads/stores (66 x 8B = 528B)
        # whenever runtime device pointers are 8-byte aligned (checked on-device so
        # compiled post-functional() calls with misaligned storage_offset fall back).
        self._offsets_i64_aligned = bool(
            record_bytes % 8 == 0 and all(offset % 8 == 0 for offset in offsets)
        )

    def functional(self):
        self.staging = self.rows = self.starts = None
        return self

    def __call__(self, counts, *, staging, rows, starts):
        if counts.shape != self.rows_shape or counts.dtype not in (torch.int32, torch.int64) or counts.device != self.backing.device:
            raise ValueError("accepted counts must match the ring commit's request rows")
        if (
            tuple(staging.shape) != self.staging_shape
            or staging.dtype != torch.uint8
            or staging.device != self.backing.device
            or staging.stride(-1) != 1
        ):
            raise ValueError(
                f"ring commit staging must be unit-last-stride uint8 {self.staging_shape} "
                f"on {self.backing.device}, got {tuple(staging.shape)} {staging.dtype} "
                f"on {staging.device} (stride[-1]={staging.stride(-1)})"
            )
        if rows.shape != self.rows_shape or rows.dtype not in (torch.int32, torch.int64) or rows.device != self.backing.device:
            raise ValueError("ring commit rows must match the ring commit's request rows")
        if starts.shape != self.rows_shape or starts.dtype not in (torch.int32, torch.int64) or starts.device != self.backing.device:
            raise ValueError("ring commit starts must match the ring commit's request rows")
        use_pdl = _supports_pdl(self.backing.device)
        can_vec8 = bool(
            getattr(self, "_offsets_i64_aligned", False)
            and self.record_bytes % 8 == 0
            and self.backing.stride(0) % 8 == 0
            and staging.stride(0) % 8 == 0
            and staging.stride(1) % 8 == 0
        )
        block_i64 = max(16, triton.next_power_of_2(self.record_bytes // 8)) if can_vec8 else 16
        block_bytes = max(16, triton.next_power_of_2(self.record_bytes))
        num_warps = 2 if (can_vec8 and block_i64 <= 128) else 4
        torch.library.wrap_triton(_commit)[self.grid](
            staging, self.backing, self.offsets, rows, starts, counts,
            self.backing.stride(0), staging.stride(1), staging.stride(0),
            rows.stride(0), starts.stride(0), counts.stride(0),
            self.window_tokens, self.record_bytes, block_bytes,
            STAGED_OFFSET=self.staged_offset,
            IS_POW2_WINDOW=(self.window_tokens & (self.window_tokens - 1)) == 0,
            USE_PDL=use_pdl,
            CAN_VEC8=can_vec8,
            BLOCK_I64=block_i64,
            num_warps=num_warps,
            launch_pdl=use_pdl)

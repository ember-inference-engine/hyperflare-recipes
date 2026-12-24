# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Padded fixed-capacity per-slot compact CSF scale sub-arenas for live shadow experts.

Canonical cross-repo ABI shared by flashinfer-lil (CsfBlockPayload), hyperflare-recipes,
and Ember (6-plane P2P shadow swap with page_bases rebasing):

- ``CsfBlockPayload.num_experts == storage_experts == logical_experts * sections``
  (for DeepSeek V4.1 DP4-EP4: W13 uses ``sections = 2``, ``rows = 2304``, ``cols = 160``,
  ``S = 2 * (96 + K_l)``; W2 uses ``sections = 1``, ``rows = 5120``, ``cols = 72``,
  ``S = 96 + K_l``).
- ``record_capacity`` is aligned up to a positive multiple of 16
  (``max(16, align16(max_global_slot_exceptions))``), satisfying 4-element u32 inline
  CSF alignment and 16-byte DMA alignment with zero cross-slot straddling.
- Storage layout is a contiguous 1D ``uint8`` vector:
  1. 1024-byte header whose bytes ``0..8`` hold little-endian ``int64 values_offset``.
  2. ``bases``: ``uint8[S, rows]`` at offset ``1024``.
  3. ``codes``: ``uint8[S, rows * cols * bits // 8]`` at ``align16(bases_end)``.
  4. ``page_bases``: ``uint32[S, pages]`` at ``align16(codes_end)``, storing absolute
     record indices ``slot * record_capacity + local_page_first``. Unpublished or empty
     slots initialize ``page_bases[slot, :] = slot * record_capacity``.
  5. ``offsets``: ``uint16[S, prefixes]`` at ``align16(page_bases_end)``.
  6. ``record_positions``: ``uint16[S, record_capacity]`` at ``source_records = align16(offsets_end)``.
  7. ``record_values``: ``uint8[S, record_capacity]`` at ``values_offset = source_records + 2 * S * record_capacity``.
  Total bytes: ``align16(source_records + 3 * S * record_capacity)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import struct


_CSF_HEADER_BYTES = 1024
_CSF_RECORD_CAPACITY_ALIGNMENT = 16
_CSF_BITS = {"mxfp4": 1, "nvfp4": 4}
_CSF_EXCEPTION_RECORD_BYTES = {
    ".mxfp4_csf_exceptions": 4,
    ".csf32_exceptions": 2,
}


def _align16(value: int) -> int:
    return (int(value) + 15) // 16 * 16


def align_csf_record_capacity(max_exceptions: int) -> int:
    """Align a per-segment exception bound up to a positive multiple of 16."""
    if isinstance(max_exceptions, bool) or not isinstance(max_exceptions, int) or max_exceptions < 0:
        raise ValueError(
            f"max_exceptions must be a non-negative integer, got {max_exceptions!r}"
        )
    return max(_CSF_RECORD_CAPACITY_ALIGNMENT, _align16(max_exceptions))


@dataclass(frozen=True)
class CompactCsfScalePlane:
    """One fixed-stride section of a padded compact CSF payload storage tensor."""

    name: str
    offset: int
    dtype: str
    segment_stride: int
    slot_stride: int


@dataclass(frozen=True)
class CompactCsfSubArenaLayout:
    """Padded fixed-capacity per-segment ``source_records`` geometry for compact CSF scales."""

    rows: int
    columns: int
    quantization: str
    storage_experts: int
    sections: int
    record_capacity: int

    def __post_init__(self):
        if (
            type(self.rows) is not int or self.rows <= 0 or self.rows % 32
            or type(self.columns) is not int or self.columns <= 0
            or self.quantization not in _CSF_BITS
            or type(self.storage_experts) is not int or self.storage_experts <= 0
            or type(self.sections) is not int or self.sections <= 0
            or self.storage_experts % self.sections
            or type(self.record_capacity) is not int
            or self.record_capacity < _CSF_RECORD_CAPACITY_ALIGNMENT
            or self.record_capacity % _CSF_RECORD_CAPACITY_ALIGNMENT != 0
        ):
            raise ValueError(
                "compact CSF sub-arena requires positive 32-row-aligned geometry, known quantization, "
                "positive integral sections dividing storage experts, and a positive 16-aligned record capacity"
            )
        bits = _CSF_BITS[self.quantization]
        if (self.rows * self.columns * bits) % 8 != 0:
            raise ValueError("compact CSF code plane size must be an integer number of bytes")
        column_blocks = (self.columns + 1) // 2
        column_groups = (self.columns + 3) // 4
        blocks = self.rows // 32 * column_blocks
        groups = ((self.rows + 127) // 128) * column_groups
        pages = (groups + 31) // 32
        prefixes = groups + pages
        code_bytes = self.rows * self.columns * bits // 8
        bases_offset = _CSF_HEADER_BYTES
        codes_offset = _align16(bases_offset + self.storage_experts * self.rows)
        page_bases_offset = _align16(codes_offset + self.storage_experts * code_bytes)
        offsets_offset = _align16(page_bases_offset + self.storage_experts * pages * 4)
        source_records = _align16(offsets_offset + self.storage_experts * prefixes * 2)
        values_offset = source_records + 2 * self.storage_experts * self.record_capacity
        total_bytes = _align16(
            source_records + 3 * self.storage_experts * self.record_capacity
        )
        if self.storage_experts * self.record_capacity > 0xFFFFFFFF:
            raise ValueError("compact CSF record sub-arena count exceeds the 32-bit page-base range")
        for name, value in (
            ("bits", bits),
            ("column_blocks", column_blocks),
            ("column_groups", column_groups),
            ("blocks", blocks),
            ("groups", groups),
            ("pages", pages),
            ("prefixes", prefixes),
            ("code_bytes", code_bytes),
            ("bases_offset", bases_offset),
            ("codes_offset", codes_offset),
            ("page_bases_offset", page_bases_offset),
            ("offsets_offset", offsets_offset),
            ("source_records", source_records),
            ("values_offset", values_offset),
            ("total_bytes", total_bytes),
        ):
            object.__setattr__(self, name, value)

    @property
    def logical_experts(self) -> int:
        return self.storage_experts // self.sections

    @property
    def planes(self) -> tuple[CompactCsfScalePlane, ...]:
        """Return all six fixed-stride section planes in storage order."""
        sections = self.sections
        return (
            CompactCsfScalePlane(
                "bases", self.bases_offset, "uint8",
                self.rows, sections * self.rows,
            ),
            CompactCsfScalePlane(
                "codes", self.codes_offset, "uint8",
                self.code_bytes, sections * self.code_bytes,
            ),
            CompactCsfScalePlane(
                "page_bases", self.page_bases_offset, "uint32",
                self.pages * 4, sections * self.pages * 4,
            ),
            CompactCsfScalePlane(
                "offsets", self.offsets_offset, "uint16",
                self.prefixes * 2, sections * self.prefixes * 2,
            ),
            CompactCsfScalePlane(
                "record_positions", self.source_records, "uint16",
                2 * self.record_capacity, sections * 2 * self.record_capacity,
            ),
            CompactCsfScalePlane(
                "record_values", self.values_offset, "uint8",
                self.record_capacity, sections * self.record_capacity,
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return dict(
            rows=self.rows,
            columns=self.columns,
            quantization=self.quantization,
            storage_experts=self.storage_experts,
            sections=self.sections,
            record_capacity=self.record_capacity,
            source_records=self.source_records,
            values_offset=self.values_offset,
            total_bytes=self.total_bytes,
        )


def compact_csf_payload_max_exceptions(
    storage,
    *,
    rows: int,
    columns: int,
    quantization: str,
    storage_experts: int,
    sections: int,
) -> int:
    """Return the maximum per-segment exception record count stored in a compact CSF payload."""
    import torch

    layout = CompactCsfSubArenaLayout(
        rows=rows,
        columns=columns,
        quantization=quantization,
        storage_experts=storage_experts,
        sections=sections,
        record_capacity=_CSF_RECORD_CAPACITY_ALIGNMENT,
    )
    if (
        not isinstance(storage, torch.Tensor)
        or storage.dtype != torch.uint8
        or storage.ndim != 1
        or not storage.is_contiguous()
    ):
        raise ValueError("compact CSF payload storage must be a contiguous uint8 vector")
    if storage.numel() < 8:
        raise ValueError("compact CSF payload storage is missing its value-offset header")
    if storage.numel() < layout.source_records:
        raise ValueError("compact CSF payload storage does not cover its compact indexes")
    values_offset = int(storage[:8].view(torch.int64)[0].item())
    if values_offset < layout.source_records:
        raise ValueError("compact CSF payload value offset precedes the exception positions")
    position_bytes = values_offset - layout.source_records
    if position_bytes % 2:
        raise ValueError("compact CSF exception position array has an odd byte count")
    total_records = position_bytes // 2
    if values_offset + total_records > storage.numel():
        raise ValueError("compact CSF payload exception values exceed storage")

    pb_slice = storage[
        layout.page_bases_offset : layout.page_bases_offset + storage_experts * layout.pages * 4
    ]
    page_bases = (
        pb_slice.view(torch.int32).reshape(storage_experts, layout.pages).to(torch.int64)
        & 0xFFFFFFFF
    )
    offsets = (
        storage[
            layout.offsets_offset : layout.offsets_offset + storage_experts * layout.prefixes * 2
        ]
        .view(torch.int16)
        .reshape(storage_experts, layout.prefixes)
        .to(torch.int64)
        & 0xFFFF
    )
    starts = page_bases[:, 0]
    ends = page_bases[:, -1] + offsets[:, -1]
    counts = ends - starts
    if bool((counts < 0).any()) or bool((ends > total_records).any()):
        raise ValueError("compact CSF payload has invalid segment record bounds")
    return int(counts.max().item())


def compact_csf_bytes_max_exceptions(
    raw: bytes | bytearray,
    *,
    rows: int,
    columns: int,
    quantization: str,
    storage_experts: int,
    sections: int,
) -> int:
    """Pure-Python equivalent of ``compact_csf_payload_max_exceptions`` for CPU verification."""
    buf = bytes(raw)
    layout = CompactCsfSubArenaLayout(
        rows=rows,
        columns=columns,
        quantization=quantization,
        storage_experts=storage_experts,
        sections=sections,
        record_capacity=_CSF_RECORD_CAPACITY_ALIGNMENT,
    )
    if len(buf) < layout.source_records:
        raise ValueError("compact CSF storage shorter than source_records")
    (values_offset,) = struct.unpack_from("<q", buf, 0)
    if values_offset < layout.source_records or (values_offset - layout.source_records) % 2:
        raise ValueError("invalid compact CSF values_offset header")
    total_records = (values_offset - layout.source_records) // 2
    if values_offset + total_records > len(buf):
        raise ValueError("compact CSF values exceed buffer")
    max_count = 0
    for s in range(storage_experts):
        pb = struct.unpack_from(
            f"<{layout.pages}I", buf, layout.page_bases_offset + s * layout.pages * 4
        )
        offs = struct.unpack_from(
            f"<{layout.prefixes}H", buf, layout.offsets_offset + s * layout.prefixes * 2
        )
        count = pb[-1] + offs[-1] - pb[0]
        if count < 0 or pb[-1] + offs[-1] > total_records:
            raise ValueError(f"invalid compact CSF segment {s} bounds")
        if count > max_count:
            max_count = count
    return max_count


def repack_compact_csf_payload(
    storage,
    *,
    rows: int,
    columns: int,
    quantization: str,
    storage_experts: int,
    sections: int,
    record_capacity: int,
    allocate,
):
    """Copy a compact CSF payload into padded fixed-capacity per-segment record sub-arenas.

    Uses unsigned 32-bit ``page_bases`` arithmetic so rebasing stays exact up to
    ``0xFFFFFFFF`` records and empty/unpublished segments carry exact origin
    ``slot * record_capacity``.
    """
    import torch

    layout = CompactCsfSubArenaLayout(
        rows=rows,
        columns=columns,
        quantization=quantization,
        storage_experts=storage_experts,
        sections=sections,
        record_capacity=record_capacity,
    )
    if (
        not isinstance(storage, torch.Tensor)
        or storage.dtype != torch.uint8
        or storage.ndim != 1
        or not storage.is_contiguous()
    ):
        raise ValueError("compact CSF payload storage must be a contiguous uint8 vector")
    if storage.numel() < 8:
        raise ValueError("compact CSF payload storage is missing its value-offset header")
    if storage.numel() < layout.source_records:
        raise ValueError("compact CSF payload storage does not cover its compact indexes")
    old_values_offset = int(storage[:8].view(torch.int64)[0].item())
    if old_values_offset < layout.source_records:
        raise ValueError("compact CSF payload value offset precedes the exception positions")
    position_bytes = old_values_offset - layout.source_records
    if position_bytes % 2:
        raise ValueError("compact CSF exception position array has an odd byte count")
    total_records = position_bytes // 2
    if old_values_offset + total_records > storage.numel():
        raise ValueError("compact CSF payload exception values exceed storage")

    # Decode uint32 page_bases without sign-extension.
    pb_slice = storage[
        layout.page_bases_offset : layout.page_bases_offset + storage_experts * layout.pages * 4
    ]
    page_bases = (
        pb_slice.view(torch.int32).reshape(storage_experts, layout.pages).to(torch.int64)
        & 0xFFFFFFFF
    )
    offsets = (
        storage[
            layout.offsets_offset : layout.offsets_offset + storage_experts * layout.prefixes * 2
        ]
        .view(torch.int16)
        .reshape(storage_experts, layout.prefixes)
        .to(torch.int64)
        & 0xFFFF
    )
    starts = page_bases[:, 0]
    ends = page_bases[:, -1] + offsets[:, -1]
    counts = ends - starts
    if bool((counts < 0).any()):
        raise ValueError("compact CSF payload has negative segment record bounds")
    expected_starts = torch.cat((
        torch.zeros(1, dtype=torch.int64, device=storage.device),
        counts[:-1].cumsum(0),
    ))
    if not bool(torch.equal(starts, expected_starts)) or int(ends[-1].item()) != total_records:
        raise ValueError("compact CSF payload segment record offsets are not contiguous")
    if bool((counts > record_capacity).any()):
        raise ValueError(
            "compact CSF payload needs a larger per-segment record capacity than planned"
        )
    starts_list = starts.tolist()
    counts_list = counts.tolist()

    destination = allocate((layout.total_bytes,), dtype=torch.uint8, device=storage.device)
    destination.zero_()
    destination[: layout.source_records].copy_(storage[: layout.source_records])
    destination[:8].view(torch.int64).fill_(layout.values_offset)
    slot_bases = (
        torch.arange(storage_experts, dtype=torch.int64, device=storage.device)
        * record_capacity
    )
    start_tensor = torch.tensor(starts_list, dtype=torch.int64, device=storage.device)
    new_page_bases = page_bases - start_tensor[:, None] + slot_bases[:, None]
    if bool((new_page_bases < 0).any()) or bool((new_page_bases > 0xFFFFFFFF).any()):
        raise ValueError("compact CSF page bases exceed the unsigned 32-bit storage range")
    # Preserve exact 32-bit unsigned bit patterns regardless of torch uint32 support.
    new_pb_i32 = (new_page_bases - ((new_page_bases >> 31) << 32)).to(torch.int32)
    destination[
        layout.page_bases_offset : layout.page_bases_offset + storage_experts * layout.pages * 4
    ].view(torch.int32).reshape(storage_experts, layout.pages).copy_(new_pb_i32)

    old_positions = storage[
        layout.source_records : layout.source_records + 2 * total_records
    ].view(torch.int16)
    old_values = storage[old_values_offset : old_values_offset + total_records]
    new_positions = destination[
        layout.source_records : layout.source_records + 2 * storage_experts * record_capacity
    ].view(torch.int16)
    new_values = destination[
        layout.values_offset : layout.values_offset + storage_experts * record_capacity
    ]
    source_parts = []
    destination_parts = []
    for index, (start, count) in enumerate(zip(starts_list, counts_list, strict=True)):
        if count:
            source_parts.append(
                torch.arange(start, start + count, dtype=torch.int64, device=storage.device)
            )
            destination_parts.append(
                torch.arange(
                    index * record_capacity,
                    index * record_capacity + count,
                    dtype=torch.int64,
                    device=storage.device,
                )
            )
    if source_parts:
        source_index = torch.cat(source_parts)
        destination_index = torch.cat(destination_parts)
        new_positions.index_copy_(0, destination_index, old_positions[source_index])
        new_values.index_copy_(0, destination_index, old_values[source_index])
    return destination


def repack_compact_csf_bytes(raw: bytes | bytearray, layout: CompactCsfSubArenaLayout) -> bytearray:
    """Pure-Python byte-exact equivalent of ``repack_compact_csf_payload`` for CPU verification."""
    buf = bytes(raw)
    if len(buf) < layout.source_records:
        raise ValueError("compact CSF storage shorter than source_records")
    (old_values_offset,) = struct.unpack_from("<q", buf, 0)
    if old_values_offset < layout.source_records or (old_values_offset - layout.source_records) % 2:
        raise ValueError("invalid compact CSF values_offset header")
    total_records = (old_values_offset - layout.source_records) // 2
    if old_values_offset + total_records > len(buf):
        raise ValueError("compact CSF values exceed buffer")

    s_count = layout.storage_experts
    pages = layout.pages
    prefixes = layout.prefixes
    cap = layout.record_capacity
    pb = [
        list(struct.unpack_from(f"<{pages}I", buf, layout.page_bases_offset + s * pages * 4))
        for s in range(s_count)
    ]
    offs = [
        list(struct.unpack_from(f"<{prefixes}H", buf, layout.offsets_offset + s * prefixes * 2))
        for s in range(s_count)
    ]
    starts = [pb[s][0] for s in range(s_count)]
    ends = [pb[s][-1] + offs[s][-1] for s in range(s_count)]
    counts = [ends[s] - starts[s] for s in range(s_count)]
    cursor = 0
    for s in range(s_count):
        if counts[s] < 0 or starts[s] != cursor or counts[s] > cap:
            raise ValueError(f"invalid compact CSF segment {s} bounds: start={starts[s]} count={counts[s]}")
        cursor += counts[s]
    if cursor != total_records:
        raise ValueError("compact CSF segment totals do not match header record count")

    out = bytearray(layout.total_bytes)
    out[: layout.source_records] = buf[: layout.source_records]
    struct.pack_into("<q", out, 0, layout.values_offset)
    for s in range(s_count):
        base = s * cap
        rebased = [v - starts[s] + base for v in pb[s]]
        if any(v < base or v > base + cap for v in rebased):
            raise ValueError(f"rebased page_bases out of sub-arena bounds for segment {s}")
        struct.pack_into(f"<{pages}I", out, layout.page_bases_offset + s * pages * 4, *rebased)
        if counts[s]:
            src_pos_off = layout.source_records + starts[s] * 2
            dst_pos_off = layout.source_records + base * 2
            out[dst_pos_off : dst_pos_off + counts[s] * 2] = buf[
                src_pos_off : src_pos_off + counts[s] * 2
            ]
            src_val_off = old_values_offset + starts[s]
            dst_val_off = layout.values_offset + base
            out[dst_val_off : dst_val_off + counts[s]] = buf[
                src_val_off : src_val_off + counts[s]
            ]
    return out


def verify_compact_csf_sub_arena_bytes(raw: bytes | bytearray, layout: CompactCsfSubArenaLayout) -> None:
    """Validate header, total size, and per-slot page_bases sub-arena bounds."""
    if len(raw) != layout.total_bytes:
        raise ValueError(f"CSF storage length {len(raw)} != expected {layout.total_bytes}")
    (values_offset,) = struct.unpack_from("<q", raw, 0)
    if values_offset != layout.values_offset:
        raise ValueError(f"CSF header values_offset {values_offset} != expected {layout.values_offset}")
    pages = layout.pages
    prefixes = layout.prefixes
    cap = layout.record_capacity
    for s in range(layout.storage_experts):
        pb = struct.unpack_from(f"<{pages}I", raw, layout.page_bases_offset + s * pages * 4)
        offs = struct.unpack_from(f"<{prefixes}H", raw, layout.offsets_offset + s * prefixes * 2)
        lo = s * cap
        hi = lo + cap
        if pb[0] != lo:
            raise ValueError(f"segment {s} page_bases[0]={pb[0]} != expected sub-arena origin {lo}")
        if any(v < lo or v > hi for v in pb):
            raise ValueError(f"segment {s} page_bases exceeds [{lo}, {hi}]")
        if pb[-1] + offs[-1] > hi:
            raise ValueError(f"segment {s} end {pb[-1] + offs[-1]} exceeds sub-arena end {hi}")


def simulate_6plane_csf_swap(
    dst_storage: bytearray,
    src_storage: bytes | bytearray,
    layout: CompactCsfSubArenaLayout,
    *,
    src_logical_expert: int,
    dst_logical_expert: int,
) -> None:
    """Perform the canonical 6-plane copy + uint32 page_bases rebase matching Ember's live swap."""
    if not (0 <= src_logical_expert < layout.logical_experts):
        raise ValueError("src_logical_expert out of range")
    if not (0 <= dst_logical_expert < layout.logical_experts):
        raise ValueError("dst_logical_expert out of range")
    for plane in layout.planes:
        src_off = plane.offset + src_logical_expert * plane.slot_stride
        dst_off = plane.offset + dst_logical_expert * plane.slot_stride
        dst_storage[dst_off : dst_off + plane.slot_stride] = src_storage[
            src_off : src_off + plane.slot_stride
        ]
    # Rebase uint32 page_bases by delta = (dst_logical - src_logical) * sections * record_capacity.
    delta = (dst_logical_expert - src_logical_expert) * layout.sections * layout.record_capacity
    pages_per_logical = layout.sections * layout.pages
    pb_off = layout.page_bases_offset + dst_logical_expert * pages_per_logical * 4
    vals = struct.unpack_from(f"<{pages_per_logical}I", dst_storage, pb_off)
    rebased = [v + delta for v in vals]
    if any(v < 0 or v > 0xFFFFFFFF for v in rebased):
        raise ValueError("rebased page_bases overflowed uint32")
    struct.pack_into(f"<{pages_per_logical}I", dst_storage, pb_off, *rebased)


def compact_csf_segment_record_capacity(exception_counts, *, sections: int, projections) -> int:
    """Return the unaligned max exception count one CSF segment needs across all global experts."""
    if sections not in (1, 2):
        raise ValueError(f"unsupported compact CSF payload section count {sections!r}")
    projections = tuple(projections)
    if len(projections) not in (1, 2) or len(set(projections)) != len(projections):
        raise ValueError("compact CSF capacity requires one or two distinct projections")
    for projection in projections:
        if projection not in exception_counts:
            raise ValueError(f"compact CSF capacity lacks counts for projection {projection!r}")
    if len(projections) == 1:
        values = tuple(exception_counts[projections[0]])
        if not values or any(type(value) is not int or value < 0 for value in values):
            raise ValueError("compact CSF exception counts must be a nonempty non-negative integer sequence")
        return max(values)
    first, second = (tuple(exception_counts[name]) for name in projections)
    if (
        not first
        or len(first) != len(second)
        or any(type(value) is not int or value < 0 for value in (*first, *second))
    ):
        raise ValueError("compact CSF exception counts must be matched non-negative integer sequences")
    if sections == 2:
        return max(max(first), max(second))
    return max(low + high for low, high in zip(first, second, strict=True))


def compact_csf_exception_record_count(metadata, *, suffix: str) -> int:
    """Return the exception-record count of one checkpoint CSF exception tensor."""
    width = _CSF_EXCEPTION_RECORD_BYTES.get(suffix)
    if width is None:
        raise ValueError(f"unsupported compact CSF exception tensor suffix {suffix!r}")
    if isinstance(metadata, Mapping):
        nbytes = metadata.get("nbytes")
    else:
        nbytes = getattr(metadata, "nbytes", None)
    if type(nbytes) is not int or nbytes < 0:
        raise ValueError(
            f"compact CSF exception metadata for {suffix} requires a non-negative integer nbytes"
        )
    if nbytes % width:
        raise ValueError(
            f"compact CSF exception metadata for {suffix} has byte length {nbytes} "
            f"not divisible by record width {width}"
        )
    return nbytes // width

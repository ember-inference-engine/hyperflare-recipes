# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bounded row tiling for the DeepSeek V4.1 hyperconnection head collapse.

The serving forward reduces four hyperconnection atoms per token in FP32 and
rounds the result once to BF16. Rows are independent, so the FP32 temporary can
be tiled without changing any row's arithmetic. Pure stdlib so the tile bounds
and byte budget are testable without torch.
"""

from __future__ import annotations


HEAD_COLLAPSE_CHUNK_ROWS = 256
HEAD_COLLAPSE_ATOMS = 4
BF16_BYTES = 2
FP32_BYTES = 4


def _nonnegative_int(value, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer, got {value!r}")
    return value


def _positive_int(value, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    return value


def collapse_chunk_bounds(
    rows: int, chunk_rows: int = HEAD_COLLAPSE_CHUNK_ROWS
) -> tuple[tuple[int, int], ...]:
    """Return disjoint ``(start, end)`` row tiles covering ``range(rows)``."""
    rows = _nonnegative_int(rows, label="rows")
    chunk_rows = _positive_int(chunk_rows, label="chunk_rows")
    return tuple(
        (start, min(start + chunk_rows, rows))
        for start in range(0, rows, chunk_rows)
    )


def head_collapse_temp_bytes(
    rows: int,
    hidden: int,
    *,
    atoms: int = HEAD_COLLAPSE_ATOMS,
    chunk_rows: int | None = None,
) -> int:
    """Return the largest FP32 collapse temporary in bytes for this geometry.

    ``chunk_rows`` bounds the tile; each row contributes ``atoms * hidden * 4``
    bytes of FP32 products (the ``.sum(1)`` reduction is over the atom axis of
    the same tile). With ``chunk_rows`` set, a nonzero row count allocates at
    most ``min(rows, chunk_rows)`` rows at a time instead of all ``rows``.
    """
    rows = _nonnegative_int(rows, label="rows")
    hidden = _positive_int(hidden, label="hidden")
    atoms = _positive_int(atoms, label="atoms")
    if chunk_rows is not None:
        chunk_rows = _positive_int(chunk_rows, label="chunk_rows")
    tile_rows = rows if chunk_rows is None else min(rows, chunk_rows)
    return tile_rows * atoms * hidden * FP32_BYTES


def head_collapse_gather_temp_bytes(
    rows: int,
    hidden: int,
    *,
    atoms: int = HEAD_COLLAPSE_ATOMS,
    chunk_rows: int | None = None,
) -> int:
    """Return the largest BF16 sample-gather temporary in bytes for this geometry.

    When ``sample_indices`` is gathered per tile inside ``_normalized_head``, peak
    BF16 gather storage stays bounded by ``min(rows, chunk_rows) * atoms * hidden * 2``
    instead of materializing all ``rows`` ahead of chunked collapse.
    """
    rows = _nonnegative_int(rows, label="rows")
    hidden = _positive_int(hidden, label="hidden")
    atoms = _positive_int(atoms, label="atoms")
    if chunk_rows is not None:
        chunk_rows = _positive_int(chunk_rows, label="chunk_rows")
    tile_rows = rows if chunk_rows is None else min(rows, chunk_rows)
    return tile_rows * atoms * hidden * BF16_BYTES

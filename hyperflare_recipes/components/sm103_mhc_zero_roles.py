# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure role geometry for the SM103 shifted-mHC auxiliary-stream zero barrier."""

from __future__ import annotations


def mhc_aux_barrier_elements(max_rows: int) -> int:
    """Return the int32 barrier element count for ``max_rows`` auxiliary rows."""
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError(f"mHC aux max_rows must be a positive integer, got {max_rows!r}")
    return (max_rows + 3) // 4


def mhc_aux_barrier_bytes(max_rows: int, *, itemsize: int = 4, streams: int = 1) -> int:
    """Return zero-initialized barrier payload bytes across ``streams`` entries."""
    if isinstance(itemsize, bool) or not isinstance(itemsize, int) or itemsize <= 0:
        raise ValueError(f"itemsize must be a positive integer, got {itemsize!r}")
    if isinstance(streams, bool) or not isinstance(streams, int) or streams < 0:
        raise ValueError(f"streams must be a nonnegative integer, got {streams!r}")
    return mhc_aux_barrier_elements(max_rows) * itemsize * streams


def mhc_aux_barrier_range(ptr: int, max_rows: int, itemsize: int = 4) -> tuple[int, int]:
    """Return the ``(data_ptr, nbytes)`` zero range for one barrier tensor."""
    return (int(ptr), mhc_aux_barrier_bytes(max_rows, itemsize=itemsize))

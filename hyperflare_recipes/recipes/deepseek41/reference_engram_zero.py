# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Classify reference Engram export buffers into zero-range and stored sentinel roles.

ReferenceEngramDelivery.buffers() exposes FP8/BF16 companion planes, host-mapped
request mailboxes, readiness timestamps, and hash-id buffers. ``weights``,
``scales``, ``requests`` and ``readiness_timestamps`` are zero-initialized and
may be marked disposable for export zero ranges. ``engram_<tag>_hashes`` is
created with persistent ``-1`` sentinels (reference_engram.py) and must remain
stored; zeroing it would turn uninitialized rows into valid hash id 0.
"""

from __future__ import annotations

import re


REFERENCE_ENGRAM_ZERO_ROLES = ("weights", "scales", "requests")
REFERENCE_ENGRAM_SENTINEL_ROLE = "hashes"
REFERENCE_ENGRAM_BUFFER_NAME = re.compile(
    r"engram_(?P<tag>[0-9]+(?:_p[0-9]+)?)_(?P<role>weights|scales|requests|hashes)"
)
REFERENCE_ENGRAM_ZERO_EXACT = ("readiness_timestamps",)


def reference_engram_zero_buffers(buffers):
    """Return only zero-initialized reference Engram buffers for export zero ranges.

    The classifier is explicit and fail-closed: hash-id sentinels are excluded
    from disposable storage, and any unknown buffer name raises so a future
    nonzero field cannot silently become a zero range.
    """
    if not hasattr(buffers, "items"):
        raise TypeError("reference Engram buffers must be a mapping")
    zero = {}
    for name, tensor in buffers.items():
        if not isinstance(name, str):
            raise ValueError(f"reference Engram buffer name must be str, got {name!r}")
        if name in REFERENCE_ENGRAM_ZERO_EXACT:
            zero[name] = tensor
            continue
        match = REFERENCE_ENGRAM_BUFFER_NAME.fullmatch(name)
        if match is None:
            raise ValueError(f"unclassified reference Engram export buffer {name!r}")
        if match.group("role") == REFERENCE_ENGRAM_SENTINEL_ROLE:
            continue
        zero[name] = tensor
    return zero

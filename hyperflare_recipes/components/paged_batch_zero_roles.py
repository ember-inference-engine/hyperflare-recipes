# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-initial upload roles for paged batch inputs.

``BatchInputs`` mixes host-upload buffers whose initial contents are zero with
sentinel-filled buffers that must remain stored.  Keep the role split in one
pure-stdlib place so export zero-range planning and its static tests agree.
"""

from __future__ import annotations


ZERO_INITIALIZED_FIELDS = (
    "request_state_rows",
    "row_generations",
    "live_rows",
    "query_lengths",
    "token_ids",
    "sample_enabled",
)
OPTIONAL_ZERO_INITIALIZED_FIELDS = (
    "steering_scales",
    "prefill_positions",
)
SENTINEL_INITIALIZED_FIELDS = (
    "row_slot_ids",
    "page_tables",
    "prefill_row",
)


def select_zero_initialized_tensors(inputs):
    """Return the present upload-only tensors whose exported state is all zeros.

    Sentinel fields (``-1`` initialized) are intentionally excluded: they are
    not zero bytes and must be exported.  Every returned tensor is overwritten
    by the host upload before a graph reads it.
    """
    names = ZERO_INITIALIZED_FIELDS + OPTIONAL_ZERO_INITIALIZED_FIELDS
    selected = []
    for name in names:
        value = getattr(inputs, name, None)
        if value is not None:
            selected.append(value)
    return tuple(selected)

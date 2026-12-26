# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Source-derived zero-initialized TieredMoE state for export zero ranges.

Every name here corresponds to a ``persistent_zeros`` allocation owned by
``TieredMoeRuntime``; none is a ``-1`` sentinel or a weight-derived tensor.
Keeping the list stdlib-only lets CPU tests exercise the exact set without torch.
"""

from __future__ import annotations

ZERO_STATE_ATTRS: tuple[str, ...] = (
    "device_completions",
    "comp_slot_expected",
    "dir_meta",
    "init_status",
    "inflight_is_bypass",
    "inflight_cookie",
    "ram_inflight_cookie",
    "admit_score",
    "active_count",
    "gather_src_slots",
    "wait_cookies",
)


def zero_state_tensors(runtime: object) -> tuple[object, ...]:
    """Return the runtime's zero-initialized persistent state tensors in source order."""
    return tuple(getattr(runtime, name) for name in ZERO_STATE_ATTRS)

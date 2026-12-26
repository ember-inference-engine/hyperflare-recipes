# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure role rules for zero-initialized reference expert-staging export state."""

from __future__ import annotations

# PreparedExpertStage.__init__ allocates this once per staged layer with
# persistent_zeros; zero cold-demand history selects direct-host execution and
# export clears it after warmup/capture.
EXPERT_STAGE_ZERO_ROLES: tuple[str, ...] = ("decision",)


def expert_stage_zero_tensors(stagers) -> tuple:
    """Return the persistent zero-initialized observation tensors held by ``stagers``."""
    tensors = []
    for stager in stagers:
        for role in EXPERT_STAGE_ZERO_ROLES:
            tensor = getattr(stager, role, None)
            if tensor is None:
                raise ValueError(f"expert stager is missing the {role} observation tensor")
            tensors.append(tensor)
    return tuple(tensors)


def expert_stage_zero_ranges(stagers) -> tuple[tuple[int, int], ...]:
    """Return ``(data_ptr, nbytes)`` ranges for each stager's zero observation tensor."""
    return tuple(
        (int(t.data_ptr()), int(t.nbytes))
        for t in expert_stage_zero_tensors(stagers)
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure role list for zero-initialized per-runtime EP placeholder tensors."""

from __future__ import annotations

# PreparedEpAllToAll.__init__ allocates these once per _EpRuntimeState (shared
# across all prepared layers for one runtime) using persistent_zeros:
# dummy_scale (1 uint8), dummy_valid_tokens (1 int32), channel_token (1 uint8).
EP_ZERO_PLACEHOLDER_ROLES: tuple[str, ...] = (
    "dummy_scale",
    "dummy_valid_tokens",
    "channel_token",
)


def ep_zero_placeholder_tensors(state) -> tuple:
    """Return the non-None zero-initialized placeholder tensors held by ``state``."""
    tensors = []
    for role in EP_ZERO_PLACEHOLDER_ROLES:
        tensor = getattr(state, role, None)
        if tensor is not None:
            tensors.append(tensor)
    return tuple(tensors)

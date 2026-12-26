# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure role rules for zero-initialized Kimi K3 vision export state.

``VisionInputs`` and Ignition's ``VisionState`` mix zero-initialized tensors
with ``-1`` sentinels and non-tensor aliases. Keep the role split and byte
formula in one pure-stdlib module so rank export wiring, static proofs, and
field classification stay in lockstep.
"""

from __future__ import annotations

# recipes/kimi3/vision.py VisionInputs.allocate: torch.zeros upload fields.
VISION_INPUT_ZERO_ROLES = (
    "vision_pixel_values",
    "vision_position_ids",
    "vision_interpolation_indices",
    "vision_interpolation_weights",
    "vision_merge_indices",
    "vision_cu_seqlens",
    "vision_num_patches",
    "vision_num_features",
    "vision_generation",
    "vision_feature_offset",
)

# VisionInputs.allocate initializes the request slot to -1 and must stay stored.
VISION_INPUT_SENTINEL_ROLES = ("vision_slot",)

# Ignition VisionState zero-initialized fields not already covered by bootstrap.
VISION_STATE_ZERO_ROLES = ("generation", "count")

# VisionState.arena is zero-initialized but bootstrap already zero-ranges it in
# its existing storage_ranges call. feature_slot aliases the prefill sentinel;
# inputs/prefill/requests are non-tensor aliases.
VISION_STATE_EXCLUDED_ROLES = ("arena", "feature_slot", "inputs", "prefill", "requests")


def _role_tensors(owner_name: str, owner, roles: tuple[str, ...]) -> list:
    if owner is None:
        raise ValueError(f"{owner_name} is required for vision zero range export")
    tensors = []
    for role in roles:
        tensor = getattr(owner, role, None)
        if tensor is None:
            raise ValueError(f"{owner_name} is missing zero-initialized tensor {role}")
        tensors.append(tensor)
    return tensors


def _ranges(tensors) -> tuple[tuple[int, int], ...]:
    ranges = []
    for tensor in tensors:
        try:
            data_ptr = int(tensor.data_ptr())
            nbytes = int(tensor.nbytes)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("zero range tensor must expose data_ptr() and nbytes") from exc
        if data_ptr < 0 or nbytes <= 0:
            raise ValueError(
                "zero range tensor requires a non-negative data_ptr and positive nbytes"
            )
        ranges.append((data_ptr, nbytes))
    return tuple(ranges)


def vision_zero_tensors(vision_inputs, vision_state) -> tuple:
    """Return Kimi K3 vision upload and feature-state tensors safe to zero-range."""
    tensors = []
    tensors.extend(
        _role_tensors("vision_inputs", vision_inputs, VISION_INPUT_ZERO_ROLES)
    )
    tensors.extend(_role_tensors("vision_state", vision_state, VISION_STATE_ZERO_ROLES))
    return tuple(tensors)


def vision_zero_ranges(vision_inputs, vision_state) -> tuple[tuple[int, int], ...]:
    """Return ``(data_ptr, nbytes)`` ranges for Kimi K3 vision export state."""
    return _ranges(vision_zero_tensors(vision_inputs, vision_state))


def vision_zero_bytes(patches: int, slots: int) -> int:
    """Return the exact net-new stored-zero bytes for Kimi K3 vision state."""
    if type(patches) is not int or patches <= 0 or patches % 4:
        raise ValueError("patches must be a positive multiple of 4")
    if type(slots) is not int or slots <= 0:
        raise ValueError("slots must be a positive integer")
    upload = patches * (588 * 4 + 2 * 8 + 4 * 8 + 4 * 4 + 4) + (2 * 4 + 4 + 4 + 8 + 4)
    state = slots * 8 + slots * 4
    return upload + state

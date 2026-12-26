# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure role rules for zero-initialized Step-5 vision export state.

``VisionInputs`` mixes zero-initialized upload fields with a ``-1`` sentinel
``vision_slot`` that must stay stored. Ignition ``VisionState`` zeros
``arena``, ``generation``, and ``count``; ``arena`` is already in
``disposable`` and ``feature_slot`` aliases the prefill sentinel, so select
only ``generation`` and ``count`` here.
"""

from __future__ import annotations

VISION_INPUT_ZERO_ROLES: tuple[str, ...] = (
    "vision_pixel_values",
    "vision_position_ids",
    "vision_interpolation_indices",
    "vision_interpolation_weights",
    "vision_downsample1_indices",
    "vision_downsample2_indices",
    "vision_cu_seqlens",
    "vision_num_patches",
    "vision_num_features",
    "vision_generation",
    "vision_feature_offset",
)

VISION_INPUT_SENTINEL_ROLES: tuple[str, ...] = ("vision_slot",)

VISION_STATE_ZERO_ROLES: tuple[str, ...] = (
    "generation",
    "count",
)

# ``arena`` is already zero-ranged through disposable; ``feature_slot`` aliases
# the prefill -1 sentinel and must stay stored.
VISION_STATE_EXCLUDED_TENSOR_ROLES: tuple[str, ...] = (
    "arena",
    "feature_slot",
)

EXCLUDED_SENTINEL_ROLES: dict[str, tuple[str, ...]] = {
    "vision_prefill": ("vision_token_indices", "vision_feature_slot"),
    "vision_inputs": VISION_INPUT_SENTINEL_ROLES,
    "vision_state": (
        *VISION_STATE_EXCLUDED_TENSOR_ROLES,
        "inputs",
        "prefill",
        "requests",
    ),
}


def _role_tensors(owner_name, owner, zero_roles, excluded_tensor_roles) -> list:
    if owner is None:
        raise ValueError(f"{owner_name} is required for zero range export")
    tensors = []
    for role in zero_roles:
        tensor = getattr(owner, role, None)
        if tensor is None:
            raise ValueError(f"{owner_name} is missing zero-initialized tensor {role}")
        tensors.append(tensor)
    sentinel_ids = set()
    for role in excluded_tensor_roles:
        sentinel = getattr(owner, role, None)
        if sentinel is None:
            raise ValueError(f"{owner_name} is missing sentinel buffer {role}")
        sentinel_ids.add(id(sentinel))
    seen = set()
    for tensor in tensors:
        if id(tensor) in sentinel_ids:
            raise ValueError(f"{owner_name} zero field aliases a sentinel buffer")
        if id(tensor) in seen:
            raise ValueError(f"{owner_name} zero fields alias each other")
        seen.add(id(tensor))
    return tensors


def _ranges(tensors) -> tuple[tuple[int, int], ...]:
    ranges = []
    for tensor in tensors:
        try:
            data_ptr = int(tensor.data_ptr())
            nbytes = int(tensor.nbytes)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                "zero range tensor must expose data_ptr() and nbytes"
            ) from exc
        if data_ptr < 0 or nbytes <= 0:
            raise ValueError(
                "zero range tensor requires a non-negative data_ptr and positive nbytes"
            )
        ranges.append((data_ptr, nbytes))
    return tuple(ranges)


def vision_zero_initialized_tensors(vision_inputs, vision_state) -> tuple:
    """Return Step-5 zero vision upload and state tensors safe to zero-range."""
    tensors = _role_tensors(
        "vision_inputs",
        vision_inputs,
        VISION_INPUT_ZERO_ROLES,
        VISION_INPUT_SENTINEL_ROLES,
    )
    tensors.extend(
        _role_tensors(
            "vision_state",
            vision_state,
            VISION_STATE_ZERO_ROLES,
            VISION_STATE_EXCLUDED_TENSOR_ROLES,
        )
    )
    return tuple(tensors)


def vision_zero_ranges(vision_inputs, vision_state) -> tuple[tuple[int, int], ...]:
    """Return ``(data_ptr, nbytes)`` ranges for Step-5 zero vision state."""
    return _ranges(vision_zero_initialized_tensors(vision_inputs, vision_state))

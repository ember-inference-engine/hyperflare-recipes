# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Source-proven zero/sentinel roles for DeepSeek V4 vision input and state buffers."""

from __future__ import annotations

# components/deepseek_vision.py VisionInputs.allocate: seven all-zero metadata
# fields. vision_pixel_values is already zero-ranged by disposable_tensors(),
# and vision_slot is a -1 sentinel that stays stored.
VISION_INPUT_ZERO_FIELDS: tuple[str, ...] = (
    "vision_position_ids",
    "vision_merge_indices",
    "vision_cu_seqlens",
    "vision_num_patches",
    "vision_num_features",
    "vision_generation",
    "vision_feature_offset",
)
VISION_INPUT_EXCLUDED_FIELDS: tuple[str, ...] = (
    "vision_pixel_values",
    "vision_slot",
)

# PrefillVisionInputs.allocate: only vision_left and vision_right are all-zero;
# vision_token_indices and vision_feature_slot are -1-filled sentinels.
PREFILL_VISION_ZERO_FIELDS: tuple[str, ...] = (
    "vision_left",
    "vision_right",
)
PREFILL_VISION_SENTINEL_FIELDS: tuple[str, ...] = (
    "vision_token_indices",
    "vision_feature_slot",
)

# VisionState.__init__: arena is already zero-ranged in disposable and sentinels
# is weight-derived persistent state; only generation and count are all-zero.
VISION_STATE_ZERO_FIELDS: tuple[str, ...] = (
    "generation",
    "count",
)
VISION_STATE_EXCLUDED_FIELDS: tuple[str, ...] = (
    "arena",
    "sentinels",
)


def _owner_zero_tensors(owner, zero_fields, excluded_fields, label: str) -> list:
    zero = []
    for role in zero_fields:
        tensor = getattr(owner, role, None)
        if tensor is None:
            raise ValueError(f"{label} is missing zero-initialized field {role}")
        zero.append(tensor)
    excluded_ids = set()
    for role in excluded_fields:
        excluded = getattr(owner, role, None)
        if excluded is None:
            raise ValueError(f"{label} is missing excluded/sentinel field {role}")
        excluded_ids.add(id(excluded))
    seen = set()
    for tensor in zero:
        if id(tensor) in excluded_ids:
            raise ValueError(f"{label} zero field aliases an excluded/sentinel buffer")
        if id(tensor) in seen:
            raise ValueError(f"{label} zero fields alias each other")
        seen.add(id(tensor))
    return zero


def vision_zero_initialized_tensors(vision_inputs, vision_prefill, vision_state) -> tuple:
    """Return all zero-initialized DeepSeek V4 vision buffer tensors.

    Excludes roles already covered by ``disposable_tensors``/``vision_state``
    arena and all nonzero sentinel or weight-derived persistent buffers.
    """
    return tuple(
        _owner_zero_tensors(
            vision_inputs,
            VISION_INPUT_ZERO_FIELDS,
            VISION_INPUT_EXCLUDED_FIELDS,
            "vision inputs",
        )
        + _owner_zero_tensors(
            vision_prefill,
            PREFILL_VISION_ZERO_FIELDS,
            PREFILL_VISION_SENTINEL_FIELDS,
            "prefill vision inputs",
        )
        + _owner_zero_tensors(
            vision_state,
            VISION_STATE_ZERO_FIELDS,
            VISION_STATE_EXCLUDED_FIELDS,
            "vision state",
        )
    )

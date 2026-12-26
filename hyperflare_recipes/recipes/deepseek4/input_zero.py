# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure role rules for zero-initialized DeepSeek V4 BatchInputs and counters.

``BatchInputs`` allocates zero-initialized upload fields alongside ``-1``
sentinel fields that must remain stored in the core image. These role rules
select only the all-zero upload tensors and the zero ``frame``/``sequence``
counters, failing closed on missing fields, aliases, or invalid tensors.
"""

from __future__ import annotations

# components/paged_batch.py BatchInputs.allocate zero-initialized upload fields.
BATCH_INPUT_ZERO_ROLES: tuple[str, ...] = (
    "request_state_rows",
    "row_generations",
    "live_rows",
    "query_lengths",
    "token_ids",
    "sample_enabled",
)

# Stored -1 sentinels that are never zero-ranged.
BATCH_INPUT_REQUIRED_SENTINEL_ROLES: tuple[str, ...] = (
    "row_slot_ids",
    "page_tables",
)

# Optional mixed/steering fields are absent on DeepSeek V4's allocate call; if
# present they are excluded from zero ranges and must not alias a zero field.
BATCH_INPUT_OPTIONAL_EXCLUDED_ROLES: tuple[str, ...] = (
    "prefill_row",
    "steering_scales",
)

EXCLUDED_SENTINEL_ROLES: dict[str, tuple[str, ...]] = {
    "inputs": (
        *BATCH_INPUT_REQUIRED_SENTINEL_ROLES,
        *BATCH_INPUT_OPTIONAL_EXCLUDED_ROLES,
    ),
}


def _role_tensors(owner, zero_roles, required_sentinels, optional_excluded) -> list:
    if owner is None:
        raise ValueError("inputs is required for zero range export")
    tensors = []
    for role in zero_roles:
        tensor = getattr(owner, role, None)
        if tensor is None:
            raise ValueError(f"inputs is missing zero-initialized tensor {role}")
        tensors.append(tensor)
    sentinel_ids = set()
    for role in required_sentinels:
        sentinel = getattr(owner, role, None)
        if sentinel is None:
            raise ValueError(f"inputs is missing sentinel tensor {role}")
        sentinel_ids.add(id(sentinel))
    for role in optional_excluded:
        optional = getattr(owner, role, None)
        if optional is not None:
            sentinel_ids.add(id(optional))
    seen = set()
    for tensor in tensors:
        if id(tensor) in sentinel_ids:
            raise ValueError("inputs zero field aliases a sentinel buffer")
        if id(tensor) in seen:
            raise ValueError("inputs zero fields alias each other")
        seen.add(id(tensor))
    return tensors


def _required_tensor(name: str, tensor):
    if tensor is None:
        raise ValueError(f"{name} is required for zero range export")
    return tensor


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


def input_zero_initialized_tensors(inputs, frame, sequence) -> tuple:
    """Return DeepSeek V4 zero-upload and counter tensors safe to zero-range."""
    tensors = _role_tensors(
        inputs,
        BATCH_INPUT_ZERO_ROLES,
        BATCH_INPUT_REQUIRED_SENTINEL_ROLES,
        BATCH_INPUT_OPTIONAL_EXCLUDED_ROLES,
    )
    tensors.append(_required_tensor("frame", frame))
    tensors.append(_required_tensor("sequence", sequence))
    return tuple(tensors)


def input_zero_ranges(inputs, frame, sequence) -> tuple[tuple[int, int], ...]:
    """Return ``(data_ptr, nbytes)`` ranges for zero-upload/counter tensors."""
    return _ranges(input_zero_initialized_tensors(inputs, frame, sequence))

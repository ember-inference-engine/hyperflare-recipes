# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure role rules for zero-initialized Inkling 2 export state.

These tensors are allocated zero-initialized by bootstrap, retained in the
prepared model, and exported as device buffers or graph state. Excluding their
stored zero bytes from the core snapshot is safe because runtime admission and
request setup initialize them before use. ``-1`` sentinel tensors are
deliberately excluded so the loader still restores their sentinel contents.
"""

from __future__ import annotations

# Ignition DeviceRequestState.allocate zero-initialized fields.
REQUEST_ZERO_ROLES: tuple[str, ...] = (
    "generation",
    "consumed_tokens",
    "generated_tokens",
    "status",
    "error_code",
    "seed",
    "rng_counter",
    "histogram",
    "parameters",
    "top_k",
    "max_new_tokens",
    "eos_count",
    "grammar_enabled",
)

# Ignition AdmissionBuffers.allocate zero-initialized fields.
ADMISSION_ZERO_ROLES: tuple[str, ...] = (
    "admission_count",
    "admission_generations",
    "admission_seed_bits",
    "admission_parameters",
    "admission_top_k",
    "admission_max_new_tokens",
    "admission_eos_count",
    "admission_histogram",
    "admission_grammar_enabled",
)

# Ignition StateCommands.allocate zero-initialized fields.
STATE_COMMAND_ZERO_ROLES: tuple[str, ...] = (
    "operation",
    "num_ops",
)

# Ignition BatchInputs.allocate zero-initialized upload fields.
BATCH_INPUT_ZERO_ROLES: tuple[str, ...] = (
    "request_state_rows",
    "row_generations",
    "live_rows",
    "query_lengths",
    "token_ids",
    "sample_enabled",
)

# In-recipe VisionInputs.allocate zero-initialized upload fields.
VISION_INPUT_ZERO_ROLES: tuple[str, ...] = (
    "vision_pixel_values",
    "vision_position_ids",
    "vision_interpolation_indices",
    "vision_interpolation_weights",
    "vision_cu_seqlens",
    "vision_num_patches",
    "vision_num_features",
    "vision_generation",
    "vision_feature_offset",
)

# Ignition VisionState zero-initialized feature storage.
VISION_STATE_ZERO_ROLES: tuple[str, ...] = (
    "arena",
    "generation",
    "count",
)

# Stored sentinels and aliases that must never be zero-ranged.
EXCLUDED_SENTINEL_ROLES: dict[str, tuple[str, ...]] = {
    "requests": ("pending_token", "eos_token_ids", "grammar_mask"),
    "admission": (
        "admission_slots",
        "admission_eos_token_ids",
        "admission_grammar_mask",
    ),
    "commands": (
        "request_slots",
        "source_slots",
        "destination_slots",
        "expected_consumed",
        "errors",
    ),
    "inputs": ("row_slot_ids", "page_tables"),
    "vision_prefill": ("vision_token_indices", "vision_feature_slot"),
    "vision_inputs": ("vision_slot",),
    "vision_state": ("feature_slot", "inputs", "prefill", "requests"),
}

# Sentinel tensor attributes that are checked for identity aliasing at runtime.
_TENSOR_SENTINEL_ROLES: dict[str, tuple[str, ...]] = {
    "requests": EXCLUDED_SENTINEL_ROLES["requests"],
    "admission": EXCLUDED_SENTINEL_ROLES["admission"],
    "commands": EXCLUDED_SENTINEL_ROLES["commands"],
    "inputs": EXCLUDED_SENTINEL_ROLES["inputs"],
    "vision_inputs": EXCLUDED_SENTINEL_ROLES["vision_inputs"],
    "vision_state": ("feature_slot",),
}


def _role_tensors(
    owner_name: str,
    owner,
    roles: tuple[str, ...],
    sentinel_roles: tuple[str, ...] = (),
) -> list:
    if owner is None:
        raise ValueError(f"{owner_name} is required for zero range export")
    tensors = []
    for role in roles:
        tensor = getattr(owner, role, None)
        if tensor is None:
            raise ValueError(f"{owner_name} is missing zero-initialized tensor {role}")
        tensors.append(tensor)
    sentinel_ids = set()
    for role in sentinel_roles:
        sentinel = getattr(owner, role, None)
        if sentinel is None:
            raise ValueError(f"{owner_name} is missing sentinel tensor {role}")
        sentinel_ids.add(id(sentinel))
    seen_ids = set()
    for tensor in tensors:
        if id(tensor) in sentinel_ids:
            raise ValueError(f"{owner_name} zero field aliases a sentinel buffer")
        if id(tensor) in seen_ids:
            raise ValueError(f"{owner_name} zero fields alias each other")
        seen_ids.add(id(tensor))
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


def state_zero_tensors(
    requests,
    inputs,
    admission,
    commands,
    frame,
    sequence,
) -> tuple:
    """Return portable request/upload state tensors safe to zero-range on export."""
    tensors = []
    tensors.extend(
        _role_tensors(
            "requests",
            requests,
            REQUEST_ZERO_ROLES,
            _TENSOR_SENTINEL_ROLES["requests"],
        )
    )
    tensors.extend(
        _role_tensors(
            "inputs",
            inputs,
            BATCH_INPUT_ZERO_ROLES,
            _TENSOR_SENTINEL_ROLES["inputs"],
        )
    )
    tensors.extend(
        _role_tensors(
            "admission",
            admission,
            ADMISSION_ZERO_ROLES,
            _TENSOR_SENTINEL_ROLES["admission"],
        )
    )
    tensors.extend(
        _role_tensors(
            "commands",
            commands,
            STATE_COMMAND_ZERO_ROLES,
            _TENSOR_SENTINEL_ROLES["commands"],
        )
    )
    tensors.append(_required_tensor("frame", frame))
    tensors.append(_required_tensor("sequence", sequence))
    return tuple(tensors)


def state_zero_ranges(
    requests,
    inputs,
    admission,
    commands,
    frame,
    sequence,
) -> tuple[tuple[int, int], ...]:
    """Return ``(data_ptr, nbytes)`` ranges for zero-initialized request/upload state."""
    return _ranges(
        state_zero_tensors(requests, inputs, admission, commands, frame, sequence)
    )


def vision_zero_tensors(vision_inputs, vision_state) -> tuple:
    """Return zero-initialized vision upload and feature-storage tensors."""
    if vision_state is None:
        raise ValueError("vision_state is required for zero range export")
    tensors = []
    tensors.extend(
        _role_tensors(
            "vision_inputs",
            vision_inputs,
            VISION_INPUT_ZERO_ROLES,
            _TENSOR_SENTINEL_ROLES["vision_inputs"],
        )
    )
    tensors.extend(
        _role_tensors(
            "vision_state",
            vision_state,
            VISION_STATE_ZERO_ROLES,
            _TENSOR_SENTINEL_ROLES["vision_state"],
        )
    )
    return tuple(tensors)


def vision_zero_ranges(vision_inputs, vision_state) -> tuple[tuple[int, int], ...]:
    """Return ``(data_ptr, nbytes)`` ranges for zero-initialized vision state."""
    return _ranges(vision_zero_tensors(vision_inputs, vision_state))

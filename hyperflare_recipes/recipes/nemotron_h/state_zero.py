# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Source-proven zero/sentinel roles for Nemotron-H export zero ranges.

The selected tensors are allocated zero-initialized by ``prepare_rank`` (or by
the pinned ignition allocators), are retained in the prepared model, and are
exported as device buffers/graph state. Excluding their stored zero bytes from
the core snapshot is safe because runtime admission and request setup
initialize them before use. ``-1`` sentinel tensors are deliberately excluded
so the loader still restores their sentinel contents; ``vision_state.arena`` is
already exported by the existing ``storage_ranges([arena.tensor,
vision_state.arena])`` entry and is not repeated.
"""

from __future__ import annotations

# ignition/components/sampling.py DeviceRequestState.allocate.
REQUEST_ZERO_FIELDS: tuple[str, ...] = (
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
REQUEST_SENTINEL_FIELDS: tuple[str, ...] = (
    "pending_token",
    "eos_token_ids",
    "grammar_mask",
)

# ignition/components/sampling.py AdmissionBuffers.allocate.
ADMISSION_ZERO_FIELDS: tuple[str, ...] = (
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
ADMISSION_SENTINEL_FIELDS: tuple[str, ...] = (
    "admission_slots",
    "admission_eos_token_ids",
    "admission_grammar_mask",
)

# ignition/components/state_transfer.py StateCommands: only ABI-registered
# zero fields; device-owned errors and the -1 slot sentinels stay stored.
COMMAND_ZERO_FIELDS: tuple[str, ...] = ("operation", "num_ops")
COMMAND_SENTINEL_FIELDS: tuple[str, ...] = (
    "request_slots",
    "source_slots",
    "destination_slots",
    "expected_consumed",
    "errors",
)

# components/paged_batch.py BatchInputs.allocate: Nemotron-H passes neither
# steering nor mixed, so optional prefill_row/steering_scales are not present.
BATCH_INPUT_ZERO_FIELDS: tuple[str, ...] = (
    "request_state_rows",
    "row_generations",
    "live_rows",
    "query_lengths",
    "token_ids",
    "sample_enabled",
)
BATCH_INPUT_SENTINEL_FIELDS: tuple[str, ...] = (
    "row_slot_ids",
    "page_tables",
)
BATCH_INPUT_OPTIONAL_FIELDS: tuple[str, ...] = (
    "prefill_row",
    "steering_scales",
)

# recipes/nemotron_h/vision.py VisionInputs.allocate: all fields are
# zero-filled except the -1 vision_slot sentinel.
VISION_INPUT_ZERO_FIELDS: tuple[str, ...] = (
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
VISION_INPUT_SENTINEL_FIELDS: tuple[str, ...] = ("vision_slot",)

# Pinned ignition/components/vision_state.py PrefillVisionInputs.allocate at
# bad1fa3430537e72afbb0337cdcb0bdd04b9d6e1 has only two -1 int32 sentinel
# fields and no zero-initialized fields. Keep the sentinels validated and
# excluded; the zero selection is intentionally empty (0 B, not 32,768 B).
VISION_PREFILL_ZERO_FIELDS: tuple[str, ...] = ()
VISION_PREFILL_SENTINEL_FIELDS: tuple[str, ...] = (
    "vision_token_indices",
    "vision_feature_slot",
)

# ignition/components/vision_state.py VisionState: generation/count are
# zero-initialized; feature_slot is a -1 sentinel and arena is already in
# export_zero_ranges; inputs/prefill/requests are references to other owners.
VISION_STATE_ZERO_FIELDS: tuple[str, ...] = (
    "generation",
    "count",
)
VISION_STATE_SENTINEL_FIELDS: tuple[str, ...] = ("feature_slot",)
VISION_STATE_EXCLUDED_FIELDS: tuple[str, ...] = (
    "arena",
    "feature_slot",
    "inputs",
    "prefill",
    "requests",
)


def _required_tensor(owner, role: str, label: str):
    tensor = getattr(owner, role, None)
    if tensor is None:
        raise ValueError(f"{label} is missing zero-initialized field {role}")
    nbytes = getattr(tensor, "nbytes", None)
    data_ptr = getattr(tensor, "data_ptr", None)
    if not isinstance(nbytes, int) or nbytes <= 0 or not callable(data_ptr):
        raise ValueError(f"{label} field {role} is not a non-empty tensor")
    return tensor


def _required_value_tensor(value, label: str):
    if value is None:
        raise ValueError(f"{label} is missing")
    nbytes = getattr(value, "nbytes", None)
    data_ptr = getattr(value, "data_ptr", None)
    if not isinstance(nbytes, int) or nbytes <= 0 or not callable(data_ptr):
        raise ValueError(f"{label} is not a non-empty tensor")
    return value


def _owner_zero_tensors(owner, zero_fields, sentinel_fields, label: str) -> list:
    if owner is None:
        raise ValueError(f"{label} is required for zero range export")
    zero = [_required_tensor(owner, role, label) for role in zero_fields]
    sentinel_ids = set()
    for role in sentinel_fields:
        sentinel = getattr(owner, role, None)
        if sentinel is None:
            raise ValueError(f"{label} is missing sentinel field {role}")
        sentinel_ids.add(id(sentinel))
    seen = set()
    for role, tensor in zip(zero_fields, zero):
        if id(tensor) in sentinel_ids:
            raise ValueError(f"{label} zero field {role} aliases a sentinel buffer")
        if id(tensor) in seen:
            raise ValueError(f"{label} zero fields alias each other")
        seen.add(id(tensor))
    return zero


def zero_initialized_tensors(
    requests,
    inputs,
    admission,
    commands,
    frame,
    sequence,
    vision_inputs,
    vision_prefill,
    vision_state,
) -> tuple:
    """Return all source-proven zero-initialized tensors safe to zero-range.

    Fails closed when a field is missing, empty/non-tensor, or aliases a
    sentinel buffer or another selected tensor, so nonzero ``-1`` sentinels
    can never be zero-ranged.
    """
    tensors = []
    tensors.extend(
        _owner_zero_tensors(
            requests, REQUEST_ZERO_FIELDS, REQUEST_SENTINEL_FIELDS, "request state"
        )
    )
    tensors.extend(
        _owner_zero_tensors(
            inputs, BATCH_INPUT_ZERO_FIELDS, BATCH_INPUT_SENTINEL_FIELDS, "batch inputs"
        )
    )
    tensors.extend(
        _owner_zero_tensors(
            admission, ADMISSION_ZERO_FIELDS, ADMISSION_SENTINEL_FIELDS, "admission state"
        )
    )
    tensors.extend(
        _owner_zero_tensors(
            commands, COMMAND_ZERO_FIELDS, COMMAND_SENTINEL_FIELDS, "command state"
        )
    )
    tensors.append(_required_value_tensor(frame, "frame"))
    tensors.append(_required_value_tensor(sequence, "sequence"))
    tensors.extend(
        _owner_zero_tensors(
            vision_inputs,
            VISION_INPUT_ZERO_FIELDS,
            VISION_INPUT_SENTINEL_FIELDS,
            "vision inputs",
        )
    )
    tensors.extend(
        _owner_zero_tensors(
            vision_prefill,
            VISION_PREFILL_ZERO_FIELDS,
            VISION_PREFILL_SENTINEL_FIELDS,
            "vision prefill",
        )
    )
    tensors.extend(
        _owner_zero_tensors(
            vision_state,
            VISION_STATE_ZERO_FIELDS,
            VISION_STATE_SENTINEL_FIELDS,
            "vision state",
        )
    )
    seen = set()
    for tensor in tensors:
        if id(tensor) in seen:
            raise ValueError("zero range tensors alias each other across owners")
        seen.add(id(tensor))
    return tuple(tensors)

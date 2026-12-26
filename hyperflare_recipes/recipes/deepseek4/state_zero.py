# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Source-proven zero/sentinel roles for DeepSeek V4 request/admission/command state."""

from __future__ import annotations

# ignition/components/sampling.py DeviceRequestState.allocate: all-zero fields
# and the nonzero -1 sentinel buffers that must stay stored in the core image.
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


def _owner_zero_tensors(owner, zero_fields, sentinel_fields, label: str) -> list:
    zero = []
    for role in zero_fields:
        tensor = getattr(owner, role, None)
        if tensor is None:
            raise ValueError(f"{label} is missing zero-initialized field {role}")
        zero.append(tensor)
    sentinel_ids = set()
    for role in sentinel_fields:
        sentinel = getattr(owner, role, None)
        if sentinel is None:
            raise ValueError(f"{label} is missing sentinel field {role}")
        sentinel_ids.add(id(sentinel))
    seen = set()
    for tensor in zero:
        if id(tensor) in sentinel_ids:
            raise ValueError(f"{label} zero field aliases a sentinel buffer")
        if id(tensor) in seen:
            raise ValueError(f"{label} zero fields alias each other")
        seen.add(id(tensor))
    return zero


def state_zero_initialized_tensors(requests, admission, commands) -> tuple:
    """Return all zero-initialized request/admission/command state tensors.

    Fails closed when a role is missing or aliases a sentinel buffer so the
    helper cannot zero-range nonzero ``-1`` sentinel state.
    """
    return tuple(
        _owner_zero_tensors(requests, REQUEST_ZERO_FIELDS, REQUEST_SENTINEL_FIELDS, "request state")
        + _owner_zero_tensors(
            admission, ADMISSION_ZERO_FIELDS, ADMISSION_SENTINEL_FIELDS, "admission state"
        )
        + _owner_zero_tensors(commands, COMMAND_ZERO_FIELDS, COMMAND_SENTINEL_FIELDS, "command state")
    )

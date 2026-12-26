# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-initialized Muse Spark state and upload tensors eligible for export zero ranges.

The allocated request, admission, command, batch-input, frame, and sequence
buffers mix zero-initialized fields with sentinel-initialized fields (``-1``)
that carry state and must remain stored.  Keep the role split and byte formula
in one pure-stdlib module so rank export wiring, static proofs, and field
classification stay in lockstep.
"""

from __future__ import annotations


# ignition.components.sampling.DeviceRequestState.allocate: torch.zeros fields.
REQUEST_ZERO_INITIALIZED_FIELDS = (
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
REQUEST_SENTINEL_INITIALIZED_FIELDS = (
    "pending_token",
    "eos_token_ids",
    "grammar_mask",
)

# ignition.components.sampling.AdmissionBuffers.allocate: torch.zeros fields.
ADMISSION_ZERO_INITIALIZED_FIELDS = (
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
ADMISSION_SENTINEL_INITIALIZED_FIELDS = (
    "admission_slots",
    "admission_eos_token_ids",
    "admission_grammar_mask",
)

# ignition.components.state_transfer.StateCommands.allocate zero ABI fields.
STATE_COMMAND_ZERO_INITIALIZED_FIELDS = (
    "operation",
    "num_ops",
)
STATE_COMMAND_SENTINEL_INITIALIZED_FIELDS = (
    "request_slots",
    "source_slots",
    "destination_slots",
    "expected_consumed",
)
STATE_COMMAND_NON_ABI_FIELDS = ("errors",)

# shared components.paged_batch.BatchInputs.allocate zero upload fields.
BATCH_INPUT_ZERO_INITIALIZED_FIELDS = (
    "request_state_rows",
    "row_generations",
    "live_rows",
    "query_lengths",
    "token_ids",
    "sample_enabled",
)
BATCH_INPUT_OPTIONAL_ZERO_INITIALIZED_FIELDS = ("steering_scales",)
BATCH_INPUT_SENTINEL_INITIALIZED_FIELDS = (
    "row_slot_ids",
    "page_tables",
    "prefill_row",
)


def state_zero_initialized_tensors(requests, admission, commands, inputs, frame, sequence):
    """Return the state, upload, and counter tensors whose initial bytes are zero.

    Every required field is looked up directly so an upstream rename fails
    preparation instead of silently omitting or including a buffer.  Sentinel
    fields and the device-owned ``commands.errors`` output stay out of the
    selected set.
    """
    selected = []
    for state, names in (
        (requests, REQUEST_ZERO_INITIALIZED_FIELDS),
        (admission, ADMISSION_ZERO_INITIALIZED_FIELDS),
        (commands, STATE_COMMAND_ZERO_INITIALIZED_FIELDS),
    ):
        for name in names:
            selected.append(getattr(state, name))
    for name in BATCH_INPUT_ZERO_INITIALIZED_FIELDS:
        selected.append(getattr(inputs, name))
    for name in BATCH_INPUT_OPTIONAL_ZERO_INITIALIZED_FIELDS:
        value = getattr(inputs, name, None)
        if value is not None:
            selected.append(value)
    selected.extend((frame, sequence))
    return tuple(selected)


def state_zero_bytes(capacity, vocab_size, input_tokens, *, steering=False):
    """Exact selected zero bytes for a Muse Spark geometry.

    The two request/admission int32 histogram planes dominate:
    ``8 * capacity * vocab_size``.  Other selected request/admission/command
    fields add ``156`` bytes per slot and ``8`` fixed bytes; the zero
    ``BatchInputs`` fields add ``8 * input_tokens + 80 * capacity + 4``;
    optional steering adds ``4`` bytes per slot; frame+sequence add ``12``.
    """
    for name, value in (
        ("capacity", capacity),
        ("vocab_size", vocab_size),
        ("input_tokens", input_tokens),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    state = 8 + capacity * (8 * vocab_size + 156)
    upload = 8 * input_tokens + 80 * capacity + 4
    if steering:
        upload += 4 * capacity
    return state + upload + 12

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-initialized request, admission, and command state roles for export.

The Ignition allocators initialize most request/admission/command state to
zeros and fill a small set of sentinel buffers with ``-1``. Export zero ranges
may name only the zero-initialized tensors: sentinel contents are non-zero
state and must remain stored. Keep the role split in one pure-stdlib module so
rank preparation and its static tests share the same field classification.

Source of truth (``uv.lock`` Ignition revision
``bad1fa3430537e72afbb0337cdcb0bdd04b9d6e1``):
``ignition/components/sampling.py::DeviceRequestState.allocate``,
``ignition/components/sampling.py::AdmissionBuffers.allocate``, and
``ignition/components/state_transfer.py::StateCommands.allocate``.
"""

from __future__ import annotations


# DeviceRequestState.allocate: torch.zeros fields.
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
# DeviceRequestState.allocate: torch.full(..., -1) fields.
REQUEST_SENTINEL_INITIALIZED_FIELDS = (
    "pending_token",
    "eos_token_ids",
    "grammar_mask",
)

# AdmissionBuffers.allocate: torch.zeros fields.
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
# AdmissionBuffers.allocate: torch.full(..., -1) fields.
ADMISSION_SENTINEL_INITIALIZED_FIELDS = (
    "admission_slots",
    "admission_eos_token_ids",
    "admission_grammar_mask",
)

# StateCommands.allocate zero fields that are exported through
# StateCommands.buffers(). ``errors`` is also zero-initialized but is a
# device-owned validation output excluded from StateCommands.buffers(), so it
# stays outside the ABI zero-range selection.
STATE_COMMAND_ZERO_INITIALIZED_FIELDS = (
    "operation",
    "num_ops",
)
# StateCommands.allocate: torch.full(..., -1) fields.
STATE_COMMAND_SENTINEL_INITIALIZED_FIELDS = (
    "request_slots",
    "source_slots",
    "destination_slots",
    "expected_consumed",
)
STATE_COMMAND_NON_ABI_FIELDS = ("errors",)


def state_zero_initialized_tensors(requests, admission, commands):
    """Return zero-initialized request/admission/command state tensors.

    Fields are named explicitly and looked up directly so an upstream rename
    fails preparation instead of silently omitting or including a state buffer.
    Sentinel-initialized fields are intentionally excluded.
    """
    selected = []
    for state, names in (
        (requests, REQUEST_ZERO_INITIALIZED_FIELDS),
        (admission, ADMISSION_ZERO_INITIALIZED_FIELDS),
        (commands, STATE_COMMAND_ZERO_INITIALIZED_FIELDS),
    ):
        for name in names:
            selected.append(getattr(state, name))
    return tuple(selected)

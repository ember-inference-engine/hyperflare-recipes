# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Export-zero selection for shared completion outputs with a ``-1`` sentinel.

Ignition ``CompletionOutputs.allocate`` initializes ``records``, ``logprobs``,
request flags, token IDs, and token-ID counts with ``torch.zeros``, but fills
``speculative_survival`` with ``-1.0`` (and private children do the same).
``CompletionOutputs.zero_ranges()`` currently includes every buffer, so export
zero ranges would zero-initialize the sentinel on core load. Select only the
zero-initialized buffers here, mirroring the ``buffers()``/``_private`` walk of
``zero_ranges()`` while leaving the sentinel stored.

Source of truth (``uv.lock`` Ignition revision
``bad1fa3430537e72afbb0337cdcb0bdd04b9d6e1``):
``ignition/components/completion.py::CompletionOutputs.{allocate,buffers,private,zero_ranges}``.
"""

from __future__ import annotations

from collections.abc import Mapping


# CompletionOutputs.allocate: torch.zeros buffers exported by buffers().
COMPLETION_ZERO_FIELDS = (
    "completion_records",
    "completion_logprobs",
    "logprob_requested",
    "logprob_token_ids",
    "logprob_token_id_counts",
)
# CompletionOutputs.allocate/private: torch.full(..., -1.) / fill_(-1.) buffer.
COMPLETION_SENTINEL_FIELD = "completion_speculative_survival"

_MISSING = object()


def _call_buffers(owner):
    getter = getattr(owner, "buffers", None)
    if not callable(getter):
        raise TypeError("completion output owner must expose callable buffers()")
    buffers = getter()
    if not isinstance(buffers, Mapping):
        raise TypeError("completion buffers() must return a mapping")
    return buffers


def _storage_key(tensor):
    """Return backing-storage identity for real tensors, or None for fakes."""
    untyped_storage = getattr(tensor, "untyped_storage", None)
    if not callable(untyped_storage):
        return None
    backing = untyped_storage()
    nbytes = getattr(backing, "nbytes", None)
    data_ptr = getattr(backing, "data_ptr", None)
    if not callable(nbytes) or not callable(data_ptr):
        return None
    size = int(nbytes())
    if not size:
        return None
    return (int(data_ptr()), size)


def _validate_owner(owner):
    buffers = _call_buffers(owner)
    # Existing preparation fakes represent a placeholder completion with
    # ``buffers=dict`` and no exported buffers. Treat that as no ranges while
    # still failing closed for any partial or unknown real buffer mapping.
    if not buffers:
        return None
    keys = set(buffers)
    zero_keys = set(COMPLETION_ZERO_FIELDS)
    missing = zero_keys.difference(keys)
    if missing:
        raise ValueError(f"completion buffers missing required fields: {sorted(missing)}")
    unknown = keys.difference(zero_keys | {COMPLETION_SENTINEL_FIELD})
    if unknown:
        raise ValueError(f"completion buffers contain unexpected fields: {sorted(unknown)}")
    survival = getattr(owner, "speculative_survival", _MISSING)
    has_survival = COMPLETION_SENTINEL_FIELD in buffers
    if has_survival:
        if survival is None:
            raise ValueError("completion_speculative_survival present while speculative_survival is None")
        if survival is not _MISSING and buffers[COMPLETION_SENTINEL_FIELD] is not survival:
            raise ValueError("completion_speculative_survival buffer does not match speculative_survival")
    elif survival not in (_MISSING, None):
        raise ValueError("speculative_survival tensor missing from completion buffers")
    return buffers


def completion_zero_buffers(completion):
    """Return completion buffer mappings with the survival sentinel removed.

    Mirrors ``CompletionOutputs.zero_ranges()`` by returning the root mapping
    plus each direct private child mapping, preserving deterministic order and
    storage deduplication for the caller's ``storage_ranges``. Raises when the
    survival sentinel shares backing storage with any zero-initialized buffer,
    since that storage cannot be both stored and zero-filled.
    """
    children = getattr(completion, "_private", ())
    if not isinstance(children, (list, tuple)):
        raise TypeError("completion _private children must be a list or tuple")
    owners = (completion, *children)
    selected = []
    sentinel_storages = set()
    zero_storages = set()
    for owner in owners:
        buffers = _validate_owner(owner)
        if buffers is None:
            continue
        survival = buffers.get(COMPLETION_SENTINEL_FIELD)
        if survival is not None:
            key = _storage_key(survival)
            if key is not None:
                sentinel_storages.add(key)
        zero = {}
        for name in COMPLETION_ZERO_FIELDS:
            tensor = buffers[name]
            key = _storage_key(tensor)
            if key is not None:
                zero_storages.add(key)
            zero[name] = tensor
        selected.append(zero)
    overlap = sentinel_storages.intersection(zero_storages)
    if overlap:
        raise ValueError("completion survival sentinel aliases zero-initialized buffer storage")
    return tuple(selected)


def completion_zero_ranges(completion, *, storage_ranges=None):
    """Return export zero ranges for zero-initialized completion buffers only."""
    if storage_ranges is None:
        from ignition.preparation.disposable import storage_ranges as _storage_ranges

        storage_ranges = _storage_ranges
    return storage_ranges(completion_zero_buffers(completion))

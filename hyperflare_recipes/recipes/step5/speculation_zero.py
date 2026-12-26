# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure role rules for zero-initialized Step-5 shared speculative state.

When ``config.mtp`` is enabled, ``prepare_rank`` constructs a ``speculation``
namespace with a shared ``SpeculativeRngState`` (``generation`` and
``target_offset``, both int64[slots] zeros) plus proposal ``offset`` and
``generation`` int64[slots] zeros. ``PreparedRound`` binds those four tensors
to the shared ``PreparedCausalDraftRound`` bases; they are initialized to zero
and updated at runtime, but were omitted from ``disposable`` /
``export_zero_ranges``. Excluding their still-zero stored slices is safe and
matches the DeepSeek41 main-path speculative zero policy.
"""

from __future__ import annotations

RNG_ZERO_ROLES: tuple[str, ...] = (
    "generation",
    "target_offset",
)

SPECULATION_ZERO_ROLES: tuple[str, ...] = (
    "offset",
    "generation",
)


def _required_owner(owner_name, owner):
    if owner is None:
        raise ValueError(f"{owner_name} is required for zero range export")
    return owner


def _required_tensor(owner_name, owner, role):
    tensor = getattr(owner, role, None)
    if tensor is None:
        raise ValueError(f"{owner_name} is missing zero-initialized field {role}")
    return tensor


def _tensor_span(owner_name, role, tensor):
    if tensor is None:
        raise ValueError(f"{owner_name}.{role} is None")
    data_ptr = getattr(tensor, "data_ptr", None)
    if not callable(data_ptr):
        raise ValueError(f"{owner_name}.{role} has no callable data_ptr()")
    try:
        address = data_ptr()
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{owner_name}.{role} has invalid data_ptr()") from exc
    if type(address) is not int or address <= 0:
        raise ValueError(f"{owner_name}.{role} has invalid data_ptr {address!r}")
    nbytes = getattr(tensor, "nbytes", None)
    if type(nbytes) is not int or nbytes <= 0:
        raise ValueError(f"{owner_name}.{role} has invalid nbytes {nbytes!r}")
    return tensor, address, nbytes


def speculation_zero_initialized_tensors(speculation) -> tuple:
    """Return Step-5 shared speculative zero tensors, fail-closed if partial."""
    if speculation is None:
        return ()
    rng = _required_owner("speculation.rng", getattr(speculation, "rng", None))
    selected = []
    spans = []
    for role in RNG_ZERO_ROLES:
        tensor, address, nbytes = _tensor_span(
            "speculation.rng",
            role,
            _required_tensor("speculation.rng", rng, role),
        )
        selected.append(tensor)
        spans.append((f"rng.{role}", address, nbytes))
    for role in SPECULATION_ZERO_ROLES:
        tensor, address, nbytes = _tensor_span(
            "speculation",
            role,
            _required_tensor("speculation", speculation, role),
        )
        selected.append(tensor)
        spans.append((role, address, nbytes))
    seen_addresses = set()
    seen_ids = set()
    for label, address, nbytes in spans:
        if address in seen_addresses:
            raise ValueError(f"speculative zero fields alias each other at {address:#x}")
        seen_addresses.add(address)
        if id(label) in seen_ids:
            raise ValueError("duplicate speculative zero field label")
        seen_ids.add(id(label))
        # Also reject distinct addresses whose storage ranges overlap.
        for previous_label, previous_address, previous_nbytes in spans:
            if previous_label == label:
                continue
            if address < previous_address + previous_nbytes and previous_address < address + nbytes:
                raise ValueError(
                    f"speculative zero fields {previous_label!r} and {label!r} overlap"
                )
    return tuple(selected)


def speculation_zero_ranges(speculation) -> tuple[tuple[int, int], ...]:
    """Return ``(data_ptr, nbytes)`` ranges for Step-5 speculative zero state."""
    if speculation is None:
        return ()
    ranges = []
    rng = _required_owner("speculation.rng", getattr(speculation, "rng", None))
    for role in RNG_ZERO_ROLES:
        _, address, nbytes = _tensor_span(
            "speculation.rng",
            role,
            _required_tensor("speculation.rng", rng, role),
        )
        ranges.append((address, nbytes))
    for role in SPECULATION_ZERO_ROLES:
        _, address, nbytes = _tensor_span(
            "speculation",
            role,
            _required_tensor("speculation", speculation, role),
        )
        ranges.append((address, nbytes))
    addresses = [address for address, _ in ranges]
    if len(addresses) != len(set(addresses)):
        raise ValueError("speculative zero fields alias each other")
    ordered = sorted(ranges)
    for (prev_addr, prev_bytes), (addr, nbytes) in zip(ordered, ordered[1:]):
        if addr < prev_addr + prev_bytes:
            raise ValueError("speculative zero ranges overlap or alias")
    return tuple(ranges)


def speculation_zero_bytes(capacity) -> int:
    """Exact stored-zero bytes for the four ``int64[capacity]`` tensors."""
    if type(capacity) is not int or capacity <= 0:
        raise ValueError(
            f"speculative capacity must be a positive integer, got {capacity!r}"
        )
    return 4 * capacity * 8

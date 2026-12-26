# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure geometry for rehoming the DSpark Markov projection declaration template.

``PreparedMarkov`` declares ``dspark.markov.projected`` for a quantized
(NVFP4) Markov head.  The projection is always made ``functional``: the
prepared call captures only its output layout and allocates a fresh output on
every runtime invocation, so the declaration tensor is a tuning-only fixture.
When the caller supplies the shared decoder declaration examples, that fixture
can reuse an existing BF16 declaration view instead of allocating a duplicate
slab.  The helper is pure stdlib so the byte plan and declaration-key rehoming
can be exercised without torch.
"""

from __future__ import annotations

from dataclasses import dataclass

MARKOV_PROJECTED_ROLE = "dspark.markov.projected"
MARKOV_PROJECTED_BACKING_ROLES = ("scratch.attention_output", "scratch.embedding")


@dataclass(frozen=True)
class MarkovProjectedAliasPlan:
    """Element layout of the declaration-only Markov projection template."""

    rows: int
    columns: int
    backing_role: str
    backing_elements: int
    elements: int
    nbytes: int


def markov_projected_elements(rows: int, columns: int) -> int:
    """Return the (rows, columns) element count, validating both dimensions."""
    for name, value in (("rows", rows), ("columns", columns)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return rows * columns


def markov_projected_bytes(rows: int, columns: int, *, dtype_itemsize: int = 2) -> int:
    """Return exact BF16 declaration bytes for the projection template."""
    if type(dtype_itemsize) is not int or dtype_itemsize <= 0:
        raise ValueError(f"dtype_itemsize must be a positive integer, got {dtype_itemsize!r}")
    return markov_projected_elements(rows, columns) * dtype_itemsize


def plan_markov_projected_alias(
    rows: int,
    columns: int,
    *,
    backing_role: str,
    backing_elements: int,
    dtype_itemsize: int = 2,
) -> MarkovProjectedAliasPlan | None:
    """Plan a zero-offset view into ``backing_role`` or return None if too small."""
    elements = markov_projected_elements(rows, columns)
    nbytes = markov_projected_bytes(rows, columns, dtype_itemsize=dtype_itemsize)
    if not isinstance(backing_role, str) or not backing_role:
        raise ValueError("backing_role must be a non-empty string")
    if type(backing_elements) is not int or backing_elements < 0:
        raise ValueError(
            f"backing_elements must be a non-negative integer, got {backing_elements!r}"
        )
    if backing_elements < elements:
        return None
    return MarkovProjectedAliasPlan(
        rows=rows,
        columns=columns,
        backing_role=backing_role,
        backing_elements=backing_elements,
        elements=elements,
        nbytes=nbytes,
    )


def _tensor_like(value) -> bool:
    return (
        hasattr(value, "shape")
        and hasattr(value, "dtype")
        and hasattr(value, "device")
        and callable(getattr(value, "numel", None))
        and callable(getattr(value, "view", None))
        and callable(getattr(value, "is_contiguous", None))
    )


def _storage_identity(value):
    try:
        storage = value.untyped_storage()
    except (AttributeError, RuntimeError, TypeError):
        storage = None
    if storage is not None:
        key = getattr(storage, "_cdata", None)
        if key is None:
            key = getattr(storage, "data_ptr", None)
            key = key() if callable(key) else key
        if key is not None:
            return ("storage", key)
    try:
        return ("pointer", int(value.data_ptr()))
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None


def _usable_backing(value, dtype, device) -> bool:
    if not _tensor_like(value):
        return False
    if value.dtype != dtype or value.device != device:
        return False
    try:
        if not value.is_contiguous():
            return False
    except (RuntimeError, TypeError):
        return False
    return True


def alias_markov_projected_declaration(
    examples,
    *,
    shape: tuple[int, int],
    dtype,
    device,
    backing_roles: tuple[str, ...] = MARKOV_PROJECTED_BACKING_ROLES,
    disjoint_from: tuple = (),
):
    """Seed ``dspark.markov.projected`` as a view into an existing BF16 declaration.

    Returns the aliased view, or None when no compatible backing is present so
    the caller falls back to the ordinary ``declaration_tensor`` allocation.
    Backings sharing storage with any ``disjoint_from`` tensor (for example the
    Markov embedding source template) are rejected so tuning GEMM sources and
    outputs cannot overlap. The role is always stored at offset zero; a prior
    view under the same key is replaced so repeated preparation reuses the
    largest compatible backing.
    """
    if len(shape) != 2:
        raise ValueError(f"Markov projected declaration requires a 2-D shape, got {shape!r}")
    rows, columns = shape
    elements = markov_projected_elements(rows, columns)
    if not hasattr(examples, "get") or not hasattr(examples, "__setitem__"):
        raise TypeError("declaration examples must support mapping lookup and assignment")
    forbidden = {
        identity for identity in (_storage_identity(value) for value in disjoint_from)
        if identity is not None
    }
    role_key = (MARKOV_PROJECTED_ROLE, dtype, device)
    saw_usable_backing = False
    for backing_role in backing_roles:
        backing = examples.get((backing_role, dtype, device))
        if not _usable_backing(backing, dtype, device):
            continue
        saw_usable_backing = True
        if forbidden and _storage_identity(backing) in forbidden:
            continue
        try:
            backing_elements = int(backing.numel())
        except (RuntimeError, TypeError, ValueError):
            continue
        plan = plan_markov_projected_alias(
            rows,
            columns,
            backing_role=backing_role,
            backing_elements=backing_elements,
        )
        if plan is None:
            continue
        view = backing.view(-1)[:plan.elements].view(shape)
        examples[role_key] = view
        return view
    if hasattr(examples, "pop"):
        examples.pop(role_key, None)
    return None

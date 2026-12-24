# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pre-pack VMM allocation gate for DeepSeek V4.1 exported packages.

An exporter must supply mapped sizes, stored extents and graph references
before serialization. A large allocation with no graph references warrants
inspection even if no payload bytes are stored.

The module uses only the Python standard library so the gate runs offline on
CPU and in pre-pack pipeline stages without torch, b12x, or ignition.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_MAX_UNREFERENCED_STORED_BYTES = 4 << 20
DEFAULT_MAX_UNREFERENCED_PURE_SCRATCH_BYTES = 16 << 20

_DEVICE_MEMORY = frozenset({"device", "gpu"})
_HOST_MEMORY = frozenset({"mappedhost", "mapped_host", "host"})
_PEER_MEMORY = frozenset({"peer"})


@dataclass(frozen=True)
class AllocationRef:
    """One exported allocation and its captured-graph reference count."""

    name: str
    storage: str | None
    size_bytes: int
    stored_bytes: int
    graph_refs: int
    memory: str
    arena: int | None = None

    @property
    def is_device(self) -> bool:
        return self.memory in _DEVICE_MEMORY


@dataclass(frozen=True)
class AllocationViolation:
    """A fail-closed gate finding for one allocation."""

    allocation: str
    storage: str | None
    size_bytes: int
    stored_bytes: int
    graph_refs: int
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "allocation": self.allocation,
            "storage": self.storage,
            "size_bytes": self.size_bytes,
            "stored_bytes": self.stored_bytes,
            "graph_refs": self.graph_refs,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PackLeakAudit:
    """Result of auditing one export-plan allocation report."""

    allocations: tuple[AllocationRef, ...]
    violations: tuple[AllocationViolation, ...]
    max_unreferenced_stored_bytes: int
    max_unreferenced_pure_scratch_bytes: int

    @property
    def ok(self) -> bool:
        return not self.violations

    @property
    def unreferenced_device_bytes(self) -> int:
        return sum(
            item.size_bytes
            for item in self.allocations
            if item.is_device and item.graph_refs == 0
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "thresholds": {
                "max_unreferenced_stored_bytes": self.max_unreferenced_stored_bytes,
                "max_unreferenced_pure_scratch_bytes": self.max_unreferenced_pure_scratch_bytes,
            },
            "allocations_checked": len(self.allocations),
            "device_allocations": sum(1 for item in self.allocations if item.is_device),
            "unreferenced_device_bytes": self.unreferenced_device_bytes,
            "violations": [item.as_dict() for item in self.violations],
        }


def _nonnegative_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer, got {value!r}")
    return value


def _reference_count(value: Any, *, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer count or list of graph names")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{label} must be nonnegative, got {value!r}")
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        names = set()
        for entry in value:
            if not isinstance(entry, str) or not entry:
                raise ValueError(f"{label} graph names must be nonempty strings, got {entry!r}")
            names.add(entry)
        return len(names)
    raise ValueError(f"{label} must be an integer count or list of graph names")


def _memory_kind(raw: Any, name: str, *, label: str) -> str:
    if raw is None:
        if name.startswith("host-"):
            return "mapped_host"
        return "peer" if name.startswith("peer-") else "device"
    if not isinstance(raw, str):
        raise ValueError(f"{label} must be a string")
    normalized = raw.strip().lower().replace("-", "_")
    if normalized in _DEVICE_MEMORY:
        return "device"
    if normalized in _HOST_MEMORY:
        return "mapped_host"
    if normalized in _PEER_MEMORY:
        return "peer"
    raise ValueError(f"{label} has unknown memory kind {raw!r}")


def _read_int_field(entry: Mapping[str, Any], names: tuple[str, ...], *, label: str) -> int | None:
    found = [(name, entry[name]) for name in names if name in entry]
    if not found:
        return None
    first_name, first = found[0]
    value = _nonnegative_int(first, label=f"{label}.{first_name}")
    for other_name, other in found[1:]:
        other_value = _nonnegative_int(other, label=f"{label}.{other_name}")
        if other_value != value:
            raise ValueError(
                f"{label}.{first_name} ({value}) disagrees with {label}.{other_name} ({other_value})"
            )
    return value


def _allocation_ref(
    entry: Any,
    *,
    index: int,
    top_level_refs: Mapping[str, int],
    referenced_names: set[str] | None,
) -> AllocationRef:
    if not isinstance(entry, Mapping):
        raise ValueError(f"allocations[{index}] must be an object")
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"allocations[{index}].name must be a nonempty string")
    label = f"allocation {name!r}"
    size = _read_int_field(entry, ("size_bytes", "size"), label=label)
    if size is None:
        raise ValueError(f"{label} requires size or size_bytes")
    stored = _read_int_field(entry, ("stored_bytes", "stored"), label=label)
    if stored is None:
        raise ValueError(f"{label} requires stored or stored_bytes")
    if stored > size:
        raise ValueError(f"{label} stored bytes ({stored}) exceed size ({size})")
    storage = entry.get("storage")
    if storage is not None and (not isinstance(storage, str) or not storage):
        raise ValueError(f"{label}.storage must be a nonempty string when present")
    arena = entry.get("arena")
    if arena is not None:
        arena = _nonnegative_int(arena, label=f"{label}.arena")
    memory = _memory_kind(entry.get("memory"), name, label=f"{label}.memory")

    graph_refs = top_level_refs.get(name)
    for field in ("graph_refs", "graph_references"):
        if field not in entry:
            continue
        count = _reference_count(entry[field], label=f"{label}.{field}")
        if graph_refs is not None and graph_refs != count:
            raise ValueError(f"{label} graph reference counts disagree")
        graph_refs = count
    if referenced_names is not None:
        referenced = name in referenced_names
        if graph_refs is not None and bool(graph_refs) != referenced:
            raise ValueError(f"{label} reference count and referenced_allocations disagree")
        if graph_refs is None:
            graph_refs = int(referenced)
    if graph_refs is None:
        raise ValueError(f"{label} has no graph reference count")
    return AllocationRef(
        name=name,
        storage=storage,
        size_bytes=size,
        stored_bytes=stored,
        graph_refs=graph_refs,
        memory=memory,
        arena=arena,
    )


def audit_prepack_allocations(
    payload: Mapping[str, Any],
    *,
    max_unreferenced_stored_bytes: int = DEFAULT_MAX_UNREFERENCED_STORED_BYTES,
    max_unreferenced_pure_scratch_bytes: int = DEFAULT_MAX_UNREFERENCED_PURE_SCRATCH_BYTES,
) -> PackLeakAudit:
    """Validate an export-plan allocation report and return any leak findings.

    ``payload`` is an object with an ``allocations`` list. An allocation may
    carry its own ``graph_refs`` (an integer count or a list of graph names);
    otherwise a top-level ``graph_refs`` mapping by allocation name or a
    ``referenced_allocations`` list supplies the reference counts. Missing
    reference information fails closed with ``ValueError``. Device allocations
    with zero graph references violate the gate when stored bytes exceed
    ``max_unreferenced_stored_bytes`` or, for zero-stored allocations, when
    their mapped size exceeds ``max_unreferenced_pure_scratch_bytes``.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("export-plan report must be a JSON object")
    max_stored = _nonnegative_int(
        max_unreferenced_stored_bytes, label="max_unreferenced_stored_bytes"
    )
    max_scratch = _nonnegative_int(
        max_unreferenced_pure_scratch_bytes, label="max_unreferenced_pure_scratch_bytes"
    )
    raw_allocations = payload.get("allocations")
    if not isinstance(raw_allocations, list) or not raw_allocations:
        raise ValueError("export-plan report requires a nonempty allocations list")
    top_refs = {}
    for field in ("graph_refs", "graph_references"):
        mapping = payload.get(field, {})
        if not isinstance(mapping, Mapping):
            raise ValueError(f"{field} must map allocation names to references")
        for name, value in mapping.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"{field} keys must be nonempty strings")
            count = _reference_count(value, label=f"{field}[{name!r}]")
            if top_refs.setdefault(name, count) != count:
                raise ValueError(f"graph reference counts for {name!r} disagree")
    referenced_names = None
    if "referenced_allocations" in payload:
        listed = payload["referenced_allocations"]
        if not isinstance(listed, list) or not all(isinstance(n, str) and n for n in listed):
            raise ValueError("referenced_allocations must be a list of nonempty names")
        referenced_names = set(listed)

    allocations: list[AllocationRef] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw_allocations):
        item = _allocation_ref(
            entry,
            index=index,
            top_level_refs=top_refs,
            referenced_names=referenced_names,
        )
        if item.name in seen:
            raise ValueError(f"duplicate allocation name {item.name!r}")
        seen.add(item.name)
        allocations.append(item)

    unknown = (top_refs.keys() - seen) | ((referenced_names or set()) - seen)
    if unknown:
        raise ValueError(f"references to unknown allocations: {sorted(unknown)}")

    violations: list[AllocationViolation] = []
    for item in allocations:
        if not item.is_device or item.graph_refs != 0:
            continue
        if item.stored_bytes > max_stored:
            violations.append(
                AllocationViolation(
                    allocation=item.name,
                    storage=item.storage,
                    size_bytes=item.size_bytes,
                    stored_bytes=item.stored_bytes,
                    graph_refs=item.graph_refs,
                    reason=(
                        f"device allocation stores {item.stored_bytes} B with 0 graph refs "
                        f"(limit {max_stored} B)"
                    ),
                )
            )
        elif item.stored_bytes == 0 and item.size_bytes > max_scratch:
            violations.append(
                AllocationViolation(
                    allocation=item.name,
                    storage=item.storage,
                    size_bytes=item.size_bytes,
                    stored_bytes=item.stored_bytes,
                    graph_refs=item.graph_refs,
                    reason=(
                        f"pure-scratch device allocation maps {item.size_bytes} B with 0 graph refs "
                        f"(limit {max_scratch} B)"
                    ),
                )
            )
    return PackLeakAudit(
        allocations=tuple(allocations),
        violations=tuple(violations),
        max_unreferenced_stored_bytes=max_stored,
        max_unreferenced_pure_scratch_bytes=max_scratch,
    )

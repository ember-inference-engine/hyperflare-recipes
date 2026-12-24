# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python geometry for aliasing DSpark draft BF16 logits into target logits storage.

DSpark split proposal graphs execute only the draft body and its Markov head. The
Markov projection writes at most ``batch_capacity`` rows of FP32 logits through the
``scratch.local_logits`` role, while the draft body writes BF16 logits with a
different dtype. Both roles can share the target ``scratch.local_logits`` backing
when the BF16 region starts after the Markov prefix and the target storage is large
enough; verify, prefill, and decode graphs do not touch the BF16 draft region.
"""

from __future__ import annotations

from dataclasses import dataclass

from .parallel import TensorParallelShard

DRAFT_LOGITS_ROLE = "scratch.local_logits"
DRAFT_LOGITS_VOCAB_SIZE = 129280
DRAFT_LOGITS_VOCAB_ALIGNMENT = 64
DRAFT_LOGITS_TARGET_ELEMENT_BYTES = 4
DRAFT_LOGITS_DRAFT_ELEMENT_BYTES = 2
MARKOV_LOGITS_ELEMENT_BYTES = 4


@dataclass(frozen=True)
class DraftLogitsAliasPlan:
    """Byte layout of a BF16 draft-logits view inside target FP32 logits storage."""

    start_bytes: int
    nbytes: int
    rows: int
    columns: int
    reserved_prefix_bytes: int
    target_storage_bytes: int

    @property
    def end_bytes(self) -> int:
        return self.start_bytes + self.nbytes


def draft_logits_geometry(
    tokens: int,
    world_size: int,
    *,
    vocab_size: int = DRAFT_LOGITS_VOCAB_SIZE,
    alignment: int = DRAFT_LOGITS_VOCAB_ALIGNMENT,
) -> tuple[int, int]:
    """Return the ``DraftScratch`` BF16 ``scratch.local_logits`` shape for a catalog."""
    if type(tokens) is not int or tokens <= 0:
        raise ValueError(f"draft logits tokens must be a positive integer, got {tokens!r}")
    if type(world_size) is not int or world_size < 1:
        raise ValueError(f"draft logits world size must be a positive integer, got {world_size!r}")
    _, columns = TensorParallelShard(0, world_size).padded_partition(vocab_size, alignment=alignment)
    return tokens, columns


def markov_logits_reserved_bytes(
    batch_capacity: int,
    *,
    enabled: bool,
    markov_columns: int,
) -> int:
    """Return the FP32 target-logits prefix reserved for the proposal Markov head."""
    if type(enabled) is not bool:
        raise TypeError("markov logits enabled must be a boolean")
    if type(batch_capacity) is not int or batch_capacity < 0:
        raise ValueError(f"batch_capacity must be a non-negative integer, got {batch_capacity!r}")
    if type(markov_columns) is not int or markov_columns <= 0:
        raise ValueError(f"markov_columns must be a positive integer, got {markov_columns!r}")
    return batch_capacity * markov_columns * MARKOV_LOGITS_ELEMENT_BYTES if enabled else 0


def plan_draft_logits_alias(
    *,
    target_storage_bytes: int,
    target_storage_offset_bytes: int,
    target_usable_bytes: int,
    reserved_prefix_bytes: int,
    rows: int,
    columns: int,
    draft_element_bytes: int = DRAFT_LOGITS_DRAFT_ELEMENT_BYTES,
) -> DraftLogitsAliasPlan | None:
    """Lay out a contiguous BF16 draft-logits view in existing target logits storage.

    ``target_storage_offset_bytes`` is the target view's byte offset within its
    storage and ``target_usable_bytes`` is the byte span owned by that target view.
    The returned view starts after ``reserved_prefix_bytes`` from the target offset
    and must stay within the target's usable span as well as the storage, so a
    proposal graph's FP32 Markov logits prefix and BF16 draft logits never overlap
    and aliases never escape into another role's parent slab. Returns ``None`` when
    the target span cannot fit the view or the byte offset is not aligned to the
    draft element width.
    """
    for name, value in (
        ("target_storage_bytes", target_storage_bytes),
        ("target_storage_offset_bytes", target_storage_offset_bytes),
        ("target_usable_bytes", target_usable_bytes),
        ("reserved_prefix_bytes", reserved_prefix_bytes),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    for name, value in (("rows", rows), ("columns", columns)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if type(draft_element_bytes) is not int or draft_element_bytes <= 0:
        raise ValueError(f"draft_element_bytes must be a positive integer, got {draft_element_bytes!r}")
    target_end = target_storage_offset_bytes + target_usable_bytes
    if target_end > target_storage_bytes:
        return None
    nbytes = rows * columns * draft_element_bytes
    start = target_storage_offset_bytes + reserved_prefix_bytes
    if start % draft_element_bytes != 0:
        return None
    if start + nbytes > target_end:
        return None
    return DraftLogitsAliasPlan(
        start_bytes=start,
        nbytes=nbytes,
        rows=rows,
        columns=columns,
        reserved_prefix_bytes=reserved_prefix_bytes,
        target_storage_bytes=target_storage_bytes,
    )


def find_role_key(examples: dict, role: str, dtype: object, device: object) -> tuple | None:
    """Return the full ``(role, dtype, device)`` declaration key when present."""
    key = (role, dtype, device)
    return key if key in examples else None


def plan_existing_draft_logits_reuse(
    *,
    existing_storage_ptr: int,
    existing_storage_bytes: int,
    existing_storage_offset_bytes: int,
    existing_nbytes: int,
    target_storage_ptr: int,
    target_storage_bytes: int,
    target_storage_offset_bytes: int,
    target_usable_bytes: int,
    reserved_prefix_bytes: int,
    rows: int,
    columns: int,
    draft_element_bytes: int = DRAFT_LOGITS_DRAFT_ELEMENT_BYTES,
) -> DraftLogitsAliasPlan | None:
    """Validate reuse of an existing BF16 draft-logits declaration view.

    An existing view is reusable only when it lives in the current target storage,
    holds at least the requested BF16 elements, and the byte range the draft graph
    would use is either entirely inside the target's usable span after the Markov
    prefix or entirely disjoint from that span. Foreign storage, a partial overlap
    with the current target span, or a range that starts before the Markov prefix
    is rejected so the caller drops the stale key on a private copy and seeds a
    fresh alias for the current target.
    """
    for name, value in (
        ("existing_storage_bytes", existing_storage_bytes),
        ("existing_storage_offset_bytes", existing_storage_offset_bytes),
        ("existing_nbytes", existing_nbytes),
        ("target_storage_bytes", target_storage_bytes),
        ("target_storage_offset_bytes", target_storage_offset_bytes),
        ("target_usable_bytes", target_usable_bytes),
        ("reserved_prefix_bytes", reserved_prefix_bytes),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    if type(existing_storage_ptr) is not int or type(target_storage_ptr) is not int:
        raise TypeError("storage pointers must be integers")
    for name, value in (("rows", rows), ("columns", columns)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if type(draft_element_bytes) is not int or draft_element_bytes <= 0:
        raise ValueError(f"draft_element_bytes must be a positive integer, got {draft_element_bytes!r}")
    if existing_storage_ptr != target_storage_ptr:
        return None
    required = rows * columns * draft_element_bytes
    if existing_nbytes < required:
        return None
    existing_end_storage = existing_storage_offset_bytes + existing_nbytes
    if existing_end_storage > existing_storage_bytes:
        return None
    target_end = target_storage_offset_bytes + target_usable_bytes
    if target_end > target_storage_bytes:
        return None
    if existing_storage_offset_bytes % draft_element_bytes != 0:
        return None
    existing_end = existing_storage_offset_bytes + required
    within_target_after_prefix = (
        existing_storage_offset_bytes >= target_storage_offset_bytes + reserved_prefix_bytes
        and existing_end <= target_end
    )
    disjoint_from_target = (
        existing_end <= target_storage_offset_bytes or existing_storage_offset_bytes >= target_end
    )
    if not (within_target_after_prefix or disjoint_from_target):
        return None
    return DraftLogitsAliasPlan(
        start_bytes=existing_storage_offset_bytes,
        nbytes=required,
        rows=rows,
        columns=columns,
        reserved_prefix_bytes=reserved_prefix_bytes,
        target_storage_bytes=target_storage_bytes,
    )


def alias_byte_ranges_disjoint(plan: DraftLogitsAliasPlan, *, markov_start_bytes: int = 0) -> bool:
    """Return whether the alias view starts after the concurrent Markov FP32 prefix."""
    markov_end = markov_start_bytes + plan.reserved_prefix_bytes
    return plan.start_bytes >= markov_end


def existing_draft_logits_overlaps_markov(
    *,
    existing_storage_ptr: int,
    existing_storage_offset_bytes: int,
    existing_nbytes: int,
    target_storage_ptr: int,
    target_storage_offset_bytes: int,
    reserved_prefix_bytes: int,
) -> bool:
    """Return True when a pre-seeded BF16 draft logits view overlaps the live FP32 Markov prefix.

    When a shared declaration dictionary is reused across preparations with
    different Markov prefix sizes (for example a non-Markov or smaller-batch
    graph followed by a wider Markov-enabled split proposal graph), reusing an
    existing BF16 view backed by the same target storage at byte offset <
    ``target_storage_offset_bytes + reserved_prefix_bytes`` would alias live
    FP32 Markov logits.
    """
    if reserved_prefix_bytes <= 0 or existing_storage_ptr != target_storage_ptr:
        return False
    markov_start = target_storage_offset_bytes
    markov_end = target_storage_offset_bytes + reserved_prefix_bytes
    existing_end = existing_storage_offset_bytes + existing_nbytes
    return existing_storage_offset_bytes < markov_end and existing_end > markov_start


def sync_non_logits_examples(
    caller_examples: dict | None,
    allocated_examples: dict | None,
    *,
    pre_snapshot: dict | None = None,
    isolated_key: object = None,
) -> None:
    """Propagate newly allocated or grown non-logits roles back into a shared caller dict.

    When ``_alias_draft_logits_examples`` clones ``caller_examples`` to isolate the
    owner-specific BF16 ``scratch.local_logits`` entry (either to seed a new alias
    or to drop a Markov-overlapping entry), ``Scratch.allocate`` inserts any newly
    allocated or resized non-logits roles into that private copy. Syncing those
    non-isolated keys back preserves cross-owner role sharing (e.g. wide/narrow/DCP
    sharing ``scratch_examples``) without leaking owner-specific BF16 logits views.
    """
    if (
        caller_examples is None
        or allocated_examples is None
        or allocated_examples is caller_examples
    ):
        return
    baseline = {} if pre_snapshot is None else pre_snapshot
    for key, value in allocated_examples.items():
        if key == isolated_key:
            continue
        if key not in baseline or baseline[key] is not value:
            caller_examples[key] = value


def draft_logits_alias_matches(
    *,
    actual_storage_ptr: int,
    actual_storage_offset_elements: int,
    actual_shape: tuple[int, int],
    target_storage_ptr: int,
    plan: DraftLogitsAliasPlan,
) -> bool:
    """Return whether an allocated draft logits tensor consumed the planned alias view."""
    if type(actual_storage_ptr) is not int or type(target_storage_ptr) is not int:
        return False
    if type(actual_storage_offset_elements) is not int:
        return False
    if not isinstance(actual_shape, tuple) or len(actual_shape) != 2:
        return False
    return (
        actual_storage_ptr == target_storage_ptr
        and actual_storage_offset_elements == plan.start_bytes // DRAFT_LOGITS_DRAFT_ELEMENT_BYTES
        and actual_shape == (plan.rows, plan.columns)
    )

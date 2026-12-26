# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib lifetime layout for DSpark context preparation scratch declarations.

``PreparedContext`` stages one accepted-context pass in this fixed order on a
single stream::

    main_projection -> projected -> RMSNorm -> main -> context_projection -> kv
        -> (fused or per-layer RMSNorm/RoPE) -> normalized -> cache writers

The declaration tensors exist so preparation/tuning can size each kernel output;
the runtime forward allocates its own outputs (or overlap buffers) from these
layouts.  A single declaration per role used to keep five BF16 tensors live for
the full graph catalog even though their lifetimes are strictly serial:

* ``kv`` is written only after ``projected`` has been consumed by the RMSNorm.
* ``normalized`` is written from ``kv`` (the fused CUDA path writes a runtime
  ``normalized_all`` tensor; the non-fused path reuses one ``normalized`` row
  slice per DSpark stage), so this planner conservatively keeps it disjoint
  from ``kv`` while per-layer staging still reads every ``kv`` slice.
* output-sharded ``local_projected`` is consumed by the context gather before
  the RMSNorm overwrites ``main``.

When the geometry fits, this module places those views in the unused suffix of
``projected`` / ``main``; otherwise it reports them as dedicated declarations,
exactly matching the previous allocation.  ``projected`` and ``main`` stay
separate because the RMSNorm reads ``projected`` while writing ``main``.
"""

from __future__ import annotations

from dataclasses import dataclass

CONTEXT_PROJECTED_ROLE = "dspark.context.projected"
CONTEXT_MAIN_ROLE = "dspark.context.main"
CONTEXT_KV_ROLE = "dspark.context.kv"
CONTEXT_NORMALIZED_ROLE = "dspark.context.normalized"
CONTEXT_LOCAL_PROJECTED_ROLE = "dspark.context.local_projected"
CONTEXT_SLOTS_ROLE = "dspark.context.slots"

_NORMALIZED_COLUMNS = 512


@dataclass(frozen=True)
class ContextScratchView:
    """One BF16 declaration role and where its backing storage lives."""

    role: str
    backing: str  # "projected", "main", or "dedicated"
    shape: tuple[int, int]
    offset: int = 0
    numel: int = 0

    def __post_init__(self) -> None:
        if self.backing not in ("projected", "main", "dedicated"):
            raise ValueError(f"unsupported context scratch backing {self.backing!r}")
        if len(self.shape) != 2 or any(type(value) is not int or value < 0 for value in self.shape):
            raise ValueError("context scratch view shape must be two non-negative integers")
        if self.numel != _numel(self.shape):
            raise ValueError("context scratch view element count disagrees with shape")
        if type(self.offset) is not int or self.offset < 0:
            raise ValueError("context scratch view offset must be a non-negative integer")
        if self.backing == "dedicated" and self.offset != 0:
            raise ValueError("dedicated context scratch roles start at offset zero")


def _numel(shape: tuple[int, int]) -> int:
    return shape[0] * shape[1]


@dataclass(frozen=True)
class ContextScratchPlan:
    """Lifetime plan for ``PreparedContext``'s BF16 declaration roles."""

    views: tuple[ContextScratchView, ...]
    unique_elements: int
    legacy_elements: int
    projected_elements: int
    main_elements: int

    def view(self, role: str) -> ContextScratchView:
        for candidate in self.views:
            if candidate.role == role:
                return candidate
        raise KeyError(role)

    @property
    def aliased_roles(self) -> tuple[str, ...]:
        return tuple(view.role for view in self.views if view.backing != "dedicated")

    @property
    def dedicated_bf16_views(self) -> tuple[ContextScratchView, ...]:
        return tuple(view for view in self.views if view.backing == "dedicated")

    @property
    def unique_bytes(self) -> int:
        return self.unique_elements * 2

    @property
    def legacy_bytes(self) -> int:
        return self.legacy_elements * 2

    @property
    def saved_bytes(self) -> int:
        return self.legacy_bytes - self.unique_bytes


@dataclass(frozen=True)
class ContextScratchMaterialization:
    """Where ``PreparedContext`` materializes one context scratch role."""

    role: str
    backing: str  # "projected", "main", "routed", or "dedicated"
    offset: int = 0

    def __post_init__(self) -> None:
        if self.backing not in ("projected", "main", "routed", "dedicated"):
            raise ValueError(f"unsupported context scratch materialization {self.backing!r}")
        if type(self.offset) is not int or self.offset < 0:
            raise ValueError("context scratch materialization offset must be a non-negative integer")


def plan_context_scratch(
    tokens: int,
    hidden: int,
    kv_columns: int,
    *,
    local_hidden: int | None = None,
) -> ContextScratchPlan:
    """Return the lifetime-packed declaration layout for one ``PreparedContext``.

    ``tokens`` is the maximum decoder-auxiliary row count, ``hidden`` the draft
    context hidden width, and ``kv_columns`` the concatenated per-layer context
    KV width (``512 * draft_layers``).  ``local_hidden`` is supplied only for
    output-sharded draft projections.
    """
    for name, value in (("tokens", tokens), ("hidden", hidden), ("kv_columns", kv_columns)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"context scratch {name} must be a positive integer")
    if local_hidden is not None and (type(local_hidden) is not int or local_hidden <= 0):
        raise ValueError("context scratch local_hidden must be a positive integer or None")

    projected_capacity = tokens * hidden
    main_capacity = tokens * hidden
    views = [
        ContextScratchView(CONTEXT_PROJECTED_ROLE, "dedicated", (tokens, hidden), 0, projected_capacity),
        ContextScratchView(CONTEXT_MAIN_ROLE, "dedicated", (tokens, hidden), 0, main_capacity),
    ]

    # kv is written after projected is consumed by the RMSNorm.
    kv_numel = tokens * kv_columns
    used_projected = 0
    if kv_numel <= projected_capacity:
        views.append(ContextScratchView(CONTEXT_KV_ROLE, "projected", (tokens, kv_columns), 0, kv_numel))
        used_projected = kv_numel
    else:
        views.append(ContextScratchView(CONTEXT_KV_ROLE, "dedicated", (tokens, kv_columns), 0, kv_numel))

    # normalized is written after kv has been read (or is only a planning shape
    # on the fused CUDA path).  Keep it disjoint from kv so per-layer staging can
    # read every kv slice while writing normalized.
    normalized_numel = tokens * _NORMALIZED_COLUMNS
    if used_projected + normalized_numel <= projected_capacity:
        views.append(ContextScratchView(
            CONTEXT_NORMALIZED_ROLE, "projected", (tokens, _NORMALIZED_COLUMNS),
            used_projected, normalized_numel,
        ))
        used_projected += normalized_numel
    else:
        views.append(ContextScratchView(
            CONTEXT_NORMALIZED_ROLE, "dedicated", (tokens, _NORMALIZED_COLUMNS), 0, normalized_numel
        ))

    # Output-sharded main projection writes local_projected before the context
    # gather; the following RMSNorm writes main after local_projected is dead.
    if local_hidden is not None:
        local_numel = tokens * local_hidden
        if local_numel <= main_capacity:
            views.append(ContextScratchView(
                CONTEXT_LOCAL_PROJECTED_ROLE, "main", (tokens, local_hidden), 0, local_numel
            ))
        else:
            views.append(ContextScratchView(
                CONTEXT_LOCAL_PROJECTED_ROLE, "dedicated", (tokens, local_hidden), 0, local_numel
            ))

    legacy_elements = 2 * projected_capacity + kv_numel + normalized_numel
    if local_hidden is not None:
        legacy_elements += tokens * local_hidden
    unique_elements = projected_capacity + main_capacity + sum(
        view.numel
        for view in views
        if view.backing == "dedicated"
        and view.role not in (CONTEXT_PROJECTED_ROLE, CONTEXT_MAIN_ROLE)
    )
    return ContextScratchPlan(
        views=tuple(views),
        unique_elements=unique_elements,
        legacy_elements=legacy_elements,
        projected_elements=projected_capacity,
        main_elements=main_capacity,
    )


def context_scratch_materialization_targets(
    plan: ContextScratchPlan,
    *,
    routed: bool,
) -> tuple[ContextScratchMaterialization, ...]:
    """Return the backing storage and element offset for each context scratch role.

    In fallback mode the root ``projected`` and ``main`` declarations are
    materialized once and aliased views slice those exact backings; any other
    dedicated view allocates its own tensor.  In routed mode every role,
    including dedicated extra views, is a view into the single declared routed
    slab in the same element order used by ``unique_elements``.
    """
    if not isinstance(routed, bool):
        raise ValueError("routed must be a bool")
    targets: list[ContextScratchMaterialization] = []
    main_base = plan.projected_elements
    cursor = main_base + plan.main_elements
    for view in plan.views:
        if routed:
            if view.role == CONTEXT_PROJECTED_ROLE:
                backing, offset = "routed", 0
            elif view.role == CONTEXT_MAIN_ROLE:
                backing, offset = "routed", main_base
            elif view.backing == "dedicated":
                backing, offset = "routed", cursor
                cursor += view.numel
            elif view.backing == "projected":
                backing, offset = "routed", view.offset
            else:
                backing, offset = "routed", main_base + view.offset
        elif view.backing == "dedicated":
            if view.role == CONTEXT_PROJECTED_ROLE:
                backing, offset = "projected", 0
            elif view.role == CONTEXT_MAIN_ROLE:
                backing, offset = "main", 0
            else:
                backing, offset = "dedicated", 0
        else:
            backing, offset = view.backing, view.offset
        targets.append(ContextScratchMaterialization(view.role, backing, offset))
    if routed and cursor != plan.unique_elements:
        raise ValueError(
            f"routed context scratch materialization spans {cursor} elements, "
            f"expected unique_elements={plan.unique_elements}"
        )
    return tuple(targets)


def preseed_context_scratch_declarations(
    examples: dict,
    declaration_tensor_fn,
    *,
    rows: int,
    hidden_size: int,
    draft_layers: int,
    output_world: int,
    device,
    bfloat16,
) -> ContextScratchPlan:
    """Declare only the context roles required by ``plan_context_scratch``.

    Shared with ``deepseek41/bootstrap.py`` so preseeded backing always matches
    ``PreparedContext``'s lifetime layout, including geometries that need the
    dedicated fallback roles.
    """
    local_hidden = (
        hidden_size // output_world
        if output_world > 1 and hidden_size % output_world == 0
        else None
    )
    plan = plan_context_scratch(
        rows, hidden_size, 512 * draft_layers, local_hidden=local_hidden
    )
    for view in plan.views:
        if view.backing == "dedicated":
            declaration_tensor_fn(examples, view.role, view.shape, bfloat16, device)
    return plan

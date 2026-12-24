# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Lifetime-disjoint placement for DSpark post-decoder context scratch.

``PreparedContext`` runs after the target decoder has completed its forward in
one graph, while ``dp_ep.routed`` is written and consumed only inside target
MoE layers.  When that already-declared BF16 slab has enough capacity, the
context projections reuse disjoint slices of it instead of retaining a separate
declaration slab in ``examples``.  This module is pure stdlib so preparation
geometry and capacity decisions can be proved without importing torch or
ignition.
"""

from __future__ import annotations

from dataclasses import dataclass

CONTEXT_KV_COLUMNS_PER_LAYER = 512
CONTEXT_NORM_COLUMNS = 512


@dataclass(frozen=True)
class ContextScratchSpan:
    """Element offset and length of one context scratch tensor in the shared slab."""

    offset: int
    elements: int


@dataclass(frozen=True)
class ContextScratchLayout:
    """Element placement of DSpark context scratch roles in one BF16 slab.

    Offsets are in BF16 elements.  Every role occupies a disjoint range so the
    main projection, normalization, context-KV projection, and commit path keep
    the same non-overlapping buffer contract as separate declarations.
    ``local_projected`` is present only for an output-sharded draft main
    projection.
    """

    total_elements: int
    projected: ContextScratchSpan
    main: ContextScratchSpan
    kv: ContextScratchSpan
    normalized: ContextScratchSpan
    local_projected: ContextScratchSpan | None = None


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def context_scratch_layout(
    tokens: int,
    hidden: int,
    draft_layers: int,
    *,
    local_hidden: int | None = None,
) -> ContextScratchLayout:
    """Return the exact BF16 element placement for one DSpark context role set."""
    tokens = _positive_int(tokens, "context tokens")
    hidden = _positive_int(hidden, "hidden size")
    draft_layers = _positive_int(draft_layers, "draft layers")
    if local_hidden is not None:
        local_hidden = _positive_int(local_hidden, "local hidden size")
        if local_hidden > hidden:
            raise ValueError("local hidden size cannot exceed the full hidden size")
    offset = 0

    def reserve(elements):
        nonlocal offset
        span = ContextScratchSpan(offset=offset, elements=elements)
        offset += elements
        return span

    projected = reserve(tokens * hidden)
    main = reserve(tokens * hidden)
    kv = reserve(tokens * CONTEXT_KV_COLUMNS_PER_LAYER * draft_layers)
    normalized = reserve(tokens * CONTEXT_NORM_COLUMNS)
    local_projected = (
        reserve(tokens * local_hidden) if local_hidden is not None else None
    )
    return ContextScratchLayout(
        total_elements=offset,
        projected=projected,
        main=main,
        kv=kv,
        normalized=normalized,
        local_projected=local_projected,
    )


def context_scratch_reuses_routed(
    tokens: int,
    hidden: int,
    draft_layers: int,
    routed_elements: int,
    *,
    local_hidden: int | None = None,
) -> bool:
    """Whether an already-declared routed slab can hold the full context layout."""
    if isinstance(routed_elements, bool) or not isinstance(routed_elements, int):
        raise ValueError("routed scratch elements must be an integer")
    if routed_elements <= 0:
        return False
    return (
        context_scratch_layout(
            tokens, hidden, draft_layers, local_hidden=local_hidden
        ).total_elements
        <= routed_elements
    )

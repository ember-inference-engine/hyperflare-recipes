#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Plan per-layer DeepSeek V4.1 elastic shadow-expert slot budgets from a top-6 route trace.

This is the fixed-total slot allocator for ``[OPEN-B6-N1]``. It reads the existing
top-6 JSONL route trace consumed by ``scripts/deepseek41_shadow_profile.py`` and
spends up to the same total slot count as uniform ``--ep-shadow-experts 4``
(40 layers x 4 = 160 replicated slots by default), placing more slots on layers
whose live remote traffic benefits most instead of giving every layer four slots.
Unchanged or lower total slot counts never increase packed expert bytes, and
layers that drop to zero slots also release their 1,536-byte int32 expert map.

Relation to existing tools: endorsed B6-31/PR #166
``scripts/deepseek41_shadow_epoch_budgets.py`` (byte-identical copies in
Skeptic-endorsed Wave-2 PR #187 ``3e5e3900dd``) already replays the same top-6
route trace with per-destination-peer bundle accounting and exact fixed-total DP
for static and per-wave budgets under its own per-layer caps. B6-23/PR #141
``scripts/deepseek41_shadow_epoch_profiles.py`` is the offline materialize/audit
bridge for per-wave swap schedules (loader-compatible per-wave profiles with
deterministic digests, churn caps, and primary/held-out trace replay). This N1
planner is not a generic replacement for either tool and composes with them at
the profile/accounting-contract level: #166 supplies the generic fixed-total
send-DP baseline, #141 supplies per-wave profile materialization/audit/replay,
and N1 adds the explicit shape contract (hottest up to 12 positive-send layers
in 6..8, other positive-send layers in 0..2, zero-send layers forced to 0),
evaluates the best of frequency/bundle order candidates per layer, emits one
production-loadable static profile plus required elastic cap and memory report,
and is offline per-trace planning only. Live-window hysteresis and persisted
chooser state belong to N2/PR #229 and are not implemented here.

The N1 operator target is 6..8 slots on the 12 hottest layers and 0..2 slots on
the balanced layers at the same total as today. Those literals are arithmetically
inconsistent at the default total: 12*8 + 28*2 = 152, not 160. The planner
therefore enforces the per-layer shape contract explicitly and makes the
resolution visible rather than silently claiming an emergent shape:

* Zero-remote-send layers are never eligible for hot/balanced slots: their upper
  bound is 0 so they release their expert maps instead of receiving dead slots.
  ``shape_max_total`` is computed only over positive-send layers, and a trace
  with no remote sends at all fails closed (matching N2 zero-traffic behavior).
* ``shape_policy="cap-total"`` (default) selects up to the hottest 12
  positive-send layers and honors hot[6,8]/balanced[0,2] on those active layers;
  with 40 positive-send layers and ``--total-slots 160`` it emits the largest
  shape-feasible total of 152 slots and reports ``unallocated_slots=8`` (memory
  strictly below today's uniform plan). Sparse traces scale the cap to their
  positive-send capacity (e.g. 5 active layers -> at most 5*8 = 40 slots, all 35
  zero-send layers at budget 0).
* ``shape_policy="expand-hot"`` keeps the requested exact total and expands the
  hot set beyond 12 among positive-send layers only as far as needed (14 layers
  for 160 on 40 positive-send layers), still honoring hot[6,8]/balanced[0,2] for
  that partition; it fails closed when the active layers cannot spend the total.

Pass ``--no-shape-contract`` to run the unconstrained exact-total DP instead.
Whichever policy is used, the emitted profile can contain more than 4 slots on a
layer; consumers loading it through ``--ep-shadow-profile`` must pass
``--ep-shadow-experts >= report["required_ep_shadow_experts"]`` (the profile's
maximum per-layer budget), because production rejects profiles exceeding the
elastic cap.

Remote-send accounting uses the repository's destination-peer bundle semantics:
one top-6 route row may send to several remote EP peers, and each remote peer
owns its own transport row. The planner replays an ordered expert list against
those peer groups exactly as ``scripts/deepseek41_shadow_profile.py`` and
``weights.py::plan_layer_ep_shadow_experts`` do (skip local experts, then take
the first ``k`` remote experts per rank). Per-layer benefit curves are combined
with an exact dynamic program over the slot budget, so the emitted budget vector
maximizes modeled remote-send deflection for that trace under the selected
policy.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_NUM_LAYERS = 40
DEFAULT_TOTAL_EXPERTS = 384
DEFAULT_WORLD_SIZE = 4
DEFAULT_TOTAL_SLOTS = 160
DEFAULT_MAX_LAYER_SLOTS = 8
DEFAULT_HOT_LAYERS = 12
DEFAULT_HOT_MIN_SLOTS = 6
DEFAULT_HOT_MAX_SLOTS = 8
DEFAULT_BALANCED_MAX_SLOTS = 2
SHAPE_POLICIES = ("cap-total", "expand-hot")
MAX_ELASTIC_SHADOW_EXPERTS = 16
TOP_K = 6
SUPPORTED_LAYOUTS = ("interleaved", "contiguous")
# MXFP8 dispatch (5,312 B) + BF16 combine (10,240 B) per deflected remote peer row.
WIRE_BYTES_PER_REMOTE_ROW = 15_552
DEFAULT_HIDDEN_SIZE = 5120
DEFAULT_MOE_INTERMEDIATE_SIZE = 2304


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def per_expert_shadow_bytes(
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    intermediate_size: int = DEFAULT_MOE_INTERMEDIATE_SIZE,
) -> int:
    """Conservative per-expert shadow bytes matching ``config.py``."""
    w13_fp4 = (2 * intermediate_size) * (hidden_size // 2)
    w13_scale = _align_up(2 * intermediate_size, 128) * _align_up(hidden_size // 32, 4)
    w2_fp4 = hidden_size * (intermediate_size // 2)
    w2_scale = _align_up(hidden_size, 128) * _align_up(intermediate_size // 32, 4)
    per_expert_meta = 4 * 4
    return w13_fp4 + w13_scale + w2_fp4 + w2_scale + per_expert_meta


def shadow_plan_bytes(
    layer_budgets: tuple[int, ...] | list[int],
    *,
    total_experts: int = DEFAULT_TOTAL_EXPERTS,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    intermediate_size: int = DEFAULT_MOE_INTERMEDIATE_SIZE,
) -> int:
    """Exact per-rank planning bytes for per-layer shadow budgets."""
    expert_bytes = per_expert_shadow_bytes(hidden_size, intermediate_size)
    map_bytes = int(total_experts) * 4
    return sum(
        int(budget) * expert_bytes + (map_bytes if int(budget) > 0 else 0)
        for budget in layer_budgets
    )


def _validate_geometry(num_layers: int, total_experts: int, world_size: int, layout: str) -> None:
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers <= 0:
        raise ValueError(f"num_layers must be a positive integer, got {num_layers!r}")
    if isinstance(total_experts, bool) or not isinstance(total_experts, int) or total_experts <= 0:
        raise ValueError(f"total_experts must be a positive integer, got {total_experts!r}")
    if world_size not in (2, 4, 8):
        raise ValueError(f"world_size must be one of (2, 4, 8), got {world_size!r}")
    if total_experts % world_size != 0:
        raise ValueError(
            f"total_experts ({total_experts}) must be divisible by world_size ({world_size})"
        )
    if layout not in SUPPORTED_LAYOUTS:
        raise ValueError(
            f"unsupported EP expert layout {layout!r}; expected 'interleaved' or 'contiguous'"
        )


def _owners(total_experts: int, world_size: int, layout: str) -> tuple[int, ...]:
    if layout == "interleaved":
        return tuple(expert % world_size for expert in range(total_experts))
    per_rank = total_experts // world_size
    return tuple(expert // per_rank for expert in range(total_experts))


@dataclass(frozen=True)
class LayerRouting:
    """Per-layer route counters and destination-peer groups from one trace."""

    frequencies: tuple[int, ...]
    groups: tuple[dict[int, int], ...]
    no_shadow_sends: int


@dataclass(frozen=True)
class RouteTrace:
    """Validated top-6 route trace grouped by layer, source rank, and destination peer."""

    layers: tuple[LayerRouting, ...]
    total_experts: int
    world_size: int
    layout: str

    @property
    def owners(self) -> tuple[int, ...]:
        return _owners(self.total_experts, self.world_size, self.layout)


def load_route_trace(
    path: str | Path,
    *,
    num_layers: int = DEFAULT_NUM_LAYERS,
    total_experts: int = DEFAULT_TOTAL_EXPERTS,
    world_size: int = DEFAULT_WORLD_SIZE,
    layout: str = "interleaved",
) -> RouteTrace:
    """Load a top-6 JSONL route trace with the same validation as the shadow profile builder."""
    _validate_geometry(num_layers, total_experts, world_size, layout)
    owners = _owners(total_experts, world_size, layout)
    frequencies = [[0] * total_experts for _ in range(num_layers)]
    groups: list[list[dict[int, int]]] = [
        [{} for _ in range(world_size)] for _ in range(num_layers)
    ]
    seen_layers = [False] * num_layers
    trace_path = Path(path).expanduser()
    with trace_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"line {line_number}: expected a route object")
            layer = row.get("layer")
            rank = row.get("rank")
            ids = row.get("expert_ids")
            count = row.get("count", 1)
            if not (
                type(layer) is int
                and 0 <= layer < num_layers
                and type(rank) is int
                and 0 <= rank < world_size
                and type(count) is int
                and count > 0
                and isinstance(ids, list)
                and len(ids) == TOP_K
                and all(type(expert) is int and 0 <= expert < total_experts for expert in ids)
                and len(set(ids)) == TOP_K
            ):
                raise ValueError(
                    f"line {line_number}: invalid layer, rank, count or live top-6 expert_ids"
                )
            seen_layers[layer] = True
            peers: dict[int, int] = {}
            for expert in ids:
                frequencies[layer][expert] += count
                owner = owners[expert]
                if owner != rank:
                    peers[owner] = peers.get(owner, 0) | (1 << expert)
            for mask in peers.values():
                rank_groups = groups[layer][rank]
                rank_groups[mask] = rank_groups.get(mask, 0) + count
    missing = [layer for layer, seen in enumerate(seen_layers) if not seen]
    if missing:
        raise ValueError(f"missing samples for layers {missing[:8]}")
    layer_rows = []
    for layer in range(num_layers):
        layer_groups = tuple(groups[layer])
        layer_rows.append(
            LayerRouting(
                frequencies=tuple(frequencies[layer]),
                groups=layer_groups,
                no_shadow_sends=sum(sum(rank_groups.values()) for rank_groups in layer_groups),
            )
        )
    return RouteTrace(
        layers=tuple(layer_rows),
        total_experts=total_experts,
        world_size=world_size,
        layout=layout,
    )


def frequency_order(routing: LayerRouting, total_experts: int) -> list[int]:
    """Global expert ordering by descending route count, ties by lower expert ID."""
    return sorted(range(total_experts), key=lambda expert: (-routing.frequencies[expert], expert))


def bundle_order(
    routing: LayerRouting,
    owners: tuple[int, ...],
    slots: int,
    *,
    ranked_frequency: list[int] | None = None,
) -> list[int]:
    """Greedily cover the most repeated missing remote peer bundle per slot.

    This matches ``scripts/deepseek41_shadow_profile.py::_bundle_order``; the returned
    order always continues with the remaining frequency-ranked experts so every rank
    has enough remote experts for any budget up to ``min(slots, remote experts)``.
    """
    if slots <= 0:
        return []
    total_experts = len(owners)
    frequency = ranked_frequency if ranked_frequency is not None else list(range(total_experts))
    world_size = len(routing.groups)
    remaining = [slots] * world_size
    selected = 0
    order: list[int] = []
    while any(remaining):
        gains: dict[int, int] = {}
        for free, routes in zip(remaining, routing.groups):
            if not free:
                continue
            for mask, count in routes.items():
                missing = mask & ~selected
                if missing and missing.bit_count() <= free:
                    gains[missing] = gains.get(missing, 0) + count
        if not gains:
            break
        bundle = max(gains, key=lambda mask: (gains[mask] * 60 // mask.bit_count(), -mask))
        selected |= bundle
        while bundle:
            bit = bundle & -bundle
            expert = bit.bit_length() - 1
            order.append(expert)
            for rank, free in enumerate(remaining):
                if free and owners[expert] != rank:
                    remaining[rank] -= 1
            bundle ^= bit
    chosen = set(order)
    order.extend(expert for expert in frequency if expert not in chosen)
    return order


def replay_layer_sends(
    order: list[int] | tuple[int, ...],
    routing: LayerRouting,
    owners: tuple[int, ...],
    slots: int,
) -> int:
    """Exact modeled remote peer-bundle sends for one layer at ``slots`` shadow slots."""
    if slots <= 0:
        return routing.no_shadow_sends
    if not order:
        return routing.no_shadow_sends
    sends = 0
    for rank, routes in enumerate(routing.groups):
        local = 0
        selected_remote = 0
        for expert in order:
            if owners[expert] != rank:
                local |= 1 << expert
                selected_remote += 1
                if selected_remote == slots:
                    break
        sends += sum(count for mask, count in routes.items() if mask & ~local)
    return sends


def truncate_order(
    order: list[int],
    routing: LayerRouting,
    owners: tuple[int, ...],
    slots: int,
) -> list[int]:
    """Return the shortest prefix of ``order`` that supplies ``slots`` remote experts per rank."""
    if slots <= 0:
        return []
    prefix = 0
    for rank in range(len(routing.groups)):
        local = 0
        selected_remote = 0
        for end, expert in enumerate(order, 1):
            if owners[expert] != rank:
                local |= 1 << expert
                selected_remote += 1
                if selected_remote == slots:
                    prefix = max(prefix, end)
                    break
    return order[:prefix]


def layer_benefit_curves(
    trace: RouteTrace,
    *,
    max_layer_slots: int,
) -> list[list[int]]:
    """Exact per-layer deflected remote sends for each budget 0..max_layer_slots."""
    if type(max_layer_slots) is not int or not 0 <= max_layer_slots <= MAX_ELASTIC_SHADOW_EXPERTS:
        raise ValueError(
            f"max_layer_slots must be an integer in [0, {MAX_ELASTIC_SHADOW_EXPERTS}], "
            f"got {max_layer_slots!r}"
        )
    owners = trace.owners
    remote_per_rank = sum(1 for owner in owners if owner != 0)
    if max_layer_slots > remote_per_rank:
        raise ValueError(
            f"max_layer_slots ({max_layer_slots}) exceeds remote experts per rank ({remote_per_rank})"
        )
    curves: list[list[int]] = []
    for routing in trace.layers:
        ranked_frequency = frequency_order(routing, trace.total_experts)
        # Candidate orderings: frequency order plus bundle-cover order tuned for each budget.
        # Evaluating the same candidate set at every k keeps the benefit curve monotone.
        orders = [ranked_frequency]
        for slots in range(1, max_layer_slots + 1):
            candidate = bundle_order(
                routing, owners, slots, ranked_frequency=ranked_frequency
            )
            orders.append(candidate)
        curve = [0] * (max_layer_slots + 1)
        for slots in range(1, max_layer_slots + 1):
            best_deflected = -1
            for order in orders:
                deflected = routing.no_shadow_sends - replay_layer_sends(
                    order, routing, owners, slots
                )
                if deflected > best_deflected:
                    best_deflected = deflected
            curve[slots] = best_deflected
        curves.append(curve)
    return curves


def allocate_layer_slots(
    curves: list[list[int]] | tuple[list[int], ...],
    *,
    total_slots: int,
    max_layer_slots: int,
) -> list[int]:
    """Choose per-layer budgets summing to ``total_slots`` that maximize total deflection."""
    if type(total_slots) is not int or total_slots <= 0:
        raise ValueError(f"total_slots must be a positive integer, got {total_slots!r}")
    if type(max_layer_slots) is not int or max_layer_slots <= 0:
        raise ValueError(
            f"max_layer_slots must be a positive integer, got {max_layer_slots!r}"
        )
    max_available = len(curves) * max_layer_slots
    if total_slots > max_available:
        raise ValueError(
            f"total_slots ({total_slots}) exceeds {len(curves)} layers x "
            f"{max_layer_slots} slots ({max_available})"
        )
    return _allocate_bounded_layer_slots(
        curves,
        total_slots=total_slots,
        max_layer_slots=max_layer_slots,
        lower_bounds=(0,) * len(curves),
        upper_bounds=(max_layer_slots,) * len(curves),
    )


def _allocate_bounded_layer_slots(
    curves: list[list[int]] | tuple[list[int], ...],
    *,
    total_slots: int,
    max_layer_slots: int,
    lower_bounds: tuple[int, ...] | list[int],
    upper_bounds: tuple[int, ...] | list[int],
) -> list[int]:
    """Exact DP over bounded per-layer budgets; returns budgets summing to ``total_slots``."""
    if len(lower_bounds) != len(curves) or len(upper_bounds) != len(curves):
        raise ValueError("lower_bounds and upper_bounds must match the number of curves")
    # DP state: used slots -> (total deflect, negative sum of squared layer budgets, budgets).
    # The secondary tie-break spreads equal-value leftover slots evenly within the
    # allowed bounds instead of dumping them onto one layer.
    states: dict[int, tuple[int, int, tuple[int, ...]]] = {0: (0, 0, ())}
    for layer, curve in enumerate(curves):
        if len(curve) != max_layer_slots + 1:
            raise ValueError(
                f"curve {layer} has {len(curve) - 1} slots, expected {max_layer_slots}"
            )
        low, high = int(lower_bounds[layer]), int(upper_bounds[layer])
        if not 0 <= low <= high <= max_layer_slots:
            raise ValueError(
                f"layer {layer} bounds [{low}, {high}] are invalid for "
                f"max_layer_slots={max_layer_slots}"
            )
        next_states: dict[int, tuple[int, int, tuple[int, ...]]] = {}
        for used, (value, spread_score, budgets) in states.items():
            for slots in range(low, high + 1):
                new_used = used + slots
                if new_used > total_slots:
                    break
                new_value = value + curve[slots]
                new_score = spread_score - slots * slots
                candidate = (new_value, new_score, budgets + (slots,))
                previous = next_states.get(new_used)
                if previous is None or candidate[:2] > previous[:2]:
                    next_states[new_used] = candidate
        states = next_states
    if total_slots not in states:
        raise ValueError("no feasible per-layer slot allocation for the requested total_slots")
    return list(states[total_slots][2])


def hot_layer_indices(
    trace: RouteTrace, *, hot_layers: int = DEFAULT_HOT_LAYERS
) -> list[int]:
    """Return the ``hot_layers`` layers with the largest no-shadow remote-send count."""
    if type(hot_layers) is not int or not 1 <= hot_layers <= len(trace.layers):
        raise ValueError(
            f"hot_layers must be an integer in [1, {len(trace.layers)}], got {hot_layers!r}"
        )
    return sorted(
        range(len(trace.layers)),
        key=lambda layer: (-trace.layers[layer].no_shadow_sends, layer),
    )[:hot_layers]


def positive_send_layer_indices(trace: RouteTrace) -> list[int]:
    """Return positive-remote-send layers ranked hottest first (ties by layer index).

    Zero-send layers are excluded from hot/balanced shape allocation so they can
    release their expert maps; a trace with no remote sends fails closed.
    """
    active = [
        layer
        for layer, routing in enumerate(trace.layers)
        if routing.no_shadow_sends > 0
    ]
    if not active:
        raise ValueError(
            "route trace has no remote sends; refusing to allocate shadow slots "
            "(all layers are locally routed)"
        )
    return sorted(
        active,
        key=lambda layer: (-trace.layers[layer].no_shadow_sends, layer),
    )


def _validate_shape_parameters(
    hot_layers: int,
    hot_min_slots: int,
    hot_max_slots: int,
    balanced_max_slots: int,
    shape_policy: str,
) -> None:
    if type(hot_layers) is not int or hot_layers <= 0:
        raise ValueError(f"hot_layers must be a positive integer, got {hot_layers!r}")
    if type(hot_min_slots) is not int or hot_min_slots <= 0:
        raise ValueError(f"hot_min_slots must be a positive integer, got {hot_min_slots!r}")
    if type(hot_max_slots) is not int or hot_max_slots < hot_min_slots:
        raise ValueError(
            f"hot_max_slots ({hot_max_slots}) must be an integer >= hot_min_slots "
            f"({hot_min_slots})"
        )
    if type(balanced_max_slots) is not int or balanced_max_slots < 0:
        raise ValueError(
            f"balanced_max_slots must be a non-negative integer, got {balanced_max_slots!r}"
        )
    if shape_policy not in SHAPE_POLICIES:
        raise ValueError(
            f"unsupported shape_policy {shape_policy!r}; expected one of {SHAPE_POLICIES}"
        )

def plan_layer_budgets(
    trace: RouteTrace,
    *,
    total_slots: int = DEFAULT_TOTAL_SLOTS,
    max_layer_slots: int = DEFAULT_MAX_LAYER_SLOTS,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    intermediate_size: int = DEFAULT_MOE_INTERMEDIATE_SIZE,
    shape_contract: bool = True,
    hot_layers: int = DEFAULT_HOT_LAYERS,
    hot_min_slots: int = DEFAULT_HOT_MIN_SLOTS,
    hot_max_slots: int = DEFAULT_HOT_MAX_SLOTS,
    balanced_max_slots: int = DEFAULT_BALANCED_MAX_SLOTS,
    shape_policy: str = "cap-total",
) -> dict:
    """Plan budgets, best expert orders, and exact trace accounting for one route trace.

    With ``shape_contract`` enabled and at least ``hot_layers`` traced layers, the
    hottest positive-send layers (up to ``hot_layers``) are constrained to
    ``[hot_min_slots, hot_max_slots]`` and the remaining positive-send layers to
    ``[0, min(balanced_max_slots, max_layer_slots)]``. Zero-remote-send layers
    always have upper bound 0 and budget 0 (their maps are released); traces with
    no remote sends fail closed for every policy. Policy ``cap-total`` honors a
    requested total only up to the active shape-feasible maximum (152 slots for
    40 positive layers at 12 hot [6,8] + 28 balanced [0,2], so ``--total-slots
    160`` reports ``unallocated_slots=8``; 5 active layers cap at 5*8=40). Policy
    ``expand-hot`` grows the hot set beyond ``hot_layers`` among positive-send
    layers as needed to spend the exact requested total within the per-layer
    bounds. Pass ``shape_contract=False`` for the raw unconstrained DP.
    """
    if type(total_slots) is not int or total_slots <= 0:
        raise ValueError(f"total_slots must be a positive integer, got {total_slots!r}")
    if type(max_layer_slots) is not int or not 1 <= max_layer_slots <= MAX_ELASTIC_SHADOW_EXPERTS:
        raise ValueError(
            f"max_layer_slots must be an integer in [1, {MAX_ELASTIC_SHADOW_EXPERTS}], "
            f"got {max_layer_slots!r}"
        )
    curves = layer_benefit_curves(trace, max_layer_slots=max_layer_slots)
    num_layers = len(trace.layers)
    shape_enabled = bool(shape_contract) and num_layers >= hot_layers
    shape_report: dict = {"enabled": shape_enabled}
    if shape_contract:
        # Validate malformed shape flags even when a short trace disables the
        # shape path, rather than silently ignoring caller-provided parameters.
        _validate_shape_parameters(
            hot_layers, hot_min_slots, hot_max_slots, balanced_max_slots, shape_policy
        )
    ranked_layers = positive_send_layer_indices(trace)
    positive_set = set(ranked_layers)
    zero_send_layers = [layer for layer in range(num_layers) if layer not in positive_set]
    if shape_enabled:
        hot_max_eff = min(hot_max_slots, max_layer_slots)
        balanced_max_eff = min(balanced_max_slots, max_layer_slots)
        if hot_min_slots > hot_max_eff:
            raise ValueError(
                f"shape contract requires max_layer_slots >= hot_min_slots "
                f"({max_layer_slots} < {hot_min_slots}); pass --no-shape-contract "
                "for raw fixed-total allocation"
            )
        positive_count = len(ranked_layers)
        if shape_policy == "cap-total":
            selected_hot_count = min(hot_layers, positive_count)
            selected_hot = ranked_layers[:selected_hot_count]
            balanced_positive_count = positive_count - selected_hot_count
            shape_max_total = (
                selected_hot_count * hot_max_eff
                + balanced_positive_count * balanced_max_eff
            )
            shape_min_total = selected_hot_count * hot_min_slots
            effective_total_slots = min(total_slots, shape_max_total)
            if effective_total_slots < shape_min_total:
                raise ValueError(
                    f"shape contract requires total_slots >= {shape_min_total} "
                    f"(hot_min_slots={hot_min_slots} x {selected_hot_count} hot "
                    f"positive-send layers), got {effective_total_slots}; pass "
                    "--no-shape-contract for raw fixed-total allocation"
                )
        else:  # expand-hot
            start_hot_count = min(hot_layers, positive_count)
            chosen: tuple[int, list[int], int] | None = None
            for hot_count in range(start_hot_count, positive_count + 1):
                max_total = (
                    hot_count * hot_max_eff
                    + (positive_count - hot_count) * balanced_max_eff
                )
                min_total = hot_count * hot_min_slots
                if min_total <= total_slots <= max_total:
                    chosen = (hot_count, ranked_layers[:hot_count], max_total)
                    break
            if chosen is None:
                raise ValueError(
                    f"no hot-layer expansion across {positive_count} positive-send "
                    f"layers can spend {total_slots} slots within "
                    f"hot_min={hot_min_slots}, hot_max={hot_max_eff}, "
                    f"balanced_max={balanced_max_eff} (zero-send layers are "
                    "excluded from shape slots)"
                )
            selected_hot_count, selected_hot, shape_max_total = chosen
            shape_min_total = selected_hot_count * hot_min_slots
            effective_total_slots = total_slots
        hot_set = set(selected_hot)
        lower_bounds = tuple(
            hot_min_slots if layer in hot_set else 0 for layer in range(num_layers)
        )
        upper_bounds = tuple(
            0
            if layer in zero_send_layers
            else (hot_max_eff if layer in hot_set else balanced_max_eff)
            for layer in range(num_layers)
        )
        budgets = _allocate_bounded_layer_slots(
            curves,
            total_slots=effective_total_slots,
            max_layer_slots=max_layer_slots,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
        )
        shape_report = {
            "enabled": True,
            "policy": shape_policy,
            "hot_layer_indices": selected_hot,
            "hot_layer_count": selected_hot_count,
            "hot_min_slots": hot_min_slots,
            "hot_max_slots": hot_max_eff,
            "balanced_max_slots": balanced_max_eff,
            "positive_send_layer_indices": ranked_layers,
            "positive_send_layer_count": positive_count,
            "zero_send_layer_indices": zero_send_layers,
            "zero_send_upper_bound": 0,
            "shape_min_total_slots": shape_min_total,
            "shape_max_total_slots": shape_max_total,
            "requested_total_slots": total_slots,
            "effective_total_slots": effective_total_slots,
            "unallocated_slots": total_slots - effective_total_slots,
            "shape_limited": effective_total_slots != total_slots,
        }
    else:
        if shape_contract and num_layers < hot_layers:
            shape_report = {
                "enabled": False,
                "reason": f"fewer traced layers ({num_layers}) than hot_layers ({hot_layers})",
            }
        else:
            shape_report = {"enabled": False, "reason": "disabled by caller"}
        budgets = allocate_layer_slots(
            curves, total_slots=total_slots, max_layer_slots=max_layer_slots
        )
        effective_total_slots = total_slots
    owners = trace.owners
    expert_ids: list[list[int]] = []
    per_layer = []
    total_no_shadow = total_sends = 0
    for layer, (routing, curve, slots) in enumerate(zip(trace.layers, curves, budgets)):
        ranked_frequency = frequency_order(routing, trace.total_experts)
        best_order: list[int] = ranked_frequency
        best_sends = replay_layer_sends(ranked_frequency, routing, owners, slots)
        for candidate_slots in range(1, max_layer_slots + 1):
            order = bundle_order(
                routing, owners, candidate_slots, ranked_frequency=ranked_frequency
            )
            sends = replay_layer_sends(order, routing, owners, slots)
            if sends < best_sends:
                best_order, best_sends = order, sends
        expert_ids.append(truncate_order(best_order, routing, owners, slots))
        deflected = routing.no_shadow_sends - best_sends
        total_no_shadow += routing.no_shadow_sends
        total_sends += best_sends
        per_layer.append(
            {
                "layer": layer,
                "slots": slots,
                "no_shadow_remote_sends": routing.no_shadow_sends,
                "remote_sends": best_sends,
                "remote_rows_deflected": deflected,
                "wire_bytes_saved": deflected * WIRE_BYTES_PER_REMOTE_ROW,
            }
        )
    total_deflected = total_no_shadow - total_sends
    if total_slots % len(trace.layers) == 0:
        uniform_budget = total_slots // len(trace.layers)
        uniform_bytes = shadow_plan_bytes(
            [uniform_budget] * len(trace.layers),
            total_experts=trace.total_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        )
    else:
        uniform_budget = None
        uniform_bytes = None
    planned_bytes = shadow_plan_bytes(
        budgets,
        total_experts=trace.total_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
    )
    return {
        "profile": {"expert_ids": expert_ids, "shadow_experts": list(budgets)},
        "report": {
            "requested_total_slots": total_slots,
            "total_slots": sum(budgets),
            "unallocated_slots": total_slots - sum(budgets),
            "required_ep_shadow_experts": max(budgets, default=0),
            "max_layer_slots": max_layer_slots,
            "shape_contract": shape_report,
            "active_layers": sum(1 for slots in budgets if slots > 0),
            "zero_layers": [layer for layer, slots in enumerate(budgets) if slots == 0],
            "budgets": list(budgets),
            "no_shadow_remote_sends": total_no_shadow,
            "remote_sends": total_sends,
            "remote_rows_deflected": total_deflected,
            "wire_bytes_saved": total_deflected * WIRE_BYTES_PER_REMOTE_ROW,
            "shadow_bytes_per_rank": planned_bytes,
            "uniform_slots_per_layer": uniform_budget,
            "uniform_planned_shadow_bytes_per_rank": uniform_bytes,
            "memory_delta_bytes_vs_uniform_plan": (
                None if uniform_bytes is None else planned_bytes - uniform_bytes
            ),
            "per_layer": per_layer,
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="live top-6 JSONL route trace")
    parser.add_argument(
        "--total-slots",
        type=int,
        default=DEFAULT_TOTAL_SLOTS,
        help="fixed total replicated slots across layers (default: 160 = 40 x 4)",
    )
    parser.add_argument(
        "--max-layer-slots",
        type=int,
        default=DEFAULT_MAX_LAYER_SLOTS,
        help=(
            "maximum slots on any one layer in [1, 16] (default: 8). Loading the "
            "profile through --ep-shadow-profile requires --ep-shadow-experts >= "
            "the report's required_ep_shadow_experts (the max per-layer budget)."
        ),
    )
    parser.add_argument(
        "--shape-contract",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "enforce N1 shape contract on >=12 traced layers: hottest 12 "
            "positive-send layers get hot-min..hot-max slots, other positive "
            "layers 0..balanced-max, zero-send layers forced to 0; all-local "
            "traces fail closed. Default on."
        ),
    )
    parser.add_argument("--hot-layers", type=int, default=DEFAULT_HOT_LAYERS)
    parser.add_argument("--hot-min-slots", type=int, default=DEFAULT_HOT_MIN_SLOTS)
    parser.add_argument("--hot-max-slots", type=int, default=DEFAULT_HOT_MAX_SLOTS)
    parser.add_argument("--balanced-max-slots", type=int, default=DEFAULT_BALANCED_MAX_SLOTS)
    parser.add_argument(
        "--shape-policy",
        choices=SHAPE_POLICIES,
        default="cap-total",
        help=(
            "cap-total (default): honor hottest-12 shape, spend at most requested "
            "total (152 for requested 160, reports unallocated_slots=8); "
            "expand-hot: spend exact requested total by expanding the hot set as "
            "needed within the same per-layer bounds."
        ),
    )
    parser.add_argument("--num-layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--total-experts", type=int, default=DEFAULT_TOTAL_EXPERTS)
    parser.add_argument("--world-size", type=int, choices=(2, 4, 8), default=DEFAULT_WORLD_SIZE)
    parser.add_argument(
        "--ep-expert-layout", choices=SUPPORTED_LAYOUTS, default="interleaved"
    )
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument(
        "--moe-intermediate-size", type=int, default=DEFAULT_MOE_INTERMEDIATE_SIZE
    )
    parser.add_argument("--output", type=Path, help="write profile JSON to this path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if not 1 <= args.max_layer_slots <= MAX_ELASTIC_SHADOW_EXPERTS:
            raise ValueError(
                f"--max-layer-slots must be in [1, {MAX_ELASTIC_SHADOW_EXPERTS}]"
            )
        trace = load_route_trace(
            args.trace,
            num_layers=args.num_layers,
            total_experts=args.total_experts,
            world_size=args.world_size,
            layout=args.ep_expert_layout,
        )
        plan = plan_layer_budgets(
            trace,
            total_slots=args.total_slots,
            max_layer_slots=args.max_layer_slots,
            hidden_size=args.hidden_size,
            intermediate_size=args.moe_intermediate_size,
            shape_contract=args.shape_contract,
            hot_layers=args.hot_layers,
            hot_min_slots=args.hot_min_slots,
            hot_max_slots=args.hot_max_slots,
            balanced_max_slots=args.balanced_max_slots,
            shape_policy=args.shape_policy,
        )
        if not any(plan["profile"]["shadow_experts"]):
            raise ValueError("refusing to emit an all-zero shadow_experts profile")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(plan["profile"], separators=(",", ":"))
    try:
        if args.output is None:
            print(rendered)
        else:
            args.output.write_text(rendered + "\n", encoding="utf-8")
    except OSError as exc:
        parser.error(str(exc))
    print(json.dumps(plan["report"], separators=(",", ":")), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

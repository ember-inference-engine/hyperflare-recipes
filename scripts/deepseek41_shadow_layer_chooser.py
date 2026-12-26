#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Choose heterogeneous DeepSeek V4.1 EP shadow layers from existing route counters.

The server's existing top-6 route JSONL counters are the only input.  For each
successive counter window we rank layers by the number of remote destination
rows they send (the exact no-shadow ``sends`` accounting in
``deepseek41_shadow_profile``), spend 6--8 slots on the hottest layers and 0--2
on balanced layers within the existing 160-slot per-rank cap, and emit a
``--ep-shadow-profile``-shaped JSON document with ``counts`` and
``shadow_experts``.  A new allocation replaces the active one only after a
sustained pressure-score gain over the current allocation (consecutive-window
hysteresis plus a cooldown between changes), so the chosen layers do not flip on
one noisy counter window.  Emitted ``counts`` rows always expose a positive
remote expert for every rank on every layer with a positive budget: layers whose
positive counts cover fewer than two expert owners are not eligible for slots,
and retained active budgets keep the last valid counts or fail closed when no
valid profile can be emitted.

Consuming an emitted profile requires ``--ep-shadow-experts >= max(shadow_experts)``
(default hot budget 8, profile cap 16); the per-layer budgets still spend only the
sum of ``shadow_experts`` slots (152 for the operator 12x8 + 28x2 envelope).
``--state`` accepts either a bare state object or a full previous chooser output
with nested ``state``; top-level ``changed``/``reason``/``decision`` describe the
last window, while ``any_changed``/``change_count`` summarize the whole batch.

This is an offline pure-stdlib planner/contract for the operator's
``[OPEN-B6-N2]`` target.  It does not touch runtime, P2P, collective, or frozen
head files.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from deepseek41_shadow_layer_budgets import parse_layer_budgets
from deepseek41_shadow_profile import _read_routes


SCHEMA = "deepseek41.shadow-layer-chooser.v1"
LAYERS = 40
EXPERTS = 384
MAX_ELASTIC_SHADOW_EXPERTS = 16


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class ChooserPolicy:
    """Deterministic layer-selection and refresh policy."""

    hot_layers: int = 12
    hot_slots: int = 8
    hot_min_slots: int = 6
    balanced_slots: int = 2
    slot_cap: int = 160
    max_slots_per_layer: int = MAX_ELASTIC_SHADOW_EXPERTS
    min_gain_bps: int = 500
    required_windows: int = 2
    min_windows_between_changes: int = 3

    def __post_init__(self) -> None:
        if not 1 <= self.hot_layers <= LAYERS:
            raise ValueError(f"hot_layers must be in [1, {LAYERS}]")
        if not 0 <= self.max_slots_per_layer <= MAX_ELASTIC_SHADOW_EXPERTS:
            raise ValueError(
                f"max_slots_per_layer must be in [0, {MAX_ELASTIC_SHADOW_EXPERTS}]"
            )
        if not 0 <= self.hot_min_slots <= self.hot_slots <= self.max_slots_per_layer:
            raise ValueError(
                "hot slots must satisfy 0 <= hot_min_slots <= hot_slots <= max_slots_per_layer"
            )
        if self.hot_slots <= 0:
            raise ValueError("hot_slots must be positive")
        if self.hot_slots < self.balanced_slots:
            raise ValueError("hot_slots must be at least balanced_slots")
        if not 0 <= self.balanced_slots <= self.max_slots_per_layer:
            raise ValueError("balanced_slots must be in [0, max_slots_per_layer]")
        if self.slot_cap < 0:
            raise ValueError("slot_cap must be non-negative")
        if self.min_gain_bps < 0:
            raise ValueError("min_gain_bps must be non-negative")
        if self.required_windows < 1:
            raise ValueError("required_windows must be at least 1")
        if self.min_windows_between_changes < 0:
            raise ValueError("min_windows_between_changes must be non-negative")


@dataclass(frozen=True)
class CounterWindow:
    """One counter window: per-layer expert hit counts and no-shadow row sends."""

    frequencies: tuple[tuple[int, ...], ...]
    layer_sends: tuple[int, ...]
    world_size: int = 4
    layout: str = "interleaved"


@dataclass(frozen=True)
class LayerChoice:
    budgets: tuple[int, ...]
    hot_layers: tuple[int, ...]
    active_layers: tuple[int, ...]
    slot_total: int


@dataclass
class ChooserState:
    """Mutable cross-window state for hysteresis and cooldown decisions."""

    active_budgets: tuple[int, ...] | None = None
    pending_budgets: tuple[int, ...] | None = None
    pending_windows: int = 0
    windows_since_change: int = 0
    active_hot_layers: tuple[int, ...] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "active_budgets": None if self.active_budgets is None else list(self.active_budgets),
            "pending_budgets": None if self.pending_budgets is None else list(self.pending_budgets),
            "pending_windows": self.pending_windows,
            "windows_since_change": self.windows_since_change,
            "active_hot_layers": (
                None if self.active_hot_layers is None else list(self.active_hot_layers)
            ),
        }


def _owners(world_size: int, layout: str) -> list[int]:
    if world_size not in (2, 4, 8):
        raise ValueError("world_size must be one of 2, 4, or 8")
    if layout == "interleaved":
        return [expert % world_size for expert in range(EXPERTS)]
    if layout == "contiguous":
        per_rank = EXPERTS // world_size
        return [expert // per_rank for expert in range(EXPERTS)]
    raise ValueError("ep_expert_layout must be 'interleaved' or 'contiguous'")


def parse_counter_window(
    path: str | Path,
    *,
    world_size: int = 4,
    layout: str = "interleaved",
) -> CounterWindow:
    """Read one top-6 JSONL route-counter window with the server's existing schema."""
    owners = _owners(world_size, layout)
    frequencies, groups = _read_routes(Path(path), owners, world_size)
    counts = []
    sends = []
    for layer in range(LAYERS):
        row = [0] * EXPERTS
        for expert, count in frequencies[layer].items():
            row[expert] = int(count)
        counts.append(tuple(row))
        sends.append(
            sum(
                int(count)
                for rank_routes in groups[layer]
                for count in rank_routes.values()
            )
        )
    return CounterWindow(
        frequencies=tuple(counts),
        layer_sends=tuple(sends),
        world_size=world_size,
        layout=layout,
    )


def supported_layers(
    frequencies: tuple[tuple[int, ...], ...] | list[list[int]],
    *,
    world_size: int = 4,
    layout: str = "interleaved",
) -> tuple[bool, ...]:
    """Return whether each layer's positive counts cover at least two expert owners.

    ``weights.plan_layer_ep_shadow_experts`` in counts mode rejects a positive
    budget on rank ``r`` when every positive-count expert is owned by ``r``
    (there is no positive remote expert).  A layer has a positive remote expert
    for every rank exactly when its positive entries include at least two
    distinct owners; zero-budget layers impose no such requirement.
    """
    if len(frequencies) != LAYERS:
        raise ValueError(f"frequencies length ({len(frequencies)}) != {LAYERS}")
    owners = _owners(world_size, layout)
    supported = []
    for layer, row in enumerate(frequencies):
        if len(row) != EXPERTS:
            raise ValueError(f"frequencies[{layer}] length ({len(row)}) != {EXPERTS}")
        represented: set[int] = set()
        for expert, count in enumerate(row):
            if not _is_plain_int(count) or count < 0:
                raise ValueError(
                    f"frequencies[{layer}][{expert}] ({count!r}) must be a non-negative integer"
                )
            if count > 0:
                represented.add(owners[expert])
        supported.append(len(represented) >= 2)
    return tuple(supported)


def validate_profile_counts(
    counts: tuple[tuple[int, ...], ...] | list[list[int]],
    budgets: tuple[int, ...] | list[int],
    *,
    world_size: int = 4,
    layout: str = "interleaved",
) -> None:
    """Fail closed if a counts profile cannot realize its positive budgets on every rank."""
    if len(budgets) != LAYERS:
        raise ValueError(f"budgets length ({len(budgets)}) != {LAYERS}")
    validated_budgets = []
    for layer, budget in enumerate(budgets):
        if not _is_plain_int(budget) or not 0 <= budget <= MAX_ELASTIC_SHADOW_EXPERTS:
            raise ValueError(
                f"budgets[{layer}] ({budget!r}) must be an integer in [0, {MAX_ELASTIC_SHADOW_EXPERTS}]"
            )
        validated_budgets.append(budget)
    if not any(validated_budgets):
        raise ValueError("shadow_experts must enable at least one shadow slot")
    supported = supported_layers(counts, world_size=world_size, layout=layout)
    unsupported = [
        layer
        for layer, budget in enumerate(validated_budgets)
        if budget > 0 and not supported[layer]
    ]
    if unsupported:
        layer = unsupported[0]
        raise ValueError(
            f"shadow profile layer {layer} has budget {validated_budgets[layer]} but its "
            "positive counts cover fewer than two expert owners; at least one rank has "
            "no positive remote expert"
        )


def choose_layer_budgets(
    layer_sends: tuple[int, ...] | list[int],
    policy: ChooserPolicy = ChooserPolicy(),
) -> LayerChoice:
    """Pick the hottest layers and deterministic budgets under ``policy.slot_cap``.

    Layers are ranked by ``(-remote_sends, layer)``; only layers with observed
    remote sends receive slots.  Hot layers try ``hot_slots`` and the remaining
    remote layers try ``balanced_slots``.  If the cap is exceeded, balanced
    slots are reduced first (coldest remote layer first), then hot slots down to
    ``hot_min_slots`` (coldest hot layer first).  Bounds are validated before
    allocation, and a cap that cannot be met fails closed.
    """
    if len(layer_sends) != LAYERS:
        raise ValueError(f"layer_sends length ({len(layer_sends)}) != {LAYERS}")
    sends = tuple(layer_sends)
    for layer, value in enumerate(sends):
        if not _is_plain_int(value) or value < 0:
            raise ValueError(
                f"layer_sends[{layer}] ({value!r}) must be a non-negative integer"
            )
    ranked = sorted(
        (layer for layer in range(LAYERS) if sends[layer] > 0),
        key=lambda layer: (-sends[layer], layer),
    )
    hot_ranked = ranked[:policy.hot_layers]
    hot = tuple(sorted(hot_ranked))
    balanced = ranked[policy.hot_layers:]
    budgets = [0] * LAYERS
    for layer in hot:
        budgets[layer] = policy.hot_slots
    for layer in balanced:
        budgets[layer] = policy.balanced_slots

    cap = policy.slot_cap
    if sum(budgets) > cap:
        # Shed balanced slots first, coldest remote layers first.
        for layer in reversed(balanced):
            if sum(budgets) <= cap:
                break
            shed = min(budgets[layer], sum(budgets) - cap)
            budgets[layer] -= shed
    if sum(budgets) > cap:
        # Then shed hot layers down to their promised floor, coldest first.
        for layer in reversed(hot_ranked):
            if sum(budgets) <= cap:
                break
            floor = policy.hot_min_slots
            while budgets[layer] > floor and sum(budgets) > cap:
                budgets[layer] -= 1
    if sum(budgets) > cap:
        raise ValueError(
            f"shadow policy needs more than slot_cap ({cap}) for {len(hot)} hot layers"
        )
    active = tuple(layer for layer in range(LAYERS) if budgets[layer] > 0)
    return LayerChoice(
        budgets=tuple(budgets),
        hot_layers=hot,
        active_layers=active,
        slot_total=sum(budgets),
    )


def allocation_score(
    layer_sends: tuple[int, ...] | list[int], budgets: tuple[int, ...] | list[int]
) -> int:
    """Dot-product pressure score used to compare two allocations on one window."""
    if len(layer_sends) != LAYERS or len(budgets) != LAYERS:
        raise ValueError(f"layer_sends and budgets must both have length {LAYERS}")
    score = 0
    for layer, (sends, slots) in enumerate(zip(layer_sends, budgets)):
        if not _is_plain_int(sends) or sends < 0:
            raise ValueError(f"layer_sends[{layer}] must be a non-negative integer")
        if not _is_plain_int(slots) or slots < 0:
            raise ValueError(f"budgets[{layer}] must be a non-negative integer")
        score += sends * slots
    return score


def _validate_budget_vector(value: object, *, name: str, allow_none: bool) -> tuple[int, ...] | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be a list of {LAYERS} budgets")
    if not isinstance(value, (list, tuple)) or len(value) != LAYERS:
        raise ValueError(f"{name} must be a list of length {LAYERS}")
    budgets = []
    for layer, item in enumerate(value):
        if not _is_plain_int(item) or not 0 <= item <= MAX_ELASTIC_SHADOW_EXPERTS:
            raise ValueError(
                f"{name}[{layer}] must be an integer in [0, {MAX_ELASTIC_SHADOW_EXPERTS}]"
            )
        budgets.append(item)
    if not any(budgets):
        raise ValueError(f"{name} must enable at least one shadow slot")
    return tuple(budgets)


def _validate_hot_layers(value: object) -> tuple[int, ...] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError("active_hot_layers must be null or a list of layer indices")
    layers = []
    for item in value:
        if not _is_plain_int(item) or not 0 <= item < LAYERS:
            raise ValueError("active_hot_layers indices must be integers in [0, 39]")
        layers.append(item)
    if len(set(layers)) != len(layers) or layers != sorted(layers):
        raise ValueError("active_hot_layers must contain unique sorted layer indices")
    return tuple(layers)


def state_from_dict(payload: object) -> ChooserState:
    if not isinstance(payload, dict):
        raise ValueError("state must be a JSON object")
    required = ("active_budgets", "pending_budgets", "pending_windows", "windows_since_change")
    state_keys = frozenset((*required, "active_hot_layers"))
    result_keys = frozenset((
        "schema", "changed", "any_changed", "change_count", "reason", "shadow_experts",
        "hot_layers", "active_layers", "slot_total", "slot_cap", "counts",
        "counts_window_index", "state", "decision", "history", "world_size",
        "expert_layout",
    ))
    if "state" in payload:
        if any(key in payload for key in state_keys):
            raise ValueError("state payload mixes nested state with top-level state fields")
        unknown = sorted(set(payload) - result_keys)
        if unknown:
            raise ValueError(f"state result payload has unknown keys: {', '.join(unknown)}")
        payload = payload["state"]
        if not isinstance(payload, dict):
            raise ValueError("state must be a JSON object")
    else:
        unknown = sorted(set(payload) - state_keys)
        if unknown:
            raise ValueError(f"state payload has unknown keys: {', '.join(unknown)}")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"state is missing required keys: {', '.join(missing)}")
    active = _validate_budget_vector(
        payload.get("active_budgets"), name="active_budgets", allow_none=True
    )
    pending = _validate_budget_vector(
        payload.get("pending_budgets"), name="pending_budgets", allow_none=True
    )
    pending_windows = payload.get("pending_windows", 0)
    windows_since_change = payload.get("windows_since_change", 0)
    if not _is_plain_int(pending_windows) or pending_windows < 0:
        raise ValueError("pending_windows must be a non-negative integer")
    if not _is_plain_int(windows_since_change) or windows_since_change < 0:
        raise ValueError("windows_since_change must be a non-negative integer")
    if pending is None and pending_windows != 0:
        raise ValueError("pending_windows must be 0 when pending_budgets is null")
    active_hot_layers = _validate_hot_layers(payload.get("active_hot_layers"))
    if active_hot_layers is not None:
        if active is None:
            raise ValueError("active_hot_layers requires active_budgets")
        if any(active[layer] <= 0 for layer in active_hot_layers):
            raise ValueError("active_hot_layers must reference positive active budgets")
    return ChooserState(
        active_budgets=active,
        pending_budgets=pending,
        pending_windows=pending_windows,
        windows_since_change=windows_since_change,
        active_hot_layers=active_hot_layers,
    )


def decide_window(
    state: ChooserState,
    window: CounterWindow,
    policy: ChooserPolicy = ChooserPolicy(),
) -> tuple[ChooserState, dict[str, object], LayerChoice]:
    """Advance the chooser state by one counter window and return the decision."""
    if len(window.layer_sends) != LAYERS or len(window.frequencies) != LAYERS:
        raise ValueError("counter window must contain 40 layers")
    supported = supported_layers(
        window.frequencies,
        world_size=window.world_size,
        layout=window.layout,
    )
    effective_sends = tuple(
        send if supported[layer] else 0
        for layer, send in enumerate(window.layer_sends)
    )
    choice = choose_layer_budgets(effective_sends, policy)
    candidate = choice.budgets
    active = state.active_budgets
    active_score = 0 if active is None else allocation_score(window.layer_sends, active)
    candidate_score = allocation_score(window.layer_sends, candidate)
    decision: dict[str, object] = {
        "changed": False,
        "reason": "",
        "hot_layers": list(choice.hot_layers),
        "active_layers": list(choice.active_layers),
        "candidate_budgets": list(candidate),
        "candidate_slot_total": choice.slot_total,
        "active_score": active_score,
        "candidate_score": candidate_score,
        "gain_bps": 0,
        "pending_windows": 0,
        "pending_required": policy.required_windows,
        "windows_since_change": state.windows_since_change,
        "unsupported_layers": [layer for layer, ok in enumerate(supported) if not ok],
    }

    if active is None:
        if choice.slot_total <= 0:
            raise ValueError(
                "counter window has no rank-covered remote traffic; cannot choose shadow layers"
            )
        new_state = ChooserState(
            active_budgets=candidate,
            pending_budgets=None,
            pending_windows=0,
            windows_since_change=0,
            active_hot_layers=choice.hot_layers,
        )
        decision.update(changed=True, reason="initial")
        return new_state, decision, choice

    if choice.slot_total <= 0:
        new_state = ChooserState(
            active_budgets=active,
            pending_budgets=None,
            pending_windows=0,
            windows_since_change=state.windows_since_change + 1,
            active_hot_layers=state.active_hot_layers,
        )
        decision.update(
            reason="no_remote_traffic",
            candidate_score=0,
            windows_since_change=new_state.windows_since_change,
        )
        return new_state, decision, choice

    if candidate == active:
        new_state = ChooserState(
            active_budgets=active,
            pending_budgets=None,
            pending_windows=0,
            windows_since_change=state.windows_since_change + 1,
            active_hot_layers=state.active_hot_layers,
        )
        decision.update(reason="stable", windows_since_change=new_state.windows_since_change)
        return new_state, decision, choice

    if active_score <= 0:
        gain_bps = 10_000 if candidate_score > 0 else 0
    else:
        gain_bps = (candidate_score - active_score) * 10_000 // active_score
    decision["gain_bps"] = gain_bps
    if gain_bps < policy.min_gain_bps:
        new_state = ChooserState(
            active_budgets=active,
            pending_budgets=None,
            pending_windows=0,
            windows_since_change=state.windows_since_change + 1,
            active_hot_layers=state.active_hot_layers,
        )
        decision.update(
            reason="below_gain_threshold" if gain_bps > 0 else "no_gain",
            windows_since_change=new_state.windows_since_change,
        )
        return new_state, decision, choice

    pending_windows = (
        state.pending_windows + 1
        if state.pending_budgets == candidate
        else 1
    )
    cooldown_ready = (
        state.windows_since_change + 1 >= policy.min_windows_between_changes
    )
    if pending_windows >= policy.required_windows and cooldown_ready:
        new_state = ChooserState(
            active_budgets=candidate,
            pending_budgets=None,
            pending_windows=0,
            windows_since_change=0,
            active_hot_layers=choice.hot_layers,
        )
        decision.update(
            changed=True,
            reason="accepted_shift",
            pending_windows=pending_windows,
            windows_since_change=0,
        )
        return new_state, decision, choice

    new_state = ChooserState(
        active_budgets=active,
        pending_budgets=candidate,
        pending_windows=pending_windows,
        windows_since_change=state.windows_since_change + 1,
        active_hot_layers=state.active_hot_layers,
    )
    decision.update(
        reason=(
            "pending_confirmation"
            if pending_windows < policy.required_windows
            else "cooldown"
        ),
        pending_windows=pending_windows,
        windows_since_change=new_state.windows_since_change,
    )
    return new_state, decision, choice


def run_chooser(
    windows: list[CounterWindow] | tuple[CounterWindow, ...],
    policy: ChooserPolicy = ChooserPolicy(),
    *,
    initial_state: ChooserState | None = None,
) -> dict[str, object]:
    """Process successive counter windows and return the final profile and transitions."""
    if not windows:
        raise ValueError("at least one counter window is required")
    state = ChooserState() if initial_state is None else initial_state
    history: list[dict[str, object]] = []
    emitted_counts: tuple[tuple[int, ...], ...] | None = None
    emitted_budgets: tuple[int, ...] | None = None
    emitted_topology: tuple[int, str] | None = None
    emitted_window_index: int | None = None
    for index, window in enumerate(windows):
        state, decision, _choice = decide_window(state, window, policy)
        decision["window_index"] = index
        history.append(decision)
        active = state.active_budgets
        assert active is not None
        window_supported = supported_layers(
            window.frequencies,
            world_size=window.world_size,
            layout=window.layout,
        )
        realizable = all(
            budget == 0 or window_supported[layer]
            for layer, budget in enumerate(active)
        )
        if realizable:
            emitted_counts = window.frequencies
            emitted_budgets = tuple(active)
            emitted_topology = (window.world_size, window.layout)
            emitted_window_index = index
        elif emitted_counts is None or emitted_budgets != tuple(active):
            unsupported = [
                layer
                for layer, budget in enumerate(active)
                if budget > 0 and not window_supported[layer]
            ]
            raise ValueError(
                "active shadow budgets cannot be realized by positive remote counts for every "
                f"rank on layers {unsupported[:8]}; provide a rank-covered counter window or "
                "prior valid counts"
            )
    assert state.active_budgets is not None
    assert emitted_counts is not None and emitted_topology is not None
    validate_profile_counts(
        emitted_counts,
        state.active_budgets,
        world_size=emitted_topology[0],
        layout=emitted_topology[1],
    )
    active_layers = [
        layer for layer, budget in enumerate(state.active_budgets) if budget > 0
    ]
    active_hot_layers = state.active_hot_layers
    if active_hot_layers is None:
        active_hot_layers = tuple(
            layer
            for layer, budget in enumerate(state.active_budgets)
            if budget > 0 and budget >= policy.hot_min_slots
        )
    hot_layers = list(active_hot_layers)
    return {
        "schema": SCHEMA,
        "changed": bool(history[-1]["changed"]),
        "any_changed": any(bool(item["changed"]) for item in history),
        "change_count": sum(1 for item in history if item["changed"]),
        "reason": str(history[-1]["reason"]),
        "shadow_experts": list(state.active_budgets),
        "hot_layers": hot_layers,
        "active_layers": active_layers,
        "slot_total": sum(state.active_budgets),
        "slot_cap": policy.slot_cap,
        "counts": [list(row) for row in emitted_counts],
        "counts_window_index": emitted_window_index,
        "state": state.to_dict(),
        "decision": history[-1],
        "history": history,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "counters",
        nargs="+",
        type=Path,
        help="successive top-6 JSONL route-counter windows (oldest first)",
    )
    parser.add_argument("--world-size", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument(
        "--ep-expert-layout",
        choices=("contiguous", "interleaved"),
        default="interleaved",
    )
    parser.add_argument(
        "--active-profile",
        type=Path,
        help="optional active --ep-shadow-profile JSON with shadow_experts",
    )
    parser.add_argument(
        "--state",
        type=Path,
        help="optional bare state JSON or full previous chooser output JSON",
    )
    parser.add_argument("--output", type=Path, help="write the selected profile/decision JSON here")
    parser.add_argument("--pretty", action="store_true", help="indent output JSON for inspection")
    for name, default in (
        ("hot_layers", 12),
        ("hot_slots", 8),
        ("hot_min_slots", 6),
        ("balanced_slots", 2),
        ("slot_cap", 160),
        ("max_slots_per_layer", MAX_ELASTIC_SHADOW_EXPERTS),
        ("min_gain_bps", 500),
        ("required_windows", 2),
        ("min_windows_between_changes", 3),
    ):
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=default)
    args = parser.parse_args(argv)

    if args.active_profile is not None and args.state is not None:
        parser.error("--active-profile and --state are mutually exclusive")
    try:
        policy = ChooserPolicy(
            hot_layers=args.hot_layers,
            hot_slots=args.hot_slots,
            hot_min_slots=args.hot_min_slots,
            balanced_slots=args.balanced_slots,
            slot_cap=args.slot_cap,
            max_slots_per_layer=args.max_slots_per_layer,
            min_gain_bps=args.min_gain_bps,
            required_windows=args.required_windows,
            min_windows_between_changes=args.min_windows_between_changes,
        )
        initial_state = None
        if args.active_profile is not None:
            budgets = parse_layer_budgets(
                str(args.active_profile),
                max_shadow_experts=MAX_ELASTIC_SHADOW_EXPERTS,
            )
            initial_state = ChooserState(active_budgets=budgets)
        elif args.state is not None:
            payload = json.loads(args.state.read_text(encoding="utf-8"))
            initial_state = state_from_dict(payload)
        windows = [
            parse_counter_window(
                path,
                world_size=args.world_size,
                layout=args.ep_expert_layout,
            )
            for path in args.counters
        ]
        result = run_chooser(windows, policy, initial_state=initial_state)
        result["world_size"] = args.world_size
        result["expert_layout"] = args.ep_expert_layout
        rendered = json.dumps(
            result,
            sort_keys=True,
            indent=2 if args.pretty else None,
            separators=None if args.pretty else (",", ":"),
        )
        if args.output is None:
            sys.stdout.write(rendered + "\n")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

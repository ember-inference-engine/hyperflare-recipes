#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare two DeepSeek V4.1 ``--ep-shadow-profile`` files offline.

The comparator validates both profile JSON files with the same routing schema accepted by
``weights.py::load_ep_shadow_profile`` (``counts`` / ``expert_ids`` / ``layers`` or bare
layer list/dict) and the same optional per-layer ``shadow_experts`` schema accepted by
``config.py::_parse_ep_shadow_layer_budgets`` (layer list or layer-keyed JSON object with
exact 0..num_layers-1 coverage, non-negative integer values capped at 16 and at least one
nonzero slot; scalar ``shadow_experts`` and budget-only profiles are rejected like the
production loader). Profiles without ``shadow_experts`` take a uniform slot count in
``[1, 64]`` matching ``MAX_EP_SHADOW_EXPERTS``. It reports:

* per-layer slot-budget deltas and conservative per-rank shadow weight bytes using the
  geometry of ``config.py::dp_ep_shadow_experts_bytes``;
* optionally, with ``--trace``, the exact remote-send replay of both profiles on one live
  top-6 route trace, including deflected rows and lossless wire bytes saved
  (``15,552 B`` per deflected remote row, matching ``scripts/deepseek41_shadow_profile.py``).

Per-rank active remote experts follow ``weights.py::plan_layer_ep_shadow_experts``:
counts profiles rank only positive remote counts (ties by lower global expert ID), while
``expert_ids`` profiles skip local experts before truncating at the layer slot budget.
This is a pure-stdlib offline validator; it does not execute a model or alter runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

DEFAULT_NUM_LAYERS = 40
DEFAULT_TOTAL_EXPERTS = 384
DEFAULT_WORLD_SIZE = 4
DEFAULT_HIDDEN_SIZE = 5120
DEFAULT_MOE_INTERMEDIATE_SIZE = 2304
# production constants from config.py: MAX_EP_SHADOW_EXPERTS (uniform CLI fallback) and
# MAX_ELASTIC_EP_SHADOW_EXPERTS (per-layer budgets declared in a profile).
MAX_EP_SHADOW_EXPERTS = 64
MAX_ELASTIC_EP_SHADOW_EXPERTS = 16
TOP_K = 6
# MXFP8 dispatch (5,312 B) + BF16 combine (10,240 B) per eliminated remote row.
WIRE_BYTES_PER_REMOTE_ROW = 15_552
SUPPORTED_LAYOUTS = ("interleaved", "contiguous")


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def per_expert_shadow_bytes(
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    intermediate_size: int = DEFAULT_MOE_INTERMEDIATE_SIZE,
) -> int:
    """Conservative per-expert shadow bytes matching ``dp_ep_shadow_experts_bytes``."""
    w13_fp4 = (2 * intermediate_size) * (hidden_size // 2)
    w13_scale = _align_up(2 * intermediate_size, 128) * _align_up(hidden_size // 32, 4)
    w2_fp4 = hidden_size * (intermediate_size // 2)
    w2_scale = _align_up(hidden_size, 128) * _align_up(intermediate_size // 32, 4)
    per_expert_meta = 4 * 4
    return w13_fp4 + w13_scale + w2_fp4 + w2_scale + per_expert_meta


def shadow_plan_bytes(
    layer_budgets: list[int] | tuple[int, ...],
    *,
    total_experts: int = DEFAULT_TOTAL_EXPERTS,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    intermediate_size: int = DEFAULT_MOE_INTERMEDIATE_SIZE,
) -> int:
    """Per-rank resident shadow bytes for per-layer slot budgets (0 slots -> no map)."""
    expert_bytes = per_expert_shadow_bytes(hidden_size, intermediate_size)
    map_bytes = int(total_experts) * 4
    return sum(
        int(budget) * expert_bytes + (map_bytes if int(budget) > 0 else 0)
        for budget in layer_budgets
    )


def _parse_shadow_experts(
    raw: object,
    *,
    layers: int,
    max_slots: int,
    label: str = "shadow_experts",
) -> tuple[int, ...]:
    """Parse ``shadow_experts`` exactly like ``config.py::_parse_ep_shadow_layer_budgets``."""
    if isinstance(raw, list):
        if len(raw) != layers:
            raise ValueError(
                f"{label} layer list length ({len(raw)}) != num_layers ({layers})"
            )
        raw_layers = {index: value for index, value in enumerate(raw)}
    elif isinstance(raw, dict):
        raw_layers: dict[int, object] = {}
        for raw_key, item in raw.items():
            try:
                layer_index = int(raw_key)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{label} contains non-integer layer key {raw_key!r}") from exc
            if layer_index in raw_layers:
                raise ValueError(f"{label} contains duplicate layer key {layer_index}")
            raw_layers[layer_index] = item
        expected = set(range(layers))
        if set(raw_layers) != expected:
            missing = sorted(expected - set(raw_layers))
            extra = sorted(set(raw_layers) - expected)
            raise ValueError(
                f"{label} must cover layers 0..{layers - 1} exactly "
                f"(missing={missing[:8]}, extra={extra[:8]})"
            )
    else:
        raise ValueError(f"{label} must map layers via a list or JSON object")
    budgets: list[int] = []
    for layer_index in range(layers):
        value = raw_layers[layer_index]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                f"{label}[{layer_index}] {value!r} must be a non-negative integer"
            )
        if value > max_slots:
            raise ValueError(
                f"{label}[{layer_index}] ({value}) exceeds elastic limit ({max_slots})"
            )
        budgets.append(value)
    if not any(budgets):
        raise ValueError(f"{label} must enable at least one shadow slot")
    return tuple(budgets)

def load_profile(
    path: str | Path,
    *,
    layers: int = DEFAULT_NUM_LAYERS,
    experts: int = DEFAULT_TOTAL_EXPERTS,
    max_slots: int = MAX_ELASTIC_EP_SHADOW_EXPERTS,
) -> dict:
    """Read and validate one ``--ep-shadow-profile`` JSON file.

    Routing data follows ``weights.py::load_ep_shadow_profile``; optional top-level
    ``shadow_experts`` follows ``config.py::_parse_ep_shadow_layer_budgets`` with
    ``max_slots`` acting as the configured ``--ep-shadow-experts`` elastic cap.
    """
    profile_path = Path(path).expanduser()
    raw_bytes = profile_path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid --ep-shadow-profile JSON at {profile_path}: {exc}") from exc
    budgets = None
    if isinstance(payload, list):
        mode = "counts"
        layer_source: object = payload
    elif isinstance(payload, dict):
        if "shadow_experts" in payload:
            if isinstance(max_slots, bool) or not isinstance(max_slots, int) or max_slots <= 0:
                raise ValueError(f"max_slots must be a positive integer, got {max_slots!r}")
            if max_slots > MAX_ELASTIC_EP_SHADOW_EXPERTS:
                raise ValueError(
                    f"max_slots ({max_slots}) exceeds elastic maximum "
                    f"({MAX_ELASTIC_EP_SHADOW_EXPERTS}) when profile defines shadow_experts"
                )
            budgets = _parse_shadow_experts(
                payload["shadow_experts"],
                layers=layers,
                max_slots=min(max_slots, MAX_ELASTIC_EP_SHADOW_EXPERTS),
            )
        schema_keys = [key for key in ("counts", "expert_ids", "layers") if key in payload]
        if len(schema_keys) > 1:
            raise ValueError(
                f"--ep-shadow-profile at {profile_path} must specify at most one of "
                "'counts', 'expert_ids', or 'layers'"
            )
        if schema_keys:
            key = schema_keys[0]
            mode = "expert_ids" if key == "expert_ids" else "counts"
            layer_source = payload[key]
        else:
            # Mirror weights.load_ep_shadow_profile: a dict without a schema key is a
            # bare layer-keyed counts map, so a profile containing only shadow_experts
            # (or shadow_experts beside bare numeric keys) fails on its non-integer key.
            mode = "counts"
            layer_source = payload
    else:
        raise ValueError(
            f"--ep-shadow-profile at {profile_path} must map layers via a list or JSON object"
        )
    if isinstance(layer_source, list):
        if len(layer_source) != layers:
            raise ValueError(
                f"--ep-shadow-profile layer list length ({len(layer_source)}) != "
                f"num_layers ({layers})"
            )
        raw_layers = {index: item for index, item in enumerate(layer_source)}
    elif isinstance(layer_source, dict):
        raw_layers = {}
        for raw_key, item in layer_source.items():
            try:
                layer_index = int(raw_key)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"--ep-shadow-profile contains non-integer layer key {raw_key!r}"
                ) from exc
            if layer_index in raw_layers:
                raise ValueError(
                    f"--ep-shadow-profile contains duplicate layer key {layer_index}"
                )
            raw_layers[layer_index] = item
        if set(raw_layers) != set(range(layers)):
            missing = sorted(set(range(layers)) - set(raw_layers))
            extra = sorted(set(raw_layers) - set(range(layers)))
            raise ValueError(
                f"--ep-shadow-profile must cover layers 0..{layers - 1} exactly "
                f"(missing={missing[:8]}, extra={extra[:8]})"
            )
    else:
        raise ValueError(
            f"--ep-shadow-profile at {profile_path} must map layers via a list or JSON object"
        )

    entries = []
    for layer_index in range(layers):
        entry = raw_layers[layer_index]
        if not isinstance(entry, list):
            raise ValueError(f"--ep-shadow-profile layer {layer_index} must be a list")
        if mode == "counts":
            if len(entry) != experts:
                raise ValueError(
                    f"--ep-shadow-profile layer {layer_index} counts length ({len(entry)}) != "
                    f"total_experts ({experts})"
                )
            counts = []
            for value in entry:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(
                        f"--ep-shadow-profile layer {layer_index} count {value!r} must be a "
                        "finite non-negative number"
                    )
                counts.append(float(value))
            entries.append(tuple(counts))
        else:
            ids = []
            seen = set()
            for value in entry:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not 0 <= value < experts
                ):
                    raise ValueError(
                        f"--ep-shadow-profile layer {layer_index} expert ID {value!r} out of "
                        f"range [0, {experts})"
                    )
                if value in seen:
                    raise ValueError(
                        f"--ep-shadow-profile layer {layer_index} contains duplicate expert ID {value}"
                    )
                seen.add(value)
                ids.append(value)
            entries.append(tuple(ids))
    return {
        "path": str(profile_path),
        "digest": digest,
        "mode": mode,
        "entries": tuple(entries),
        "budgets": budgets,
    }

def resolve_budgets(profile: dict, slots: int | None = None) -> tuple[int, ...]:
    """Return effective per-layer slot budgets, applying a uniform ``--ep-shadow-experts``."""
    if slots is not None:
        if (
            isinstance(slots, bool)
            or not isinstance(slots, int)
            or not 1 <= slots <= MAX_EP_SHADOW_EXPERTS
        ):
            raise ValueError(
                f"uniform slots ({slots!r}) must be an integer in [1, {MAX_EP_SHADOW_EXPERTS}]"
            )
    if profile["budgets"] is not None:
        if slots is not None:
            raise ValueError(
                "profile already declares shadow_experts; do not also supply a uniform slot count"
            )
        return tuple(profile["budgets"])
    if slots is None:
        raise ValueError(
            "profile has no shadow_experts; supply a uniform slot count for each profile"
        )
    return (slots,) * len(profile["entries"])

def _validate_world(world_size: int, experts: int, layout: str) -> None:
    if world_size not in (2, 4, 8):
        raise ValueError(f"world_size must be one of (2, 4, 8), got {world_size!r}")
    if isinstance(experts, bool) or not isinstance(experts, int) or experts <= 0:
        raise ValueError(f"total_experts must be a positive integer, got {experts!r}")
    if experts % world_size != 0:
        raise ValueError(
            f"total_experts ({experts}) must be divisible by world_size ({world_size})"
        )
    if layout not in SUPPORTED_LAYOUTS:
        raise ValueError(
            f"unsupported EP expert layout {layout!r}; expected 'interleaved' or 'contiguous'"
        )


def _owner(expert: int, *, world_size: int, layout: str, experts: int) -> int:
    if layout == "interleaved":
        return expert % world_size
    return expert // (experts // world_size)


def active_remote_masks(
    profile: dict,
    budgets: tuple[int, ...],
    *,
    world_size: int,
    experts: int = DEFAULT_TOTAL_EXPERTS,
    layout: str = "interleaved",
) -> tuple[tuple[int, ...], ...]:
    """Per-layer, per-rank bitmasks of active remote shadow experts."""
    _validate_world(world_size, experts, layout)
    if profile["entries"] is None:
        raise ValueError("profile has no deterministic routing selection to replay")
    masks = []
    for layer, (entry, budget) in enumerate(zip(profile["entries"], budgets, strict=True)):
        layer_masks = []
        for rank in range(world_size):
            if budget == 0:
                layer_masks.append(0)
                continue
            chosen = []
            seen = set()
            if profile["mode"] == "counts":
                remote = [
                    (count, expert)
                    for expert, count in enumerate(entry)
                    if count > 0.0
                    and _owner(expert, world_size=world_size, layout=layout, experts=experts) != rank
                ]
                remote.sort(key=lambda item: (-item[0], item[1]))
                chosen = [expert for _, expert in remote[:budget]]
            else:
                for expert in entry:
                    if _owner(expert, world_size=world_size, layout=layout, experts=experts) == rank:
                        continue
                    if expert in seen:
                        continue
                    seen.add(expert)
                    chosen.append(expert)
                    if len(chosen) == budget:
                        break
            if not chosen:
                raise ValueError(
                    f"profile layer {layer} selects zero active remote experts for rank {rank}"
                )
            mask = 0
            for expert in chosen:
                mask |= 1 << expert
            layer_masks.append(mask)
        masks.append(tuple(layer_masks))
    return tuple(masks)


def read_trace(
    path: str | Path,
    *,
    layers: int = DEFAULT_NUM_LAYERS,
    experts: int = DEFAULT_TOTAL_EXPERTS,
    world_size: int = DEFAULT_WORLD_SIZE,
    layout: str = "interleaved",
) -> tuple[list[list[tuple[int, int, int]]], list[int]]:
    """Read a top-6 JSONL route trace into per-layer ``(rank, peer_mask, count)`` rows.

    Each row records one peer-owner bundle: when a single token selects remote experts
    owned by two peers, it contributes one counted send opportunity per peer, matching
    ``scripts/deepseek41_shadow_profile.py`` and the per-peer EP wire cost.
    """
    _validate_world(world_size, experts, layout)
    rows: list[list[tuple[int, int, int]]] = [[] for _ in range(layers)]
    seen_layers = [False] * layers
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
                and 0 <= layer < layers
                and type(rank) is int
                and 0 <= rank < world_size
                and type(count) is int
                and count > 0
                and isinstance(ids, list)
                and len(ids) == TOP_K
                and all(type(expert) is int and 0 <= expert < experts for expert in ids)
                and len(set(ids)) == TOP_K
            ):
                raise ValueError(
                    f"line {line_number}: invalid layer, rank, count or live top-6 expert_ids"
                )
            seen_layers[layer] = True
            peer_masks: dict[int, int] = {}
            for expert in ids:
                owner = _owner(expert, world_size=world_size, layout=layout, experts=experts)
                if owner != rank:
                    peer_masks[owner] = peer_masks.get(owner, 0) | (1 << expert)
            for peer_mask in peer_masks.values():
                rows[layer].append((rank, peer_mask, count))
    missing = [layer for layer, seen in enumerate(seen_layers) if not seen]
    if missing:
        raise ValueError(f"missing samples for layers {missing[:8]}")
    no_shadow = [sum(count for _, _, count in layer_rows) for layer_rows in rows]
    return rows, no_shadow


def replay_profile(
    profile: dict,
    budgets: tuple[int, ...],
    trace: tuple[list[list[tuple[int, int, int]]], list[int]],
    *,
    world_size: int,
    experts: int = DEFAULT_TOTAL_EXPERTS,
    layout: str = "interleaved",
) -> dict:
    """Replay one profile on a parsed trace and report per-layer remote-send accounting."""
    masks = active_remote_masks(
        profile, budgets, world_size=world_size, experts=experts, layout=layout
    )
    rows, no_shadow = trace
    per_layer = []
    total_no_shadow = total_sends = 0
    for layer, layer_rows in enumerate(rows):
        layer_sends = 0
        layer_masks = masks[layer]
        for rank, peer_mask, count in layer_rows:
            if peer_mask & ~layer_masks[rank]:
                layer_sends += count
        baseline = no_shadow[layer]
        deflected = baseline - layer_sends
        total_no_shadow += baseline
        total_sends += layer_sends
        per_layer.append({
            "layer": layer,
            "no_shadow_remote_sends": baseline,
            "remote_sends": layer_sends,
            "remote_rows_deflected": deflected,
            "wire_bytes_saved": deflected * WIRE_BYTES_PER_REMOTE_ROW,
        })
    total_deflected = total_no_shadow - total_sends
    return {
        "no_shadow_remote_sends": total_no_shadow,
        "remote_sends": total_sends,
        "remote_rows_deflected": total_deflected,
        "wire_bytes_saved": total_deflected * WIRE_BYTES_PER_REMOTE_ROW,
        "per_layer": per_layer,
    }


def compare_profiles(
    profile_a: dict,
    profile_b: dict,
    *,
    slots_a: int | None = None,
    slots_b: int | None = None,
    layers: int = DEFAULT_NUM_LAYERS,
    experts: int = DEFAULT_TOTAL_EXPERTS,
    world_size: int = DEFAULT_WORLD_SIZE,
    layout: str = "interleaved",
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    intermediate_size: int = DEFAULT_MOE_INTERMEDIATE_SIZE,
    trace=None,
) -> dict:
    """Compare two loaded profiles statically and optionally on a parsed route trace."""
    _validate_world(world_size, experts, layout)
    budgets_a = resolve_budgets(profile_a, slots_a)
    budgets_b = resolve_budgets(profile_b, slots_b)
    if len(budgets_a) != layers or len(budgets_b) != layers:
        raise ValueError("profile layer count does not match num_layers")

    expert_bytes = per_expert_shadow_bytes(hidden_size, intermediate_size)
    map_bytes = experts * 4

    def layer_bytes(budget: int) -> int:
        return budget * expert_bytes + (map_bytes if budget > 0 else 0)

    budget_changes = []
    changed_layers = []
    for layer in range(layers):
        slots_a_layer, slots_b_layer = budgets_a[layer], budgets_b[layer]
        delta_bytes = layer_bytes(slots_b_layer) - layer_bytes(slots_a_layer)
        fields_differ = False
        if profile_a["entries"] is not None and profile_b["entries"] is not None:
            fields_differ = profile_a["entries"][layer] != profile_b["entries"][layer]
        elif profile_a["entries"] is not None or profile_b["entries"] is not None:
            fields_differ = True
        if slots_a_layer != slots_b_layer or fields_differ:
            changed_layers.append(layer)
        if slots_a_layer != slots_b_layer:
            budget_changes.append({
                "layer": layer,
                "a_slots": slots_a_layer,
                "b_slots": slots_b_layer,
                "delta_slots": slots_b_layer - slots_a_layer,
                "delta_shadow_bytes_per_rank": delta_bytes,
            })

    bytes_a = shadow_plan_bytes(
        budgets_a, total_experts=experts, hidden_size=hidden_size,
        intermediate_size=intermediate_size,
    )
    bytes_b = shadow_plan_bytes(
        budgets_b, total_experts=experts, hidden_size=hidden_size,
        intermediate_size=intermediate_size,
    )
    report = {
        "schema_version": 1,
        "geometry": {
            "num_layers": layers,
            "total_experts": experts,
            "world_size": world_size,
            "ep_expert_layout": layout,
            "hidden_size": hidden_size,
            "moe_intermediate_size": intermediate_size,
        },
        "profiles": {
            "a": {
                "digest": profile_a["digest"],
                "mode": profile_a["mode"],
                "layer_shadow_experts": list(budgets_a),
                "total_shadow_slots": sum(budgets_a),
                "shadow_bytes_per_rank": bytes_a,
            },
            "b": {
                "digest": profile_b["digest"],
                "mode": profile_b["mode"],
                "layer_shadow_experts": list(budgets_b),
                "total_shadow_slots": sum(budgets_b),
                "shadow_bytes_per_rank": bytes_b,
            },
        },
        "static": {
            "delta_slots": sum(budgets_b) - sum(budgets_a),
            "delta_shadow_bytes_per_rank": bytes_b - bytes_a,
            "budget_changes": budget_changes,
            "changed_layers": changed_layers,
        },
    }
    if trace is not None:
        replay_a = replay_profile(
            profile_a, budgets_a, trace, world_size=world_size, experts=experts, layout=layout
        )
        replay_b = replay_profile(
            profile_b, budgets_b, trace, world_size=world_size, experts=experts, layout=layout
        )
        report["trace"] = {
            "a": replay_a,
            "b": replay_b,
            "delta_b_minus_a": {
                "remote_sends": replay_b["remote_sends"] - replay_a["remote_sends"],
                "remote_rows_deflected": (
                    replay_b["remote_rows_deflected"] - replay_a["remote_rows_deflected"]
                ),
                "wire_bytes_saved": (
                    replay_b["wire_bytes_saved"] - replay_a["wire_bytes_saved"]
                ),
            },
        }
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile_a", type=Path)
    parser.add_argument("profile_b", type=Path)
    parser.add_argument(
        "--trace",
        type=Path,
        help="optional live top-6 JSONL route trace; replays both profiles on it",
    )
    parser.add_argument(
        "--a-slots", type=int,
        help="uniform per-layer shadow slots for profile A when it has no shadow_experts",
    )
    parser.add_argument(
        "--b-slots", type=int,
        help="uniform per-layer shadow slots for profile B when it has no shadow_experts",
    )
    parser.add_argument(
        "--world-size", type=int, choices=(2, 4, 8), default=DEFAULT_WORLD_SIZE
    )
    parser.add_argument(
        "--ep-expert-layout", choices=SUPPORTED_LAYOUTS, default="interleaved"
    )
    parser.add_argument("--num-layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--total-experts", type=int, default=DEFAULT_TOTAL_EXPERTS)
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument(
        "--moe-intermediate-size", type=int, default=DEFAULT_MOE_INTERMEDIATE_SIZE
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help=(
            "exit 1 if profile B increases per-rank shadow weight bytes, or (with --trace) "
            "increases remote sends compared with profile A"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        profile_a = load_profile(
            args.profile_a, layers=args.num_layers, experts=args.total_experts
        )
        profile_b = load_profile(
            args.profile_b, layers=args.num_layers, experts=args.total_experts
        )
        trace = None
        if args.trace is not None:
            trace = read_trace(
                args.trace,
                layers=args.num_layers,
                experts=args.total_experts,
                world_size=args.world_size,
                layout=args.ep_expert_layout,
            )
        report = compare_profiles(
            profile_a,
            profile_b,
            slots_a=args.a_slots,
            slots_b=args.b_slots,
            layers=args.num_layers,
            experts=args.total_experts,
            world_size=args.world_size,
            layout=args.ep_expert_layout,
            hidden_size=args.hidden_size,
            intermediate_size=args.moe_intermediate_size,
            trace=trace,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.fail_on_regression:
        static_delta = report["static"]["delta_shadow_bytes_per_rank"]
        trace_delta = (
            report.get("trace", {}).get("delta_b_minus_a", {}).get("remote_sends", 0)
        )
        if static_delta > 0 or trace_delta > 0:
            print(
                f"profile B regressed: delta_shadow_bytes_per_rank={static_delta}, "
                f"delta_remote_sends={trace_delta}",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

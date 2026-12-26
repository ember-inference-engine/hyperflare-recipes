#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Allocate per-layer DeepSeek V4.1 EP shadow-expert slot budgets from routing counts.

The input is an existing ``--ep-shadow-profile`` counts profile: a JSON list of per-layer
length-384 non-negative routing-count vectors, or the equivalent ``{"counts": ...}``,
``{"layers": ...}``, or layer-keyed object form. The allocator writes the same counts with a
``shadow_experts`` list of per-layer slot budgets (each in ``[0, min(K, 16)]`` matching
Ember's elastic shadow contract cap). ``--reclaim-kv-pages`` instead sizes the shadow budget
against the uniform ``--ep-shadow-experts K`` baseline. Each removed slot frees its packed
FP4 payload. Removing the last slot on a layer also frees its int32 expert map. With unchanged
checkpoint geometry and scale capacities, these savings exclude any reduction in scale bytes.
The minimum is a whole-page byte equivalent, not a measurement of serving pool capacity.
``--budget-only-profile`` emits a ``shadow_experts``-only profile that keeps
router-correction-bias slot selection (the summary's
``modeled_remote_selections_eliminated`` remains a counts-profile oracle, not a
prediction of bias-selected runtime deflection). ``--reclaim-kv-pages`` targets
the uniform ``K`` baseline separately from the per-layer elastic cap.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
from pathlib import Path
import stat
import sys

DEFAULT_WORLD_SIZE = 4
DEFAULT_HIDDEN_SIZE = 5120
DEFAULT_INTERMEDIATE_SIZE = 2304
DEFAULT_TOTAL_EXPERTS = 384
MAX_ELASTIC_SHADOW_EXPERTS = 16
SHADOW_MAP_ELEMENTS = 4
DEFAULT_KV_PAGE_BYTES = 113_920
MAX_PROFILE_BYTES = 128 << 20


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def per_expert_shadow_bytes(
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    intermediate_size: int = DEFAULT_INTERMEDIATE_SIZE,
) -> int:
    """Conservative per-expert MXFP4 shadow bytes matching ``dp_ep_shadow_experts_bytes``."""
    w13_fp4 = (2 * intermediate_size) * (hidden_size // 2)
    w13_scale = _align_up(2 * intermediate_size, 128) * _align_up(hidden_size // 32, 4)
    w2_fp4 = hidden_size * (intermediate_size // 2)
    w2_scale = _align_up(hidden_size, 128) * _align_up(intermediate_size // 32, 4)
    per_expert_meta = 4 * 4
    return w13_fp4 + w13_scale + w2_fp4 + w2_scale + per_expert_meta


def min_per_expert_shadow_bytes(
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    intermediate_size: int = DEFAULT_INTERMEDIATE_SIZE,
) -> int:
    """Packed FP4 payload lower bound for one shadow expert before scales and routing metadata."""
    w13_fp4 = (2 * intermediate_size) * (hidden_size // 2)
    w2_fp4 = hidden_size * (intermediate_size // 2)
    return w13_fp4 + w2_fp4


def shadow_plan_bytes(
    layer_budgets: list[int],
    *,
    total_experts: int = DEFAULT_TOTAL_EXPERTS,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    intermediate_size: int = DEFAULT_INTERMEDIATE_SIZE,
) -> int:
    """Exact per-rank planning bytes for per-layer shadow budgets."""
    expert_bytes = per_expert_shadow_bytes(hidden_size, intermediate_size)
    map_bytes = int(total_experts) * SHADOW_MAP_ELEMENTS
    return sum(
        int(budget) * expert_bytes + (map_bytes if int(budget) > 0 else 0)
        for budget in layer_budgets
    )


def owned_expert_ids(
    total_experts: int,
    rank: int,
    world_size: int,
    layout: str,
) -> tuple[int, ...]:
    """Global expert IDs owned by ``rank`` under the configured EP layout."""
    if world_size < 2:
        raise ValueError("world_size must be at least 2")
    if total_experts % world_size != 0:
        raise ValueError(
            f"total_experts ({total_experts}) must be divisible by world_size ({world_size})"
        )
    if layout == "interleaved":
        return tuple(range(rank, total_experts, world_size))
    if layout == "contiguous":
        per_rank = total_experts // world_size
        start = rank * per_rank
        return tuple(range(start, start + per_rank))
    raise ValueError(f"unsupported EP expert layout {layout!r}; expected 'interleaved' or 'contiguous'")


def layer_remote_benefit_curve(
    counts: list[float],
    *,
    world_size: int,
    layout: str,
    max_layer_experts: int,
    require_remote_counts: bool = True,
) -> list[float]:
    """Model remote selections removed, excluding layers the counts loader cannot activate."""
    total_experts = len(counts)
    local_experts = total_experts // world_size
    max_remote = total_experts - local_experts
    if max_layer_experts > max_remote:
        raise ValueError(
            f"max layer shadow budget ({max_layer_experts}) exceeds remote experts per rank ({max_remote})"
        )
    ranked_remote: list[list[int]] = []
    for rank in range(world_size):
        owned = set(owned_expert_ids(total_experts, rank, world_size, layout))
        remotes = [expert for expert in range(total_experts) if expert not in owned]
        remotes.sort(key=lambda expert: (-counts[expert], expert))
        # A counts profile needs at least one positive remote expert on every
        # rank. Budget-only profiles instead select experts from router bias.
        if require_remote_counts and counts[remotes[0]] == 0:
            return [0.0] * (max_layer_experts + 1)
        ranked_remote.append(remotes)
    curve = [0.0]
    for slot in range(max_layer_experts):
        marginal = sum(
            counts[ranked_remote[rank][slot]] for rank in range(world_size)
        ) / world_size
        curve.append(curve[-1] + marginal)
    return curve


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _finite_number(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number {text}")
    return number


def _reject_constant(text: str):
    raise ValueError(f"non-finite JSON number {text}")


def _stat_identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        getattr(info, "st_ctime_ns", None),
    )


def _path_identity(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (info.st_mode, *_stat_identity(info))


def _read_profile(path: Path) -> bytes:
    lstat_before = os.lstat(path)
    if not (stat.S_ISREG(lstat_before.st_mode) or stat.S_ISLNK(lstat_before.st_mode)):
        raise ValueError(f"{path}: expected a regular file")
    symlink_entry = stat.S_ISLNK(lstat_before.st_mode)
    if symlink_entry:
        target_before = os.stat(path)
        if not stat.S_ISREG(target_before.st_mode):
            raise ValueError(f"{path}: expected a regular file")
    else:
        target_before = lstat_before
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    if not symlink_entry:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{path}: expected a regular file")
        if _stat_identity(before) != _stat_identity(target_before):
            raise ValueError(f"{path}: input changed while reading")
        if before.st_size > MAX_PROFILE_BYTES:
            raise ValueError(f"{path}: exceeds {MAX_PROFILE_BYTES} bytes")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(before.st_size + 1)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    if len(raw) > MAX_PROFILE_BYTES:
        raise ValueError(f"{path}: exceeds {MAX_PROFILE_BYTES} bytes")
    if _stat_identity(before) != _stat_identity(after):
        raise ValueError(f"{path}: input changed while reading")
    if len(raw) != before.st_size:
        raise ValueError(f"{path}: input size changed while reading")
    try:
        stat_after = os.stat(path)
        lstat_after = os.lstat(path)
        if symlink_entry:
            stat_final = os.stat(path)
    except OSError as exc:
        raise ValueError(f"{path}: input changed while reading: {exc}") from exc
    if not stat.S_ISREG(stat_after.st_mode) or _stat_identity(stat_after) != _stat_identity(before):
        raise ValueError(f"{path}: input changed while reading")
    if symlink_entry:
        if (
            not stat.S_ISLNK(lstat_after.st_mode)
            or _path_identity(lstat_after) != _path_identity(lstat_before)
        ):
            raise ValueError(f"{path}: input changed while reading")
        if (
            not stat.S_ISREG(stat_final.st_mode)
            or _stat_identity(stat_final) != _stat_identity(before)
        ):
            raise ValueError(f"{path}: input changed while reading")
    elif (
        not stat.S_ISREG(lstat_after.st_mode)
        or _stat_identity(lstat_after) != _stat_identity(before)
    ):
        raise ValueError(f"{path}: input changed while reading")
    return raw


def load_counts_profile(path: str | Path) -> list[list[float]]:
    """Load and validate per-layer count vectors from an existing shadow-profile schema."""
    profile_path = Path(path).expanduser()
    try:
        raw = _read_profile(profile_path)
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_fields,
            parse_float=_finite_number,
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise ValueError(f"cannot read counts profile {profile_path}: {exc}") from exc

    layer_source = payload
    if isinstance(payload, dict):
        if "expert_ids" in payload or "rank_expert_ids" in payload:
            raise ValueError(
                "the budget allocator requires per-layer routing counts, not expert_ids or rank_expert_ids"
            )
        schema_keys = [key for key in ("counts", "layers") if key in payload]
        if len(schema_keys) > 1:
            raise ValueError("counts profile must specify at most one of 'counts' or 'layers'")
        if schema_keys:
            layer_source = payload[schema_keys[0]]
        elif "shadow_experts" in payload:
            raise ValueError("counts profile with shadow_experts also needs 'counts' or 'layers'")

    if isinstance(layer_source, list):
        raw_layers = {index: entry for index, entry in enumerate(layer_source)}
        num_layers = len(layer_source)
    elif isinstance(layer_source, dict):
        raw_layers = {}
        for raw_key, entry in layer_source.items():
            try:
                layer = int(raw_key)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"counts profile contains non-integer layer key {raw_key!r}") from exc
            if layer in raw_layers:
                raise ValueError(f"counts profile contains duplicate layer key {layer}")
            raw_layers[layer] = entry
        num_layers = len(raw_layers)
        if set(raw_layers) != set(range(num_layers)):
            raise ValueError(f"counts profile must cover layers 0..{num_layers - 1} exactly")
    else:
        raise ValueError("counts profile must map layers via a list or JSON object")

    if num_layers <= 0:
        raise ValueError("counts profile must contain at least one layer")
    parsed: list[list[float]] = []
    total_experts: int | None = None
    for layer in range(num_layers):
        entry = raw_layers[layer]
        if not isinstance(entry, list) or not entry:
            raise ValueError(f"counts profile layer {layer} must be a non-empty list")
        if total_experts is None:
            total_experts = len(entry)
        elif len(entry) != total_experts:
            raise ValueError(
                f"counts profile layer {layer} length ({len(entry)}) != layer 0 length ({total_experts})"
            )
        counts: list[float] = []
        for expert, value in enumerate(entry):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(
                    f"counts profile layer {layer} expert {expert} count {value!r} "
                    "must be a non-negative number"
                )
            if not math.isfinite(value):
                raise ValueError(
                    f"counts profile layer {layer} expert {expert} count must be finite"
                )
            counts.append(float(value))
        parsed.append(counts)
    return parsed


def _allocate_with_maps(
    curves: list[list[float]], cap: int, limit: int, slot_bytes: int, map_bytes: int
) -> tuple[list[int], float, int]:
    """Keep the best benefit at each attainable byte cost after each layer."""
    frontier = {0: (0.0, ())}
    for curve in curves:
        candidates = {}
        for cost, (benefit, prefix) in frontier.items():
            for slots in range(cap + 1):
                total = cost + slots * slot_bytes + (map_bytes if slots else 0)
                if total > limit:
                    break
                score = benefit + curve[slots]
                if total not in candidates or score > candidates[total][0]:
                    candidates[total] = (score, prefix + (slots,))
        # Every remaining layer offers the same choices for all prefixes.
        # A cheaper prefix with at least this benefit therefore dominates.
        frontier = {}
        best = -math.inf
        for cost in sorted(candidates):
            if candidates[cost][0] > best:
                frontier[cost] = candidates[cost]
                best = candidates[cost][0]
    cost = max(frontier)
    benefit, budgets = frontier[cost]
    return list(budgets), benefit, cost


def allocate_layer_budgets(
    curves: list[list[float]],
    *,
    max_layer_experts: int,
    min_layer_experts: int = 0,
    slot_budget: int | None = None,
    vram_budget_bytes: int | None = None,
    per_expert_bytes: int = 18_800_656,
    map_bytes: int = DEFAULT_TOTAL_EXPERTS * SHADOW_MAP_ELEMENTS,
    allow_zero_slots: bool = False,
) -> dict[str, object]:
    """Maximize summed counts benefit under a slot or byte limit.

    Each curve must have nonincreasing marginal gains, as produced by sorting
    remote counts per rank. Peer-row savings can require a whole bundle before
    any gain and must not be passed to this marginal-gain allocator.
    """
    if not curves:
        raise ValueError("at least one layer benefit curve is required")
    if max_layer_experts < 1 or max_layer_experts > MAX_ELASTIC_SHADOW_EXPERTS:
        raise ValueError(f"max_layer_experts must be in [1, {MAX_ELASTIC_SHADOW_EXPERTS}]")
    if not 0 <= min_layer_experts <= max_layer_experts:
        raise ValueError("min_layer_experts must be in [0, max_layer_experts]")
    if (slot_budget is None) == (vram_budget_bytes is None):
        raise ValueError("specify exactly one of slot_budget or vram_budget_bytes")
    if slot_budget is not None and (
        isinstance(slot_budget, bool) or not isinstance(slot_budget, int) or slot_budget < 0
    ):
        raise ValueError("slot_budget must be a non-negative integer")
    if vram_budget_bytes is not None and (
        isinstance(vram_budget_bytes, bool) or not isinstance(vram_budget_bytes, int) or vram_budget_bytes < 0
    ):
        raise ValueError("vram_budget_bytes must be a non-negative integer")
    for layer, curve in enumerate(curves):
        if len(curve) < max_layer_experts + 1:
            raise ValueError(
                f"layer {layer} benefit curve length ({len(curve)}) is shorter than max_layer_experts + 1"
            )
    num_layers = len(curves)

    def allocate_for_slots(total_slots: int) -> tuple[list[int], float]:
        if total_slots < num_layers * min_layer_experts:
            raise ValueError(
                f"slot budget ({total_slots}) is below minimum per-layer allocation "
                f"({num_layers} * {min_layer_experts})"
            )
        if total_slots > num_layers * max_layer_experts:
            raise ValueError(
                f"slot budget ({total_slots}) exceeds maximum per-layer allocation "
                f"({num_layers} * {max_layer_experts})"
            )
        budgets = [min_layer_experts] * num_layers
        benefit = sum(curves[layer][min_layer_experts] for layer in range(num_layers))
        heap: list[tuple[float, int, int]] = []

        def push_next(layer: int) -> None:
            current = budgets[layer]
            if current < max_layer_experts:
                delta = curves[layer][current + 1] - curves[layer][current]
                heapq.heappush(heap, (-delta, layer, current + 1))

        for layer in range(num_layers):
            push_next(layer)
        remaining = total_slots - num_layers * min_layer_experts
        while remaining > 0 and heap:
            neg_delta, layer, next_slot = heapq.heappop(heap)
            if next_slot != budgets[layer] + 1:
                continue
            delta = -neg_delta
            if delta <= 0:
                break
            budgets[layer] = next_slot
            benefit += delta
            remaining -= 1
            push_next(layer)
        return budgets, benefit

    if vram_budget_bytes is not None:
        fixed_maps = num_layers * map_bytes if min_layer_experts else 0
        minimum = num_layers * min_layer_experts * per_expert_bytes + fixed_maps
        if vram_budget_bytes < minimum:
            raise ValueError(
                f"vram budget ({vram_budget_bytes}) is below minimum allocation cost ({minimum})"
            )
        # Counts curves have nonincreasing marginal gains. If the best plan
        # ignoring optional maps fits with them, no feasible plan can improve it.
        slot_budget = min(
            num_layers * max_layer_experts,
            (vram_budget_bytes - fixed_maps) // per_expert_bytes,
        )
    budgets, benefit = allocate_for_slots(slot_budget)
    cost = sum(budgets) * per_expert_bytes + sum(k > 0 for k in budgets) * map_bytes
    if vram_budget_bytes is not None and cost > vram_budget_bytes:
        budgets, benefit, cost = _allocate_with_maps(
            curves, max_layer_experts, vram_budget_bytes, per_expert_bytes, map_bytes
        )

    if not allow_zero_slots and sum(budgets) == 0:
        raise ValueError("budget allocates zero shadow slots; increase the budget or min_layer_experts")
    active_layers = sum(1 for budget in budgets if budget > 0)
    return {
        "budgets": budgets,
        "modeled_remote_selections_eliminated": benefit,
        "shadow_bytes_per_rank": cost,
        "active_layers": active_layers,
        "total_slots": sum(budgets),
    }


def _write_output(path: Path, rendered: str) -> None:
    """Write the profile through a non-blocking regular-file descriptor."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags, 0o666)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"{path}: output path must be a regular file")
        stream = os.fdopen(fd, "wb")
    except BaseException:
        os.close(fd)
        raise
    with stream:
        stream.write(rendered.encode("utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Allocate per-layer DeepSeek V4.1 DP-EP shadow_experts budgets from an existing "
            "counts profile under a replicated-slot or per-rank byte budget."
        )
    )
    parser.add_argument("profile", type=Path, help="existing counts --ep-shadow-profile JSON file")
    parser.add_argument(
        "--ep-shadow-experts",
        type=int,
        required=True,
        metavar="K",
        help="maximum per-layer shadow slots (1..16 for elastic profiles)",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=DEFAULT_WORLD_SIZE,
        help="DP-EP world size (default: 4)",
    )
    parser.add_argument(
        "--ep-expert-layout",
        choices=("interleaved", "contiguous"),
        default="interleaved",
        help="EP expert ownership layout matching the preparation flags (default: interleaved)",
    )
    parser.add_argument("--slot-budget", type=int, help="total replicated experts across all layers")
    parser.add_argument(
        "--vram-budget-bytes",
        type=int,
        help="exact per-rank shadow weight byte budget matching dp_ep_shadow_experts_bytes",
    )
    parser.add_argument(
        "--reclaim-kv-pages",
        type=int,
        help="whole DeepSeek V4.1 KV pool pages to reclaim per rank versus uniform "
             "--ep-shadow-experts K; mutually exclusive with the other budget options",
    )
    parser.add_argument(
        "--kv-page-bytes",
        type=int,
        default=DEFAULT_KV_PAGE_BYTES,
        help="bytes per logical KV page for --reclaim-kv-pages (default: 113920 for "
             "DeepSeek V4.1 interleaved or non-interleaved 128-token pages)",
    )
    parser.add_argument(
        "--min-layer-experts",
        type=int,
        default=0,
        help="minimum slots per layer (default: 0)",
    )
    parser.add_argument(
        "--max-layer-experts",
        type=int,
        help="maximum slots per layer (default: --ep-shadow-experts)",
    )
    parser.add_argument(
        "--budget-only-profile",
        action="store_true",
        help="write only shadow_experts so slot selection falls back to router correction bias; "
             "modeled_remote_selections_eliminated remains a counts-profile oracle",
    )
    parser.add_argument("--output", type=Path, help="output profile JSON path (default: stdout)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.ep_shadow_experts <= MAX_ELASTIC_SHADOW_EXPERTS:
        parser.error(f"--ep-shadow-experts must be in [1, {MAX_ELASTIC_SHADOW_EXPERTS}] for elastic profiles")
    max_layer_experts = (
        args.ep_shadow_experts if args.max_layer_experts is None else args.max_layer_experts
    )
    if max_layer_experts < 1 or max_layer_experts > args.ep_shadow_experts:
        parser.error("--max-layer-experts must be in [1, --ep-shadow-experts]")
    if args.world_size not in (2, 4, 8):
        parser.error("--world-size must be 2, 4, or 8")
    if args.kv_page_bytes <= 0:
        parser.error("--kv-page-bytes must be a positive integer")
    budget_options = sum(
        value is not None
        for value in (args.slot_budget, args.vram_budget_bytes, args.reclaim_kv_pages)
    )
    if budget_options > 1:
        parser.error(
            "specify at most one of --slot-budget, --vram-budget-bytes, or --reclaim-kv-pages"
        )
    if args.reclaim_kv_pages is not None and args.reclaim_kv_pages <= 0:
        parser.error("--reclaim-kv-pages must be a positive integer")
    try:
        counts = load_counts_profile(args.profile)
        total_experts = len(counts[0])
        baseline_shadow_bytes = None
        baseline_slots = len(counts) * args.ep_shadow_experts
        map_bytes = total_experts * SHADOW_MAP_ELEMENTS
        slot_bytes = per_expert_shadow_bytes()
        vram_budget_bytes = args.vram_budget_bytes
        if args.reclaim_kv_pages is not None:
            baseline_shadow_bytes = shadow_plan_bytes(
                [args.ep_shadow_experts] * len(counts),
                total_experts=total_experts,
            )
            slot_bytes = min_per_expert_shadow_bytes()
            baseline_floor = baseline_slots * slot_bytes + len(counts) * map_bytes
            vram_budget_bytes = baseline_floor - args.reclaim_kv_pages * args.kv_page_bytes
            if vram_budget_bytes < slot_bytes + map_bytes:
                raise ValueError(
                    "--reclaim-kv-pages exceeds the uniform-K shadow baseline; "
                    "lower the requested page reclamation or disable shadows in the "
                    "export configuration"
                )
        curves = [
            layer_remote_benefit_curve(
                layer_counts,
                world_size=args.world_size,
                layout=args.ep_expert_layout,
                max_layer_experts=max_layer_experts,
                require_remote_counts=not args.budget_only_profile,
            )
            for layer_counts in counts
        ]
        if args.min_layer_experts > 0 and not args.budget_only_profile:
            for layer, curve in enumerate(curves):
                if curve[1] == 0:
                    raise ValueError(
                        f"layer {layer} cannot satisfy --min-layer-experts: "
                        "every rank needs a positive remote count"
                    )
        plan = allocate_layer_budgets(
            curves,
            max_layer_experts=max_layer_experts,
            min_layer_experts=args.min_layer_experts,
            slot_budget=args.slot_budget,
            vram_budget_bytes=vram_budget_bytes,
            per_expert_bytes=slot_bytes,
            map_bytes=map_bytes,
        )
        if args.reclaim_kv_pages is not None:
            minimum_reclaimed_bytes = baseline_floor - plan["shadow_bytes_per_rank"]
            # Keep the public weight estimate on the native-scale basis.
            plan["shadow_bytes_per_rank"] = shadow_plan_bytes(
                plan["budgets"], total_experts=total_experts
            )
    except ValueError as exc:
        parser.error(str(exc))
    output_profile = (
        {"shadow_experts": plan["budgets"]}
        if args.budget_only_profile
        else {"counts": counts, "shadow_experts": plan["budgets"]}
    )
    rendered = json.dumps(output_profile, indent=2)
    if args.output is None:
        print(rendered)
    else:
        try:
            _write_output(args.output, rendered + "\n")
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    summary = {
        key: plan[key]
        for key in (
            "budgets",
            "active_layers",
            "total_slots",
            "modeled_remote_selections_eliminated",
            "shadow_bytes_per_rank",
        )
    }
    summary.update(
        {
            "ep_shadow_experts": args.ep_shadow_experts,
            "world_size": args.world_size,
            "ep_expert_layout": args.ep_expert_layout,
            "num_layers": len(counts),
            "total_experts": total_experts,
            "per_expert_shadow_bytes": per_expert_shadow_bytes(),
            "min_per_expert_shadow_bytes": min_per_expert_shadow_bytes(),
            "map_bytes_per_active_layer": total_experts * SHADOW_MAP_ELEMENTS,
        }
    )
    if args.slot_budget is not None:
        summary["slot_budget"] = args.slot_budget
    if args.vram_budget_bytes is not None:
        summary["vram_budget_bytes"] = args.vram_budget_bytes
    if args.reclaim_kv_pages is not None:
        reclaimed_bytes = baseline_shadow_bytes - plan["shadow_bytes_per_rank"]
        minimum_reclaimed_kv_pages = minimum_reclaimed_bytes // args.kv_page_bytes
        summary.update(
            {
                "reclaim_kv_pages_requested": args.reclaim_kv_pages,
                "kv_page_bytes": args.kv_page_bytes,
                "baseline_uniform_total_slots": baseline_slots,
                "baseline_uniform_shadow_bytes_per_rank": baseline_shadow_bytes,
                "reclaimed_shadow_bytes_per_rank": reclaimed_bytes,
                "reclaimed_kv_pages_estimate": reclaimed_bytes // args.kv_page_bytes,
                "minimum_reclaimed_kv_pages": minimum_reclaimed_kv_pages,
            }
        )
    print(json.dumps(summary, sort_keys=True), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

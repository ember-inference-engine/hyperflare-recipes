#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Build a DeepSeek V4.1 Flash --ep-shadow-profile from live top-6 JSONL routes.

Each remote destination gets one token row even when several of its experts
are selected. Optimize for removing whole rows rather than individual hits.
Optional ``--ep-shadow-layer-budgets`` selects explicit per-layer elastic budgets,
including zero-slot layers whose profile entry is an empty expert list.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from deepseek41_shadow_layer_budgets import parse_layer_budgets


LAYERS = 40
EXPERTS = 384
TOP_K = 6


def _read_routes(path, owners, world):
    frequencies = [Counter() for _ in range(LAYERS)]
    groups = [[Counter() for _ in range(world)] for _ in range(LAYERS)]
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"line {line_number}: expected a route object")
            layer, rank, ids = row.get("layer"), row.get("rank"), row.get("expert_ids")
            count = row.get("count", 1)
            if not (
                type(layer) is int and 0 <= layer < LAYERS
                and type(rank) is int and 0 <= rank < world
                and type(count) is int and count > 0
                and isinstance(ids, list) and len(ids) == TOP_K
                and all(type(e) is int and 0 <= e < EXPERTS for e in ids)
                and len(set(ids)) == TOP_K
            ):
                raise ValueError(f"line {line_number}: invalid layer, rank, count or live top-6 expert_ids")
            peers = {}
            for expert in ids:
                frequencies[layer][expert] += count
                owner = owners[expert]
                if owner != rank:
                    peers[owner] = peers.get(owner, 0) | (1 << expert)
            for mask in peers.values():
                groups[layer][rank][mask] += count
    for layer, counts in enumerate(frequencies):
        if not counts:
            raise ValueError(f"missing samples for layer {layer}")
    return frequencies, groups


def _bundle_order(groups, owners, slots):
    """Greedily cover the most repeated missing peer group per available slot."""
    remaining = [slots] * len(groups)
    selected = 0
    order = []
    while any(remaining):
        gains = Counter()
        for free, routes in zip(remaining, groups):
            if not free:
                continue
            for mask, count in routes.items():
                missing = mask & ~selected
                if missing and missing.bit_count() <= free:
                    gains[missing] += count
        if not gains:
            break
        bundle = max(gains, key=lambda m: (gains[m] * 60 // m.bit_count(), -m))
        selected |= bundle
        while bundle:
            bit = bundle & -bundle
            expert = bit.bit_length() - 1
            order.append(expert)
            for rank, free in enumerate(remaining):
                if free and owners[expert] != rank:
                    remaining[rank] -= 1
            bundle ^= bit
    return order


def _replay(order, groups, owners, slots):
    """Match plan_layer_ep_shadow_experts: skip native IDs before truncation."""
    if slots <= 0:
        return sum(count for routes in groups for count in routes.values()), []
    sends = 0
    prefix = 0
    for rank, routes in enumerate(groups):
        local = 0
        for end, expert in enumerate(order, 1):
            if owners[expert] != rank:
                local |= 1 << expert
                if local.bit_count() == slots:
                    prefix = max(prefix, end)
                    break
        sends += sum(count for mask, count in routes.items() if mask & ~local)
    return sends, order[:prefix]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--evaluation-trace", type=Path,
                        help="score the emitted rankings on a separate top-6 JSONL trace without refitting")
    parser.add_argument("--world-size", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--ep-expert-layout", choices=("contiguous", "interleaved"), default="interleaved")
    parser.add_argument("--ep-shadow-experts", type=int, choices=range(1, 17), required=True)
    parser.add_argument(
        "--ep-shadow-layer-budgets",
        help=(
            "optional 40 per-layer shadow budgets as a JSON file (list, layer-keyed object, "
            "or profile shadow_experts), inline JSON, or comma-separated integers; each in "
            "[0, --ep-shadow-experts], with at least one nonzero layer"
        ),
    )
    args = parser.parse_args()
    world, slots = args.world_size, args.ep_shadow_experts
    layer_budgets = None
    if args.ep_shadow_layer_budgets is not None:
        try:
            layer_budgets = parse_layer_budgets(
                args.ep_shadow_layer_budgets,
                max_shadow_experts=args.ep_shadow_experts,
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    owners = [
        e % world if args.ep_expert_layout == "interleaved" else e // (EXPERTS // world)
        for e in range(EXPERTS)
    ]
    try:
        frequencies, groups = _read_routes(args.trace, owners, world)
        if args.evaluation_trace is not None:
            _, evaluation = _read_routes(args.evaluation_trace, owners, world)
            evaluation_totals = Counter()
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    profile = []
    totals = {"no_shadow_sends": 0, "frequency_sends": 0, "optimized_sends": 0}
    for layer, (counts, routes) in enumerate(zip(frequencies, groups)):
        layer_slots = slots if layer_budgets is None else layer_budgets[layer]
        by_frequency = sorted(range(EXPERTS), key=lambda e: (-counts[e], e))
        baseline, ids = _replay(by_frequency, routes, owners, layer_slots)
        bundles = _bundle_order(routes, owners, layer_slots)
        chosen = set(bundles)
        bundles.extend(e for e in by_frequency if e not in chosen)
        candidate, bundle_ids = _replay(bundles, routes, owners, layer_slots)
        profile.append(bundle_ids if candidate < baseline else ids)
        totals["no_shadow_sends"] += sum(peer_counts.total() for peer_counts in routes)
        totals["frequency_sends"] += baseline
        if args.evaluation_trace is not None:
            # Replay the frozen prefix, never refit on held-out samples.
            held_out = evaluation[layer]
            before = sum(routes.total() for routes in held_out)
            after, _ = _replay(profile[-1], held_out, owners, layer_slots)
            # MXFP8 dispatch (5,312 B) + BF16 combine (10,240 B).
            evaluation_totals.update(no_shadow_sends=before, profile_sends=after,
                                     lossless_wire_bytes_saved=(before - after) * 15_552)
            totals["evaluation"] = evaluation_totals
        totals["optimized_sends"] += min(candidate, baseline)
    output = {"expert_ids": profile}
    if layer_budgets is not None:
        output["shadow_experts"] = list(layer_budgets)
    print(json.dumps(output, separators=(",", ":")))
    print(json.dumps(totals), file=sys.stderr)


if __name__ == "__main__":
    main()

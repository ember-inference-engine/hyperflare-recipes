#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Choose DSV4.1 Flash shadow experts for the busiest PCIe endpoint in each wave.

Optional ``--ep-shadow-layer-budgets`` chooses explicit per-layer elastic budgets,
including zero-slot layers that emit an empty expert list.
"""

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import stat
import sys

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from deepseek41_shadow_layer_budgets import parse_layer_budgets


LAYERS = 40
EXPERTS = 384
MAX_TRACE_BYTES = 128 << 20
MAX_TRACE_LINE_BYTES = 1 << 20


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate JSON field {key}")
        fields[key] = value
    return fields


def _finite_number(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {token}")
    return value


def _read_trace_snapshot(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except OSError as exc:
        raise ValueError(f"{path}: cannot open trace: {exc}") from exc
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{path}: trace must be a regular file")
        if before.st_size > MAX_TRACE_BYTES:
            raise ValueError(f"{path}: trace exceeds 128 MiB")
        chunks = []
        total = 0
        while True:
            chunk = os.read(fd, min(1 << 20, MAX_TRACE_BYTES + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > MAX_TRACE_BYTES:
                raise ValueError(f"{path}: trace exceeds 128 MiB")
        after = os.fstat(fd)
    finally:
        os.close(fd)
    raw = b"".join(chunks)
    identity = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    if len(raw) != before.st_size or identity != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError(f"{path}: trace changed while reading")
    try:
        current = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{path}: trace changed while reading: {exc}") from exc
    if not stat.S_ISREG(current.st_mode) or identity != (
        current.st_dev,
        current.st_ino,
        current.st_size,
        current.st_mtime_ns,
        current.st_ctime_ns,
    ):
        raise ValueError(f"{path}: trace changed while reading")
    return raw


def read_trace(path, owners, world):
    traffic = [Counter() for _ in range(LAYERS)]
    frequency = [Counter() for _ in range(LAYERS)]
    raw = _read_trace_snapshot(path)
    for line_no, raw_line in enumerate(raw.splitlines(), 1):
        if len(raw_line) > MAX_TRACE_LINE_BYTES:
            raise ValueError(
                f"line {line_no}: trace line exceeds {MAX_TRACE_LINE_BYTES} bytes"
            )
        try:
            line = raw_line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"line {line_no}: invalid UTF-8: {exc}") from exc
        try:
            row = json.loads(
                line,
                object_pairs_hook=_unique_fields,
                parse_constant=_finite_number,
                parse_float=_finite_number,
            )
        except RecursionError as exc:
            raise ValueError(f"line {line_no}: JSON nested too deeply") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_no}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"line {line_no}: expected a JSON object")
        wave, layer, src = row.get("wave"), row.get("layer"), row.get("rank")
        ids, count = row.get("expert_ids"), row.get("count", 1)
        if not (
            type(wave) is int and wave >= 0 and type(layer) is int and 0 <= layer < LAYERS
            and type(src) is int and 0 <= src < world and type(count) is int and count > 0
            and isinstance(ids, list) and len(ids) == 6
            and all(type(e) is int and 0 <= e < EXPERTS for e in ids) and len(set(ids)) == 6
        ):
            raise ValueError(f"line {line_no}: invalid wave, layer, rank, count or live top-6 route")
        bundles = {}
        for expert in ids:
            frequency[layer][expert] += count
            dst = owners[expert]
            if src != dst:
                bundles[dst] = bundles.get(dst, 0) | (1 << expert)
        for dst, mask in bundles.items():
            traffic[layer][wave, src, dst, mask] += count
    if not all(frequency):
        raise ValueError("include live routes for all 40 layers")
    return zip(traffic, frequency, strict=True)


def replay(traffic, owners, world, slots, order):
    if slots <= 0:
        loads = defaultdict(lambda: [0] * (2 * world))
        sends = 0
        for (wave, src, dst, _bundle), count in traffic.items():
            loads[wave][src] += count
            loads[wave][world + dst] += count
            sends += count
        return (sum(max(row) for row in loads.values()), sends), order[:0]
    masks = [0] * world
    end = 0
    for end, expert in enumerate(order, 1):
        for src in range(world):
            if src != owners[expert] and masks[src].bit_count() < slots:
                masks[src] |= 1 << expert
        if all(mask.bit_count() == slots for mask in masks):
            break
    loads = defaultdict(lambda: [0] * (2 * world))
    sends = 0
    for (wave, src, dst, bundle), count in traffic.items():
        if bundle & ~masks[src]:
            loads[wave][src] += count
            loads[wave][world + dst] += count
            sends += count
    return (sum(max(row) for row in loads.values()), sends), order[:end]


def peak_order(traffic, owners, world, slots, baseline):
    if slots <= 0:
        return []
    free = [slots] * world
    selected = 0
    order = []
    loads = defaultdict(lambda: [0] * (2 * world))
    for (wave, src, dst, _), count in traffic.items():
        loads[wave][src] += count
        loads[wave][world + dst] += count
    while any(free):
        gains = defaultdict(lambda: defaultdict(Counter))
        hits = Counter()
        for (wave, src, dst, bundle), count in traffic.items():
            if not free[src]:
                continue
            missing = bundle & ~selected
            if not missing or missing.bit_count() > free[src]:
                continue
            if missing.bit_count() == 1:
                delta = gains[missing.bit_length() - 1][wave]
                delta[src] += count
                delta[world + dst] += count
            while missing:
                bit = missing & -missing
                hits[bit.bit_length() - 1] += count
                missing ^= bit
        if not hits:
            break

        def benefit(expert):
            peak = sends = 0
            for wave, delta in gains.get(expert, {}).items():
                row = loads[wave]
                peak += max(row) - max(n - delta[i] for i, n in enumerate(row))
                sends += delta[world + owners[expert]]
            return peak, sends, hits[expert], -expert

        best = max(hits, key=benefit)
        for wave, delta in gains.get(best, {}).items():
            for endpoint, count in delta.items():
                loads[wave][endpoint] -= count
        order.append(best)
        selected |= 1 << best
        for src in range(world):
            if free[src] and owners[best] != src:
                free[src] -= 1
    order.extend(e for e in baseline if not selected & (1 << e))
    return order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--ep-shadow-experts", type=int, choices=range(1, 17), required=True)
    parser.add_argument("--world-size", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--ep-expert-layout", choices=("interleaved", "contiguous"), default="interleaved")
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
    owners = [e % world if args.ep_expert_layout == "interleaved" else e // (EXPERTS // world)
              for e in range(EXPERTS)]
    try:
        layers = read_trace(args.trace, owners, world)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    profile, totals = [], Counter()
    for layer, (traffic, frequency) in enumerate(layers):
        layer_slots = slots if layer_budgets is None else layer_budgets[layer]
        baseline = sorted(range(EXPERTS), key=lambda e: (-frequency[e], e))
        greedy = peak_order(traffic, owners, world, layer_slots, baseline)
        control = replay(traffic, owners, world, layer_slots, baseline)
        score, order = min(
            control,
            replay(traffic, owners, world, layer_slots, greedy),
            key=lambda pair: pair[0],
        )
        profile.append(order)
        totals.update(
            frequency_peak_rows=control[0][0],
            frequency_sends=control[0][1],
            optimized_peak_rows=score[0],
            optimized_sends=score[1],
        )
    print(json.dumps(totals), file=sys.stderr)
    output = {"expert_ids": profile}
    if layer_budgets is not None:
        output["shadow_experts"] = list(layer_budgets)
    print(json.dumps(output))


if __name__ == "__main__":
    main()

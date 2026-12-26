#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Choose fixed-K DeepSeek V4.1 shadows to reduce the busiest rank's MoE work.

Input JSON: [40 layers][source ranks][384 global experts] integer assignment
counts, before any shadow redirects. Output: a shared --ep-shadow-profile.
Optional ``--ep-shadow-layer-budgets`` chooses per-layer elastic slot budgets,
including zero-slot layers that emit an empty expert list.
"""

import argparse
import json
import math
import os
from pathlib import Path
import stat
import sys

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from deepseek41_shadow_layer_budgets import LAYERS, parse_layer_budgets


EXPERTS = 384
MAX_COUNTS_BYTES = 128 << 20


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON field {name}")
        result[name] = value
    return result


def _finite_number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {text}")
    return value


def _read_counts(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{path}: counts path is not a regular file")
        stream = os.fdopen(fd, "rb")
        fd = None
        with stream:
            if before.st_size > MAX_COUNTS_BYTES:
                raise ValueError(f"{path}: counts JSON exceeds 128 MiB")
            raw = stream.read(before.st_size + 1)
            after = os.fstat(stream.fileno())
    finally:
        if fd is not None:
            os.close(fd)
    if len(raw) != before.st_size:
        raise ValueError(f"{path}: counts file size changed while reading")
    identity = (before.st_dev, before.st_ino, before.st_size,
                before.st_mtime_ns, before.st_ctime_ns)
    final = (after.st_dev, after.st_ino, after.st_size,
             after.st_mtime_ns, after.st_ctime_ns)
    if identity != final:
        raise ValueError(f"{path}: counts file changed while reading")
    try:
        current = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{path}: counts file changed while reading: {exc}") from exc
    if not stat.S_ISREG(current.st_mode):
        raise ValueError(f"{path}: counts path is not a regular file")
    current_identity = (current.st_dev, current.st_ino, current.st_size,
                        current.st_mtime_ns, current.st_ctime_ns)
    if current_identity != identity:
        raise ValueError(f"{path}: counts file changed while reading")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: counts JSON is not valid UTF-8: {exc}") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_finite_number,
            parse_float=_finite_number,
        )
    except RecursionError as exc:
        raise ValueError(f"{path}: counts JSON nested too deeply") from exc


def _score(load, remote):
    return tuple(sorted(load, reverse=True)), remote


def _plan(counts, owners, slots, *, balance):
    world = len(counts)
    remaining = [slots] * world
    load = [0] * world
    remote = 0
    frequency = [0] * EXPERTS
    for rank, row in enumerate(counts):
        for expert, hits in enumerate(row):
            owner = owners[expert]
            load[owner] += hits
            frequency[expert] += hits
            if rank != owner:
                remote += hits

    order = []
    candidates = sorted(range(EXPERTS), key=lambda e: (-frequency[e], e))
    while (free_slots := sum(remaining)):
        best = None
        for expert in candidates:
            owner = owners[expert]
            if free_slots == remaining[owner]:
                continue
            trial = load.copy()
            moved = 0
            for rank, free in enumerate(remaining):
                if free and rank != owner:
                    hits = counts[rank][expert]
                    trial[rank] += hits
                    moved += hits
            trial[owner] -= moved
            score = _score(trial, remote - moved)
            if best is None or score < best[0]:
                best = score, expert, trial
            if not balance:
                break
        (_, remote), chosen, load = best
        order.append(chosen)
        candidates.remove(chosen)
        for rank, free in enumerate(remaining):
            if free and rank != owners[chosen]:
                remaining[rank] -= 1
    return _score(load, remote), order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path)
    parser.add_argument("--ep-shadow-experts", required=True, type=int, choices=range(1, 17))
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
    layer_budgets = None
    if args.ep_shadow_layer_budgets is not None:
        try:
            layer_budgets = parse_layer_budgets(
                args.ep_shadow_layer_budgets,
                max_shadow_experts=args.ep_shadow_experts,
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    try:
        layers = _read_counts(args.counts)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not isinstance(layers, list) or len(layers) != LAYERS or not isinstance(layers[0], list):
        parser.error("expected 40 layers of source-rank counts")
    world = len(layers[0])
    if world not in (2, 4, 8):
        parser.error("expected 2, 4 or 8 source ranks")
    owners = [e % world if args.ep_expert_layout == "interleaved" else e // (EXPERTS // world)
              for e in range(EXPERTS)]
    profile = []
    report = {"frequency_peak_sum": 0, "selected_peak_sum": 0,
              "frequency_remote_assignments": 0, "selected_remote_assignments": 0}
    for layer, counts in enumerate(layers):
        if (not isinstance(counts, list) or len(counts) != world
                or any(not isinstance(row, list) or len(row) != EXPERTS
                       or any(type(v) is not int or v < 0 for v in row) for row in counts)):
            parser.error(f"layer {layer}: expected {world} rows of 384 nonnegative integer counts")
        layer_slots = args.ep_shadow_experts if layer_budgets is None else layer_budgets[layer]
        baseline, ids = _plan(counts, owners, layer_slots, balance=False)
        candidate, trial = _plan(counts, owners, layer_slots, balance=True)
        selected = min(baseline, candidate)
        profile.append(trial if candidate < baseline else ids)
        for name, (loads, remote) in (("frequency", baseline), ("selected", selected)):
            report[f"{name}_peak_sum"] += loads[0]
            report[f"{name}_remote_assignments"] += remote
    output = {"expert_ids": profile}
    if layer_budgets is not None:
        output["shadow_experts"] = list(layer_budgets)
    print(json.dumps(output, separators=(",", ":")))
    print(json.dumps(report), file=sys.stderr)


if __name__ == "__main__":
    main()

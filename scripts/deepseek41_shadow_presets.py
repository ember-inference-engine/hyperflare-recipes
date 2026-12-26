#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Materialize canonical DeepSeek V4.1 elastic EP shadow preset profiles.

The presets live in ``hyperflare_recipes.recipes.deepseek41.shadow_presets`` and
depend only on the Python standard library. This command emits one preset as an
``--ep-shadow-profile`` JSON document, or lists the available presets and their
per-layer slot totals for inspection.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
_PRESETS_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/shadow_presets.py"


def _load_presets_module():
    spec = importlib.util.spec_from_file_location("_deepseek41_shadow_presets", _PRESETS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load shadow preset module at {_PRESETS_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_parser(presets) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Write a canonical DeepSeek V4.1 elastic EP shadow preset profile JSON "
            "(average K=2/4/6/8, zero slots on the cold late layers)."
        )
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--preset",
        choices=presets.PRESET_NAMES,
        help="preset to materialize",
    )
    selection.add_argument(
        "--list",
        action="store_true",
        help="list all presets with average, maximum, and total slot counts",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="write JSON to this path instead of stdout",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="indent output JSON for human inspection instead of emitting compact canonical bytes",
    )
    return parser


def _write_output(path: Path, rendered: str) -> None:
    """Write a preset file through a non-blocking regular-file descriptor."""
    path.parent.mkdir(parents=True, exist_ok=True)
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


def main(argv: list[str] | None = None) -> int:
    presets = _load_presets_module()
    parser = build_parser(presets)
    args = parser.parse_args(argv)
    if args.list:
        listing = []
        for name in presets.PRESET_NAMES:
            budgets = presets.preset_layer_budgets(name)
            listing.append(
                {
                    "preset": name,
                    "average_k": presets.PRESET_AVERAGE_K[name],
                    "max_layer_k": max(budgets),
                    "total_slots": sum(budgets),
                    "zero_layers": [
                        layer for layer, budget in enumerate(budgets) if budget == 0
                    ],
                    "profile_sha256": presets.preset_profile_sha256(name),
                }
            )
        rendered = json.dumps(listing, sort_keys=True, indent=2) + "\n"
    else:
        rendered = presets.preset_profile_json(
            args.preset,
            indent=2 if args.pretty else None,
        )
    if args.output is None:
        sys.stdout.write(rendered)
    else:
        try:
            _write_output(args.output, rendered)
        except (OSError, ValueError) as exc:
            print(f"deepseek41-shadow-presets: {exc}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

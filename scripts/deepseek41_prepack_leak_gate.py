#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fail closed on unreferenced VMM allocations in a DeepSeek V4.1 export plan.

The input is a plain or gzip-compressed JSON report carrying an ``allocations``
list and graph reference counts. The command prints a JSON report and exits 0
when every large device allocation is graph-referenced, 1 when a leak is
found, and 2 for invalid or incomplete input.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_gate_module():
    path = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/prepack_leak_gate.py"
    spec = importlib.util.spec_from_file_location("_deepseek41_prepack_leak_gate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load pre-pack leak gate module at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_gate = _load_gate_module()


def _unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON field {name}")
        result[name] = value
    return result


def _read_json(path: Path):
    if str(path) == "-":
        return json.load(sys.stdin, object_pairs_hook=_unique_fields)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=_unique_fields)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--max-unreferenced-stored-bytes",
        type=int,
        default=_gate.DEFAULT_MAX_UNREFERENCED_STORED_BYTES,
    )
    parser.add_argument(
        "--max-unreferenced-pure-scratch-bytes",
        type=int,
        default=_gate.DEFAULT_MAX_UNREFERENCED_PURE_SCRATCH_BYTES,
    )
    args = parser.parse_args(argv)
    try:
        payload = _read_json(args.report)
        report = _gate.audit_prepack_allocations(
            payload,
            max_unreferenced_stored_bytes=args.max_unreferenced_stored_bytes,
            max_unreferenced_pure_scratch_bytes=args.max_unreferenced_pure_scratch_bytes,
        ).as_dict()
    except (OSError, ValueError, EOFError, zlib.error) as exc:
        print(f"prepack-leak-gate: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

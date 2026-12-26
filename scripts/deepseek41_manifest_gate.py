#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pre-pack completeness gate for DeepSeek V4.1 export manifest contract keys.

The input is an export metadata payload (``inspect.json`` or ``manifest.json``,
plain or gzip) plus an optional export argv file. The gate prints a JSON report
and exits 0 when every active export flag has its required non-null, typed,
mutually consistent manifest keys, 1 when the manifest violates the contract,
and 2 for invalid input.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import stat
import sys
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_EXPORT_JSON_BYTES = 128 << 20


def _load_gate_module():
    path = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/manifest_gate.py"
    spec = importlib.util.spec_from_file_location(
        "_deepseek41_manifest_gate", path,
        submodule_search_locations=[str(path.parent)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load manifest gate module at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_gate = _load_gate_module()
audit_export_manifest = _gate.audit_export_manifest


def _unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON key: {name}")
        result[name] = value
    return result


def _finite_number(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number {text}")
    return number


def _stat_identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _path_identity(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (info.st_mode, *_stat_identity(info))


def _read_snapshot(path: Path) -> bytes:
    """Read one bounded regular-file snapshot and bind it to the named path."""
    try:
        lstat_before = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{path}: export JSON cannot be read: {exc}") from exc
    if not (stat.S_ISREG(lstat_before.st_mode) or stat.S_ISLNK(lstat_before.st_mode)):
        raise ValueError(f"{path}: export JSON must be a regular file")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"{path}: export JSON cannot be read: {exc}") from exc
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{path}: export JSON must be a regular file")
        if before.st_size > MAX_EXPORT_JSON_BYTES:
            raise ValueError(f"{path}: export JSON exceeds 128 MiB")
        chunks = []
        remaining = before.st_size + 1
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        after = os.fstat(fd)
    except OSError as exc:
        raise ValueError(f"{path}: export JSON cannot be read: {exc}") from exc
    finally:
        os.close(fd)
    if len(raw) != before.st_size:
        raise ValueError(f"{path}: export JSON size changed while reading")
    if _stat_identity(before) != _stat_identity(after):
        raise ValueError(f"{path}: export JSON changed while reading")
    try:
        stat_after = os.stat(path)
        lstat_after = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{path}: export JSON changed while reading") from exc
    if not stat.S_ISREG(stat_after.st_mode) or _stat_identity(stat_after) != _stat_identity(before):
        raise ValueError(f"{path}: export JSON changed while reading")
    if _path_identity(lstat_after) != _path_identity(lstat_before):
        raise ValueError(f"{path}: export JSON changed while reading")
    if stat.S_ISREG(lstat_before.st_mode) and _stat_identity(lstat_before) != _stat_identity(before):
        raise ValueError(f"{path}: export JSON changed while reading")
    if stat.S_ISLNK(lstat_before.st_mode):
        try:
            stat_final = os.stat(path)
        except OSError as exc:
            raise ValueError(f"{path}: export JSON changed while reading") from exc
        if (
            not stat.S_ISREG(stat_final.st_mode)
            or _stat_identity(stat_final) != _stat_identity(before)
        ):
            raise ValueError(f"{path}: export JSON changed while reading")
    return raw


def read_export_json(path: Path):
    """Return the parsed document and the same raw snapshot for receipt hashing."""
    raw = _read_snapshot(path)
    data = raw
    if path.suffix == ".gz":
        with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as stream:
            data = stream.read(MAX_EXPORT_JSON_BYTES + 1)
        if len(data) > MAX_EXPORT_JSON_BYTES:
            raise ValueError(f"{path}: expanded export JSON exceeds 128 MiB")
    try:
        payload = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_fields,
                             parse_constant=_finite_number, parse_float=_finite_number)
    except RecursionError as exc:
        raise ValueError("export JSON nested too deeply") from exc
    return payload, raw


def _read_argv(path: Path):
    payload = read_export_json(path)[0]
    if isinstance(payload, dict) and "argv" in payload:
        payload = payload["argv"]
    if not isinstance(payload, list) or not all(isinstance(token, str) for token in payload):
        raise ValueError("argv file must hold a JSON list of strings or an object with argv")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--argv", type=Path, default=None,
        help="JSON list of export arguments, or an object with an argv list",
    )
    parser.add_argument(
        "--num-layers", type=int, default=_gate.DEFAULT_NUM_LAYERS,
        help="number of DeepSeek V4.1 main MoE layers in the manifest",
    )
    csf = parser.add_mutually_exclusive_group()
    csf.add_argument(
        "--csf", dest="csf", action="store_true", default=None,
        help="require CSF shadow capacities when metadata omits expert_scale_compression",
    )
    csf.add_argument(
        "--no-csf", dest="csf", action="store_false",
        help="require native shadow metadata when metadata omits expert_scale_compression",
    )
    args = parser.parse_args(argv)
    try:
        payload = read_export_json(args.manifest)[0]
        export_argv = _read_argv(args.argv) if args.argv is not None else None
        report = audit_export_manifest(
            payload, argv=export_argv, num_layers=args.num_layers,
            require_csf_capacities=args.csf,
        ).as_dict()
    except (OSError, ValueError, EOFError, zlib.error) as exc:
        print(f"manifest-gate: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

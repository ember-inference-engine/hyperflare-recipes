#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Audit exported DeepSeek V4.1 EP shadow metadata for elastic CSF exports.

The input is an exported ``inspect.json`` or ``manifest.json`` (plain or gzip)
containing parallelism metadata or ``PreparationManifest`` parameters. Both
protobuf-JSON ``key``/typed-``value`` parameters and legacy ``name``/``value``
entries are accepted. The command prints a JSON report and exits 0 when the
metadata satisfies the elastic CSF shadow contract, 1 when issues are found
(including missing signed capacities), and 2 for invalid input.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import sys
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_INPUT_BYTES = 128 << 20


def _load_audit_module():
    path = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/shadow_manifest_audit.py"
    # Resolve sibling presets without importing the ignition-backed recipe registry.
    spec = importlib.util.spec_from_file_location(
        "_deepseek41_shadow_manifest_audit", path, submodule_search_locations=[str(path.parent)]
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load shadow manifest audit module at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_audit = _load_audit_module()


def _stat_identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _path_identity(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (info.st_mode, *_stat_identity(info))


def _read_bytes(path: Path, *, metadata=False):
    try:
        lstat_before = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{path}: input cannot be read: {exc}") from exc
    if not (stat.S_ISREG(lstat_before.st_mode) or stat.S_ISLNK(lstat_before.st_mode)):
        raise ValueError(f"{path}: input must be a regular file")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"{path}: input cannot be read: {exc}") from exc
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{path}: input must be a regular file")
        size = before.st_size
        if size > MAX_INPUT_BYTES:
            raise ValueError(f"{path}: input exceeds 128 MiB")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(size + 1)
        after = os.fstat(fd)
    except OSError as exc:
        raise ValueError(f"{path}: input cannot be read: {exc}") from exc
    finally:
        os.close(fd)
    if len(raw) != size or _stat_identity(before) != _stat_identity(after):
        raise ValueError(f"{path}: input size changed while reading")
    try:
        stat_after = os.stat(path)
        lstat_after = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{path}: input size changed while reading: {exc}") from exc
    if not stat.S_ISREG(stat_after.st_mode) or _stat_identity(stat_after) != _stat_identity(before):
        raise ValueError(f"{path}: input size changed while reading")
    if _path_identity(lstat_after) != _path_identity(lstat_before):
        raise ValueError(f"{path}: input size changed while reading")
    if stat.S_ISREG(lstat_before.st_mode) and _stat_identity(lstat_before) != _stat_identity(before):
        raise ValueError(f"{path}: input size changed while reading")
    if stat.S_ISLNK(lstat_before.st_mode):
        try:
            stat_final = os.stat(path)
        except OSError as exc:
            raise ValueError(f"{path}: input size changed while reading: {exc}") from exc
        if (
            not stat.S_ISREG(stat_final.st_mode)
            or _stat_identity(stat_final) != _stat_identity(before)
        ):
            raise ValueError(f"{path}: input size changed while reading")
    if metadata and path.suffix == ".gz":
        with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as compressed:
            data = compressed.read(MAX_INPUT_BYTES + 1)
        if len(data) > MAX_INPUT_BYTES:
            raise ValueError(f"{path}: expanded metadata exceeds 128 MiB")
    else:
        data = raw
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--profile", type=Path, help="original routing profile JSON supplied to the exporter")
    parser.add_argument("--world-size", type=int, help="EP ranks for remote expert validation")
    parser.add_argument("--expert-layout", choices=["interleaved", "contiguous"])
    parser.add_argument("--num-layers", type=int, default=_audit.DEFAULT_NUM_LAYERS)
    csf = parser.add_mutually_exclusive_group()
    csf.add_argument("--csf", dest="csf", action="store_true", default=None)
    csf.add_argument("--no-csf", dest="csf", action="store_false")
    args = parser.parse_args(argv)
    try:
        payload = _audit.load_shadow_json(_read_bytes(args.metadata, metadata=True).decode("utf-8"))
        has_preparation = (
            isinstance(payload, dict)
            and isinstance(payload.get("preparation"), dict)
            and "parameters" in payload["preparation"]
        )
        if isinstance(payload, dict) and not has_preparation and not any(
            key in ("parallelism", "parallelism_ep_shadow", "parameters", "ep_shadow", "dp_ep")
            or key.startswith("ep_")
            for key in payload
        ):
            raise ValueError(
                "expected exported shadow metadata, not a routing profile; "
                "supply inspect.json or manifest.json after export"
            )
        report = _audit.audit_shadow_manifest(
            payload, num_layers=args.num_layers, require_csf_capacities=args.csf,
            profile_bytes=_read_bytes(args.profile) if args.profile is not None else None,
            world_size=args.world_size, expert_layout=args.expert_layout,
        ).as_dict()
    except (OSError, ValueError, EOFError, zlib.error) as exc:
        print(f"shadow-manifest-audit: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

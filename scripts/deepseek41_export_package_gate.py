#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Audit the final exported DeepSeek V4.1 safetensors/flare package container.

The gate reads the header, ``flare.manifest`` and ``flare.locations``. It
checks strict header JSON, header/size bounds, tensor dtype/shape/offset
contracts, overlap-free payload coverage (explicit ``align.*`` fillers are
required to cover padding), and the non-empty ``flare.manifest`` tensor.  It
can bind the raw manifest digest, emit/compare a deterministic package seal,
and extract the raw manifest bytes.  Exit 0 passes, 1 reports package issues,
2 is invalid input or an unreadable/unwritable path.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_gate_module():
    path = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/export_package_gate.py"
    spec = importlib.util.spec_from_file_location(
        "_deepseek41_export_package_gate", path,
        submodule_search_locations=[str(path.parent)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load export package gate module at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_gate = _load_gate_module()


def _read_seal(path: Path) -> dict[str, Any]:
    payload = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_gate._unique_object,
        parse_constant=_gate._reject_constant,
        parse_float=_gate._finite_float,
    )
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a package seal JSON object")
    return payload


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns


def _files(root, issues):
    files = {}
    pending = [(root, 0)]
    count = 0
    while pending:
        directory, depth = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                count += 1
                if count > 65536 or depth >= 32:
                    raise ValueError("pack tree exceeds 65536 entries or 32 path components")
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    pending.append((Path(entry.path), depth + 1))
                elif stat.S_ISREG(info.st_mode):
                    files[Path(entry.path).relative_to(root)] = _identity(info)
                else:
                    issues.append(f"not a regular file: {entry.path}")
    return files


def _publisher_digest(path, identity):
    def opener(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    with open(path, "rb", opener=opener) as stream:
        if _identity(os.fstat(stream.fileno())) != identity:
            raise ValueError("publisher.json changed after tree scan")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if _identity(path.lstat()) != identity:
            raise ValueError("publisher.json changed while hashing")
        return digest


def _check_tree(primary, entry, expected, issues):
    """Compare the export-kit hardlink pack without reading payload files."""
    root = primary.parent
    if root.is_symlink() or entry.is_symlink() or not entry.is_dir():
        raise ValueError("expected real package and core entry directories")
    if root.samefile(entry):
        raise ValueError("core entry and package must be distinct")
    source = _files(entry, issues)
    packed = _files(root, issues)
    publisher = packed.pop(Path("publisher.json"), None)
    matched = 0
    for path, identity in source.items():
        if packed.get(path) != identity:
            issues.append(f"missing or non-hardlinked payload: {path}")
        else:
            matched += 1
    for path in packed.keys() - source.keys():
        issues.append(f"unexpected package file: {path}")
    digest = None
    if publisher is None or not publisher[2]:
        issues.append("missing or empty publisher.json")
    elif publisher[2] > 1 << 20:
        issues.append("publisher.json exceeds 1 MiB")
    elif publisher in source.values() or publisher in packed.values():
        issues.append("publisher.json must not share a payload inode")
    else:
        digest = _publisher_digest(root / "publisher.json", publisher)
        if expected is not None and digest != expected:
            issues.append("publisher.json SHA-256 differs from expected digest")
    return {"hardlinked_files": matched, "entry_files": len(source), "publisher_sha256": digest}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="Exported primary safetensors/flare package")
    parser.add_argument(
        "--expected-flare-manifest-sha256",
        help="Require the raw flare.manifest tensor bytes to have this SHA-256",
    )
    parser.add_argument(
        "--expected-seal", type=Path,
        help="Compare the package seal against a previous --seal-out JSON receipt",
    )
    parser.add_argument(
        "--seal-out", type=Path,
        help="Write the deterministic package seal JSON to this new path",
    )
    parser.add_argument(
        "--extract-flare-manifest", type=Path,
        help="Write the raw flare.manifest tensor bytes to this new path",
    )
    parser.add_argument("--check-companions", action="store_true",
                        help="Resolve location tensors in sibling files and check their headers")
    parser.add_argument("--check-external-bodies", action="store_true",
                        help="Check signed child references even when no flare.body tensors are present")
    parser.add_argument("--preparation-out", type=Path, help="Write scoped inline deployment parameters as JSON")
    parser.add_argument("--deployment-id", help="Exact ID to select in a multi-deployment manifest")
    parser.add_argument("--core-entry", type=Path, help="Require an export-kit hardlink tree beside the primary")
    parser.add_argument("--expected-publisher-sha256", help="Pin the packed publisher.json bytes with --core-entry")
    args = parser.parse_args(argv)
    if args.expected_publisher_sha256 is not None and args.core_entry is None:
        parser.error("--expected-publisher-sha256 requires --core-entry")
    if args.deployment_id is not None and args.preparation_out is None:
        parser.error("--deployment-id requires --preparation-out")
    try:
        expected_seal = _read_seal(args.expected_seal) if args.expected_seal is not None else None
        if args.core_entry is not None:
            expected = _gate._normalize_sha256(args.expected_publisher_sha256, "publisher SHA-256")
            primary = args.package.lstat()
            if not stat.S_ISREG(primary.st_mode) or args.package.name == "publisher.json":
                raise ValueError("expected a regular primary package file")
            for output in (args.seal_out, args.extract_flare_manifest, args.preparation_out):
                if output and any(output.resolve().is_relative_to(root.resolve())
                                  for root in (args.package.parent, args.core_entry)):
                    raise ValueError("write receipts outside the checked trees")
        result = _gate.audit_export_package(
            args.package,
            expected_flare_manifest_sha256=args.expected_flare_manifest_sha256,
            expected_seal=expected_seal,
            retain_manifest=args.extract_flare_manifest is not None or args.preparation_out is not None,
            check_external_bodies=args.check_external_bodies,
            check_companions=args.check_companions,
        )
        report = result.as_dict()
        if result.ok and args.core_entry is not None:
            issues = report["issues"]
            report["tree"] = _check_tree(args.package, args.core_entry, expected, issues)
            final = args.package.lstat()
            if _identity(primary) != _identity(final):
                issues.append("primary changed during tree audit")
            issues.sort()
            if len(issues) > 64:
                issues[64:] = [f"{len(issues) - 64} further tree issues omitted"]
            report["ok"] = not issues
        metadata = None
        if report["ok"] and args.preparation_out is not None:
            from _deepseek41_export_package_gate.flare_manifest_wire import project_preparation

            try:
                metadata = project_preparation(result.manifest, args.deployment_id)
            except ValueError as exc:
                report.update(ok=False, issues=[f"preparation: {exc}"])
            else:
                metadata["flare_manifest_sha256"] = report["seal"]["flare_manifest_sha256"]
                report["deployment_id"] = metadata["deployment_id"]
        if report["ok"]:
            # Roll back only files exclusively created by this invocation.
            with ExitStack() as rollback:
                for path, value in ((args.preparation_out, metadata), (args.seal_out, report["seal"]),
                                    (args.extract_flare_manifest, result.manifest)):
                    if path is None:
                        continue
                    with path.open("xb") as stream:
                        rollback.callback(path.unlink)
                        if isinstance(value, bytes):
                            stream.write(value)
                        else:
                            text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
                            stream.write((text + "\n").encode("utf-8"))
                rollback.pop_all()
    except (OSError, ValueError, RecursionError) as exc:
        print(f"deepseek41-export-package-gate: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

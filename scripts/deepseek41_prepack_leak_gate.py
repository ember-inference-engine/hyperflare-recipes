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
import io
import json
import math
import os
from pathlib import Path
import stat
import sys
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_REPORT_BYTES = 128 << 20
MAX_INPUT_BYTES = MAX_REPORT_BYTES
_READ_CHUNK = 1 << 20
_IDENTITY_FIELDS = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")


def _max_report_bytes() -> int:
    return min(MAX_REPORT_BYTES, MAX_INPUT_BYTES)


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


def _reject_constant(text):
    raise ValueError(f"non-finite JSON constant {text}")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON constant {text}")
    return value


def _identity(info):
    return tuple(getattr(info, field) for field in _IDENTITY_FIELDS)


def _parse_report(raw: bytes, label: str):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label}: report is not valid UTF-8: {exc}") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_fields,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label}: invalid JSON report: {exc}") from exc
    except RecursionError as exc:
        raise ValueError(f"{label}: JSON report exceeds nesting limit: {exc}") from exc


def _read_regular_snapshot(path: Path) -> bytes:
    limit = _max_report_bytes()
    try:
        before_lstat = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not (
        stat.S_ISREG(before_lstat.st_mode) or stat.S_ISLNK(before_lstat.st_mode)
    ):
        raise ValueError(f"{path}: expected a regular file or symlink to a regular file")
    try:
        before_stat = os.stat(path)
    except OSError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not stat.S_ISREG(before_stat.st_mode):
        raise ValueError(f"{path}: expected a regular file")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    if stat.S_ISREG(before_lstat.st_mode):
        flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    try:
        before_fd = os.fstat(fd)
        if not stat.S_ISREG(before_fd.st_mode):
            raise ValueError(f"{path}: expected a regular file")
        if before_fd.st_size > limit:
            raise ValueError(
                f"{path}: report exceeds {limit}-byte limit"
            )
        if _identity(before_fd) != _identity(before_stat):
            raise ValueError(f"{path}: path changed while opening")
        chunks = []
        total = 0
        while True:
            chunk = os.read(fd, _READ_CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise ValueError(
                    f"{path}: report exceeds {limit}-byte limit"
                )
            chunks.append(chunk)
        after_fd = os.fstat(fd)
        if total != before_fd.st_size or _identity(after_fd) != _identity(before_fd):
            raise ValueError(f"{path}: file changed while reading")
    finally:
        os.close(fd)
    try:
        after_stat = os.stat(path)
        after_lstat = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{path}: path changed after reading: {exc}") from exc
    if (
        not stat.S_ISREG(after_stat.st_mode)
        or _identity(after_stat) != _identity(before_fd)
    ):
        raise ValueError(f"{path}: file changed after reading")
    if stat.S_ISLNK(before_lstat.st_mode):
        if (
            not stat.S_ISLNK(after_lstat.st_mode)
            or _identity(after_lstat) != _identity(before_lstat)
        ):
            raise ValueError(f"{path}: path changed after reading")
        try:
            after_stat_final = os.stat(path)
        except OSError as exc:
            raise ValueError(f"{path}: path changed after reading: {exc}") from exc
        if (
            not stat.S_ISREG(after_stat_final.st_mode)
            or _identity(after_stat_final) != _identity(before_fd)
        ):
            raise ValueError(f"{path}: path changed after reading")
    elif (
        not stat.S_ISREG(after_lstat.st_mode)
        or _identity(after_lstat) != _identity(before_lstat)
    ):
        raise ValueError(f"{path}: path changed after reading")
    return b"".join(chunks)


def _decompress_gzip(raw: bytes, label: str) -> bytes:
    limit = _max_report_bytes()
    chunks = []
    total = 0
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as stream:
            while True:
                chunk = stream.read(_READ_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise ValueError(
                        f"{label}: decompressed report exceeds {limit}-byte limit"
                    )
                chunks.append(chunk)
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"{label}: invalid gzip report: {exc}") from exc
    return b"".join(chunks)


def _read_stdin_report():
    limit = _max_report_bytes()
    stream = getattr(sys.stdin, "buffer", sys.stdin)
    chunks = []
    total = 0
    try:
        while True:
            chunk = stream.read(_READ_CHUNK)
            if not chunk:
                break
            if isinstance(chunk, str):
                try:
                    chunk = chunk.encode("utf-8")
                except UnicodeEncodeError as exc:
                    raise ValueError(f"stdin: report is not valid UTF-8: {exc}") from exc
            elif not isinstance(chunk, (bytes, bytearray)):
                raise ValueError("stdin: report stream must return text or bytes")
            total += len(chunk)
            if total > limit:
                raise ValueError(
                    f"stdin: report exceeds {limit}-byte limit"
                )
            chunks.append(bytes(chunk))
    except OSError as exc:
        raise ValueError(f"stdin: {exc}") from exc
    return _parse_report(b"".join(chunks), "stdin")
def _read_json(path: Path):
    path = Path(path)
    if str(path) == "-":
        return _read_stdin_report()
    raw = _read_regular_snapshot(path)
    if path.suffix == ".gz":
        raw = _decompress_gzip(raw, str(path))
    return _parse_report(raw, str(path))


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

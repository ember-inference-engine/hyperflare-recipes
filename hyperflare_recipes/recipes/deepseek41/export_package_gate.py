# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Audit the final exported safetensors/flare package container offline.

Read the primary container, not a separately exported JSON description.
The receipt binds the header and both metadata tensors, not model weights.

The audit mirrors the upstream flare container framing (``flare-payload``):
a little-endian u64 header length, a strict JSON header, and a data section
whose tensors are byte-aligned with explicit ``align.*`` filler tensors.  It
requires both payload-format-2 metadata tensors (``flare.manifest`` and
``flare.locations``), extracts the raw ``flare.manifest`` tensor digest/offset
for downstream binding, and emits a deterministic package seal receipt that
can be compared against a previously audited package.

The module uses only the Python standard library and never imports torch,
b12x, ignition, or Ember.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
from typing import Any

from .flare_manifest_wire import check_body_records, location_counts

MAX_HEADER_BYTES = 100 * 1024 * 1024
MAX_METADATA_TENSOR_BYTES = 128 * 1024 * 1024
FLARE_PACKAGE_FORMAT = "flare-payload"
SEAL_SCHEMA_VERSION = 1
SEAL_FIELDS = (
    "schema_version",
    "file_bytes",
    "header_bytes",
    "header_sha256",
    "data_bytes",
    "tensor_count",
    "aligned_tensor_count",
    "payload_covered_bytes",
    "unaccounted_payload_bytes",
    "metadata_format",
    "flare_manifest_sha256",
    "flare_locations_sha256",
    "flare_manifest_bytes",
    "flare_manifest_data_offsets",
)
SAFETENSORS_DTYPE_BYTES: Mapping[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class PackageAuditResult:
    """Machine-readable result of auditing one exported package container."""

    package: str
    issues: tuple[str, ...]
    seal: dict[str, Any] | None
    seal_matches_expected: bool | None = None
    manifest: bytes | None = field(default=None, repr=False)
    locations: dict[str, int] = field(default_factory=dict)
    bodies: dict[str, int] | None = None

    @property
    def ok(self) -> bool:
        return not self.issues

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "package": self.package,
            "issues": list(self.issues),
            "seal": self.seal,
            "seal_matches_expected": self.seal_matches_expected,
            "locations": self.locations,
            "bodies": self.bodies,
        }


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON key: {name}")
        result[name] = value
    return result


def _reject_constant(text: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {text}")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {text}")
    return value


def _is_int(value: object) -> bool:
    return type(value) is int


def _sha256_hex(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _normalize_sha256(value: str | None, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value.lower()):
        raise ValueError(f"{label} must be a 64-character hexadecimal SHA-256 digest")
    return value.lower()


def _parse_header(raw: bytes, issues: list[str]) -> dict[str, Any] | None:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        issues.append(f"header is not valid UTF-8: {exc}")
        return None
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except (ValueError, RecursionError) as exc:
        issues.append(f"invalid header JSON: {exc}")
        return None
    if not isinstance(parsed, dict):
        issues.append("header root must be a JSON object")
        return None
    return parsed


def _validate_metadata(raw: object, issues: list[str]) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in raw.items()
    ):
        issues.append("__metadata__ must be an object with string keys and values")
        return ""
    value = raw.get("format", "")
    return value if isinstance(value, str) else ""


def _validate_tensors(
    header: Mapping[str, Any],
    data_bytes: int,
    issues: list[str],
) -> tuple[list[tuple[int, int, str]], dict[str, dict[str, Any]], int]:
    spans: list[tuple[int, int, str]] = []
    metadata_entries: dict[str, dict[str, Any]] = {}
    aligned = 0
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(name, str) or not name:
            issues.append("tensor names must be non-empty strings")
            continue
        if not isinstance(entry, dict):
            issues.append(f"tensor {name}: entry must be an object")
            continue
        extra = sorted(set(entry) - {"dtype", "shape", "data_offsets"})
        missing = sorted({"dtype", "shape", "data_offsets"} - set(entry))
        if extra:
            issues.append(f"tensor {name}: unexpected fields {extra}")
        if missing:
            issues.append(f"tensor {name}: missing fields {missing}")
            continue
        dtype = entry["dtype"]
        shape = entry["shape"]
        offsets = entry["data_offsets"]
        if not isinstance(dtype, str) or dtype not in SAFETENSORS_DTYPE_BYTES:
            issues.append(f"tensor {name}: unsupported dtype {dtype!r}")
            continue
        if not isinstance(shape, list) or not all(
            _is_int(dim) and 0 <= dim < 1 << 64 for dim in shape
        ):
            issues.append(f"tensor {name}: shape must be a list of non-negative integers")
            continue
        if not (
            isinstance(offsets, list)
            and len(offsets) == 2
            and _is_int(offsets[0])
            and _is_int(offsets[1])
            and 0 <= offsets[0] <= offsets[1]
        ):
            issues.append(f"tensor {name}: data_offsets must be [start, end] with 0 <= start <= end")
            continue
        start, end = offsets
        if end > data_bytes:
            issues.append(
                f"tensor {name}: data_offsets [{start}, {end}] exceeds data section ({data_bytes} bytes)"
            )
            continue
        expected = 0 if 0 in shape else SAFETENSORS_DTYPE_BYTES[dtype]
        for dim in shape:
            expected *= dim
            if expected > end - start:
                break
        if end - start != expected:
            issues.append(
                f"tensor {name}: byte length {end - start} does not match dtype {dtype} "
                f"and shape {shape}"
            )
            continue
        spans.append((start, end, name))
        if name.startswith("align."):
            if dtype != "U8" or len(shape) != 1:
                issues.append(f"tensor {name}: alignment filler must be a U8 vector")
            aligned += 1
        if name in ("flare.manifest", "flare.locations"):
            metadata_entries[name] = entry
    return spans, metadata_entries, aligned


def _coverage_issues(
    spans: list[tuple[int, int, str]],
    data_bytes: int,
    issues: list[str],
) -> tuple[int, int]:
    spans.sort()
    cursor = 0
    covered = 0
    for start, end, name in spans:
        if start < cursor:
            issues.append(f"tensor {name}: data_offsets [{start}, {end}] overlaps previous tensor")
        elif start > cursor:
            issues.append(
                f"payload gap [{cursor}, {start}) ({start - cursor} bytes) is not covered by any tensor"
            )
        clipped_start = max(start, cursor)
        if end > clipped_start:
            covered += end - clipped_start
        cursor = max(cursor, end)
    if cursor < data_bytes:
        issues.append(
            f"trailing payload bytes [{cursor}, {data_bytes}) ({data_bytes - cursor} bytes) "
            "are not covered by any tensor"
        )
    return covered, max(0, data_bytes - covered)


def _validate_expected_seal(expected: object) -> dict[str, Any]:
    if not isinstance(expected, Mapping):
        raise ValueError("expected seal must be a JSON object")
    keys = set(expected)
    missing = [name for name in SEAL_FIELDS if name not in keys]
    extra = sorted(keys - set(SEAL_FIELDS))
    if missing or extra:
        raise ValueError(f"expected seal fields mismatch (missing={missing}, extra={extra})")
    if expected["schema_version"] != SEAL_SCHEMA_VERSION or not _is_int(expected["schema_version"]):
        raise ValueError(
            f"expected seal schema_version must be {SEAL_SCHEMA_VERSION}, "
            f"got {expected['schema_version']!r}"
        )
    for name in (
        "file_bytes",
        "header_bytes",
        "data_bytes",
        "tensor_count",
        "aligned_tensor_count",
        "payload_covered_bytes",
        "unaccounted_payload_bytes",
        "flare_manifest_bytes",
    ):
        value = expected[name]
        if not _is_int(value) or value < 0:
            raise ValueError(f"expected seal {name} must be a non-negative integer")
    for name in ("header_sha256", "flare_manifest_sha256", "flare_locations_sha256"):
        if not isinstance(expected[name], str) or not _HEX64_RE.fullmatch(expected[name]):
            raise ValueError(f"expected seal {name} must be a 64-character lowercase SHA-256")
    offsets = expected["flare_manifest_data_offsets"]
    if not (
        isinstance(offsets, list)
        and len(offsets) == 2
        and all(_is_int(item) and item >= 0 for item in offsets)
        and offsets[0] <= offsets[1]
    ):
        raise ValueError("expected seal flare_manifest_data_offsets must be [start, end]")
    if not isinstance(expected["metadata_format"], str):
        raise ValueError("expected seal metadata_format must be a string")
    return dict(expected)


def _seal_mismatches(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> list[str]:
    issues: list[str] = []
    for name in SEAL_FIELDS:
        if actual[name] != expected[name]:
            issues.append(
                f"package seal mismatch {name}: expected {expected[name]!r}, got {actual[name]!r}"
            )
    return issues


def _metadata_digest(stream, offset, size, *, retain=False):
    stream.seek(offset)
    if retain:
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError("truncated metadata tensor")
        return _sha256_hex(raw), raw
    digest = hashlib.sha256()
    while size:
        chunk = stream.read(min(size, 1 << 20))
        if not chunk:
            raise ValueError("truncated metadata tensor")
        digest.update(chunk)
        size -= len(chunk)
    return digest.hexdigest(), None


def audit_export_package(
    package: str | Path,
    *,
    expected_flare_manifest_sha256: str | None = None,
    expected_seal: Mapping[str, Any] | None = None,
    retain_manifest: bool = False,
    check_external_bodies: bool = False,
    check_companions: bool = False,
) -> PackageAuditResult:
    """Audit one exported primary ``*.safetensors`` package container.

    ``expected_flare_manifest_sha256`` binds the raw protobuf ``flare.manifest``
    bytes to an independently audited digest.  ``expected_seal`` compares the
    deterministic package seal against a previous report's ``seal`` mapping.
    """
    package_path = Path(package).expanduser()
    expected_hash = _normalize_sha256(
        expected_flare_manifest_sha256, "expected flare.manifest SHA-256",
    )
    expected = _validate_expected_seal(expected_seal) if expected_seal is not None else None
    issues: list[str] = []
    locations = {}
    bodies = {}
    with package_path.open("rb") as stream:
        initial = os.fstat(stream.fileno())
        seal, raw_manifest = _read_package(stream, initial.st_size, issues, retain_manifest, locations,
                                           check_external_bodies, bodies, package_path.parent if check_companions else None)
        final = os.fstat(stream.fileno())
        if (initial.st_size, initial.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
            issues.append("package changed while reading metadata")
    if seal is not None and expected_hash is not None and seal["flare_manifest_sha256"] != expected_hash:
        issues.append(f"flare.manifest sha256 {seal['flare_manifest_sha256']} does not match expected {expected_hash}")
    matched = None
    if expected is not None:
        mismatches = (_seal_mismatches(seal, expected) if seal is not None
                      else ["package seal unavailable; expected seal cannot be compared"])
        issues.extend(mismatches)
        matched = not mismatches
    return PackageAuditResult(str(package_path), tuple(issues), seal, matched,
                              raw_manifest if retain_manifest and not issues else None, locations, bodies or None)


def _read_header(stream, file_bytes, issues):
    prefix = stream.read(8)
    if len(prefix) != 8:
        issues.append("truncated package header length")
        return None, None
    header_len = struct.unpack("<Q", prefix)[0]
    if not 0 < header_len <= MAX_HEADER_BYTES or 8 + header_len > file_bytes:
        issues.append(f"invalid header length {header_len} for {file_bytes} bytes")
        return None, None
    raw = stream.read(header_len)
    if len(raw) != header_len:
        issues.append("truncated package header")
        return None, None
    return _parse_header(raw, issues), raw


def _check_companion(root, parts, tensors):
    # Resolve each validated component relative to the open parent, without
    # following directory symlinks or blocking on a FIFO at the leaf.
    with ExitStack() as stack:
        parent = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, parent)
        for part in parts[:-1]:
            parent = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            stack.callback(os.close, parent)
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        stack.callback(os.close, fd)
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("expected a regular file")
        issues = []
        with open(fd, "rb", buffering=0, closefd=False) as stream:
            header, raw = _read_header(stream, before.st_size, issues)
        after = os.fstat(fd)
        if before.st_ctime_ns != after.st_ctime_ns:
            raise ValueError("file changed while reading header")
    if header is not None:
        size = before.st_size - 8 - len(raw)
        spans, _, _ = _validate_tensors(header, size, issues)
        _coverage_issues(spans, size, issues)
    if issues:
        raise ValueError(issues[0])
    for tensor in tensors:
        if tensor == "__metadata__" or tensor not in header:
            raise ValueError(f"missing tensor {tensor!r}")
        start, end = header[tensor]["data_offsets"]
        if start == end:
            raise ValueError(f"empty tensor {tensor!r}")
    return before.st_size


def _read_package(stream, file_bytes, issues, retain_manifest, locations, check_external_bodies, bodies, root):
    header, header_raw = _read_header(stream, file_bytes, issues)
    if header is None:
        return None, None
    header_len = len(header_raw)
    data_start = 8 + header_len
    data_bytes = file_bytes - data_start
    metadata_format = _validate_metadata(header.get("__metadata__"), issues)
    if metadata_format != FLARE_PACKAGE_FORMAT:
        issues.append(f"__metadata__.format must be {FLARE_PACKAGE_FORMAT!r}, got {metadata_format!r}")
    spans, entries, aligned = _validate_tensors(header, data_bytes, issues)
    covered, unaccounted = _coverage_issues(spans, data_bytes, issues)
    for name in ("flare.manifest", "flare.locations"):
        if name not in entries:
            issues.append(f"missing required {name} tensor")
            continue
        entry = entries[name]
        start, end = entry["data_offsets"]
        if entry["dtype"] != "U8":
            issues.append(f"{name} must have dtype 'U8', got {entry['dtype']!r}")
        if end == start:
            issues.append(f"{name} tensor must be non-empty")
        elif end - start > MAX_METADATA_TENSOR_BYTES:
            issues.append(f"{name} tensor length {end - start} exceeds {MAX_METADATA_TENSOR_BYTES}-byte metadata read bound")
    if issues:
        return None, None

    start, end = entries["flare.locations"]["data_offsets"]
    locations_sha, table = _metadata_digest(stream, data_start + start, end - start, retain=True)
    try:
        companions = {} if root is not None else None
        locations.update(location_counts(table, header, companions=companions))
    except ValueError as exc:
        issues.append(f"flare.locations: {exc}")
        return None, None
    del table
    if companions is not None:
        total = 0
        for parts, tensors in companions.items():
            try:
                total += _check_companion(root, parts, tensors)
            except (ValueError, OSError) as exc:
                issues.append(f"companion {'/'.join(parts)}: {exc}")
                return None, None
        locations.update(companion_files=len(companions), companion_file_bytes=total)
    start, end = entries["flare.manifest"]["data_offsets"]
    check_bodies = check_external_bodies or any(name.startswith("flare.body.") for name in header)
    manifest_sha, raw = _metadata_digest(stream, data_start + start, end - start, retain=retain_manifest or check_bodies)
    if check_bodies:
        verified = set()

        def check_frame(digest, size):
            name = "flare.body." + digest
            tensor = header.get(name)
            if tensor is None or tensor["dtype"] != "U8" or tensor["shape"] != [size]:
                raise ValueError(f"missing or invalid {name}: expected U8[{size}]")
            if name not in verified:
                offset = data_start + tensor["data_offsets"][0]
                if _metadata_digest(stream, offset, size)[0] != digest:
                    raise ValueError(f"{name}: compressed SHA-256 mismatch")
                verified.add(name)

        try:
            bodies.update(check_body_records(raw, check_frame, MAX_METADATA_TENSOR_BYTES))
        except ValueError as exc:
            issues.append(f"flare.manifest: {exc}")
            return None, None
    return {
        "schema_version": SEAL_SCHEMA_VERSION,
        "file_bytes": file_bytes,
        "header_bytes": header_len,
        "header_sha256": _sha256_hex(header_raw),
        "data_bytes": data_bytes,
        "tensor_count": len(spans),
        "aligned_tensor_count": aligned,
        "payload_covered_bytes": covered,
        "unaccounted_payload_bytes": unaccounted,
        "metadata_format": metadata_format,
        "flare_manifest_sha256": manifest_sha,
        "flare_locations_sha256": locations_sha,
        "flare_manifest_bytes": end - start,
        "flare_manifest_data_offsets": [start, end],
    }, raw

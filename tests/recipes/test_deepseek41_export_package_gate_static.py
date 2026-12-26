# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contract tests for the final export package container gate."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/export_package_gate.py"
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_export_package_gate.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_export_package_gate_test", MODULE_PATH,
    submodule_search_locations=[str(MODULE_PATH.parent)],
)
assert _SPEC is not None and _SPEC.loader is not None
gate = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = gate
_SPEC.loader.exec_module(gate)


def _entry(dtype: str, shape: list[int], start: int, end: int) -> dict:
    return {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}


def _valid_parts(
    manifest: bytes = b"protobuf-flare-manifest-bytes",
    locations: bytes = b"\x08\x02\x12\x2d\x0a\x20" + bytes(32) + b"\x1a\x09tokenizer",
    *,
    include_manifest: bool = True,
    include_locations: bool = True,
    manifest_dtype: str = "U8",
    locations_dtype: str = "U8",
    align: int = 4096,
) -> tuple[dict, bytes]:
    entries: dict[str, dict] = {}
    payload = bytearray()
    cursor = 0
    if include_manifest:
        entries["flare.manifest"] = _entry(
            manifest_dtype, [len(manifest)], 0, len(manifest),
        )
        payload += manifest
        cursor = len(manifest)
    if include_locations:
        entries["flare.locations"] = _entry(
            locations_dtype, [len(locations)], cursor, cursor + len(locations),
        )
        payload += locations
        cursor += len(locations)
    pad = (-cursor) % align
    if pad:
        entries["align.000000"] = _entry("U8", [pad], cursor, cursor + pad)
        payload += b"\0" * pad
        cursor += pad
    tokenizer = b"tokenizer-bytes"
    entries["tokenizer"] = _entry("U8", [len(tokenizer)], cursor, cursor + len(tokenizer))
    payload += tokenizer
    return entries, bytes(payload)


def _write_package(
    path: Path,
    entries: dict[str, dict],
    payload: bytes,
    *,
    metadata: object = {"format": "flare-payload"},
    raw_header: bytes | None = None,
    prefix_override: bytes | None = None,
    trailing: bytes = b"",
) -> None:
    if raw_header is None:
        header: dict[str, object] = {}
        if metadata is not None:
            header["__metadata__"] = metadata
        header.update(entries)
        raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    prefix = prefix_override if prefix_override is not None else struct.pack("<Q", len(raw_header))
    path.write_bytes(prefix + raw_header + payload + trailing)


def message(field, data):
    size = len(data)
    length = bytes([size]) if size < 128 else bytes([128 | (size & 127), size >> 7])
    return bytes([field * 8 + 2]) + length + data


def parameter(key, scope, value):
    return message(8, message(1, key) + bytes([16, scope]) + message(3, value))


def envelope(*deployments):
    identity = message(2, b"p" * 32)
    header = b"\x08\x02" + identity
    commitments = []
    records = []
    for index, (name, params) in enumerate(deployments):
        rank = message(2, name)
        rank_commit = message(2, hashlib.sha256(rank).digest())
        body = message(1, name) + message(9, rank_commit) + message(10, params)
        commitments.append(message(10, message(1, name) + message(2, hashlib.sha256(body).digest())))
        records.append(message(6, bytes([8, index]) + message(2, body) + message(3, b"d" * 64)))
        records.append(message(7, bytes([8, index]) + message(3, rank) + message(4, b"r" * 64)))
    return (header + message(3, b"s" * 32) + message(4, header + b"".join(commitments))
            + message(5, b"x" * 64) + b"".join(records))


class ExportPackageGateTests(unittest.TestCase):
    def test_inline_preparation_from_selected_sealed_bytes(self):

        mode = parameter(b"dp_ep", 1, b"\x08\x01")
        capacities = parameter(b"ep_shadow_layer_experts", 3, message(6, message(1, b"\x18\x02")))
        first = envelope((b"first", mode))
        both = envelope((b"first", mode), (b"second", mode + capacities))
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "model.safetensors"
            out = Path(tmp) / "params.json"
            seal = Path(tmp) / "seal.json"

            def run(raw, *extra):
                _write_package(package, *_valid_parts(raw))
                return subprocess.run(
                    [sys.executable, SCRIPT_PATH, package, "--preparation-out", out, "--seal-out", seal, *extra],
                    capture_output=True, text=True,
                )

            rank = message(7, b"\x08\x00" + message(3, message(2, b"first")) + message(4, b"r" * 64))
            bare = message(6, message(2, message(1, b"first") + message(10, mode)))
            for raw in (both, bare, first.removesuffix(rank), first + rank,
                        first.replace(b"dp_ep", b"other"), first.replace(rank, rank.replace(b"first", b"wrong")),
                        first.replace(b"\x08\x02", b"\x08\x01", 1), first.replace(message(5, b"x" * 64), b""),
                        first.replace(message(3, b"s" * 32), message(3, b"s" * 31)),
                        envelope((b"first", b"")), envelope((b"first", mode + mode)),
                        envelope((b"first", parameter(b"x", 1, b"\x08\x01\x18\x01"))),
                        envelope((b"first", parameter(b"x", 5, b"\x08\x01"))),
                        message(6, message(4, b"external")), first[:-1], b"\x80" * 10):
                result = run(raw)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertFalse(json.loads(result.stdout)["ok"])
                self.assertFalse(out.exists() or seal.exists())
            seal.write_text("existing")
            self.assertEqual(run(first).returncode, 2)
            self.assertEqual(seal.read_text(), "existing")
            self.assertFalse(out.exists())
            seal.unlink()
            self.assertEqual(run(first, "--extract-flare-manifest", out).returncode, 2)
            self.assertFalse(out.exists() or seal.exists())
            raw = both
            result = run(raw, "--deployment-id", "second")
            self.assertEqual(result.returncode, 0, result.stderr)
            metadata = json.loads(out.read_text())
            self.assertEqual(metadata["deployment_index"], 1)
            self.assertEqual(metadata["flare_manifest_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(metadata["parameters"], [
                {"key": "dp_ep", "scope": 1, "value": {"bool_value": True}},
                {"key": "ep_shadow_layer_experts", "scope": 3,
                 "value": {"list_value": {"values": [{"uint_value": 2}]}}},
            ])
            self.assertEqual(run(first).returncode, 2)
            self.assertEqual(json.loads(out.read_text()), metadata)

    def test_valid_aligned_package_reports_seal_and_extracts_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = b"protobuf-flare-manifest-bytes"
            entries, payload = _valid_parts(manifest)
            package = Path(tmp) / "model.safetensors"
            _write_package(package, entries, payload)
            report = gate.audit_export_package(package)
            self.assertTrue(report.ok, report.issues)
            self.assertEqual(report.seal["schema_version"], 1)
            self.assertEqual(report.seal["metadata_format"], "flare-payload")
            self.assertEqual(report.seal["tensor_count"], 4)
            self.assertEqual(report.seal["aligned_tensor_count"], 1)
            self.assertEqual(report.seal["payload_covered_bytes"], len(payload))
            self.assertEqual(report.seal["unaccounted_payload_bytes"], 0)
            self.assertEqual(report.seal["flare_manifest_bytes"], len(manifest))
            self.assertEqual(
                report.seal["flare_manifest_sha256"], hashlib.sha256(manifest).hexdigest(),
            )
            self.assertEqual(report.seal["flare_manifest_data_offsets"], [0, len(manifest)])
            self.assertIsNone(report.manifest)
            self.assertEqual(gate.audit_export_package(package, retain_manifest=True).manifest, manifest)
            self.assertIsNone(report.seal_matches_expected)

    def test_alignment_filler_is_a_byte_vector_even_when_spans_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "model.safetensors"
            entries, payload = _valid_parts()
            pad = entries["align.000000"]
            size, = pad["shape"]
            for dtype, shape in (("I8", [size]), ("U8", [1, size])):
                pad.update(dtype=dtype, shape=shape)
                _write_package(package, entries, payload)
                report = gate.audit_export_package(package)
                self.assertFalse(report.ok)
                self.assertIn("alignment filler", report.issues[0])

    def test_valid_contiguous_package_without_align_filler_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            entries, payload = _valid_parts(align=1)
            package = Path(tmp) / "model.safetensors"
            _write_package(package, entries, payload)
            report = gate.audit_export_package(package)
            self.assertTrue(report.ok, report.issues)
            self.assertEqual(report.seal["aligned_tensor_count"], 0)
            self.assertEqual(report.seal["payload_covered_bytes"], len(payload))

    def test_missing_empty_or_wrong_dtype_manifest_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries, payload = _valid_parts(include_manifest=False)
            missing = root / "missing.safetensors"
            _write_package(missing, entries, payload)
            report = gate.audit_export_package(missing)
            self.assertFalse(report.ok)
            self.assertIn("missing required flare.manifest tensor", report.issues)

            entries, payload = _valid_parts(b"")
            empty = root / "empty.safetensors"
            _write_package(empty, entries, payload)
            report = gate.audit_export_package(empty)
            self.assertFalse(report.ok)
            self.assertTrue(any("must be non-empty" in issue for issue in report.issues))

            entries, payload = _valid_parts(b"abcd")
            entries["flare.manifest"] = _entry("F32", [1], 0, 4)
            wrong = root / "wrong.safetensors"
            _write_package(wrong, entries, payload)
            report = gate.audit_export_package(wrong)
            self.assertFalse(report.ok)
            self.assertTrue(any("flare.manifest must have dtype 'U8'" in issue for issue in report.issues))

    def test_missing_empty_or_wrong_dtype_locations_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries, payload = _valid_parts(include_locations=False)
            missing = root / "missing.safetensors"
            _write_package(missing, entries, payload)
            report = gate.audit_export_package(missing)
            self.assertFalse(report.ok)
            self.assertIn("missing required flare.locations tensor", report.issues)

            entries, payload = _valid_parts(locations=b"")
            empty = root / "empty.safetensors"
            _write_package(empty, entries, payload)
            report = gate.audit_export_package(empty)
            self.assertFalse(report.ok)
            self.assertTrue(any("flare.locations tensor must be non-empty" in issue for issue in report.issues))

            entries, payload = _valid_parts(b"manifest", b"abcd")
            entries["flare.locations"] = _entry("F32", [1], 8, 12)
            wrong = root / "wrong.safetensors"
            _write_package(wrong, entries, payload)
            report = gate.audit_export_package(wrong)
            self.assertFalse(report.ok)
            self.assertTrue(any("flare.locations must have dtype 'U8'" in issue for issue in report.issues))

    def test_external_frames_bound_to_signed_children(self):
        frame = b"stored bytes"
        name = "flare.body." + hashlib.sha256(frame).hexdigest()
        digest = message(1, hashlib.sha256(frame).digest())
        ref = digest + bytes([16, len(frame), 24, 42])
        child = message(4, ref)
        rank = message(7, message(3, b"rank"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"

            def audit(record, payload=frame, shape=None, dtype="U8", ranks=rank):
                entries, data = _valid_parts(message(6, record) + ranks)
                if payload:
                    entries[name] = _entry(dtype, shape or [len(payload)], len(data), len(data) + len(payload))
                _write_package(path, entries, data + payload)
                return gate.audit_export_package(path, check_external_bodies=True)

            result = audit(child)
            self.assertTrue(result.ok, result.issues)
            self.assertIsNone(result.manifest)
            self.assertEqual(result.bodies, {"deployments": 1, "ranks": 1, "external": 1,
                                            "stored_external_bytes": 12, "declared_decoded_bytes": 46})
            for bad in (child * 2, child + message(2, b"inline"), b"", message(4, ref + digest),
                        message(4, ref[:-1] + b"\x00"), message(4, ref[1:])):
                self.assertFalse(audit(bad).ok)
            self.assertFalse(audit(child, shape=[2, 6]).ok)
            self.assertFalse(audit(child, dtype="I8").ok)
            self.assertFalse(audit(child, payload=b"short").ok)
            self.assertFalse(audit(child, payload=frame[::-1]).ok)
            self.assertIn("compressed SHA-256 mismatch", str(gate.audit_export_package(path).issues))
            self.assertFalse(audit(child, payload=b"").ok)
            proc = subprocess.run([sys.executable, SCRIPT_PATH, path, "--check-external-bodies"],
                                  text=True, capture_output=True)
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertIn(name, proc.stdout)
            big = ref[:-1] + b"\x80\x80\x80\x40"  # 128 MiB
            ranks = [message(7, bytes([16, i]) + message(5, big)) for i in range(8)]
            self.assertTrue(audit(message(4, big), ranks=b"".join(ranks[:7])).ok)
            self.assertIn("aggregate", str(audit(message(4, big), ranks=b"".join(ranks)).issues))
            self.assertFalse(audit(message(4, big[:-1] + b"\x41")).ok)

    def test_location_version_ids_paths_and_primary_resolution(self):
        def item(name=b"tokenizer", file=b"", key=b"a" * 32):
            entry = (bytes([10, len(key)]) + key + bytes([18, len(file)]) + file
                     + bytes([26, len(name)]) + name)
            return bytes([18, len(entry)]) + entry

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            primary = item()
            valid = b"\x08\x02" + primary
            for invalid in (b"\x08\x01" + primary, b"\x08\x82\x00" + primary,
                            b"\x88\x00\x02" + primary,
                            valid + primary, valid[:-1], valid + b"\x1a\x01\x7f",
                            b"\x0d" + struct.pack("<I", 2) + primary, b"\x09" + struct.pack("<Q", 2) + primary,
                            b"\x08\x02" + item(key=b"short"), b"\x08\x02" + item(name=b"missing"),
                            b"\x08\x02" + item(file=b"foo/../x"), b"\x08\x02" + item(name=b"a\n")):
                _write_package(path, *_valid_parts(locations=invalid))
                result = gate.audit_export_package(path, retain_manifest=True)
                self.assertFalse(result.ok)
                self.assertIn("flare.locations", result.issues[0])
                self.assertIsNone(result.manifest)
            table = valid + item(b"weight", b"shard/part.safetensors", b"b" * 32)
            _write_package(path, *_valid_parts(locations=table))
            result = gate.audit_export_package(path)
            self.assertTrue(result.ok, result.issues)
            self.assertEqual(result.locations, {"primary": 1, "external": 1})
            table += item(b"bias", b"shard/part.safetensors", b"c" * 32)
            _write_package(path, *_valid_parts(locations=table))
            def check():
                return gate.audit_export_package(path, check_companions=True)
            self.assertFalse(check().ok)
            directory = path.parent / "shard"
            directory.mkdir()
            part = directory / "part.safetensors"
            entries = {"weight": _entry("U8", [3], 0, 3), "bias": _entry("U8", [1], 3, 4)}
            _write_package(part, entries, b"abcd", metadata=None)
            result = check()
            self.assertTrue(result.ok, result.issues)
            self.assertEqual(result.locations, {"primary": 1, "external": 2, "companion_files": 1,
                                                "companion_file_bytes": part.stat().st_size})
            cmd = [sys.executable, SCRIPT_PATH, path, "--check-companions"]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            real = directory.rename(path.parent / "real")
            directory.symlink_to(real, target_is_directory=True)
            self.assertFalse(check().ok)
            directory.unlink()
            directory.mkdir()
            part.symlink_to(real / part.name)
            self.assertFalse(check().ok)
            part.unlink()
            _write_package(part, entries, b"abc", metadata=None)
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 1)
            for bad in ({"weight": entries["weight"]}, dict(entries, bias=_entry("U8", [0], 3, 3))):
                _write_package(part, bad, b"abc", metadata=None)
                self.assertFalse(check().ok)
                self.assertTrue(gate.audit_export_package(path).ok)

    def test_companion_path_replacement_and_identity_change_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "shard"
            directory.mkdir()
            part = directory / "part.safetensors"
            _write_package(part, {"weight": _entry("U8", [3], 0, 3)}, b"abc", metadata=None)
            real_read_header = gate._read_header
            replaced = []

            def swapping_read_header(stream, file_bytes, issues):
                header, raw = real_read_header(stream, file_bytes, issues)
                if not replaced:
                    replaced.append(True)
                    other = directory / "other.safetensors"
                    _write_package(other, {"weight": _entry("U8", [1], 0, 1)}, b"x", metadata=None)
                    os.replace(other, part)
                return header, raw

            with mock.patch.object(gate, "_read_header", side_effect=swapping_read_header):
                with self.assertRaisesRegex(ValueError, "file changed while reading header"):
                    gate._check_companion(root, ("shard", "part.safetensors"), ("weight",))
            self.assertTrue(replaced)

            _write_package(part, {"weight": _entry("U8", [3], 0, 3)}, b"abc", metadata=None)
            real_fstat = os.fstat
            calls = []

            def unstable_fstat(fd):
                info = real_fstat(fd)
                calls.append(info)
                return SimpleNamespace(
                    st_mode=info.st_mode,
                    st_dev=info.st_dev,
                    st_ino=info.st_ino,
                    st_size=info.st_size,
                    st_mtime_ns=info.st_mtime_ns + (1 if len(calls) == 2 else 0),
                    st_ctime_ns=info.st_ctime_ns,
                )

            with mock.patch.object(gate.os, "fstat", side_effect=unstable_fstat):
                with self.assertRaisesRegex(ValueError, "file changed while reading header"):
                    gate._check_companion(root, ("shard", "part.safetensors"), ("weight",))

    def test_metadata_tensor_read_bounds_checked_before_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            size = gate.MAX_METADATA_TENSOR_BYTES + 1
            entries = {"flare.manifest": _entry("U8", [size], 0, size),
                       "flare.locations": _entry("U8", [size], size, 2 * size)}
            package = Path(tmp) / "oversize.safetensors"
            _write_package(package, entries, b"")
            with package.open("r+b") as stream:
                stream.truncate(package.stat().st_size + 2 * size)
            report = gate.audit_export_package(package, retain_manifest=True)
            self.assertIsNone(report.manifest)
            for name in entries:
                self.assertTrue(any(f"{name} tensor length {size} exceeds" in issue for issue in report.issues))

    def test_duplicate_json_keys_and_non_finite_constants_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            duplicate = root / "duplicate.safetensors"
            raw = (
                b'{"__metadata__":{"format":"flare-payload"},'
                b'"flare.manifest":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},'
                b'"flare.manifest":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
            )
            _write_package(duplicate, {}, b"x", raw_header=raw)
            report = gate.audit_export_package(duplicate)
            self.assertFalse(report.ok)
            self.assertTrue(any("duplicate JSON key: flare.manifest" in issue for issue in report.issues))

            nonfinite = root / "nonfinite.safetensors"
            raw = (
                b'{"__metadata__":{"format":"flare-payload"},'
                b'"flare.manifest":{"dtype":"U8","shape":[NaN],"data_offsets":[0,1]}}'
            )
            _write_package(nonfinite, {}, b"x", raw_header=raw)
            report = gate.audit_export_package(nonfinite)
            self.assertFalse(report.ok)
            self.assertTrue(any("invalid header JSON" in issue for issue in report.issues))

    def test_header_length_and_truncation_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = {
                "short": b"\x01\x02\x03",
                "zero": struct.pack("<Q", 0),
                "huge": struct.pack("<Q", gate.MAX_HEADER_BYTES + 1),
                "beyond": struct.pack("<Q", 100) + b"{}",
            }
            for name, raw in cases.items():
                path = root / f"{name}.safetensors"
                path.write_bytes(raw)
                report = gate.audit_export_package(path)
                self.assertFalse(report.ok, name)
                self.assertTrue(report.issues, name)

    def test_invalid_tensor_fields_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries, payload = _valid_parts()
            cases = {
                "bad_dtype": {"bad": _entry("FP4", [4], 0, 4)},
                "bad_shape_negative": {"bad": _entry("U8", [-1], 0, 1)},
                "bad_shape_bool": {"bad": _entry("U8", [True], 0, 1)},
                "bad_offsets_bool": {"bad": _entry("U8", [1], True, 1)},
                "bad_offsets_order": {"bad": _entry("U8", [1], 2, 1)},
                "bad_offsets_bounds": {"bad": _entry("U8", [999], 0, 999)},
                "bad_byte_length": {"bad": _entry("U8", [4], 0, 2)},
                "bad_extra_field": {"bad": {**_entry("U8", [2], 0, 2), "extra": 1}},
                "bad_missing_field": {"bad": {"dtype": "U8", "shape": [2]}},
            }
            for name, extra in cases.items():
                path = root / f"{name}.safetensors"
                _write_package(path, {**entries, **extra}, payload)
                report = gate.audit_export_package(path)
                self.assertFalse(report.ok, name)
                self.assertTrue(any("bad" in issue for issue in report.issues), (name, report.issues))

    def test_overlap_gap_and_trailing_payload_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries, payload = _valid_parts()
            overlap_entries = dict(entries)
            overlap_entries["overlap"] = _entry("U8", [2], 0, 2)
            overlap = root / "overlap.safetensors"
            _write_package(overlap, overlap_entries, payload)
            report = gate.audit_export_package(overlap)
            self.assertFalse(report.ok)
            self.assertTrue(any("overlaps previous tensor" in issue for issue in report.issues))

            gap_entries = {key: value for key, value in entries.items() if key != "align.000000"}
            gap = root / "gap.safetensors"
            _write_package(gap, gap_entries, payload)
            report = gate.audit_export_package(gap)
            self.assertFalse(report.ok)
            start, end = entries["align.000000"]["data_offsets"]
            self.assertIn(f"payload gap [{start}, {end}) ({end - start} bytes) is not covered by any tensor",
                          report.issues)
            self.assertIsNone(report.seal)

            trailing = root / "trailing.safetensors"
            _write_package(trailing, entries, payload, trailing=b"stale-bytes")
            report = gate.audit_export_package(trailing)
            self.assertFalse(report.ok)
            self.assertTrue(any("trailing payload bytes" in issue for issue in report.issues))

    def test_metadata_format_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries, payload = _valid_parts()
            for name, metadata in {
                "missing": None,
                "wrong": {"format": "something-else"},
                "non_string": {"format": 4},
            }.items():
                path = root / f"{name}.safetensors"
                _write_package(path, entries, payload, metadata=metadata)
                report = gate.audit_export_package(path)
                self.assertFalse(report.ok, name)
                self.assertTrue(
                    any("__metadata__" in issue for issue in report.issues), (name, report.issues),
                )

    def test_expected_manifest_digest_binding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = b"protobuf-flare-manifest-bytes"
            entries, payload = _valid_parts(manifest)
            package = Path(tmp) / "model.safetensors"
            _write_package(package, entries, payload)
            digest = hashlib.sha256(manifest).hexdigest()
            self.assertTrue(gate.audit_export_package(
                package, expected_flare_manifest_sha256=digest.upper(),
            ).ok)
            mismatch = gate.audit_export_package(
                package, expected_flare_manifest_sha256="0" * 64,
            )
            self.assertFalse(mismatch.ok)
            self.assertTrue(any("does not match expected" in issue for issue in mismatch.issues))
            with self.assertRaises(ValueError):
                gate.audit_export_package(package, expected_flare_manifest_sha256="short")

    def test_seal_round_trip_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries, payload = _valid_parts()
            package = root / "model.safetensors"
            _write_package(package, entries, payload)
            baseline = gate.audit_export_package(package)
            matched = gate.audit_export_package(package, expected_seal=baseline.seal)
            self.assertTrue(matched.ok, matched.issues)
            self.assertTrue(matched.seal_matches_expected)

            changed = root / "changed.safetensors"
            _write_package(changed, entries, payload, trailing=b"x")
            mismatch = gate.audit_export_package(changed, expected_seal=baseline.seal)
            self.assertFalse(mismatch.ok)
            self.assertFalse(mismatch.seal_matches_expected)
            self.assertIsNone(mismatch.seal)
            start = entries["flare.locations"]["data_offsets"][0] + 6  # change the ID, not wire framing
            _write_package(changed, entries, payload[:start] + b"X" + payload[start + 1:])
            mismatch = gate.audit_export_package(changed, expected_seal=baseline.seal, retain_manifest=True)
            self.assertFalse(mismatch.ok)
            self.assertIsNone(mismatch.manifest)
            self.assertTrue(any("package seal mismatch flare_locations_sha256" in issue for issue in mismatch.issues))

            bad = dict(baseline.seal)
            bad.pop("header_sha256")
            with self.assertRaises(ValueError):
                gate.audit_export_package(package, expected_seal=bad)
            bad = dict(baseline.seal, extra="field")
            with self.assertRaises(ValueError):
                gate.audit_export_package(package, expected_seal=bad)

    def test_hardlink_pack_binds_files_and_publisher_before_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry, package = root / "core", root / "pack"
            for folder in (entry, package):
                (folder / "nested").mkdir(parents=True)
            _write_package(entry / "model.safetensors", *_valid_parts(b"manifest"))
            primary = package / "model.safetensors"
            primary.hardlink_to(entry / primary.name)
            source = entry / "nested/publisher.json"
            source.write_bytes(b"payload")
            target = package / "nested/publisher.json"
            target.hardlink_to(source)
            publisher = package / "publisher.json"
            publisher.write_bytes(b"{}")
            digest = hashlib.sha256(b"{}").hexdigest()
            seal = root / "seal"
            def run(code, *extra):
                proc = subprocess.run([sys.executable, SCRIPT_PATH, primary, "--core-entry", entry,
                                       *extra], text=True, capture_output=True)
                self.assertEqual(proc.returncode, code, proc.stderr + proc.stdout)
                if code != 2:
                    return json.loads(proc.stdout)
            report = run(0, "--expected-publisher-sha256", digest)
            self.assertEqual(report["tree"]["hardlinked_files"], 2)
            run(2, "--seal-out", package / "seal")
            run(1, "--expected-publisher-sha256", "0" * 64, "--seal-out", seal)
            self.assertFalse(seal.exists())
            target.unlink()
            run(1)
            target.write_bytes(source.read_bytes())
            run(1)
            target.unlink()
            target.symlink_to(source)
            run(1)
            target.unlink()
            target.hardlink_to(source)
            extra = package / "extra"
            extra.touch()
            run(1)
            extra.unlink()
            publisher.unlink()
            run(1)
            publisher.hardlink_to(source)
            run(1)
            publisher.unlink()
            publisher.symlink_to(source)
            run(1)
            publisher.unlink()
            with publisher.open("wb") as stream:
                stream.truncate((1 << 20) + 1)
            run(1)
            publisher.write_bytes(b"{}")
            deep = package.joinpath(*(["dir"] * 33))
            deep.mkdir(parents=True)
            run(2)

    def test_primary_package_rejects_fifo_and_path_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries, payload = _valid_parts()
            package = root / "model.safetensors"
            _write_package(package, entries, payload)

            fifo = root / "fifo.safetensors"
            os.mkfifo(fifo)
            proc = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(fifo)],
                capture_output=True, text=True, timeout=10, check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("expected a regular primary package file", proc.stderr)

            directory = root / "dir.safetensors"
            directory.mkdir()
            with self.assertRaisesRegex(ValueError, "expected a regular primary package file"):
                gate.audit_export_package(directory)

            replacement = root / "replacement.safetensors"
            _write_package(replacement, *_valid_parts(manifest=b"replacement-manifest"))
            original_read = gate._read_package

            def swap_after_read(*args, **kwargs):
                result = original_read(*args, **kwargs)
                os.replace(replacement, package)
                return result

            gate._read_package = swap_after_read
            try:
                report = gate.audit_export_package(package)
            finally:
                gate._read_package = original_read
            self.assertFalse(report.ok)
            self.assertIn("package path changed while reading metadata", report.issues)

    def test_primary_package_detects_symlink_retarget_and_in_place_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries, payload = _valid_parts()
            package = root / "model.safetensors"
            _write_package(package, entries, payload)
            other = root / "other.safetensors"
            _write_package(other, entries, payload)
            link = root / "link.safetensors"
            link.symlink_to(package)
            self.assertTrue(gate.audit_export_package(link).ok)
            original_read = gate._read_package

            def retarget_after_read(*args, **kwargs):
                result = original_read(*args, **kwargs)
                link.unlink()
                link.symlink_to(other)
                return result

            gate._read_package = retarget_after_read
            try:
                report = gate.audit_export_package(link)
            finally:
                gate._read_package = original_read
            self.assertFalse(report.ok)
            self.assertIn("package path changed while reading metadata", report.issues)

            def touch_after_read(*args, **kwargs):
                result = original_read(*args, **kwargs)
                stat = package.stat()
                os.utime(package, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
                return result

            gate._read_package = touch_after_read
            try:
                report = gate.audit_export_package(package)
            finally:
                gate._read_package = original_read
            self.assertFalse(report.ok)
            self.assertIn("package changed while reading metadata", report.issues)

    def test_cli_pass_fail_invalid_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = b"cli-manifest-bytes"
            entries, payload = _valid_parts(manifest)
            package = root / "model.safetensors"
            _write_package(package, entries, payload)
            seal_path = root / "seal.json"
            manifest_path = root / "flare.manifest.bin"
            proc = subprocess.run(
                [
                    sys.executable, str(SCRIPT_PATH), str(package),
                    "--expected-flare-manifest-sha256", hashlib.sha256(manifest).hexdigest(),
                    "--seal-out", str(seal_path),
                    "--extract-flare-manifest", str(manifest_path),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertTrue(report["ok"])
            self.assertEqual(manifest_path.read_bytes(), manifest)
            self.assertEqual(json.loads(seal_path.read_text()), report["seal"])

            verify = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(package), "--expected-seal", str(seal_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(verify.returncode, 0, verify.stderr)
            self.assertTrue(json.loads(verify.stdout)["seal_matches_expected"])

            corrupt = root / "corrupt.safetensors"
            _write_package(corrupt, entries, payload, trailing=b"unaccounted")
            failed = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(corrupt)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(failed.returncode, 1, failed.stderr)
            self.assertFalse(json.loads(failed.stdout)["ok"])

            missing = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(root / "absent.safetensors")],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(missing.returncode, 2)
            invalid_hash = subprocess.run(
                [
                    sys.executable, str(SCRIPT_PATH), str(package),
                    "--expected-flare-manifest-sha256", "bad",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(invalid_hash.returncode, 2)

            duplicate_out = subprocess.run(
                [
                    sys.executable, str(SCRIPT_PATH), str(package),
                    "--seal-out", str(seal_path),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(duplicate_out.returncode, 2)

    def test_optional_unmapped_args_gate_binds_tool_summary_and_environment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries, payload = _valid_parts()
            package = root / "model.safetensors"
            _write_package(package, entries, payload)
            tool = root / "unmapped_args_gate.py"
            tool.write_text(
                "import json, os, sys\n"
                "print(json.dumps({'ok': True, 'package': sys.argv[1],"
                " 'graphs_scanned': 277,"
                " 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}))\n",
                encoding="utf-8",
            )
            direct = gate.audit_unmapped_args_package(package, tool)
            self.assertTrue(direct["ok"], direct)
            self.assertFalse(direct["invalid"])
            self.assertIsNone(direct["error"])
            self.assertEqual(direct["exit_code"], 0)
            self.assertEqual(direct["gate"], str(tool.resolve()))
            self.assertEqual(direct["gate_sha256"], hashlib.sha256(tool.read_bytes()).hexdigest())
            self.assertEqual(direct["summary"]["graphs_scanned"], 277)
            self.assertEqual(direct["summary"]["package"], str(package.resolve()))
            self.assertEqual(direct["summary"]["cuda_visible_devices"], "")
            self.assertEqual(len(direct["stdout_sha256"]), 64)
            self.assertEqual(direct["stderr_tail"], "")

            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(package),
                 "--unmapped-args-gate", str(tool)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertTrue(report["ok"])
            self.assertEqual(report["unmapped_args"], direct)

    def test_unmapped_args_gate_findings_and_invalid_reports_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries, payload = _valid_parts()
            package = root / "model.safetensors"
            _write_package(package, entries, payload)
            findings_tool = root / "findings_gate.py"
            findings_tool.write_text(
                "import json, sys\n"
                "print(json.dumps({'ok': False, 'unmapped_total': 3, 'bad_graphs': 1}))\n"
                "print('graph detail', file=sys.stderr)\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            seal = root / "seal.json"
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(package),
                 "--unmapped-args-gate", str(findings_tool), "--seal-out", str(seal)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            report = json.loads(result.stdout)
            self.assertFalse(report["ok"])
            self.assertFalse(report["unmapped_args"]["ok"])
            self.assertFalse(report["unmapped_args"]["invalid"])
            self.assertEqual(report["unmapped_args"]["error"], "reported findings")
            self.assertEqual(report["unmapped_args"]["summary"]["unmapped_total"], 3)
            self.assertIn("graph detail", report["unmapped_args"]["stderr_tail"])
            self.assertTrue(any("unmapped args gate reported findings" in issue for issue in report["issues"]))
            self.assertFalse(seal.exists())

            cases = {
                "exit2": (
                    "import json, sys\nprint(json.dumps({'ok': False}))\nsys.exit(2)\n",
                    2, "unmapped args gate exited with status 2",
                ),
                "malformed": ("print('not json')\n", 2, "unmapped args gate did not report a JSON summary"),
                "inconsistent_zero": (
                    "import json\nprint(json.dumps({'ok': False}))\n",
                    2, "unmapped args gate reported an inconsistent summary with exit status 0",
                ),
                "inconsistent_one": (
                    "import json, sys\nprint(json.dumps({'ok': True}))\nsys.exit(1)\n",
                    2, "unmapped args gate reported an inconsistent summary with exit status 1",
                ),
            }
            for name, (source, returncode, issue) in cases.items():
                with self.subTest(name=name):
                    tool = root / f"{name}.py"
                    tool.write_text(source, encoding="utf-8")
                    run = subprocess.run(
                        [sys.executable, str(SCRIPT_PATH), str(package),
                         "--unmapped-args-gate", str(tool)],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(run.returncode, returncode, run.stderr)
                    report = json.loads(run.stdout)
                    self.assertFalse(report["ok"])
                    self.assertTrue(report["unmapped_args"]["invalid"])
                    self.assertTrue(any(issue in item for item in report["issues"]), report["issues"])

            missing = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(package),
                 "--unmapped-args-gate", str(root / "absent.py")],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(missing.returncode, 2)
            self.assertIn("unmapped args gate is not a file", missing.stderr)

    def test_unmapped_args_gate_does_not_run_on_a_failing_container(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries, payload = _valid_parts()
            package = root / "corrupt.safetensors"
            _write_package(package, entries, payload, trailing=b"unaccounted")
            marker = root / "ran"
            tool = root / "marker_gate.py"
            tool.write_text(
                "import json, sys\n"
                f"open({str(marker)!r}, 'w').write('ran')\n"
                "print(json.dumps({'ok': True}))\n",
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(package),
                 "--unmapped-args-gate", str(tool)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            report = json.loads(result.stdout)
            self.assertFalse(report["ok"])
            self.assertNotIn("unmapped_args", report)
            self.assertFalse(marker.exists())

    def test_unmapped_args_gate_rejects_fifo_and_binds_executed_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries, payload = _valid_parts()
            package = root / "model.safetensors"
            _write_package(package, entries, payload)

            fifo = root / "gate.fifo"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "unmapped args gate is not a file"):
                gate.audit_unmapped_args_package(package, fifo)

            marker_b = root / "b_ran"
            tool_a = root / "gate.py"
            tool_b = root / "gate_b.py"
            tool_a.write_text(
                "import json\nprint(json.dumps({'ok': True, 'which': 'A'}))\n",
                encoding="utf-8",
            )
            tool_b.write_text(
                "import json\n"
                f"open({str(marker_b)!r}, 'w').write('B')\n"
                "print(json.dumps({'ok': True, 'which': 'B'}))\n",
                encoding="utf-8",
            )
            real_run = gate.subprocess.run

            def swap_and_run(cmd, *args, **kwargs):
                os.replace(tool_b, tool_a)
                return real_run(cmd, *args, **kwargs)

            with mock.patch.object(gate.subprocess, "run", side_effect=swap_and_run):
                receipt = gate.audit_unmapped_args_package(package, tool_a)
            self.assertTrue(receipt["ok"], receipt)
            self.assertEqual(receipt["summary"]["which"], "A")
            self.assertFalse(marker_b.exists(), "replacement gate B must never execute")

            # Replacement right after snapshot read and before exec fails closed without running B.
            tool_a.write_text(
                "import json\nprint(json.dumps({'ok': True, 'which': 'A'}))\n",
                encoding="utf-8",
            )
            tool_b.write_text(
                "import json\n"
                f"open({str(marker_b)!r}, 'w').write('B')\n"
                "print(json.dumps({'ok': True, 'which': 'B'}))\n",
                encoding="utf-8",
            )
            real_snapshot = gate._read_unmapped_args_gate_snapshot

            def read_then_replace(path):
                snap = real_snapshot(path)
                os.replace(tool_b, tool_a)
                return snap

            with mock.patch.object(gate, "_read_unmapped_args_gate_snapshot", side_effect=read_then_replace):
                with self.assertRaisesRegex(ValueError, "changed before execution"):
                    gate.audit_unmapped_args_package(package, tool_a)
            self.assertFalse(marker_b.exists())


if __name__ == "__main__":
    unittest.main()

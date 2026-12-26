# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contract tests for primary-package path identity in the package gate CLI."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_export_package_gate.py"

_SPEC = importlib.util.spec_from_file_location(
    "_b8_104_export_package_gate_script", SCRIPT_PATH,
)
assert _SPEC is not None and _SPEC.loader is not None
script = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = script
_SPEC.loader.exec_module(script)


def _entry(dtype: str, shape: list[int], start: int, end: int) -> dict:
    return {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}


def _valid_parts(manifest: bytes) -> tuple[dict, bytes]:
    locations = b"\x08\x02\x12\x2d\x0a\x20" + bytes(32) + b"\x1a\x09tokenizer"
    entries: dict[str, dict] = {}
    payload = bytearray()
    entries["flare.manifest"] = _entry("U8", [len(manifest)], 0, len(manifest))
    payload += manifest
    cursor = len(manifest)
    entries["flare.locations"] = _entry("U8", [len(locations)], cursor, cursor + len(locations))
    payload += locations
    cursor += len(locations)
    pad = (-cursor) % 4096
    if pad:
        entries["align.000000"] = _entry("U8", [pad], cursor, cursor + pad)
        payload += b"\0" * pad
        cursor += pad
    tokenizer = b"tokenizer-bytes"
    entries["tokenizer"] = _entry("U8", [len(tokenizer)], cursor, cursor + len(tokenizer))
    payload += tokenizer
    return entries, bytes(payload)


def _write_package(path: Path, manifest: bytes) -> None:
    entries, payload = _valid_parts(manifest)
    header = {"__metadata__": {"format": "flare-payload"}, **entries}
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header + payload)


class PackageGatePrimaryIdentityTests(unittest.TestCase):
    def test_primary_replaced_during_audit_fails_closed_without_writing_seal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "model.safetensors"
            replacement = root / "replacement.safetensors"
            seal = root / "seal.json"
            _write_package(package, b"manifest-a")
            _write_package(replacement, b"manifest-b-different")

            original = script._gate.audit_export_package

            def audit_and_replace(*args, **kwargs):
                result = original(*args, **kwargs)
                os.replace(replacement, package)
                return result

            stdout = io.StringIO()
            stderr = io.StringIO()
            script._gate.audit_export_package = audit_and_replace
            try:
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    code = script.main([str(package), "--seal-out", str(seal)])
            finally:
                script._gate.audit_export_package = original
            self.assertEqual(code, 1, stderr.getvalue())
            report = json.loads(stdout.getvalue())
            self.assertFalse(report["ok"])
            self.assertTrue(
                any("primary changed during package audit" in issue for issue in report["issues"]),
                report["issues"],
            )
            self.assertFalse(seal.exists())

    def test_primary_replaced_during_core_tree_audit_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = root / "core"
            pack = root / "pack"
            entry.mkdir()
            pack.mkdir()
            package = pack / "model.safetensors"
            replacement = root / "replacement.safetensors"
            seal = root / "seal.json"
            _write_package(package, b"manifest-a")
            _write_package(replacement, b"manifest-b-different")

            original = script._check_tree

            def replace_during_tree(*args, **kwargs):
                os.replace(replacement, package)
                return {"hardlinked_files": 0, "entry_files": 0, "publisher_sha256": None}

            stdout = io.StringIO()
            stderr = io.StringIO()
            script._check_tree = replace_during_tree
            try:
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    code = script.main([
                        str(package), "--core-entry", str(entry), "--seal-out", str(seal),
                    ])
            finally:
                script._check_tree = original
            self.assertEqual(code, 1, stderr.getvalue())
            report = json.loads(stdout.getvalue())
            self.assertFalse(report["ok"])
            self.assertTrue(
                any("primary changed during tree audit" in issue for issue in report["issues"]),
                report["issues"],
            )
            self.assertFalse(seal.exists())

    def test_symlink_primary_is_rejected_without_core_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "model.safetensors"
            link = root / "model-link.safetensors"
            _write_package(package, b"manifest-a")
            link.symlink_to(package)
            with self.assertRaisesRegex(ValueError, "expected a regular primary package file"):
                script._primary_identity(link)
            proc = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(link)],
                capture_output=True, text=True, timeout=5, check=False,
            )
            self.assertEqual(proc.returncode, 2, proc.stderr + proc.stdout)
            self.assertIn("expected a regular primary package file", proc.stderr)

    def test_primary_replaced_by_symlink_to_same_inode_during_audit_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "model.safetensors"
            backup = root / "model-backup.safetensors"
            seal = root / "seal.json"
            _write_package(package, b"manifest-a")

            original = script._gate.audit_export_package

            def audit_and_symlink(*args, **kwargs):
                result = original(*args, **kwargs)
                os.rename(package, backup)
                package.symlink_to(backup)
                return result

            stdout = io.StringIO()
            stderr = io.StringIO()
            script._gate.audit_export_package = audit_and_symlink
            try:
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    code = script.main([str(package), "--seal-out", str(seal)])
            finally:
                script._gate.audit_export_package = original
            self.assertTrue(package.is_symlink())
            self.assertEqual(code, 1, stderr.getvalue())
            report = json.loads(stdout.getvalue())
            self.assertFalse(report["ok"])
            self.assertTrue(
                any("primary changed during package audit" in issue for issue in report["issues"]),
                report["issues"],
            )
            self.assertFalse(seal.exists())

    def test_non_regular_primary_is_rejected_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "pipe"
            os.mkfifo(fifo)
            for path in (fifo, root):
                proc = subprocess.run(
                    [sys.executable, str(SCRIPT_PATH), str(path)],
                    capture_output=True, text=True, timeout=5, check=False,
                )
                self.assertEqual(proc.returncode, 2, proc.stderr + proc.stdout)
                self.assertIn("expected a regular primary package file", proc.stderr)


if __name__ == "__main__":
    unittest.main()

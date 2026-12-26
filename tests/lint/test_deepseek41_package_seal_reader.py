# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for the package-gate expected-seal reader."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_export_package_gate.py"

_SPEC = importlib.util.spec_from_file_location("_deepseek41_export_package_gate_seal_test", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
gate = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = gate
_SPEC.loader.exec_module(gate)


class PackageSealReaderTests(unittest.TestCase):
    def test_accepts_object_seal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seal.json"
            expected = {"schema_version": 1, "flare_manifest_sha256": "a" * 64}
            path.write_text(json.dumps(expected), encoding="utf-8")
            self.assertEqual(gate._read_seal(path), expected)

    def test_rejects_oversized_receipt_without_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seal.json"
            with path.open("wb") as stream:
                stream.truncate(gate.MAX_SEAL_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 1 MiB"):
                gate._read_seal(path)

    def test_rejects_duplicate_keys_and_non_finite_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seal.json"
            for text in (
                '{"a": 1, "a": 2}',
                '{"a": NaN}',
                '{"a": Infinity}',
                '{"a": 1e999}',
            ):
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        gate._read_seal(path)

    def test_rejects_non_object_and_non_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seal.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected a package seal JSON object"):
                gate._read_seal(path)
            path.write_bytes(b'{"a": "\xff"}')
            with self.assertRaisesRegex(ValueError, "not valid UTF-8"):
                gate._read_seal(path)

    def test_cli_reports_invalid_expected_seal_as_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seal = root / "seal.json"
            with seal.open("wb") as stream:
                stream.truncate(gate.MAX_SEAL_BYTES + 1)
            rc = gate.main([str(root / "missing.safetensors"), "--expected-seal", str(seal)])
            self.assertEqual(rc, 2)

    def test_fifo_and_directory_expected_seal_fail_closed_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "seal.pipe"
            os.mkfifo(fifo)
            for label, target in (("fifo", fifo), ("directory", root)):
                with self.subTest(label=label):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        gate._read_seal(target)
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-S",
                            str(SCRIPT_PATH),
                            str(root / "missing.safetensors"),
                            "--expected-seal",
                            str(target),
                        ],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    self.assertIn("regular file", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_rejects_path_replacement_after_open_and_after_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, hook_name in (("fstat", "fstat"), ("close", "close")):
                with self.subTest(label=label):
                    seal = root / f"seal-{label}.json"
                    replacement = root / f"seal-{label}.new.json"
                    seal.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
                    replacement.write_text(json.dumps({"schema_version": 999}), encoding="utf-8")
                    real_hook = getattr(os, hook_name)
                    calls = {"count": 0}

                    def replacing_hook(fd, _real=real_hook, _calls=calls, _rep=replacement, _seal=seal):
                        if _calls["count"] == 0:
                            _calls["count"] += 1
                            os.replace(_rep, _seal)
                        return _real(fd)

                    with mock.patch.object(gate.os, hook_name, side_effect=replacing_hook):
                        with self.assertRaisesRegex(ValueError, "changed while reading"):
                            gate._read_seal(seal)
                    self.assertEqual(json.loads(seal.read_text(encoding="utf-8")), {"schema_version": 999})

    def test_rejects_ctime_only_identity_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seal.json"
            path.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")

            class _Mutated:
                def __init__(self, info, ctime_ns):
                    self.st_dev = info.st_dev
                    self.st_ino = info.st_ino
                    self.st_size = info.st_size
                    self.st_mtime_ns = info.st_mtime_ns
                    self.st_ctime_ns = ctime_ns

            real_fstat = os.fstat
            calls = {"count": 0}

            def fstat_after_change(fd):
                info = real_fstat(fd)
                if calls["count"] == 0:
                    calls["count"] += 1
                    return info
                return _Mutated(info, info.st_ctime_ns + 1)

            with mock.patch.object(gate.os, "fstat", side_effect=fstat_after_change):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    gate._read_seal(path)


if __name__ == "__main__":
    unittest.main()

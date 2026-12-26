# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only tests for the bounded DeepSeek V4.1 counts-profile reader."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_elastic_shadow_budget.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_elastic_shadow_budget_reader_test", SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
module = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = module
_SPEC.loader.exec_module(module)


class ElasticShadowBudgetReaderTests(unittest.TestCase):
    def test_regular_counts_profile_loads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.json"
            path.write_text(json.dumps({"counts": [[1.5, 2]]}), encoding="utf-8")
            self.assertEqual(module.load_counts_profile(path), [[1.5, 2.0]])

    def test_fifo_directory_and_oversized_profile_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "counts.pipe"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "expected a regular file"):
                module.load_counts_profile(fifo)
            with self.assertRaisesRegex(ValueError, "expected a regular file"):
                module.load_counts_profile(Path(tmp))
            too_big = Path(tmp) / "too-big.json"
            too_big.write_bytes(b"12345")
            with mock.patch.object(module, "MAX_PROFILE_BYTES", 4):
                with self.assertRaisesRegex(ValueError, "exceeds 4 bytes"):
                    module.load_counts_profile(too_big)

    def test_duplicate_keys_nonfinite_utf8_and_deep_json_fail_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = {
                "duplicate.json": b'{"counts": [[1]], "counts": [[2]]}',
                "nonfinite.json": b'{"counts": [[1e999]]}',
                "nan.json": b'{"counts": [[NaN]]}',
                "bad-utf8.json": b"\xff",
                "deep.json": b'{"a":' * 20000 + b"0" + b"}" * 20000,
            }
            for name, data in cases.items():
                path = root / name
                path.write_bytes(data)
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, "cannot read counts profile"):
                        module.load_counts_profile(path)

    def test_same_size_rewrite_during_read_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.json"
            path.write_bytes(b"[[1]]\n")
            real_fstat = os.fstat
            calls = 0

            def changing_fstat(fd):
                nonlocal calls
                calls += 1
                current = real_fstat(fd)
                if calls == 1:
                    return current
                return types.SimpleNamespace(
                    st_mode=current.st_mode,
                    st_dev=current.st_dev,
                    st_ino=current.st_ino,
                    st_size=current.st_size,
                    st_mtime_ns=current.st_mtime_ns + 1,
                    st_ctime_ns=current.st_ctime_ns,
                )

            with mock.patch.object(module.os, "fstat", side_effect=changing_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    module.load_counts_profile(path)
            self.assertEqual(calls, 2)

    def test_cli_fifo_profile_exits_two_without_hanging_or_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "counts.pipe"
            os.mkfifo(fifo)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    str(fifo),
                    "--ep-shadow-experts",
                    "2",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
            self.assertIn("expected a regular file", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)


if __name__ == "__main__":
    unittest.main()

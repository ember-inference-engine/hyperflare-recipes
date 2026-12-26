# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib bounds and strict-JSON tests for the shadow wave trace reader."""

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
SCRIPT = REPO_ROOT / "scripts/deepseek41_shadow_wave.py"
OWNERS = [expert % 2 for expert in range(384)]


def _load_module():
    spec = importlib.util.spec_from_file_location("_shadow_wave_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _trace_text() -> str:
    return "".join(
        json.dumps({
            "wave": 0, "layer": layer, "rank": 0,
            "expert_ids": [1, 5, 2, 0, 4, 8], "count": 10,
        }) + "\n"
        for layer in range(40)
    )


def _changed_stat(stat, *, size_delta: int):
    return types.SimpleNamespace(
        st_dev=stat.st_dev,
        st_ino=stat.st_ino,
        st_size=stat.st_size + size_delta,
        st_mtime_ns=stat.st_mtime_ns,
        st_ctime_ns=stat.st_ctime_ns,
    )


class ShadowWaveTraceReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _load_module()

    def test_valid_trace_still_reports_layers_and_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text(_trace_text(), encoding="utf-8")
            rows = list(self.module.read_trace(path, OWNERS, 2))
            self.assertEqual(len(rows), 40)
            traffic, frequency = rows[0]
            self.assertEqual(frequency[1], 10)
            self.assertEqual(traffic[0, 0, 1, (1 << 1) | (1 << 5)], 10)

    def test_fifo_trace_fails_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "trace.fifo"
            os.mkfifo(fifo)
            code = (
                "import importlib.util\n"
                "from pathlib import Path\n"
                f"spec = importlib.util.spec_from_file_location('_m', {str(SCRIPT)!r})\n"
                "module = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(module)\n"
                "owners = [e % 2 for e in range(384)]\n"
                f"module.read_trace(Path({str(fifo)!r}), owners, 2)\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, timeout=10,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("trace must be a regular file", proc.stderr)

    def test_non_regular_oversize_and_line_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, r"regular file"):
                self.module.read_trace(root, OWNERS, 2)
            path = root / "trace.jsonl"
            path.write_bytes(b"x" * 65)
            with mock.patch.object(self.module, "MAX_TRACE_BYTES", 64):
                with self.assertRaisesRegex(ValueError, r"trace exceeds 128 MiB"):
                    self.module.read_trace(path, OWNERS, 2)
            path.write_text('{"wave":0,"layer":0}\n', encoding="utf-8")
            with mock.patch.object(self.module, "MAX_TRACE_LINE_BYTES", 16):
                with self.assertRaisesRegex(ValueError, r"line 1: trace line exceeds 16 bytes"):
                    self.module.read_trace(path, OWNERS, 2)

    def test_strict_json_line_errors_are_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            cases = (
                (b'{"count":1,"count":2}\n', r"duplicate JSON field count"),
                (b'{"count":NaN}\n', r"non-finite JSON number NaN"),
                (b"[" * 10000 + b"]" * 10000 + b"\n", r"JSON nested too deeply"),
                (b"\xff\n", r"invalid UTF-8"),
                (b"\n", r"invalid JSON"),
            )
            for raw, pattern in cases:
                path.write_bytes(raw)
                with self.assertRaisesRegex(ValueError, pattern):
                    self.module.read_trace(path, OWNERS, 2)

    def test_changed_trace_during_read_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text(_trace_text(), encoding="utf-8")
            stat = os.stat(path)
            with mock.patch.object(
                self.module.os, "fstat", side_effect=[stat, _changed_stat(stat, size_delta=1)]
            ):
                with self.assertRaisesRegex(ValueError, r"trace changed while reading"):
                    self.module.read_trace(path, OWNERS, 2)


if __name__ == "__main__":
    unittest.main()

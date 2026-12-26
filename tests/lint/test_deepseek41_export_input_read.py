# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib bounds and safety tests for the shared export-input reader."""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/export_inputs_audit.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("_export_inputs_audit_test", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _changed_stat(stat, *, size_delta: int):
    return types.SimpleNamespace(
        st_dev=stat.st_dev,
        st_ino=stat.st_ino,
        st_size=stat.st_size + size_delta,
        st_mtime_ns=stat.st_mtime_ns,
        st_ctime_ns=stat.st_ctime_ns,
    )


class ExportInputReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _load_module()

    def test_valid_read_returns_text_and_sha256(self) -> None:
        self.assertEqual(self.module.MAX_BYTES, 4 << 20)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "selector"
            path.write_text("a,b\n", encoding="utf-8")
            text, record = self.module._read(path)
            self.assertEqual(text, "a,b\n")
            self.assertEqual(record["path"], str(path))
            self.assertEqual(record["sha256"], hashlib.sha256(b"a,b\n").hexdigest())

    def test_oversize_and_non_regular_reads_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "selector"
            path.write_text("0123456789abcdefX", encoding="utf-8")
            with mock.patch.object(self.module, "MAX_BYTES", 16):
                with self.assertRaisesRegex(ValueError, r"exceeds 16 bytes"):
                    self.module._read(path)
            with self.assertRaisesRegex(ValueError, r"expected a regular file"):
                self.module._read(Path(tmp))
            path.write_bytes(b"\xff\xfe")
            with self.assertRaisesRegex(ValueError, r"invalid UTF-8"):
                self.module._read(path)

    def test_fifo_selector_fails_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "selector.fifo"
            os.mkfifo(fifo)
            code = (
                "import importlib.util, sys\n"
                f"spec = importlib.util.spec_from_file_location('_mod', {str(MODULE_PATH)!r})\n"
                "module = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(module)\n"
                "from pathlib import Path\n"
                f"module._read(Path({str(fifo)!r}))\n"
            )
            proc = __import__("subprocess").run(
                [sys.executable, "-c", code], capture_output=True, text=True, timeout=10,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("expected a regular file", proc.stderr)

    def test_changed_file_during_read_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "selector"
            path.write_text("a,b\n", encoding="utf-8")
            stat = os.stat(path)
            with mock.patch.object(
                self.module.os, "fstat", side_effect=[stat, _changed_stat(stat, size_delta=1)]
            ):
                with self.assertRaisesRegex(ValueError, r"changed while reading"):
                    self.module._read(path)


if __name__ == "__main__":
    unittest.main()

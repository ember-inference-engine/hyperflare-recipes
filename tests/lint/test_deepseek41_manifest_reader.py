# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for the bounded, stable export-JSON snapshot reader."""

from __future__ import annotations

import gzip
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_manifest_gate.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_manifest_gate_reader_test", SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
reader = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = reader
_SPEC.loader.exec_module(reader)


class ManifestReaderTests(unittest.TestCase):
    def test_plain_and_gzip_snapshots_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = b'{"ok": true, "value": 1}\n'
            plain = root / "inspect.json"
            plain.write_bytes(raw)
            payload, snapshot = reader.read_export_json(plain)
            self.assertEqual(payload, {"ok": True, "value": 1})
            self.assertEqual(snapshot, raw)

            packed = gzip.compress(raw)
            compressed = root / "inspect.json.gz"
            compressed.write_bytes(packed)
            payload, snapshot = reader.read_export_json(compressed)
            self.assertEqual(payload, {"ok": True, "value": 1})
            self.assertEqual(snapshot, packed)

    def test_non_regular_inputs_fail_closed_without_blocking(self) -> None:
        if not hasattr(os, "mkfifo"):
            self.skipTest("mkfifo is not available on this platform")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fifo = root / "metadata.json"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "regular file"):
                reader.read_export_json(fifo)

            directory_path = root / "directory.json"
            directory_path.mkdir()
            with self.assertRaisesRegex(ValueError, "regular file"):
                reader.read_export_json(directory_path)

    def test_size_bound_rejects_oversized_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oversized.json"
            path.write_bytes(b"{}")
            with mock.patch.object(reader, "MAX_EXPORT_JSON_BYTES", 1):
                with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                    reader.read_export_json(path)

    def test_same_size_rewrite_during_read_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mutating.json"
            path.write_bytes(b'{"a": 1}\n')
            real_read = os.read
            mutated = False

            def mutating_read(fd, count):
                nonlocal mutated
                chunk = real_read(fd, count)
                if not mutated:
                    mutated = True
                    path.write_bytes(b'{"a": 2}\n')
                    os.utime(path, (1, 2))
                return chunk

            with mock.patch.object(reader.os, "read", side_effect=mutating_read):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    reader.read_export_json(path)
            self.assertTrue(mutated)


if __name__ == "__main__":
    unittest.main()

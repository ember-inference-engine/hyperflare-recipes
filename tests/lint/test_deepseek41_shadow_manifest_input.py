# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib input snapshot tests for the shadow manifest audit reader."""

from __future__ import annotations

import gzip
import importlib.util
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_shadow_manifest_audit.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_shadow_manifest_input_test", SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
gate = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = gate
_SPEC.loader.exec_module(gate)


class ShadowManifestInputTests(unittest.TestCase):
    def test_gzip_metadata_rejects_stat_or_identity_changes(self) -> None:
        payload = b'{"parallelism":{"ep_shadow_experts":0}}'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.json.gz"
            raw = gzip.compress(payload)
            path.write_bytes(raw)
            self.assertEqual(gate._read_bytes(path, metadata=True), payload)
            short = SimpleNamespace(
                st_mode=stat.S_IFREG, st_dev=1, st_ino=2, st_size=len(raw) - 1, st_mtime_ns=0, st_ctime_ns=0
            )
            with mock.patch.object(gate.os, "fstat", return_value=short):
                with self.assertRaisesRegex(ValueError, "size changed while reading"):
                    gate._read_bytes(path, metadata=True)
            before = SimpleNamespace(
                st_mode=stat.S_IFREG, st_dev=1, st_ino=2, st_size=len(raw), st_mtime_ns=0, st_ctime_ns=0
            )
            after = SimpleNamespace(
                st_mode=stat.S_IFREG, st_dev=1, st_ino=3, st_size=len(raw), st_mtime_ns=0, st_ctime_ns=0
            )
            with mock.patch.object(gate.os, "fstat", side_effect=[before, after]):
                with self.assertRaisesRegex(ValueError, "size changed while reading"):
                    gate._read_bytes(path, metadata=True)
            ctime_after = SimpleNamespace(
                st_mode=stat.S_IFREG, st_dev=1, st_ino=2, st_size=len(raw), st_mtime_ns=0, st_ctime_ns=1
            )
            with mock.patch.object(gate.os, "fstat", side_effect=[before, ctime_after]):
                with self.assertRaisesRegex(ValueError, "size changed while reading"):
                    gate._read_bytes(path, metadata=True)

    def test_fifo_and_directory_fail_closed_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "metadata.pipe"
            os.mkfifo(fifo)
            for label, target in (("fifo", fifo), ("directory", root)):
                with self.subTest(label=label):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        gate._read_bytes(target, metadata=True)
                    result = subprocess.run(
                        [sys.executable, "-S", str(SCRIPT_PATH), str(target)],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    self.assertIn("regular file", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_gzip_metadata_expansion_is_bounded_and_plain_input_still_works(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b'{"dp_ep":false}'
            valid = root / "valid.json.gz"
            valid.write_bytes(gzip.compress(payload))
            plain = root / "plain.json"
            plain.write_bytes(payload)
            bomb = root / "bomb.json.gz"
            bomb.write_bytes(gzip.compress(b" " * 200))
            saved = gate.MAX_INPUT_BYTES
            try:
                gate.MAX_INPUT_BYTES = 64
                self.assertLess(valid.stat().st_size, gate.MAX_INPUT_BYTES)
                self.assertEqual(gate._read_bytes(valid, metadata=True), payload)
                self.assertEqual(gate._read_bytes(plain), payload)
                with self.assertRaisesRegex(ValueError, "expanded metadata exceeds 128 MiB"):
                    gate._read_bytes(bomb, metadata=True)
            finally:
                gate.MAX_INPUT_BYTES = saved


if __name__ == "__main__":
    unittest.main()

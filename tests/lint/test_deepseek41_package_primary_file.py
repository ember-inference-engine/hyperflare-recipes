# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for the primary package file-type gate."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/export_package_gate.py"
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_export_package_gate.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_package_primary_file_test", MODULE_PATH,
    submodule_search_locations=[str(MODULE_PATH.parent)],
)
assert _SPEC is not None and _SPEC.loader is not None
gate = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = gate
_SPEC.loader.exec_module(gate)


class PackagePrimaryFileTests(unittest.TestCase):
    def test_regular_file_and_symlink_to_regular_are_audited(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary = root / "model.safetensors"
            primary.write_bytes(b"not a complete package")
            link = root / "linked.safetensors"
            link.symlink_to(primary)
            for path in (primary, link):
                with self.subTest(path=path):
                    result = gate.audit_export_package(path)
                    self.assertFalse(result.ok)
                    self.assertTrue(any(issue.startswith("invalid header length") for issue in result.issues))

    def test_directory_is_rejected_as_non_regular(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "regular primary package"):
                gate.audit_export_package(Path(tmp))

    def test_fifo_is_rejected_without_blocking_and_cli_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "model.safetensors"
            os.mkfifo(fifo)
            started = time.monotonic()
            with self.assertRaisesRegex(ValueError, "regular primary package"):
                gate.audit_export_package(fifo)
            self.assertLess(time.monotonic() - started, 2.0)
            completed = subprocess.run(
                [sys.executable, SCRIPT_PATH, str(fifo)],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertIn("regular primary package", completed.stderr)
            self.assertNotIn("Traceback", completed.stderr)

    def test_character_device_is_rejected(self):
        device = Path("/dev/null")
        if not device.exists() or not stat.S_ISCHR(device.stat().st_mode):
            self.skipTest("no character device available")
        with self.assertRaisesRegex(ValueError, "regular primary package"):
            gate.audit_export_package(device)


if __name__ == "__main__":
    unittest.main()

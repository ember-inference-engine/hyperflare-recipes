# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for bounded seam stage stdout capture."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_seam_smoke.py"
_SPEC = importlib.util.spec_from_file_location("_deepseek41_seam_smoke_command_test", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
seam = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = seam
_SPEC.loader.exec_module(seam)


class SeamCommandOutputTests(unittest.TestCase):
    def test_normal_output_is_returned_and_recorded(self) -> None:
        stages: dict[str, dict] = {}
        output = seam._command(
            [sys.executable, "-c", "print('hello')"], stages, "ok",
            time.monotonic() + 10,
        )
        self.assertEqual(output, "hello\n")
        self.assertEqual(stages["ok"]["output_bytes"], len("hello\n"))
        self.assertTrue(stages["ok"]["ok"])
        self.assertEqual(stages["ok"]["returncode"], 0)

    def test_oversized_stdout_fails_closed_before_decoding(self) -> None:
        stages: dict[str, dict] = {}
        with mock.patch.object(seam, "MAX_COMMAND_OUTPUT_BYTES", 64):
            with self.assertRaisesRegex(ValueError, "noisy output exceeds 64 bytes"):
                seam._command(
                    [sys.executable, "-c", "print('x' * 100)"], stages, "noisy",
                    time.monotonic() + 10,
                )
        self.assertFalse(stages["noisy"]["ok"])
        self.assertEqual(stages["noisy"]["returncode"], 0)
        self.assertEqual(stages["noisy"]["output_bytes"], 101)
        self.assertNotIn("forced_kill", stages["noisy"])


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only nesting-bound tests for the lossless preflight source walk."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_lossless_preflight.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_lossless_nesting_test", SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
preflight = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = preflight
_SPEC.loader.exec_module(preflight)


def _nested_report(depth: int) -> dict:
    leaf = {"dp_ep": True, "ep_dispatch_codec": "mxfp8", "ep_combine_codec": "bf16"}
    payload = leaf
    for _ in range(depth):
        payload = {"preparation": payload}
    return payload


class LosslessNestingTests(unittest.TestCase):
    def test_source_depth_boundary_and_deep_rejection(self) -> None:
        self.assertEqual(preflight.audit(_nested_report(preflight.MAX_SOURCE_DEPTH)), [])
        with self.assertRaisesRegex(ValueError, "JSON nested too deeply"):
            preflight.audit(_nested_report(preflight.MAX_SOURCE_DEPTH + 1))

    def test_deeply_nested_input_fails_cleanly_through_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "deep.json"
            path.write_text(json.dumps(_nested_report(1000)), encoding="utf-8")
            run = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertNotIn("Traceback", run.stderr)
            report = json.loads(run.stdout)
            self.assertFalse(report["ok"])
            self.assertTrue(any("JSON nested too deeply" in issue for issue in report["issues"]))


if __name__ == "__main__":
    unittest.main()

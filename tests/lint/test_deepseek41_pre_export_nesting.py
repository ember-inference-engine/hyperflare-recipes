# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib regression tests for bounded pre-export command traversal."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_pre_export_suite.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_pre_export_suite_nesting_test", SCRIPT_PATH,
)
assert _SPEC is not None and _SPEC.loader is not None
suite = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = suite
_SPEC.loader.exec_module(suite)


def _nested(payload: dict, key: str, depth: int) -> dict:
    for _ in range(depth):
        payload = {key: payload}
    return payload


class PreExportNestingTests(unittest.TestCase):
    def test_requested_commands_accepts_bounded_depth_and_returns_valid_path(self) -> None:
        leaf = {"argv": ["--dp-ep"]}
        payload = _nested(leaf, "manifest", suite.MAX_REQUEST_DEPTH)
        commands = list(suite._requested_commands(payload))
        self.assertEqual(len(commands), 1)
        path, tokens = commands[0]
        self.assertTrue(path.startswith("--argv.manifest"))
        self.assertTrue(path.endswith(".argv"))
        self.assertEqual(tokens, ["--dp-ep"])

    def test_requested_commands_rejects_excessive_depth_and_self_cycles(self) -> None:
        payload = _nested({"argv": ["--dp-ep"]}, "manifest", suite.MAX_REQUEST_DEPTH + 1)
        with self.assertRaisesRegex(ValueError, "command nesting exceeds 64"):
            list(suite._requested_commands(payload))
        cyclic: dict = {}
        cyclic["manifest"] = cyclic
        with self.assertRaisesRegex(ValueError, "command nesting exceeds 64"):
            list(suite._requested_commands(cyclic))

    def test_deep_argv_report_is_clean_exit_2_not_traceback(self) -> None:
        payload = _nested({"argv": ["--dp-ep"]}, "manifest", 990)
        report = suite.build_report(argv_payload=payload)
        self.assertEqual(report["exit_code"], 2)
        self.assertFalse(report["ok"])
        self.assertEqual(report["gates"]["export_argv"]["status"], "invalid")
        self.assertTrue(
            any("command nesting exceeds 64" in issue for issue in report["issues"]),
            report["issues"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "deep-argv.json"
            source.write_text(json.dumps(payload), encoding="utf-8")
            run = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--argv", str(source)],
                capture_output=True, text=True,
            )
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertNotIn("Traceback", run.stderr)
            receipt = json.loads(run.stdout)
            self.assertEqual(receipt["exit_code"], 2)
            self.assertEqual(receipt["gates"]["export_argv"]["status"], "invalid")

    def test_nested_command_discovery_still_covers_valid_shapes(self) -> None:
        payload = {
            "model": {"candidate": {"argv": ["--dp-ep"]}},
            "manifest": {"metadata": {"reproduction_args": ["--ep-shadow-experts=0"]}},
            "ranks": [{"argv": []}],
        }
        paths = [path for path, _ in suite._requested_commands(payload)]
        self.assertIn("--argv.model.candidate.argv", paths)
        self.assertIn("--argv.manifest.metadata.reproduction_args", paths)
        self.assertIn("--argv.ranks[0].argv", paths)


if __name__ == "__main__":
    unittest.main()

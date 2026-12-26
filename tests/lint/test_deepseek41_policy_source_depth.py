# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only tests for policy-source nesting bounds in the pre-export suite."""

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
    "_deepseek41_pre_export_suite_policy_depth_test", SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
suite = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = suite
_SPEC.loader.exec_module(suite)


def _nested_policy_metadata(depth: int) -> dict:
    audit = {"precision_policy": {"ep_dispatch_codec": "mxfp8"}}
    for _ in range(depth):
        audit = {
            "precision_policy": {"ep_dispatch_codec": "mxfp8"},
            "dp_ep_audit": audit,
        }
    return {
        "dp_ep": True,
        "ep_dispatch_codec": "mxfp8",
        "ep_combine_codec": "bf16",
        "ep_expert_layout": "interleaved",
        "ep_max_local_tokens": 4096,
        "dp_ep_audit": audit,
    }


class PolicySourceDepthTests(unittest.TestCase):
    def test_bounded_nested_policy_sources_still_pass(self) -> None:
        report = suite.build_report(metadata=_nested_policy_metadata(8))
        self.assertEqual(report["exit_code"], 0, report)
        self.assertEqual(report["gates"]["lossless_policy"]["status"], "pass")

    def test_deep_policy_sources_invalidate_gate_without_recursion_error(self) -> None:
        report = suite.build_report(
            metadata=_nested_policy_metadata(suite.MAX_POLICY_SOURCE_DEPTH + 16)
        )
        self.assertFalse(report["ok"])
        self.assertEqual(report["exit_code"], 2, report)
        gate = report["gates"]["lossless_policy"]
        self.assertEqual(gate["status"], "invalid")
        self.assertTrue(
            any("policy source nesting exceeds" in issue for issue in gate["issues"]),
            gate["issues"],
        )

    def test_cli_deep_policy_sources_exit_2_with_structured_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            metadata = Path(tmp) / "metadata.json"
            metadata.write_text(
                json.dumps(_nested_policy_metadata(suite.MAX_POLICY_SOURCE_DEPTH + 100)),
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, SCRIPT_PATH, "--metadata", metadata],
                capture_output=True,
                text=True,
                timeout=30,
            )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        receipt = json.loads(result.stdout)
        self.assertEqual(receipt["exit_code"], 2)
        gate = receipt["gates"]["lossless_policy"]
        self.assertEqual(gate["status"], "invalid")
        self.assertTrue(
            any("policy source nesting exceeds" in issue for issue in gate["issues"]),
            gate["issues"],
        )


if __name__ == "__main__":
    unittest.main()

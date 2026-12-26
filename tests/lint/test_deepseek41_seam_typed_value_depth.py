# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only tests for typed preparation value nesting in seam smoke."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_seam_smoke.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_seam_smoke_typed_depth_test", SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
seam = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = seam
_SPEC.loader.exec_module(seam)


def _nested_value(depth: int, leaf: dict | None = None) -> dict:
    value = leaf if leaf is not None else {"string_value": "interleaved"}
    for _ in range(depth):
        value = {"list_value": {"values": [value]}}
    return value


def _deep_manifest(depth: int) -> dict:
    return {
        "recipe": "deepseek41",
        "parameters": [
            {
                "key": "ep_expert_layout",
                "scope": "target_weight",
                "value": _nested_value(depth),
            }
        ],
    }


class SeamTypedValueDepthTests(unittest.TestCase):
    def test_valid_nested_list_values_unchanged_and_depth_bound_clean(self) -> None:
        leaf = {"bool_value": True}
        value = _nested_value(4, leaf)
        self.assertEqual(seam._typed_value(value), [[[[True]]]])
        with self.assertRaisesRegex(ValueError, "nesting exceeds 64"):
            seam._typed_value(_nested_value(seam.MAX_TYPED_VALUE_DEPTH + 1))

    def test_audit_seam_manifest_deep_value_is_issue_not_recursion(self) -> None:
        report = seam.audit_seam_manifest(
            _deep_manifest(1000), num_layers=seam.SHADOW_LAYER_COUNT
        )
        self.assertFalse(report["ok"])
        self.assertTrue(
            any("typed preparation value nesting exceeds 64" in issue
                for issue in report["issues"]),
            report["issues"],
        )

    def test_cli_deep_manifest_value_returns_json_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "model.safetensors"
            package.write_bytes(b"")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(_deep_manifest(1000)), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-S", str(SCRIPT_PATH), "--package", str(package),
                 "--manifest", str(manifest), "--workdir", str(root / "work")],
                capture_output=True,
                text=True,
                timeout=30,
            )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        report = json.loads(result.stdout)
        self.assertFalse(report["ok"])
        self.assertTrue(
            any("typed preparation value nesting exceeds 64" in issue
                for issue in report["issues"]),
            report["issues"],
        )


if __name__ == "__main__":
    unittest.main()

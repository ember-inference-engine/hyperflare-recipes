# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Deep shadow parameter values must fail as exit-2 input, never a traceback."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/shadow_manifest_audit.py"
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_shadow_manifest_audit.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_shadow_value_nesting_test", MODULE_PATH,
    submodule_search_locations=[str(MODULE_PATH.parent)],
)
assert _SPEC is not None and _SPEC.loader is not None
audit_mod = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = audit_mod
_SPEC.loader.exec_module(audit_mod)


def _nested_value(depth: int) -> dict:
    value: object = {"uint_value": 2}
    for _ in range(depth):
        value = {"list_value": {"values": [value]}}
    return value


class ShadowValueNestingTests(unittest.TestCase):
    def test_deep_list_value_rejected_by_module_and_cli(self) -> None:
        payload = {"parameters": [{"key": "ep_shadow_experts", "value": _nested_value(1200)}]}
        with self.assertRaisesRegex(ValueError, "nesting exceeds"):
            audit_mod.audit_shadow_manifest(payload)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shadow.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 2, result.stderr + result.stdout)
            self.assertIn("nesting exceeds", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertNotIn("RecursionError", result.stderr)

    def test_shallow_list_value_still_unwraps(self) -> None:
        value = {"list_value": {"values": [{"uint_value": 2}, {"uint_value": 4}]}}
        self.assertEqual(audit_mod._unwrap_proto_value(value), [2, 4])


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib recursion-depth regressions for the DeepSeek V4.1 manifest gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/manifest_gate.py"
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_manifest_gate.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "_deepseek41_manifest_gate_depth_test", MODULE_PATH,
        submodule_search_locations=[str(MODULE_PATH.parent)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gate = _load_module()


def _nested_lists(depth: int):
    value = "leaf"
    for _ in range(depth):
        value = [value]
    return value


def _nested_objects(depth: int):
    value = {}
    for _ in range(depth):
        value = {"metadata": value}
    return value


def _wrapped_uint(depth: int):
    value = {"uint_value": 1}
    for _ in range(depth):
        value = {"list_value": {"values": [value]}}
    return value


class ManifestGateValueDepthTests(unittest.TestCase):
    def test_unwrap_allows_128_list_value_levels_and_rejects_deeper(self) -> None:
        value = 1
        for _ in range(gate.MAX_VALUE_NESTING_DEPTH):
            value = [value]
        self.assertEqual(gate._unwrap(_wrapped_uint(gate.MAX_VALUE_NESTING_DEPTH)), value)
        with self.assertRaisesRegex(ValueError, "preparation value nesting exceeds 128 levels"):
            gate._unwrap(_wrapped_uint(gate.MAX_VALUE_NESTING_DEPTH + 1))
        with self.assertRaisesRegex(ValueError, "preparation value nesting exceeds 128 levels"):
            gate._unwrap(_wrapped_uint(1000))

    def test_check_list_sizes_bounds_plain_and_wrapped_nesting(self) -> None:
        gate._check_list_sizes(_nested_lists(gate.MAX_VALUE_NESTING_DEPTH), "$.ok")
        with self.assertRaisesRegex(ValueError, r"value nesting exceeds 128 levels"):
            gate._check_list_sizes(_nested_lists(gate.MAX_VALUE_NESTING_DEPTH + 2), "$.deep")
        gate._check_list_sizes(_wrapped_uint(40), "$.wrapped")
        with self.assertRaisesRegex(ValueError, r"value nesting exceeds 128 levels"):
            gate._check_list_sizes(_wrapped_uint(1000), "$.wrapped-deep")

    def test_manifest_values_rejects_deep_metadata_and_value_nesting(self) -> None:
        deep_value = {
            "recipe": "deepseek41",
            "parameters": [{
                "key": "ep_shadow_csf_w13_record_capacity",
                "scope": "target_weight",
                "value": _nested_lists(200),
            }],
        }
        with self.assertRaisesRegex(ValueError, r"value nesting exceeds 128 levels"):
            gate.audit_export_manifest(deep_value)
        deep_metadata = _nested_objects(300)
        with self.assertRaisesRegex(ValueError, r"manifest nesting exceeds 128 levels"):
            gate.manifest_values(deep_metadata, [])

    def test_cli_deep_manifest_reports_invalid_input_without_traceback(self) -> None:
        payload = {
            "recipe": "deepseek41",
            "parameters": [{
                "key": "ep_shadow_csf_w13_record_capacity",
                "scope": "target_weight",
                "value": _nested_lists(1000),
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-S", str(SCRIPT_PATH), str(path)],
                capture_output=True, text=True, timeout=30,
            )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn("manifest-gate:", result.stderr)
        self.assertIn("value nesting exceeds 128 levels", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("RecursionError", result.stderr)

    def test_cli_deep_metadata_reports_invalid_input_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inspect.json"
            path.write_text(json.dumps(_nested_objects(300)), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-S", str(SCRIPT_PATH), str(path)],
                capture_output=True, text=True, timeout=30,
            )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn("manifest-gate:", result.stderr)
        self.assertIn("manifest nesting exceeds 128 levels", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("RecursionError", result.stderr)

    def test_pre_export_suite_deep_seed_fails_cleanly(self) -> None:
        seed = {
            "parameters": [{
                "key": "ep_weights_unused",
                "scope": "target_weight",
                "value": _wrapped_uint(1200),
            }],
        }
        suite_script = REPO_ROOT / "scripts/deepseek41_pre_export_suite.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "seed.json").write_text(json.dumps(seed), encoding="utf-8")
            (root / "argv.json").write_text("[]", encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable, "-S", str(suite_script),
                    "--argv", str(root / "argv.json"),
                    "--seed", str(root / "seed.json"),
                ],
                capture_output=True, text=True, timeout=30,
            )
        self.assertEqual(result.returncode, 2, result.stderr + result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("RecursionError", result.stderr)
        doc = json.loads(result.stdout)
        self.assertEqual(doc["gates"]["weight_reuse"]["status"], "invalid", doc["gates"]["weight_reuse"])

    def test_pre_export_suite_deep_plain_list_seed_fails_cleanly(self) -> None:
        deep = _nested_lists(1200)
        self.assertTrue(gate._same_value(deep, _nested_lists(1200)))
        self.assertFalse(gate._same_value(deep, _nested_lists(1199)))
        payload = {
            "preparation": {
                "parameters": [{
                    "key": "ep_shadow_layer_experts",
                    "scope": "target_weight",
                    "value": deep,
                }],
            },
        }
        with self.assertRaisesRegex(ValueError, r"value nesting exceeds 128 levels"):
            gate.weight_reuse_issues(payload, payload)
        suite_script = REPO_ROOT / "scripts/deepseek41_pre_export_suite.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = json.dumps(payload)
            (root / "metadata.json").write_text(raw, encoding="utf-8")
            (root / "seed.json").write_text(raw, encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable, "-S", str(suite_script),
                    "--metadata", str(root / "metadata.json"),
                    "--seed", str(root / "seed.json"),
                ],
                capture_output=True, text=True, timeout=30,
            )
        self.assertEqual(result.returncode, 2, result.stderr + result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("RecursionError", result.stderr)
        doc = json.loads(result.stdout)
        self.assertEqual(doc["gates"]["weight_reuse"]["status"], "invalid", doc["gates"]["weight_reuse"])


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contract tests for budget-only per-layer shadow profiles."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_config_module():
    saved = {
        k: v
        for k, v in sys.modules.items()
        if k == "hyperflare_recipes" or k.startswith("hyperflare_recipes.")
    }
    pkg_root = types.ModuleType("hyperflare_recipes")
    pkg_root.__path__ = [str(REPO_ROOT / "hyperflare_recipes")]
    pkg_rec = types.ModuleType("hyperflare_recipes.recipes")
    pkg_rec.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes")]
    pkg_ds41 = types.ModuleType("hyperflare_recipes.recipes.deepseek41")
    pkg_ds41.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes/deepseek41")]
    fake_params = types.ModuleType("hyperflare_recipes.parameters")
    fake_params.mxfp8_packed_bytes = lambda r, c: r * c + 2 * (r * c // 32)
    for name, mod in {
        "hyperflare_recipes": pkg_root,
        "hyperflare_recipes.parameters": fake_params,
        "hyperflare_recipes.recipes": pkg_rec,
        "hyperflare_recipes.recipes.deepseek41": pkg_ds41,
    }.items():
        sys.modules[name] = mod
    try:
        spec = importlib.util.spec_from_file_location(
            "hyperflare_recipes.recipes.deepseek41.config",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/config.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for key in list(sys.modules):
            if key == "hyperflare_recipes" or key.startswith("hyperflare_recipes."):
                sys.modules.pop(key, None)
        sys.modules.update(saved)


class BudgetOnlyShadowProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = _load_config_module()

    def test_budget_only_list_and_dict_validate_and_return_no_routing_override(self):
        budgets = [2, 0, 1, 0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, payload in (
                ("list.json", {"shadow_experts": budgets}),
                ("dict.json", {"shadow_experts": {str(i): b for i, b in enumerate(budgets)}}),
                ("meta.json", {"shadow_experts": budgets, "note": "from counts planner"}),
            ):
                path = root / name
                raw = json.dumps(payload).encode("utf-8")
                path.write_bytes(raw)
                parsed, digest = self.config.load_ep_shadow_profile(
                    path, num_layers=4, total_experts=8
                )
                self.assertEqual(parsed, {})
                self.assertEqual(digest, hashlib.sha256(raw).hexdigest())
                self.assertEqual(
                    self.config.read_ep_shadow_layer_budgets(
                        path, num_layers=4, max_shadow_experts=2
                    ),
                    tuple(budgets),
                )
                self.assertTrue(self.config.ep_shadow_profile_is_budget_only_profile(path))

    def test_routing_profiles_keep_existing_behavior_and_mixed_profiles_validate_both(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counts = [[0, 1, 0, 2, 0, 0, 1, 0]] * 4
            ids = [[1, 3], [0, 2], [4, 5], [6, 7]]
            cases = (
                ("counts.json", {"counts": counts}, "counts"),
                ("layers.json", {"layers": counts}, "counts"),
                ("bare.json", counts, "counts"),
                ("ids.json", {"expert_ids": ids}, "expert_ids"),
                (
                    "mixed.json",
                    {"expert_ids": ids, "shadow_experts": [2, 1, 0, 0]},
                    "expert_ids",
                ),
            )
            for name, payload, expected_mode in cases:
                path = root / name
                path.write_text(json.dumps(payload), encoding="utf-8")
                parsed, digest = self.config.load_ep_shadow_profile(
                    path, num_layers=4, total_experts=8
                )
                self.assertEqual(len(parsed), 4)
                self.assertTrue(all(entry[0] == expected_mode for entry in parsed.values()))
                self.assertEqual(len(digest), 64)
                self.assertFalse(self.config.ep_shadow_profile_is_budget_only_profile(path))
            mixed = root / "mixed.json"
            self.assertEqual(
                self.config.read_ep_shadow_layer_budgets(
                    mixed, num_layers=4, max_shadow_experts=2
                ),
                (2, 1, 0, 0),
            )
            routing = root / "ids.json"
            self.assertIsNone(
                self.config.read_ep_shadow_layer_budgets(
                    routing, num_layers=4, max_shadow_experts=2
                )
            )

    def test_malformed_or_ambiguous_budget_only_profiles_fail_closed(self):
        bad_payloads = (
            {"shadow_experts": [1, 0, 0]},  # wrong layer count
            {"shadow_experts": [0, 0, 0, 0]},  # no active slot
            {"shadow_experts": [17, 0, 0, 0]},  # exceeds elastic cap 16
            {"shadow_experts": [-1, 0, 0, 1]},
            {"shadow_experts": "nope"},
            {"shadow_experts": [1, 0, 0, 0], "0": [1] * 8},  # mixed numeric layer key
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx, payload in enumerate(bad_payloads):
                path = root / f"bad_{idx}.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.config.load_ep_shadow_profile(path, num_layers=4, total_experts=8)
            for idx in (4, 5):
                self.assertFalse(
                    self.config.ep_shadow_profile_is_budget_only_profile(root / f"bad_{idx}.json")
                )
            malformed = root / "malformed.json"
            malformed.write_text("{", encoding="utf-8")
            self.assertFalse(self.config.ep_shadow_profile_is_budget_only_profile(malformed))
            with self.assertRaises(ValueError):
                self.config.load_ep_shadow_profile(malformed, num_layers=4, total_experts=8)

    def test_weights_and_bootstrap_wire_budget_only_fallback(self):
        weights_source = (
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/weights.py"
        ).read_text(encoding="utf-8")
        weights_tree = ast.parse(weights_source)
        config_import = next(
            node
            for node in weights_tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "config"
        )
        self.assertIn(
            "load_ep_shadow_profile",
            {alias.name for alias in config_import.names},
        )
        self.assertNotIn("def load_ep_shadow_profile", weights_source)
        self.assertIn("profile_entries, _ = load_ep_shadow_profile(", weights_source)
        self.assertIn("self._ep_shadow_profile = profile_entries or None", weights_source)
        self.assertIn(
            "None if self._ep_shadow_profile is None else self._ep_shadow_profile[layer]",
            weights_source,
        )

        bootstrap_source = (
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"
        ).read_text(encoding="utf-8")
        self.assertIn("ep_shadow_profile_is_budget_only_profile", bootstrap_source)
        self.assertIn(
            'if shadow_profile is None or ep_shadow_profile_is_budget_only_profile(shadow_profile):',
            bootstrap_source,
        )
        self.assertIn(
            'tuning_payload["ep_shadow_selection"] = "router_correction_bias"',
            bootstrap_source,
        )


if __name__ == "__main__":
    unittest.main()

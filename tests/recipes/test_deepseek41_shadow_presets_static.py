# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU contract tests for DeepSeek V4.1 elastic EP shadow presets."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPECTED_K2 = (
    2, 1, 3, 7, 3, 3, 4, 5, 5, 3, 4, 4, 1, 2, 3, 3, 4, 4, 2, 1,
    1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0,
)
COLD_ZERO_LAYERS = (30, 31, 33, 35, 38, 39)


def _load_module_direct(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_shadow_presets_module():
    return _load_module_direct(
        "hyperflare_recipes.recipes.deepseek41.shadow_presets",
        "hyperflare_recipes/recipes/deepseek41/shadow_presets.py",
    )


def _load_config_module():
    """Load deepseek41.config without importing torch or ignition."""
    saved = {}
    for key in (
        "hyperflare_recipes",
        "hyperflare_recipes.parameters",
        "hyperflare_recipes.recipes",
        "hyperflare_recipes.recipes.deepseek41",
        "hyperflare_recipes.recipes.deepseek41.config",
        "hyperflare_recipes.recipes.deepseek41.prefill_policy",
    ):
        saved[key] = sys.modules.get(key)

    pkg_root = types.ModuleType("hyperflare_recipes")
    pkg_root.__path__ = [str(REPO_ROOT / "hyperflare_recipes")]
    pkg_rec = types.ModuleType("hyperflare_recipes.recipes")
    pkg_rec.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes")]
    pkg_ds41 = types.ModuleType("hyperflare_recipes.recipes.deepseek41")
    pkg_ds41.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes/deepseek41")]
    fake_params = types.ModuleType("hyperflare_recipes.parameters")
    fake_params.mxfp8_packed_bytes = lambda r, c: r * c + 2 * (r * c // 32)

    sys.modules["hyperflare_recipes"] = pkg_root
    sys.modules["hyperflare_recipes.parameters"] = fake_params
    sys.modules["hyperflare_recipes.recipes"] = pkg_rec
    sys.modules["hyperflare_recipes.recipes.deepseek41"] = pkg_ds41
    try:
        return _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.config",
            "hyperflare_recipes/recipes/deepseek41/config.py",
        )
    finally:
        for key, previous in saved.items():
            if previous is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = previous


class TestDeepSeek41ElasticShadowPresets(unittest.TestCase):
    def test_measured_k2_vector_matches_receipt_and_contract(self) -> None:
        presets = _load_shadow_presets_module()
        self.assertEqual(presets.NUM_LAYERS, 40)
        self.assertEqual(presets.MAX_ELASTIC_SHADOW_EXPERTS, 16)
        self.assertEqual(presets.MEASURED_ELASTIC_K2_BUDGETS, EXPECTED_K2)
        self.assertEqual(presets.MEASURED_SOURCE, (
            "ep-shadow-auto-2661/health-post-c128.json:"
            "dual_mode.shadow_eplb.routing.oracle_curve.elastic_active_k_layer_alloc"
        ))
        vector = presets.MEASURED_ELASTIC_K2_BUDGETS
        self.assertEqual(len(vector), 40)
        self.assertEqual(sum(vector), 80)
        self.assertEqual(max(vector), 7)
        self.assertEqual(
            tuple(layer for layer, budget in enumerate(vector) if budget == 0),
            COLD_ZERO_LAYERS,
        )
        self.assertTrue(all(budget >= 0 for budget in vector))

    def test_all_presets_preserve_average_cold_zeros_and_caps(self) -> None:
        presets = _load_shadow_presets_module()
        self.assertEqual(presets.PRESET_NAMES, ("k2", "k4", "k6", "k8"))
        self.assertEqual(set(presets.PRESET_AVERAGE_K), set(presets.PRESET_NAMES))
        previous = None
        for name in presets.PRESET_NAMES:
            average_k = presets.PRESET_AVERAGE_K[name]
            budgets = presets.preset_layer_budgets(name)
            self.assertIsInstance(budgets, tuple)
            self.assertEqual(budgets, presets.ELASTIC_SHADOW_PRESETS[name])
            self.assertEqual(len(budgets), 40)
            self.assertEqual(sum(budgets), average_k * 40)
            self.assertEqual(presets.preset_average_k(name), average_k)
            self.assertLessEqual(max(budgets), presets.MAX_ELASTIC_SHADOW_EXPERTS)
            self.assertEqual(
                tuple(layer for layer, budget in enumerate(budgets) if budget == 0),
                COLD_ZERO_LAYERS,
            )
            if previous is not None:
                self.assertTrue(all(
                    lower <= higher for lower, higher in zip(previous, budgets)
                ))
            previous = budgets
        self.assertEqual(
            presets.preset_layer_budgets("k4"),
            tuple(2 * budget for budget in EXPECTED_K2),
        )
        self.assertEqual(sum(presets.preset_layer_budgets("k2")), 80)
        self.assertEqual(sum(presets.preset_layer_budgets("k4")), 160)
        self.assertEqual(sum(presets.preset_layer_budgets("k6")), 240)
        self.assertEqual(sum(presets.preset_layer_budgets("k8")), 320)
        self.assertEqual(max(presets.preset_layer_budgets("k8")), 16)

    def test_validation_fails_closed(self) -> None:
        presets = _load_shadow_presets_module()
        with self.assertRaises(ValueError):
            presets.preset_layer_budgets("k3")
        with self.assertRaises(ValueError):
            presets.preset_layer_budgets("")
        with self.assertRaises(ValueError):
            presets.preset_layer_budgets(4)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            presets.preset_layer_budgets(True)  # type: ignore[arg-type]
        for bad_layers in (0, 1, 39, 41, -40, True, "40"):
            with self.assertRaises(ValueError):
                presets.preset_layer_budgets("k2", num_layers=bad_layers)  # type: ignore[arg-type]
        for bad_cap in (0, -1, True, "16", 1.5):
            with self.assertRaises(ValueError):
                presets.preset_layer_budgets(
                    "k2",
                    max_per_layer=bad_cap,  # type: ignore[arg-type]
                )
        with self.assertRaises(ValueError):
            presets.preset_layer_budgets("k2", max_per_layer=6)
        with self.assertRaises(ValueError):
            presets.preset_layer_budgets("k4", max_per_layer=8)
        with self.assertRaises(ValueError):
            presets.preset_layer_budgets("k8", max_per_layer=15)
        self.assertEqual(
            presets.preset_layer_budgets("k2", max_per_layer=7),
            EXPECTED_K2,
        )
        self.assertEqual(
            presets.preset_layer_budgets("k8", max_per_layer=64),
            presets.ELASTIC_SHADOW_PRESETS["k8"],
        )
        self.assertIs(presets.preset_layer_budgets("K4"), presets.ELASTIC_SHADOW_PRESETS["k4"])

    def test_profile_materialization_is_canonical_and_defensive(self) -> None:
        presets = _load_shadow_presets_module()
        profile = presets.preset_profile("k4")
        self.assertEqual(profile["schema"], "deepseek41.elastic-shadow-preset.v1")
        self.assertEqual(profile["preset"], "k4")
        self.assertEqual(profile["average_k"], 4)
        self.assertEqual(profile["num_layers"], 40)
        self.assertEqual(profile["total_slots"], 160)
        self.assertEqual(profile["max_layer_k"], 14)
        self.assertEqual(profile["shadow_experts"], list(presets.preset_layer_budgets("k4")))
        # Mutating the returned profile must not affect later materializations.
        profile["shadow_experts"].clear()
        self.assertEqual(
            presets.preset_profile("k4")["shadow_experts"],
            list(presets.preset_layer_budgets("k4")),
        )
        rendered = presets.preset_profile_json("k4")
        self.assertTrue(rendered.endswith("\n"))
        self.assertEqual(json.loads(rendered)["shadow_experts"], list(presets.preset_layer_budgets("k4")))
        self.assertEqual(rendered, presets.preset_profile_json("K4"))
        self.assertEqual(
            presets.preset_profile_sha256("k4"),
            hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
        )
        self.assertNotEqual(
            presets.preset_profile_sha256("k2"),
            presets.preset_profile_sha256("k4"),
        )
        self.assertEqual(
            json.loads(presets.preset_profile_json("k8", indent=2)),
            presets.preset_profile("k8"),
        )

    def test_config_profile_parser_accepts_materialized_presets(self) -> None:
        presets = _load_shadow_presets_module()
        config = _load_config_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in presets.PRESET_NAMES:
                path = root / f"{name}.json"
                path.write_text(presets.preset_profile_json(name), encoding="utf-8")
                self.assertEqual(
                    config.read_ep_shadow_layer_budgets(
                        path,
                        num_layers=40,
                        max_shadow_experts=16,
                    ),
                    presets.preset_layer_budgets(name),
                )
            path = root / "k4_max8.json"
            path.write_text(presets.preset_profile_json("k4"), encoding="utf-8")
            with self.assertRaises(ValueError):
                config.read_ep_shadow_layer_budgets(
                    path,
                    num_layers=40,
                    max_shadow_experts=8,
                )
            with self.assertRaises(ValueError):
                config.read_ep_shadow_layer_budgets(
                    path,
                    num_layers=40,
                    max_shadow_experts=17,
                )

    def test_materialization_cli_outputs_and_listing(self) -> None:
        presets = _load_shadow_presets_module()
        script = REPO_ROOT / "scripts/deepseek41_shadow_presets.py"
        result = subprocess.run(
            [sys.executable, str(script), "--preset", "k4"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), presets.preset_profile("k4"))
        self.assertEqual(result.stdout, presets.preset_profile_json("k4"))
        pretty = subprocess.run(
            [sys.executable, str(script), "--preset", "k4", "--pretty"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(pretty.returncode, 0, pretty.stderr)
        self.assertEqual(pretty.stdout, presets.preset_profile_json("k4", indent=2))

        listing = subprocess.run(
            [sys.executable, str(script), "--list"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(listing.returncode, 0, listing.stderr)
        entries = json.loads(listing.stdout)
        self.assertEqual([entry["preset"] for entry in entries], list(presets.PRESET_NAMES))
        for entry in entries:
            budgets = presets.preset_layer_budgets(entry["preset"])
            self.assertEqual(entry["average_k"], presets.PRESET_AVERAGE_K[entry["preset"]])
            self.assertEqual(entry["max_layer_k"], max(budgets))
            self.assertEqual(entry["total_slots"], sum(budgets))
            self.assertEqual(
                tuple(entry["zero_layers"]),
                tuple(layer for layer, budget in enumerate(budgets) if budget == 0),
            )
            self.assertEqual(entry["profile_sha256"], presets.preset_profile_sha256(entry["preset"]))

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "nested" / "k8.json"
            written = subprocess.run(
                [sys.executable, str(script), "--preset", "k8", "--output", str(output)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(written.returncode, 0, written.stderr)
            self.assertEqual(written.stdout, "")
            self.assertEqual(output.read_text(encoding="utf-8"), presets.preset_profile_json("k8"))
            pretty_output = Path(tmp) / "pretty.json"
            written_pretty = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--preset",
                    "k8",
                    "--pretty",
                    "--output",
                    str(pretty_output),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(written_pretty.returncode, 0, written_pretty.stderr)
            self.assertEqual(
                pretty_output.read_text(encoding="utf-8"),
                presets.preset_profile_json("k8", indent=2),
            )

        bad = subprocess.run(
            [sys.executable, str(script), "--preset", "k9"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()

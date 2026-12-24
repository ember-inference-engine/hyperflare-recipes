# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU tests for DeepSeek V4.1 shadow KV-page and budget-only profile support."""

from __future__ import annotations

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


def _load_module_direct(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_shadow_modules():
    saved = {}
    for key in (
        "hyperflare_recipes",
        "hyperflare_recipes.parameters",
        "hyperflare_recipes.components",
        "hyperflare_recipes.components.shadow_csf",
        "hyperflare_recipes.recipes",
        "hyperflare_recipes.recipes.deepseek41",
        "hyperflare_recipes.recipes.deepseek41.config",
        "hyperflare_recipes.recipes.deepseek41.shadow_accounting",
    ):
        saved[key] = sys.modules.get(key)
    pkg_root = types.ModuleType("hyperflare_recipes")
    pkg_root.__path__ = [str(REPO_ROOT / "hyperflare_recipes")]
    pkg_comp = types.ModuleType("hyperflare_recipes.components")
    pkg_comp.__path__ = [str(REPO_ROOT / "hyperflare_recipes/components")]
    pkg_rec = types.ModuleType("hyperflare_recipes.recipes")
    pkg_rec.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes")]
    pkg_ds41 = types.ModuleType("hyperflare_recipes.recipes.deepseek41")
    pkg_ds41.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes/deepseek41")]
    fake_params = types.ModuleType("hyperflare_recipes.parameters")
    fake_params.mxfp8_packed_bytes = lambda r, c: r * c + 2 * (r * c // 32)
    sys.modules["hyperflare_recipes"] = pkg_root
    sys.modules["hyperflare_recipes.parameters"] = fake_params
    sys.modules["hyperflare_recipes.components"] = pkg_comp
    sys.modules["hyperflare_recipes.recipes"] = pkg_rec
    sys.modules["hyperflare_recipes.recipes.deepseek41"] = pkg_ds41
    try:
        shadow_csf = _load_module_direct(
            "hyperflare_recipes.components.shadow_csf",
            "hyperflare_recipes/components/shadow_csf.py",
        )
        config = _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.config",
            "hyperflare_recipes/recipes/deepseek41/config.py",
        )
        accounting = _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.shadow_accounting",
            "hyperflare_recipes/recipes/deepseek41/shadow_accounting.py",
        )
        return shadow_csf, config, accounting
    finally:
        for key, previous in saved.items():
            if previous is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = previous


class ShadowBudgetFrontierTests(unittest.TestCase):
    def test_one_map_can_fit_two_slots(self):
        from scripts.deepseek41_elastic_shadow_budget import allocate_layer_budgets

        for limit, expected in (
            (37_602_847, 10),
            (37_602_848, 17),
            (37_604_384, 19),
        ):
            plan = allocate_layer_budgets(
                [[0, 10, 17], [0, 9, 10]], max_layer_experts=2, vram_budget_bytes=limit
            )
            self.assertEqual(plan["modeled_remote_selections_eliminated"], expected)
            self.assertLessEqual(plan["shadow_bytes_per_rank"], limit)

    def test_byte_frontier_matches_exhaustive_search(self):
        from itertools import product
        from scripts.deepseek41_elastic_shadow_budget import allocate_layer_budgets

        curves = [[0, 8, 13, 16], [0, 7, 11, 11], [0, 6, 12, 17]]
        for minimum in (0, 1):
            choices = [
                (sum(7 * k + (3 if k else 0) for k in slots),
                 sum(curve[k] for curve, k in zip(curves, slots)))
                for slots in product(range(minimum, 4), repeat=3)
            ]
            for limit in range(min(choices)[0], max(choices)[0] + 1):
                plan = allocate_layer_budgets(
                    curves, max_layer_experts=3, min_layer_experts=minimum,
                    vram_budget_bytes=limit, per_expert_bytes=7, map_bytes=3,
                    allow_zero_slots=True,
                )
                expected = max(score for cost, score in choices if cost <= limit)
                self.assertEqual(plan["modeled_remote_selections_eliminated"], expected)
                self.assertLessEqual(plan["shadow_bytes_per_rank"], limit)
                self.assertGreaterEqual(min(plan["budgets"]), minimum)

    def test_page_floor_counts_removed_maps_and_respects_lower_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.json"
            path.write_text(json.dumps([[10] * 384] * 40), encoding="utf-8")
            # Removing one whole layer frees two payloads and one map.
            for cap, page_bytes, slots in ((2, 35_390_976, 78), (1, 113_920, 40)):
                result = subprocess.run(
                    [sys.executable, str(REPO_ROOT / "scripts/deepseek41_elastic_shadow_budget.py"),
                     str(path), "--ep-shadow-experts", "2", "--max-layer-experts", str(cap),
                     "--reclaim-kv-pages", "1", "--kv-page-bytes", str(page_bytes)],
                    capture_output=True, text=True, check=True,
                )
                budgets = json.loads(result.stdout)["shadow_experts"]
                self.assertEqual(sum(budgets), slots)
                self.assertLessEqual(max(budgets), cap)
                active = sum(k > 0 for k in budgets)
                summary = json.loads(result.stderr)
                floor = (80 - slots) * 17_694_720 + (40 - active) * 1536
                self.assertGreaterEqual(floor, page_bytes)
                self.assertEqual(summary["minimum_reclaimed_kv_pages"], floor // page_bytes)
                self.assertEqual(summary["shadow_bytes_per_rank"], slots * 18_800_656 + active * 1536)


class TestDeepSeek41ShadowKvBudgetStatic(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shadow_csf, cls.config, cls.accounting = _load_shadow_modules()

    def test_kv_page_bytes_match_recipe_geometry(self) -> None:
        acct = self.accounting
        # DeepSeek V4.1 has three ratio-2 KV sources (layers 2, 8, 14) and one
        # ratio-1 source (layer 20): 3*(64*288 + 64*68) + (128*288 + 128*68).
        self.assertEqual(acct.kv_page_bytes(), 113_920)
        self.assertEqual(
            acct.kv_page_bytes(interleaved_kv_pages=True),
            113_920,
        )
        mini_text = {**acct.TEXT_GEOMETRY, "num_hidden_layers": 2}
        mini_schedule = {"compress_ratios": [2, 1], "kv_source_layer_ids": [0, 1]}
        expected = 64 * (288 + 68) + 128 * (288 + 68)
        self.assertEqual(acct.kv_page_bytes(mini_text, schedule=mini_schedule), expected)
        self.assertEqual(
            acct.kv_page_bytes(mini_text, schedule=mini_schedule, interleaved_kv_pages=True),
            expected,
        )
        for bad in (
            {"compress_ratios": [0, 1], "kv_source_layer_ids": [0]},
            {"compress_ratios": [1, 1], "kv_source_layer_ids": [2]},
            {"compress_ratios": [1, 1], "kv_source_layer_ids": []},
        ):
            with self.assertRaises(ValueError):
                acct.kv_page_bytes(mini_text, schedule=bad)
        with self.assertRaises(ValueError):
            acct.kv_page_bytes(page_tokens=0)
        with self.assertRaises(TypeError):
            acct.kv_page_bytes(interleaved_kv_pages=1)  # type: ignore[arg-type]

    def test_shadow_bytes_convert_to_whole_kv_pages(self) -> None:
        acct = self.accounting
        self.assertEqual(acct.dp_ep_shadow_kv_pages(0), 0)
        self.assertEqual(acct.dp_ep_shadow_kv_pages(113_919), 0)
        self.assertEqual(acct.dp_ep_shadow_kv_pages(113_920), 1)
        # v0.4.0 ep-shadow-auto-2661 health reports exact CSF shadow VRAM per rank.
        self.assertEqual(acct.dp_ep_shadow_kv_pages(1_428_773_600), 12_541)
        # Uniform K=2 planning bytes from dp_ep_shadow_experts_bytes are conservative.
        planned = self.config.dp_ep_shadow_experts_bytes(4, num_shadow_experts=2)
        self.assertEqual(planned, 1_504_113_920)
        self.assertEqual(acct.dp_ep_shadow_kv_pages(planned), 13_203)
        self.assertEqual(
            acct.dp_ep_shadow_kv_pages(1_000_000, page_bytes=100_000),
            10,
        )
        for bad in (-1, True):
            with self.assertRaises(ValueError):
                acct.dp_ep_shadow_kv_pages(bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            acct.dp_ep_shadow_kv_pages(1, page_bytes=0)

    def test_elastic_budget_script_reclaims_kv_pages_and_writes_budget_only_profile(self) -> None:
        counts = [[10, 0, 0, 0, 0, 0, 0, 0]] * 4
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counts_path = root / "counts.json"
            counts_path.write_text(json.dumps({"counts": counts}), encoding="utf-8")
            out_path = root / "budget_only.json"
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/deepseek41_elastic_shadow_budget.py"),
                    str(counts_path),
                    "--ep-shadow-experts", "2",
                    "--reclaim-kv-pages", "10",
                    "--kv-page-bytes", "1000000",
                    "--budget-only-profile",
                    "--output", str(out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            profile = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(set(profile), {"shadow_experts"})
            budgets = profile["shadow_experts"]
            self.assertEqual(len(budgets), 4)
            self.assertTrue(all(0 <= value <= 2 for value in budgets))
            self.assertGreater(sum(budgets), 0)
            summary = json.loads(result.stderr.strip().splitlines()[-1])
            self.assertEqual(summary["reclaim_kv_pages_requested"], 10)
            self.assertEqual(summary["kv_page_bytes"], 1_000_000)
            reclaimed = (
                summary["baseline_uniform_shadow_bytes_per_rank"]
                - summary["shadow_bytes_per_rank"]
            )
            self.assertEqual(summary["reclaimed_shadow_bytes_per_rank"], reclaimed)
            self.assertEqual(summary["reclaimed_kv_pages_estimate"], reclaimed // 1_000_000)
            self.assertGreaterEqual(summary["minimum_reclaimed_kv_pages"], 10)
            self.assertGreaterEqual(reclaimed, 10_000_000)
            # The budget-only profile parses as a valid elastic shadow profile.
            self.assertEqual(
                self.config.read_ep_shadow_layer_budgets(
                    out_path, num_layers=4, max_shadow_experts=2
                ),
                tuple(budgets),
            )
            # Budget options are mutually exclusive.
            bad = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/deepseek41_elastic_shadow_budget.py"),
                    str(counts_path),
                    "--ep-shadow-experts", "2",
                    "--slot-budget", "4",
                    "--reclaim-kv-pages", "10",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad.returncode, 0)
            # Reclaiming more pages than the uniform-K baseline bytes fails closed.
            too_much = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/deepseek41_elastic_shadow_budget.py"),
                    str(counts_path),
                    "--ep-shadow-experts", "2",
                    "--reclaim-kv-pages", "1000",
                    "--kv-page-bytes", "1000000",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(too_much.returncode, 0)
            self.assertIn("exceeds the uniform-K shadow baseline", too_much.stderr)

    def test_sparse_counts_require_a_remote_expert_on_every_rank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.json"
            path.write_text(json.dumps([[100, 90, 0, 0, 0, 0, 0, 0],
                                        [10, 0, 5, 0, 0, 0, 0, 0]]), encoding="utf-8")
            command = [
                sys.executable, str(REPO_ROOT / "scripts/deepseek41_elastic_shadow_budget.py"),
                str(path), "--ep-shadow-experts", "1", "--slot-budget", "1",
            ]
            contiguous = command + ["--ep-expert-layout", "contiguous"]
            for args, expected in (
                (contiguous, [0, 1]),
                (command + ["--ep-expert-layout", "interleaved"], [1, 0]),
                (contiguous + ["--budget-only-profile"], [1, 0]),
            ):
                result = subprocess.run(args, capture_output=True, text=True, check=True)
                self.assertEqual(json.loads(result.stdout)["shadow_experts"], expected)
            forced = subprocess.run(
                [*command[:-1], "2", "--ep-expert-layout", "contiguous", "--min-layer-experts", "1"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(forced.returncode, 0)
            self.assertIn("layer 0", forced.stderr)
            self.assertIn("positive remote count", forced.stderr)

    def test_planner_page_bytes_match_shadow_accounting_geometry(self) -> None:
        counts = [[10, 0, 5, 0, 0, 0, 0, 0]] * 4
        with tempfile.TemporaryDirectory() as tmp:
            counts_path = Path(tmp) / "counts.json"
            counts_path.write_text(json.dumps({"counts": counts}), encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/deepseek41_elastic_shadow_budget.py"),
                    str(counts_path),
                    "--ep-shadow-experts", "2",
                    "--reclaim-kv-pages", "1",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads(result.stderr.strip().splitlines()[-1])
            self.assertEqual(summary["kv_page_bytes"], self.accounting.kv_page_bytes())


if __name__ == "__main__":
    unittest.main()

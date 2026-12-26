# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Elastic k6-k12 Shadow EPLB optimizer."""

from __future__ import annotations

import importlib.util
import itertools
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_mod(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_OPT = _load_mod(
    "elastic_shadow_optimizer",
    "hyperflare_recipes/recipes/deepseek41/elastic_shadow_optimizer.py",
)
_PRESETS = _load_mod(
    "shadow_presets",
    "hyperflare_recipes/recipes/deepseek41/shadow_presets.py",
)


class ElasticShadowOptimizerTest(unittest.TestCase):
    def test_concave_waterfill_matches_exhaustive_brute_force_global_optimum(self) -> None:
        # 4 layers with heterogeneous remote-expert Zipf curves, cap=4, total_slots=6.
        layers = [
            [100, 80, 50, 20, 5],
            [10, 9, 8, 7, 6],
            [120, 60, 15, 5, 1],
            [2, 2, 1, 1, 1],
        ]
        plan = _OPT.optimize_elastic_shadow_allocation(
            layers,
            total_slots=6,
            max_per_layer=4,
            min_kv_headroom_mib=0.0,
        )
        # Exhaustive search over all 4-tuples summing to 6 with each k_l in 0..=4.
        best_brute = 0
        for alloc in itertools.product(range(5), repeat=4):
            if sum(alloc) != 6:
                continue
            val = sum(sum(sorted(layers[i], reverse=True)[: alloc[i]]) for i in range(4))
            best_brute = max(best_brute, val)

        self.assertEqual(plan.deflected_remote_tokens, best_brute)
        self.assertEqual(plan.total_slots, 6)
        self.assertEqual(plan.layer_budgets[3], 0)
        self.assertGreater(plan.deflection_gain_bps_vs_uniform, 1_500)

    def test_40_layer_dsv41_skewed_swarm_k8_k12_beats_uniform_and_respects_96gb_vram(self) -> None:
        # Synthetic 40-layer DSV4.1 Zipf routing matching 34 skewed layers + 6 flat cold layers.
        layers = []
        for idx, weight in enumerate(_OPT.MEASURED_ELASTIC_K2_WEIGHTS):
            if weight == 0:
                layers.append([1] * 16)
            else:
                # Top-skew layers have steep power-law hot experts.
                scale = weight * 500
                layers.append([max(1, int(scale / ((r + 1) ** 1.15))) for r in range(64)])

        # Average K=8 (320 slots = ~5.6 GiB/rank) under v3 cap=24 fits well inside 96 GB!
        plan_k8 = _OPT.optimize_elastic_shadow_allocation(
            layers,
            total_slots=320,
            max_per_layer=24,
            min_marginal_tokens=5,
            label="elastic-k8-v3",
        )
        self.assertEqual(plan_k8.total_slots, 320)
        self.assertEqual(plan_k8.zero_slot_layers, 6)
        self.assertGreater(plan_k8.max_layer_k, 16)
        self.assertGreater(plan_k8.deflection_ratio, 0.55)
        self.assertGreater(plan_k8.deflection_gain_bps_vs_uniform, 500)
        self.assertGreater(plan_k8.remaining_kv_vram_mib, 8_000.0)

        # Average K=12 (480 slots = ~8.4 GiB/rank) still respects >= 4 GiB GDDR7 KV headroom!
        plan_k12 = _OPT.optimize_elastic_shadow_allocation(
            layers,
            total_slots=480,
            max_per_layer=32,
            min_marginal_tokens=5,
            label="elastic-k12-v3",
        )
        self.assertEqual(plan_k12.total_slots, 480)
        self.assertGreater(plan_k12.deflection_ratio, plan_k8.deflection_ratio)
        self.assertGreaterEqual(plan_k12.remaining_kv_vram_mib, 4_096.0)

        # Tight VRAM cap (2,000 MiB) automatically clamps slots without failing.
        plan_tight = _OPT.optimize_elastic_shadow_allocation(
            layers,
            total_slots=480,
            max_shadow_vram_mib=2_000.0,
            max_per_layer=24,
        )
        self.assertLessEqual(plan_tight.shadow_vram_mib, 2_000.0)
        self.assertLess(plan_tight.total_slots, 120)

    def test_extended_presets_match_shadow_presets_on_k2_k4_k6_k8_and_extend_to_k10_k12(self) -> None:
        for avg_k, name in [(2, "k2"), (4, "k4"), (6, "k6"), (8, "k8")]:
            self.assertEqual(
                _OPT.build_extended_elastic_preset(avg_k, max_per_layer=16),
                _PRESETS.preset_layer_budgets(name),
            )
        k10 = _OPT.build_extended_elastic_preset(10, max_per_layer=32)
        k12 = _OPT.build_extended_elastic_preset(12, max_per_layer=32)
        self.assertEqual(sum(k10), 400)
        self.assertEqual(sum(k12), 480)
        # All 6 cold late layers stay strictly 0!
        for cold_l in (30, 31, 33, 35, 38, 39):
            self.assertEqual(k10[cold_l], 0)
            self.assertEqual(k12[cold_l], 0)
        # Hottest layer (L3, weight 7) scales above 16 when v3 cap=32 unlocks!
        self.assertGreater(k12[3], 16)

    def test_exact_mxfp4_and_csf_vram_accounting_and_cap_validation(self) -> None:
        # Blocker 2a: exact DSV4.1 dense MXFP4 expert payload = 3 * 2304 * 5120 * 17 / 32 = 18,800,640 B.
        self.assertEqual(_OPT.DSV41_EXPERT_MXFP4_BYTES, 18_800_640)
        self.assertEqual(_OPT.DSV41_REDIRECT_TABLE_BYTES, 384 * 4)
        # CSF-packed package passes exact bytes_per_expert_layer from /health.
        csf_bytes = _OPT.shadow_vram_bytes_for_slots(160, bytes_per_expert_layer=19_200_000)
        self.assertEqual(csf_bytes, 160 * 19_200_000 + 40 * 1_536)

        # Blocker 2b: render_shadow_profile_json rejects max_layer_k > 16 unless allow_v3_cap=True!
        k12_v3 = _OPT.build_extended_elastic_preset(12, max_per_layer=32)
        with self.assertRaises(ValueError):
            _OPT.render_shadow_profile_json(k12_v3, label="k12-v3")
        rendered_v3 = json.loads(
            _OPT.render_shadow_profile_json(k12_v3, label="k12-v3", allow_v3_cap=True)
        )
        self.assertEqual(rendered_v3["schema"], "deepseek41.elastic-shadow-preset.v3-preview")

        # v2-capped profile renders cleanly with v2 schema accepted by current recipe.py.
        k4_v2 = _OPT.build_extended_elastic_preset(4, max_per_layer=16)
        rendered_v2 = json.loads(_OPT.render_shadow_profile_json(k4_v2, label="k4-v2"))
        self.assertEqual(rendered_v2["schema"], "deepseek41.elastic-shadow-preset.v2")
        self.assertLessEqual(rendered_v2["max_layer_k"], 16)

        # Note: NaN / Inf VRAM parameters fail closed with ValueError (never OverflowError).
        for bad in (float("nan"), float("inf"), float("-inf"), -1.0):
            with self.assertRaises(ValueError):
                _OPT.max_slots_for_vram_budget(bad)
            with self.assertRaises(ValueError):
                _OPT.optimize_elastic_shadow_allocation(
                    [[100, 50]], max_shadow_vram_mib=bad
                )
            with self.assertRaises(ValueError):
                _OPT.optimize_elastic_shadow_allocation(
                    [[100, 50]], total_slots=1, total_vram_mib=bad
                )

    def test_real_ember_health_json_and_histogram_ingestion(self) -> None:
        # Blocker 1: ingest REAL Ember /health JSON shape (`shadow_eplb.rs:1149-1165`
        # + `shadow_oracle.rs:45-63`) with live CSF `bytes_per_expert_layer`!
        real_health = {
            "dual_mode": {
                "shadow_eplb": {
                    "num_layers": 40,
                    "bytes_per_expert_layer": 19_100_000,
                    "routing": {
                        "remote_routed_tokens": 1_000_000,
                        "shadow_hit_tokens": 176_400,
                        "remote_deflected_bps": 1764,
                        "oracle_curve": {
                            "uniform_bps": {"k1": 550, "k2": 950, "k4": 1520, "k8": 2400, "k16": 3600},
                            "elastic_max_k_per_layer": 16,
                            "elastic_bps": {"k1": 710, "k2": 1105, "k4": 1764, "k8": 2750},
                            "elastic_active_k_layer_alloc": list(_OPT.MEASURED_ELASTIC_K2_WEIGHTS),
                        },
                    },
                }
            }
        }
        plan_live = _OPT.optimize_from_ember_health_json(
            real_health,
            total_slots=160,
            max_per_layer=16,
            label="health-k4-v2",
        )
        self.assertEqual(plan_live.source_mode, "oracle_curve_alloc")
        self.assertEqual(plan_live.bytes_per_expert_layer, 19_100_000)
        self.assertEqual(plan_live.layer_budgets, _PRESETS.preset_layer_budgets("k4"))
        self.assertEqual(plan_live.deflection_gain_bps_vs_uniform, 1764 - 1520)
        rendered_live = json.loads(
            _OPT.render_shadow_profile_json(plan_live.layer_budgets, label="health-k4-v2")
        )
        self.assertEqual(rendered_live["total_slots"], 160)
        self.assertEqual(rendered_live["schema"], "deepseek41.elastic-shadow-preset.v2")

        # Offline config.py histogram schema (`{"counts": [...]}`) uses exact concave waterfill.
        counts_payload = {"counts": [[500, 300, 100], [50, 20, 5]]}
        plan_hist = _OPT.optimize_from_ember_health_json(
            counts_payload,
            total_slots=3,
            max_per_layer=4,
            label="counts-test",
        )
        self.assertEqual(plan_hist.source_mode, "routing_histogram")
        self.assertEqual(plan_hist.layer_budgets, (3, 0))
        rendered = _OPT.render_shadow_profile_json(plan_hist.layer_budgets, label="counts-test")
        parsed = json.loads(rendered)
        self.assertEqual(parsed["shadow_experts"], [3, 0])
        self.assertEqual(parsed["total_slots"], 3)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU contract tests for DeepSeek V4.1 DP-EP shadow qualification audits."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
from types import SimpleNamespace
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]

# Measured 40-layer elastic K=2 EP shadow budgets (sum 80, zero on L30/L31/L33/L35/L38/L39).
ELASTIC_K2_BUDGETS = (
    2, 1, 3, 7, 3, 3, 4, 5, 5, 3, 4, 4, 1, 2, 3, 3, 4, 4, 2, 1,
    1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0,
)


def _package(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = []
    return module


class TestShadowQualifierAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._saved = {}
        stubs = {}
        for name in (
            "ignition",
            "ignition.components",
            "ignition.components.capacity",
            "hyperflare_recipes",
            "hyperflare_recipes.components",
            "hyperflare_recipes.components.collectives",
            "hyperflare_recipes.recipes",
            "hyperflare_recipes.recipes.deepseek41",
            "hyperflare_recipes.recipes.deepseek41.config",
        ):
            cls._saved[name] = sys.modules.get(name)
        for name in (
            "ignition",
            "ignition.components",
            "hyperflare_recipes",
            "hyperflare_recipes.components",
            "hyperflare_recipes.recipes",
            "hyperflare_recipes.recipes.deepseek41",
        ):
            stubs[name] = _package(name)
        ign_capacity = types.ModuleType("ignition.components.capacity")
        ign_capacity.request_capacity = lambda concurrency: concurrency
        stubs["ignition.components.capacity"] = ign_capacity
        collectives = types.ModuleType("hyperflare_recipes.components.collectives")
        collectives.ep_all_to_all_supports_alias = lambda: False
        stubs["hyperflare_recipes.components.collectives"] = collectives
        config = types.ModuleType("hyperflare_recipes.recipes.deepseek41.config")
        config.MAX_EP_SHADOW_EXPERTS = 64
        config.MAX_ELASTIC_EP_SHADOW_EXPERTS = 16
        config.TEXT_GEOMETRY = {"num_hidden_layers": 40}
        config.block_scaled_proposal_probabilities_enabled = lambda **kwargs: True
        config.can_alias_draft_ep_collective = lambda **kwargs: False
        config.draft_ep_max_local_tokens = lambda *args: 0
        stubs["hyperflare_recipes.recipes.deepseek41.config"] = config
        sys.modules.update(stubs)

        spec = importlib.util.spec_from_file_location(
            "_qualify_deepseek41_shadow_audit",
            REPO_ROOT / "qualify/deepseek41_dp_ep.py",
        )
        assert spec is not None and spec.loader is not None
        cls.qual = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.qual
        cls._module_name = spec.name
        spec.loader.exec_module(cls.qual)

    @classmethod
    def tearDownClass(cls) -> None:
        sys.modules.pop(cls._module_name, None)
        for name, previous in cls._saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

    @staticmethod
    def _params(*, shadow_experts: int = 0, budgets=None, encoding: str | None = "csf"):
        return SimpleNamespace(
            dp_ep_world_sizes=(2, 4, 8),
            effective_ep_max_local_tokens=lambda world_size: 4096,
            effective_ep_slab_max_local_tokens=lambda world_size: 4096,
            dp_ep_narrow_max_fleet_concurrency=0,
            speculation=None,
            proposal_probabilities_dtype="bfloat16",
            vocabulary_parallel_sampling=False,
            draft_quantization=SimpleNamespace(markov_head_quantization=None),
            vocabulary_parallel_world_sizes=(2, 4, 6),
            ep_dispatch_codec="mxfp8",
            ep_combine_codec="bf16",
            ep_expert_layout="interleaved",
            ep_hetero_recv_tokens=0,
            dp_ep_narrow_dma_mxfp8=False,
            max_concurrency=64,
            ep_shadow_experts=shadow_experts,
            expert_scale_compression=SimpleNamespace(encoding=encoding),
            _ep_shadow_layer_budgets=lambda: budgets,
        )

    @staticmethod
    def _rank_report(**overrides):
        report = {
            "world_size": 4,
            "dp_ep": True,
            "ep_dispatch_codec": "mxfp8",
            "ep_combine_codec": "bf16",
            "ep_expert_layout": "interleaved",
            "ep_max_local_tokens": 4096,
            "ep_hetero_recv_tokens": 0,
            "ep_draft_aliased": None,
            "dp_ep_narrow_max_fleet_concurrency": 0,
            "ep_slab_bytes": 573_308_928,
            "narrow_collective_slab_bytes": 0,
            "proposal_probabilities_dtype": None,
            "split_proposal_storage_bytes": 0,
        }
        report.update(overrides)
        return report

    def _ranks(self, count: int = 4, **overrides):
        return [self._rank_report(**overrides) for _ in range(count)]

    def test_legacy_report_with_disabled_shadow_passes_and_stale_capacities_fail(self) -> None:
        params = self._params(shadow_experts=0, encoding="csf")
        audit = self.qual.validate_dp_ep_memory_reports(self._ranks(), params)
        self.assertEqual(audit["ep_shadow_experts"], 0)
        self.assertNotIn("ep_shadow_csf_w13_record_capacity", audit)
        with self.assertRaisesRegex(AssertionError, "unexpected ep_shadow_csf_w13_record_capacity"):
            self.qual.validate_dp_ep_memory_reports(
                self._ranks(ep_shadow_csf_w13_record_capacity=[16] * 40), params
            )

    def test_uniform_csf_shadow_requires_complete_aligned_capacities(self) -> None:
        params = self._params(shadow_experts=4, budgets=None, encoding="csf")
        w13 = [64] * 40
        w2 = [32] * 40
        rank = self._rank_report(
            ep_shadow_experts=4,
            ep_shadow_layer_experts=None,
            ep_shadow_csf_w13_record_capacity=w13,
            ep_shadow_csf_w2_record_capacity=w2,
            ep_shadow_csf_quantization="mxfp4",
        )
        audit = self.qual.validate_dp_ep_memory_reports([dict(rank) for _ in range(4)], params)
        self.assertEqual(audit["ep_shadow_experts"], 4)
        self.assertIsNone(audit["ep_shadow_layer_experts"])
        self.assertEqual(audit["ep_shadow_csf_w13_record_capacity"], w13)
        self.assertEqual(audit["ep_shadow_csf_w2_record_capacity"], w2)
        self.assertEqual(audit["ep_shadow_csf_quantization"], "mxfp4")

        with self.assertRaisesRegex(AssertionError, "missing signed ep_shadow_csf_w13_record_capacity"):
            self.qual.validate_dp_ep_memory_reports(
                [dict(rank, ep_shadow_csf_w13_record_capacity=None), *(dict(rank) for _ in range(3))],
                params,
            )
        bad_alignment = list(w2)
        bad_alignment[0] = 20
        with self.assertRaisesRegex(AssertionError, r"ep_shadow_csf_w2_record_capacity\[0\].*divisible by 16"):
            self.qual.validate_dp_ep_memory_reports(
                [dict(rank, ep_shadow_csf_w2_record_capacity=bad_alignment), *(dict(rank) for _ in range(3))],
                params,
            )
        with self.assertRaisesRegex(AssertionError, "ep_shadow_csf_quantization"):
            self.qual.validate_dp_ep_memory_reports(
                [dict(rank, ep_shadow_csf_quantization="bf16"), *(dict(rank) for _ in range(3))],
                params,
            )
        diverged = dict(rank)
        diverged["ep_shadow_csf_w13_record_capacity"] = [80] * 40
        with self.assertRaisesRegex(AssertionError, "EP shadow metadata diverged from rank 0"):
            self.qual.validate_dp_ep_memory_reports(
                [dict(rank), dict(rank), diverged, dict(rank)],
                params,
            )
        with self.assertRaisesRegex(AssertionError, "ep_shadow_layer_experts"):
            self.qual.validate_dp_ep_memory_reports(
                [dict(rank, ep_shadow_layer_experts=[4] * 40), *(dict(rank) for _ in range(3))],
                params,
            )
        with self.assertRaisesRegex(AssertionError, "ep_shadow_experts="):
            self.qual.validate_dp_ep_memory_reports(
                [dict(rank, ep_shadow_experts=2), *(dict(rank) for _ in range(3))],
                params,
            )

    def test_elastic_csf_shadow_audits_zero_layer_capacities(self) -> None:
        params = self._params(shadow_experts=8, budgets=ELASTIC_K2_BUDGETS, encoding="csf")
        w13 = [64 if budget > 0 else 0 for budget in ELASTIC_K2_BUDGETS]
        w2 = [32 if budget > 0 else 0 for budget in ELASTIC_K2_BUDGETS]
        rank = self._rank_report(
            ep_shadow_experts=8,
            ep_shadow_layer_experts=list(ELASTIC_K2_BUDGETS),
            ep_shadow_csf_w13_record_capacity=w13,
            ep_shadow_csf_w2_record_capacity=w2,
            ep_shadow_csf_quantization="mxfp4",
        )
        audit = self.qual.validate_dp_ep_memory_reports([dict(rank) for _ in range(4)], params)
        self.assertEqual(audit["ep_shadow_layer_experts"], list(ELASTIC_K2_BUDGETS))
        self.assertEqual(audit["ep_shadow_csf_w13_record_capacity"], w13)
        for layer in (30, 31, 33, 35, 38, 39):
            self.assertEqual(audit["ep_shadow_csf_w13_record_capacity"][layer], 0)
            self.assertEqual(audit["ep_shadow_csf_w2_record_capacity"][layer], 0)

        # A K_l=0 cold layer must not carry padded signed capacity; an active layer must be aligned.
        cold_nonzero = list(w13)
        cold_nonzero[30] = 64
        with self.assertRaisesRegex(AssertionError, r"ep_shadow_csf_w13_record_capacity\[30\].*K_l=0"):
            self.qual.validate_dp_ep_memory_reports(
                [dict(rank, ep_shadow_csf_w13_record_capacity=cold_nonzero), *(dict(rank) for _ in range(3))],
                params,
            )
        active_unaligned = list(w2)
        active_unaligned[3] = 24
        with self.assertRaisesRegex(AssertionError, r"ep_shadow_csf_w2_record_capacity\[3\].*active shadow layer"):
            self.qual.validate_dp_ep_memory_reports(
                [dict(rank, ep_shadow_csf_w2_record_capacity=active_unaligned), *(dict(rank) for _ in range(3))],
                params,
            )
        wrong_budgets = list(ELASTIC_K2_BUDGETS)
        wrong_budgets[0] = 1
        with self.assertRaisesRegex(AssertionError, "ep_shadow_layer_experts"):
            self.qual.validate_dp_ep_memory_reports(
                [dict(rank, ep_shadow_layer_experts=wrong_budgets), *(dict(rank) for _ in range(3))],
                params,
            )
        with self.assertRaisesRegex(AssertionError, "length 39"):
            self.qual.validate_dp_ep_memory_reports(
                [dict(rank, ep_shadow_csf_w13_record_capacity=w13[:39]), *(dict(rank) for _ in range(3))],
                params,
            )

    def test_invalid_shadow_limits_fail_for_resolved_and_reported_budgets(self):
        for cap, budgets in (
            (64, [4] * 40), (17, [17] * 40), (16, [17] * 40), (8, [9] * 40),
            (4, [0] * 40), (0, [1] * 40), (4, [True] * 40),
            (65, None), (-1, None), (True, None), (4.0, None),
        ):
            ranks = self._ranks(ep_shadow_experts=cap, ep_shadow_layer_experts=budgets)
            with self.subTest(cap=cap, budgets=budgets):
                params = self._params(shadow_experts=cap, budgets=budgets, encoding=None)
                with self.assertRaisesRegex(AssertionError, "resolved parameters"):
                    self.qual.validate_dp_ep_memory_reports(ranks, params)
                params = self._params(shadow_experts=min(64, max(0, int(cap))), encoding=None)
                with self.assertRaisesRegex(AssertionError, "rank 0"):
                    self.qual.validate_dp_ep_memory_reports(ranks, params)

    def test_uniform_and_elastic_shadow_limits(self):
        for cap, budgets in ((64, None), (16, [16] * 40)):
            params = self._params(shadow_experts=cap, budgets=budgets, encoding=None)
            ranks = self._ranks(ep_shadow_experts=cap, ep_shadow_layer_experts=budgets)
            audit = self.qual.validate_dp_ep_memory_reports(ranks, params)
            self.assertEqual(audit["ep_shadow_experts"], cap)
            self.assertEqual(audit["ep_shadow_layer_experts"], budgets)

    def test_native_scale_shadow_rejects_csf_capacity_metadata(self) -> None:
        params = self._params(shadow_experts=4, budgets=None, encoding=None)
        rank = self._rank_report(
            ep_shadow_experts=4,
            ep_shadow_layer_experts=None,
            ep_shadow_csf_w13_record_capacity=None,
            ep_shadow_csf_w2_record_capacity=None,
            ep_shadow_csf_quantization=None,
        )
        audit = self.qual.validate_dp_ep_memory_reports([dict(rank) for _ in range(4)], params)
        self.assertEqual(audit["ep_shadow_experts"], 4)
        self.assertNotIn("ep_shadow_csf_w13_record_capacity", audit)
        with self.assertRaisesRegex(AssertionError, "unexpected ep_shadow_csf_w13_record_capacity"):
            self.qual.validate_dp_ep_memory_reports(
                [dict(rank, ep_shadow_csf_w13_record_capacity=[64] * 40), *(dict(rank) for _ in range(3))],
                params,
            )


if __name__ == "__main__":
    unittest.main()

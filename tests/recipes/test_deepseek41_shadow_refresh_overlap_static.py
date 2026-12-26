# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for overlapped elastic shadow-refresh copy planning."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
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


_SHADOW_REFRESH = _load_module_direct(
    "_deepseek41_shadow_refresh_overlap",
    "hyperflare_recipes/recipes/deepseek41/shadow_refresh_overlap.py",
)
plan_shadow_refresh_overlap = _SHADOW_REFRESH.plan_shadow_refresh_overlap
native_expert_position = _SHADOW_REFRESH.native_expert_position
estimated_transfer_us = _SHADOW_REFRESH.estimated_transfer_us


def _remote_slots(rank: int, count: int, *, world_size: int, total_experts: int) -> tuple[int, ...]:
    """First ``count`` strictly-remote global experts for ``rank`` under interleaved layout."""
    return tuple(
        expert
        for expert in range(total_experts)
        if expert % world_size != rank
    )[:count]


class ShadowRefreshOverlapTests(unittest.TestCase):
    def _two_rank_case(self, **overrides):
        source = [[(1, 3), (0, 2)]]
        target = [[(3, 5, 7), (0, 4)]]
        kwargs = {
            "step_durations_us": [2000, 2000],
            "world_size": 2,
            "total_experts": 8,
            "per_expert_bytes": 1000,
            "p2p_bandwidth_bps": 1_000_000,
        }
        kwargs.update(overrides)
        return plan_shadow_refresh_overlap(source, target, **kwargs)

    def test_constants_and_transfer_time_match_ember_contract(self):
        self.assertEqual(_SHADOW_REFRESH.DEFAULT_PER_EXPERT_BYTES, 18_800_656)
        self.assertEqual(_SHADOW_REFRESH.DEFAULT_P2P_BANDWIDTH_BPS, 27_000_000_000)
        self.assertEqual(
            estimated_transfer_us(
                _SHADOW_REFRESH.DEFAULT_PER_EXPERT_BYTES,
                _SHADOW_REFRESH.DEFAULT_P2P_BANDWIDTH_BPS,
            ),
            697,
        )
        self.assertEqual(estimated_transfer_us(1, 3), 333_334)
        self.assertEqual(estimated_transfer_us(0, 1), 0)

    def test_native_expert_position_layouts_and_validation(self):
        self.assertEqual(
            native_expert_position(
                5, world_size=4, total_experts=384, expert_layout="interleaved"
            ),
            (1, 1),
        )
        self.assertEqual(
            native_expert_position(
                5, world_size=4, total_experts=384, expert_layout="contiguous"
            ),
            (0, 5),
        )
        self.assertEqual(
            native_expert_position(
                100, world_size=4, total_experts=384, expert_layout="contiguous"
            ),
            (1, 4),
        )
        self.assertEqual(
            native_expert_position(
                383, world_size=4, total_experts=384, expert_layout="contiguous"
            ),
            (3, 95),
        )
        for kwargs in (
            {"expert_layout": "blocked"},
            {"world_size": 1},
            {"world_size": 3, "total_experts": 8},
            {"expert_layout": None},
        ):
            with self.assertRaises(ValueError):
                native_expert_position(1, **kwargs)
        with self.assertRaises(ValueError):
            native_expert_position(-1)
        with self.assertRaises(ValueError):
            native_expert_position(384)
        with self.assertRaises(ValueError):
            native_expert_position(True)

    def test_core_delta_copies_quiesce_tables_and_overlap(self):
        plan = self._two_rank_case()
        self.assertEqual(plan["schema"], "deepseek41.shadow-refresh-overlap.v1")
        self.assertEqual(plan["copy_count"], 4)
        self.assertEqual(plan["total_copy_bytes"], 4000)
        self.assertEqual(plan["total_estimated_us"], 4000)
        self.assertEqual(plan["copy_critical_path_us"], 3000)
        self.assertEqual(plan["total_step_us"], 4000)
        self.assertEqual(plan["overlapped_copy_us"], 3000)
        self.assertEqual(plan["exposed_copy_tail_us"], 0)
        self.assertEqual(plan["publish_step"], 1)
        self.assertEqual(plan["publish_after_steps"], 2)
        self.assertEqual(plan["publish_boundary_us"], 4000)
        self.assertTrue(plan["requires_quiesce"])
        self.assertEqual(plan["exposed_copy_indices"], [])

        copies = plan["copy_ops"]
        self.assertEqual(
            [
                (
                    op["layer"],
                    op["dst_rank"],
                    op["dst_slot"],
                    op["global_expert"],
                    op["src_rank"],
                    op["src_native_slot"],
                    op["requires_quiesce"],
                    op["start_us"],
                    op["end_us"],
                    op["step"],
                )
                for op in copies
            ],
            [
                (0, 0, 0, 3, 1, 1, True, 0, 1000, 0),
                (0, 0, 1, 5, 1, 2, True, 1000, 2000, 0),
                (0, 0, 2, 7, 1, 3, False, 2000, 3000, 1),
                (0, 1, 1, 4, 0, 2, True, 0, 1000, 0),
            ],
        )
        self.assertEqual(
            plan["quiesce_patches"],
            [
                {"layer": 0, "rank": 0, "slots": [0, 1]},
                {"layer": 0, "rank": 1, "slots": [1]},
            ],
        )
        rank0_table, rank1_table = plan["table_patches"]
        self.assertEqual(rank0_table["slots"], [3, 5, 7])
        expected_rank0 = [-1] * 8
        expected_rank0[3], expected_rank0[5], expected_rank0[7] = 4, 5, 6
        self.assertEqual(rank0_table["redirect_table"], expected_rank0)
        self.assertEqual(rank1_table["slots"], [0, 4])
        expected_rank1 = [-1] * 8
        expected_rank1[0], expected_rank1[4] = 4, 5
        self.assertEqual(rank1_table["redirect_table"], expected_rank1)

        self.assertEqual(
            [
                (s["rank"], s["copy_count"], s["bytes"], s["estimated_us"], s["copy_indices"])
                for s in plan["rank_streams"]
            ],
            [
                (0, 3, 3000, 3000, [0, 1, 2]),
                (1, 1, 1000, 1000, [3]),
            ],
        )
        self.assertEqual(
            [
                (s["step"], s["duration_us"], s["copy_indices"], s["copy_count"], s["bytes"], s["ranks"])
                for s in plan["steps"]
            ],
            [
                (0, 2000, [0, 1, 3], 3, 3000, [0, 1]),
                (1, 2000, [2], 1, 1000, [0]),
            ],
        )
        json.dumps(plan)

    def test_short_step_window_exposes_copy_tail(self):
        plan = self._two_rank_case(step_durations_us=[500])
        self.assertEqual(plan["copy_critical_path_us"], 3000)
        self.assertEqual(plan["total_step_us"], 500)
        self.assertEqual(plan["overlapped_copy_us"], 500)
        self.assertEqual(plan["exposed_copy_tail_us"], 2500)
        self.assertIsNone(plan["publish_step"])
        self.assertEqual(plan["publish_after_steps"], 1)
        self.assertEqual(plan["publish_boundary_us"], 3000)
        self.assertEqual(plan["exposed_copy_indices"], [0, 1, 2, 3])
        self.assertTrue(all(op["step"] is None for op in plan["copy_ops"]))
        self.assertEqual(plan["steps"][0]["copy_count"], 0)

    def test_single_fast_copy_hidden_in_one_step(self):
        plan = plan_shadow_refresh_overlap(
            [[(1,), (0,)]],
            [[(3,), (0,)]],
            step_durations_us=2000,
            world_size=2,
            total_experts=8,
            per_expert_bytes=1000,
            p2p_bandwidth_bps=1_000_000,
        )
        self.assertEqual(plan["copy_count"], 1)
        self.assertEqual(plan["copy_critical_path_us"], 1000)
        self.assertEqual(plan["overlapped_copy_us"], 1000)
        self.assertEqual(plan["exposed_copy_tail_us"], 0)
        self.assertEqual(plan["publish_step"], 0)
        self.assertEqual(plan["publish_after_steps"], 1)
        self.assertEqual(plan["publish_boundary_us"], 2000)
        self.assertEqual(
            plan["copy_ops"][0],
            {
                "index": 0,
                "layer": 0,
                "dst_rank": 0,
                "dst_slot": 0,
                "global_expert": 3,
                "src_rank": 1,
                "src_native_slot": 1,
                "bytes": 1000,
                "estimated_transfer_us": 1000,
                "requires_quiesce": True,
                "start_us": 0,
                "end_us": 1000,
                "step": 0,
            },
        )
        self.assertEqual(
            plan["quiesce_patches"], [{"layer": 0, "rank": 0, "slots": [0]}]
        )
        self.assertEqual(len(plan["table_patches"]), 1)
        self.assertEqual(plan["table_patches"][0]["rank"], 0)

    def test_growing_budget_new_slots_need_no_quiesce(self):
        plan = plan_shadow_refresh_overlap(
            [[(1, 3), (0, 2)]],
            [[(1, 3, 5, 7), (0, 2)]],
            step_durations_us=[2000],
            world_size=2,
            total_experts=8,
            per_expert_bytes=1000,
            p2p_bandwidth_bps=1_000_000,
        )
        self.assertFalse(plan["requires_quiesce"])
        self.assertEqual(plan["quiesce_patches"], [])
        self.assertEqual(plan["copy_count"], 2)
        self.assertTrue(all(not op["requires_quiesce"] for op in plan["copy_ops"]))
        self.assertEqual(
            [(op["dst_slot"], op["global_expert"], op["src_native_slot"]) for op in plan["copy_ops"]],
            [(2, 5, 2), (3, 7, 3)],
        )
        self.assertEqual(len(plan["table_patches"]), 1)
        table = plan["table_patches"][0]
        self.assertEqual(table["slots"], [1, 3, 5, 7])
        redirect = table["redirect_table"]
        self.assertEqual([redirect[1], redirect[3], redirect[5], redirect[7]], [4, 5, 6, 7])
        self.assertEqual(sum(value != -1 for value in redirect), 4)

    def test_retired_slots_clear_without_copies_or_quiesce(self):
        plan = plan_shadow_refresh_overlap(
            [[(1, 3, 5), (0, 2, 4)]],
            [[(1,), (0, 2)]],
            step_durations_us=[2000],
            world_size=2,
            total_experts=8,
            per_expert_bytes=1000,
            p2p_bandwidth_bps=1_000_000,
        )
        self.assertFalse(plan["requires_quiesce"])
        self.assertEqual(plan["copy_count"], 0)
        self.assertEqual(plan["total_copy_bytes"], 0)
        self.assertEqual(plan["copy_critical_path_us"], 0)
        self.assertEqual(plan["overlapped_copy_us"], 0)
        self.assertEqual(plan["exposed_copy_tail_us"], 0)
        self.assertIsNone(plan["publish_step"])
        self.assertEqual(plan["publish_after_steps"], 0)
        self.assertEqual(plan["publish_boundary_us"], 0)
        self.assertEqual(len(plan["table_patches"]), 2)
        rank0_table, rank1_table = plan["table_patches"]
        self.assertEqual(rank0_table["slots"], [1])
        self.assertEqual(rank0_table["redirect_table"][1], 4)
        self.assertEqual(sum(value != -1 for value in rank0_table["redirect_table"]), 1)
        self.assertEqual(rank1_table["slots"], [0, 2])
        self.assertEqual(rank1_table["redirect_table"][0], 4)
        self.assertEqual(rank1_table["redirect_table"][2], 5)
        self.assertEqual(sum(value != -1 for value in rank1_table["redirect_table"]), 2)
        self.assertEqual(plan["steps"][0]["copy_count"], 0)

    def test_zero_budget_and_empty_to_active_layers(self):
        plan = plan_shadow_refresh_overlap(
            [[(1, 3), (0, 2)], [(), ()]],
            [[(), ()], [(5,), (6,)]],
            step_durations_us=[2000],
            world_size=2,
            total_experts=8,
            per_expert_bytes=1000,
            p2p_bandwidth_bps=1_000_000,
        )
        self.assertFalse(plan["requires_quiesce"])
        self.assertEqual(plan["copy_count"], 2)
        self.assertEqual(
            [
                (op["layer"], op["dst_rank"], op["global_expert"], op["src_rank"], op["src_native_slot"])
                for op in plan["copy_ops"]
            ],
            [(1, 0, 5, 1, 2), (1, 1, 6, 0, 3)],
        )
        self.assertEqual(len(plan["table_patches"]), 4)
        for patch in plan["table_patches"]:
            if patch["layer"] == 0:
                self.assertEqual(patch["slots"], [])
                self.assertEqual(patch["redirect_table"], [-1] * 8)
            elif patch["rank"] == 0:
                self.assertEqual(patch["slots"], [5])
                self.assertEqual(patch["redirect_table"][5], 4)
            else:
                self.assertEqual(patch["slots"], [6])
                self.assertEqual(patch["redirect_table"][6], 4)

    def test_contiguous_layout_native_owner_and_slot(self):
        plan = plan_shadow_refresh_overlap(
            [[(4, 5), (0, 1)]],
            [[(5, 6), (1, 2)]],
            step_durations_us=[2000],
            world_size=2,
            total_experts=8,
            expert_layout="contiguous",
            per_expert_bytes=1000,
            p2p_bandwidth_bps=1_000_000,
        )
        self.assertTrue(plan["requires_quiesce"])
        self.assertEqual(
            [
                (op["dst_rank"], op["dst_slot"], op["global_expert"], op["src_rank"], op["src_native_slot"])
                for op in plan["copy_ops"]
            ],
            [
                (0, 0, 5, 1, 1),
                (0, 1, 6, 1, 2),
                (1, 0, 1, 0, 1),
                (1, 1, 2, 0, 2),
            ],
        )
        self.assertEqual(
            plan["quiesce_patches"],
            [
                {"layer": 0, "rank": 0, "slots": [0, 1]},
                {"layer": 0, "rank": 1, "slots": [0, 1]},
            ],
        )

    def test_noop_refresh_has_empty_plan(self):
        layers = [[(1, 3), (0, 2)]]
        plan = plan_shadow_refresh_overlap(
            layers,
            layers,
            step_durations_us=[2000],
            world_size=2,
            total_experts=8,
            per_expert_bytes=1000,
            p2p_bandwidth_bps=1_000_000,
        )
        self.assertEqual(plan["copy_count"], 0)
        self.assertEqual(plan["table_patches"], [])
        self.assertEqual(plan["quiesce_patches"], [])
        self.assertFalse(plan["requires_quiesce"])
        self.assertEqual(plan["publish_after_steps"], 0)
        self.assertIsNone(plan["publish_step"])
        self.assertEqual(
            [(s["rank"], s["copy_count"], s["bytes"], s["estimated_us"]) for s in plan["rank_streams"]],
            [(0, 0, 0, 0), (1, 0, 0, 0)],
        )

    def test_parallel_ranks_critical_path_is_max_not_sum_and_deterministic(self):
        source = [[(1, 3), (0, 2)]]
        target = [[(3, 5, 7), (0, 2)]]
        kwargs = {
            "step_durations_us": [2000],
            "world_size": 2,
            "total_experts": 8,
            "per_expert_bytes": 1000,
            "p2p_bandwidth_bps": 1_000_000,
        }
        plan = plan_shadow_refresh_overlap(source, target, **kwargs)
        self.assertEqual(plan["copy_count"], 3)
        self.assertEqual(plan["total_estimated_us"], 3000)
        self.assertEqual(plan["rank_streams"][0]["estimated_us"], 3000)
        self.assertEqual(plan["rank_streams"][1]["estimated_us"], 0)
        self.assertEqual(plan["copy_critical_path_us"], 3000)
        self.assertEqual(plan, plan_shadow_refresh_overlap(source, target, **kwargs))

    def test_production_geometry_uniform_k4_to_heterogeneous_budgets(self):
        world_size, total_experts = 4, 384
        source = [
            [_remote_slots(rank, 4, world_size=world_size, total_experts=total_experts) for rank in range(world_size)]
            for _ in range(40)
        ]
        target_budgets = [8] * 12 + [2] * 28
        target = [
            [
                _remote_slots(rank, budget, world_size=world_size, total_experts=total_experts)
                for rank in range(world_size)
            ]
            for budget in target_budgets
        ]
        self.assertEqual(sum(target_budgets), 152)
        plan = plan_shadow_refresh_overlap(
            source,
            target,
            step_durations_us=[27_000, 27_000],
            world_size=world_size,
            total_experts=total_experts,
        )
        # 12 hot layers gain 4 slots per rank beyond the retained k4 prefix; the
        # 28 balanced layers retain their first 2 slots and retire the rest.
        self.assertEqual(plan["copy_count"], 12 * 4 * world_size)
        self.assertEqual(plan["total_copy_bytes"], 192 * 18_800_656)
        self.assertEqual(plan["total_estimated_us"], 192 * 697)
        self.assertFalse(plan["requires_quiesce"])
        self.assertEqual(len(plan["table_patches"]), 40 * world_size)
        self.assertEqual(
            [(s["copy_count"], s["bytes"], s["estimated_us"]) for s in plan["rank_streams"]],
            [(48, 48 * 18_800_656, 48 * 697)] * world_size,
        )
        self.assertEqual(plan["copy_critical_path_us"], 48 * 697)
        self.assertEqual(plan["total_step_us"], 54_000)
        self.assertEqual(plan["overlapped_copy_us"], 33_456)
        self.assertEqual(plan["exposed_copy_tail_us"], 0)
        self.assertEqual(plan["publish_step"], 1)
        self.assertEqual(plan["publish_after_steps"], 2)
        self.assertEqual(plan["publish_boundary_us"], 54_000)
        self.assertEqual(sum(step["copy_count"] for step in plan["steps"]), 192)
        # One 27 ms step cannot hide the 33.456 ms per-rank copy stream.
        one_step = plan_shadow_refresh_overlap(
            source,
            target,
            step_durations_us=[27_000],
            world_size=world_size,
            total_experts=total_experts,
        )
        self.assertEqual(one_step["overlapped_copy_us"], 27_000)
        self.assertEqual(one_step["exposed_copy_tail_us"], 6456)
        self.assertIsNone(one_step["publish_step"])
        self.assertEqual(one_step["publish_boundary_us"], 33_456)

    def test_invalid_inputs_fail_closed(self):
        base = {
            "step_durations_us": [1000],
            "world_size": 2,
            "total_experts": 8,
            "per_expert_bytes": 1000,
            "p2p_bandwidth_bps": 1_000_000,
        }
        valid_source = [[(1, 3), (0, 2)]]
        valid_target = [[(3, 5), (0, 4)]]
        bad_cases = [
            ([[(1, 1), (0, 2)]], valid_target),  # source duplicate
            (valid_source, [[(3, 3), (0, 4)]]),  # target duplicate
            (valid_source, [[(0,), (0, 2)]]),  # target native expert
            (valid_source, [[(1, 9), (0, 2)]]),  # out of range
            (valid_source, [[(True,), (0, 2)]]),  # bool expert
            (valid_source, [[(3,), (0, 2)], [(3,), (0, 2)]]),  # layer mismatch
            ([[(1, 3)]], valid_target),  # rank mismatch
            ([], []),  # empty layers
            ("not-layers", valid_target),  # wrong container
            ([[(1, 3), "bad"]], valid_target),  # wrong rank container
        ]
        for source, target in bad_cases:
            with self.assertRaises(ValueError):
                plan_shadow_refresh_overlap(source, target, **base)

        invalid_kwargs_cases = [
            {"step_durations_us": 0},
            {"step_durations_us": []},
            {"step_durations_us": [1000, 0]},
            {"step_durations_us": False},
            {"world_size": 1},
            {"world_size": 3, "total_experts": 8},
            {"expert_layout": "blocked"},
            {"per_expert_bytes": 0},
            {"per_expert_bytes": True},
            {"p2p_bandwidth_bps": 0},
            {"p2p_bandwidth_bps": False},
        ]
        for overrides in invalid_kwargs_cases:
            kwargs = dict(base)
            kwargs.update(overrides)
            with self.assertRaises(ValueError):
                plan_shadow_refresh_overlap(valid_source, valid_target, **kwargs)


if __name__ == "__main__":
    unittest.main()

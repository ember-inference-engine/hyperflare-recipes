# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU tests for fixed-total per-layer shadow-slot planning."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import deepseek41_shadow_layer_budget_planner as planner
from scripts import deepseek41_shadow_profile as shadow_profile


def _write_trace(tmp: Path, rows: list[dict], name: str = "routes.jsonl") -> Path:
    path = tmp / name
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return path


class GeometryAndMemoryTests(unittest.TestCase):
    def test_byte_arithmetic_matches_config_geometry(self):
        expected_expert = (
            4608 * 2560 + 4608 * 160 + 5120 * 1152 + 5120 * 72 + 16
        )
        self.assertEqual(planner.per_expert_shadow_bytes(), expected_expert)
        self.assertEqual(planner.per_expert_shadow_bytes(), 18_800_656)
        self.assertEqual(planner.shadow_plan_bytes([0, 0, 0, 0]), 0)
        self.assertEqual(
            planner.shadow_plan_bytes([4, 0, 0, 0], total_experts=16),
            4 * expected_expert + 16 * 4,
        )

    def test_same_total_slots_never_adds_memory_and_zero_layers_release_maps(self):
        # Two hot layers absorb all 8 slots; two all-local cold layers go to zero.
        curves = [[0, 10, 19, 27, 34], [0, 9, 17, 24, 30], [0, 1, 2, 2, 2], [0, 0, 0, 0, 0]]
        budgets = planner.allocate_layer_slots(
            curves, total_slots=8, max_layer_slots=4
        )
        self.assertEqual(sum(budgets), 8)
        self.assertEqual(budgets, [4, 4, 0, 0])
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            rows = []
            for layer, ids in enumerate(
                (
                    [0, 1, 2, 3, 4, 5],
                    [0, 1, 2, 3, 4, 5],
                    [0, 4, 8, 12, 16, 20],
                    [0, 4, 8, 12, 16, 20],
                )
            ):
                rows.append({
                    "layer": layer, "rank": 0, "expert_ids": ids, "count": 1,
                })
            trace = planner.load_route_trace(
                _write_trace(tmp, rows), num_layers=4, total_experts=24
            )
            plan = planner.plan_layer_budgets(
                trace, total_slots=8, max_layer_slots=4
            )
        report = plan["report"]
        # Uniform 2 slots/layer would activate all 4 maps; our plan activates 2.
        self.assertEqual(report["total_slots"], 8)
        self.assertEqual(report["active_layers"], 2)
        self.assertLess(report["shadow_bytes_per_rank"],
                        report["uniform_planned_shadow_bytes_per_rank"])
        self.assertEqual(
            report["memory_delta_bytes_vs_uniform_plan"],
            -2 * 24 * 4,
        )

    def test_uniform_plan_is_none_when_total_slots_not_divisible(self):
        curves = [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]]
        budgets = planner.allocate_layer_slots(
            curves, total_slots=5, max_layer_slots=3
        )
        self.assertEqual(sum(budgets), 5)
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            rows = [
                {"layer": layer, "rank": 0, "expert_ids": [0, 1, 2, 3, 4, 5]}
                for layer in range(3)
            ]
            trace = planner.load_route_trace(
                _write_trace(tmp, rows), num_layers=3, total_experts=16
            )
            report = planner.plan_layer_budgets(
                trace, total_slots=5, max_layer_slots=3
            )["report"]
        self.assertIsNone(report["uniform_slots_per_layer"])
        self.assertIsNone(report["uniform_planned_shadow_bytes_per_rank"])
        self.assertIsNone(report["memory_delta_bytes_vs_uniform_plan"])


class TraceParsingAndReplayTests(unittest.TestCase):
    def test_trace_groups_each_remote_destination_peer_separately(self):
        rows = [
            {
                "layer": layer,
                "rank": 0,
                "count": 10,
                # local 0,4; rank1 owns 1,5; rank2 owns 2; rank3 owns 3
                "expert_ids": [0, 1, 2, 3, 4, 5],
            }
            for layer in range(40)
        ]
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trace = planner.load_route_trace(
                _write_trace(tmp, rows), world_size=4
            )
            reference_frequencies, reference_groups = shadow_profile._read_routes(
                _write_trace(tmp, rows), [e % 4 for e in range(384)], 4
            )
        layer0 = trace.layers[0]
        self.assertEqual(layer0.no_shadow_sends, 3 * 10)
        self.assertEqual(
            layer0.groups[0],
            {((1 << 1) | (1 << 5)): 10, (1 << 2): 10, (1 << 3): 10},
        )
        for expert in range(384):
            self.assertEqual(layer0.frequencies[expert],
                             reference_frequencies[0][expert])
        self.assertEqual(
            layer0.groups[0], dict(reference_groups[0][0])
        )

    def test_multi_peer_replay_matches_reference_shadow_profile_helpers(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            rows = [
                {
                    "layer": 0,
                    "rank": 0,
                    "count": 2,
                    "expert_ids": [1, 5, 9, 13, 2, 6],
                },
                {
                    "layer": 0,
                    "rank": 1,
                    "count": 3,
                    "expert_ids": [0, 4, 8, 12, 1, 5],
                },
            ]
            for layer in range(1, 40):
                rows.append({
                    "layer": layer,
                    "rank": 0,
                    "count": 1,
                    "expert_ids": [0, 4, 8, 12, 16, 20],
                })
            path = _write_trace(tmp, rows)
            trace = planner.load_route_trace(path, world_size=4)
            owners = trace.owners
            ranked = planner.frequency_order(trace.layers[0], 384)
            orders = [ranked] + [
                planner.bundle_order(trace.layers[0], owners, slots)
                for slots in range(1, 5)
            ]
            reference_frequencies, reference_groups = shadow_profile._read_routes(
                path, [e % 4 for e in range(384)], 4
            )
            self.assertEqual(trace.layers[0].groups, tuple(
                dict(groups) for groups in reference_groups[0]
            ))
            for slots in range(1, 5):
                expected_sends, _ = shadow_profile._replay(
                    ranked,
                    reference_groups[0],
                    [e % 4 for e in range(384)],
                    slots,
                )
                self.assertEqual(
                    planner.replay_layer_sends(
                        ranked, trace.layers[0], owners, slots
                    ),
                    expected_sends,
                )
                for order in orders:
                    expected_sends, _ = shadow_profile._replay(
                        order,
                        reference_groups[0],
                        [e % 4 for e in range(384)],
                        slots,
                    )
                    self.assertEqual(
                        planner.replay_layer_sends(
                            order, trace.layers[0], owners, slots
                        ),
                        expected_sends,
                    )
            self.assertEqual(trace.layers[0].no_shadow_sends, 7)

    def test_trace_validation_rejects_bad_rows_and_missing_layers(self):
        bad_rows = [
            {"layer": 40, "rank": 0, "expert_ids": [0, 1, 2, 3, 4, 5]},
            {"layer": 0, "rank": 4, "expert_ids": [0, 1, 2, 3, 4, 5]},
            {"layer": 0, "rank": 0, "expert_ids": [0, 1, 2, 3, 4]},
            {"layer": 0, "rank": 0, "expert_ids": [0, 1, 2, 3, 4, 4]},
            {"layer": 0, "rank": 0, "count": 0, "expert_ids": [0, 1, 2, 3, 4, 5]},
            {"layer": 0, "rank": 0, "expert_ids": [0, 1, 2, 3, 4, 384]},
        ]
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            for index, row in enumerate(bad_rows):
                with self.subTest(index=index), self.assertRaisesRegex(
                    ValueError, "invalid layer, rank, count or live top-6"
                ):
                    planner.load_route_trace(_write_trace(tmp, [row], f"bad-{index}"))
            partial = _write_trace(tmp, [bad_rows[0] | {"layer": 0}], "partial.jsonl")
            with self.assertRaisesRegex(ValueError, "missing samples for layers"):
                planner.load_route_trace(partial)

    def test_truncate_order_supplies_exact_slots_per_rank(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            rows = [
                {"layer": 0, "rank": rank, "expert_ids": [0, 1, 2, 3, 4, 5]}
                for rank in range(4)
            ]
            trace = planner.load_route_trace(
                _write_trace(tmp, rows),
                num_layers=1,
                total_experts=16,
                world_size=4,
            )
        owners = trace.owners
        order = planner.frequency_order(trace.layers[0], 16)
        for slots in range(0, 5):
            prefix = planner.truncate_order(
                order, trace.layers[0], owners, slots
            )
            if slots == 0:
                self.assertEqual(prefix, [])
                continue
            self.assertEqual(
                planner.replay_layer_sends(prefix, trace.layers[0], owners, slots),
                planner.replay_layer_sends(order, trace.layers[0], owners, slots),
            )
            # Some rank reaches exactly its slot budget at the final prefix expert,
            # so dropping that expert would leave that rank short.
            short = False
            for rank in range(4):
                remote_before = sum(
                    1 for expert in prefix[:-1] if owners[expert] != rank
                )
                if remote_before < slots:
                    short = True
            self.assertTrue(short)


class AllocationTests(unittest.TestCase):
    def test_dynamic_program_is_optimal_against_brute_force(self):
        curves = [
            [0, 7, 11, 13],
            [0, 5, 9, 12],
            [0, 6, 8, 9],
            [0, 1, 1, 1],
        ]
        budgets = planner.allocate_layer_slots(
            curves, total_slots=5, max_layer_slots=3
        )
        self.assertEqual(sum(budgets), 5)
        self.assertTrue(all(0 <= value <= 3 for value in budgets))
        chosen_value = sum(curve[slots] for curve, slots in zip(curves, budgets))
        best_value = -1
        from itertools import product
        for candidate in product(range(4), repeat=4):
            if sum(candidate) == 5:
                best_value = max(
                    best_value,
                    sum(curve[slots] for curve, slots in zip(curves, candidate)),
                )
        self.assertEqual(chosen_value, best_value)

    def test_layer_curves_are_monotone_and_bundle_aware(self):
        rows = [
            {
                "layer": layer,
                "rank": 0,
                # Two peer groups hit repeatedly; covering one bundle saves one group.
                "expert_ids": [0, 1, 5, 2, 6, 4],
                "count": 10,
            }
            for layer in range(2)
        ]
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trace = planner.load_route_trace(
                _write_trace(tmp, rows),
                num_layers=2,
                total_experts=16,
                world_size=4,
            )
        curves = planner.layer_benefit_curves(trace, max_layer_slots=4)
        for curve in curves:
            self.assertEqual(curve[0], 0)
            self.assertEqual(curve, sorted(curve))
            # Ranking by frequency: local 0/4 skipped, remote 1(rank1),2(rank2),5(rank1),6(rank2)
            # One slot can cover only one destination peer's one expert; full row needs both.
            self.assertLessEqual(curve[-1], trace.layers[0].no_shadow_sends)
        self.assertEqual(trace.layers[0].no_shadow_sends, 2 * 10)

    def test_plan_uses_fixed_total_and_reports_exact_replay(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            rows = []
            # Layer 0 high traffic; layer 1 medium; layers 2,3 cold.
            for layer, count in enumerate((100, 40, 2, 1)):
                rows.append({
                    "layer": layer,
                    "rank": 0,
                    "count": count,
                    "expert_ids": [0, 1, 2, 3, 4, 5],
                })
            trace = planner.load_route_trace(
                _write_trace(tmp, rows),
                num_layers=4,
                total_experts=16,
                world_size=4,
            )
            plan = planner.plan_layer_budgets(
                trace, total_slots=8, max_layer_slots=4
            )
        report = plan["report"]
        profile = plan["profile"]
        self.assertEqual(sum(profile["shadow_experts"]), 8)
        self.assertEqual(report["total_slots"], 8)
        self.assertEqual(report["remote_rows_deflected"],
                         report["no_shadow_remote_sends"] - report["remote_sends"])
        self.assertEqual(report["wire_bytes_saved"],
                         report["remote_rows_deflected"] *
                         planner.WIRE_BYTES_PER_REMOTE_ROW)
        owners = trace.owners
        for layer, (routing, slots, ids) in enumerate(zip(
            trace.layers, profile["shadow_experts"], profile["expert_ids"]
        )):
            replayed = planner.replay_layer_sends(ids, routing, owners, slots)
            self.assertEqual(replayed, report["per_layer"][layer]["remote_sends"])
        self.assertGreaterEqual(
            report["budgets"][0], report["budgets"][3]
        )


class ShapeContractTests(unittest.TestCase):
    def _forty_layer_trace(self, tmp: Path, hot_count: int = 12):
        rows = []
        for layer in range(40):
            rows.append({
                "layer": layer,
                "rank": 0,
                "count": 1000 if layer < hot_count else 1,
                "expert_ids": [0, 1, 2, 3, 4, 5],
            })
        return planner.load_route_trace(_write_trace(tmp, rows), world_size=4)

    def test_forty_layer_shape_contract_has_12_hot_and_reports_cap(self):
        with tempfile.TemporaryDirectory() as raw:
            trace = self._forty_layer_trace(Path(raw))
            plan = planner.plan_layer_budgets(trace)
        report, budgets = plan["report"], plan["profile"]["shadow_experts"]
        shape = report["shape_contract"]
        # 12*8 + 28*2 = 152 < 160, so the literal N1 shape caps the default total.
        self.assertTrue(shape["enabled"])
        self.assertEqual(shape["hot_layer_indices"], list(range(12)))
        self.assertEqual(shape["hot_layer_count"], 12)
        self.assertEqual(report["requested_total_slots"], 160)
        self.assertEqual(report["total_slots"], 152)
        self.assertEqual(shape["effective_total_slots"], 152)
        self.assertEqual(report["unallocated_slots"], 8)
        self.assertTrue(shape["shape_limited"])
        for layer, slots in enumerate(budgets):
            if layer < 12:
                self.assertGreaterEqual(slots, 6)
                self.assertLessEqual(slots, 8)
            else:
                self.assertGreaterEqual(slots, 0)
                self.assertLessEqual(slots, 2)
        self.assertEqual(max(budgets), report["required_ep_shadow_experts"])
        self.assertEqual(max(budgets), 8)
        self.assertEqual(report["uniform_slots_per_layer"], 4)
        self.assertLess(report["shadow_bytes_per_rank"],
                        report["uniform_planned_shadow_bytes_per_rank"])
        self.assertLess(report["memory_delta_bytes_vs_uniform_plan"], 0)

    def _sparse_forty_layer_trace(self, tmp: Path):
        rows = []
        for layer in range(40):
            remote = layer < 5
            rows.append({
                "layer": layer,
                "rank": 0,
                "count": 100 if remote else 1,
                # [0..5] interleaved on world=4 includes remote owners; the
                # all-local rows use experts owned by rank 0 only.
                "expert_ids": [0, 1, 2, 3, 4, 5] if remote else [0, 4, 8, 12, 16, 20],
            })
        return planner.load_route_trace(_write_trace(tmp, rows), world_size=4)

    def _all_local_forty_layer_trace(self, tmp: Path):
        rows = [
            {
                "layer": layer,
                "rank": 0,
                "count": 1,
                "expert_ids": [0, 4, 8, 12, 16, 20],
            }
            for layer in range(40)
        ]
        return planner.load_route_trace(_write_trace(tmp, rows), world_size=4)

    def test_sparse_forty_layer_shape_excludes_zero_send_layers(self):
        with tempfile.TemporaryDirectory() as raw:
            trace = self._sparse_forty_layer_trace(Path(raw))
            plan = planner.plan_layer_budgets(trace)
        report, budgets = plan["report"], plan["profile"]["shadow_experts"]
        shape = report["shape_contract"]
        self.assertTrue(shape["enabled"])
        self.assertEqual(shape["positive_send_layer_indices"], [0, 1, 2, 3, 4])
        self.assertEqual(shape["positive_send_layer_count"], 5)
        self.assertEqual(shape["zero_send_layer_indices"], list(range(5, 40)))
        self.assertEqual(shape["hot_layer_indices"], [0, 1, 2, 3, 4])
        self.assertEqual(shape["hot_layer_count"], 5)
        self.assertEqual(shape["shape_min_total_slots"], 30)
        self.assertEqual(shape["shape_max_total_slots"], 40)
        self.assertEqual(report["requested_total_slots"], 160)
        self.assertEqual(shape["effective_total_slots"], 40)
        self.assertEqual(report["total_slots"], 40)
        self.assertEqual(report["unallocated_slots"], 120)
        self.assertTrue(shape["shape_limited"])
        self.assertEqual(report["active_layers"], 5)
        self.assertEqual(report["zero_layers"], list(range(5, 40)))
        for layer, slots in enumerate(budgets):
            if layer < 5:
                self.assertGreaterEqual(slots, 6)
                self.assertLessEqual(slots, 8)
            else:
                self.assertEqual(slots, 0)
        self.assertEqual(sum(budgets), 40)
        self.assertEqual(sum(budgets[:5]), 40)
        self.assertEqual(max(budgets), 8)
        self.assertEqual(report["required_ep_shadow_experts"], 8)
        self.assertLess(report["shadow_bytes_per_rank"],
                        report["uniform_planned_shadow_bytes_per_rank"])
        self.assertLess(report["memory_delta_bytes_vs_uniform_plan"], 0)

    def test_all_local_forty_layer_trace_fails_closed_all_policies(self):
        with tempfile.TemporaryDirectory() as raw:
            trace = self._all_local_forty_layer_trace(Path(raw))
            for policy in ("cap-total", "expand-hot"):
                with self.assertRaisesRegex(ValueError, "no remote sends"):
                    planner.plan_layer_budgets(trace, shape_policy=policy)
            with self.assertRaisesRegex(ValueError, "no remote sends"):
                planner.plan_layer_budgets(trace, shape_contract=False)

    def test_shape_flags_are_validated_even_when_trace_has_fewer_layers(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            rows = [
                {
                    "layer": layer,
                    "rank": 0,
                    "count": 1,
                    "expert_ids": [0, 1, 2, 3, 4, 5],
                }
                for layer in range(4)
            ]
            trace = planner.load_route_trace(
                _write_trace(tmp, rows), num_layers=4, total_experts=16
            )
            with self.assertRaisesRegex(ValueError, "hot_max_slots"):
                planner.plan_layer_budgets(trace, hot_min_slots=10, hot_max_slots=8)
            with self.assertRaisesRegex(ValueError, "balanced_max_slots"):
                planner.plan_layer_budgets(trace, balanced_max_slots=-1)

    def test_expand_hot_policy_spends_exact_total_within_bounds(self):
        with tempfile.TemporaryDirectory() as raw:
            trace = self._forty_layer_trace(Path(raw))
            plan = planner.plan_layer_budgets(trace, shape_policy="expand-hot")
        report, budgets = plan["report"], plan["profile"]["shadow_experts"]
        shape = report["shape_contract"]
        self.assertEqual(report["total_slots"], 160)
        self.assertEqual(report["unallocated_slots"], 0)
        self.assertEqual(shape["hot_layer_count"], 14)
        self.assertFalse(shape["shape_limited"])
        for layer, slots in enumerate(budgets):
            if layer in shape["hot_layer_indices"]:
                self.assertGreaterEqual(slots, 6)
                self.assertLessEqual(slots, 8)
            else:
                self.assertGreaterEqual(slots, 0)
                self.assertLessEqual(slots, 2)

    def test_no_shape_contract_keeps_unconstrained_fixed_total_optimum(self):
        with tempfile.TemporaryDirectory() as raw:
            trace = self._forty_layer_trace(Path(raw))
            plan = planner.plan_layer_budgets(trace, shape_contract=False)
        report = plan["report"]
        self.assertEqual(report["total_slots"], 160)
        self.assertEqual(report["unallocated_slots"], 0)
        self.assertFalse(report["shape_contract"]["enabled"])

    def test_zero_total_slots_fail_closed_in_allocator_and_planner(self):
        with self.assertRaisesRegex(ValueError, "total_slots must be a positive integer"):
            planner.allocate_layer_slots(
                [[0, 1], [0, 1]], total_slots=0, max_layer_slots=1
            )
        with tempfile.TemporaryDirectory() as raw:
            trace = self._forty_layer_trace(Path(raw))
            with self.assertRaisesRegex(ValueError, "total_slots must be a positive integer"):
                planner.plan_layer_budgets(trace, total_slots=0)
            with self.assertRaisesRegex(ValueError, "total_slots"):
                planner.plan_layer_budgets(trace, total_slots=8)


class CliTests(unittest.TestCase):
    def test_cli_emits_profile_and_summary_and_writes_output(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            rows = [
                {
                    "layer": layer,
                    "rank": 0,
                    "count": 5,
                    "expert_ids": [0, 1, 2, 3, 4, 5],
                }
                for layer in range(4)
            ]
            trace = _write_trace(tmp, rows)
            out_path = tmp / "planned.json"
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = planner.main([
                    str(trace),
                    "--num-layers", "4",
                    "--total-experts", "16",
                    "--world-size", "4",
                    "--total-slots", "8",
                    "--max-layer-slots", "4",
                    "--output", str(out_path),
                ])
            self.assertEqual(code, 0)
            self.assertEqual(out.getvalue(), "")
            profile = json.loads(out_path.read_text(encoding="utf-8"))
            report = json.loads(err.getvalue())
            self.assertEqual(sum(profile["shadow_experts"]), 8)
            self.assertEqual(len(profile["expert_ids"]), 4)
            self.assertEqual(report["budgets"], profile["shadow_experts"])
            self.assertTrue(any(slots > 0 for slots in profile["shadow_experts"]))
            self.assertLessEqual(max(profile["shadow_experts"]), 4)
            self.assertEqual(
                report["required_ep_shadow_experts"], max(profile["shadow_experts"])
            )
            self.assertLessEqual(report["memory_delta_bytes_vs_uniform_plan"], 0)

    def test_cli_rejects_all_local_trace_fail_closed(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trace = _write_trace(tmp, [
                {
                    "layer": layer,
                    "rank": 0,
                    "expert_ids": [0, 4, 8, 12, 16, 20],
                }
                for layer in range(40)
            ])
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as raised:
                planner.main([str(trace)])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("no remote sends", err.getvalue())

    def test_cli_rejects_zero_total_slots_fail_closed(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trace = _write_trace(tmp, [
                {"layer": layer, "rank": 0, "expert_ids": [0, 1, 2, 3, 4, 5]}
                for layer in range(4)
            ])
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as raised:
                planner.main([
                    str(trace),
                    "--num-layers", "4",
                    "--total-experts", "16",
                    "--total-slots", "0",
                    "--max-layer-slots", "4",
                ])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("total_slots must be a positive integer", err.getvalue())

    def test_cli_rejects_zero_max_layer_slots_fail_closed(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trace = _write_trace(tmp, [
                {"layer": layer, "rank": 0, "expert_ids": [0, 1, 2, 3, 4, 5]}
                for layer in range(4)
            ])
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as raised:
                planner.main([
                    str(trace),
                    "--num-layers", "4",
                    "--total-experts", "16",
                    "--total-slots", "8",
                    "--max-layer-slots", "0",
                ])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("--max-layer-slots must be in [1, 16]", err.getvalue())

    def test_cli_rejects_impossible_total_slots(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            trace = _write_trace(tmp, [
                {"layer": layer, "rank": 0, "expert_ids": [0, 1, 2, 3, 4, 5]}
                for layer in range(4)
            ])
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as raised:
                planner.main([
                    str(trace),
                    "--num-layers", "4",
                    "--total-experts", "16",
                    "--total-slots", "17",
                    "--max-layer-slots", "4",
                ])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("total_slots", err.getvalue())


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks for scripts/deepseek41_shadow_profile_compare.py."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import deepseek41_shadow_profile_compare as compare  # noqa: E402

LAYERS = compare.DEFAULT_NUM_LAYERS
EXPERTS = compare.DEFAULT_TOTAL_EXPERTS
EXPERT_BYTES = compare.per_expert_shadow_bytes()
MAP_BYTES = EXPERTS * 4


def _write(tmp: Path, name: str, payload) -> Path:
    path = tmp / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _uniform_ids(layer_values, *, layers=LAYERS, experts=EXPERTS) -> dict:
    values = list(layer_values)
    return {"expert_ids": [list(values) for _ in range(layers)]}


def _trace_file(tmp: Path) -> Path:
    path = tmp / "routes.jsonl"
    rows = [
        {"layer": 0, "rank": 0, "count": 2, "expert_ids": [1, 5, 9, 13, 2, 6]},
        {"layer": 0, "rank": 1, "count": 3, "expert_ids": [0, 4, 8, 12, 1, 5]},
    ]
    for layer in range(1, LAYERS):
        rows.append({
            "layer": layer, "rank": 0, "count": 1,
            "expert_ids": [0, 4, 8, 12, 16, 20],
        })
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return path


class GeometryTests(unittest.TestCase):
    def test_exact_byte_arithmetic_matches_config_formula(self):
        expected = (
            4608 * 2560 + 4608 * 160 + 5120 * 1152 + 5120 * 72 + 16
        )
        self.assertEqual(EXPERT_BYTES, expected)
        self.assertEqual(EXPERT_BYTES, 18_800_656)
        self.assertEqual(
            compare.shadow_plan_bytes([0] * LAYERS), 0
        )
        budgets = [0] * LAYERS
        budgets[3] = 1
        self.assertEqual(
            compare.shadow_plan_bytes(budgets),
            EXPERT_BYTES + MAP_BYTES,
        )
        self.assertEqual(
            compare.shadow_plan_bytes([4] * LAYERS),
            LAYERS * (4 * EXPERT_BYTES + MAP_BYTES),
        )


class ProfileLoadingTests(unittest.TestCase):
    def test_shadow_experts_accepts_list_or_dict_and_rejects_scalar(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            budgets_list = [min(layer, 4) for layer in range(LAYERS)]
            counts = [0.0] * EXPERTS
            counts[1] = 7.0
            list_path = _write(tmp, "list.json", {
                "expert_ids": [[0, 4, 8, 12]] * LAYERS,
                "shadow_experts": budgets_list,
            })
            list_loaded = compare.load_profile(list_path)
            self.assertEqual(list_loaded["mode"], "expert_ids")
            self.assertEqual(list_loaded["budgets"], tuple(budgets_list))
            dict_budgets = {str(layer): (layer % 5) + 1 for layer in range(LAYERS)}
            dict_path = _write(tmp, "dict.json", {
                "counts": [counts] * LAYERS,
                "shadow_experts": dict_budgets,
            })
            dict_loaded = compare.load_profile(dict_path)
            self.assertEqual(dict_loaded["mode"], "counts")
            self.assertEqual(
                dict_loaded["budgets"],
                tuple(dict_budgets[str(layer)] for layer in range(LAYERS)),
            )
            self.assertEqual(compare.resolve_budgets(dict_loaded), dict_loaded["budgets"])
            # A scalar uniform int is not accepted in profile JSON by production.
            for index, scalar in enumerate((4, True, 0, "4", None)):
                bad = _write(tmp, f"scalar-{index}.json", {
                    "expert_ids": [[0]] * LAYERS,
                    "shadow_experts": scalar,
                })
                with self.subTest(scalar=scalar), self.assertRaisesRegex(
                    ValueError, "list or JSON object"
                ):
                    compare.load_profile(bad)
            # Budget-only profiles have no routing data and fail like production,
            # because a dict without counts/expert_ids/layers is treated as a bare
            # layer-keyed counts map and sees the non-integer "shadow_experts" key.
            only_list = _write(tmp, "only-list.json", {"shadow_experts": budgets_list})
            with self.assertRaisesRegex(ValueError, "non-integer layer key"):
                compare.load_profile(only_list)
            only_dict = _write(tmp, "only-dict.json", {"shadow_experts": dict_budgets})
            with self.assertRaisesRegex(ValueError, "non-integer layer key"):
                compare.load_profile(only_dict)
            bare_with_budget = tmp / "bare-with-budget.json"
            bare_with_budget.write_text(
                '{"0": [0], "1": [0], "shadow_experts": [1, 0]}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "non-integer layer key"):
                compare.load_profile(bare_with_budget, layers=2, experts=1)

    def test_shadow_experts_dict_validation_matches_config_parser(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            layers, experts = 2, 2
            counts = {"0": [0, 0], "1": [0, 0]}

            def _bad(name: str, shadow_experts, fragment: str, *, raw: str | None = None):
                path = tmp / name
                if raw is not None:
                    path.write_text(raw, encoding="utf-8")
                else:
                    path.write_text(
                        json.dumps({"counts": counts, "shadow_experts": shadow_experts}),
                        encoding="utf-8",
                    )
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, fragment):
                    compare.load_profile(path, layers=layers, experts=experts)

            _bad("dup.json", None, "duplicate layer key", raw=(
                '{"counts": {"0": [0, 0], "1": [0, 0]}, '
                '"shadow_experts": {"0": 0, "00": 1}}'
            ))
            _bad("missing.json", {"0": 1}, "cover layers")
            _bad("extra.json", {"0": 1, "1": 0, "2": 1}, "cover layers")
            _bad("nonint.json", {"0": 1, "x": 1}, "non-integer layer key")
            _bad("neg.json", [-1, 1], "non-negative integer")
            _bad("bool.json", [True, 1], "non-negative integer")
            _bad("float.json", [1.5, 1], "non-negative integer")
            _bad("str.json", ["1", 1], "non-negative integer")
            _bad("cap.json", [17, 1], "exceeds elastic limit")
            _bad("short-list.json", [1], "layer list length")
            _bad("zero.json", [0, 0], "at least one")
            # Direct max_slots > 16 is rejected whenever the profile defines budgets.
            valid = _write(tmp, "cap16.json", {
                "counts": [[0, 0], [0, 0]],
                "shadow_experts": [16, 0],
            })
            with self.assertRaisesRegex(ValueError, "exceeds elastic maximum"):
                compare.load_profile(valid, layers=layers, experts=experts, max_slots=17)

    def test_layer_keyed_counts_and_expert_ids_schema(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            counts = [0.0] * EXPERTS
            counts[0], counts[1] = 5.0, 2.5
            payload = {"counts": {str(layer): list(counts) for layer in range(LAYERS)}}
            loaded = compare.load_profile(_write(tmp, "counts.json", payload))
            self.assertEqual(loaded["mode"], "counts")
            self.assertEqual(loaded["entries"][7], tuple(counts))
            self.assertIsNone(loaded["budgets"])
            ids = _write(tmp, "ids.json", {
                "expert_ids": {str(layer): [layer, layer + 1] for layer in range(LAYERS)},
                "shadow_experts": {str(layer): 2 for layer in range(LAYERS)},
            })
            loaded_ids = compare.load_profile(ids)
            self.assertEqual(loaded_ids["mode"], "expert_ids")
            self.assertEqual(loaded_ids["entries"][4], (4, 5))
            self.assertEqual(loaded_ids["budgets"], (2,) * LAYERS)
            bare_list = _write(tmp, "bare-list.json", [list(counts) for _ in range(LAYERS)])
            self.assertEqual(compare.load_profile(bare_list)["mode"], "counts")
            bare_dict = _write(tmp, "bare-dict.json", {
                str(layer): list(counts) for layer in range(LAYERS)
            })
            bare_loaded = compare.load_profile(bare_dict)
            self.assertEqual(bare_loaded["mode"], "counts")
            self.assertEqual(bare_loaded["entries"][0], tuple(counts))

    def test_rejects_malformed_profiles(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            cases = [
                ({}, "cover layers"),
                ({"counts": [[0] * EXPERTS] * LAYERS, "expert_ids": [[0]] * LAYERS}, "at most one"),
                ({"counts": [[0] * EXPERTS] * (LAYERS - 1)}, "layer list length"),
                ({"counts": {str(i): [0] * EXPERTS for i in range(1, LAYERS + 1)}}, "cover layers"),
                ({"expert_ids": [[1, 1]] + [[0]] * (LAYERS - 1)}, "duplicate expert ID"),
                ({"expert_ids": [[EXPERTS]] + [[0]] * (LAYERS - 1)}, "out of range"),
                ({"expert_ids": [[True]] + [[0]] * (LAYERS - 1)}, "out of range"),
                ({"counts": [[0] * EXPERTS] * LAYERS, "shadow_experts": [0] * LAYERS}, "at least one"),
                ({"counts": [[0] * EXPERTS] * LAYERS, "shadow_experts": [17] + [0] * (LAYERS - 1)}, "exceeds elastic limit"),
                ({"counts": [[0] * (EXPERTS - 1)] * LAYERS}, "counts length"),
            ]
            for index, (payload, fragment) in enumerate(cases):
                path = _write(tmp, f"bad-{index}.json", payload)
                with self.subTest(index=index), self.assertRaisesRegex(ValueError, fragment):
                    compare.load_profile(path)
            # Duplicate integer layer keys through distinct JSON key spellings.
            dup = tmp / "dup.json"
            dup.write_text(
                '{"counts": {"0": [0, 0], "00": [0, 0], "1": [0, 0]}}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate layer key"):
                compare.load_profile(dup, layers=2, experts=2)
            nonfinite = tmp / "nan.json"
            nonfinite.write_text(
                '{"counts": ' + json.dumps([[0.0] * EXPERTS] * LAYERS).replace(
                    "0.0", "NaN", 1
                ) + "}",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "finite non-negative"):
                compare.load_profile(nonfinite)

    def test_resolve_budgets_requires_slots_only_when_profile_lacks_them(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            counts = _write(tmp, "counts.json", {"counts": [[1.0] * EXPERTS] * LAYERS})
            ids = _write(tmp, "ids.json", _uniform_ids([0, 1, 2, 3]))
            counts_profile = compare.load_profile(counts)
            ids_profile = compare.load_profile(ids)
            with self.assertRaisesRegex(ValueError, "supply a uniform slot count"):
                compare.resolve_budgets(counts_profile)
            with self.assertRaisesRegex(ValueError, "supply a uniform slot count"):
                compare.resolve_budgets(ids_profile)
            self.assertEqual(compare.resolve_budgets(counts_profile, 3), (3,) * LAYERS)
            for good in (1, 16, 17, 32, 64):
                self.assertEqual(
                    compare.resolve_budgets(ids_profile, good), (good,) * LAYERS
                )
            for bad in (0, 65, True, -1, 1.5, "4"):
                with self.assertRaisesRegex(ValueError, "slots|integer"):
                    compare.resolve_budgets(ids_profile, bad)
            with_budget = _write(tmp, "both.json", {
                "expert_ids": [[0]] * LAYERS, "shadow_experts": [1] * LAYERS,
            })
            loaded = compare.load_profile(with_budget)
            with self.assertRaisesRegex(ValueError, "already declares shadow_experts"):
                compare.resolve_budgets(loaded, 1)


class SelectionTests(unittest.TestCase):
    def test_expert_ids_skip_local_experts_before_truncation(self):
        ids = _uniform_ids([4, 8, 12, 0, 1, 5, 9, 2])
        with tempfile.TemporaryDirectory() as raw:
            profile = compare.load_profile(_write(Path(raw), "ids.json", ids))
        masks = compare.active_remote_masks(
            profile, (4,) * LAYERS, world_size=4, experts=EXPERTS, layout="interleaved"
        )
        rank0 = masks[0][0]
        rank1 = masks[0][1]
        self.assertEqual(rank0, sum(1 << e for e in (1, 5, 9, 2)))
        self.assertEqual(rank1, sum(1 << e for e in (4, 8, 12, 0)))

    def test_counts_use_only_positive_remote_counts_with_tie_order(self):
        counts = [0.0] * EXPERTS
        counts[0] = 100.0          # local to rank 0
        counts[1] = 2.0
        counts[5] = 2.0
        counts[2] = 1.0
        with tempfile.TemporaryDirectory() as raw:
            profile = compare.load_profile(
                _write(Path(raw), "counts.json", {"counts": [list(counts)] * LAYERS})
            )
        masks = compare.active_remote_masks(
            profile, (2,) * LAYERS, world_size=4, experts=EXPERTS, layout="interleaved"
        )
        rank0 = masks[0][0]
        # Local expert 0 is skipped; equal counts prefer lower global IDs.
        self.assertEqual(rank0, (1 << 1) | (1 << 5))
        # Rank 1 owns 1 and 5; its top two remote positives are 0 then 2.
        self.assertEqual(masks[0][1], (1 << 0) | (1 << 2))

    def test_contiguous_layout_owner_mapping(self):
        self.assertEqual(compare._owner(95, world_size=4, layout="contiguous", experts=384), 0)
        self.assertEqual(compare._owner(96, world_size=4, layout="contiguous", experts=384), 1)
        self.assertEqual(compare._owner(383, world_size=4, layout="contiguous", experts=384), 3)

    def test_zero_budget_layer_needs_no_selection_but_positive_budget_does(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            empty = _write(tmp, "empty.json", _uniform_ids([4, 8, 12, 0]))
            profile = compare.load_profile(empty)
            masks = compare.active_remote_masks(
                profile, (0,) * LAYERS, world_size=4, experts=EXPERTS, layout="interleaved"
            )
            self.assertEqual(masks[0], (0, 0, 0, 0))
            # For rank 0 every listed expert is local, so positive budget fails closed.
            all_local = _write(tmp, "local.json", _uniform_ids([0, 4, 8, 12]))
            local_profile = compare.load_profile(all_local)
            with self.assertRaisesRegex(ValueError, "layer 0 selects zero active remote experts for rank 0"):
                compare.active_remote_masks(
                    local_profile, (1,) * LAYERS, world_size=4, experts=EXPERTS,
                    layout="interleaved",
                )


class TraceReplayTests(unittest.TestCase):
    def _profiles(self, tmp: Path):
        a = _write(tmp, "a.json", {
            "expert_ids": [[4, 8, 12, 0, 1, 5, 9, 2]] * LAYERS,
            "shadow_experts": [4] + [0] * (LAYERS - 1),
        })
        b = _write(tmp, "b.json", {
            "expert_ids": [[0, 4, 8, 12, 1, 5, 9, 13, 2, 6]] * LAYERS,
            "shadow_experts": [6] + [0] * (LAYERS - 1),
        })
        return compare.load_profile(a), compare.load_profile(b)

    def test_trace_validation_rejects_bad_rows(self):
        bad_rows = [
            {"layer": LAYERS, "rank": 0, "expert_ids": [0, 1, 2, 3, 4, 5]},
            {"layer": 0, "rank": 4, "expert_ids": [0, 1, 2, 3, 4, 5]},
            {"layer": 0, "rank": 0, "expert_ids": [0, 1, 2, 3, 4]},
            {"layer": 0, "rank": 0, "expert_ids": [0, 1, 2, 3, 4, 4]},
            {"layer": 0, "rank": 0, "count": 0, "expert_ids": [0, 1, 2, 3, 4, 5]},
        ]
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            for index, row in enumerate(bad_rows):
                path = tmp / f"bad-{index}.jsonl"
                path.write_text(json.dumps(row) + "\n", encoding="utf-8")
                with self.subTest(index=index), self.assertRaisesRegex(
                    ValueError, "invalid layer, rank, count or live top-6|missing samples"
                ):
                    compare.read_trace(path, world_size=4)
            partial = tmp / "partial.jsonl"
            partial.write_text(
                json.dumps({"layer": 0, "rank": 0, "expert_ids": [0, 1, 2, 3, 4, 5]}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "missing samples for layers"):
                compare.read_trace(partial, world_size=4)

    def test_replay_reports_per_layer_deflection_and_wire_bytes(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            profile_a, profile_b = self._profiles(tmp)
            trace = compare.read_trace(_trace_file(tmp), world_size=4)
            # Layer 0 rank 0 crosses two peer owners (2 bundles * count 2); rank 1 has
            # one remote owner bundle * count 3 -> 7 no-shadow per-peer bundle sends.
            self.assertEqual(trace[1][0], 7)
            report = compare.compare_profiles(profile_a, profile_b, trace=trace, world_size=4)
        replay_a = report["trace"]["a"]
        replay_b = report["trace"]["b"]
        self.assertEqual(replay_a["no_shadow_remote_sends"], 7)
        # Profile A shadows only part of each rank-0 peer bundle, so both bundles still
        # send; rank 1's single peer bundle is fully covered. Deflected = 7 - 4 = 3.
        self.assertEqual(replay_a["remote_sends"], 4)
        self.assertEqual(replay_a["remote_rows_deflected"], 3)
        self.assertEqual(replay_a["wire_bytes_saved"], 3 * compare.WIRE_BYTES_PER_REMOTE_ROW)
        self.assertEqual(replay_b["remote_sends"], 0)
        self.assertEqual(replay_b["remote_rows_deflected"], 7)
        self.assertEqual(replay_b["wire_bytes_saved"], 7 * compare.WIRE_BYTES_PER_REMOTE_ROW)
        self.assertEqual(replay_a["per_layer"][0]["remote_sends"], 4)
        self.assertEqual(replay_a["per_layer"][1]["remote_sends"], 0)
        self.assertEqual(
            report["trace"]["delta_b_minus_a"],
            {
                "remote_sends": -4,
                "remote_rows_deflected": 4,
                "wire_bytes_saved": 4 * compare.WIRE_BYTES_PER_REMOTE_ROW,
            },
        )

    def test_cross_peer_bundles_count_once_per_remote_peer(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            path = tmp / "cross-peer.jsonl"
            rows = [{"layer": 0, "rank": 0, "count": 5, "expert_ids": [1, 2, 3, 0, 4, 8]}]
            for layer in range(1, LAYERS):
                rows.append({
                    "layer": layer, "rank": 0, "count": 1,
                    "expert_ids": [0, 4, 8, 12, 16, 20],
                })
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            trace = compare.read_trace(path, world_size=4)
            # The rank-0 row has one remote expert per peer rank 1/2/3: 3 bundles * 5.
            self.assertEqual(trace[1][0], 15)
            profiles = []
            for slots in (2, 3):
                loaded = compare.load_profile(_write(tmp, f"p{slots}.json", {
                    "expert_ids": [[1, 2, 3]] * LAYERS,
                    "shadow_experts": [slots] + [0] * (LAYERS - 1),
                }))
                profiles.append(compare.replay_profile(
                    loaded, loaded["budgets"], trace, world_size=4
                ))
            self.assertEqual(profiles[0]["no_shadow_remote_sends"], 15)
            self.assertEqual(profiles[0]["remote_sends"], 5)
            self.assertEqual(profiles[0]["remote_rows_deflected"], 10)
            self.assertEqual(profiles[0]["wire_bytes_saved"], 10 * compare.WIRE_BYTES_PER_REMOTE_ROW)
            self.assertEqual(profiles[1]["remote_sends"], 0)
            self.assertEqual(profiles[1]["remote_rows_deflected"], 15)

    def test_static_diff_tracks_budget_changes_and_same_budget_id_changes(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            profile_a, profile_b = self._profiles(tmp)
            report = compare.compare_profiles(profile_a, profile_b, world_size=4)
            self.assertEqual(
                report["static"]["delta_slots"],
                2,
            )
            self.assertEqual(
                report["static"]["delta_shadow_bytes_per_rank"],
                2 * EXPERT_BYTES,
            )
            self.assertEqual(report["static"]["changed_layers"], list(range(LAYERS)))
            self.assertEqual(
                report["static"]["budget_changes"][0],
                {
                    "layer": 0,
                    "a_slots": 4,
                    "b_slots": 6,
                    "delta_slots": 2,
                    "delta_shadow_bytes_per_rank": 2 * EXPERT_BYTES,
                },
            )
            same_budget = _write(tmp, "same.json", {
                "expert_ids": [[1, 5, 9, 2, 0, 4, 8, 12]] * LAYERS,
                "shadow_experts": [4] + [0] * (LAYERS - 1),
            })
            same_loaded = compare.load_profile(same_budget)
            report_ids = compare.compare_profiles(profile_a, same_loaded, world_size=4)
            self.assertEqual(report_ids["static"]["delta_slots"], 0)
            self.assertEqual(report_ids["static"]["delta_shadow_bytes_per_rank"], 0)
            self.assertEqual(report_ids["static"]["budget_changes"], [])
            self.assertEqual(report_ids["static"]["changed_layers"], list(range(LAYERS)))

    def test_zero_to_positive_budget_adds_map_bytes_exactly(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            payload = {
                "expert_ids": [[0, 4, 8, 12]] * LAYERS,
                "shadow_experts": [1] * LAYERS,
            }
            a = compare.load_profile(_write(tmp, "a.json", payload))
            b = compare.load_profile(_write(tmp, "b.json", payload))
            budgets = list(a["budgets"])
            zero = dict(a, budgets=tuple(0 for _ in budgets))
            one = dict(b, budgets=tuple([1] + [0] * (LAYERS - 1)))
            report = compare.compare_profiles(zero, one, world_size=4)
            self.assertEqual(
                report["static"]["delta_shadow_bytes_per_rank"], EXPERT_BYTES + MAP_BYTES
            )
            self.assertEqual(report["static"]["delta_slots"], 1)


class CliTests(unittest.TestCase):
    def test_cli_emits_json_and_fail_on_regression_tracks_bytes_and_sends(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            a = _write(tmp, "a.json", {
                "expert_ids": [[4, 8, 12, 0, 1, 5, 9, 2]] * LAYERS,
                "shadow_experts": [4] + [0] * (LAYERS - 1),
            })
            b = _write(tmp, "b.json", {
                "expert_ids": [[0, 4, 8, 12, 1, 5, 9, 13, 2, 6]] * LAYERS,
                "shadow_experts": [6] + [0] * (LAYERS - 1),
            })
            trace = _trace_file(tmp)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = compare.main([str(a), str(b), "--trace", str(trace),
                                     "--fail-on-regression"])
            report = json.loads(out.getvalue())
            self.assertEqual(code, 1)
            self.assertEqual(report["trace"]["delta_b_minus_a"]["remote_sends"], -4)
            self.assertIn("delta_shadow_bytes_per_rank", err.getvalue())
            # Swapping A/B lowers bytes but raises remote sends, so it still regresses.
            out2 = io.StringIO()
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(out2):
                code2 = compare.main([str(b), str(a), "--trace", str(trace),
                                      "--fail-on-regression"])
            self.assertEqual(code2, 1)
            swapped = json.loads(out2.getvalue())
            self.assertEqual(swapped["trace"]["delta_b_minus_a"]["remote_sends"], 4)
            self.assertEqual(swapped["static"]["delta_shadow_bytes_per_rank"], -2 * EXPERT_BYTES)
            # A same-send lower-budget profile passes --fail-on-regression.
            eight = _write(tmp, "eight.json", {
                "expert_ids": [[0, 4, 8, 12, 1, 5, 9, 13, 2, 6]] * LAYERS,
                "shadow_experts": [8] + [0] * (LAYERS - 1),
            })
            six = _write(tmp, "six.json", {
                "expert_ids": [[0, 4, 8, 12, 1, 5, 9, 13, 2, 6]] * LAYERS,
                "shadow_experts": [6] + [0] * (LAYERS - 1),
            })
            out3 = io.StringIO()
            with contextlib.redirect_stdout(out3):
                code3 = compare.main([str(eight), str(six), "--trace", str(trace),
                                      "--fail-on-regression"])
            self.assertEqual(code3, 0)
            better = json.loads(out3.getvalue())
            self.assertEqual(better["trace"]["delta_b_minus_a"]["remote_sends"], 0)
            self.assertEqual(better["static"]["delta_shadow_bytes_per_rank"], -2 * EXPERT_BYTES)

    def test_cli_requires_slots_for_profiles_without_shadow_experts(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            a = _write(tmp, "a.json", _uniform_ids([0, 1, 2, 3]))
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as raised:
                compare.main([str(a), str(a)])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("supply a uniform slot count", err.getvalue())
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = compare.main([str(a), str(a), "--a-slots", "4", "--b-slots", "4"])
            self.assertEqual(code, 0)
            report = json.loads(out.getvalue())
            self.assertEqual(report["static"]["delta_shadow_bytes_per_rank"], 0)

    def test_cli_accepts_uniform_slots_up_to_64_without_profile_budgets(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            a = _write(tmp, "a.json", _uniform_ids([0, 1, 2, 3]))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = compare.main([str(a), str(a), "--a-slots", "17", "--b-slots", "64"])
            self.assertEqual(code, 0)
            report = json.loads(out.getvalue())
            self.assertEqual(report["profiles"]["a"]["total_shadow_slots"], 17 * LAYERS)
            self.assertEqual(report["profiles"]["b"]["total_shadow_slots"], 64 * LAYERS)
            self.assertEqual(
                report["static"]["delta_shadow_bytes_per_rank"],
                (64 - 17) * LAYERS * EXPERT_BYTES,
            )
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as raised:
                compare.main([str(a), str(a), "--a-slots", "65", "--b-slots", "65"])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("uniform slots", err.getvalue())


if __name__ == "__main__":
    unittest.main()

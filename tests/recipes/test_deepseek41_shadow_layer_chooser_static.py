# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU contract tests for the shadow-layer counter chooser."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts/deepseek41_shadow_layer_chooser.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "deepseek41_shadow_layer_chooser_test_module", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


chooser = _load_module()
ChooserPolicy = chooser.ChooserPolicy
ChooserState = chooser.ChooserState
allocation_score = chooser.allocation_score
choose_layer_budgets = chooser.choose_layer_budgets
decide_window = chooser.decide_window
parse_counter_window = chooser.parse_counter_window
run_chooser = chooser.run_chooser
state_from_dict = chooser.state_from_dict
supported_layers = chooser.supported_layers
validate_profile_counts = chooser.validate_profile_counts


REMOTE_IDS = [1, 5, 9, 13, 17, 21]  # all owner 1 under interleaved world=4
LOCAL_IDS = [0, 4, 8, 12, 16, 20]  # all owner 0 under interleaved world=4


def _write_send_trace(path: Path, sends: list[int]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for layer, count in enumerate(sends):
            # Keep positive counts for owners 0 and 1 without changing the
            # requested per-layer remote-destination send count.
            local = dict(layer=layer, rank=0, expert_ids=LOCAL_IDS, count=1)
            print(json.dumps(local), file=stream)
            if count > 0:
                remote = dict(layer=layer, rank=0, expert_ids=REMOTE_IDS, count=count)
            else:
                remote = dict(layer=layer, rank=1, expert_ids=REMOTE_IDS, count=1)
            print(json.dumps(remote), file=stream)


def _owner_only_trace(path: Path, layer_sends: list[int]) -> None:
    """Write a trace whose positive counts belong to owner 0 only."""
    with path.open("w", encoding="utf-8") as stream:
        for layer, count in enumerate(layer_sends):
            rank = 0 if count == 0 else 1
            row = dict(layer=layer, rank=rank, expert_ids=LOCAL_IDS, count=count or 1)
            print(json.dumps(row), file=stream)


def _window(sends: list[int]):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "trace.jsonl"
        _write_send_trace(path, sends)
        return parse_counter_window(path)


class TestLayerSelectionAndBudgets(unittest.TestCase):
    def test_hot_twelve_get_eight_and_balanced_get_two_under_cap(self):
        sends = [100 + layer for layer in range(12)] + [5] * 28
        choice = choose_layer_budgets(sends)
        self.assertEqual(choice.hot_layers, tuple(range(12)))
        self.assertEqual(choice.budgets[:12], (8,) * 12)
        self.assertEqual(choice.budgets[12:], (2,) * 28)
        self.assertEqual(choice.slot_total, 152)
        self.assertLessEqual(choice.slot_total, 160)
        for layer in choice.hot_layers:
            self.assertIn(choice.budgets[layer], range(6, 9))
        for layer in range(12, 40):
            self.assertIn(choice.budgets[layer], range(0, 3))
        self.assertEqual(len(choice.active_layers), 40)

    def test_zero_remote_layers_get_zero_slots_and_are_not_active(self):
        sends = [100] * 12 + [5] * 27 + [0]
        choice = choose_layer_budgets(sends)
        self.assertEqual(choice.hot_layers, tuple(range(12)))
        self.assertEqual(choice.budgets[39], 0)
        self.assertNotIn(39, choice.active_layers)
        self.assertEqual(choice.slot_total, 150)
        self.assertEqual(sum(choice.budgets), choice.slot_total)

    def test_deterministic_tie_break_prefers_lower_layer_index(self):
        equal = choose_layer_budgets([10] * 40)
        self.assertEqual(equal.hot_layers, tuple(range(12)))
        # Boundary tie between layers 11 and 12: layer 11 wins deterministically.
        sends = [100] * 11 + [5, 5] + [1] * 27
        choice = choose_layer_budgets(sends)
        self.assertEqual(choice.hot_layers, tuple(range(11)) + (11,))
        self.assertNotIn(12, choice.hot_layers)

    def test_slot_cap_sheds_balanced_first_then_hot_down_to_floor(self):
        policy = ChooserPolicy(
            hot_layers=4,
            hot_slots=8,
            hot_min_slots=6,
            balanced_slots=2,
            slot_cap=30,
        )
        sends = [100] * 4 + [10] * 4 + [0] * 32
        choice = choose_layer_budgets(sends, policy)
        self.assertEqual(choice.budgets[:4], (8, 8, 8, 6))
        self.assertEqual(choice.budgets[4:8], (0, 0, 0, 0))
        self.assertEqual(choice.slot_total, 30)
        policy24 = ChooserPolicy(
            hot_layers=4,
            hot_slots=8,
            hot_min_slots=6,
            balanced_slots=2,
            slot_cap=24,
        )
        choice24 = choose_layer_budgets(sends, policy24)
        self.assertEqual(choice24.budgets[:4], (6, 6, 6, 6))
        self.assertEqual(choice24.slot_total, 24)
        with self.assertRaises(ValueError):
            choose_layer_budgets(
                sends,
                ChooserPolicy(
                    hot_layers=4,
                    hot_slots=8,
                    hot_min_slots=6,
                    balanced_slots=2,
                    slot_cap=20,
                ),
            )

    def test_fewer_positive_layers_than_hot_count(self):
        sends = [0] * 40
        sends[5] = 50
        sends[7] = 40
        choice = choose_layer_budgets(sends)
        self.assertEqual(choice.hot_layers, (5, 7))
        self.assertEqual(choice.budgets[5], 8)
        self.assertEqual(choice.budgets[7], 8)
        self.assertEqual(choice.slot_total, 16)
        self.assertEqual(choice.active_layers, (5, 7))

    def test_invalid_inputs_fail_closed(self):
        with self.assertRaises(ValueError):
            choose_layer_budgets([0] * 39)
        with self.assertRaises(ValueError):
            choose_layer_budgets([0] * 39 + [-1])
        with self.assertRaises(ValueError):
            choose_layer_budgets([0] * 39 + [True])
        with self.assertRaises(ValueError):
            allocation_score([0] * 39, [0] * 40)
        with self.assertRaises(ValueError):
            ChooserPolicy(hot_min_slots=9, hot_slots=8)
        with self.assertRaises(ValueError):
            ChooserPolicy(hot_slots=0, hot_min_slots=0, balanced_slots=0)
        with self.assertRaises(ValueError):
            ChooserPolicy(hot_slots=2, hot_min_slots=1, balanced_slots=4)
        with self.assertRaises(ValueError):
            ChooserPolicy(max_slots_per_layer=17)
        with self.assertRaises(ValueError):
            ChooserPolicy(required_windows=0)


class TestCounterParsing(unittest.TestCase):
    def test_multi_destination_row_counts_each_peer_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            rows = []
            for layer in range(40):
                if layer == 0:
                    ids = [1, 5, 9, 13, 2, 6]  # two remote peer owners: 1 and 2
                    rows.append(dict(layer=layer, rank=0, expert_ids=ids, count=10))
                else:
                    rows.append(dict(layer=layer, rank=0, expert_ids=LOCAL_IDS, count=1))
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            window = parse_counter_window(path)
        self.assertEqual(window.layer_sends[0], 20)
        self.assertEqual(window.layer_sends[1:], (0,) * 39)
        self.assertEqual(len(window.frequencies), 40)
        self.assertEqual(len(window.frequencies[0]), 384)
        self.assertEqual(window.frequencies[0][1], 10)
        self.assertEqual(window.frequencies[0][6], 10)
        self.assertEqual(window.frequencies[1][0], 1)

    def test_contiguous_layout_and_invalid_trace_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            rows = []
            for layer in range(40):
                # Under contiguous world=4, owner 0 has experts 0..95, so 1,5,9,13,17,21 are local.
                rows.append(dict(layer=layer, rank=0, expert_ids=[1, 5, 9, 13, 17, 21], count=2))
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            window = parse_counter_window(path, world_size=4, layout="contiguous")
            self.assertEqual(window.layer_sends, (0,) * 40)
            bad = Path(tmp) / "bad.jsonl"
            bad.write_text(json.dumps(dict(layer=0, rank=0, expert_ids=LOCAL_IDS, count=1)) + "\n")
            with self.assertRaises(ValueError):
                parse_counter_window(bad)
            with self.assertRaises(ValueError):
                parse_counter_window(path, world_size=3)
            with self.assertRaises(ValueError):
                parse_counter_window(path, layout="unknown")

    def test_supported_layers_requires_positive_counts_from_two_owners(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "good.jsonl"
            _write_send_trace(good, [100] + [0] * 39)
            window = parse_counter_window(good)
            self.assertEqual(supported_layers(window.frequencies), (True,) * 40)
            bad = root / "bad.jsonl"
            _owner_only_trace(bad, [0] * 40)
            owner_only = parse_counter_window(bad)
            self.assertEqual(supported_layers(owner_only.frequencies), (False,) * 40)
        with self.assertRaises(ValueError):
            validate_profile_counts(
                owner_only.frequencies,
                [4] * 40,
            )
        with self.assertRaises(ValueError):
            validate_profile_counts(window.frequencies, [0] * 40)
        validate_profile_counts(window.frequencies, [4] * 40)


class TestRefreshDecision(unittest.TestCase):
    def setUp(self):
        self.policy = ChooserPolicy(
            required_windows=2,
            min_windows_between_changes=0,
            min_gain_bps=500,
        )
        self.regime_a = _window([100] * 12 + [5] * 28)
        self.regime_b_sends = [5] * 20 + [100] * 12 + [5] * 8
        self.regime_b = _window(self.regime_b_sends)

    def test_initial_selection_then_stable_window(self):
        state, decision, choice = decide_window(ChooserState(), self.regime_a, self.policy)
        self.assertTrue(decision["changed"])
        self.assertEqual(decision["reason"], "initial")
        self.assertEqual(state.active_budgets, choice.budgets)
        active = state.active_budgets
        state2, decision2, _ = decide_window(state, self.regime_a, self.policy)
        self.assertFalse(decision2["changed"])
        self.assertEqual(decision2["reason"], "stable")
        self.assertEqual(state2.active_budgets, active)

    def test_small_noise_gain_below_threshold_does_not_change(self):
        state, _, _ = decide_window(ChooserState(), self.regime_a, self.policy)
        # Swap boundary layers 11/12 with a tiny pressure difference: candidate differs
        # but the pressure score gain is only a few bps, below policy.min_gain_bps=500.
        noisy = [100] * 11 + [100, 101] + [5] * 27
        window = _window(noisy)
        state2, decision, choice = decide_window(state, window, self.policy)
        self.assertNotEqual(choice.budgets, state.active_budgets)
        self.assertFalse(decision["changed"])
        self.assertEqual(decision["reason"], "below_gain_threshold")
        self.assertGreater(decision["gain_bps"], 0)
        self.assertLess(decision["gain_bps"], 500)
        self.assertEqual(state2.active_budgets, state.active_budgets)
        self.assertIsNone(state2.pending_budgets)

    def test_hysteresis_requires_consecutive_windows(self):
        state, _, _ = decide_window(ChooserState(), self.regime_a, self.policy)
        state1, d1, _ = decide_window(state, self.regime_b, self.policy)
        self.assertFalse(d1["changed"])
        self.assertEqual(d1["reason"], "pending_confirmation")
        self.assertEqual(d1["pending_windows"], 1)
        self.assertEqual(state1.active_budgets, state.active_budgets)
        self.assertIsNotNone(state1.pending_budgets)
        state2, d2, _ = decide_window(state1, self.regime_b, self.policy)
        self.assertTrue(d2["changed"])
        self.assertEqual(d2["reason"], "accepted_shift")
        self.assertNotEqual(state2.active_budgets, state.active_budgets)
        self.assertEqual(state2.pending_windows, 0)

    def test_pending_candidate_resets_when_shift_changes(self):
        policy = ChooserPolicy(
            required_windows=3,
            min_windows_between_changes=0,
            min_gain_bps=500,
        )
        state, _, _ = decide_window(ChooserState(), self.regime_a, policy)
        regime_c = _window([5] * 28 + [100] * 12)
        s1, d1, _ = decide_window(state, self.regime_b, policy)
        self.assertEqual(d1["pending_windows"], 1)
        s2, d2, _ = decide_window(s1, regime_c, policy)
        self.assertEqual(d2["reason"], "pending_confirmation")
        self.assertEqual(d2["pending_windows"], 1)
        self.assertNotEqual(s2.pending_budgets, s1.pending_budgets)
        s3, d3, _ = decide_window(s2, regime_c, policy)
        self.assertEqual(d3["pending_windows"], 2)
        self.assertFalse(d3["changed"])
        s4, d4, _ = decide_window(s3, regime_c, policy)
        self.assertTrue(d4["changed"])
        self.assertEqual(s4.active_budgets, s2.pending_budgets)

    def test_cooldown_blocks_immediate_rechange_after_acceptance(self):
        policy = ChooserPolicy(
            required_windows=2,
            min_windows_between_changes=3,
            min_gain_bps=500,
        )
        state, _, _ = decide_window(ChooserState(), self.regime_a, policy)
        # Window 1 and 2 after initial change: pending but blocked by cooldown (3 windows).
        s1, d1, _ = decide_window(state, self.regime_b, policy)
        self.assertEqual(d1["reason"], "pending_confirmation")
        s2, d2, _ = decide_window(s1, self.regime_b, policy)
        self.assertEqual(d2["reason"], "cooldown")
        self.assertEqual(d2["pending_windows"], 2)
        self.assertFalse(d2["changed"])
        s3, d3, _ = decide_window(s2, self.regime_b, policy)
        self.assertTrue(d3["changed"])
        self.assertEqual(d3["reason"], "accepted_shift")
        # Immediately shifting back must wait a full cooldown again.
        s4, d4, _ = decide_window(s3, self.regime_a, policy)
        self.assertFalse(d4["changed"])
        self.assertEqual(d4["pending_windows"], 1)
        s5, d5, _ = decide_window(s4, self.regime_a, policy)
        self.assertFalse(d5["changed"])
        self.assertEqual(d5["reason"], "cooldown")
        s6, d6, _ = decide_window(s5, self.regime_a, policy)
        self.assertTrue(d6["changed"])
        self.assertEqual(s6.active_budgets, state.active_budgets)

    def test_no_remote_traffic_keeps_active_or_fails_closed(self):
        state, _, _ = decide_window(ChooserState(), self.regime_a, self.policy)
        empty = _window([0] * 40)
        state2, decision, _ = decide_window(state, empty, self.policy)
        self.assertFalse(decision["changed"])
        self.assertEqual(decision["reason"], "no_remote_traffic")
        self.assertEqual(state2.active_budgets, state.active_budgets)
        with self.assertRaises(ValueError):
            decide_window(ChooserState(), empty, self.policy)

    def test_owner_only_layer_is_not_selected_for_positive_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "mixed.jsonl"
            rows = []
            for layer in range(40):
                if layer == 0:
                    # Three source ranks route to owner 0 only: high sends but
                    # rank 0 has no positive remote expert.
                    for rank in (1, 2, 3):
                        rows.append(dict(
                            layer=layer, rank=rank, expert_ids=LOCAL_IDS, count=100,
                        ))
                else:
                    rows.append(dict(
                        layer=layer, rank=0, expert_ids=LOCAL_IDS, count=1,
                    ))
                    if layer == 1:
                        rows.append(dict(
                            layer=layer, rank=0, expert_ids=REMOTE_IDS, count=50,
                        ))
                    else:
                        rows.append(dict(
                            layer=layer, rank=1, expert_ids=REMOTE_IDS, count=1,
                        ))
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            window = parse_counter_window(path)
        self.assertEqual(window.layer_sends[0], 300)
        self.assertEqual(window.layer_sends[1], 50)
        result = run_chooser([window], self.policy)
        self.assertEqual(result["shadow_experts"][0], 0)
        self.assertEqual(result["shadow_experts"][1], 8)
        self.assertEqual(result["slot_total"], 8)
        self.assertIn(0, result["decision"]["unsupported_layers"])
        validate_profile_counts(result["counts"], result["shadow_experts"])

    def test_retained_owner_only_window_uses_prior_valid_counts_or_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            owner_only_path = root / "owner-only.jsonl"
            _owner_only_trace(owner_only_path, [0] * 40)
            owner_only = parse_counter_window(owner_only_path)
        with self.assertRaises(ValueError):
            run_chooser(
                [owner_only],
                self.policy,
                initial_state=ChooserState(active_budgets=(4,) * 40),
            )
        expected = run_chooser([self.regime_a], self.policy)
        result = run_chooser([self.regime_a, owner_only], self.policy)
        self.assertEqual(result["shadow_experts"], expected["shadow_experts"])
        self.assertEqual(result["reason"], "no_remote_traffic")
        self.assertEqual(result["counts_window_index"], 0)
        validate_profile_counts(result["counts"], result["shadow_experts"])

    def test_owner_only_rank_witness_fails_closed_with_active_uniform_profile(self):
        # All source ranks route only to rank-0-owned experts: rank 0 has no
        # positive remote count, so production counts-mode selection rejects.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "owner-only-witness.jsonl"
            rows = [
                dict(layer=layer, rank=rank, expert_ids=LOCAL_IDS, count=1)
                for layer in range(40)
                for rank in (1, 2, 3)
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            witness = parse_counter_window(path)
        self.assertEqual(witness.layer_sends, (3,) * 40)
        self.assertEqual(supported_layers(witness.frequencies), (False,) * 40)
        active = ChooserState(active_budgets=(4,) * 40)
        state, decision, _ = decide_window(active, witness, self.policy)
        self.assertEqual(decision["reason"], "no_remote_traffic")
        self.assertEqual(state.active_budgets, active.active_budgets)
        with self.assertRaises(ValueError):
            run_chooser([witness], self.policy, initial_state=active)

    def test_state_from_dict_accepts_full_chooser_output(self):
        result = run_chooser([self.regime_a], self.policy)
        restored = state_from_dict(result)
        self.assertEqual(restored.active_budgets, tuple(result["shadow_experts"]))
        self.assertEqual(restored.windows_since_change, 0)
        self.assertEqual(state_from_dict({"state": result["state"]}), restored)

    def test_custom_hot_min_below_balanced_preserves_hot_layer_classification(self):
        policy = ChooserPolicy(
            hot_layers=4,
            hot_slots=2,
            hot_min_slots=1,
            balanced_slots=2,
            slot_cap=160,
        )
        window = _window([100] * 4 + [10] * 36)
        result = run_chooser([window], policy)
        self.assertEqual(result["hot_layers"][:4], [0, 1, 2, 3])
        self.assertEqual(len(result["hot_layers"]), 4)

    def test_default_policy_accepts_active_shift_on_third_window(self):
        policy = ChooserPolicy()
        active = ChooserState(active_budgets=(4,) * 40)
        result = run_chooser(
            [self.regime_b, self.regime_b, self.regime_b],
            policy,
            initial_state=active,
        )
        self.assertEqual(
            [item["reason"] for item in result["history"]],
            ["pending_confirmation", "cooldown", "accepted_shift"],
        )
        self.assertTrue(result["changed"])
        self.assertTrue(result["any_changed"])
        self.assertEqual(result["change_count"], 1)

    def test_state_roundtrip_and_validation(self):
        state, _, _ = decide_window(ChooserState(), self.regime_a, self.policy)
        roundtrip = state_from_dict(state.to_dict())
        self.assertEqual(roundtrip, state)
        with self.assertRaises(ValueError):
            state_from_dict({})
        with self.assertRaises(ValueError):
            state_from_dict({"active_budgets": [4] * 40})
        with self.assertRaises(ValueError):
            state_from_dict({"state": {}})
        with self.assertRaises(ValueError):
            state_from_dict({"foo": 1})
        with self.assertRaises(ValueError):
            state_from_dict({"shadow_experts": [4] * 40})
        with self.assertRaises(ValueError):
            state_from_dict({
                "active_budgets": [4] * 40,
                "pending_budgets": None,
                "pending_windows": 0,
                "windows_since_change": 0,
                "unknown": True,
            })
        with self.assertRaises(ValueError):
            state_from_dict({
                "state": state.to_dict(),
                "active_budgets": state.active_budgets,
            })
        with self.assertRaises(ValueError):
            state_from_dict({"state": state.to_dict(), "unexpected": 1})
        with self.assertRaises(ValueError):
            state_from_dict({"active_budgets": [4] * 39})
        with self.assertRaises(ValueError):
            state_from_dict({"active_budgets": [4] * 40, "pending_windows": 2})
        with self.assertRaises(ValueError):
            state_from_dict({
                "active_budgets": [0] * 40,
                "pending_budgets": None,
                "pending_windows": 0,
                "windows_since_change": 0,
            })

    def test_run_chooser_returns_profile_counts_and_history(self):
        result = run_chooser([self.regime_a, self.regime_a], self.policy)
        self.assertEqual(result["schema"], "deepseek41.shadow-layer-chooser.v1")
        self.assertEqual(len(result["shadow_experts"]), 40)
        self.assertEqual(sum(result["shadow_experts"]), 152)
        self.assertEqual(len(result["counts"]), 40)
        self.assertEqual(len(result["counts"][0]), 384)
        self.assertEqual(len(result["history"]), 2)
        self.assertFalse(result["changed"])
        self.assertEqual(result["reason"], "stable")
        validate_profile_counts(result["counts"], result["shadow_experts"])


class TestChooserCli(unittest.TestCase):
    def test_cli_emits_valid_profile_from_successive_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace_a = root / "window-a.jsonl"
            trace_b = root / "window-b.jsonl"
            _write_send_trace(trace_a, [100] * 12 + [5] * 28)
            _write_send_trace(trace_b, [5] * 20 + [100] * 12 + [5] * 8)
            active = root / "active.json"
            active.write_text(json.dumps({"shadow_experts": [4] * 40}), encoding="utf-8")
            output = root / "selected.json"
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    str(trace_a),
                    str(trace_b),
                    str(trace_b),
                    "--active-profile",
                    str(active),
                    "--required-windows",
                    "2",
                    "--min-windows-between-changes",
                    "0",
                    "--output",
                    str(output),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema"], "deepseek41.shadow-layer-chooser.v1")
        self.assertTrue(payload["changed"])
        self.assertEqual(payload["reason"], "accepted_shift")
        self.assertEqual(payload["decision"]["active_score"], 5_360)
        self.assertEqual(payload["decision"]["candidate_score"], 9_880)
        self.assertEqual(payload["decision"]["gain_bps"], 8_432)
        self.assertEqual(len(payload["shadow_experts"]), 40)
        self.assertLessEqual(sum(payload["shadow_experts"]), 160)
        self.assertEqual(payload["slot_total"], sum(payload["shadow_experts"]))
        self.assertEqual(payload["shadow_experts"][20:32], [8] * 12)
        self.assertEqual(len(payload["hot_layers"]), 12)
        self.assertEqual(len(payload["counts"]), 40)
        self.assertEqual(len(payload["counts"][0]), 384)
        validate_profile_counts(payload["counts"], payload["shadow_experts"])

    def test_cli_state_input_accepts_previous_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace_a = root / "window-a.jsonl"
            trace_b = root / "window-b.jsonl"
            _write_send_trace(trace_a, [100] * 12 + [5] * 28)
            _write_send_trace(trace_b, [5] * 20 + [100] * 12 + [5] * 8)
            first_path = root / "first.json"
            second_path = root / "second.json"
            first = subprocess.run(
                [sys.executable, str(SCRIPT), str(trace_a), "--output", str(first_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(first.returncode, 0, first.stderr)
            second = subprocess.run(
                [
                    sys.executable, str(SCRIPT), str(trace_b),
                    "--state", str(first_path),
                    "--output", str(second_path),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(second.returncode, 0, second.stderr)
            first_payload = json.loads(first_path.read_text(encoding="utf-8"))
            second_payload = json.loads(second_path.read_text(encoding="utf-8"))
        self.assertEqual(second_payload["state"]["active_budgets"],
                         first_payload["shadow_experts"])
        self.assertFalse(second_payload["changed"])
        self.assertEqual(second_payload["reason"], "pending_confirmation")
        self.assertEqual(second_payload["state"]["pending_windows"], 1)
        validate_profile_counts(second_payload["counts"], second_payload["shadow_experts"])

    def test_cli_rejects_invalid_policy_and_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = root / "trace.jsonl"
            _write_send_trace(trace, [100] * 40)
            bad = subprocess.run(
                [sys.executable, str(SCRIPT), str(trace), "--hot-min-slots", "9"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad.returncode, 0)
            missing = subprocess.run(
                [sys.executable, str(SCRIPT), str(root / "missing.jsonl")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(missing.returncode, 0)
            empty_state = root / "empty-state.json"
            empty_state.write_text("{}", encoding="utf-8")
            bad_state = subprocess.run(
                [
                    sys.executable, str(SCRIPT), str(trace),
                    "--state", str(empty_state),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_state.returncode, 0)


class TestChooserStaticGuards(unittest.TestCase):
    def test_pure_stdlib_no_runtime_or_p2p_imports(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("SPDX-License-Identifier: Apache-2.0", source)
        self.assertNotIn("import torch", source)
        self.assertNotIn("from torch", source)
        self.assertNotIn("ignition", source)
        self.assertNotIn("b12x", source)
        self.assertIn("from deepseek41_shadow_profile import _read_routes", source)


if __name__ == "__main__":
    unittest.main()

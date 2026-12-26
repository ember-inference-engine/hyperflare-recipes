# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contract tests for the DeepSeek V4.1 pre-pack manifest gate."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/manifest_gate.py"
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_manifest_gate.py"
PRESETS_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/shadow_presets.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gate = _load_module("_deepseek41_manifest_gate_test", MODULE_PATH)
presets_spec = importlib.util.spec_from_file_location(
    "_deepseek41_shadow_presets_test", PRESETS_PATH,
)
assert presets_spec is not None and presets_spec.loader is not None
presets = importlib.util.module_from_spec(presets_spec)
presets_spec.loader.exec_module(presets)
script = _load_module("_deepseek41_manifest_gate_script_test", SCRIPT_PATH)


def _dp_ep_manifest(**overrides) -> dict:
    manifest = {
        "dp_ep": True,
        "ep_dispatch_codec": "mxfp8",
        "ep_combine_codec": "bf16",
        "ep_expert_layout": "interleaved",
        "ep_max_local_tokens": 4096,
    }
    manifest.update(overrides)
    return manifest


def _shadow_csf_manifest(
    *, shadow_experts: int = 4, layer_budgets: list[int] | None = None,
    selection: str = "router_correction_bias", **overrides,
) -> dict:
    manifest = _dp_ep_manifest(
        expert_scale_compression="csf",
        ep_shadow_experts=shadow_experts,
        ep_shadow_selection=selection,
    )
    if layer_budgets is not None:
        manifest["ep_shadow_layer_experts"] = list(layer_budgets)
        manifest["ep_shadow_csf_w13_record_capacity"] = [
            64 if budget else 0 for budget in layer_budgets
        ]
        manifest["ep_shadow_csf_w2_record_capacity"] = [
            32 if budget else 0 for budget in layer_budgets
        ]
    else:
        manifest["ep_shadow_csf_w13_record_capacity"] = [64] * 40
        manifest["ep_shadow_csf_w2_record_capacity"] = [32] * 40
    manifest["ep_shadow_csf_quantization"] = "mxfp4"
    manifest.update(overrides)
    return manifest


class ManifestGateTests(unittest.TestCase):
    def test_complete_dp_ep_manifest_passes_and_reports_required_keys(self) -> None:
        manifest = _dp_ep_manifest(
            prefill_ep_dispatch_codec="mxfp4",
            prefill_w4a4_mx=True,
        )
        report = gate.audit_export_manifest(
            {"parameters": [
                {"name": key, "value": value} for key, value in manifest.items()
            ]},
            argv=[
                "--dp-ep",
                "--prefill-ep-dispatch-codec", "mxfp4",
                "--prefill-w4a4-mx",
            ],
        )
        self.assertTrue(report.ok, report.issues)
        self.assertEqual(report.active_flags, (
            "--dp-ep", "--prefill-ep-dispatch-codec", "--prefill-w4a4-mx",
        ))
        self.assertIn("ep_combine_codec", report.required_keys)
        self.assertIn("prefill_ep_dispatch_codec", report.required_keys)
        self.assertIn("prefill_w4a4_mx", report.required_keys)
        self.assertTrue(report.as_dict()["ok"])

    def test_active_flag_missing_key_fails_closed(self) -> None:
        # Remove required keys for the active flag and assert the gate names them.
        manifest = _dp_ep_manifest()
        del manifest["ep_combine_codec"]
        report = gate.audit_export_manifest(manifest, argv=["--dp-ep"])
        self.assertFalse(report.ok)
        self.assertTrue(any("ep_combine_codec: missing required manifest key" in issue
                            for issue in report.issues), report.issues)

        report = gate.audit_export_manifest(
            _dp_ep_manifest(), argv=["--prefill-w4a4-mx"],
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("prefill_w4a4_mx: missing required manifest key" in issue
                            for issue in report.issues), report.issues)

        report = gate.audit_export_manifest(
            _dp_ep_manifest(dp_ep_verify_w4a4_mx=True),
            argv=["--dp-ep-verify-w4a4-mx"],
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("dp_ep_verify_w4a4_mx_min_tokens" in issue
                            for issue in report.issues), report.issues)

        report = gate.audit_export_manifest(
            _dp_ep_manifest(
                dp_ep_narrow_max_fleet_concurrency=32,
                dp_ep_cp_sharded_kv_decode=True,
            ),
            argv=["--dp-ep-cp-sharded-kv-decode"],
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("dp_ep_cp_sharded_kv_group_size" in issue
                            for issue in report.issues), report.issues)
        self.assertTrue(any("dp_ep_cp_sharded_kv_capacities" in issue
                            for issue in report.issues), report.issues)

    def test_scale_settings_cannot_hide_other_value_tags(self):
        for encoding in ("csf", None):
            self.assertTrue(gate.audit_export_manifest(
                _dp_ep_manifest(expert_scale_compression={"encoding": encoding})).ok)
        for bad in ({"encoding": "csf", "uint_value": 2}, {"encoding": "csf", "extra": 1},
                    {"encoding": {"string_value": "csf"}}, {"encoding": 2}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                gate.audit_export_manifest(_dp_ep_manifest(expert_scale_compression=bad))

    def test_null_required_key_and_wrong_types_fail(self) -> None:
        manifest = _dp_ep_manifest(ep_combine_codec=None)
        report = gate.audit_export_manifest(manifest, argv=["--dp-ep"])
        self.assertFalse(report.ok)
        self.assertTrue(any("ep_combine_codec: required manifest key is null" in issue
                            for issue in report.issues), report.issues)

        manifest = _dp_ep_manifest(ep_max_local_tokens=True)
        report = gate.audit_export_manifest(manifest, argv=["--dp-ep"])
        self.assertFalse(report.ok)
        self.assertTrue(any("ep_max_local_tokens: expected integer" in issue
                            for issue in report.issues), report.issues)

        manifest = _dp_ep_manifest(dp_ep="true")
        report = gate.audit_export_manifest(manifest)
        self.assertFalse(report.ok)
        self.assertTrue(any("dp_ep: expected boolean" in issue
                            for issue in report.issues), report.issues)

    def test_verify_w4a4_floor_matches_recipe_range(self):
        for floor in (0, 1, 128, 4096, 4097):
            payload = _dp_ep_manifest(dp_ep_verify_w4a4_mx=True, dp_ep_verify_w4a4_mx_min_tokens=floor)
            for argv in ([], ["--dp-ep", "--dp-ep-verify-w4a4-mx"]):
                result = gate.audit_export_manifest(payload, argv=argv)
                self.assertEqual(result.ok, 1 <= floor <= 4096, (floor, result.issues))

    def test_steering_and_offload_are_checked_on_their_own_deployment(self):
        resident = {"steering_sidecar": "direction.safetensors"}
        self.assertTrue(gate.audit_export_manifest(resident, argv=[
            "--steering-sidecar=direction.safetensors", "--offload-extents-dir", "shared",
        ]).ok)
        self.assertFalse(gate.audit_export_manifest(resident, argv=["--steering-sidecar=other"]).ok)
        self.assertFalse(gate.audit_export_manifest(_dp_ep_manifest(), argv=["--steering-sidecar=dir"]).ok)
        entries = [{"key": "tiered_moe_offload", "scope": 1, "value": {"bool_value": True}},
                   {"key": "offload_predictor", "scope": 1, "value": {"string_value": "learned"}},
                   {"key": "offload_predictor_weights", "scope": 1, "value": {"string_value": "weights"}}]
        args = ["--enable-offload", "--offload-only", "--offload-predictor=learned",
                "--offload-predictor-weights", "weights"]
        self.assertTrue(gate.audit_export_manifest({"parameters": entries}, argv=args).ok)
        for i in range(len(entries)):
            self.assertFalse(gate.audit_export_manifest({"parameters": entries[:i] + entries[i+1:]}, argv=args).ok)
        self.assertFalse(gate.audit_export_manifest(resident, argv=["--offload-only"]).ok)
        self.assertFalse(gate.audit_export_manifest(_dp_ep_manifest(tiered_moe_offload=True)).ok)
        self.assertFalse(gate.audit_export_manifest(_dp_ep_manifest(), argv=["--offload-extents-dir=dir"]).ok)
        entries[-1]["scope"] = 3
        self.assertFalse(gate.audit_export_manifest({"parameters": entries}, argv=args).ok)

    def test_replay_byte_limits_and_nested_parameter_list_sizes(self):
        command = gate._check_replay_size
        command(["x"] * 4096, "args")
        multibyte = "é" * (2 << 20)
        command([multibyte] * 4, "args")
        for values in (["x"] * 4097, [multibyte + "x"], [multibyte] * 4 + ["x"], ["\ud800"]):
            with self.assertRaises(ValueError):
                command(values, "args")
        entries = [0] * 65536
        metadata = {"ep_shadow_experts": 0, "parameters": [
            {"key": "graph_allow_list", "value": {"list_value": {"values": [entries]}}}]}
        self.assertTrue(gate.audit_export_manifest(metadata).ok)
        entries.append(0)
        with self.assertRaisesRegex(ValueError, "65536"):
            gate.audit_export_manifest(metadata)
        with self.assertRaisesRegex(ValueError, "4096"):
            gate.audit_export_manifest({"preparation": {"ep_shadow_experts": 0, "reproduction_args": ["x"] * 4097}})

    def test_all_command_sources_and_flat_vectors_obey_wire_limits(self):
        self.assertTrue(gate.audit_export_manifest({"dp_ep": False}, argv=["--", "--prefill-w4a4"]).ok)
        for tokens in (["x"] * 4097, ["x" * ((4 << 20) + 1)], ["x" * (4 << 20)] * 5):
            for container in ({"argv": tokens}, {"preparation": {"argv": tokens}}):
                with self.assertRaises(ValueError):
                    gate.audit_export_manifest({"dp_ep": False, **container})
            with self.assertRaises(ValueError):
                gate.audit_export_manifest({"dp_ep": False}, argv=tokens)
        for key in ("ep_shadow_layer_experts", "dp_ep_cp_group_sizes"):
            with self.assertRaisesRegex(ValueError, "65536"):
                gate.audit_export_manifest({"parallelism": {key: [1] * 65537}})
        self.assertTrue(gate.audit_export_manifest(_dp_ep_manifest(ep_max_local_tokens=32768)).ok)
        self.assertFalse(gate.audit_export_manifest(_dp_ep_manifest(ep_max_local_tokens=32769)).ok)

    def test_preparation_replay_cannot_be_overridden(self):
        payload = {"ep_shadow_experts": 0, "reproduction_args": ["--ep-shadow-experts=4"]}
        for argv in (None, [], ["--ep-shadow-experts=0"]):
            report = gate.audit_export_manifest(payload, argv=argv)
            self.assertFalse(report.ok)
            self.assertTrue(any("reproduction_args" in issue for issue in report.issues))

    def test_argv_and_manifest_conflicts_fail(self) -> None:
        report = gate.audit_export_manifest(
            _dp_ep_manifest(ep_combine_codec="bf16"),
            argv=["--dp-ep", "--ep-combine-codec", "mxfp8"],
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("ep_combine_codec: manifest declares 'bf16'" in issue
                            for issue in report.issues), report.issues)

        report = gate.audit_export_manifest(
            _dp_ep_manifest(
                prefill_ep_dispatch_codec="mxfp4",
            ),
            argv=["--dp-ep", "--prefill-ep-dispatch-codec", "mxfp4"],
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("prefill_w4a4_mx" in issue for issue in report.issues),
                        report.issues)

        report = gate.audit_export_manifest(
            _dp_ep_manifest(
                prefill_w4a4_mx_p1_only=True,
            ),
            argv=["--prefill-w4a4-mx-p1-only"],
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("prefill_w4a4_mx: missing required manifest key" in issue
                            for issue in report.issues), report.issues)

    def test_default_off_omissions_pass_and_stale_dp_ep_metadata_fails(self) -> None:
        report = gate.audit_export_manifest(
            {
                "expert_scale_compression": "csf",
                "packed_prefill": False,
                "stream_overlap": True,
            },
            argv=[],
        )
        self.assertTrue(report.ok, report.issues)
        self.assertEqual(report.required_keys, ())

        report = gate.audit_export_manifest(
            {"dp_ep": False, "ep_combine_codec": "bf16"},
            argv=[],
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("ep_combine_codec: stale DP-EP manifest metadata" in issue
                            for issue in report.issues), report.issues)

    def test_ep_ping_pong_is_compared_and_rejected_by_recipe_contract(self) -> None:
        prepared = _dp_ep_manifest()
        row = {
            "attention_parallel": "dp", "expert_parallel": "ep",
            "dp_world_size": 4, "ep_world_size": 4,
            "ep_dispatch_codec": "mxfp8", "ep_combine_codec": "bf16",
            "ep_expert_layout": "interleaved", "ep_max_local_tokens": 4096,
            "ep_hetero_recv_tokens": 0, "ep_ping_pong": False,
        }
        self.assertEqual(gate.inspect_issues(prepared, {"parallelism": row}), [])
        omitted = {key: value for key, value in row.items() if key != "ep_ping_pong"}
        self.assertEqual(gate.inspect_issues(prepared, {"parallelism": omitted}), [])
        mismatched = gate.inspect_issues(
            prepared, {"parallelism": dict(row, ep_ping_pong=True)},
        )
        self.assertTrue(any("ep_ping_pong: inspect disagrees with preparation" in issue
                            for issue in mismatched), mismatched)
        self.assertTrue(any("ep_ping_pong: DeepSeek V4.1 recipe exports ping-pong disabled" in issue
                            for issue in mismatched), mismatched)

        report = gate.audit_export_manifest(_dp_ep_manifest(ep_ping_pong=True), argv=["--dp-ep"])
        self.assertFalse(report.ok)
        self.assertTrue(any("ep_ping_pong: DeepSeek V4.1 recipe exports ping-pong disabled" in issue
                            for issue in report.issues), report.issues)
        report = gate.audit_export_manifest(_dp_ep_manifest(ep_ping_pong="yes"), argv=["--dp-ep"])
        self.assertFalse(report.ok)
        self.assertTrue(any("ep_ping_pong: expected boolean" in issue for issue in report.issues),
                        report.issues)

    def test_shadow_audit_composes_for_csf_capacities_and_presets(self) -> None:
        missing_caps = _dp_ep_manifest(
            expert_scale_compression="csf",
            ep_shadow_experts=4,
            ep_shadow_selection="router_correction_bias",
        )
        report = gate.audit_export_manifest(
            missing_caps, argv=["--dp-ep", "--ep-shadow-experts", "4"],
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("missing signed ep_shadow_csf_w13_record_capacity" in issue
                            for issue in report.issues), report.issues)
        self.assertTrue(any("missing signed ep_shadow_csf_w2_record_capacity" in issue
                            for issue in report.issues), report.issues)

        budget = list(presets.preset_layer_budgets("k4"))
        digest = presets.preset_profile_sha256("k4")
        manifest = _shadow_csf_manifest(shadow_experts=16, layer_budgets=budget)
        manifest.update({
            "ep_shadow_layer_experts_preset": "k4",
            "ep_shadow_profile_sha256": digest,
        })
        report = gate.audit_export_manifest(
            manifest,
            argv=[
                "--dp-ep", "--ep-shadow-experts", "16",
                "--ep-shadow-layer-experts", "k4",
            ],
        )
        self.assertTrue(report.ok, report.issues)
        self.assertEqual(manifest["ep_shadow_experts"], 16)
        for layer in (30, 31, 33, 35, 38, 39):
            self.assertEqual(manifest["ep_shadow_csf_w13_record_capacity"][layer], 0)

        bad_digest = dict(manifest, ep_shadow_profile_sha256="not-a-digest")
        report = gate.audit_export_manifest(
            bad_digest,
            argv=["--dp-ep", "--ep-shadow-experts", "16",
                  "--ep-shadow-layer-experts", "k4"],
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("64 lowercase hexadecimal" in issue
                            for issue in report.issues), report.issues)

        missing_selection = _shadow_csf_manifest()
        del missing_selection["ep_shadow_selection"]
        report = gate.audit_export_manifest(
            missing_selection, argv=["--dp-ep", "--ep-shadow-experts", "4"],
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("ep_shadow_selection: missing required manifest key"
                            in issue for issue in report.issues), report.issues)

        profile = _shadow_csf_manifest(
            selection="profile",
            ep_shadow_profile_sha256="b" * 64,
        )
        report = gate.audit_export_manifest(
            {"manifest": profile},
            argv=["--dp-ep", "--ep-shadow-experts", "4",
                  "--ep-shadow-profile", "profile.json"],
        )
        self.assertTrue(report.ok, report.issues)
        del profile["ep_shadow_profile_sha256"]
        report = gate.audit_export_manifest(
            {"manifest": profile},
            argv=["--dp-ep", "--ep-shadow-experts", "4",
                  "--ep-shadow-profile", "profile.json"],
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("ep_shadow_profile_sha256: missing required manifest key"
                            in issue for issue in report.issues), report.issues)

    def test_elastic_profile_need_not_be_a_preset(self):
        payload = _shadow_csf_manifest(layer_budgets=[2] * 40, selection="profile",
                                       ep_shadow_profile_sha256="b" * 64)
        argv = ["--dp-ep", "--ep-shadow-profile=profile.json", "--ep-shadow-experts=4"]
        self.assertTrue(gate.audit_export_manifest(payload, argv=argv).ok)
        payload["ep_shadow_experts"] = 17
        self.assertFalse(gate.audit_export_manifest(payload).ok)
        payload["ep_shadow_experts"] = 4
        del payload["ep_shadow_layer_experts"]
        payload["ep_shadow_selection"] = "router_correction_bias"
        self.assertFalse(gate.audit_export_manifest(payload).ok)

    def test_budget_only_profile_selects_router_bias_in_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "budget-only.json"
            budgets = [1] * 40
            profile.write_text(json.dumps({"shadow_experts": budgets}), encoding="utf-8")
            raw = profile.read_bytes()
            manifest = _shadow_csf_manifest(
                shadow_experts=1,
                layer_budgets=budgets,
                ep_shadow_profile_sha256=hashlib.sha256(raw).hexdigest(),
            )
            report = gate.audit_export_manifest(
                manifest,
                argv=["--dp-ep", "--ep-shadow-profile", str(profile)],
            )
            self.assertTrue(report.ok, report.issues)
            wrong = dict(manifest, ep_shadow_selection="profile")
            report = gate.audit_export_manifest(
                wrong,
                argv=["--dp-ep", "--ep-shadow-profile", str(profile)],
            )
            self.assertFalse(report.ok)
            self.assertTrue(
                any("ep_shadow_selection" in issue and "router_correction_bias" in issue
                    for issue in report.issues),
                report.issues,
            )

            routing = Path(tmp) / "routing.json"
            routing.write_text(json.dumps({"counts": [[1] * 384] * 40}), encoding="utf-8")
            routing_raw = routing.read_bytes()
            routing_manifest = _shadow_csf_manifest(
                shadow_experts=1,
                selection="profile",
                ep_shadow_profile_sha256=hashlib.sha256(routing_raw).hexdigest(),
            )
            report = gate.audit_export_manifest(
                routing_manifest,
                argv=["--dp-ep", "--ep-shadow-profile", str(routing)],
            )
            self.assertTrue(report.ok, report.issues)

    def test_preset_auto_cap_matches_recipe_resolution(self):
        budget = list(presets.preset_layer_budgets("k2"))
        manifest = _shadow_csf_manifest(shadow_experts=max(budget), layer_budgets=budget,
                                        ep_shadow_layer_experts_preset="k2",
                                        ep_shadow_profile_sha256=presets.preset_profile_sha256("k2"))
        for args in ([], ["--ep-shadow-experts=0"]):
            report = gate.audit_export_manifest(manifest, argv=["--dp-ep", "--ep-shadow-layer-experts=k2", *args])
            self.assertTrue(report.ok, report.issues)

    def test_derived_capacity_pairs_and_ember_admission(self):
        payload = _dp_ep_manifest(dp_ep_prefill_tbo=True, ep_hetero_recv_tokens=16384, ep_max_local_tokens=1023,
                                  ep_tbo_hetero_recv_tokens=8192, ep_prefill_tbo_min_tokens=1024,
                                  dp_ep_cp_prefill=True, dp_ep_cp_zigzag=True, dp_ep_cp_group_sizes=[2, 4],
                                  ep_cp_prefill_max_tokens=4096, dp_ep_cp_terminal_prefill=True,
                                  ep_cp_terminal_prefill_max_tokens=4096, dp_ep_narrow_max_fleet_concurrency=4,
                                  dp_ep_cp_sharded_kv_decode=True, dp_ep_cp_sharded_kv_group_size=4,
                                  dp_ep_cp_sharded_kv_capacities=[1, 2, 4])
        self.assertTrue(gate.audit_export_manifest(payload).ok)
        for key in ("ep_prefill_tbo_min_tokens", "ep_tbo_hetero_recv_tokens", "dp_ep_cp_terminal_prefill",
                    "ep_cp_terminal_prefill_max_tokens", "dp_ep_cp_sharded_kv_decode", "dp_ep_cp_prefill"):
            broken = payload.copy()
            del broken[key]
            self.assertFalse(gate.audit_export_manifest(broken).ok, key)
        for change in ({"dp_ep_narrow_max_fleet_concurrency": 3}, {"dp_ep_cp_sharded_kv_capacities": [1, 3]},
                       {"ep_prefill_tbo_min_tokens": 512}, {"dp_ep_cp_group_sizes": [2]}):
            self.assertFalse(gate.audit_export_manifest(payload | change).ok, change)
        report = gate.audit_export_manifest(payload | {"dp_ep_cp_group_sizes": [2]})
        self.assertTrue(any("dp_ep_cp_sharded_kv_group_size: 4 is not declared in "
                            "dp_ep_cp_group_sizes [2]" in issue for issue in report.issues),
                        report.issues)

    def test_resolved_tbo_threshold_and_coexec_receive_budget(self):
        prefill = _dp_ep_manifest(dp_ep_prefill_tbo=True, ep_hetero_recv_tokens=2048,
                                  ep_tbo_hetero_recv_tokens=2048, ep_prefill_tbo_min_tokens=1024)
        for local in (0, 1024, 4096):
            self.assertFalse(gate.audit_export_manifest(dict(prefill, ep_max_local_tokens=local)).ok)
        self.assertTrue(gate.audit_export_manifest(dict(prefill, ep_max_local_tokens=1023)).ok)
        self.assertTrue(gate.audit_export_manifest(dict(prefill, dp_ep_verify_tbo=True)).ok)
        coexec = _dp_ep_manifest(dp_ep_coexec_prefill=True, ep_hetero_recv_tokens=512,
                                 ep_coexec_prefill_max_tokens=512)
        self.assertTrue(gate.audit_export_manifest(coexec).ok)
        for change in ({"ep_hetero_recv_tokens": 511}, {"ep_coexec_prefill_max_tokens": 2048},
                       {"dp_ep_coexec_prefill": False}):
            self.assertFalse(gate.audit_export_manifest(coexec | change).ok, change)

    def test_precision_and_tbo_relations(self) -> None:
        report = gate.audit_export_manifest(
            _dp_ep_manifest(
                dp_ep_verify_tbo=True,
                dp_ep_tbo_reserve_sms=4,
            ),
            argv=[
                "--dp-ep", "--dp-ep-verify-tbo",
                "--dp-ep-tbo-reserve-sms", "4",
            ],
        )
        self.assertTrue(report.ok, report.issues)
        self.assertNotIn("dp_ep_verify_tbo_min_tokens", report.required_keys)
        # The default min-token key is omitted by the recipe and still passes.
        self.assertNotIn("dp_ep_verify_tbo_min_tokens", _dp_ep_manifest())

        report = gate.audit_export_manifest(
            _dp_ep_manifest(dp_ep_verify_tbo=True),
            argv=["--dp-ep", "--dp-ep-verify-tbo",
                  "--dp-ep-verify-tbo-min-tokens", "512"],
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("dp_ep_verify_tbo_min_tokens: missing required manifest key"
                            in issue for issue in report.issues), report.issues)

        report = gate.audit_export_manifest(
            {
                "prefill_w4a4_mx": True,
                "draft_w4a4_mx": True,
            },
            argv=["--prefill-w4a4-mx", "--draft-w4a4-mx"],
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("draft_w4a4_mx: requires dp_ep=true" in issue
                            for issue in report.issues), report.issues)

    def test_recipe_dependency_relations(self) -> None:
        narrow_dma = _dp_ep_manifest(
            dp_ep_narrow_max_fleet_concurrency=2,
            dp_ep_narrow_dma_mxfp8=True,
        )
        self.assertTrue(gate.audit_export_manifest(narrow_dma).ok)
        self.assertTrue(gate.audit_export_manifest({**narrow_dma, "stream_overlap": True}).ok)
        report = gate.audit_export_manifest({**narrow_dma, "stream_overlap": False})
        self.assertFalse(report.ok)
        self.assertTrue(any("dp_ep_narrow_dma_mxfp8 requires stream_overlap=true" in issue
                            for issue in report.issues), report.issues)

        report = gate.audit_export_manifest(_dp_ep_manifest(dp_ep_cp_zigzag=True))
        self.assertFalse(report.ok)
        self.assertTrue(any("dp_ep_cp_zigzag requires dp_ep_cp_prefill=true" in issue
                            for issue in report.issues), report.issues)
        report = gate.audit_export_manifest(
            _dp_ep_manifest(dp_ep_cp_prefill=False, dp_ep_cp_zigzag=True)
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("dp_ep_cp_zigzag requires dp_ep_cp_prefill=true" in issue
                            for issue in report.issues), report.issues)
        report = gate.audit_export_manifest(_dp_ep_manifest(
            dp_ep_cp_prefill=True,
            dp_ep_cp_zigzag=True,
            dp_ep_cp_group_sizes=[4],
            ep_cp_prefill_max_tokens=2048,
        ))
        self.assertTrue(report.ok, report.issues)

    def test_gzip_cli_exit_codes_and_duplicate_input(self) -> None:
        manifest = _dp_ep_manifest()
        argv = ["--dp-ep"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            good = root / "inspect.json.gz"
            good.write_bytes(gzip.compress(json.dumps({
                "parallelism": manifest, "argv": argv,
            }).encode()))
            run = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(good)],
                capture_output=True, text=True,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(run.stdout)
            self.assertTrue(report["ok"])
            self.assertEqual(report["active_flags"], ["--dp-ep"])

            missing = root / "missing-key.json"
            broken = dict(manifest)
            del broken["ep_dispatch_codec"]
            missing.write_text(json.dumps({"parallelism": broken, "argv": argv}))
            run = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(missing)],
                capture_output=True, text=True,
            )
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertFalse(json.loads(run.stdout)["ok"])

            invalid = root / "invalid.json"
            invalid.write_text('{"dp_ep": true, "dp_ep": false}')
            run = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(invalid)],
                capture_output=True, text=True,
            )
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn("duplicate JSON key", run.stderr)
            for token in ("NaN", "Infinity", "-Infinity", "1e999", "[" * 10000 + "]" * 10000):
                invalid.write_text('{"dp_ep": false, "argv": [], "unrelated": ' + token + '}')
                for args in ([invalid], [good, "--argv", invalid]):
                    run = subprocess.run([sys.executable, SCRIPT_PATH, *args], capture_output=True, text=True)
                    self.assertEqual(run.returncode, 2, run.stderr)
                    self.assertIn("nested too deeply" if token.startswith("[") else "non-finite", run.stderr)

    def test_manifest_gate_can_pin_shadow_csf_mode_when_metadata_omits_it(self):
        # Ember inspection rows report shadow capacities without scale mode.
        native = _dp_ep_manifest(
            ep_shadow_experts=4,
            ep_shadow_selection="router_correction_bias",
        )
        csf = _shadow_csf_manifest(shadow_experts=4)
        del csf["expert_scale_compression"]
        self.assertFalse(gate.audit_export_manifest(native).ok)
        self.assertTrue(gate.audit_export_manifest(
            native, require_csf_capacities=False,
        ).ok)
        self.assertTrue(gate.audit_export_manifest(
            csf, require_csf_capacities=True,
        ).ok)
        self.assertFalse(gate.audit_export_manifest(
            csf, require_csf_capacities=False,
        ).ok)
        explicit_csf = _shadow_csf_manifest(shadow_experts=4)
        self.assertFalse(gate.audit_export_manifest(
            explicit_csf, require_csf_capacities=False,
        ).ok)
        self.assertTrue(any(
            "conflicts with explicit expert_scale_compression" in issue
            for issue in gate.audit_export_manifest(
                explicit_csf, require_csf_capacities=False,
            ).issues
        ))
        explicit_native = dict(native, expert_scale_compression="native")
        self.assertFalse(gate.audit_export_manifest(
            explicit_native, require_csf_capacities=True,
        ).ok)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native_path = root / "native-inspect.json"
            native_path.write_text(json.dumps({"parallelism": native}), encoding="utf-8")
            csf_path = root / "csf-inspect.json"
            csf_path.write_text(json.dumps({"parallelism": csf}), encoding="utf-8")
            for path, options, code in (
                (native_path, [], 1),
                (native_path, ["--csf"], 1),
                (native_path, ["--no-csf"], 0),
                (csf_path, [], 0),
                (csf_path, ["--csf"], 0),
                (csf_path, ["--no-csf"], 1),
            ):
                with self.subTest(path=path.name, options=options):
                    run = subprocess.run(
                        [sys.executable, str(SCRIPT_PATH), str(path), *options],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(run.returncode, code, run.stdout + run.stderr)
            conflict = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(native_path), "--csf", "--no-csf"],
                capture_output=True, text=True,
            )
            self.assertEqual(conflict.returncode, 2)
            self.assertIn("not allowed with argument", conflict.stderr)

    def test_split_grammar_and_sa_extension_relations_fail_closed(self) -> None:
        valid = _dp_ep_manifest(
            speculative_schedule="split",
            split_speculative_drafts=6,
            sa_extension_depth=9,
            packed_grammar_mask=True,
        )
        report = gate.audit_export_manifest(valid)
        self.assertTrue(report.ok, report.issues)
        self.assertTrue(gate.audit_export_manifest(_dp_ep_manifest()).ok)

        for change, pattern in (
            ({"packed_grammar_mask": True}, "packed_grammar_mask: requires speculative_schedule"),
            ({"packed_grammar_mask": True, "speculative_schedule": "fused"},
             "packed_grammar_mask: requires speculative_schedule"),
            ({"split_speculative_drafts": 2}, "split_speculative_drafts: requires speculative_schedule"),
            ({"split_speculative_drafts": 2, "speculative_schedule": "fused"},
             "split_speculative_drafts: requires speculative_schedule"),
            ({"sa_extension_depth": 4, "dp_ep": True},
             "sa_extension_depth: requires speculative_schedule"),
            ({"sa_extension_depth": 15, "dp_ep": True, "speculative_schedule": "split"},
             "sa_extension_depth: exceeds maximum total draft depth 15"),
            ({
                "sa_extension_depth": 10, "dp_ep": True, "speculative_schedule": "split",
                "split_speculative_drafts": 6,
            }, "split_speculative_drafts + sa_extension_depth (16) exceeds"),
        ):
            result = gate.audit_export_manifest(_dp_ep_manifest(**change))
            self.assertFalse(result.ok, change)
            self.assertTrue(any(pattern in issue for issue in result.issues), (change, result.issues))

        missing_dp = gate.audit_export_manifest(
            {"dp_ep": False, "speculative_schedule": "split", "sa_extension_depth": 4}
        )
        self.assertFalse(missing_dp.ok)
        self.assertIn("sa_extension_depth: requires dp_ep=true", missing_dp.issues)

        boundary = _dp_ep_manifest(
            speculative_schedule="both",
            split_speculative_drafts=6,
            sa_extension_depth=9,
            packed_grammar_mask=True,
        )
        self.assertTrue(gate.audit_export_manifest(boundary).ok)
        # Omitted or zero split_speculative_drafts uses the conservative
        # minimum-1 learned-depth bound (sa_extension_depth <= 14).
        self.assertTrue(gate.audit_export_manifest(_dp_ep_manifest(
            speculative_schedule="split",
            split_speculative_drafts=0,
            sa_extension_depth=14,
        )).ok)
        self.assertFalse(gate.audit_export_manifest(_dp_ep_manifest(
            speculative_schedule="split",
            split_speculative_drafts=0,
            sa_extension_depth=15,
        )).ok)

        argv_report = gate.audit_export_manifest(
            _dp_ep_manifest(packed_grammar_mask=True),
            argv=["--dp-ep", "--packed-grammar-mask"],
        )
        self.assertFalse(argv_report.ok)
        self.assertTrue(any("packed_grammar_mask: requires speculative_schedule" in issue
                            for issue in argv_report.issues), argv_report.issues)

    def test_recipe_cross_field_deployment_conflicts_fail_closed(self) -> None:
        for change, pattern in (
            ({"row_shard_prefill": True},
             "dp_ep cannot accompany row_shard_prefill"),
            ({"row_shard_prefill": True, "row_shard_attention": True},
             "dp_ep cannot accompany row_shard_prefill"),
            ({"speculation.vocabulary_parallel_sampling": True},
             "dp_ep cannot accompany speculation.vocabulary_parallel_sampling"),
            ({"prefill_dma_codec": "mxfp8", "dp_ep_narrow_max_fleet_concurrency": 1,
              "dp_ep_narrow_dma_mxfp8": True},
             "prefill_dma_codec compressed modes cannot accompany dp_ep_narrow_dma_mxfp8"),
            ({"proposal_probabilities_dtype": "bfloat16",
              "speculation.markov_head_quantization": "nvfp4"},
             "proposal_probabilities_dtype=bfloat16 cannot accompany "
             "speculation.markov_head_quantization=nvfp4"),
            ({"proposal_probabilities_dtype": "bfloat16",
              "speculation.vocabulary_parallel_sampling": True},
             "proposal_probabilities_dtype=bfloat16 cannot accompany "
             "speculation.vocabulary_parallel_sampling"),
        ):
            report = gate.audit_export_manifest(_dp_ep_manifest(**change))
            self.assertFalse(report.ok, change)
            self.assertTrue(any(pattern in issue for issue in report.issues),
                            (change, report.issues))

        markov_parallel = gate.audit_export_manifest({
            "dp_ep": False,
            "speculation.vocabulary_parallel_sampling": True,
            "speculation.markov_head_quantization": "nvfp4",
        })
        self.assertFalse(markov_parallel.ok)
        self.assertTrue(any(
            "vocabulary_parallel_sampling cannot accompany "
            "speculation.markov_head_quantization=nvfp4" in issue
            for issue in markov_parallel.issues
        ), markov_parallel.issues)

        self.assertTrue(gate.audit_export_manifest({
            "dp_ep": False, "row_shard_prefill": True,
        }).ok)
        self.assertTrue(gate.audit_export_manifest(
            _dp_ep_manifest(
                proposal_probabilities_dtype="bfloat16",
                **{"speculation.markov_head_quantization": "fp8"},
            )
        ).ok)
        self.assertTrue(gate.audit_export_manifest(
            _dp_ep_manifest(
                prefill_dma_codec="bf16",
                dp_ep_narrow_max_fleet_concurrency=1,
                dp_ep_narrow_dma_mxfp8=True,
            )
        ).ok)

        argv_report = gate.audit_export_manifest(
            _dp_ep_manifest(row_shard_prefill=True),
            argv=["--dp-ep", "--row-shard-prefill"],
        )
        self.assertFalse(argv_report.ok)
        self.assertTrue(any(
            "dp_ep cannot accompany row_shard_prefill" in issue
            for issue in argv_report.issues
        ), argv_report.issues)

    def test_omitted_defaults_scopes_and_draft_aliases(self):
        argv = ["--dp-ep", "--dp-ep-verify-tbo", "--dp-ep-verify-tbo-min-tokens=627",
                "--dp-ep-tbo-reserve-sms=8", "--prefill-dma-codec=bf16", "--speculative-schedule=fused",
                "--prefill-ep-dispatch-codec=auto", "--expert-scale-compression=native"]
        payload = _dp_ep_manifest(dp_ep_verify_tbo=True)
        self.assertTrue(gate.audit_export_manifest(payload, argv=argv).ok)
        self.assertFalse(gate.audit_export_manifest(payload, argv=["--expert-scale-compression"]).ok)
        draft = {"key": "speculation.draft_head_quantization", "scope": 4, "value": {"string_value": "nvfp4"}}
        payload["parameters"] = [draft]
        self.assertTrue(gate.audit_export_manifest(payload, argv=["--draft-head-quantization=nvfp4"]).ok)
        draft["scope"] = True
        self.assertFalse(gate.audit_export_manifest(payload).ok)
        draft["scope"] = "PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT"
        payload["speculation"] = {"draft_head_quantization": "mxfp8"}
        self.assertFalse(gate.audit_export_manifest(payload).ok)

    def test_flag_matrix_parses_every_declared_flag_and_rejects_abbreviation(self) -> None:
        for flag in gate.FLAG_MANIFEST_KEYS:
            with self.subTest(flag=flag):
                # Every declared flag is accepted by the parser; boolean flags
                # and value flags need different synthetic token shapes.
                if flag in gate._BOOL_FLAGS:
                    tokens = [flag]
                elif flag in gate._INT_FLAGS:
                    tokens = [flag, "1"]
                elif flag == "--expert-scale-compression":
                    tokens = [flag, "native"]
                elif flag in gate._CHOICE_FLAGS:
                    tokens = [flag, gate._CHOICE_FLAGS[flag][0]]
                else:
                    tokens = [flag, "value"]
                parsed = gate._parse_argv(tokens)
                self.assertIsInstance(parsed, dict)
        with self.assertRaisesRegex(ValueError, "spell out the full contract option"):
            gate._parse_argv(["--prefill-w4a4"])


class ManifestGateScriptReaderTests(unittest.TestCase):
    def test_read_export_json_fails_closed_on_non_regular_and_ctime_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "missing.json"
            with self.assertRaises((FileNotFoundError, ValueError)):
                script.read_export_json(missing)

            fifo = root / "inspect.fifo"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                script.read_export_json(fifo)
            link = root / "inspect-link.json"
            link.symlink_to(fifo)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                script.read_export_json(link)
            run = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(fifo)],
                capture_output=True, text=True, timeout=5,
            )
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn("must be a regular file", run.stderr)

            good = root / "inspect.json"
            good.write_text('{"dp_ep": true}')
            with good.open("rb") as stream:
                real = os.fstat(stream.fileno())
            changed = SimpleNamespace(
                st_mode=real.st_mode, st_dev=real.st_dev, st_ino=real.st_ino,
                st_size=real.st_size, st_mtime_ns=real.st_mtime_ns,
                st_ctime_ns=real.st_ctime_ns + 1,
            )
            with mock.patch.object(os, "fstat", side_effect=[real, changed]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    script.read_export_json(good)

    def test_atomic_path_replacement_during_read_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "inspect.json"
            path.write_bytes(b"old-manifest")
            replacement = root / "new-inspect.json"
            replacement.write_bytes(b"new-manifest")
            real_read = os.read
            replaced = False

            def replace_after_first_read(fd, count):
                nonlocal replaced
                chunk = real_read(fd, count)
                if not replaced:
                    os.replace(replacement, path)
                    replaced = True
                return chunk

            with mock.patch.object(
                os, "read", side_effect=replace_after_first_read
            ):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    script.read_export_json(path)
            self.assertTrue(replaced)


if __name__ == "__main__":
    unittest.main()

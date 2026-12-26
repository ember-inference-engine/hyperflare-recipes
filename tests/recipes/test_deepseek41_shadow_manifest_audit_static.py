# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contract tests for exported elastic EP shadow manifest audits."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/shadow_manifest_audit.py"
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_shadow_manifest_audit.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_shadow_manifest_audit_test", MODULE_PATH,
    submodule_search_locations=[str(MODULE_PATH.parent)],
)
assert _SPEC is not None and _SPEC.loader is not None
audit_mod = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = audit_mod
_SPEC.loader.exec_module(audit_mod)

K2_BUDGETS = (
    2, 1, 3, 7, 3, 3, 4, 5, 5, 3, 4, 4, 1, 2, 3, 3, 4, 4, 2, 1,
    1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0,
)
ZERO_LAYERS = (30, 31, 33, 35, 38, 39)
PROFILE_SHA = "a" * 64


def _elastic_manifest() -> dict:
    return {
        "ep_dispatch_codec": "mxfp8",
        "ep_combine_codec": "bf16",
        "expert_scale_compression": "csf",
        "ep_shadow_experts": 7,
        "ep_shadow_layer_experts": list(K2_BUDGETS),
        "ep_shadow_layer_experts_preset": "k2",
        "ep_shadow_profile_sha256": audit_mod.preset_profile_sha256("k2"),
        "ep_shadow_selection": "router_correction_bias",
        "ep_shadow_csf_w13_record_capacity": [64 if budget else 0 for budget in K2_BUDGETS],
        "ep_shadow_csf_w2_record_capacity": [32 if budget else 0 for budget in K2_BUDGETS],
        "ep_shadow_csf_quantization": "mxfp4",
    }


def _uniform_manifest(shadow_experts: int = 2, cap: int = 64) -> dict:
    return {
        "expert_scale_compression": "csf",
        "ep_shadow_experts": shadow_experts,
        "ep_shadow_selection": "router_correction_bias",
        "ep_shadow_csf_w13_record_capacity": [cap] * 40,
        "ep_shadow_csf_w2_record_capacity": [32] * 40,
    }


def _proto_value(value) -> dict:
    """Encode a plain JSON-serializable value like PreparationManifest JSON."""
    if type(value) is bool:
        return {"bool_value": value}
    if type(value) is int:
        return {"uint_value": value}
    if isinstance(value, str):
        return {"string_value": value}
    if isinstance(value, list):
        return {"list_value": {"values": [_proto_value(item) for item in value]}}
    raise TypeError(f"unsupported fixture value: {value!r}")


def _preparation_manifest(entries: dict) -> dict:
    return {
        "version": 1,
        "recipe": "deepseek41",
        "checkpoint_revision": "fixture",
        "parameters": [
            {"key": key, "value": _proto_value(value)} for key, value in entries.items()
        ],
    }


class ShadowManifestAuditTests(unittest.TestCase):
    def test_valid_elastic_k2_manifest_reports_active_and_zero_layers(self) -> None:
        report = audit_mod.audit_shadow_manifest(_elastic_manifest())
        self.assertTrue(report.ok, report.issues)
        self.assertEqual(report.shadow_experts, 7)
        self.assertEqual(report.layer_budgets, K2_BUDGETS)
        self.assertEqual(report.zero_layers, ZERO_LAYERS)
        self.assertEqual(len(report.active_layers), 34)
        self.assertEqual(report.capacities["ep_shadow_csf_w13_record_capacity"][30], 0)
        self.assertEqual(report.capacities["ep_shadow_csf_w2_record_capacity"][3], 32)
        self.assertTrue(report.as_dict()["ok"])
        self.assertEqual(report.as_dict()["layer_budgets"], list(K2_BUDGETS))

    def test_valid_uniform_manifest_without_layer_vector(self) -> None:
        report = audit_mod.audit_shadow_manifest(_uniform_manifest())
        self.assertTrue(report.ok, report.issues)
        self.assertIsNone(report.layer_budgets)
        self.assertEqual(report.active_layers, tuple(range(40)))
        self.assertEqual(report.zero_layers, ())

    def test_missing_signed_capacities_fail_like_static_only_export(self) -> None:
        payload = {
            "expert_scale_compression": "csf",
            "ep_shadow_experts": 2,
            "ep_shadow_selection": "router_correction_bias",
        }
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.issues), 2)
        self.assertTrue(any("missing signed ep_shadow_csf_w13_record_capacity" in issue for issue in report.issues))
        self.assertTrue(any("missing signed ep_shadow_csf_w2_record_capacity" in issue for issue in report.issues))

    def test_partial_capacities_report_only_missing_list(self) -> None:
        payload = _uniform_manifest()
        del payload["ep_shadow_csf_w2_record_capacity"]
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.issues), 1)
        self.assertIn("ep_shadow_csf_w2_record_capacity", report.issues[0])

    def test_capacity_alignment_rejects_zero_layer_payload_and_unaligned_active_layer(self) -> None:
        payload = _elastic_manifest()
        payload["ep_shadow_csf_w13_record_capacity"][30] = 16
        payload["ep_shadow_csf_w13_record_capacity"][3] = 24
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertTrue(any("K_l=0 shadow layer" in issue for issue in report.issues))
        self.assertTrue(any("divisible by 16" in issue for issue in report.issues))

    def test_capacity_bool_negative_and_length_failures(self) -> None:
        payload = _uniform_manifest()
        payload["ep_shadow_csf_w13_record_capacity"][0] = True
        payload["ep_shadow_csf_w2_record_capacity"][1] = -16
        payload["ep_shadow_csf_w2_record_capacity"] = payload["ep_shadow_csf_w2_record_capacity"][:39]
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertTrue(any("[0] must be an unsigned 32-bit integer" in issue for issue in report.issues))
        self.assertTrue(any("expected 40" in issue for issue in report.issues))

    def test_layer_budget_validation_rejects_bad_vector(self) -> None:
        payload = _elastic_manifest()
        payload["ep_shadow_experts"] = 16
        payload["ep_shadow_layer_experts"] = [0] * 40
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertTrue(any("at least one shadow slot" in issue for issue in report.issues))

        payload = _elastic_manifest()
        payload["ep_shadow_experts"] = 4
        payload["ep_shadow_layer_experts"][3] = 7
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertTrue(any("exceeds ep_shadow_experts (4)" in issue for issue in report.issues))

        payload = _elastic_manifest()
        payload["ep_shadow_experts"] = 16
        payload["ep_shadow_layer_experts"][0] = 17
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertTrue(any("exceeds elastic maximum 16" in issue for issue in report.issues))

        payload = _elastic_manifest()
        payload["ep_shadow_layer_experts"] = payload["ep_shadow_layer_experts"][:39]
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertTrue(any("expected 40" in issue for issue in report.issues))

        payload = _elastic_manifest()
        payload["ep_shadow_layer_experts"][0] = True
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertTrue(any("must be an integer" in issue for issue in report.issues))

    def test_shadow_experts_domain_and_disabled_stale_metadata(self) -> None:
        payload = _uniform_manifest()
        payload["ep_shadow_experts"] = 65
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertTrue(any("must be in [0, 64]" in issue for issue in report.issues))

        payload = _uniform_manifest()
        payload["ep_shadow_experts"] = True
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertTrue(any("must be an integer" in issue for issue in report.issues))

        stale = _uniform_manifest()
        stale["ep_shadow_experts"] = 0
        report = audit_mod.audit_shadow_manifest(stale)
        self.assertFalse(report.ok)
        self.assertTrue(any("disabled export" in issue for issue in report.issues))

        clean = {"ep_shadow_experts": 0, "ep_combine_codec": "bf16"}
        self.assertTrue(audit_mod.audit_shadow_manifest(clean).ok)
        self.assertTrue(audit_mod.audit_shadow_manifest({}).ok)

    def test_native_non_csf_shadow_export_rejects_stale_capacities(self) -> None:
        native = {
            "expert_scale_compression": "native",
            "ep_shadow_experts": 4,
            "ep_shadow_selection": "router_correction_bias",
        }
        self.assertTrue(audit_mod.audit_shadow_manifest(native).ok)
        stale = dict(native, ep_shadow_csf_w13_record_capacity=[16] * 40)
        report = audit_mod.audit_shadow_manifest(stale)
        self.assertFalse(report.ok)
        self.assertTrue(any("non-CSF shadow export" in issue for issue in report.issues))
        forced = audit_mod.audit_shadow_manifest(native, require_csf_capacities=True)
        self.assertFalse(forced.ok)
        forced_csf = _elastic_manifest()
        forced_csf["expert_scale_compression"] = "native"
        report = audit_mod.audit_shadow_manifest(
            {key: value for key, value in forced_csf.items() if "capacity" not in key},
            require_csf_capacities=True,
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("conflicts" in issue for issue in report.issues))
        self.assertEqual(sum("missing signed" in issue for issue in report.issues), 2)

    def test_preset_identity_and_external_profile(self) -> None:
        for name, slots in (("k2", 80), ("k4", 160), ("k6", 240), ("k8", 320)):
            vector = list(audit_mod.ELASTIC_SHADOW_PRESETS[name])
            self.assertEqual(sum(vector), slots)
            payload = dict(
                ep_shadow_experts=max(vector), ep_shadow_layer_experts=vector,
                ep_shadow_layer_experts_preset=name, ep_shadow_profile_sha256=audit_mod.preset_profile_sha256(name),
                ep_shadow_selection="router_correction_bias",
                expert_scale_compression="native",
            )
            self.assertTrue(audit_mod.audit_shadow_manifest(payload).ok)
            self.assertFalse(audit_mod.audit_shadow_manifest(dict(payload, ep_shadow_profile_sha256=PROFILE_SHA)).ok)
            vector[0], vector[1] = vector[1], vector[0]
            self.assertFalse(audit_mod.audit_shadow_manifest(payload).ok)
        payload["ep_shadow_layer_experts_preset"] = "k3"
        self.assertFalse(audit_mod.audit_shadow_manifest(payload).ok)

    def test_raw_routing_profile_binding_and_budget_sources(self):
        payload = dict(_elastic_manifest(), ep_shadow_selection="profile")
        def audit(profile):
            raw = json.dumps(profile).encode()
            payload["ep_shadow_profile_sha256"] = hashlib.sha256(raw).hexdigest()
            return audit_mod.audit_shadow_manifest(payload, profile_bytes=raw)
        profile = {"expert_ids": {str(i): [1, 3, 8] for i in range(40)}}
        self.assertTrue(audit(profile).ok)
        raw = json.dumps(profile).encode()
        self.assertFalse(audit_mod.audit_shadow_manifest(payload, profile_bytes=raw + b" ").ok)
        profile["shadow_experts"] = list(K2_BUDGETS)
        self.assertFalse(audit(profile).ok)
        del payload["ep_shadow_layer_experts_preset"]
        self.assertTrue(audit(profile).ok)
        profile["shadow_experts"][0] += 1
        self.assertFalse(audit(profile).ok)
        for bad in ({"expert_ids": [[1, 1]] * 40}, {"expert_ids": [[384]] * 40},
                    {"expert_ids": [[True]] * 40}, {"counts": [[0] * 383] * 40},
                    {"layers": [[-1] * 384] * 40}, {"counts": [], "layers": []},
                    {"expert_ids": {str(i): [] for i in range(39)} | {"00": []}}):
            with self.assertRaises(ValueError):
                audit(bad)
        payload = dict(_uniform_manifest(), ep_shadow_selection="profile")
        self.assertFalse(audit([[0] * 384] * 40).ok)
        self.assertTrue(audit([[1] * 384] * 40).ok)

    def test_budget_only_profile_bytes_bind_to_router_correction_bias(self):
        payload = dict(
            _elastic_manifest(),
            ep_shadow_selection="router_correction_bias",
        )
        payload.pop("ep_shadow_layer_experts_preset")

        def audit(profile, **overrides):
            raw = json.dumps(profile).encode()
            metadata = dict(
                payload,
                ep_shadow_profile_sha256=hashlib.sha256(raw).hexdigest(),
                **overrides,
            )
            return audit_mod.audit_shadow_manifest(metadata, profile_bytes=raw)

        budgets = list(K2_BUDGETS)
        self.assertTrue(audit({"shadow_experts": budgets}).ok)
        self.assertTrue(audit({"shadow_experts": {str(i): b for i, b in enumerate(budgets)}}).ok)

        report = audit({"shadow_experts": budgets}, ep_shadow_selection="profile")
        self.assertFalse(report.ok)
        self.assertTrue(
            any("budget-only profile requires router_correction_bias" in issue for issue in report.issues),
            report.issues,
        )
        wrong = list(budgets)
        wrong[3] += 1
        report = audit({"shadow_experts": wrong})
        self.assertFalse(report.ok)
        self.assertTrue(any("differs from ep_shadow_layer_experts" in issue for issue in report.issues))
        raw = json.dumps({"shadow_experts": budgets}).encode()
        report = audit_mod.audit_shadow_manifest(
            dict(payload, ep_shadow_profile_sha256="b" * 64),
            profile_bytes=raw,
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("bytes differ" in issue for issue in report.issues))

        # Routing profiles still require explicit profile selection and remain validated as routing rows.
        routing = {"counts": [[0] * 384] * 40}
        raw = json.dumps(routing).encode()
        report = audit_mod.audit_shadow_manifest(
            dict(
                payload,
                ep_shadow_selection="router_correction_bias",
                ep_shadow_profile_sha256=hashlib.sha256(raw).hexdigest(),
            ),
            profile_bytes=raw,
        )
        self.assertFalse(report.ok)
        self.assertTrue(
            any("external routing evidence requires active profile selection" in issue for issue in report.issues),
            report.issues,
        )
        profile_payload = dict(
            _uniform_manifest(),
            ep_shadow_selection="profile",
        )
        raw = json.dumps({"counts": [[1] * 384] * 40}).encode()
        self.assertTrue(
            audit_mod.audit_shadow_manifest(
                dict(profile_payload, ep_shadow_profile_sha256=hashlib.sha256(raw).hexdigest()),
                profile_bytes=raw,
            ).ok
        )

        # A budget-only profile carrying both budgets and numeric layer keys is not accepted.
        with self.assertRaises(ValueError):
            audit({"shadow_experts": budgets, "0": [1] * 384})
        # A budget-only profile is incompatible with a named preset identity.
        report = audit({"shadow_experts": budgets}, ep_shadow_layer_experts_preset="k2")
        self.assertFalse(report.ok)
        self.assertTrue(any("cannot be combined with a named preset" in issue for issue in report.issues))

    def test_nonfinite_auxiliary_profile_numbers_are_rejected(self):
        for number in (b"NaN", b"Infinity", b"-Infinity", b"1e999"):
            raw = b'{"note":' + number + b',"expert_ids":' + json.dumps([[0, 1]] * 40).encode() + b'}'
            metadata = dict(_uniform_manifest(), ep_shadow_selection="profile",
                            ep_shadow_profile_sha256=hashlib.sha256(raw).hexdigest())
            with self.assertRaisesRegex(ValueError, "non-finite"):
                audit_mod.audit_shadow_manifest(metadata, profile_bytes=raw)

    def test_profile_remote_choices_use_rank_ownership_not_slot_count(self):
        def check(profile, layout, **kwargs):
            raw = json.dumps(profile).encode()
            metadata = dict(_elastic_manifest(), ep_shadow_selection="profile",
                            ep_shadow_profile_sha256=hashlib.sha256(raw).hexdigest(),
                            ep_world_size=4, ep_expert_layout=layout)
            return audit_mod.audit_shadow_manifest({"parallelism": metadata}, profile_bytes=raw, **kwargs)
        rows = [[0, 4] if budget else [] for budget in K2_BUDGETS]
        profile = {"expert_ids": rows}
        self.assertFalse(check(profile, "interleaved").ok)
        for row in rows:
            if row:
                row[1] = 1
        self.assertTrue(check(profile, "interleaved").ok)
        self.assertFalse(check(profile, "interleaved", world_size=2).ok)
        self.assertFalse(check(profile, "contiguous").ok)
        counts = [0] * 384
        counts[96] = 1
        self.assertFalse(check({"counts": [counts] * 40}, "contiguous").ok)
        counts[95] = 0.5
        self.assertTrue(check({"counts": [counts] * 40}, "contiguous").ok)

    def test_rank_profiles_validate_every_bank_against_export_topology(self):
        def check(profile, *, layout="interleaved", cap=1, budgets=None):
            raw = json.dumps(profile).encode()
            metadata = dict(_uniform_manifest(cap), ep_shadow_selection="profile",
                            ep_shadow_profile_sha256=hashlib.sha256(raw).hexdigest(),
                            ep_expert_layout=layout, ep_world_size=4)
            if budgets is not None:
                metadata["ep_shadow_layer_experts"] = budgets
                for key in audit_mod.CSF_CAPACITY_KEYS:
                    metadata[key] = [64 if size else 0 for size in budgets]
            return audit_mod.audit_shadow_manifest(metadata, profile_bytes=raw)

        banks = [[1], [0], [0], [0]]
        profile = {"world_size": 4, "expert_layout": "interleaved", "rank_expert_ids": [banks] * 40}
        self.assertTrue(check(profile).ok)
        self.assertFalse(check(dict(profile, rank_expert_ids=[banks[:-1] + [[3]]] * 40)).ok)
        for change in ({"world_size": 4.0}, {"expert_layout": "contiguous"}, {"expert_ids": []},
                       {"rank_expert_ids": [banks[:-1]] * 40}, {"rank_expert_ids": [[[], [0], [0], [0]]] * 40},
                       {"rank_expert_ids": [[[True], [0], [0], [0]]] * 40}):
            with self.assertRaises(ValueError):
                check(profile | change)
        with self.assertRaisesRegex(ValueError, "unique"):
            check(dict(profile, rank_expert_ids=[[[1, 1], [0, 2], [0, 3], [0, 2]]] * 40), cap=2)
        budgets = [1] * 39 + [0]
        contiguous = dict(profile, expert_layout="contiguous", shadow_experts=budgets,
                          rank_expert_ids=[[[96], [0], [0], [0]]] * 39 + [[[], [], [], []]])
        self.assertTrue(check(contiguous, layout="contiguous", budgets=budgets).ok)

    def test_cli_profile_uses_exact_original_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "routing.json"
            manifest = Path(tmp) / "manifest.json"
            raw = json.dumps({"expert_ids": [[0, 383]] * 40}).encode()
            profile.write_bytes(raw)
            manifest.write_text(json.dumps(dict(_uniform_manifest(), ep_shadow_selection="profile",
                                                ep_shadow_profile_sha256=hashlib.sha256(raw).hexdigest())))
            cmd = [sys.executable, SCRIPT_PATH, manifest, "--profile", profile, "--world-size", "4"]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            profile.write_bytes(raw + b"\n")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 1)

    def test_conflicting_sources_do_not_hide_invalid_fields(self) -> None:
        elastic = _elastic_manifest()
        bad = list(K2_BUDGETS)
        bad[1] = True
        for payload in (
            {"ep_shadow_experts": 0, "ep_shadow": {"ep_shadow_experts": False}},
            {"parallelism": elastic, "parameters": {"ep_shadow_layer_experts": bad}},
            {"parameters": [{"name": "ep_shadow_experts", "value": n} for n in (2, 0)]},
            dict(elastic, expert_scale_compression="native"),
            {"ep_shadow_experts": 2, "expert_scale_compression": "cfs"},
        ):
            self.assertFalse(audit_mod.audit_shadow_manifest(payload).ok, payload)
        self.assertTrue(audit_mod.audit_shadow_manifest(
            {"parallelism": elastic, "expert_scale_compression": {"encoding": "csf"}}
        ).ok)
        self.assertFalse(audit_mod.audit_shadow_manifest(
            {"ep_shadow_experts": 2, "expert_scale_compression": "csf"},
            require_csf_capacities=False,
        ).ok)

    def test_binary_buffers_are_not_layer_vectors(self) -> None:
        for key in ("ep_shadow_layer_experts", *audit_mod.CSF_CAPACITY_KEYS):
            payload = _elastic_manifest()
            values = payload[key]
            for raw in (bytearray(values), memoryview(bytes(values))):
                with self.subTest(key=key, buffer=type(raw)):
                    report = audit_mod.audit_shadow_manifest({**payload, key: raw})
                    self.assertTrue(any(key in issue for issue in report.issues))
                    duplicate = {"parallelism": payload, key: raw}
                    self.assertFalse(audit_mod.audit_shadow_manifest(duplicate).ok)
            self.assertTrue(audit_mod.audit_shadow_manifest(
                {"parallelism": payload, key: tuple(values)}
            ).ok)

    def test_uniform_profile_selection_needs_a_digest(self) -> None:
        payload = _uniform_manifest()
        for invalid in ("bias", "", True, None):
            payload["ep_shadow_selection"] = invalid
            report = audit_mod.audit_shadow_manifest(payload)
            self.assertTrue(any("ep_shadow_selection" in issue for issue in report.issues))
        payload["ep_shadow_selection"] = "profile"
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertTrue(any("ep_shadow_profile_sha256 is required" in issue for issue in report.issues))
        payload["ep_shadow_profile_sha256"] = PROFILE_SHA
        self.assertTrue(audit_mod.audit_shadow_manifest(payload).ok)
        payload["ep_shadow_selection"] = "router_correction_bias"
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertIn("requires ep_shadow_layer_experts", report.issues[0])

    def test_selection_may_be_implicit_only_without_digest_and_vector(self) -> None:
        uniform = _uniform_manifest(64)
        del uniform["ep_shadow_selection"]
        self.assertTrue(audit_mod.audit_shadow_manifest(uniform).ok)
        elastic = _elastic_manifest()
        elastic["ep_shadow_selection"] = "profile"
        self.assertTrue(audit_mod.audit_shadow_manifest(elastic).ok)
        del elastic["ep_shadow_selection"]
        for payload in (
            dict(uniform, ep_shadow_profile_sha256=PROFILE_SHA),
            dict(_uniform_manifest(), ep_shadow_layer_experts=[1] * 40),
            elastic,
        ):
            payload.pop("ep_shadow_selection", None)
            report = audit_mod.audit_shadow_manifest({"parallelism": {"ep_shadow": payload}})
            self.assertTrue(any("explicit ep_shadow_selection" in issue for issue in report.issues))

    def test_elastic_cap_and_capacity_wire_bounds(self) -> None:
        elastic = dict(_elastic_manifest(), ep_shadow_experts=16)
        self.assertTrue(audit_mod.audit_shadow_manifest(elastic).ok)
        elastic["ep_shadow_experts"] = 17
        report = audit_mod.audit_shadow_manifest(_preparation_manifest(elastic))
        self.assertIn("ep_shadow_experts <= 16", report.issues[0])
        self.assertTrue(audit_mod.audit_shadow_manifest(_uniform_manifest(cap=2**32 - 16)).ok)
        for key in audit_mod.CSF_CAPACITY_KEYS:
            payload = _uniform_manifest()
            payload[key][3] = 2**32
            report = audit_mod.audit_shadow_manifest(payload)
            self.assertIn(f"{key}[3]", report.issues[0])

    def test_explicit_tp_conflicts_with_shadow_and_active_geometry_is_fixed(self):
        for mode in (False, 0, None, "true"):
            self.assertFalse(audit_mod.audit_shadow_manifest(dict(_uniform_manifest(), dp_ep=mode)).ok)
        manifest = _preparation_manifest(dict(_uniform_manifest(), dp_ep=False))
        entry = manifest["parameters"][-1]
        entry["scope"] = "deployment"
        self.assertFalse(audit_mod.audit_shadow_manifest(manifest).ok)
        entry["value"] = {"bool_value": True}
        self.assertTrue(audit_mod.audit_shadow_manifest(manifest).ok)
        entry["scope"] = "target_weight"
        self.assertFalse(audit_mod.audit_shadow_manifest(manifest).ok)
        small = _uniform_manifest()
        for key in audit_mod.CSF_CAPACITY_KEYS:
            small[key] = small[key][:2]
        self.assertFalse(audit_mod.audit_shadow_manifest(small, num_layers=2).ok)
        self.assertFalse(audit_mod.audit_shadow_manifest(small, num_layers=1 << 64).ok)
        self.assertTrue(audit_mod.audit_shadow_manifest({"dp_ep": False}, num_layers=2).ok)

    def test_scoped_inspect_parameters_cannot_hide_conflicts(self) -> None:
        uniform = _uniform_manifest()
        for scope in ("target_weight", "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", 3):
            manifest = _preparation_manifest(uniform)
            for item in manifest["parameters"]:
                item["scope"] = scope
            manifest["parameters"].append({"key": "other", "scope": "combine", "value": {"opaque": 1}})
            inspect = {"preparation": manifest, "parallelism": uniform}
            self.assertTrue(audit_mod.audit_shadow_manifest(inspect).ok)
            inspect["parallelism"] = _uniform_manifest(4)
            self.assertFalse(audit_mod.audit_shadow_manifest(inspect).ok)
        for scope in ("deployment", 3.0, None):
            manifest["parameters"][0]["scope"] = scope
            self.assertFalse(audit_mod.audit_shadow_manifest(manifest).ok)

    def test_invalid_value_tags_cannot_masquerade_as_shadow_counts(self) -> None:
        for value in (
            {"string_value": 2}, {"uint_value": True}, {"bool_value": 2},
            {"uint_value": 2, "int_value": 2}, {"string_value": {"uint_value": 2}},
            {"unknown": 2},
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                audit_mod.audit_shadow_manifest(dict(_uniform_manifest(), ep_shadow_experts=value))
        for value in ({"values": [{"string_value": 64}] * 40}, {"values": [], "extra": []}, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                audit_mod.audit_shadow_manifest(dict(
                    _uniform_manifest(), ep_shadow_csf_w2_record_capacity={"list_value": value}
                ))

    def test_scale_encoding_and_list_wrappers_are_unambiguous(self):
        for encoding in ({"uint_value": 2, "encoding": "csf"}, {"encoding": "csf", "extra": 1},
                         {"encoding": 2}, {"encoding": {"string_value": "csf"}}):
            with self.subTest(encoding=encoding), self.assertRaises(ValueError):
                audit_mod.audit_shadow_manifest(dict(_uniform_manifest(), expert_scale_compression=encoding))
        self.assertTrue(audit_mod.audit_shadow_manifest(
            {"ep_shadow_experts": 0, "expert_scale_compression": {"encoding": None}}).ok)
        for tag in ("list_value", "listValue"):
            values = [{"uint_value": 32}] * 40
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                audit_mod.audit_shadow_manifest(dict(_uniform_manifest(), ep_shadow_csf_w2_record_capacity={tag: values}))
            self.assertTrue(audit_mod.audit_shadow_manifest(dict(
                _uniform_manifest(), ep_shadow_csf_w2_record_capacity={tag: {"values": values}})).ok)

    def test_profile_hash_preset_and_quantization_contract(self) -> None:
        payload = _elastic_manifest()
        payload["ep_shadow_profile_sha256"] = "A" * 64
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertTrue(any("64 lowercase hexadecimal" in issue for issue in report.issues))

        payload = _elastic_manifest()
        del payload["ep_shadow_profile_sha256"]
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertTrue(any("ep_shadow_profile_sha256 is required" in issue for issue in report.issues))

        payload = _elastic_manifest()
        del payload["ep_shadow_layer_experts"]
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertTrue(any("preset requires ep_shadow_layer_experts" in issue for issue in report.issues))

        payload = _elastic_manifest()
        payload["ep_shadow_csf_quantization"] = "fp8"
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertTrue(any("ep_shadow_csf_quantization" in issue for issue in report.issues))

    def test_manifest_parameter_shapes_and_nested_ep_shadow(self) -> None:
        elastic = _elastic_manifest()
        parameters = {"parameters": [{"name": key, "value": value} for key, value in elastic.items()]}
        wrapped = {"parallelism": {"ep_dispatch_codec": "mxfp8", "ep_shadow": elastic}}
        receipt = {"parallelism_ep_shadow": elastic, "expert_scale_compression": "csf"}
        for payload in (parameters, wrapped, receipt):
            report = audit_mod.audit_shadow_manifest(payload)
            self.assertTrue(report.ok, report.issues)
            self.assertEqual(report.zero_layers, ZERO_LAYERS)
        with self.assertRaises(ValueError):
            audit_mod.audit_shadow_manifest({"parameters": ["not-a-mapping"]})

    def test_preparation_manifest_typed_parameter_values(self) -> None:
        elastic = _elastic_manifest()
        manifest = _preparation_manifest(elastic)
        report = audit_mod.audit_shadow_manifest(manifest)
        self.assertTrue(report.ok, report.issues)
        self.assertEqual(report.shadow_experts, 7)
        self.assertEqual(report.layer_budgets, K2_BUDGETS)
        self.assertEqual(report.zero_layers, ZERO_LAYERS)
        self.assertEqual(report.capacities["ep_shadow_csf_w13_record_capacity"][3], 64)
        self.assertEqual(report.capacities["ep_shadow_csf_w2_record_capacity"][30], 0)

        # Plain values under manifest ``key`` entries are accepted as well.
        plain_keys = {
            "parameters": [{"key": key, "value": value} for key, value in elastic.items()]
        }
        self.assertTrue(audit_mod.audit_shadow_manifest(plain_keys).ok)

        # Native scale mode encoded through the typed protobuf-JSON wrapper.
        native = _uniform_manifest()
        del native["ep_shadow_csf_w13_record_capacity"]
        del native["ep_shadow_csf_w2_record_capacity"]
        native["expert_scale_compression"] = "native"
        self.assertTrue(audit_mod.audit_shadow_manifest(_preparation_manifest(native)).ok)
        stale = dict(native, ep_shadow_csf_w13_record_capacity=[16] * 40)
        report = audit_mod.audit_shadow_manifest(_preparation_manifest(stale))
        self.assertFalse(report.ok)
        self.assertTrue(any("non-CSF shadow export" in issue for issue in report.issues))

    def test_preparation_manifest_missing_or_null_typed_contract_fields_fail(self) -> None:
        elastic = _elastic_manifest()
        missing = dict(elastic)
        del missing["ep_shadow_csf_w2_record_capacity"]
        report = audit_mod.audit_shadow_manifest(_preparation_manifest(missing))
        self.assertFalse(report.ok)
        self.assertTrue(any("ep_shadow_csf_w2_record_capacity" in issue for issue in report.issues))

        nulled = _preparation_manifest(elastic)
        for entry in nulled["parameters"]:
            if entry["key"] == "ep_shadow_csf_w13_record_capacity":
                entry["value"] = {"null_value": None}
        report = audit_mod.audit_shadow_manifest(nulled)
        self.assertFalse(report.ok)
        self.assertTrue(any("ep_shadow_csf_w13_record_capacity" in issue for issue in report.issues))

        payload = _preparation_manifest(elastic)
        payload["parameters"].append(
            {"key": "ep_shadow_experts", "value": {"uint_value": 0}}
        )
        report = audit_mod.audit_shadow_manifest(payload)
        self.assertFalse(report.ok)
        self.assertTrue(any("duplicate parameter ep_shadow_experts" in issue for issue in report.issues))

        for bad_entry in (
            {"key": "ep_shadow_experts", "name": "ep_shadow_selection", "value": 2},
            {"key": 3, "value": 2},
            {"value": 2},
            {"key": "ep_shadow_experts"},
        ):
            with self.subTest(bad_entry=bad_entry), self.assertRaises(ValueError):
                audit_mod.audit_shadow_manifest({"parameters": [bad_entry]})

    def test_cli_accepts_preparation_manifest_typed_json(self) -> None:
        manifest = _preparation_manifest(_elastic_manifest())
        bad = _preparation_manifest(_uniform_manifest())
        bad["parameters"] = [
            entry for entry in bad["parameters"] if entry["key"] != "ep_shadow_csf_w2_record_capacity"
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ok_path = Path(tmp) / "manifest.json"
            ok_path.write_text(json.dumps(manifest), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(ok_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertTrue(report["ok"])
            self.assertEqual(report["shadow_experts"], 7)

            inspect = Path(tmp) / "inspect.json.gz"
            entries = [{"key": k, "scope": "target_weight", "value": v} for k, v in _elastic_manifest().items()]
            inspect.write_bytes(gzip.compress(json.dumps({"preparation": {"parameters": entries}}).encode()))
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(inspect)], capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(result.stdout)["zero_layers"], list(ZERO_LAYERS))
            ok_path.write_text(json.dumps({"parameters": [{"key": "ep_shadow_experts", "value": {"string_value": 7}}]}))
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(ok_path)], capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("string_value", result.stderr)
            bad_path = Path(tmp) / "bad-manifest.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(bad_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 1)
            self.assertFalse(json.loads(result.stdout)["ok"])

    def test_cli_does_not_report_a_planner_profile_as_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            for profile in (
                {"shadow_experts": list(K2_BUDGETS)},
                {"counts": [[1] * 384] * 40, "shadow_experts": list(K2_BUDGETS)},
                {"expert_ids": [[1, 2]] * 40},
                {"0": [1, 2], "1": [3, 4]},
                {},
            ):
                path.write_text(json.dumps(profile), encoding="utf-8")
                result = subprocess.run(
                    [sys.executable, str(SCRIPT_PATH), str(path)], capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("not a routing profile", result.stderr)
            path.write_text(json.dumps({"parallelism": {"ep_shadow_experts": 0}}), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(path)], capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(result.stdout)["shadow_experts"], 0)

    def test_cli_refuses_oversized_or_excessively_nested_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.json"
            path.write_text(json.dumps(_uniform_manifest()))
            large = Path(tmp) / "large.json"
            with large.open("wb") as stream:
                stream.truncate((128 << 20) + 1)
            for args in ([large], [path, "--profile", large]):
                run = subprocess.run([sys.executable, SCRIPT_PATH, *args], capture_output=True, text=True)
                self.assertEqual(run.returncode, 2)
                self.assertIn("exceeds 128 MiB", run.stderr)
            path.write_text("[" * 10000 + "]" * 10000)
            run = subprocess.run([sys.executable, SCRIPT_PATH, path], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("nested too deeply", run.stderr)
            self.assertNotIn("Traceback", run.stderr)

    def test_cli_accepts_gzip_and_reports_exit_codes(self) -> None:
        ok_manifest = _elastic_manifest()
        bad_manifest = _uniform_manifest()
        del bad_manifest["ep_shadow_csf_w2_record_capacity"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            plain = tmp_path / "manifest.json"
            plain.write_text(json.dumps(ok_manifest), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(plain)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertTrue(report["ok"])
            self.assertEqual(report["zero_layers"], list(ZERO_LAYERS))

            gz = tmp_path / "inspect.json.gz"
            gz.write_bytes(gzip.compress(json.dumps(bad_manifest).encode("utf-8")))
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(gz)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 1)
            report = json.loads(result.stdout)
            self.assertFalse(report["ok"])
            self.assertIn("ep_shadow_csf_w2_record_capacity", report["issues"][0])

            bad_input = tmp_path / "bad.json"
            bad_input.write_text("{not-json", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(bad_input)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("shadow-manifest-audit:", result.stderr)
            for data in (b'{"ep_shadow_experts":2,"ep_shadow_experts":0}', b"{}"):
                compressed = gzip.compress(data)
                gz.write_bytes(compressed if len(data) > 2 else compressed[:-1])
                result = subprocess.run(
                    [sys.executable, str(SCRIPT_PATH), str(gz)], capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("shadow-manifest-audit:", result.stderr)

    def test_cli_csf_flags_force_and_conflict_with_explicit_compression(self) -> None:
        native = {
            "expert_scale_compression": "native",
            "ep_shadow_experts": 2,
            "ep_shadow_selection": "router_correction_bias",
        }
        cases = (
            (_elastic_manifest(), [], 0, []),
            (_elastic_manifest(), ["--csf"], 0, []),
            (
                _elastic_manifest(),
                ["--no-csf"],
                1,
                ["requested CSF mode conflicts"],
            ),
            (native, [], 0, []),
            (native, ["--no-csf"], 0, []),
            (native, ["--csf"], 1, ["requested CSF mode conflicts"]),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            for manifest, flags, returncode, expected in cases:
                with self.subTest(flags=flags, compression=manifest["expert_scale_compression"]):
                    path.write_text(json.dumps(manifest), encoding="utf-8")
                    result = subprocess.run(
                        [sys.executable, str(SCRIPT_PATH), str(path), *flags],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, returncode, result.stderr)
                    report = json.loads(result.stdout)
                    self.assertEqual(report["ok"], returncode == 0)
                    for issue in expected:
                        self.assertIn(issue, " ".join(report["issues"]))

    def test_cli_csf_flag_requires_signed_capacities_and_reports_forced_gaps(self) -> None:
        missing = _uniform_manifest()
        del missing["ep_shadow_csf_w13_record_capacity"]
        omitted_encoding = {
            "ep_shadow_experts": 2,
            "ep_shadow_selection": "router_correction_bias",
            "ep_shadow_csf_w13_record_capacity": [64] * 40,
            "ep_shadow_csf_w2_record_capacity": [32] * 40,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(missing), encoding="utf-8")
            for flags in ([], ["--csf"]):
                result = subprocess.run(
                    [sys.executable, str(SCRIPT_PATH), str(path), *flags],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                report = json.loads(result.stdout)
                self.assertFalse(report["ok"])
                self.assertTrue(any(
                    "missing signed ep_shadow_csf_w13_record_capacity" in issue
                    for issue in report["issues"]
                ))
            path.write_text(json.dumps(omitted_encoding), encoding="utf-8")
            for flags, returncode in ((["--csf"], 0), (["--no-csf"], 1), (["--num-layers", "2"], 1)):
                result = subprocess.run(
                    [sys.executable, str(SCRIPT_PATH), str(path), *flags],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, returncode, result.stderr)
            for flags in (["--csf", "--no-csf"], ["--csf", "--num-layers", "0"]):
                result = subprocess.run(
                    [sys.executable, str(SCRIPT_PATH), str(path), *flags],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 2, result.stderr)


if __name__ == "__main__":
    unittest.main()

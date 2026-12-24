# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU tests for the DeepSeek V4.1 export-to-Ember seam smoke."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_seam_smoke.py"
_SPEC = importlib.util.spec_from_file_location("_deepseek41_seam_smoke_test", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
seam = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = seam
_SPEC.loader.exec_module(seam)


class SeamSmokeTests(unittest.TestCase):
    def test_two_layer_fixture_passes_offline_with_zero_config_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp) / "clean"
            report = seam.run_seam_smoke(workdir=workdir)
            self.assertTrue(report["ok"], report["issues"])
            self.assertEqual(report["mode"], "offline-fixture")
            self.assertIs(report["live_seam_ran"], False)
            self.assertEqual(report["fixture"]["num_layers"], 2)
            self.assertEqual(report["fixture"]["shadow_experts"], 0)
            manifest_path = Path(report["manifest"])
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            params = {entry["name"]: entry["value"] for entry in manifest["parameters"]}
            self.assertIs(params["dp_ep"], True)
            self.assertEqual(params["ep_dispatch_codec"], "mxfp8")
            self.assertEqual(params["ep_combine_codec"], "bf16")
            self.assertEqual(params["ep_shadow_experts"], 0)
            for value in params.values():
                self.assertIsNotNone(value)
            checks = report["checks"]
            self.assertTrue(checks["sibling_config_absent"]["ok"])
            self.assertEqual(checks["sibling_config_absent"]["present"], [])
            self.assertTrue(checks["manifest_contract"]["lossless_preflight"]["ok"])
            self.assertTrue(checks["manifest_contract"]["shadow_manifest_audit"]["ok"])
            self.assertIsNone(report["external"])
            for candidate in checks["sibling_config_absent"]["candidates"]:
                self.assertFalse(Path(candidate).exists(), candidate)

    def test_active_shadow_two_layer_stub_fails_ember_forty_layer_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = seam.run_seam_smoke(
                workdir=Path(tmp) / "clean", num_layers=2, shadow_experts=2
            )
            self.assertFalse(report["ok"])
            self.assertTrue(any("40 layers" in issue for issue in report["issues"]), report["issues"])
            self.assertFalse(report["live_seam_ran"])
            self.assertFalse(report["checks"]["manifest_contract"]["ok"])

    def test_active_shadow_forty_layer_fixture_passes_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = seam.run_seam_smoke(
                workdir=Path(tmp) / "clean", num_layers=40, shadow_experts=2
            )
            self.assertTrue(report["ok"], report["issues"])
            shadow = report["checks"]["manifest_contract"]["shadow_manifest_audit"]["report"]
            self.assertEqual(shadow["shadow_experts"], 2)
            self.assertEqual(len(shadow["capacities"]["ep_shadow_csf_w13_record_capacity"]), 40)

    def test_sibling_config_json_in_any_ember_candidate_fails(self) -> None:
        for label in ("package", "parent", "grandparent"):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                workdir = Path(tmp) / "outer" / "clean"
                package = workdir / "package"
                package.mkdir(parents=True)
                manifest = workdir / "manifest.json"
                manifest.write_text(json.dumps(seam.build_stub_manifest()), encoding="utf-8")
                config = {
                    "package": package,
                    "parent": workdir,
                    "grandparent": workdir.parent,
                }[label] / "config.json"
                config.write_text("{}", encoding="utf-8")
                report = seam.run_seam_smoke(
                    workdir=workdir, package=package, manifest=manifest
                )
                self.assertFalse(report["ok"])
                self.assertIn(str(config.resolve()),
                              report["checks"]["sibling_config_absent"]["present"])
                self.assertTrue(any("config.json" in issue for issue in report["issues"]))

    def test_missing_or_stale_manifest_parameters_fail_contract(self) -> None:
        manifest = seam.build_stub_manifest()
        missing = json.loads(json.dumps(manifest))
        missing["parameters"] = [
            entry for entry in missing["parameters"] if entry["name"] != "ep_combine_codec"
        ]
        report = seam.audit_seam_manifest(missing, num_layers=2, shadow_experts=0)
        self.assertFalse(report["ok"])
        self.assertTrue(any("missing non-null manifest parameter ep_combine_codec" in issue
                            for issue in report["issues"]))

        stale = seam.build_stub_manifest()
        stale["parameters"].append({
            "name": "ep_shadow_selection", "scope": "target_weight",
            "value": "router_correction_bias",
        })
        report = seam.audit_seam_manifest(stale, num_layers=2, shadow_experts=0)
        self.assertFalse(report["ok"])
        self.assertTrue(any("stale shadow metadata" in issue for issue in report["issues"]))
        self.assertFalse(report["shadow_manifest_audit"]["ok"])

        lossy = seam.build_stub_manifest()
        for entry in lossy["parameters"]:
            if entry["name"] == "ep_combine_codec":
                entry["value"] = "mxfp4"
        report = seam.audit_seam_manifest(lossy, num_layers=2, shadow_experts=0)
        self.assertFalse(report["ok"])
        self.assertFalse(report["lossless_preflight"]["ok"])

    def test_inspection_and_readiness_require_agreement(self):
        row = {"attention_parallel": "dp", "expert_parallel": "ep", "dp_world_size": 4,
               "ep_world_size": 4, "ep_dispatch_codec": "mxfp8", "ep_combine_codec": "bf16",
               "ep_expert_layout": "interleaved", "ep_max_local_tokens": 4096}
        doc = {"content_id": "a" * 64, "content_recomputed_id": "a" * 64, "content_verified": True,
               "execution": {"model_id": "deepseek-v4.1-flash"}, "parallelism": row}
        model, inspected = seam._inspect(doc, 0, {"ep_max_local_tokens": 4096})
        self.assertEqual(model, "deepseek-v4.1-flash")
        health = {"status": "ok", "state": "serving", "parallelism": row, "graphs_ready": True,
                  "self_test": {"state": "ok"}, "engram_warm": {"state": "off"}}
        models = {"data": [{"id": model}]}
        seam._ready(health, models, model, inspected)
        cp = {"ep_cp_prefill_max_tokens": 4096, "dp_ep_cp_group_sizes": [2, 4], "dp_ep_cp_zigzag": True}
        narrow = {"max_lanes": 8, "attention_parallel": "tp", "expert_parallel": "ep"}
        full = dict(row, cp_prefill=cp, narrow_mode=narrow, dp_ep_narrow_lanes=8)
        expected = dict(cp, dp_ep_cp_prefill=True, dp_ep_narrow_max_fleet_concurrency=8)
        seam._inspect(dict(doc, parallelism=full), 0, expected)
        seam._ready(dict(health, parallelism=full), models, model, full)
        inspected = dict(full, ep_hetero_recv_tokens_max=32768, max_concurrency_per_rank=1,
                         fleet_max_concurrency=4, concurrency_summary="4 ranks")
        seam._ready(dict(health, parallelism=full), models, model, inspected)
        for change in ({"cp_prefill": dict(cp, dp_ep_cp_zigzag=1)},
                       {"cp_prefill": {"dp_ep_cp_group_sizes": [2, 4]}},
                       {"ep_streaming_bar1": True}):
            with self.assertRaises(ValueError):
                seam._ready(dict(health, parallelism=full | change), models, model, inspected)
        for tokens in (0, 32769):
            with self.assertRaises(ValueError):
                seam._inspect(dict(doc, parallelism=dict(row, ep_max_local_tokens=tokens)), 0, {})
        seam._inspect(dict(doc, parallelism=dict(row, ep_max_local_tokens=32768)), 0, {})
        for change in ({"cp_prefill": dict(cp, ep_cp_prefill_max_tokens=2048)},
                       {"narrow_mode": dict(narrow, max_lanes=4), "dp_ep_narrow_lanes": 4}):
            with self.assertRaises(ValueError):
                seam._inspect(dict(doc, parallelism=full | change), 0, expected)
            with self.assertRaises(ValueError):
                seam._ready(dict(health, parallelism=full | change), models, model, full)
        other = dict(doc, execution={"model_id": "other"})
        with self.assertRaisesRegex(ValueError, "model"):
            seam._inspect(other, 0, {})
        self.assertEqual(seam._inspect(other, 0, {}, model_id="other")[0], "other")
        for change in ({"graphs_ready": False, "graphs_lazy_reason": "deferred"},
                       {"engram_warm": {"state": "warming"}}):
            self.assertFalse(seam._boot_complete(health | change))
            with self.assertRaises(ValueError):
                seam._ready(health | change, models, model, inspected)
        for change in ({"graphs_ready": None}, {"graphs_ready": False, "graphs_lazy_reason": "memory"},
                       {"engram_warm": {"state": "unsettled"}}, {"self_test": {"state": "failed"}},
                       {"self_test": None}, {"engram_warm": None}):
            with self.assertRaises(ValueError):
                seam._boot_complete(health | change)
        for invalid in (dict(doc, content_verified=False), dict(doc, content_recomputed_id="b" * 64),
                        dict(doc, parallelism=dict(row, ep_world_size=2)),
                        dict(doc, parallelism=dict(row, ep_combine_codec="mxfp4"))):
            with self.assertRaises(ValueError):
                seam._inspect(invalid, 0, {})
        with self.assertRaisesRegex(ValueError, "ep_max_local_tokens"):
            seam._inspect(doc, 0, {"ep_max_local_tokens": 2048})
        with self.assertRaisesRegex(ValueError, "shadow cap"):
            seam._inspect(doc, 2, {})
        with self.assertRaisesRegex(ValueError, "model"):
            seam._ready(health, models, "other", row)
        for bad in (dict(health, state="draining"), dict(health, parallelism=dict(row, ep_world_size=2))):
            with self.assertRaises(ValueError):
                seam._ready(bad, models, model, row)

    def test_typed_preparation_uses_real_scopes_and_omitted_disabled_cap(self):
        entries = [
            {"key": "dp_ep", "scope": 1, "value": {"bool_value": True}},
            {"key": "ep_dispatch_codec", "scope": 2, "value": {"string_value": "mxfp8"}},
            {"key": "ep_combine_codec", "scope": "combine", "value": {"string_value": "bf16"}},
            {"key": "ep_max_local_tokens", "scope": "deployment", "value": {"uint_value": 4096}},
            {"key": "ep_expert_layout", "scope": 3, "value": {"string_value": "interleaved"}},
            {"key": "expert_scale_compression", "scope": 3, "value": {"string_value": "csf"}},
        ]
        payload = {"recipe": "deepseek41", "parameters": entries}
        report = seam.audit_seam_manifest(payload, num_layers=40)
        self.assertTrue(report["ok"], report["issues"])
        self.assertEqual(report["parameters"]["ep_shadow_experts"], 0)
        for change in ({"recipe": "other"}, {"parameters": entries + [entries[0]]},
                       {"parameters": [dict(entries[0], scope=2), *entries[1:]]},
                       {"parameters": [dict(entries[0], value={"bool_value": 1}), *entries[1:]]}):
            self.assertFalse(seam.audit_seam_manifest(payload | change, num_layers=40)["ok"])
        for key, value in (("ep_shadow_experts", {"uint_value": 2}),
                           ("ep_shadow_selection", {"string_value": "router_correction_bias"}),
                           ("ep_shadow_csf_quantization", {"string_value": "mxfp4"})):
            entries.append({"key": key, "scope": "target_weight", "value": value})
        for matrix in ("w13", "w2"):
            entries.append({"key": f"ep_shadow_csf_{matrix}_record_capacity", "scope": 3,
                            "value": {"list_value": {"values": [{"uint_value": 16}] * 40}}})
        report = seam.audit_seam_manifest(payload, num_layers=40, shadow_experts=2)
        self.assertTrue(report["ok"], report["issues"])
        entries[-1]["value"]["list_value"]["values"].pop()
        self.assertFalse(seam.audit_seam_manifest(payload, num_layers=40, shadow_experts=2)["ok"])

    def test_native_shadow_requires_explicit_manifest_and_no_csf_tables(self):
        manifest = seam.build_stub_manifest(num_layers=40, shadow_experts=2)
        params = manifest["parameters"]
        params[:] = [p for p in params if not p["name"].startswith("ep_shadow_csf_")]
        next(p for p in params if p["name"] == "expert_scale_compression")["value"] = "native"
        contract = seam.audit_seam_manifest(manifest, num_layers=40, shadow_experts=2)
        self.assertTrue(contract["ok"], contract["issues"])
        expected = contract["parameters"]
        shadow = {"ep_shadow_experts": 2, "ep_shadow_selection": "router_correction_bias"}
        row = {"attention_parallel": "dp", "expert_parallel": "ep", "dp_world_size": 4,
               "ep_world_size": 4, "ep_shadow": shadow, "ep_shadow_experts": 2}
        for key in ("ep_expert_layout", "ep_max_local_tokens", "ep_dispatch_codec", "ep_combine_codec"):
            row[key] = expected[key]
        doc = {"content_id": "a" * 64, "content_recomputed_id": "a" * 64, "content_verified": True,
               "execution": {"model_id": "deepseek-v4.1-flash"}, "parallelism": row}
        self.assertEqual(seam._inspect(doc, 2, expected)[0], "deepseek-v4.1-flash")
        for projection in ({}, dict(expected, expert_scale_compression="csf")):
            with self.assertRaisesRegex(ValueError, "missing signed"):
                seam._inspect(doc, 2, projection)
        shadow["ep_shadow_csf_w13_record_capacity"] = [16] * 40
        with self.assertRaisesRegex(ValueError, "stale"):
            seam._inspect(doc, 2, expected)

    def test_only_starting_health_is_retryable(self):
        starting = b'{"status":"starting","self_test":{"state":"running"}}'
        self.assertIsNone(seam._response("/health", 503, starting))
        self.assertEqual(seam._response("/health", 200, b'{"status":"ok"}'), {"status": "ok"})
        for path, status, body in (
            ("/health", 503, b'{"status":"failed"}'),
            ("/health", 503, b'{"status":"draining"}'),
            ("/health", 503, b'not JSON'),
            ("/health", 500, starting),
            ("/v1/models", 503, starting),
        ):
            with self.subTest(path=path, status=status, body=body), self.assertRaises(ValueError):
                seam._response(path, status, body)

    def test_external_stage_deadline_exit_and_cleanup(self):
        stages = {}
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable, str(SCRIPT_PATH), "--workdir", str(Path(tmp) / "offline")]
            result = seam._command(cmd, stages, "offline", time.monotonic() + 5)
            self.assertEqual(json.loads(result)["mode"], "offline-fixture")
            with self.assertRaisesRegex(ValueError, "status 2"):
                seam._command(cmd + ["--timeout=181"], stages, "invalid", time.monotonic() + 5)
            self.assertEqual(stages["invalid"]["returncode"], 2)
            with self.assertRaises(TimeoutError):
                seam._command([sys.executable, "-c", "import time; time.sleep(30)"],
                              stages, "blocked", time.monotonic() + 0.2)
            self.assertLess(stages["blocked"]["returncode"], 0)
            self.assertFalse(stages["blocked"]["ok"])
            with self.assertRaises(TimeoutError):
                seam._command(cmd, stages, "late", time.monotonic() - 1)
            self.assertNotIn("returncode", stages["late"])

    def test_public_profile_is_unambiguous_and_matches_inspection(self):
        entry = {"namespace": "local-development", "public_key": list(range(32))}
        profile, identity = seam._publisher(json.dumps([entry]))
        self.assertEqual(profile, entry)
        self.assertEqual(identity["key_fingerprint"], "630dcd2966c4336691125448bbb25b4ff412a49c732db2c8abc1b8581bd710dd")
        seam._check_publisher(dict(identity), identity)
        for key in identity:
            with self.assertRaisesRegex(ValueError, key):
                seam._check_publisher(dict(identity, **{key: "other"}), identity)
        for key in ([0] * 32, [1] * 31, [1] * 33, [True] * 32, [256] * 32, [-1] * 32):
            with self.assertRaises(ValueError):
                seam._publisher(json.dumps(dict(entry, public_key=key)))
        for profile in ([], [entry, entry], dict(entry, namespace=" "), dict(entry, namespace="a\nb")):
            with self.assertRaises(ValueError):
                seam._publisher(json.dumps(profile))
        for raw in ('{"a":1,"a":2}', '{"a":1e999}', '{"a":NaN}'):
            with self.assertRaises(ValueError):
                seam._read_json(raw)

    def test_external_stage_failures_never_claim_live_readiness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            root.mkdir()
            options = dict(workdir=root, ember=root / "no-ember", publisher=root / "publisher.json", gpus="0,1")
            options["publisher"].write_text(json.dumps({"namespace": "example", "public_key": list(range(32))}))
            report = seam.run_seam_smoke(package=root, **options)
            self.assertFalse(report["ok"])
            self.assertFalse(report["live_seam_ran"])
            self.assertNotIn("serve", report["external"])
            report = seam.run_seam_smoke(ignition=root / "no-ignition", checkpoint="deepseek-v4.1-flash", **options)
            self.assertFalse(report["ok"])
            self.assertEqual(list(report["external"]), ["export"])
            self.assertFalse(report["live_seam_ran"])

    def test_missing_external_file_or_invalid_manifest_is_input_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "invalid.json"
            bad.write_text("{")
            for args in (["--package", root / "missing"], ["--package", root, "--manifest", bad],
                         ["--package", root, "--ember", "ember", "--gpus", "0,1"],
                         ["--package", root, "--ember", "ember", "--publisher", bad],
                         ["--ignition", "ignition", "--checkpoint", "model"]):
                run = subprocess.run([sys.executable, SCRIPT_PATH, *args], capture_output=True, text=True)
                self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
                self.assertIn("seam-smoke:", run.stderr)

    def test_external_package_without_ember_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "outer" / "run"
            root.mkdir(parents=True)
            package = root / "package"
            package.mkdir()
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(seam.build_stub_manifest()), encoding="utf-8")
            report = seam.run_seam_smoke(workdir=root, package=package, manifest=manifest)
            self.assertFalse(report["ok"])
            self.assertEqual(report["mode"], "external-package")
            self.assertIs(report["live_seam_ran"], False)
            self.assertTrue(any("missing-prerequisite" in issue for issue in report["issues"]))
            self.assertEqual(report["external"]["skipped"]["reason"], "--ember executable not supplied")

    def test_cli_exit_codes_and_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--workdir", str(Path(tmp) / "ok"), "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(run.stdout)
            self.assertTrue(report["ok"])

            run = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--workdir", str(Path(tmp) / "bad"),
                 "--num-layers", "2", "--shadow-experts", "2", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertFalse(json.loads(run.stdout)["ok"])

            for args in (["--num-layers", "0"], ["--checkpoint", "stub"]):
                run = subprocess.run(
                    [sys.executable, str(SCRIPT_PATH), "--workdir", str(Path(tmp) / "invalid"), *args],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertIn("seam-smoke:", run.stderr)


if __name__ == "__main__":
    unittest.main()

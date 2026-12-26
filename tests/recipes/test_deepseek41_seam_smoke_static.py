# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU tests for the DeepSeek V4.1 export-to-Ember seam smoke."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import http.client
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_seam_smoke.py"
_SPEC = importlib.util.spec_from_file_location("_deepseek41_seam_smoke_test", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
seam = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = seam
_SPEC.loader.exec_module(seam)


def _package_parts() -> tuple[dict, bytes]:
    manifest = b"protobuf-flare-manifest-bytes"
    locations = b"\x08\x02\x12\x2d\x0a\x20" + bytes(32) + b"\x1a\x09tokenizer"
    tokenizer = b"tokenizer-bytes"
    entries = {
        "flare.manifest": {"dtype": "U8", "shape": [len(manifest)], "data_offsets": [0, len(manifest)]},
        "flare.locations": {
            "dtype": "U8", "shape": [len(locations)],
            "data_offsets": [len(manifest), len(manifest) + len(locations)],
        },
    }
    cursor = len(manifest) + len(locations)
    entries["tokenizer"] = {
        "dtype": "U8", "shape": [len(tokenizer)],
        "data_offsets": [cursor, cursor + len(tokenizer)],
    }
    return entries, manifest + locations + tokenizer


def _write_package(path: Path, entries: dict, payload: bytes) -> None:
    header = {"__metadata__": {"format": "flare-payload"}, **entries}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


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

    def test_external_package_container_is_audited_before_ember(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(seam.build_stub_manifest()), encoding="utf-8")
            entries, payload = _package_parts()
            package = root / "model.safetensors"
            _write_package(package, entries, payload)
            report = seam.run_seam_smoke(workdir=root / "run", package=package, manifest=manifest)
            container = report["checks"]["package_container"]
            self.assertTrue(container["ok"], report)
            self.assertNotIn("skipped", container)
            self.assertEqual(container["path"], str(package))
            self.assertEqual(container["seal"]["metadata_format"], "flare-payload")

            directory = root / "package"
            directory.mkdir()
            (directory / "model.safetensors").write_bytes(package.read_bytes())
            report = seam.run_seam_smoke(workdir=root / "run-dir", package=directory, manifest=manifest)
            self.assertTrue(report["checks"]["package_container"]["ok"], report)
            self.assertEqual(report["checks"]["package_container"]["path"],
                             str(directory / "model.safetensors"))

            bad = root / "bad.safetensors"
            bad.write_bytes(package.read_bytes() + b"trailing")
            publisher = root / "publisher.json"
            publisher.write_text(json.dumps({"namespace": "example", "public_key": list(range(32))}),
                                 encoding="utf-8")
            report = seam.run_seam_smoke(
                workdir=root / "run-bad", package=bad, manifest=manifest,
                ember=root / "no-ember", publisher=publisher, gpus="0,1",
            )
            self.assertFalse(report["ok"])
            self.assertFalse(report["checks"]["package_container"]["ok"])
            self.assertTrue(any(issue.startswith("package container:")
                                for issue in report["issues"]), report["issues"])
            self.assertFalse(report["live_seam_ran"])
            self.assertIsNone(report["external"])

    def test_non_regular_and_broken_symlink_package_paths_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty = root / "empty"
            empty.mkdir()
            empty_report = seam._check_package_container(empty)
            self.assertTrue(empty_report["ok"], empty_report)
            self.assertTrue(empty_report["skipped"])

            directory_primary = root / "directory-primary"
            directory_primary.mkdir()
            (directory_primary / "model.safetensors").mkdir()
            self.assertEqual(
                seam._package_container_path(directory_primary),
                directory_primary / "model.safetensors",
            )
            container = seam._check_package_container(directory_primary)
            self.assertFalse(container["ok"], container)
            self.assertNotIn("skipped", container)
            self.assertIn("expected a regular file", " ".join(container["issues"]))

            broken_root = root / "broken"
            broken_root.mkdir()
            primary = broken_root / "model.safetensors"
            primary.symlink_to("missing.safetensors")
            self.assertEqual(seam._package_container_path(broken_root), primary)
            container = seam._check_package_container(broken_root)
            self.assertFalse(container["ok"], container)
            self.assertNotIn("skipped", container)
            broken_package = broken_root / "link.safetensors"
            broken_package.symlink_to("missing.safetensors")
            self.assertEqual(seam._package_container_path(broken_package), broken_package)
            container = seam._check_package_container(broken_package)
            self.assertFalse(container["ok"], container)
            self.assertNotIn("skipped", container)

            if hasattr(os, "mkfifo"):
                fifo = root / "package.fifo"
                os.mkfifo(fifo)
                self.assertEqual(seam._package_container_path(fifo), fifo)
                container = seam._check_package_container(fifo)
                self.assertFalse(container["ok"], container)
                self.assertNotIn("skipped", container)
                self.assertIn("expected a regular file", " ".join(container["issues"]))

                package = root / "package"
                package.mkdir()
                primary_fifo = package / "model.safetensors"
                os.mkfifo(primary_fifo)
                self.assertEqual(seam._package_container_path(package), primary_fifo)
                container = seam._check_package_container(package)
                self.assertFalse(container["ok"], container)
                self.assertNotIn("skipped", container)
                self.assertIn("expected a regular file", " ".join(container["issues"]))

                manifest = root / "manifest.json"
                manifest.write_text(json.dumps(seam.build_stub_manifest()), encoding="utf-8")
                run = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPT_PATH),
                        "--workdir",
                        str(root / "run"),
                        "--package",
                        str(fifo),
                        "--manifest",
                        str(manifest),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10,
                )
                self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
                self.assertNotIn("Traceback", run.stderr)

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

    def test_manifest_gate_rejects_issues_outside_seam_subset(self) -> None:
        clean = seam.build_stub_manifest()
        report = seam.audit_seam_manifest(clean, num_layers=2, shadow_experts=0)
        self.assertTrue(report["ok"], report["issues"])
        self.assertTrue(report["manifest_gate"]["ok"])
        self.assertEqual(report["manifest_gate"]["issues"], [])

        cases = (
            {"name": "speculative_schedule", "value": "weird"},
            {"name": "ep_tbo_hetero_recv_tokens", "value": 1024},
            {"name": "tiered_moe_offload", "value": True},
            {"name": "row_shard_attention", "value": True},
        )
        for entry in cases:
            invalid = json.loads(json.dumps(clean))
            invalid["parameters"].append(entry)
            report = seam.audit_seam_manifest(invalid, num_layers=2, shadow_experts=0)
            self.assertFalse(report["ok"], entry["name"])
            self.assertFalse(report["manifest_gate"]["ok"], entry["name"])
            self.assertTrue(
                any(issue.startswith("manifest gate:") for issue in report["manifest_gate"]["issues"]),
                report["manifest_gate"]["issues"],
            )

        not_object = seam.audit_seam_manifest([], num_layers=2, shadow_experts=0)
        self.assertFalse(not_object["ok"])
        self.assertFalse(not_object["manifest_gate"]["ok"])

    def test_inspection_and_readiness_require_agreement(self):
        row = {"attention_parallel": "dp", "expert_parallel": "ep", "dp_world_size": 4,
               "ep_world_size": 4, "ep_dispatch_codec": "mxfp8", "ep_combine_codec": "bf16",
               "ep_expert_layout": "interleaved", "ep_max_local_tokens": 4096}
        doc = {"content_id": "a" * 64, "content_recomputed_id": "a" * 64, "content_verified": True,
               "execution": {"model_id": "deepseek-v4.1-flash"}, "parallelism": row}
        model, inspected = seam._inspect(doc, 0, {"ep_max_local_tokens": 4096})
        self.assertEqual(model, "deepseek-v4.1-flash")
        seam._inspect(dict(doc, parallelism=dict(row, ep_ping_pong=False)), 0,
                      {"ep_max_local_tokens": 4096})
        for ping_pong in (True, "false", 0, None):
            with self.assertRaisesRegex(ValueError, "ep_ping_pong"):
                seam._inspect(dict(doc, parallelism=dict(row, ep_ping_pong=ping_pong)), 0, {})
        health = {"status": "ok", "state": "serving", "parallelism": row, "graphs_ready": True,
                  "self_test": {"state": "ok"}, "engram_warm": {"state": "off"}}
        models = {"data": [{"id": model}]}
        seam._ready(health, models, model, inspected)
        with self.assertRaises(ValueError):
            seam._ready(dict(health, parallelism=dict(row, ep_ping_pong=True)), models, model,
                        dict(inspected, ep_ping_pong=False))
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
        for content in ("", "a" * 63, "a" * 65, "A" * 64, "g" * 64, "0x" + "a" * 62):
            with self.subTest(content_id=content), self.assertRaises(ValueError):
                seam._inspect(dict(doc, content_id=content, content_recomputed_id=content), 0, {})
        for content in ("0" * 64, "f" * 64):
            with self.subTest(valid_content_id=content):
                self.assertEqual(
                    seam._inspect(dict(doc, content_id=content, content_recomputed_id=content), 0, {})[0],
                    "deepseek-v4.1-flash",
                )
        with self.assertRaisesRegex(ValueError, "ep_max_local_tokens"):
            seam._inspect(doc, 0, {"ep_max_local_tokens": 2048})
        with self.assertRaisesRegex(ValueError, "shadow cap"):
            seam._inspect(doc, 2, {})
        with self.assertRaisesRegex(ValueError, "model"):
            seam._ready(health, models, "other", row)
        for bad in (dict(health, state="draining"), dict(health, parallelism=dict(row, ep_world_size=2))):
            with self.assertRaises(ValueError):
                seam._ready(bad, models, model, row)

    def test_inspect_rejects_undeclared_or_mismatched_execution_fields(self):
        row = {"attention_parallel": "dp", "expert_parallel": "ep", "dp_world_size": 4,
               "ep_world_size": 4, "ep_dispatch_codec": "mxfp8", "ep_combine_codec": "bf16",
               "ep_expert_layout": "interleaved", "ep_max_local_tokens": 4096}
        doc = {"content_id": "a" * 64, "content_recomputed_id": "a" * 64, "content_verified": True,
               "execution": {"model_id": "deepseek-v4.1-flash"}, "parallelism": row}
        seam._inspect(doc, 0, {})
        seam._inspect(dict(doc, parallelism=dict(row, ep_hetero_recv_tokens=0)), 0, {})
        seam._inspect(dict(doc, parallelism=dict(row, ep_streaming_bar1=False)), 0, {})
        for field, value in (("ep_hetero_recv_tokens", 1024),
                             ("ep_tbo_hetero_recv_tokens", 1024),
                             ("ep_prefill_tbo_min_tokens", 1024),
                             ("ep_coexec_prefill_max_tokens", 512),
                             ("ep_streaming_bar1", True)):
            with self.subTest(undeclared=field), self.assertRaisesRegex(ValueError, field):
                seam._inspect(dict(doc, parallelism=dict(row, **{field: value})), 0, {})
        declared = {"ep_hetero_recv_tokens": 1024, "ep_tbo_hetero_recv_tokens": 1024,
                    "ep_prefill_tbo_min_tokens": 1024, "ep_coexec_prefill_max_tokens": 512,
                    "ep_streaming_bar1": True}
        seam._inspect(dict(doc, parallelism=dict(row, **declared)), 0, declared)
        with self.assertRaisesRegex(ValueError, "ep_streaming_bar1"):
            seam._inspect(doc, 0, {"ep_streaming_bar1": True})
        for field, value in (("ep_hetero_recv_tokens", "1024"),
                             ("ep_tbo_hetero_recv_tokens", "0"),
                             ("ep_prefill_tbo_min_tokens", False),
                             ("ep_coexec_prefill_max_tokens", 1024.0),
                             ("ep_streaming_bar1", 1)):
            with self.subTest(wrong_type=field), self.assertRaisesRegex(ValueError, field):
                seam._inspect(dict(doc, parallelism=dict(row, **{field: value})), 0, {})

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
        manifest["reproduction_args"] = [
            "--expert-scale-compression=native" if arg == "--expert-scale-compression=csf" else arg
            for arg in manifest["reproduction_args"]
        ]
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

    def test_inspected_catalog_attests_graphs_and_packed_mask(self):
        common = {"kind": "speculative", "sampling_mode": "general", "batch_capacity": 8,
                  "draft_tokens": 7, "token_capacity": 8}
        proposal = dict(common, name="packed-proposal8x8-drafts7", packed_token_capacity=8)
        verify = dict(common, name="packed-verify8x8-drafts7-tokens32", packed_token_capacity=32)
        geometry = {"mixed": False, "max_batch": 8, "geometries": ["8x7"]}
        mask = {"dtype": "int32", "shape": [64, 8, 4040], "capacity": 64 * 8 * 4040 * 4}
        mask_row = {"state": "declared", "layout_error": None, "geometry_error": None,
                    "proposal_graphs": 1, "verify_graphs": 1, "split_geometry": geometry,
                    "drafts": {"dtype": "int32", "shape": [64, 7], "capacity": 1792},
                    "mask": mask}
        declared = {"execution": {"graphs": [proposal, verify], "packed_tool_mask": mask_row}}
        report = seam._audit_inspected_catalog(declared, {})
        self.assertEqual(report["status"], "pass")
        self.assertTrue(report["packed_tool_mask_required"])

        decode = {"name": "decode8", "kind": "decode", "sampling_mode": "general",
                  "batch_capacity": 8, "token_capacity": 1, "packed_token_capacity": 0}
        absent = {"execution": {"graphs": [decode]}}
        self.assertEqual(seam._audit_inspected_catalog(absent, {})["status"], "pass")
        manifest = seam.build_stub_manifest()
        manifest["parameters"].extend([
            {"name": "speculative_schedule", "scope": "combine", "value": "split"},
            {"name": "packed_grammar_mask", "scope": "combine", "value": True},
        ])
        contract = seam.audit_seam_manifest(manifest, num_layers=2)
        self.assertTrue(contract["ok"], contract["issues"])
        self.assertIs(contract["parameters"]["packed_grammar_mask"], True)
        typed = {"recipe": "deepseek41", "parameters": [
            {"key": "packed_grammar_mask", "scope": "combine", "value": {"bool_value": True}},
            {"key": "sa_extension_depth", "scope": "combine", "value": {"uint_value": 10}},
        ]}
        values, problems = seam._parameters_by_name(typed, seam._load_lossless_audit().FIELDS)
        self.assertEqual((values["packed_grammar_mask"], values["sa_extension_depth"], problems),
                         (True, 10, []))
        with self.assertRaisesRegex(ValueError, "packed_grammar_mask"):
            seam._audit_inspected_catalog(absent, contract["parameters"])
        for row in (dict(mask_row, state="incomplete", geometry_error="mixed geometry"),
                    dict(mask_row, state=None),
                    dict(mask_row, mask=dict(mask, shape=[64, 8, 4041], capacity=64 * 8 * 4041 * 4))):
            with self.subTest(row=row), self.assertRaises(ValueError):
                seam._audit_inspected_catalog({"execution": {"graphs": [proposal, verify],
                                                              "packed_tool_mask": row}}, {})
        for bad_row in (None, [], "present"):
            with self.subTest(bad_row=bad_row), self.assertRaises(ValueError):
                seam._audit_inspected_catalog({"execution": {"graphs": [decode],
                                                              "packed_tool_mask": bad_row}}, {})
        clean_absent = {"state": "absent", "layout_error": None, "geometry_error": None}
        self.assertEqual(
            seam._audit_inspected_catalog({"execution": {"graphs": [decode],
                                                         "packed_tool_mask": clean_absent}}, {})["status"],
            "pass",
        )
        for bad_absent in (dict(clean_absent, layout_error="stride"),
                           dict(clean_absent, geometry_error="geometry")):
            with self.subTest(bad_absent=bad_absent), self.assertRaises(ValueError):
                seam._audit_inspected_catalog({"execution": {"graphs": [decode],
                                                              "packed_tool_mask": bad_absent}}, {})
        with self.assertRaisesRegex(ValueError, "unsupported graph"):
            seam._audit_inspected_catalog({"execution": {"graphs": [dict(decode, name="decode0")]}}, {})

        extended_common = {"kind": "speculative", "sampling_mode": "general", "batch_capacity": 8,
                           "draft_tokens": 5}
        extended_proposal = dict(extended_common, name="packed-proposal8x6-drafts5",
                                 token_capacity=6, packed_token_capacity=8)
        extended_verify = dict(extended_common, name="packed-verify8x16-drafts5-tokens128",
                               token_capacity=16, packed_token_capacity=128)
        extended_row = {
            "state": "declared", "layout_error": None, "geometry_error": None,
            "proposal_graphs": 1, "verify_graphs": 1,
            "split_geometry": {"mixed": False, "max_batch": 8, "geometries": ["6x5", "16x5"]},
            "drafts": {"dtype": "int32", "shape": [64, 5], "capacity": 1280},
            "mask": {"dtype": "int32", "shape": [64, 16, 4040], "capacity": 64 * 16 * 4040 * 4},
        }
        extended = {"execution": {"graphs": [extended_proposal, extended_verify],
                                  "packed_tool_mask": extended_row}}
        self.assertEqual(
            seam._audit_inspected_catalog(extended, {"sa_extension_depth": 10})["status"], "pass")
        self.assertEqual(
            seam._audit_inspected_catalog(extended, {}, 10)["status"], "pass")
        for expected, option in (({"sa_extension_depth": 0}, None), ({}, 0),
                                 ({"sa_extension_depth": 9}, None),
                                 ({"sa_extension_depth": 10}, 9)):
            with self.subTest(expected=expected, option=option), self.assertRaises(ValueError):
                seam._audit_inspected_catalog(extended, expected, option)
        manifest["parameters"].append({"name": "sa_extension_depth", "scope": "combine", "value": 10})
        extended_contract = seam.audit_seam_manifest(manifest, num_layers=2)
        self.assertTrue(extended_contract["ok"], extended_contract["issues"])
        self.assertEqual(extended_contract["parameters"]["sa_extension_depth"], 10)
        self.assertEqual(
            seam._audit_inspected_catalog(extended, extended_contract["parameters"])["status"], "pass")

    def test_shadow_mismatch_and_invalid_extension_report_independent_issues(self):
        manifest = seam.build_stub_manifest()
        next(p for p in manifest["parameters"] if p["name"] == "ep_shadow_experts")["value"] = 1
        manifest["parameters"].append({"name": "sa_extension_depth", "scope": "combine", "value": -1})
        report = seam.audit_seam_manifest(manifest, num_layers=2, shadow_experts=0)
        self.assertFalse(report["ok"])
        self.assertTrue(any("does not match requested" in issue for issue in report["issues"]),
                        report["issues"])
        self.assertTrue(any("sa_extension_depth" in issue for issue in report["issues"]),
                        report["issues"])

    def test_seam_json_reader_rejects_fifo_without_blocking(self):
        import os

        if not hasattr(os, "mkfifo"):
            self.skipTest("mkfifo unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "manifest.fifo"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "regular file"):
                seam._read_json_text(fifo)

    def test_live_smoke_rejects_bad_catalog_before_serve(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "package"
            package.mkdir()
            publisher = root / "publisher.json"
            publisher.write_text(json.dumps({"namespace": "example", "public_key": list(range(32))}))
            row = {"attention_parallel": "dp", "expert_parallel": "ep", "dp_world_size": 4,
                   "ep_world_size": 4, "ep_dispatch_codec": "mxfp8", "ep_combine_codec": "bf16",
                   "ep_expert_layout": "interleaved", "ep_max_local_tokens": 4096}
            doc = {"content_id": "a" * 64, "content_recomputed_id": "a" * 64,
                   "content_verified": True, "namespace": "example",
                   "key_fingerprint": hashlib.sha256(bytes(range(32))).hexdigest(),
                   "execution": {"model_id": "deepseek-v4.1-flash", "graphs": [],
                                 "packed_tool_mask": {"state": "incomplete",
                                                      "geometry_error": "mixed geometry"}},
                   "parallelism": row}
            fake = root / "fake-ember.py"
            fake.write_text("#!/usr/bin/env python3\n"
                            "import json, pathlib, sys\n"
                            "marker = pathlib.Path(__file__).with_suffix('.served')\n"
                            "if 'inspect' in sys.argv:\n"
                            f"    print(json.dumps({doc!r}))\n"
                            "else:\n"
                            "    marker.write_text('serve')\n")
            fake.chmod(0o755)
            report = seam.run_seam_smoke(
                workdir=root / "run", package=package, ember=fake, publisher=publisher, gpus="0,1"
            )
            self.assertFalse(report["ok"])
            self.assertFalse(report["live_seam_ran"])
            self.assertNotIn("serve", report["external"])
            self.assertFalse((root / "fake-ember.served").exists())
            self.assertTrue(any("packed tool mask" in issue for issue in report["issues"]), report["issues"])

    def test_disabled_shadow_still_rejects_stale_inspect_shadow_metadata(self):
        row = {"attention_parallel": "dp", "expert_parallel": "ep", "dp_world_size": 4,
               "ep_world_size": 4, "ep_shadow_experts": 0, "ep_shadow": {},
               "ep_expert_layout": "interleaved", "ep_max_local_tokens": 4096,
               "ep_dispatch_codec": "mxfp8", "ep_combine_codec": "bf16"}
        doc = {"content_id": "a" * 64, "content_recomputed_id": "a" * 64, "content_verified": True,
               "execution": {"model_id": "deepseek-v4.1-flash"}, "parallelism": row}
        self.assertEqual(seam._inspect(doc, 0, {})[0], "deepseek-v4.1-flash")
        nested = {"ep_shadow_selection": "router_correction_bias"}
        with self.assertRaisesRegex(ValueError, "disabled export"):
            seam._inspect(dict(doc, parallelism=dict(row, ep_shadow=nested)), 0, {})
        top_level = {"ep_shadow_csf_quantization": "mxfp4"}
        with self.assertRaisesRegex(ValueError, "disabled export"):
            seam._inspect(dict(doc, parallelism={**row, **top_level}), 0, {})
        conflict = {"ep_shadow_selection": "profile"}
        with self.assertRaisesRegex(ValueError, "conflicts with another declaration"):
            seam._inspect(dict(doc, parallelism={**row, **nested, "ep_shadow": conflict}), 0, {})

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

    def test_serve_retries_transient_startup_disconnects(self):
        for retry in (ConnectionResetError("reset"), http.client.RemoteDisconnected("closed"), BrokenPipeError("pipe")):
            with self.subTest(retry=type(retry).__name__):
                row = {"ep_max_local_tokens": 1024}
                health = {"status": "ok", "state": "serving",
                          "self_test": {"state": "ok"}, "engram_warm": {"state": "done"},
                          "graphs_ready": True, "parallelism": dict(row)}
                models = {"data": [{"id": "deepseek-v4.1-flash"}]}
                paths = []

                def get(port, path, deadline):
                    paths.append(path)
                    if len(paths) == 1:
                        raise retry
                    return health if path == "/health" else models

                @contextmanager
                def process(command, stage, deadline):
                    class Child:
                        def poll(self):
                            return None

                    try:
                        yield Child(), None
                    finally:
                        stage["returncode"] = 0

                stage = {}
                with mock.patch.object(seam, "_get", side_effect=get), mock.patch.object(
                    seam, "_process", side_effect=process
                ):
                    seam._serve(["ember", "serve"], stage, "deepseek-v4.1-flash", row, time.monotonic() + 5)
                self.assertTrue(stage["ok"])
                self.assertEqual(paths, ["/health", "/health", "/v1/models"])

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

    def test_read_json_text_rejects_symlink_fifo_directory_and_oversize(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "manifest.json"
            target.write_text('{"ok": true}', encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "JSON input"):
                seam._read_json_text(link)
            fifo = root / "fifo.json"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "regular file"):
                seam._read_json_text(fifo)
            with self.assertRaisesRegex(ValueError, "regular file"):
                seam._read_json_text(root)
            oversized = root / "oversized.json"
            oversized.write_bytes(b"{}")
            os.truncate(oversized, seam.MAX_SEAM_JSON_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                seam._read_json_text(oversized)
            self.assertEqual(seam._read_json_text(target), '{"ok": true}')

    def test_read_json_text_rejects_ctime_mutation_and_path_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text('{"ok": true}', encoding="utf-8")
            before = os.stat(path)
            changed_ctime = mock.Mock(
                st_mode=before.st_mode,
                st_dev=before.st_dev,
                st_ino=before.st_ino,
                st_size=before.st_size,
                st_mtime_ns=before.st_mtime_ns,
                st_ctime_ns=before.st_ctime_ns + 1,
            )
            with mock.patch.object(seam.os, "fstat", side_effect=[before, changed_ctime]):
                with self.assertRaisesRegex(ValueError, "JSON changed while reading"):
                    seam._read_json_text(path)
            replacement = mock.Mock(
                st_mode=before.st_mode,
                st_dev=before.st_dev,
                st_ino=before.st_ino + 1,
                st_size=before.st_size,
                st_mtime_ns=before.st_mtime_ns,
                st_ctime_ns=before.st_ctime_ns,
            )
            with mock.patch.object(seam.os, "lstat", return_value=replacement):
                with self.assertRaisesRegex(ValueError, "JSON path changed while reading"):
                    seam._read_json_text(path)
            moved = path.with_name("manifest.real.json")
            real_fstat = os.fstat
            calls = {"count": 0}

            def swap_to_symlink_after_read(fd: int):
                info = real_fstat(fd)
                calls["count"] += 1
                if calls["count"] == 2 and path.exists() and not path.is_symlink():
                    path.rename(moved)
                    path.symlink_to(moved)
                return info

            with mock.patch.object(seam.os, "fstat", side_effect=swap_to_symlink_after_read):
                with self.assertRaisesRegex(ValueError, "JSON path changed while reading"):
                    seam._read_json_text(path)
            self.assertTrue(path.is_symlink())
            self.assertEqual(seam._read_json(moved.read_text(encoding="utf-8")), {"ok": True})

    def test_manifest_and_publisher_symlinks_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "package"
            package.mkdir()
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(seam.build_stub_manifest()), encoding="utf-8")
            manifest_link = root / "manifest-link.json"
            manifest_link.symlink_to(manifest)
            with self.assertRaisesRegex(ValueError, "JSON input"):
                seam.run_seam_smoke(workdir=root / "work", package=package, manifest=manifest_link)
            publisher = root / "publisher.json"
            publisher.write_text(
                json.dumps({"namespace": "example", "public_key": list(range(32))}),
                encoding="utf-8",
            )
            publisher_link = root / "publisher-link.json"
            publisher_link.symlink_to(publisher)
            with self.assertRaisesRegex(ValueError, "JSON input"):
                seam.run_seam_smoke(
                    workdir=root / "work2",
                    package=package,
                    ember=root / "no-ember",
                    publisher=publisher_link,
                    gpus="0",
                )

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
            self.assertTrue(report["checks"]["package_container"]["skipped"])

    def test_deeply_nested_json_is_an_input_error_not_a_recursion_traceback(self) -> None:
        deep = "[" * 10000 + "]" * 10000
        with self.assertRaisesRegex(ValueError, "JSON nested too deeply"):
            seam._read_json(deep)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "package"
            package.mkdir()
            manifest = root / "manifest.json"
            manifest.write_text(deep, encoding="utf-8")
            run = subprocess.run(
                [sys.executable, SCRIPT_PATH, "--workdir", str(root / "run"),
                 "--package", str(package), "--manifest", str(manifest)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
            self.assertIn("seam-smoke: JSON nested too deeply", run.stderr)
            self.assertNotIn("Traceback", run.stderr)
            publisher = root / "publisher.json"
            publisher.write_text(deep, encoding="utf-8")
            run = subprocess.run(
                [sys.executable, SCRIPT_PATH, "--workdir", str(root / "run"),
                 "--package", str(package), "--publisher", str(publisher)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
            self.assertIn("seam-smoke: JSON nested too deeply", run.stderr)
            self.assertNotIn("Traceback", run.stderr)

    def test_external_manifest_and_publisher_are_size_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "package"
            package.mkdir()
            oversized = root / "oversized.json"
            with oversized.open("wb") as stream:
                stream.truncate(seam.MAX_SEAM_JSON_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "JSON exceeds 128 MiB"):
                seam._read_json_file(oversized)
            for option in ("--manifest", "--publisher"):
                run = subprocess.run(
                    [sys.executable, SCRIPT_PATH, "--workdir", str(root / "run"),
                     "--package", str(package), option, str(oversized)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
                self.assertIn("seam-smoke: ", run.stderr)
                self.assertIn("JSON exceeds 128 MiB", run.stderr)
                self.assertNotIn("Traceback", run.stderr)

    def test_external_json_reader_rejects_a_changed_size_mid_read(self) -> None:
        import stat

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_text('{"a": 1}', encoding="utf-8")
            with mock.patch.object(
                seam.os, "fstat", return_value=SimpleNamespace(st_mode=stat.S_IFREG, st_size=3)
            ):
                with self.assertRaisesRegex(ValueError, "size changed while reading"):
                    seam._read_json_file(path)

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

            for args in (["--num-layers", "0"], ["--checkpoint", "stub"], ["--sa-extension-depth", "-1"]):
                run = subprocess.run(
                    [sys.executable, str(SCRIPT_PATH), "--workdir", str(Path(tmp) / "invalid"), *args],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertIn("seam-smoke:", run.stderr)

    def test_inspect_rejects_undeclared_topology_and_shadow_metadata(self) -> None:
        contract = seam.audit_seam_manifest(seam.build_stub_manifest(), num_layers=2, shadow_experts=0)
        self.assertTrue(contract["ok"], contract["issues"])
        expected = contract["parameters"]
        row = {
            "attention_parallel": "dp",
            "expert_parallel": "ep",
            "dp_world_size": 4,
            "ep_world_size": 4,
            "ep_dispatch_codec": expected["ep_dispatch_codec"],
            "ep_combine_codec": expected["ep_combine_codec"],
            "ep_expert_layout": expected["ep_expert_layout"],
            "ep_max_local_tokens": expected["ep_max_local_tokens"],
        }
        doc = {
            "content_id": "a" * 64,
            "content_recomputed_id": "a" * 64,
            "content_verified": True,
            "execution": {"model_id": "deepseek-v4.1-flash"},
            "parallelism": row,
        }
        self.assertEqual(seam._inspect(doc, 0, expected)[0], "deepseek-v4.1-flash")

        cp = {"ep_cp_prefill_max_tokens": 4096, "dp_ep_cp_group_sizes": [2, 4], "dp_ep_cp_zigzag": True}
        narrow = {"max_lanes": 8, "attention_parallel": "tp", "expert_parallel": "ep"}
        for extra, field in (
            ({"cp_prefill": cp}, "dp_ep_cp_group_sizes"),
            ({"narrow_mode": narrow, "dp_ep_narrow_lanes": 8}, "dp_ep_narrow_max_fleet_concurrency"),
            ({"dp_ep_cp_sharded_kv_decode": True}, "dp_ep_cp_sharded_kv_decode"),
        ):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, field):
                seam._inspect(dict(doc, parallelism=row | extra), 0, expected)

        # Active shadow manifest omitting profile digest / layer vector must reject undeclared inspect fields.
        shadow_manifest = seam.build_stub_manifest(num_layers=40, shadow_experts=2)
        shadow_contract = seam.audit_seam_manifest(shadow_manifest, num_layers=40, shadow_experts=2)
        self.assertTrue(shadow_contract["ok"], shadow_contract["issues"])
        shadow_expected = shadow_contract["parameters"]
        shadow = {
            "ep_shadow_experts": 2,
            "ep_shadow_selection": shadow_expected["ep_shadow_selection"],
            "ep_shadow_csf_w13_record_capacity": shadow_expected["ep_shadow_csf_w13_record_capacity"],
            "ep_shadow_csf_w2_record_capacity": shadow_expected["ep_shadow_csf_w2_record_capacity"],
        }
        shadow_row = dict(row, ep_shadow_experts=2, ep_shadow=shadow)
        self.assertEqual(seam._inspect(dict(doc, parallelism=shadow_row), 2, shadow_expected)[0], "deepseek-v4.1-flash")
        undeclared = dict(shadow, ep_shadow_profile_sha256="b" * 64)
        with self.assertRaisesRegex(ValueError, "ep_shadow_profile_sha256"):
            seam._inspect(dict(doc, parallelism=dict(shadow_row, ep_shadow=undeclared)), 2, shadow_expected)

    def test_read_json_text_rejects_ctime_only_mutation(self) -> None:
        import stat
        from types import SimpleNamespace
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.json"
            path.write_text('{"a": 1}', encoding="utf-8")
            size = path.stat().st_size
            before = SimpleNamespace(
                st_mode=stat.S_IFREG, st_dev=1, st_ino=2, st_size=size,
                st_mtime_ns=100, st_ctime_ns=200,
            )
            after = SimpleNamespace(
                st_mode=stat.S_IFREG, st_dev=1, st_ino=2, st_size=size,
                st_mtime_ns=100, st_ctime_ns=201,
            )
            with mock.patch.object(seam.os, "fstat", side_effect=[before, after]):
                with self.assertRaisesRegex(ValueError, "JSON changed while reading"):
                    seam._read_json_file(path)

    def test_external_json_reader_rejects_nonregular_and_deep_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "package"
            package.mkdir()
            directory = root / "directory.json"
            directory.mkdir()
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                seam._read_json_file(directory)
            run_dir = subprocess.run(
                [sys.executable, "-S", str(SCRIPT_PATH), "--workdir", str(root / "run-dir"),
                 "--package", str(package), "--manifest", str(directory)],
                capture_output=True, text=True, check=False, timeout=10,
            )
            self.assertEqual(run_dir.returncode, 2, run_dir.stdout + run_dir.stderr)
            self.assertIn("not a regular file", run_dir.stderr)
            self.assertNotIn("Traceback", run_dir.stderr)

            deep = root / "deep.json"
            deep.write_text("[" * 20000 + "]" * 20000, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON nested too deeply"):
                seam._read_json_file(deep)

            if hasattr(os, "mkfifo"):
                fifo = root / "fifo.json"
                os.mkfifo(fifo)
                with self.assertRaisesRegex(ValueError, "not a regular file"):
                    seam._read_json_file(fifo)
                with self.assertRaisesRegex(ValueError, "not a regular file"):
                    seam._read_json_text(fifo)
                for option in ("--manifest", "--publisher"):
                    run = subprocess.run(
                        [sys.executable, "-S", str(SCRIPT_PATH), "--workdir", str(root / "run"),
                         "--package", str(package), option, str(fifo)],
                        capture_output=True, text=True, check=False, timeout=10,
                    )
                    self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
                    self.assertIn("not a regular file", run.stderr)
                    self.assertNotIn("Traceback", run.stderr)

    def test_read_json_text_wraps_fstat_and_read_oserrors_without_fd_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.json"
            path.write_text('{"a": 1}', encoding="utf-8")
            closed: list[int] = []
            real_close = os.close

            def tracking_close(fd: int) -> None:
                closed.append(fd)
                real_close(fd)

            with mock.patch.object(seam.os, "fstat", side_effect=OSError("stat boom")):
                with mock.patch.object(seam.os, "close", side_effect=tracking_close):
                    with self.assertRaisesRegex(ValueError, r"failed to stat JSON input: stat boom"):
                        seam._read_json_text(path)
            self.assertEqual(len(closed), 1)

            with mock.patch.object(seam.os, "fdopen", side_effect=OSError("fdopen boom")):
                with mock.patch.object(seam.os, "close", side_effect=tracking_close):
                    with self.assertRaisesRegex(ValueError, r"failed to read JSON input: fdopen boom"):
                        seam._read_json_text(path)
            self.assertEqual(len(closed), 2)

    def test_runtime_scalar_parallelism_fields_are_projected_and_compared(self) -> None:
        manifest = seam.build_stub_manifest(max_local_tokens=512)
        scalars = {
            "ep_hetero_recv_tokens": 2048,
            "ep_tbo_hetero_recv_tokens": 2048,
            "ep_prefill_tbo_min_tokens": 1024,
            "ep_coexec_prefill_max_tokens": 1024,
            "ep_streaming_bar1": True,
        }
        manifest["parameters"].extend(
            {"name": name, "scope": "deployment", "value": value}
            for name, value in scalars.items()
        )
        contract = seam.audit_seam_manifest(manifest, num_layers=2, shadow_experts=0)
        self.assertTrue(contract["ok"], contract["issues"])
        expected = contract["parameters"]
        for name, value in scalars.items():
            self.assertEqual(expected[name], value)
        row = {
            "attention_parallel": "dp",
            "expert_parallel": "ep",
            "dp_world_size": 4,
            "ep_world_size": 4,
            "ep_dispatch_codec": "mxfp8",
            "ep_combine_codec": "bf16",
            "ep_expert_layout": "interleaved",
            "ep_max_local_tokens": 512,
            **scalars,
        }
        doc = {
            "content_id": "a" * 64,
            "content_recomputed_id": "a" * 64,
            "content_verified": True,
            "execution": {"model_id": "deepseek-v4.1-flash"},
            "parallelism": row,
        }
        self.assertEqual(seam._inspect(doc, 0, expected)[0], "deepseek-v4.1-flash")
        mismatches = {
            "ep_hetero_recv_tokens": 0,
            "ep_tbo_hetero_recv_tokens": 1024,
            "ep_prefill_tbo_min_tokens": 2048,
            "ep_coexec_prefill_max_tokens": 512,
            "ep_streaming_bar1": False,
        }
        for name, value in mismatches.items():
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, name):
                seam._inspect(dict(doc, parallelism=dict(row, **{name: value})), 0, expected)
        clean = {key: value for key, value in row.items() if key not in scalars}
        for name in scalars:
            omitted = {key: value for key, value in row.items() if key != name}
            with self.subTest(omitted=name), self.assertRaisesRegex(ValueError, name):
                seam._inspect(dict(doc, parallelism=omitted), 0, expected)
            with self.subTest(runtime_extra=name), self.assertRaisesRegex(ValueError, name):
                seam._inspect(
                    dict(doc, parallelism=dict(clean, **{name: scalars[name]})),
                    0,
                    {"ep_max_local_tokens": 512},
                )
        seam._inspect(dict(doc, parallelism=clean), 0, {"ep_max_local_tokens": 512})
        for name, value in (
            ("ep_streaming_bar1", 1),
            ("ep_hetero_recv_tokens", True),
            ("ep_coexec_prefill_max_tokens", "1024"),
        ):
            bad = json.loads(json.dumps(manifest))
            next(item for item in bad["parameters"] if item["name"] == name)["value"] = value
            report = seam.audit_seam_manifest(bad, num_layers=2, shadow_experts=0)
            self.assertFalse(report["ok"], report)
            self.assertTrue(any(name in issue for issue in report["issues"]), report["issues"])
        typed = {
            "recipe": "deepseek41",
            "parameters": [
                {"key": "dp_ep", "scope": 1, "value": {"bool_value": True}},
                {"key": "ep_dispatch_codec", "scope": 2, "value": {"string_value": "mxfp8"}},
                {"key": "ep_combine_codec", "scope": "combine", "value": {"string_value": "bf16"}},
                {"key": "ep_max_local_tokens", "scope": "deployment", "value": {"uint_value": 4096}},
                {"key": "ep_expert_layout", "scope": 3, "value": {"string_value": "interleaved"}},
                {"key": "expert_scale_compression", "scope": 3, "value": {"string_value": "csf"}},
                {"key": "ep_hetero_recv_tokens", "scope": 1, "value": {"uint_value": 2048}},
                {"key": "ep_streaming_bar1", "scope": "deployment", "value": {"bool_value": True}},
            ],
        }
        report = seam.audit_seam_manifest(typed, num_layers=40)
        self.assertTrue(report["ok"], report["issues"])
        self.assertEqual(report["parameters"]["ep_hetero_recv_tokens"], 2048)
        self.assertIs(report["parameters"]["ep_streaming_bar1"], True)
        wrong_scope = json.loads(json.dumps(typed))
        next(
            item for item in wrong_scope["parameters"] if item["key"] == "ep_hetero_recv_tokens"
        )["scope"] = "combine"
        report = seam.audit_seam_manifest(wrong_scope, num_layers=40)
        self.assertFalse(report["ok"], report)
        self.assertIn("ep_hetero_recv_tokens: expected deployment scope", report["issues"])


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only tests for the composed DeepSeek V4.1 pre-export gate suite."""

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
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_pre_export_suite.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_pre_export_suite_test", SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
suite = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = suite
_SPEC.loader.exec_module(suite)


def _shadow_manifest() -> dict:
    return {
        "expert_scale_compression": "csf",
        "ep_shadow_experts": 2,
        "ep_shadow_selection": "router_correction_bias",
        "ep_shadow_csf_w13_record_capacity": [64] * 40,
        "ep_shadow_csf_w2_record_capacity": [32] * 40,
    }


def _policy_manifest() -> dict:
    return {
        "dp_ep": True,
        "ep_max_local_tokens": 4096,
        "ep_expert_layout": "interleaved",
        "ep_dispatch_codec": "mxfp8",
        "ep_combine_codec": "bf16",
        **_shadow_manifest(),
    }


class PreExportSuiteTests(unittest.TestCase):
    def test_clean_argv_and_metadata_pass_both_gates(self) -> None:
        report = suite.build_report(
            argv_payload=["--dp-ep", "--ep-shadow-experts=2", "--ep-dispatch-codec=mxfp8", "--ep-combine-codec", "bf16"],
            metadata=_policy_manifest(),
        )
        self.assertTrue(report["ok"])
        self.assertEqual(report["exit_code"], 0)
        self.assertEqual(report["gates"]["lossless_policy"]["status"], "pass")
        self.assertEqual(report["gates"]["shadow_manifest"]["status"], "pass")
        self.assertEqual(report["issues"], [])

    def test_lossy_argv_fails_even_with_clean_metadata(self) -> None:
        report = suite.build_report(
            argv_payload=["--ep-combine-codec=mxfp4"],
            metadata=_policy_manifest(),
        )
        self.assertFalse(report["ok"])
        self.assertEqual(report["exit_code"], 1)
        self.assertEqual(report["gates"]["lossless_policy"]["status"], "fail")
        self.assertEqual(report["gates"]["shadow_manifest"]["status"], "pass")
        self.assertTrue(any("argv: $.argv.ep_combine_codec" in issue for issue in report["issues"]))

    def test_lossy_metadata_is_not_masked_by_clean_argv(self) -> None:
        metadata = {**_policy_manifest(), "ep_combine_codec": "mxfp4"}
        report = suite.build_report(argv_payload=[], metadata=metadata)
        self.assertEqual(report["exit_code"], 1)
        statuses = report["gates"]["lossless_policy"]["issues"]
        self.assertTrue(any(issue.startswith("metadata: ") for issue in statuses), statuses)

    def test_shadow_contract_failure_is_reported(self) -> None:
        metadata = _policy_manifest()
        del metadata["ep_shadow_csf_w2_record_capacity"]
        report = suite.build_report(metadata=metadata)
        self.assertEqual(report["exit_code"], 1)
        self.assertEqual(report["gates"]["shadow_manifest"]["status"], "fail")
        self.assertTrue(
            any("missing signed ep_shadow_csf_w2_record_capacity" in issue for issue in report["issues"])
        )

    def test_shadow_only_metadata_skips_lossless_policy_gate(self) -> None:
        report = suite.build_report(metadata=_shadow_manifest())
        self.assertEqual(report["exit_code"], 0)
        self.assertEqual(report["gates"]["lossless_policy"]["status"], "skipped")
        self.assertEqual(report["gates"]["shadow_manifest"]["status"], "pass")

    def test_argv_only_skips_shadow_gate(self) -> None:
        report = suite.build_report(argv_payload=[])
        self.assertEqual(report["exit_code"], 0)
        self.assertEqual(report["gates"]["shadow_manifest"]["status"], "skipped")

    def test_non_object_metadata_is_invalid_not_a_policy_failure(self) -> None:
        report = suite.build_report(metadata=[])
        self.assertEqual(report["exit_code"], 2)
        self.assertFalse(report["ok"])
        self.assertEqual(report["gates"]["shadow_manifest"]["status"], "invalid")

    def test_missing_evidence_cannot_pass_beside_a_valid_input(self) -> None:
        for metadata in ({}, {"shadow_experts": [2]}, {"expert_ids": [[1, 2]]}):
            report = suite.build_report(argv_payload=[], metadata=metadata)
            self.assertEqual(report["exit_code"], 2)
        for argv in ({}, ["--ep-combine-codec"]):
            report = suite.build_report(argv_payload=argv, metadata=_policy_manifest())
            self.assertEqual(report["exit_code"], 2)
            self.assertEqual(report["gates"]["lossless_policy"]["status"], "invalid")
        report = suite.build_report(argv_payload=["--draft-w4a4-mx"], metadata={"parameters": [False]})
        self.assertEqual(report["exit_code"], 2)
        self.assertTrue(any("draft_w4a4_mx" in issue for issue in report["issues"]))

    def test_sparse_shadow_encoding_and_rank_evidence(self) -> None:
        metadata = {"ep_shadow_experts": 2}
        self.assertEqual(suite.build_report(metadata=metadata)["exit_code"], 1)
        self.assertTrue(suite.build_report(metadata=metadata, require_csf_capacities=False)["ok"])
        self.assertTrue(suite.build_report(metadata=dict(metadata, expert_scale_compression=None))["ok"])
        self.assertFalse(suite.build_report(metadata=_shadow_manifest(), require_csf_capacities=False)["ok"])
        report = suite.build_report(argv_payload=["--prefill-ep-dispatch-codec=bf16"])
        self.assertTrue(any("slab" in issue for issue in report["issues"]))
        ranks = [{"rank": i, "world_size": 2, "dp_ep": True, "ep_dispatch_codec": "mxfp8",
                  "ep_combine_codec": "bf16"} for i in range(2)]
        payload = {"argv": [], "memory_report": {"ranks": ranks}}
        self.assertTrue(suite.build_report(argv_payload=payload)["ok"])
        ranks[1]["ep_combine_codec"] = "mxfp4"
        self.assertEqual(suite.build_report(argv_payload=payload)["exit_code"], 1)
        del ranks[1]["ep_dispatch_codec"]
        self.assertEqual(suite.build_report(argv_payload=payload)["exit_code"], 2)
        ranks[1] = ranks[0]
        self.assertEqual(suite.build_report(argv_payload=payload)["exit_code"], 2)
        ranks.pop()
        self.assertEqual(suite.build_report(argv_payload=payload)["exit_code"], 2)

    def test_cli_rejects_null_and_nonfinite_supplied_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            valid = Path(tmp) / "valid.json"
            valid.write_text(json.dumps(_policy_manifest()))
            for text in ("null", '{"ep_shadow_experts":0,"unrelated":1e400}', '{"other":NaN}'):
                bad.write_text(text)
                for argv, metadata in ((bad, valid), (valid, bad)):
                    run = subprocess.run(
                        [sys.executable, str(SCRIPT_PATH), "--argv", str(argv), "--metadata", str(metadata)],
                        text=True, capture_output=True,
                    )
                    self.assertEqual(run.returncode, 2, run.stdout)
                    self.assertIn("deepseek41-pre-export-suite:", run.stderr)

    def test_typed_preparation_matches_requested_flags(self) -> None:
        def typed(value):
            if isinstance(value, list):
                return {"list_value": {"values": [typed(item) for item in value]}}
            return {{bool: "bool_value", str: "string_value", int: "uint_value"}[type(value)]: value}

        entries = [{"key": key, "value": typed(value)} for key, value in _policy_manifest().items()]
        payload = {"preparation": {"parameters": entries}}
        argv = ["--dp-ep", "--ep-shadow-experts=2"]
        report = suite.build_report(argv_payload=argv, metadata=payload)
        self.assertEqual(report["exit_code"], 0, report)
        self.assertEqual(report["gates"]["manifest_completeness"]["status"], "pass")
        for flag in ("--dp-ep-prefill-tbo", "--ep-shadow-experts=3", "--draft-body-quantization=mxfp8"):
            report = suite.build_report(argv_payload=argv + [flag], metadata=payload)
            self.assertEqual(report["gates"]["manifest_completeness"]["status"], "fail", report)
        entries[0]["scope"] = "target_weight"
        self.assertEqual(suite.build_report(metadata=payload)["exit_code"], 1)
        entries[0]["scope"] = 1
        entries[3]["value"] = {"string_value": "mxfp8", "uint_value": 1}
        self.assertEqual(suite.build_report(metadata=payload)["exit_code"], 2)
        entries[3]["value"] = {"string_value": "mxfp8"}
        entries[4]["value"] = {"string_value": "mxfp4"}
        self.assertEqual(suite.build_report(metadata=payload)["gates"]["lossless_policy"]["status"], "fail")
        entries[4]["value"] = {"string_value": "bf16"}
        entries.pop(1)
        self.assertEqual(suite.build_report(argv_payload=argv, metadata=payload)["exit_code"], 1)

    def test_ember_inspect_resolved_topology_and_nested_catalogs(self):
        row = {"attention_parallel": "dp", "expert_parallel": "ep", "dp_world_size": 4,
               "ep_world_size": 4, "ep_dispatch_codec": "mxfp8", "ep_combine_codec": "bf16",
               "ep_expert_layout": "interleaved", "ep_max_local_tokens": 4096, "ep_hetero_recv_tokens": 0,
               "dp_ep_narrow_lanes": 16,
               "narrow_mode": {"attention_parallel": "tp", "expert_parallel": "ep", "max_lanes": 16},
               "cp_prefill": {"dp_ep_cp_group_sizes": [2, 4], "ep_cp_prefill_max_tokens": 8192,
                              "dp_ep_cp_zigzag": True},
               "cp_sharded_kv_decode": {"dp_ep_cp_sharded_kv_group_size": 4,
                                        "dp_ep_cp_sharded_kv_capacities": [1, 2, 4]}}
        argv = ["--dp-ep", "--dp-ep-narrow-max-fleet-concurrency=16",
                "--dp-ep-cp-sharded-kv-decode", "--dp-ep-cp-prefill"]
        report = suite.build_report(argv_payload=argv, metadata={"parallelism": row})
        self.assertEqual(report["exit_code"], 0, report)
        without_lanes = {k: v for k, v in row.items() if k not in ("dp_ep_narrow_lanes", "cp_sharded_kv_decode")}
        without_lanes["narrow_mode"] = dict(row["narrow_mode"], max_lanes=0)
        self.assertEqual(suite.build_report(metadata={"parallelism": without_lanes})["exit_code"], 1)
        for change in ({"dp_ep": False}, {"ep_world_size": 2}, {"dp_ep_narrow_lanes": 8},
                       {"cp_prefill": dict(row["cp_prefill"], ep_cp_prefill_max_tokens=8193)},
                       {"cp_prefill": dict(row["cp_prefill"], dp_ep_cp_group_sizes=[3])},
                       {"cp_prefill": dict(row["cp_prefill"], dp_ep_cp_group_sizes=[2])},
                       {"cp_sharded_kv_decode": dict(row["cp_sharded_kv_decode"], dp_ep_cp_sharded_kv_capacities=[32])},
                       {"cp_sharded_kv_decode": dict(row["cp_sharded_kv_decode"], dp_ep_cp_sharded_kv_group_size=2)},
                       {"dp_world_size": 8, "ep_world_size": 8},
                       {"dp_ep_cp_sharded_kv_group_size": 2}):
            with self.subTest(change=change):
                report = suite.build_report(argv_payload=argv, metadata={"parallelism": row | change})
                self.assertFalse(report["ok"], report)

    def test_inspect_cannot_fill_missing_preparation_or_mask_a_stale_package(self):
        prepared = _policy_manifest()
        row = {"attention_parallel": "dp", "expert_parallel": "ep", "dp_world_size": 4,
               "ep_world_size": 4, "ep_dispatch_codec": "mxfp8", "ep_combine_codec": "bf16",
               "ep_expert_layout": "interleaved", "ep_max_local_tokens": 4096, "ep_hetero_recv_tokens": 0,
               "ep_shadow_experts": 2, "ep_shadow": {k: v for k, v in prepared.items() if k.startswith("ep_shadow_")}}
        with tempfile.TemporaryDirectory() as tmp:
            metadata = Path(tmp) / "preparation.json"
            metadata.write_text(json.dumps({"parameters": prepared}))
            inspect = Path(tmp) / "inspect.json.gz"
            inspect.write_bytes(gzip.compress(json.dumps({"parallelism": row}).encode()))
            result = subprocess.run([sys.executable, SCRIPT_PATH, "--metadata", metadata, "--inspect", inspect],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            receipt = json.loads(result.stdout)
            self.assertEqual(receipt["inputs"]["inspect"]["sha256"], hashlib.sha256(inspect.read_bytes()).hexdigest())
            self.assertEqual(receipt["gates"]["inspect_consistency"]["status"], "pass")
            metadata.write_text(json.dumps({
                "parameters": prepared, "recipe": "deepseek41", "source_identity": "a" * 64,
                "local_checkpoint": False, "checkpoint_repository": "org/model", "checkpoint_revision": "rev",
                "reproduction_args": ["ignition", "export", "org/model@rev"],
            }))
            combined = subprocess.run([*result.args, "--require-provenance"], capture_output=True, text=True)
            self.assertEqual(combined.returncode, 0, combined.stdout + combined.stderr)
            provenance = json.loads(combined.stdout)["gates"]["provenance"]
            self.assertEqual(provenance["inspection_records_compared"], 0)
            self.assertEqual(provenance["status"], "pass")
        for change in ({"ep_expert_layout": "contiguous"}, {"ep_streaming_bar1": True},
                       {"ep_ping_pong": True},
                       {"ep_shadow": dict(row["ep_shadow"], ep_shadow_csf_w2_record_capacity=[64] * 40)},
                       {"ep_shadow": {}}, {"ep_hetero_recv_tokens": 512}):
            with self.subTest(change=change):
                report = suite.build_report(metadata=prepared, inspection={"parallelism": row | change})
                self.assertEqual(report["gates"]["inspect_consistency"]["status"], "fail", report)
        del prepared["ep_max_local_tokens"]
        report = suite.build_report(metadata=prepared, inspection={"parallelism": row})
        self.assertEqual(report["gates"]["manifest_completeness"]["status"], "fail")
        self.assertEqual(report["gates"]["inspect_consistency"]["status"], "fail")
        self.assertEqual(suite.build_report(metadata=prepared, inspection={})["exit_code"], 2)

    def test_provenance_checks_local_basename_remote_pin_and_inspection_identity(self):
        record = dict(_policy_manifest(), recipe="deepseek41", source_identity="a" * 64,
                      local_checkpoint=False, checkpoint_repository="org/model", checkpoint_revision="rev",
                      reproduction_args=["ignition", "export", "org/model@rev"])
        def gate(payload, inspection=None):
            return suite.build_report(metadata=payload, inspection=inspection,
                                      require_provenance=True)["gates"]["provenance"]
        self.assertEqual(gate(record)["status"], "pass")
        for change in ({"checkpoint_revision": "other"}, {"recipe": "other"}, {"source_identity": "A" * 64}):
            self.assertEqual(gate(record | change)["status"], "fail")
        self.assertEqual(gate(record, {"preparation": dict(record, source_identity="b" * 64)})["status"], "fail")
        receipt = gate(record, {"deployments": [{"rebuild": record}, {"preparation": record}]})
        self.assertEqual(receipt["inspection_records_compared"], 2)
        self.assertEqual(receipt["status"], "pass")
        self.assertEqual(gate(record, {"deployments": [{"rebuild": dict(record, source_identity="b" * 64)}]})["status"], "fail")
        for malformed in ({"preparation": None}, {"rebuild": {}}, {"source_identity": "b" * 64}):
            self.assertEqual(gate(record, malformed)["status"], "invalid")
        local = dict(record, local_checkpoint=True, checkpoint_revision="",
                     reproduction_args=["ignition", "export", "my-checkpoint"])
        self.assertEqual(gate({"preparation": local})["status"], "pass")
        local["reproduction_args"][2] = "/host/my-checkpoint"
        self.assertEqual(gate(local)["status"], "fail")
        self.assertEqual(gate(dict(record, local_checkpoint=1))["status"], "invalid")

    def test_recorded_environment_names_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "names.json"
            argv = Path(tmp) / "argv.json"
            argv.write_text("[]")
            def run(names, *options):
                path.write_text(json.dumps(names))
                return subprocess.run([sys.executable, SCRIPT_PATH, "--argv", argv, "--env-names", path, *options],
                                      capture_output=True, text=True)
            names = ["FLARE_BIN", "FLASHINFER_REPO", "FLASHINFER_SHA", "FLASHINFER_TREE", "PATH", "B12X_TUNE"]
            self.assertEqual(run(names).returncode, 1)
            result = run(names, "--allow-env", "B12X_TUNE")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["gates"]["export_environment"]["allowed"], ["B12X_TUNE"])
            self.assertEqual(run(["FLARE_TRACE"], "--allow-env", "FLARE_TRACE").returncode, 2)
            invalid = run(["FLARE_LOG=private-value"])
            self.assertEqual(invalid.returncode, 2)
            self.assertNotIn("private-value", invalid.stderr + invalid.stdout)

    def test_weight_reuse_checks_scoped_fields_without_requiring_unused_drafts(self):
        dp = {"key": "dp_ep", "scope": 1, "value": {"bool_value": False}}
        target = {"key": "packing", "scope": 3, "value": {"list_value": {"values": [{"uint_value": 1}]}}}
        draft = {"key": "draft_format", "scope": "draft_weight", "value": "fp8"}
        seed = {"preparation": {"parameters": [dp, target, draft]}}
        request = {"parameters": [dp, dict(target, scope="PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", value=[1])]}
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "seed.json.gz"
            source.write_bytes(gzip.compress(json.dumps(seed).encode()))
            metadata = Path(tmp) / "request.json"
            metadata.write_text(json.dumps(request))
            result = subprocess.run([sys.executable, SCRIPT_PATH, "--metadata", metadata, "--seed", source],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            receipt = json.loads(result.stdout)
            self.assertEqual(receipt["inputs"]["seed"]["sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(receipt["gates"]["weight_reuse"]["status"], "pass")
        for entries in ([dp, dict(target, value=[True])], [dp, target, dict(draft, value="fp4")],
                        [dict(dp, value=True), target], [dp]):
            gate = suite.build_report(metadata={"parameters": entries}, seed=seed)["gates"]["weight_reuse"]
            self.assertEqual(gate["status"], "fail", gate)
        for entries in ([], [dp, dp], [dict(dp, value=1)], [dict(dp, scope=2)],
                        [dp, dict(target, scope="future")], [dp, {"key": "packing", "value": 1}]):
            gate = suite.build_report(metadata=request, seed={"parameters": entries})["gates"]["weight_reuse"]
            self.assertEqual(gate["status"], "invalid", gate)

    def test_inspection_compares_effective_tbo_limit(self):
        prepared = {"dp_ep": True, "ep_dispatch_codec": "mxfp8", "ep_combine_codec": "bf16",
                    "ep_expert_layout": "interleaved", "ep_max_local_tokens": 4096, "dp_ep_prefill_tbo": True}
        runtime = {"attention_parallel": "dp", "expert_parallel": "ep", "dp_world_size": 4,
                   "ep_world_size": 4, "ep_dispatch_codec": "mxfp8", "ep_combine_codec": "bf16",
                   "ep_expert_layout": "interleaved", "ep_max_local_tokens": 1023}
        for incomplete in (runtime, dict(runtime, ep_hetero_recv_tokens=False), dict(runtime, ep_hetero_recv_tokens=None)):
            inspection = {"parallelism": incomplete}
            self.assertFalse(suite.build_report(metadata=inspection)["ok"])
            self.assertFalse(suite.build_report(metadata=prepared, inspection=inspection)["ok"])
        runtime["ep_hetero_recv_tokens"] = 0
        self.assertTrue(suite.build_report(metadata=prepared, inspection={"parallelism": runtime})["ok"])
        prepared["dp_ep_verify_tbo"] = True
        runtime["ep_max_local_tokens"] = 626
        report = suite.build_report(metadata=prepared, inspection={"parallelism": runtime})
        self.assertEqual(report["gates"]["inspect_consistency"]["status"], "pass")
        self.assertEqual(report["gates"]["lossless_policy"]["status"], "fail")

    def test_typed_normalization_preserves_independent_qualification_evidence(self):
        lossy = {"precision_policy": {"prefill_dma_codec": "mxfp4-a2a"}}
        for evidence in (lossy, {"dp_ep_audit": lossy}, {"preparation": lossy}):
            report = suite.build_report(metadata={"ep_shadow_experts": 0, **evidence})
            self.assertEqual(report["gates"]["lossless_policy"]["status"], "fail", report)
        for evidence in ({"dp_ep_audit": {}}, {"precision_policy": None}, {"precision_policy": {}},
                         {"preparation": {"memory_report": {"world_size": 2, "ranks": [{"rank": 0}]}}}):
            report = suite.build_report(metadata={**_policy_manifest(), **evidence})
            self.assertEqual(report["exit_code"], 2, report)

    def test_reproduction_arguments_are_independent_of_explicit_argv(self):
        command = ["ignition", "export", "deepseek-v4.1-flash", "--ep-shadow-experts=4"]
        for metadata in ({"ep_shadow_experts": 0, "reproduction_args": command},
                         {"preparation": {"ep_shadow_experts": 0, "reproduction_args": command}}):
            for argv in (None, [], ["--ep-shadow-experts=0"]):
                report = suite.build_report(metadata=metadata, argv_payload=argv)
                self.assertEqual(report["exit_code"], 1, report)
                self.assertIn("--ep-shadow-experts", report["gates"]["manifest_completeness"]["active_flags"])
        payload = dict(_policy_manifest(), reproduction_args=["--dp-ep", "--max-concurrency-per-rank", "64"])
        self.assertTrue(suite.build_report(metadata=payload)["ok"])
        payload["reproduction_args"] = ["--ep-combine-codec=mxfp4"]
        self.assertEqual(suite.build_report(metadata=payload)["gates"]["lossless_policy"]["status"], "fail")
        for malformed in (None, "--dp-ep", [False]):
            payload["reproduction_args"] = malformed
            self.assertEqual(suite.build_report(metadata=payload)["exit_code"], 2)

    def test_explicit_report_commands_are_checked_independently(self):
        tokens = ["--split-speculative", "--dp-ep", "--max-concurrency", "64"]
        nested = {"model": {"candidate": {"argv": tokens}}}
        for payload, path in (
            (nested, "model.candidate.argv"),
            ({"argv": [], **nested}, "model.candidate.argv"),
            ({"argv": [], "memory_report": {"ranks": [{"ep_combine_codec": "bf16", "argv": tokens}]}},
             "memory_report.ranks[0].argv"),
        ):
            for metadata, key in ((None, "export_argv"), ({"dp_ep": False}, "manifest_completeness")):
                report = suite.build_report(argv_payload=payload, metadata=metadata)
                self.assertEqual(report["exit_code"], 1, report)
                issues = report["gates"][key]["issues"]
                for text in ("--split-speculative", "--max-concurrency-per-rank"):
                    self.assertTrue(any(path in issue and text in issue for issue in issues), issues)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "report.json"
            source.write_text(json.dumps(nested))
            run = subprocess.run([sys.executable, SCRIPT_PATH, "--argv", source], capture_output=True, text=True)
            self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
            self.assertEqual(json.loads(run.stdout)["gates"]["export_argv"]["status"], "fail")
        nested["model"]["candidate"]["argv"] = ["--dp-ep"]
        self.assertEqual(suite.build_report(argv_payload=nested, metadata={"dp_ep": False})["exit_code"], 1)
        nested["model"]["candidate"]["argv"] = []
        self.assertTrue(suite.build_report(argv_payload=nested, metadata={"dp_ep": False})["ok"])

    def test_served_graph_geometry_and_per_view_uniqueness(self):
        narrow = "narrow-packed-prefill-b2-w4-p8-no-mtp"
        valid = ["decode8", narrow, "cp4_prefill4096", "cp4_terminal_prefill2048",
                 "coexec_terminal_prefill512", "coexec_cp2_prefill64",
                 "coexec_packed_terminal_prefill-b2-w4-p8", "speculative1x1",
                 "cp4_packed-speculative8x1-drafts0-tokens8", "packed-proposal8x2-drafts1",
                 "packed-verify8x2-drafts1-tokens16"]
        def gate(data):
            return suite.build_report(argv_payload=[], graphs=data)["gates"]["served_graphs"]
        views = [{"rank": 0, "graphs": valid}, {"rank": 1, "graphs": ["decode8"]}]
        result = gate({"rank_views": views})
        self.assertEqual(result["status"], "pass", result)
        self.assertFalse(result["identical_name_sets"])
        self.assertEqual(gate({"rank_views": views * 2})["status"], "invalid")
        for bad in ("decode8", "decode0", "speculative1x1-no-mtp", "cp4_prefill63",
                    "packed-prefill-b2-w4-p9", "narrow-cp2_decode1", "cp8_prefill64",
                    "packed-proposal8x1-drafts0", "cp4_terminal_prefill1024",
                    "packed-verify8x2-drafts1-tokens17", "coexec_cp2_prefill62"):
            self.assertEqual(gate({"graphs": ["decode8", bad]})["status"], "fail", bad)
        descriptor = {"name": narrow, "kind": "prefill", "sampling_mode": "general", "batch_capacity": 2,
                      "token_capacity": 4, "packed_token_capacity": 8}
        doc = {"directory": {"graphs": 1}, "execution": {"graphs": [descriptor], "tuning_graphs": ["other"]}}
        self.assertEqual(gate(doc)["status"], "pass")
        descriptor["packed_token_capacity"] = 7
        self.assertEqual(gate(doc)["status"], "fail")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "argv").write_text("[]")
            path = root / "graphs"
            path.write_text(json.dumps({"rank_views": views}))
            run = subprocess.run([sys.executable, SCRIPT_PATH, "--argv", root / "argv", "--graphs", path],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["inputs"]["graphs"]["sha256"],
                             hashlib.sha256(path.read_bytes()).hexdigest())

    def test_rank_views_obey_declared_rank_count(self):
        def gate(data):
            return suite.build_report(argv_payload=[], graphs=data)["gates"]["served_graphs"]
        view0 = {"rank": 0, "graphs": ["decode8"]}
        view1 = {"rank": 1, "graphs": ["decode8"]}
        self.assertEqual(gate({"ranks": 2, "rank_views": [view0, view1]})["status"], "pass")
        self.assertEqual(gate({"ranks": 2, "rank_views": [view0]})["status"], "pass")
        for bad in (
            {"ranks": 0, "rank_views": [view0]},
            {"ranks": True, "rank_views": [view0]},
            {"ranks": "2", "rank_views": [view0]},
            {"ranks": 1, "rank_views": [view0, view1]},
            {"ranks": 2, "rank_views": [view0, {"rank": 2, "graphs": ["decode8"]}]},
        ):
            self.assertEqual(gate(bad)["status"], "invalid", bad)

    def test_predispatch_counts_use_expanded_utf8_replay_not_request(self):
        replay = ["export", "é", "--graph-allow-list=a,b"]
        metadata = {"preparation": {"recipe": "deepseek41", "reproduction_args": replay,
                                    "parameters": [{"key": "dp_ep", "value": False}]}}
        receipt = {"ok": True, "recipe": "deepseek41", "reproduction_args_count": 3,
                   "max_reproduction_arg_bytes": 22, "total_reproduction_args_bytes": 30,
                   "graph_allow_list_count": 2, "parameter_count": 1}
        def check(data):
            return suite.build_report(argv_payload=["export"], metadata=metadata, predispatch=data)
        report = check(receipt)
        self.assertTrue(report["ok"], report)
        for key, value in receipt.items():
            altered = False if key == "ok" else "other" if key == "recipe" else value + 1
            report = check(receipt | {key: altered})
            self.assertEqual(report["exit_code"], 1, report)
            self.assertIn(key, str(report["issues"]))
        for bad in (dict(receipt, ok=1), dict(receipt, parameter_count=True),
                    dict(receipt, extra=0), dict(receipt, graph_allow_list_count=2.0), {}):
            self.assertEqual(check(bad)["exit_code"], 2)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "metadata"
            source.write_text(json.dumps(metadata))
            saved = Path(tmp) / "receipt"
            saved.write_text(json.dumps(receipt))
            proc = subprocess.run([sys.executable, SCRIPT_PATH, "--metadata", source,
                                   "--predispatch-receipt", saved], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertEqual(json.loads(proc.stdout)["inputs"]["predispatch_receipt"]["sha256"],
                             hashlib.sha256(saved.read_bytes()).hexdigest())

    def test_prepack_report_composes_leak_gate_and_records_input(self) -> None:
        allocation = {
            "name": "device-37",
            "size": 794_296_320,
            "stored": 794_296_320,
            "storage": "scratch.attention_logits_overlay.float32",
            "graph_refs": 0,
        }
        leaked = {"allocations": [allocation]}
        report = suite.build_report(argv_payload=[], prepack_report=leaked)
        self.assertEqual(report["exit_code"], 1, report)
        self.assertEqual(report["gates"]["prepack_leak"]["status"], "fail")
        self.assertTrue(any("device-37" in issue for issue in report["issues"]))
        self.assertEqual(report["gates"]["prepack_leak"]["audit"]["violations"][0]["allocation"], "device-37")

        clean = {"allocations": [dict(allocation, graph_refs=12)]}
        report = suite.build_report(argv_payload=[], metadata=_policy_manifest(), prepack_report=clean)
        self.assertEqual(report["exit_code"], 0, report)
        self.assertEqual(report["gates"]["prepack_leak"]["status"], "pass")
        self.assertEqual(report["gates"]["prepack_leak"]["audit"]["allocations_checked"], 1)
        self.assertEqual(report["gates"]["prepack_leak"]["issues"], [])

        missing_refs = {key: value for key, value in allocation.items() if key != "graph_refs"}
        for invalid in ({}, {"allocations": []}, {"allocations": [missing_refs], "graph_refs": {}}):
            report = suite.build_report(argv_payload=[], prepack_report=invalid)
            self.assertEqual(report["exit_code"], 2, invalid)
            self.assertEqual(report["gates"]["prepack_leak"]["status"], "invalid")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = root / "argv.json"
            argv.write_text("[]")
            prepack = root / "plan.json.gz"
            prepack.write_bytes(gzip.compress(json.dumps(leaked).encode()))
            result = subprocess.run(
                [sys.executable, SCRIPT_PATH, "--argv", argv, "--prepack-report", prepack],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 1, result.stderr + result.stdout)
            receipt = json.loads(result.stdout)
            self.assertEqual(receipt["inputs"]["prepack_report"]["sha256"],
                             hashlib.sha256(prepack.read_bytes()).hexdigest())
            self.assertEqual(receipt["gates"]["prepack_leak"]["status"], "fail")

    def test_scheduler_descriptors_are_not_rank_file_rows(self):
        def passes(row):
            return suite.build_report(argv_payload=[], graphs={"execution": {"graphs": [row]}})["ok"]

        row = {"name": "cp4_decode8", "kind": "decode", "sampling_mode": "general",
               "batch_capacity": 8, "token_capacity": 1, "packed_token_capacity": 0}
        self.assertTrue(passes(row))
        for change in ({"kind": "prefill"}, {"packed_token_capacity": 1}, {"sampling_mode": "other"},
                       {"batch_capacity": True}, {"token_capacity": 1.0}):
            self.assertFalse(passes(row | change), change)
        self.assertFalse(passes({"name": "decode8"}))
        for name in ("decode8", "cp4_decode8", "cp2_decode8", "narrow-decode8", "init8",
                     "restore8", "snapshot8", "resume8-no-mtp"):
            kind = name.removeprefix("narrow-").removeprefix("cp4_").removeprefix("cp2_").split("8")[0]
            dense = dict(row, name=name, kind=kind)
            self.assertTrue(passes(dense), name)
            for change in ({"batch_capacity": 4}, {"token_capacity": 2}, {"kind": "prefill"},
                           {"prefill_capacity": 8}):
                self.assertFalse(passes(dense | change), (name, change))
        for kind, width in (("prefill", 4096), ("terminal_prefill", 4096), ("scored_prefill", 64),
                            ("vision", 16384)):
            single = dict(row, name=f"{kind}{width}", kind=kind, token_capacity=width, batch_capacity=1)
            self.assertTrue(passes(single), kind)
            for change in ({"batch_capacity": 2}, {"batch_capacity": 8}, {"token_capacity": 1},
                           {"token_capacity": width // 2}, {"kind": "decode"}):
                self.assertFalse(passes(single | change), (kind, change))
        for prefix in ("", "terminal_"):
            prefill = dict(row, name=f"{prefix}packed_prefill8x16", kind=prefix + "prefill",
                           token_capacity=16, packed_token_capacity=16)
            self.assertTrue(passes(prefill))
            self.assertTrue(passes(dict(prefill, packed_token_capacity=0)))
            self.assertFalse(passes(dict(prefill, batch_capacity=1)))
            self.assertFalse(passes(dict(prefill, packed_token_capacity=15)))
            self.assertFalse(passes(dict(prefill, name=prefix + "prefill16")))
        for name, width, drafts, packed in (("speculative8x4", 4, 3, 32),
                                            ("cp2_speculative8x4p12", 4, 3, 12),
                                            ("packed-speculative8x1-drafts0-tokens8", 1, 0, 8),
                                            ("narrow-packed-proposal8x4-drafts2", 4, 2, 8),
                                            ("packed-verify8x4-drafts2-tokens16", 4, 2, 16)):
            spec = dict(row, name=name, kind="speculative", token_capacity=width, draft_tokens=drafts,
                        packed_token_capacity=packed)
            self.assertTrue(passes(spec), name)
            for change in ({"draft_tokens": drafts + 1}, {"draft_tokens": False}, {"draft_source": True},
                           {"speculation_enabled": False}, {"verify_tokens": width + 1},
                           {"kind": "decode"}, {"packed_token_capacity": packed - 1}):
                self.assertFalse(passes(spec | change), (name, change))

    def test_tuning_bindings_match_declared_producers_in_catalog_order(self):
        bindings = [{"buffer": "b", "tuning_graph": "second"}, {"buffer": "a", "tuning_graph": "first"}]
        graph = dict(name="decode8", kind="decode", sampling_mode="general", batch_capacity=8,
                     token_capacity=1, packed_token_capacity=0, tuned_bindings=bindings)
        first = dict(name="first", outputs=["a"], status_buffer="s1")
        second = dict(name="second", outputs=["b"], status_buffer="s2")
        execution = dict(graphs=[graph], tuning_graphs=[first, second], tuning_graph_count=2,
                         referenced_tuning_bindings=["first", "second"], contract_error=None,
                         contract_graph_names=["decode8"], contract_graph_count_parsed=1,
                         contract_version_parsed=2, prepared_contract_version=2)

        def check(count=4, **changes):
            doc = {"directory": {"graphs": count}, "execution": execution | changes}
            return suite.build_report(argv_payload=[], graphs=doc, check_tuning=True)["gates"]["served_graphs"]

        self.assertEqual(check()["tuning"], {"producers": 2, "referenced": ["first", "second"], "outputs": 2})
        self.assertEqual(check(count=2)["status"], "fail")
        self.assertEqual(check(graphs=[dict(graph, tuned_bindings=[])], referenced_tuning_bindings=[])["status"], "pass")
        for change in (dict(tuning_graph_count=True), dict(contract_graph_count_parsed=True),
                       dict(contract_error="parse failed"), dict(contract_version_parsed=1),
                       dict(contract_graph_names=["other"]), dict(referenced_tuning_bindings=["second", "first"]),
                       dict(graphs=[dict(graph, tuned_bindings=bindings * 2)]),
                       dict(graphs=[dict(graph, tuned_bindings=[dict(bindings[0], tuning_graph="first")])])):
            self.assertEqual(check(**change)["status"], "fail", change)
        for change in (dict(name="decode8"), dict(name="first"), dict(outputs=[]), dict(outputs=["a"]),
                       dict(outputs=["completion_records"]), dict(status_buffer="s1"), dict(status_buffer="a")):
            self.assertEqual(check(tuning_graphs=[first, second | change])["status"], "fail", change)
        with tempfile.TemporaryDirectory() as tmp:
            argv, path = Path(tmp) / "argv", Path(tmp) / "graphs"
            argv.write_text("[]")
            path.write_text(json.dumps({"directory": {"graphs": 3}, "execution": execution}))
            cmd = [sys.executable, SCRIPT_PATH, "--argv", argv, "--graphs", path, "--check-tuning"]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            path.write_text(json.dumps({"rank_views": [{"rank": 0, "graphs": ["decode8"]}]}))
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 1)

    def test_packed_mask_requires_matching_split_catalog_only_when_requested(self):
        common = {"kind": "speculative", "sampling_mode": "general", "batch_capacity": 8,
                  "draft_tokens": 7, "token_capacity": 8}
        proposal = dict(common, name="packed-proposal8x8-drafts7", packed_token_capacity=8)
        verify = dict(common, name="packed-verify8x8-drafts7-tokens32", packed_token_capacity=32)
        geometry = {"mixed": False, "max_batch": 8, "geometries": ["8x7"]}
        mask = {"dtype": "int32", "shape": [64, 8, 4040], "capacity": 64 * 8 * 4040 * 4}
        row = {"state": "declared", "layout_error": None, "geometry_error": None,
               "proposal_graphs": 1, "verify_graphs": 1, "split_geometry": geometry,
               "drafts": {"dtype": "int32", "shape": [64, 7], "capacity": 1792}, "mask": mask}
        execution = {"graphs": [proposal, verify], "packed_tool_mask": row}

        def check(record, **options):
            return suite.build_report(argv_payload=[], graphs={"execution": record},
                                      require_mask=True, **options)["ok"]

        def check_optional(record, **options):
            return suite.build_report(argv_payload=[], graphs={"execution": record},
                                      **options)["gates"]["served_graphs"]

        self.assertTrue(check(execution, vocabulary=129280))
        self.assertFalse(check(execution, vocabulary=129281))
        self.assertFalse(check(dict(execution, graphs=[proposal])))
        optional = check_optional(execution)
        self.assertEqual(optional["status"], "pass")
        self.assertTrue(optional["packed_tool_mask_checked"])
        self.assertEqual(optional["packed_tool_mask_required"], False)
        absent_execution = {
            "graphs": [{"name": "decode8", "kind": "decode", "sampling_mode": "general",
                        "batch_capacity": 8, "token_capacity": 1, "packed_token_capacity": 0}],
            "packed_tool_mask": {
                "state": "absent", "layout_error": None, "geometry_error": None,
                "split_geometry": {"mixed": False, "max_batch": 0, "geometries": []},
                "proposal_graphs": 0, "verify_graphs": 0, "drafts": None, "mask": None,
            },
        }
        absent = check_optional(absent_execution)
        self.assertEqual(absent["status"], "pass")
        self.assertFalse(absent["packed_tool_mask_checked"])
        self.assertEqual(
            suite.build_report(argv_payload=[], graphs={"execution": absent_execution},
                               require_mask=True)["gates"]["served_graphs"]["status"],
            "fail",
        )
        for changed in (
            dict(execution, packed_tool_mask=None),
            dict(execution, packed_tool_mask=row | {"state": "incomplete", "mask": None}),
            dict(execution, packed_tool_mask=row | {"state": "bogus"}),
            dict(execution, packed_tool_mask=row | {"proposal_graphs": 2}),
            dict(execution, packed_tool_mask=row | {"verify_graphs": 0}),
            dict(execution, packed_tool_mask=row | {
                "mask": dict(mask, shape=[64, 9, 4040], capacity=64 * 9 * 4040 * 4),
            }),
            dict(execution, packed_tool_mask=absent_execution["packed_tool_mask"] | {
                "layout_error": "stride",
            }),
        ):
            result = check_optional(changed)
            self.assertEqual(result["status"], "fail", changed)
            self.assertFalse(result["packed_tool_mask_checked"])
        for change in ({"state": "absent"}, {"state": "incomplete"}, {"layout_error": "stride"},
                       {"geometry_error": False}, {"proposal_graphs": True}, {"verify_graphs": 0},
                       {"mask": dict(mask, dtype="uint32")}, {"mask": dict(mask, capacity=1)},
                       {"drafts": None}, {"split_geometry": dict(geometry, mixed=0)},
                       {"split_geometry": dict(geometry, max_batch=4)}):
            self.assertFalse(check(dict(execution, packed_tool_mask=row | change)), change)
        legacy = {"execution": {"graphs": [proposal, verify]}}
        self.assertTrue(suite.build_report(argv_payload=[], graphs=legacy)["ok"])
        self.assertFalse(check(legacy["execution"]))
        extended = dict(verify, name="packed-verify8x10-drafts7-tokens32", token_capacity=10)
        wider = dict(mask, shape=[64, 10, 4040], capacity=64 * 10 * 4040 * 4)
        extended_row = dict(row, mask=wider, split_geometry=dict(geometry, geometries=["8x7", "10x7"]))
        catalog = {"graphs": [proposal, extended], "packed_tool_mask": extended_row}
        self.assertFalse(check(catalog))
        self.assertTrue(check(catalog, sa_depth=2))
        with tempfile.TemporaryDirectory() as tmp:
            argv = Path(tmp) / "argv"
            argv.write_text("[]")
            graphs = Path(tmp) / "inspect"
            graphs.write_text(json.dumps({"execution": catalog}))
            cmd = [sys.executable, SCRIPT_PATH, "--argv", argv, "--graphs", graphs,
                   "--require-packed-tool-mask", "--mask-vocabulary", "129280"]
            for depth, code in (("0", 1), ("2", 0)):
                proc = subprocess.run([*cmd, "--sa-extension-depth", depth], capture_output=True, text=True)
                self.assertEqual(proc.returncode, code, proc.stdout + proc.stderr)

    def test_graph_selector_count_on_explicit_and_recorded_commands(self):
        self.assertEqual(suite.build_report(argv_payload=["x"] * 4097)["exit_code"], 2)
        for bad in ("a,,b,", "a,a", "a, b", "a,b ", "/a,b", "a,b\\c", "a,\x00b", "a,\x81b"):
            tokens = ["--graph-allow-list=" + bad]
            self.assertEqual(suite.build_report(argv_payload=tokens)["exit_code"], 2, bad)
            record = {"dp_ep": False, "reproduction_args": tokens}
            self.assertEqual(suite.build_report(metadata=record)["exit_code"], 2, bad)
        maximum = ",".join(f"n{i}" for i in range(65536))
        for tokens in (["--graph-allow-list", maximum], ["--graph-allow-list=" + maximum]):
            self.assertTrue(suite.build_report(argv_payload=tokens)["ok"])
            tokens[-1] += ",n"
            for report in (suite.build_report(argv_payload=tokens),
                           suite.build_report(metadata={"dp_ep": False, "reproduction_args": tokens})):
                self.assertEqual(report["exit_code"], 2)
                self.assertIn("65536", str(report["issues"]))

    def test_selector_config_and_staged_forward_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selector = root / "selector"
            selector.write_text("a,b\n")
            config = root / "export.toml"
            keys = ("kernel_cache", "core_cache", "hub_cache", "export_staging", "prefix_cache")
            config.write_text('[preparation]\nautotune_effort="default"\n[paths]\n' +
                              "".join(f'{key}="{root / key}"\n' for key in keys))
            db = root / "kernel_cache/b12x/preparation/key.progress.sqlite3"
            db.parent.mkdir(parents=True)
            db.write_bytes(b"db")
            cache = root / "core_cache/graph-subsets"
            (cache / "refs").mkdir(parents=True)
            (cache / "refs/org_2Fmodel").write_text("r1")
            carrier = cache / "models/org_2Fmodel/r1/model.safetensors"
            carrier.parent.mkdir(parents=True)
            carrier.write_bytes(b"data")
            forwards = root / "forwards"
            forwards.mkdir()
            blob = forwards / "a.bin"
            blob.write_bytes(b"forward")
            hashes = root / "hashes"
            hashes.write_text(f"{hashlib.sha256(blob.read_bytes()).hexdigest()}  a.bin\n")
            argv = root / "argv.json"
            tokens = ["ignition", "export", "org/model", "--config", str(config), "--graph-allow-list=a,b"]
            argv.write_text(json.dumps(tokens))

            def run(*extra, bind_selector=True):
                selector_args = ["--selector", selector] if bind_selector else []
                proc = subprocess.run([sys.executable, SCRIPT_PATH, "--argv", argv, *selector_args,
                                       "--export-toml", config, "--run-dir", root, "--check-caches",
                                       "--cache-model", "org/model", "--forwards", forwards,
                                       "--forward-manifest", hashes, *extra], capture_output=True, text=True)
                report = json.loads(proc.stdout)
                self.assertEqual(proc.returncode, report["exit_code"])
                return report["gates"]["export_inputs"]

            evidence = run()
            self.assertEqual(evidence["status"], "pass", evidence)
            self.assertEqual(evidence["selector"]["graph_allow_list_count"], 2)
            self.assertEqual(evidence["toml"]["sha256"], hashlib.sha256(config.read_bytes()).hexdigest())
            self.assertEqual(evidence["forwards"]["count"], 1)
            self.assertFalse(evidence["forwards"]["has_guards"])
            self.assertEqual(evidence["caches"]["ref"], "r1")
            self.assertEqual(run("--expected-cache-ref", "r1")["status"], "pass")
            self.assertEqual(run("--expected-cache-ref", "r2")["status"], "fail")
            self.assertEqual(run("--expected-cache-ref", "../r1")["status"], "invalid")
            ref = cache / "refs/org_2Fmodel"
            ref.write_text("r1\nr2")
            self.assertEqual(run()["status"], "invalid")
            ref.write_text("r1\n")
            for suffix, status in ((["--graph-allow-list", "a,b"], "pass"),
                                   (["--graph-allow-list=c,d"], "invalid"), ([], "invalid")):
                argv.write_text(json.dumps({"argv": tokens, "model": {"candidate": {"argv": tokens[:-1] + suffix}}}))
                result = run(bind_selector=False)
                self.assertEqual(result["status"], status, result)
                if status == "invalid":
                    self.assertIn("--graph-allow-list", str(result["issues"]))
            argv.write_text(json.dumps(tokens))
            blob.write_bytes(b"")
            self.assertIn("empty forward", str(run()["issues"]))
            blob.write_bytes(b"forward")
            self.assertEqual(run("--selector-sha256", "0" * 64)["status"], "fail")
            tokens[-1] = "--graph-allow-list=a"
            tokens[4] = "another.toml"
            argv.write_text(json.dumps(tokens))
            blob.write_bytes(b"changed")
            db.with_name(db.name + "-wal").touch()
            (forwards / "alias").symlink_to(blob)
            failed = run("--core-cache-source", root / "core_cache")
            for issue in ("--graph-allow-list", "--config", "digest mismatch", "WAL/SHM", "symlink", "source cache"):
                self.assertIn(issue, str(failed["issues"]))

    def test_offload_controls_need_an_enabled_export_command(self):
        for args in (["--offload-only"], ["--offload-predictor=learned"],
                     ["--offload-predictor-weights", "weights"],
                     ["--enable-offload", "--offload-only", "--no-enable-offload"]):
            for metadata in (None, {"tiered_moe_offload": True}):
                report = suite.build_report(argv_payload=args, metadata=metadata)
                self.assertEqual(report["exit_code"], 1, report)
                self.assertTrue(any("require" in issue and "--enable-offload" in issue for issue in report["issues"]))
        for args in (["--offload-predictor=auto"], ["--offload-extents-dir", "shared"],
                     ["--offload-only", "--enable-offload"], ["--offload-predictor=direct", "--enable-offload"]):
            self.assertTrue(suite.build_report(argv_payload=args)["ok"], args)

    def test_obsolete_export_options_and_dp_ep_concurrency(self):
        for flag, replacement in (
            ("--split-speculative", "--speculative-schedule"),
            ("--packed-grammar", "--packed-grammar-mask"),
            ("--dp-ep-narrow-lanes=3", "--dp-ep-narrow-max-fleet-concurrency"),
            ("--grammar-continuation", "--packed-grammar-mask"),
            ("--max-concurrency=64", "--max-concurrency-per-rank"),
        ):
            for metadata in (None, _policy_manifest()):
                report = suite.build_report(argv_payload={"argv": [flag, "--dp-ep"]}, metadata=metadata)
                self.assertEqual(report["exit_code"], 1, report)
                self.assertTrue(any(replacement in issue for issue in report["issues"]), report)
        for argv in (["--max-concurrency", "64"], ["--dp-ep", "--no-dp-ep", "--max-concurrency=64"],
                     ["--dp-ep", "--max-concurrency-per-rank=64", "--packed-grammar-mask"],
                     ["--split-speculative-drafts=2"]):
            self.assertTrue(suite.build_report(argv_payload=argv)["ok"], argv)
        report = suite.build_report(argv_payload=["--max-concurrency", "8"], metadata=_policy_manifest())
        self.assertEqual(report["exit_code"], 1, report)

    def test_rank_world_and_requested_policy_remain_attached_to_evidence(self):
        metadata = {"ep_shadow_experts": 0, "world_size": 2,
                    "preparation": {"world_size": 1, "memory_report": {"ranks": [
                        {"rank": 0, "ep_combine_codec": "bf16"}]}}}
        self.assertEqual(suite.build_report(metadata=metadata)["exit_code"], 2)
        del metadata["preparation"]["world_size"]
        requested = {"ep_dispatch_codec": "mxfp8"}
        candidate = {"dp_ep_audit": {"precision_policy": {"ep_dispatch_codec": "bf16"}}}
        self.assertEqual(suite.build_report(metadata=metadata)["exit_code"], 2)
        payload = {"ep_shadow_experts": 0, "precision_policy": requested, "model": {"candidate": candidate}}
        self.assertEqual(suite.build_report(metadata=payload)["exit_code"], 1)
        candidate["dp_ep_audit"]["precision_policy"] = requested.copy()
        self.assertEqual(suite.build_report(metadata=payload)["exit_code"], 0)

    def test_render_is_deterministic_sorted_json(self) -> None:
        report = suite.build_report(metadata=_policy_manifest())
        first = suite.render_report(report)
        second = suite.render_report(suite.build_report(metadata=_policy_manifest()))
        self.assertEqual(first, second)
        self.assertTrue(first.endswith("\n"))
        loaded = json.loads(first)
        self.assertEqual(list(loaded), sorted(loaded))

    def test_cli_gzip_duplicate_key_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = root / "argv.json"
            argv.write_text(json.dumps(["--dp-ep", "--ep-shadow-experts=2", "--ep-dispatch-codec=mxfp8",
                                        "--ep-combine-codec=bf16"]), encoding="utf-8")
            metadata = root / "manifest.json.gz"
            with gzip.open(metadata, "wt", encoding="utf-8") as stream:
                json.dump(_policy_manifest(), stream)
            output = root / "receipt.json"
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--argv", str(argv),
                 "--metadata", str(metadata), "--output", str(output)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), json.loads(output.read_text(encoding="utf-8")))
            records = json.loads(result.stdout)["inputs"]
            for label, path in (("argv", argv), ("metadata", metadata)):
                self.assertEqual(records[label]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(output.read_text(encoding="utf-8"), suite.render_report(json.loads(output.read_text(encoding="utf-8"))))

            duplicate = root / "duplicate.json"
            duplicate.write_text('{"ep_shadow_experts": 0, "ep_shadow_experts": 0}', encoding="utf-8")
            bad = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--metadata", str(duplicate)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(bad.returncode, 2)
            self.assertIn("duplicate JSON key", bad.stderr)
            oversized = root / "oversized.json"
            with oversized.open("wb") as stream:
                stream.truncate((128 << 20) + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                suite._read_input(oversized)
            corrupt = root / "corrupt.json.gz"
            corrupt.write_bytes(gzip.compress(b"[]")[:-3])
            run = subprocess.run([sys.executable, SCRIPT_PATH, "--argv", corrupt], capture_output=True)
            self.assertEqual(run.returncode, 2)

            existing = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--argv", str(argv), "--output", str(output)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(existing.returncode, 2)

    def test_standalone_prepack_report_cli_exit_codes(self):
        allocation = {
            "name": "device-37",
            "size": 794_296_320,
            "stored": 794_296_320,
            "storage": "scratch.attention_logits_overlay.float32",
            "graph_refs": 12,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean = root / "clean.json"
            clean.write_text(json.dumps({"allocations": [allocation]}), encoding="utf-8")
            run_ok = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--prepack-report", str(clean)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(run_ok.returncode, 0, run_ok.stdout + run_ok.stderr)
            report_ok = json.loads(run_ok.stdout)
            self.assertTrue(report_ok["ok"])
            self.assertEqual(report_ok["gates"]["prepack_leak"]["status"], "pass")

            leak = root / "leak.json"
            leak.write_text(json.dumps({"allocations": [dict(allocation, graph_refs=0)]}), encoding="utf-8")
            run_fail = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--prepack-report", str(leak)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(run_fail.returncode, 1, run_fail.stdout + run_fail.stderr)
            report_fail = json.loads(run_fail.stdout)
            self.assertFalse(report_fail["ok"])
            self.assertEqual(report_fail["gates"]["prepack_leak"]["status"], "fail")

            bad = root / "bad.json"
            bad.write_text(json.dumps({"allocations": []}), encoding="utf-8")
            run_inv = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--prepack-report", str(bad)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(run_inv.returncode, 2, run_inv.stdout + run_inv.stderr)
            report_inv = json.loads(run_inv.stdout)
            self.assertEqual(report_inv["gates"]["prepack_leak"]["status"], "invalid")


if __name__ == "__main__":
    unittest.main()

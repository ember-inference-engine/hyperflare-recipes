#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Run the existing DeepSeek V4.1 offline export gates as one deterministic suite.

The suite is deliberately an orchestrator, not a new policy engine. It composes
``scripts/deepseek41_lossless_preflight.py::audit`` (lossless policy, lossy
opt-ins, grouped rank coverage) with
``scripts/deepseek41_shadow_manifest_audit.py`` (exported elastic shadow and CSF
metadata), the manifest gate (active export flags and required fields), and
``deepseek41_prepack_leak_gate.py`` (unreferenced device VMM allocations).
It uses only the Python standard library and does
not import torch, b12x, or ignition.

Inputs are optional independently:

* ``--argv`` accepts a JSON export argv list or a report object understood by
  the lossless preflight audit.
* ``--metadata`` accepts exported ``inspect.json`` or ``manifest.json``
  metadata (plain or gzip). Lossless policy fields found there are audited in
  addition to any separate ``--argv`` file, and the shadow manifest audit always
  runs on it.
* ``--prepack-report`` accepts a pre-pack export-plan allocation report (plain
  or gzip) audited by the pre-pack VMM leak gate.

The suite does not prove numerical parity, GPU execution, or that an exported
core boots. Those still require the documented export/qualification runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import zlib
from collections.abc import Sequence
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCHEMA_VERSION = 1
MAX_REQUEST_DEPTH = 64
MAX_POLICY_SOURCE_DEPTH = 64


if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import deepseek41_lossless_preflight as policy
from scripts.deepseek41_manifest_gate import _gate as manifest, read_export_json
from scripts.deepseek41_prepack_leak_gate import _gate as prepack_leak


def _read_input(path: Path) -> tuple[Any, dict[str, str]]:
    payload, raw = read_export_json(path)
    if payload is None:
        raise ValueError(f"{path}: expected an export input, not null")
    return payload, {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def _provenance(record, label, issues):
    if not isinstance(record, dict):
        raise ValueError(f"{label}: expected a preparation record")
    if record.get("recipe") != "deepseek41":
        issues.append(f"{label}: expected recipe deepseek41")
    source = record.get("source_identity")
    if not isinstance(source, str) or not re.fullmatch("[0-9a-f]{64}", source):
        issues.append(f"{label}: invalid source_identity")
    local = record.get("local_checkpoint")
    if type(local) is not bool:
        raise ValueError(f"{label}: expected boolean local_checkpoint")
    args = record.get("reproduction_args")
    if (not isinstance(args, list) or len(args) < 3 or args[:2] != ["ignition", "export"]
            or not all(isinstance(arg, str) and arg.strip() for arg in args)):
        raise ValueError(f"{label}: expected ignition export CHECKPOINT reproduction_args")
    repository = record.get("checkpoint_repository")
    revision = record.get("checkpoint_revision")
    checkpoint = args[2]
    if local:
        if revision not in ("", None) or checkpoint in (".", "..") or "/" in checkpoint or "\\" in checkpoint:
            issues.append(f"{label}: local checkpoint requires a basename and no revision")
    elif (not all(isinstance(field, str) and field.strip() for field in (repository, revision))
          or checkpoint != f"{repository}@{revision}"):
        issues.append(f"{label}: replay does not pin checkpoint_repository@checkpoint_revision")
    return source, local, checkpoint


def _inspection_origins(inspection, issues):
    """Ember exposes parallelism, but not necessarily an export preparation."""
    if not isinstance(inspection, dict):
        raise ValueError("inspect: expected an object")
    records = [("inspect", inspection)]
    if "deployments" in inspection:
        deployments = inspection["deployments"]
        if not isinstance(deployments, list) or not deployments:
            raise ValueError("inspect: expected a nonempty deployments array")
        records.extend((f"inspect.deployments[{i}]", item) for i, item in enumerate(deployments))
    for label, record in records:
        if not isinstance(record, dict):
            raise ValueError(f"{label}: expected an object")
        for key in ("preparation", "rebuild"):
            if key in record:
                yield _provenance(record[key], f"{label}.{key}", issues)
        if any(key in record for key in ("source_identity", "local_checkpoint", "checkpoint_repository",
                                          "checkpoint_revision", "reproduction_args")):
            yield _provenance(record, label, issues)


def _environment_gate(names, allow):
    # Ember tools/export-kit/preflight.py exempts these four kit settings.
    kit = {"FLASHINFER_REPO", "FLASHINFER_SHA", "FLASHINFER_TREE", "FLARE_BIN"}
    prefixes = ("B12X_", "FLARE_", "FLASHINFER_")
    if not isinstance(names, list) or not all(
        isinstance(name, str) and re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", name) for name in names
    ):
        raise ValueError("--env-names requires a JSON list of variable names, never values")
    overrides = {name for name in names if name.startswith(prefixes)}
    for name in allow:
        if name not in overrides or re.search(r"(^|_)(TRACE|DEBUG|DUMP|PROFILE|PROFILER|LOG|LOGLEVEL|LOG_LEVEL)(_|$)", name, re.I):
            raise ValueError("--allow-env requires a present tuning name, not a trace or debug variable")
    findings = [f"disallowed export override: {name}" for name in sorted(overrides - kit - set(allow))]
    return {"status": "fail" if findings else "pass", "issues": findings, "allowed": sorted(set(allow))}


def _policy_sources(metadata, issues, path="metadata", world=None, depth=0):
    """Keep qualification context attached to the rank and policy records it governs."""
    if depth > MAX_POLICY_SOURCE_DEPTH:
        raise ValueError(f"{path}: policy source nesting exceeds {MAX_POLICY_SOURCE_DEPTH}")
    declared = metadata.get("world_size", world)
    if world is not None and declared != world:
        raise ValueError(f"{path}: conflicting world sizes")
    if declared is not None:
        for group in (metadata, metadata.get("memory_report"), metadata.get("group")):
            if isinstance(group, dict) and isinstance(group.get("ranks"), list) and len(group["ranks"]) != declared:
                raise ValueError(f"{path}: rank count disagrees with world_size={declared}")
    for name in ("preparation", "parallelism", "manifest", "metadata"):
        if isinstance(metadata.get(name), dict):
            yield from _policy_sources(metadata[name], issues, f"{path}.{name}", declared, depth + 1)
    if "reproduction_args" in metadata:
        yield f"{path}.reproduction_args", metadata["reproduction_args"]
    requested = metadata.get("precision_policy")
    if "precision_policy" in metadata:
        if not isinstance(requested, dict) or not policy.FIELDS.intersection(requested):
            raise ValueError(f"{path}.precision_policy: missing policy fields")
        yield f"{path}.precision_policy", requested
        model = metadata.get("model")
        if isinstance(model, dict) and "candidate" in model:
            candidate = model["candidate"]
            audit = candidate.get("dp_ep_audit") if isinstance(candidate, dict) else None
            if not isinstance(audit, dict) or not isinstance(audit.get("precision_policy"), dict):
                raise ValueError(f"{path}.model.candidate: missing verified precision policy")
            if requested != audit["precision_policy"]:
                issues.append(f"{path}.model.candidate: differs from requested precision policy")
            yield f"{path}.model.candidate.precision_policy", audit["precision_policy"]
    if "dp_ep_audit" in metadata and not (metadata.get("role") == "reference" and metadata["dp_ep_audit"] is None):
        audit = metadata["dp_ep_audit"]
        if not isinstance(audit, dict) or "precision_policy" not in audit:
            raise ValueError(f"{path}.dp_ep_audit: missing precision policy")
        yield from _policy_sources(audit, issues, f"{path}.dp_ep_audit", declared, depth + 1)
    evidence = {key: metadata[key] for key in (
        "argv", "model", "group", "memory_report", "ranks", "world_size", "rank", "tuning_payload", "dfly2",
        "precision_policy",
    ) if key in metadata}
    if evidence:
        if declared is not None:
            evidence["world_size"] = declared
        yield path, {**evidence, **{key: metadata[key] for key in policy.FIELDS | {"dp_ep"} if key in metadata}}


def _lossless_gate(argv_payload: Any, metadata: Any, values: Any) -> dict[str, Any]:
    issues = []
    audited = False
    invalid = False
    sources = []
    if argv_payload is not None:
        sources.append(("argv", argv_payload))
    if values is not None:
        sources.append(("metadata", {key.removeprefix("speculation."): value for key, value in values.items()}))
        try:
            sources.extend(_policy_sources(metadata, issues))
        except ValueError as exc:
            issues.append(str(exc))
            invalid = True
        except RecursionError:
            issues.append("metadata: policy sources nested too deeply")
            invalid = True
    for label, payload in sources:
        try:
            findings = policy.audit(payload)
        except (argparse.ArgumentError, ValueError) as exc:
            if label.startswith("metadata") and not label.endswith(".precision_policy") and str(exc) == "no recognized policy fields or argv":
                continue
            issues.append(f"{label}: {exc}")
            invalid = True
        else:
            audited = True
            issues.extend(f"{label}: {issue}" for issue in findings)
    if invalid:
        return {"status": "invalid", "issues": issues}
    if not audited:
        return {"status": "skipped", "issues": [], "reason": "no policy fields in metadata"}
    return {"status": "fail" if issues else "pass", "issues": issues}


def _shadow_gate(metadata: Any, num_layers: int, require_csf_capacities: bool | None) -> dict[str, Any]:
    if metadata is None:
        return {"status": "skipped", "issues": [], "reason": "no --metadata input supplied"}
    try:
        audit = manifest.audit_shadow_manifest(
            metadata, num_layers=num_layers, require_csf_capacities=require_csf_capacities,
        ).as_dict()
    except ValueError as exc:
        return {"status": "invalid", "issues": [str(exc)]}
    issues = sorted(audit["issues"])
    audit["issues"] = issues
    return {"status": "pass" if audit["ok"] else "fail", "issues": issues, "audit": audit}


def _prepack_gate(payload: Any) -> dict[str, Any]:
    try:
        audit = prepack_leak.audit_prepack_allocations(payload)
    except ValueError as exc:
        return {"status": "invalid", "issues": [str(exc)]}
    rendered = audit.as_dict()
    issues = [
        f"{violation['allocation']}: {violation['reason']}"
        for violation in rendered["violations"]
    ]
    return {"status": "pass" if audit.ok else "fail", "issues": issues, "audit": rendered}


def _requested_commands(payload, path="--argv", depth=0):
    """Collect explicit export requests without treating metadata's rank-local argv as replay."""
    if depth > MAX_REQUEST_DEPTH:
        raise ValueError(f"{path}: command nesting exceeds {MAX_REQUEST_DEPTH}")
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a report object")
    for key in ("argv", "reproduction_args"):
        if key in payload:
            yield f"{path}.{key}", payload[key]
    model = payload.get("model")
    if isinstance(model, dict) and "candidate" in model:
        yield from _requested_commands(
            model["candidate"], f"{path}.model.candidate", depth + 1,
        )
    for key in ("manifest", "metadata", "preparation", "parallelism", "ep_shadow", "group", "memory_report",
                "tuning_payload", "parameters", "speculation", "draft_quantization", "dfly2",
                "dp_ep_audit", "precision_policy"):
        if isinstance(payload.get(key), dict):
            yield from _requested_commands(payload[key], f"{path}.{key}", depth + 1)
    if isinstance(payload.get("ranks"), list):
        for index, rank in enumerate(payload["ranks"]):
            yield from _requested_commands(rank, f"{path}.ranks[{index}]", depth + 1)


def _predispatch(receipt, metadata):
    """Compare a native rebuild_manifest receipt with the expanded preparation."""
    preparation = metadata.get("preparation", metadata) if isinstance(metadata, dict) else None
    if not isinstance(preparation, dict):
        raise ValueError("pre-dispatch evidence requires a preparation in --metadata")
    parameters = preparation.get("parameters")
    replay = preparation.get("reproduction_args")
    if not isinstance(parameters, list) or not parameters or not isinstance(replay, list) or not replay:
        raise ValueError("expected nonempty parameters and reproduction_args arrays")
    # The manifest gate already checked the replay types and byte limits.
    selector = manifest.export_inputs_audit.command_option(replay, "--graph-allow-list")
    largest = total = 0
    for arg in replay:
        size = len(arg) if arg.isascii() else len(arg.encode("utf-8"))
        total += size
        largest = max(largest, size)
    if not total:
        raise ValueError("empty reproduction command")
    expected = {
        "ok": True, "recipe": "deepseek41", "parameter_count": len(parameters),
        "reproduction_args_count": len(replay), "max_reproduction_arg_bytes": largest,
        "total_reproduction_args_bytes": total,
        "graph_allow_list_count": selector.count(",") + 1 if selector is not None else 0,
    }
    if not isinstance(receipt, dict) or receipt.keys() != expected.keys():
        raise ValueError("expected the seven native rebuild_manifest receipt fields")
    issues = []
    if preparation.get("recipe", "deepseek41") != "deepseek41":
        issues.append("unexpected preparation recipe")
    for key, value in expected.items():
        if type(receipt[key]) is not type(value):
            raise ValueError(f"{key}: wrong receipt type")
        if receipt[key] != value:
            issues.append(f"{key}: expected {value!r}")
    return {"status": "fail" if issues else "pass", "issues": issues, "expected": expected}


def build_report(
    *,
    argv_payload: Any | None = None,
    metadata: Any | None = None,
    inspection: Any | None = None,
    seed: Any | None = None,
    file_options: argparse.Namespace | None = None,
    graphs: Any | None = None,
    require_mask: bool = False,
    check_tuning: bool = False,
    vocabulary: int | None = None,
    sa_depth: int = 0,
    predispatch: Any | None = None,
    require_provenance: bool = False,
    env_names: list[str] | None = None,
    allow_env: Sequence[str] = (),
    num_layers: int = manifest.DEFAULT_NUM_LAYERS,
    require_csf_capacities: bool | None = None,
    prepack_report: Any | None = None,
    expected_graphs: int | None = None,
) -> dict[str, Any]:
    """Build a deterministic suite report from already-parsed JSON payloads."""
    if argv_payload is None and metadata is None and prepack_report is None:
        raise ValueError("supply at least one of --argv, --metadata or --prepack-report")
    values = None
    requested = []
    command_error = None
    if argv_payload is not None:
        try:
            requested = (list(_requested_commands(argv_payload)) if isinstance(argv_payload, dict)
                         else [("--argv", argv_payload)])
        except ValueError as exc:
            command_error = str(exc)
    completeness = {"status": "skipped", "issues": [], "reason": "no manifest supplied"}
    if metadata is not None:
        declarations = []
        try:
            values = manifest.manifest_values(metadata, declarations)
            commands = list(manifest.recorded_commands(metadata))
        except ValueError as exc:
            completeness = {"status": "invalid", "issues": [str(exc)]}
        else:
            commands.extend(requested)
            if not commands and "dp_ep" not in values and all(
                key.startswith("ep_shadow_") or key == "expert_scale_compression" for key in values
            ):
                completeness = {"status": "skipped", "issues": declarations, "reason": "shadow-only metadata"}
                if declarations:
                    completeness["status"] = "fail"
            else:
                try:
                    result = manifest.check_commands(values, commands, declarations)
                except ValueError as exc:
                    completeness = {"status": "invalid", "issues": [str(exc)]}
                else:
                    completeness = {"status": "pass" if result.ok else "fail", **result.as_dict()}
    gates = {
        "lossless_policy": _lossless_gate(argv_payload, metadata, values),
        "manifest_completeness": completeness,
        "shadow_manifest": _shadow_gate(values, num_layers, require_csf_capacities),
    }
    if command_error:
        gates["export_argv"] = {"status": "invalid", "issues": [command_error]}
    elif metadata is None and requested:
        try:
            findings = [f"{path}: {issue}" for path, tokens in requested
                        for issue in manifest.export_argv_issues(tokens)]
        except ValueError as exc:
            gates["export_argv"] = {"status": "invalid", "issues": [str(exc)]}
        else:
            gates["export_argv"] = {"status": "fail" if findings else "pass", "issues": findings}
    if predispatch is not None:
        try:
            if completeness["status"] == "invalid":
                raise ValueError("cannot check a receipt against invalid preparation data")
            gates["predispatch"] = _predispatch(predispatch, metadata)
        except ValueError as exc:
            gates["predispatch"] = {"status": "invalid", "issues": [str(exc)]}
    if graphs is not None or require_mask or check_tuning or vocabulary is not None or sa_depth:
        from _deepseek41_manifest_gate.graph_catalog import audit_graphs

        try:
            if not require_mask and (vocabulary is not None or sa_depth):
                raise ValueError("mask dimensions require --require-packed-tool-mask")
            gates["served_graphs"] = audit_graphs(graphs, inspection, require_mask=require_mask,
                                                   check_tuning=check_tuning, vocabulary=vocabulary, sa_depth=sa_depth)
        except ValueError as exc:
            gates["served_graphs"] = {"status": "invalid", "issues": [str(exc)]}
    if file_options is not None:
        if command_error or completeness["status"] == "invalid" or gates.get("export_argv", {}).get("status") == "invalid":
            gates["export_inputs"] = {"status": "invalid", "issues": ["cannot bind files to invalid commands"]}
        else:
            try:
                gates["export_inputs"] = manifest.export_inputs_audit.audit_inputs(
                    requested if metadata is None else commands, file_options,
                )
            except (ValueError, OSError) as exc:
                gates["export_inputs"] = {"status": "invalid", "issues": [str(exc)]}
    if prepack_report is not None:
        gates["prepack_leak"] = _prepack_gate(prepack_report)
    if env_names is not None:
        gates["export_environment"] = _environment_gate(env_names, allow_env)
    elif allow_env:
        raise ValueError("--allow-env requires --env-names")
    if require_provenance:
        discrepancies = []
        try:
            preparation = metadata.get("preparation", metadata) if isinstance(metadata, dict) else None
            origin = _provenance(preparation, "metadata", discrepancies)
            compared = 0
            if inspection is not None:
                for inspected in _inspection_origins(inspection, discrepancies):
                    compared += 1
                    if inspected != origin:
                        discrepancies.append("inspect: preparation source or checkpoint differs from metadata")
        except ValueError as exc:
            gates["provenance"] = {"status": "invalid", "issues": [*discrepancies, str(exc)]}
        else:
            gates["provenance"] = {"status": "fail" if discrepancies else "pass", "issues": discrepancies}
            if inspection is not None:
                gates["provenance"]["inspection_records_compared"] = compared
    if seed is not None:
        try:
            differences = manifest.weight_reuse_issues(seed, metadata)
        except ValueError as exc:
            gates["weight_reuse"] = {"status": "invalid", "issues": [str(exc)]}
        else:
            gates["weight_reuse"] = {"status": "fail" if differences else "pass", "issues": differences}
    if inspection is not None:
        try:
            if values is None:
                raise ValueError("--inspect requires valid --metadata preparation fields")
            mismatches = manifest.inspect_issues(values, inspection)
        except ValueError as exc:
            gates["inspect_consistency"] = {"status": "invalid", "issues": [str(exc)]}
        else:
            gates["inspect_consistency"] = {"status": "fail" if mismatches else "pass", "issues": mismatches}
    if metadata is not None and values is None:
        gates["shadow_manifest"] = {"status": "invalid", "issues": [], "reason": "invalid manifest"}
    if expected_graphs is not None:
        try:
            if type(expected_graphs) is not int or expected_graphs <= 0:
                raise ValueError("--expected-graphs must be a positive integer")
            observed = {}
            if inspection is not None:
                directory = inspection.get("directory") if isinstance(inspection, dict) else None
                count = directory.get("graphs") if isinstance(directory, dict) else None
                if type(count) is not int or count < 0:
                    raise ValueError("inspect.directory.graphs must be a nonnegative integer")
                observed["inspect"] = count
            if isinstance(graphs, dict) and "directory" in graphs:
                directory = graphs.get("directory")
                count = directory.get("graphs") if isinstance(directory, dict) else None
                if type(count) is not int or count < 0:
                    raise ValueError("graphs.directory.graphs must be a nonnegative integer")
                observed["graphs"] = count
            if not observed:
                raise ValueError("--expected-graphs requires --inspect or graphs with directory.graphs")
            findings = [
                f"{label}.directory.graphs {count} does not match expected {expected_graphs}"
                for label, count in sorted(observed.items()) if count != expected_graphs
            ]
            if len(observed) == 2 and observed["inspect"] != observed["graphs"]:
                findings.append(
                    f"inspect.directory.graphs {observed['inspect']} disagrees with "
                    f"graphs.directory.graphs {observed['graphs']}"
                )
            gates["expected_graphs"] = {
                "status": "fail" if findings else "pass",
                "issues": findings,
                "expected": expected_graphs,
                "observed": observed,
            }
        except ValueError as exc:
            gates["expected_graphs"] = {"status": "invalid", "issues": [str(exc)]}
    issues = [f"{name}: {issue}" for name, gate in gates.items() for issue in gate["issues"]]
    statuses = {gate["status"] for gate in gates.values()}
    exit_code = 2 if "invalid" in statuses else (1 if "fail" in statuses else 0)
    return {
        "schema_version": _SCHEMA_VERSION,
        "ok": exit_code == 0,
        "exit_code": exit_code,
        "inputs": {"argv": None, "metadata": None},
        "gates": gates,
        "issues": issues,
    }


def render_report(report: dict[str, Any]) -> str:
    """Render the canonical deterministic JSON form of a suite report."""
    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--argv", type=Path, help="export argv or report JSON")
    parser.add_argument("--metadata", type=Path, help="exported inspect.json/manifest.json (plain or .gz)")
    parser.add_argument("--inspect", type=Path, help="Ember inspect JSON to compare with --metadata preparation fields")
    parser.add_argument("--seed", type=Path, help="compare a seed core's scoped weight fields with --metadata")
    parser.add_argument("--require-provenance", action="store_true", help="check preparation source and checkpoint pin")
    parser.add_argument("--env-names", type=Path, help="JSON list of export environment variable names only")
    parser.add_argument("--allow-env", action="append", default=[], help="allow one recorded tuning variable by name")
    parser.add_argument("--num-layers", type=int, default=manifest.DEFAULT_NUM_LAYERS)
    csf = parser.add_mutually_exclusive_group()
    csf.add_argument("--csf", dest="csf", action="store_true", default=None)
    csf.add_argument("--no-csf", dest="csf", action="store_false")
    parser.add_argument("--predispatch-receipt", type=Path, help="compare native rebuild_manifest counts with preparation")
    parser.add_argument("--prepack-report", type=Path, help="pre-pack export-plan allocation report for the leak gate")
    parser.add_argument("--graphs", type=Path, help="check served graph names from Ember graphs or inspect JSON")
    parser.add_argument("--require-packed-tool-mask", action="store_true", help="require matching split grammar planes")
    parser.add_argument("--check-tuning", action="store_true", help="check inspect startup tuning producers and bindings")
    parser.add_argument("--mask-vocabulary", type=int, help="expected vocabulary size for mask words")
    parser.add_argument("--sa-extension-depth", type=int, default=0, help="additional verify tokens beyond draft depth + 1")
    parser.add_argument("--selector", type=Path, help="bind the graph selector to every export command")
    parser.add_argument("--selector-sha256", help="pin the original selector bytes")
    parser.add_argument("--forwards", type=Path, help="staged forward directory")
    parser.add_argument("--forward-manifest", type=Path, help="sha256sum manifest for the staged .bin files")
    parser.add_argument("--export-toml", type=Path, help="export-kit configuration passed to --config")
    parser.add_argument("--run-dir", type=Path, help="required parent of staging and prefix paths")
    parser.add_argument("--kernel-cache-source", type=Path)
    parser.add_argument("--core-cache-source", type=Path)
    parser.add_argument("--check-caches", action="store_true", help="inspect preparation JSON and SQLite file presence")
    parser.add_argument("--cache-model", help="check the core cache for this model repository")
    parser.add_argument("--expected-cache-ref", help="require the resolved core cache entry to match this ref")
    parser.add_argument("--expected-graphs", type=int,
                        help="require inspect/graphs directory.graphs to match this positive captured graph count")
    parser.add_argument("--output", type=Path, help="optional exclusive JSON receipt path")
    args = parser.parse_args(argv)
    if args.selector_sha256 is not None and not args.selector:
        parser.error("--selector-sha256 requires --selector")
    if bool(args.forwards) != bool(args.forward_manifest):
        parser.error("--forwards and --forward-manifest must be supplied together")
    if args.expected_cache_ref is not None and args.cache_model is None:
        parser.error("--expected-cache-ref requires --cache-model")
    if args.cache_model is not None and not args.check_caches:
        parser.error("--cache-model requires --check-caches")
    if not args.export_toml and any((args.run_dir, args.kernel_cache_source, args.core_cache_source, args.check_caches)):
        parser.error("cache and run directory checks require --export-toml")
    if args.argv is None and args.metadata is None and args.prepack_report is None:
        parser.error("supply at least one of --argv, --metadata or --prepack-report")
    try:
        argv_payload, argv_record = _read_input(args.argv) if args.argv is not None else (None, None)
        metadata, metadata_record = _read_input(args.metadata) if args.metadata is not None else (None, None)
        inspection, inspect_record = _read_input(args.inspect) if args.inspect is not None else (None, None)
        seed, seed_record = _read_input(args.seed) if args.seed is not None else (None, None)
        names, names_record = _read_input(args.env_names) if args.env_names else (None, None)
        graphs, graphs_record = _read_input(args.graphs) if args.graphs else (None, None)
        receipt, receipt_record = _read_input(args.predispatch_receipt) if args.predispatch_receipt else (None, None)
        prepack, prepack_record = _read_input(args.prepack_report) if args.prepack_report else (None, None)
        report = build_report(
            file_options=args if args.selector or args.forwards or args.export_toml else None,
            graphs=graphs,
            require_mask=args.require_packed_tool_mask,
            check_tuning=args.check_tuning,
            vocabulary=args.mask_vocabulary,
            sa_depth=args.sa_extension_depth,
            predispatch=receipt,
            env_names=names,
            allow_env=args.allow_env,
            require_provenance=args.require_provenance,
            inspection=inspection,
            seed=seed,
            argv_payload=argv_payload,
            metadata=metadata,
            num_layers=args.num_layers,
            require_csf_capacities=args.csf,
            prepack_report=prepack,
            expected_graphs=args.expected_graphs,
        )
        report["inputs"] = {"argv": argv_record, "metadata": metadata_record}
        if args.inspect is not None:
            report["inputs"]["inspect"] = inspect_record
        if args.seed is not None:
            report["inputs"]["seed"] = seed_record
        if args.env_names:
            report["inputs"]["env_names"] = names_record
        if args.graphs:
            report["inputs"]["graphs"] = graphs_record
        if args.predispatch_receipt:
            report["inputs"]["predispatch_receipt"] = receipt_record
        if args.prepack_report:
            report["inputs"]["prepack_report"] = prepack_record
        rendered = render_report(report)
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(rendered)
    except (OSError, ValueError, EOFError, zlib.error) as exc:
        print(f"deepseek41-pre-export-suite: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(rendered)
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())

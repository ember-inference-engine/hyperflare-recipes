#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Run a deterministic DeepSeek V4.1 export-to-Ember seam smoke.

The offline fixture is a two-layer DeepSeek V4.1 stub manifest in a clean
temporary directory with no sibling ``config.json`` in any directory Ember
searches beside a package. The manifest is audited by the existing lossless
export, elastic shadow manifest, and pre-pack manifest-gate audits, and by the
seam contract that maps active DP-EP options to required non-null preparation
parameters.

When a real exported package and an ``ember`` executable are supplied, the
smoke runs ``ember inspect --json``, attests the served graph catalog and
packed tool mask on CPU against the graph catalog contract, and then runs
``ember serve --ep-shadow auto`` against that package. Without those external
inputs the command runs only the deterministic offline seam checks and records
the external stages as skipped.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import http.client
import importlib.util
import json
import math
import os
import re
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
SHADOW_LAYER_COUNT = 40
MAX_COMMAND_OUTPUT_BYTES = 64 << 20
DEFAULT_MODEL_ID = "deepseek-v4.1-flash"
DEFAULT_NUM_LAYERS = 2
DEEPSEEK41_VOCABULARY = 129280
DEFAULT_TOTAL_EXPERTS = 384
DEFAULT_TOPK = 6
DEFAULT_MAX_LOCAL_TOKENS = 1024
MAX_SEAM_JSON_BYTES = 128 << 20
MAX_HTTP_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_TYPED_VALUE_DEPTH = 64
CP_FIELDS = ("dp_ep_cp_group_sizes", "ep_cp_prefill_max_tokens", "dp_ep_cp_zigzag")
SHARDED_FIELDS = ("dp_ep_cp_sharded_kv_decode", "dp_ep_cp_sharded_kv_group_size", "dp_ep_cp_sharded_kv_capacities")
TOPOLOGY_FIELDS = (*CP_FIELDS, *SHARDED_FIELDS, "dp_ep_cp_prefill", "dp_ep_narrow_max_fleet_concurrency")
RUNTIME_SCALAR_FIELDS = (
    "ep_hetero_recv_tokens",
    "ep_tbo_hetero_recv_tokens",
    "ep_prefill_tbo_min_tokens",
    "ep_coexec_prefill_max_tokens",
    "ep_streaming_bar1",
)
RUNTIME_SCALAR_DEFAULTS = {
    "ep_hetero_recv_tokens": 0,
    "ep_tbo_hetero_recv_tokens": 0,
    "ep_prefill_tbo_min_tokens": 0,
    "ep_coexec_prefill_max_tokens": 0,
    "ep_streaming_bar1": False,
}
SHADOW_METADATA_KEYS = (
    "ep_shadow_selection",
    "ep_shadow_profile_sha256",
    "ep_shadow_layer_experts",
    "ep_shadow_layer_experts_preset",
    "ep_shadow_csf_w13_record_capacity",
    "ep_shadow_csf_w2_record_capacity",
    "ep_shadow_csf_quantization",
)


def _load_module(name: str, path: Path, *, package_dir: Path | None = None):
    spec = importlib.util.spec_from_file_location(
        name,
        path,
        submodule_search_locations=[str(package_dir)] if package_dir is not None else None,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_lossless_audit():
    path = REPO_ROOT / "scripts/deepseek41_lossless_preflight.py"
    return _load_module("_deepseek41_lossless_preflight_seam_smoke", path)


def _load_shadow_audit():
    path = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/shadow_manifest_audit.py"
    return _load_module(
        "_deepseek41_shadow_manifest_audit_seam_smoke",
        path,
        package_dir=path.parent,
    )


def _load_graph_catalog():
    path = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/graph_catalog.py"
    return _load_module("_deepseek41_graph_catalog_seam_smoke", path)


def _load_package_gate():
    path = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/export_package_gate.py"
    return _load_module(
        "_deepseek41_export_package_gate_seam_smoke",
        path,
        package_dir=path.parent,
    )


def _load_manifest_gate():
    path = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/manifest_gate.py"
    return _load_module(
        "_deepseek41_manifest_gate_seam_smoke",
        path,
        package_dir=path.parent,
    )


def _typed_value(raw, depth=0):
    if depth > MAX_TYPED_VALUE_DEPTH:
        raise ValueError(f"typed preparation value nesting exceeds {MAX_TYPED_VALUE_DEPTH}")
    if isinstance(raw, dict) and len(raw) == 1:
        kind, value = next(iter(raw.items()))
        if kind == "bool_value" and type(value) is bool:
            return value
        if kind == "string_value" and isinstance(value, str):
            return value
        if kind == "uint_value" and type(value) is int and value >= 0:
            return value
        if kind == "int_value" and type(value) is int:
            return value
        if kind == "list_value" and isinstance(value, dict) and value.keys() == {"values"} and isinstance(value["values"], list):
            return [_typed_value(item, depth + 1) for item in value["values"]]
    raise ValueError("invalid typed preparation value")


def _parameters_by_name(manifest, policy_fields) -> tuple[dict[str, object], list[str]]:
    issues: list[str] = []
    if not isinstance(manifest, dict):
        return {}, ["manifest must be a JSON object"]
    entries = manifest.get("parameters")
    if not isinstance(entries, list):
        return {}, ["manifest.parameters must be a list of preparation entries"]
    values: dict[str, object] = {}
    typed = "recipe" in manifest
    field = "key" if typed else "name"
    relevant = policy_fields.union(SHADOW_METADATA_KEYS, TOPOLOGY_FIELDS, RUNTIME_SCALAR_FIELDS, {
        "dp_ep", "packed_grammar_mask", "sa_extension_depth", "ep_expert_layout",
        "ep_max_local_tokens", "expert_scale_compression", "ep_shadow_experts",
    })
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not isinstance(entry.get(field), str) or "value" not in entry:
            issues.append(f"manifest.parameters[{index}] must have {field} and value")
            continue
        name = entry[field].removeprefix("speculation.")
        if name not in relevant:
            continue
        if name in values:
            issues.append(f"duplicate manifest parameter {name}")
            continue
        if typed:
            scope = entry.get("scope")
            if isinstance(scope, str):
                scope = scope.lower().removeprefix("preparation_parameter_scope_")
            if name.startswith("ep_shadow_") or name in ("ep_expert_layout", "expert_scale_compression"):
                expected = ("target_weight", 3)
            elif name in TOPOLOGY_FIELDS or name in RUNTIME_SCALAR_FIELDS or name in (
                "dp_ep", "ep_max_local_tokens", "dp_ep_verify_tbo"
            ):
                expected = ("deployment", 1)
            else:
                expected = ("combine", 2)
            if type(scope) not in (str, int) or scope not in expected:
                issues.append(f"{name}: expected {expected[0]} scope")
            try:
                values[name] = _typed_value(entry["value"])
            except ValueError as exc:
                issues.append(f"{name}: {exc}")
            except RecursionError:
                issues.append(f"{name}: typed preparation value nesting is too deep")
        else:
            values[name] = entry["value"]
    if typed:
        # The recipe omits the cap when no shadow tables are active.
        values.setdefault("ep_shadow_experts", 0)
    return values, issues


def build_stub_manifest(
    *,
    num_layers: int = DEFAULT_NUM_LAYERS,
    shadow_experts: int = 0,
    total_experts: int = DEFAULT_TOTAL_EXPERTS,
    topk: int = DEFAULT_TOPK,
    max_local_tokens: int = DEFAULT_MAX_LOCAL_TOKENS,
) -> dict:
    """Build a deterministic DeepSeek V4.1 stub export manifest projection."""
    if type(num_layers) is not int or num_layers <= 0:
        raise ValueError(f"num_layers must be a positive integer, got {num_layers!r}")
    if type(shadow_experts) is not int or not 0 <= shadow_experts <= 64:
        raise ValueError(f"shadow_experts must be an integer in [0, 64], got {shadow_experts!r}")
    if type(total_experts) is not int or total_experts <= 0:
        raise ValueError(f"total_experts must be a positive integer, got {total_experts!r}")
    if type(topk) is not int or not 1 <= topk <= total_experts:
        raise ValueError(f"topk must be in [1, total_experts], got {topk!r}")
    if type(max_local_tokens) is not int or max_local_tokens <= 0:
        raise ValueError(f"max_local_tokens must be positive, got {max_local_tokens!r}")
    parameters = [
        {"name": "dp_ep", "scope": "deployment", "value": True},
        {"name": "ep_dispatch_codec", "scope": "combine", "value": "mxfp8"},
        {"name": "ep_combine_codec", "scope": "combine", "value": "bf16"},
        {"name": "ep_expert_layout", "scope": "target_weight", "value": "interleaved"},
        {"name": "ep_max_local_tokens", "scope": "deployment", "value": max_local_tokens},
        {"name": "expert_scale_compression", "scope": "target_weight", "value": "csf"},
        {"name": "ep_shadow_experts", "scope": "target_weight", "value": shadow_experts},
    ]
    reproduction_args = [
        "--dp-ep",
        "--ep-dispatch-codec=mxfp8",
        "--ep-combine-codec=bf16",
        "--ep-expert-layout=interleaved",
        "--expert-scale-compression=csf",
    ]
    if shadow_experts > 0:
        parameters.extend([
            {"name": "ep_shadow_selection", "scope": "target_weight", "value": "router_correction_bias"},
            {
                "name": "ep_shadow_csf_w13_record_capacity",
                "scope": "target_weight",
                "value": [64] * num_layers,
            },
            {
                "name": "ep_shadow_csf_w2_record_capacity",
                "scope": "target_weight",
                "value": [32] * num_layers,
            },
            {"name": "ep_shadow_csf_quantization", "scope": "target_weight", "value": "mxfp4"},
        ])
        reproduction_args.append(f"--ep-shadow-experts={shadow_experts}")
    return {
        "schema_version": 1,
        "kind": "deepseek41_stub_export_manifest",
        "model": {
            "recipe": "deepseek-v4.1-flash",
            "num_hidden_layers": num_layers,
            "num_routed_experts": total_experts,
            "num_experts_per_tok": topk,
        },
        "parameters": parameters,
        "reproduction_args": reproduction_args,
    }


def audit_seam_manifest(
    manifest: object,
    *,
    num_layers: int = DEFAULT_NUM_LAYERS,
    shadow_experts: int = 0,
) -> dict:
    """Audit one stub or exported manifest against the cross-repo seam contract."""
    issues: list[str] = []
    policy = _load_lossless_audit()
    values, parameter_issues = _parameters_by_name(manifest, policy.FIELDS)
    issues.extend(parameter_issues)
    typed = isinstance(manifest, dict) and "recipe" in manifest
    if typed:
        if manifest["recipe"] != "deepseek41" or num_layers != SHADOW_LAYER_COUNT:
            issues.append("typed preparation requires the full deepseek41 recipe")
    if not typed or "model" in manifest:
        model = manifest.get("model") if isinstance(manifest, dict) else None
        if not isinstance(model, dict):
            issues.append("manifest.model must be an object with DSV4.1 stub geometry")
            model = {}
        if not isinstance(model.get("recipe"), str) or not model.get("recipe"):
            issues.append("manifest.model.recipe must be a nonempty string")
        for key in ("num_hidden_layers", "num_routed_experts", "num_experts_per_tok"):
            value = model.get(key)
            if type(value) is not int or value <= 0:
                issues.append(f"manifest.model.{key} must be a positive integer")
        if model.get("num_hidden_layers") != num_layers:
            issues.append("manifest.model.num_hidden_layers does not match --num-layers")
        if type(model.get("num_routed_experts")) is int and type(model.get("num_experts_per_tok")) is int:
            if model["num_experts_per_tok"] > model["num_routed_experts"]:
                issues.append("manifest.model.num_experts_per_tok exceeds num_routed_experts")
        if shadow_experts and (model.get("num_routed_experts") != DEFAULT_TOTAL_EXPERTS or model.get("num_experts_per_tok") != DEFAULT_TOPK):
            issues.append("config-free active shadow requires 384 experts and top-k 6")

    required = ("dp_ep", "ep_dispatch_codec", "ep_combine_codec", "ep_expert_layout",
                "ep_max_local_tokens", "expert_scale_compression", "ep_shadow_experts")
    for name in required:
        if name not in values or values[name] is None:
            issues.append(f"missing non-null manifest parameter {name}")
    for name in RUNTIME_SCALAR_FIELDS:
        if name not in values:
            continue
        value = values[name]
        if name == "ep_streaming_bar1":
            if type(value) is not bool:
                issues.append(f"{name} must be a boolean, got {value!r}")
        else:
            low = 0 if name == "ep_hetero_recv_tokens" else 1
            if type(value) is not int or not low <= value <= 32768:
                issues.append(f"{name} must be an integer in [{low}, 32768], got {value!r}")
    if values.get("dp_ep") is not True:
        issues.append("manifest parameter dp_ep must be true")
    if values.get("ep_dispatch_codec") not in ("bf16", "mxfp8"):
        issues.append(f"ep_dispatch_codec must be bf16 or mxfp8, got {values.get('ep_dispatch_codec')!r}")
    if values.get("ep_combine_codec") not in ("bf16", "mxfp8"):
        issues.append(f"ep_combine_codec must be bf16 or mxfp8, got {values.get('ep_combine_codec')!r}")
    if values.get("ep_combine_codec") not in (None, "bf16"):
        issues.append("lossless seam requires ep_combine_codec=bf16")
    if values.get("ep_expert_layout") not in ("interleaved", "contiguous"):
        issues.append(f"ep_expert_layout must be interleaved or contiguous, got {values.get('ep_expert_layout')!r}")
    max_local = values.get("ep_max_local_tokens")
    if type(max_local) is not int or max_local <= 0:
        issues.append(f"ep_max_local_tokens must be a positive integer, got {max_local!r}")
    compression = values.get("expert_scale_compression")
    if compression not in ("csf", "native", "none", None):
        issues.append(f"unknown expert_scale_compression {compression!r}")
    raw_shadow = values.get("ep_shadow_experts")
    if type(raw_shadow) is not int or raw_shadow < 0:
        issues.append(f"ep_shadow_experts must be a non-negative integer, got {raw_shadow!r}")
    elif raw_shadow != shadow_experts:
        issues.append(f"ep_shadow_experts ({raw_shadow}) does not match requested {shadow_experts}")
    extension = values.get("sa_extension_depth", 0)
    if type(extension) is not int or extension < 0:
        issues.append(f"sa_extension_depth must be a non-negative integer, got {extension!r}")
    if shadow_experts > 0:
        if values.get("ep_shadow_selection") is None:
            issues.append("missing non-null shadow parameter ep_shadow_selection")
        if compression == "csf" and values.get("ep_shadow_csf_quantization") is None:
            issues.append("missing non-null shadow parameter ep_shadow_csf_quantization")
        if num_layers != SHADOW_LAYER_COUNT:
            issues.append(
                f"active shadow contract fixes layer vectors at {SHADOW_LAYER_COUNT} layers; "
                f"a {num_layers}-layer stub must not export active shadow metadata"
            )
    elif any(name in values for name in SHADOW_METADATA_KEYS):
        issues.append("stale shadow metadata is present while ep_shadow_experts is disabled")

    lossless_issues: list[str]
    try:
        normalized = {**manifest, "parameters": values} if isinstance(manifest, dict) else {}
        lossless_issues = list(policy.audit(normalized))
    except (OSError, ValueError) as error:
        lossless_issues = [f"lossless preflight rejected manifest: {error}"]
    issues.extend(f"lossless preflight: {item}" for item in lossless_issues)

    shadow_issues: list[str] = []
    shadow_report = None
    try:
        shadow_report = _load_shadow_audit().audit_shadow_manifest(
            normalized, num_layers=num_layers
        )
        shadow_issues = [f"shadow audit: {item}" for item in shadow_report.issues]
        issues.extend(shadow_issues)
    except (OSError, ValueError) as error:
        shadow_issues = [f"shadow audit rejected manifest: {error}"]
        issues.extend(shadow_issues)

    gate_issues: list[str] = []
    gate_report = None
    if isinstance(manifest, dict):
        try:
            gate_report = _load_manifest_gate().audit_export_manifest(
                manifest, num_layers=num_layers
            )
            gate_issues = [f"manifest gate: {item}" for item in gate_report.issues]
        except (OSError, ValueError, RecursionError) as error:
            gate_issues = [f"manifest gate rejected manifest: {error}"]
    else:
        gate_issues = ["manifest gate: expected a JSON object"]
    issues.extend(gate_issues)

    return {
        "ok": not issues,
        "issues": issues,
        "parameters": values,
        "lossless_preflight": {"ok": not lossless_issues, "issues": lossless_issues},
        "shadow_manifest_audit": {
            "ok": not shadow_issues,
            "issues": shadow_issues,
            "report": None if shadow_report is None else shadow_report.as_dict(),
        },
        "manifest_gate": {
            "ok": not gate_issues,
            "issues": gate_issues,
            "report": None if gate_report is None else gate_report.as_dict(),
        },
    }


def _package_container_path(package: Path) -> Path | None:
    if package.is_file():
        return package
    if package.is_dir():
        primary = package / "model.safetensors"
        if os.path.lexists(primary):
            return primary
        return None
    return package if os.path.lexists(package) else None


def _check_package_container(package: Path) -> dict:
    """Audit a real package container on CPU before the live Ember stages."""
    target = _package_container_path(package)
    if target is None:
        return {
            "ok": True,
            "skipped": True,
            "reason": "no primary model.safetensors file at package path",
            "issues": [],
        }
    try:
        info = os.stat(target)
    except OSError as exc:
        return {
            "ok": False,
            "path": str(target),
            "issues": [f"package container: {exc}"],
            "seal": None,
        }
    if not stat.S_ISREG(info.st_mode):
        return {
            "ok": False,
            "path": str(target),
            "issues": [f"package container: {target}: expected a regular file"],
            "seal": None,
        }
    try:
        result = _load_package_gate().audit_export_package(target, check_companions=True)
    except (OSError, ValueError) as exc:
        return {
            "ok": False,
            "path": str(target),
            "issues": [f"package container: {exc}"],
            "seal": None,
        }
    return {
        "ok": result.ok,
        "path": str(target),
        "issues": [f"package container: {issue}" for issue in result.issues],
        "seal": result.seal,
    }


def _sibling_config_candidates(package: Path) -> list[Path]:
    candidates: list[Path] = []
    if package.is_dir():
        candidates.append(package / "config.json")
    parent = package.parent
    candidates.append(parent / "config.json")
    if parent.parent != parent:
        candidates.append(parent.parent / "config.json")
    unique: list[Path] = []
    for candidate in candidates:
        if candidate not in unique:
            unique.append(candidate)
    return unique


def _path_entry_present(path: Path) -> bool:
    """Return whether a directory entry exists without following symlinks."""
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def _check_no_sibling_config(package: Path) -> dict:
    candidates = _sibling_config_candidates(package)
    present = [str(path) for path in candidates if _path_entry_present(path)]
    return {
        "ok": not present,
        "candidates": [str(path) for path in candidates],
        "present": present,
        "issues": [f"sibling config.json exists beside package and would be read by Ember: {path}"
                   for path in present],
    }


def _write_fixture(
    workdir: Path,
    *,
    num_layers: int,
    shadow_experts: int,
    total_experts: int,
    topk: int,
) -> tuple[Path, Path, dict]:
    bundle = workdir / "bundle"
    bundle.mkdir(parents=True, exist_ok=False)
    manifest = build_stub_manifest(
        num_layers=num_layers,
        shadow_experts=shadow_experts,
        total_experts=total_experts,
        topk=topk,
    )
    manifest_path = bundle / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return bundle, manifest_path, manifest


def _remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("seam deadline expired")
    return seconds


@contextmanager
def _process(command, stage, deadline):
    """Own the entire process group, including workers left behind by the leader."""
    started = time.monotonic()
    _remaining(deadline)
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        child = subprocess.Popen(command, stdout=out, stderr=err, start_new_session=True)
        try:
            yield child, out
        finally:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                # Ember allows ten seconds for shutdown. Leave time for the parent to reap workers.
                child.wait(timeout=max(0, min(12, deadline - time.monotonic())))
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
            try:
                os.killpg(child.pid, signal.SIGKILL)
                stage["forced_kill"] = True
            except ProcessLookupError:
                pass
            stage["returncode"] = child.wait()
            stage["seconds"] = time.monotonic() - started
            if child.returncode:
                err.seek(max(0, err.tell() - 2048))
                stage["stderr_tail"] = err.read().decode(errors="replace")


def _command(command, stages, name, deadline):
    stage = stages[name] = {"ok": False}
    with _process(command, stage, deadline) as (child, out):
        try:
            code = child.wait(timeout=_remaining(deadline))
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"{name} exceeded the shared deadline") from exc
        if code:
            raise ValueError(f"{name} exited with status {code}")
        size = os.fstat(out.fileno()).st_size
        if size > MAX_COMMAND_OUTPUT_BYTES:
            stage["output_bytes"] = size
            raise ValueError(f"{name} output exceeds {MAX_COMMAND_OUTPUT_BYTES} bytes")
        out.seek(0)
        output = out.read().decode()
    if stage.get("forced_kill"):
        raise ValueError(f"{name} left workers running")
    stage["output_bytes"] = size
    stage["ok"] = True
    return output


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"expected {label} object")
    return value


def _read_json(raw):
    def unique(pairs):
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f"duplicate JSON field {key}")
            fields[key] = value
        return fields

    def finite(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number")
        return value

    try:
        return json.loads(raw, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)
    except RecursionError as exc:
        raise ValueError("JSON nested too deeply") from exc


def _stat_identity(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _read_json_text(path):
    """Read one bounded regular JSON input and reject symlinks or path replacement."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"{path}: failed to open JSON input: {exc}") from exc
    try:
        try:
            before = os.fstat(fd)
        except OSError as exc:
            raise ValueError(f"{path}: failed to stat JSON input: {exc}") from exc
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{path}: JSON input is not a regular file")
        if before.st_size > MAX_SEAM_JSON_BYTES:
            raise ValueError(f"{path}: JSON exceeds 128 MiB")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            raw = stream.read(before.st_size + 1)
            after = os.fstat(stream.fileno())
    except OSError as exc:
        raise ValueError(f"{path}: failed to read JSON input: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) != before.st_size:
        raise ValueError(f"{path}: JSON size changed while reading")
    if _stat_identity(after) != _stat_identity(before):
        raise ValueError(f"{path}: JSON changed while reading")
    try:
        current = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{path}: failed to re-stat JSON input: {exc}") from exc
    if not stat.S_ISREG(current.st_mode) or _stat_identity(current) != _stat_identity(before):
        raise ValueError(f"{path}: JSON path changed while reading")
    return raw.decode("utf-8")


def _read_json_file(path):
    return _read_json(_read_json_text(path))


def _publisher(raw):
    """Validate the public fields before Ember selects entry zero and casts to u8."""
    profile = _read_json(raw)
    if isinstance(profile, list):
        if len(profile) != 1:
            raise ValueError("expected one publisher profile")
        profile = profile[0]
    entry = _object(profile, "publisher")
    key = entry.get("public_key")
    if (not isinstance(key, list) or len(key) != 32 or not any(key)
            or any(type(value) is not int or not 0 <= value <= 255 for value in key)):
        raise ValueError("expected a nonzero publisher public_key of 32 bytes")
    namespace = entry.get("namespace")
    if (not isinstance(namespace, str) or not namespace or namespace != namespace.strip()
            or not namespace.isprintable()):
        raise ValueError("expected an explicit printable publisher namespace")
    identity = {"namespace": namespace, "key_fingerprint": hashlib.sha256(bytes(key)).hexdigest()}
    return {"namespace": namespace, "public_key": key}, identity


def _same_json(left, right):
    pending = [(left, right)]
    seen = set()
    while pending:
        a, b = pending.pop()
        if type(a) is not type(b):
            return False
        if isinstance(a, dict):
            if a.keys() != b.keys():
                return False
            marker = (id(a), id(b))
            if marker in seen:
                continue
            seen.add(marker)
            pending.extend((value, b[key]) for key, value in a.items())
        elif isinstance(a, list):
            if len(a) != len(b):
                return False
            marker = (id(a), id(b))
            if marker in seen:
                continue
            seen.add(marker)
            pending.extend(zip(a, b))
        elif a != b:
            return False
    return True


def _inspect(doc, shadow_experts, expected, model_id=DEFAULT_MODEL_ID):
    doc = _object(doc, "inspect")
    content = doc.get("content_id")
    if (not isinstance(content, str) or re.fullmatch(r"[0-9a-f]{64}", content) is None
            or doc.get("content_verified") is not True or doc.get("content_recomputed_id") != content):
        raise ValueError("inspect did not verify the declared content ID")
    model = _object(doc.get("execution"), "execution").get("model_id")
    if not isinstance(model, str) or not model.strip() or model != model_id:
        raise ValueError(f"execution.model_id does not match expected model {model_id!r}")
    row = _object(doc.get("parallelism"), "parallelism")
    if row.get("ep_ping_pong", False) is not False:
        raise ValueError("inspect disagrees with manifest: ep_ping_pong")
    world = row.get("dp_world_size")
    if (row.get("attention_parallel") != "dp" or row.get("expert_parallel") != "ep"
            or type(world) is not int or world not in (2, 4, 8) or row.get("ep_world_size") != world):
        raise ValueError("inspect requires matching DP and EP worlds")
    budget = row.get("ep_max_local_tokens")
    if type(budget) is not int or not 1 <= budget <= 32768 or row.get("ep_expert_layout") not in ("interleaved", "contiguous"):
        raise ValueError("missing DP-EP layout or token capacity")
    if "ep_dispatch_codec" not in row or "ep_combine_codec" not in row or _load_lossless_audit().audit(row):
        raise ValueError("invalid lossless DP-EP codec contract")
    cp = _object(row.get("cp_prefill", {}), "cp_prefill")
    narrow = _object(row.get("narrow_mode", {}), "narrow_mode")
    if "narrow_mode" in row or "dp_ep_narrow_lanes" in row:
        lanes = narrow.get("max_lanes")
        if (type(lanes) is not int or not 1 <= lanes <= 64 or lanes != row.get("dp_ep_narrow_lanes")
                or narrow.get("attention_parallel") != "tp" or narrow.get("expert_parallel") != "ep"):
            raise ValueError("invalid narrow_mode topology")
    if "cp_prefill" in row and not all(key in cp for key in CP_FIELDS):
        raise ValueError("incomplete cp_prefill topology")
    topology = {**cp, "dp_ep_cp_prefill": "cp_prefill" in row,
                "dp_ep_narrow_max_fleet_concurrency": narrow.get("max_lanes", 0)}
    default_topology = {
        "dp_ep_cp_prefill": False,
        "dp_ep_cp_sharded_kv_decode": False,
        "dp_ep_narrow_max_fleet_concurrency": 0,
    }
    for key in TOPOLOGY_FIELDS:
        source = row if key in SHARDED_FIELDS else topology
        default = default_topology.get(key)
        expected_value = expected[key] if key in expected else default
        if not _same_json(source.get(key, default), expected_value):
            raise ValueError(f"inspect disagrees with manifest: {key}")
    if row.get("ep_shadow_experts", 0) != shadow_experts:
        raise ValueError("inspect shadow cap differs from request")
    shadow = _object(row.get("ep_shadow", {}), "ep_shadow")
    if shadow.get("ep_shadow_experts", 0) != shadow_experts:
        raise ValueError("inspect nested shadow cap differs from request")
    # Audit the shadow declaration even when the cap is zero: stale shadow or
    # CSF fields beside a disabled cap must fail before the package is served.
    shadow_payload = {"ep_shadow_experts": shadow_experts, "ep_shadow": shadow}
    for key in (*SHADOW_METADATA_KEYS, "expert_scale_compression"):
        if key in row:
            shadow_payload[key] = row[key]
    # Ember reports capacities, not scale mode. Missing capacities alone
    # cannot distinguish a native package from an incomplete CSF export.
    require_csf = (
        expected.get("expert_scale_compression", "csf") == "csf"
        if shadow_experts else None
    )
    audit = _load_shadow_audit().audit_shadow_manifest(
        shadow_payload, num_layers=SHADOW_LAYER_COUNT,
        require_csf_capacities=require_csf,
    )
    if not audit.ok:
        raise ValueError("; ".join(audit.issues))
    for key in ("ep_dispatch_codec", "ep_combine_codec", "ep_expert_layout", "ep_max_local_tokens",
                "ep_shadow_selection", "ep_shadow_profile_sha256", "ep_shadow_layer_experts",
                "ep_shadow_csf_w13_record_capacity", "ep_shadow_csf_w2_record_capacity"):
        actual = (shadow if key.startswith("ep_shadow_") else row).get(key)
        if key in expected:
            if not _same_json(actual, expected[key]):
                raise ValueError(f"inspect disagrees with manifest: {key}")
        elif key.startswith("ep_shadow_") and (actual is not None or key in row):
            raise ValueError(f"inspect disagrees with manifest: {key}")
    for key, default in RUNTIME_SCALAR_DEFAULTS.items():
        if not _same_json(row.get(key, default), expected.get(key, default)):
            raise ValueError(f"inspect disagrees with manifest: {key}")
    return model, row


def _response(path, status, body):
    if status == 200:
        return _object(_read_json(body), path)
    if path == "/health" and status == 503:
        health = _object(_read_json(body), path)
        if health.get("status") == "starting":
            return None
        raise ValueError(f"{path}: HTTP 503: {health.get('status')}")
    raise ValueError(f"{path}: HTTP {status}")


def _get(port, path, deadline):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=_remaining(deadline))
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        body = response.read(MAX_HTTP_RESPONSE_BYTES + 1)
        if len(body) > MAX_HTTP_RESPONSE_BYTES:
            raise ValueError(f"{path}: response exceeds {MAX_HTTP_RESPONSE_BYTES} bytes")
        return _response(path, response.status, body)
    finally:
        connection.close()


def _boot_complete(health):
    if health.get("status") != "ok" or health.get("state") != "serving":
        raise ValueError("Ember is not serving")
    if _object(health.get("self_test"), "self_test").get("state") not in ("ok", "off", "skipped"):
        raise ValueError("Ember self-test did not complete")
    warm = _object(health.get("engram_warm"), "engram_warm").get("state")
    if warm not in ("off", "warming", "done"):
        raise ValueError(f"Engram warm state: {warm!r}")
    graphs = health.get("graphs_ready")
    if graphs is not True and not (graphs is False and health.get("graphs_lazy_reason") == "deferred"):
        raise ValueError(f"graphs not seeded: {health.get('graphs_lazy_reason')!r}")
    return graphs and warm != "warming"


def _ready(health, models, model, row):
    if not _boot_complete(health):
        raise ValueError("Ember is still warming")
    live = _object(health.get("parallelism"), "health.parallelism")
    # inspect.rs::parallelism_row adds display fields to ParallelismContract.
    # world_proxy/dp_ep.rs emits only the contract itself.
    display = ("ep_hetero_recv_tokens_max", "max_concurrency_per_rank",
               "fleet_max_concurrency", "concurrency_summary")
    for key, value in row.items():
        if key not in display and (key not in live or not _same_json(value, live[key])):
            raise ValueError(f"health disagrees with inspect: {key}")
    for key in live:
        if key not in row or key in display:
            raise ValueError(f"unexpected health parallelism field: {key}")
    data = models.get("data")
    if not isinstance(data, list) or not data or _object(data[0], "model").get("id") != model:
        raise ValueError("served model differs from inspection")


def _serve(command, stage, model, row, deadline):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command.extend(["--bind", "127.0.0.1", "--port", str(port)])
    with _process(command, stage, deadline) as (child, _):
        while True:
            if child.poll() is not None:
                raise ValueError("Ember exited before readiness")
            try:
                health = _get(port, "/health", deadline)
            except ConnectionError:
                health = None
            if health is None or not _boot_complete(health):
                time.sleep(min(0.1, _remaining(deadline)))
                continue
            _ready(health, _get(port, "/v1/models", deadline), model, row)
            if child.poll() is not None:
                raise ValueError("Ember exited during readiness")
            break
    if stage.get("forced_kill") or stage["returncode"] != 0:
        raise ValueError("Ember did not shut down cleanly")
    stage["ok"] = True


def _audit_inspected_catalog(doc, expected, sa_extension_depth=None):
    """Attest the inspected served catalog and packed tool mask on CPU before boot."""
    if not isinstance(doc, dict):
        raise ValueError("inspect is missing the execution catalog")
    execution = _object(doc.get("execution"), "execution")
    if "packed_tool_mask" in execution:
        row = execution["packed_tool_mask"]
        if not isinstance(row, dict):
            raise ValueError("inspected packed_tool_mask must be an object")
        state = row.get("state")
    else:
        row = None
        state = "absent"
    if state == "absent":
        if row is not None and (
            row.get("layout_error") is not None or row.get("geometry_error") is not None
        ):
            raise ValueError("absent packed_tool_mask must not report layout or geometry errors")
        declared = False
    elif state == "declared":
        declared = True
    else:
        detail = row.get("layout_error") or row.get("geometry_error") or state
        raise ValueError(f"inspected packed tool mask state {state!r}: {detail}")
    if expected.get("packed_grammar_mask") is True and not declared:
        raise ValueError("manifest requests packed_grammar_mask but inspection reports no declared mask")
    manifest_depth = expected.get("sa_extension_depth", 0)
    if type(manifest_depth) is not int or manifest_depth < 0:
        raise ValueError(f"invalid manifest sa_extension_depth: {manifest_depth!r}")
    if sa_extension_depth is not None:
        if type(sa_extension_depth) is not int or sa_extension_depth < 0:
            raise ValueError(f"invalid sa_extension_depth: {sa_extension_depth!r}")
        if "sa_extension_depth" in expected and manifest_depth != sa_extension_depth:
            raise ValueError(
                f"sa_extension_depth disagrees: manifest {manifest_depth}, option {sa_extension_depth}"
            )
        depth = sa_extension_depth
    else:
        depth = manifest_depth
    report = _load_graph_catalog().audit_graphs(
        doc, None, require_mask=declared,
        vocabulary=DEEPSEEK41_VOCABULARY if declared else None,
        sa_depth=depth,
    )
    if report["status"] != "pass":
        raise ValueError("; ".join(report["issues"]))
    return report


def _path_identity(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _package_identity(package: Path):
    """Snapshot the resolved package path and, for a directory, its primary entry."""
    try:
        info = os.lstat(package)
    except OSError as exc:
        raise ValueError(f"package path is unavailable: {package}: {exc}") from exc
    if stat.S_ISREG(info.st_mode):
        return ((".", _path_identity(info)),)
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"package path must be a regular file or directory: {package}")
    entries = [(".", _path_identity(info))]
    primary = package / "model.safetensors"
    try:
        child = os.lstat(primary)
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise ValueError(f"package primary entry is unavailable: {primary}: {exc}") from exc
    else:
        if not stat.S_ISREG(child.st_mode):
            raise ValueError(f"package primary entry must be a regular file: {primary}")
        entries.append(("model.safetensors", _path_identity(child)))
    return tuple(entries)


def _check_package_identity(package: Path, expected, stage: str) -> None:
    try:
        current = _package_identity(package)
    except ValueError as exc:
        raise ValueError(f"package path changed {stage}: {exc}") from exc
    if current != expected:
        raise ValueError(f"package path changed {stage}: {package}")


def _run_ember(ember, package, profile, identity, gpus, stages, deadline, shadow_experts, expected, model_id,
               sa_extension_depth=None, package_identity=None):
    # Use the same public fields even if the original profile changes during export.
    if package_identity is None:
        package_identity = _package_identity(package)
    _check_package_identity(package, package_identity, "before Ember inspect")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json") as snapshot:
        json.dump(profile, snapshot)
        snapshot.flush()
        common = [str(package), "--publisher", snapshot.name]
        raw = _command([str(ember), "inspect", *common, "--json", "--require-content-id"], stages, "inspect", deadline)
        _check_package_identity(package, package_identity, "after Ember inspect")
        stages["inspect"]["ok"] = False
        doc = _object(_read_json(raw), "inspect")
        _check_publisher(doc, identity)
        model, row = _inspect(doc, shadow_experts, expected, model_id)
        catalog = _audit_inspected_catalog(doc, expected, sa_extension_depth)
        stages["inspect"].update(ok=True, model_id=model, content_id=doc["content_id"], parallelism=row,
                                 catalog_attestation=catalog)
        _check_package_identity(package, package_identity, "before Ember serve")
        stages["serve"] = {"ok": False}
        _serve([str(ember), "serve", *common, "--contract", "--gpus", gpus, "--ep-shadow", "auto",
                "--drain-timeout", "1"], stages["serve"], model, row, deadline)
        _check_package_identity(package, package_identity, "after Ember serve")


def _check_publisher(doc, identity):
    for key, value in identity.items():
        if doc.get(key) != value:
            raise ValueError(f"inspect publisher {key} differs from the supplied profile")


def run_seam_smoke(
    *, workdir=None, keep=False, num_layers=DEFAULT_NUM_LAYERS, shadow_experts=0,
    total_experts=DEFAULT_TOTAL_EXPERTS, topk=DEFAULT_TOPK, package=None, manifest=None,
    ember=None, ignition=None, checkpoint=None, publisher=None, gpus=None,
    config=None, extra_ignition_args=None, timeout=180.0, model_id=DEFAULT_MODEL_ID,
    sa_extension_depth=None,
) -> dict:
    """Audit offline metadata or follow a real export through Ember readiness."""
    if not 0 < timeout <= 180:
        raise ValueError("timeout must be in (0, 180]")
    if sa_extension_depth is not None and (
        type(sa_extension_depth) is not int or sa_extension_depth < 0
    ):
        raise ValueError("sa_extension_depth must be a non-negative integer")
    if (ignition is None) != (checkpoint is None):
        raise ValueError("--ignition and --checkpoint must be supplied together")
    if ignition and package:
        raise ValueError("choose either --package or --ignition")
    if (config or extra_ignition_args) and not ignition:
        raise ValueError("export options require --ignition")
    offline = package is None and ignition is None
    package_identity = None
    if package is not None:
        package = Path(package).resolve(strict=True)
    if manifest is not None:
        payload = _read_json_file(Path(manifest))
    if offline and any((manifest, ember, publisher, gpus)):
        raise ValueError("external stages require --package or --ignition")
    if not offline and (type(shadow_experts) is not int or not 0 <= shadow_experts <= 64):
        raise ValueError("invalid shadow cap")
    if (ignition or ember) and not (ember and publisher and gpus):
        raise ValueError("external commands require --ember, --publisher and --gpus")
    if config:
        config = Path(config).resolve(strict=True)
    if publisher:
        profile, identity = _publisher(_read_json_text(Path(publisher)))
    started = time.monotonic()
    deadline = started + timeout
    temporary = workdir is None and not keep
    root = Path(workdir).resolve() if workdir else Path(tempfile.mkdtemp(prefix="deepseek41-seam-"))
    root.mkdir(parents=True, exist_ok=True)
    stages, checks, issues = {}, {}, []
    report = {"schema_version": 1, "kind": "deepseek41_seam_smoke", "workdir": str(root),
              "mode": "offline-fixture" if offline else "external-package", "live_seam_ran": False,
              "checks": checks, "issues": issues, "fixture": None, "manifest": None}
    try:
        expected = {}
        if offline:
            package, manifest, payload = _write_fixture(
                root, num_layers=num_layers, shadow_experts=shadow_experts,
                total_experts=total_experts, topk=topk,
            )
            report["fixture"] = {"num_layers": num_layers, "shadow_experts": shadow_experts,
                                 "total_experts": total_experts, "topk": topk}
        elif ignition:
            common = ["--config", str(config)] if config else []
            command = [str(ignition), "export", str(checkpoint), "--gpus", gpus, "--dp-ep",
                       "--max-concurrency-per-rank", "1", "--autotune-effort", "off",
                       "--ep-shadow-experts", str(shadow_experts), *common, *(extra_ignition_args or [])]
            output = _command(command, stages, "export", deadline)
            entries = [line.removeprefix("Exported cache entry: ").strip()
                       for line in output.splitlines() if line.startswith("Exported cache entry: ")]
            if len(entries) != 1 or not entries[0] or not Path(entries[0]).is_dir():
                raise ValueError("export did not report one existing cache entry")
            bundle = root / "bundle"
            bundle.mkdir()
            package = bundle / "model.safetensors"
            _command([str(ignition), "convert", entries[0], *common, "--form", "packed",
                      "--output", str(package)], stages, "convert", deadline)
        if ignition:
            package = package.resolve(strict=True)
            package_identity = _package_identity(package)
        report["package"] = str(package)
        if not offline:
            container = checks["package_container"] = _check_package_container(package)
            issues.extend(container["issues"])
            if not container["issues"] and package_identity is None:
                package_identity = _package_identity(package)
        if package_identity is not None:
            _check_package_identity(package, package_identity, "before sibling audit")
        checks["sibling_config_absent"] = _check_no_sibling_config(package)
        issues.extend(checks["sibling_config_absent"]["issues"])
        if manifest:
            report["manifest"] = str(manifest)
            contract = checks["manifest_contract"] = audit_seam_manifest(
                payload, num_layers=num_layers if offline else SHADOW_LAYER_COUNT, shadow_experts=shadow_experts,
            )
            expected = contract["parameters"]
            issues.extend(contract["issues"])
        if not offline and not ember:
            stages["skipped"] = {"reason": "--ember executable not supplied"}
            issues.append("missing-prerequisite: --ember executable not supplied")
        elif not offline and not issues:
            checks["publisher"] = identity
            if package_identity is not None:
                _check_package_identity(package, package_identity, "before Ember stages")
            _run_ember(ember, package, profile, identity, gpus, stages, deadline, shadow_experts, expected, model_id,
                       sa_extension_depth=sa_extension_depth, package_identity=package_identity)
            if package_identity is not None:
                _check_package_identity(package, package_identity, "after Ember stages")
            _remaining(deadline)
            report["live_seam_ran"] = True
    except (OSError, ValueError, http.client.HTTPException) as exc:
        if offline:
            raise
        issues.append(str(exc))
    finally:
        if temporary:
            import shutil
            shutil.rmtree(root)
    report.update(ok=not issues, external=stages or None, seconds=time.monotonic() - started)
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=None,
                        help="Directory for the fixture or external stage run; defaults to a fresh temporary directory.")
    parser.add_argument("--keep", action="store_true", help="Keep a temporary work directory after the run.")
    parser.add_argument("--num-layers", type=int, default=DEFAULT_NUM_LAYERS,
                        help="Stub model layer count; active shadow requires 40.")
    parser.add_argument("--shadow-experts", type=int, default=0,
                        help="Per-layer shadow slot cap; 0 exports a config-free lossless stub.")
    parser.add_argument("--total-experts", type=int, default=DEFAULT_TOTAL_EXPERTS)
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    parser.add_argument("--package", type=Path, default=None,
                        help="Real exported package to inspect and serve instead of synthesizing a manifest fixture.")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="Manifest JSON to audit alongside an externally exported package.")
    parser.add_argument("--ember", type=Path, default=None, help="Ember executable for inspect/serve stages.")
    parser.add_argument("--ignition", type=Path, help="Ignition executable for export and packed conversion.")
    parser.add_argument("--checkpoint", help="Registered model alias or checkpoint reference.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Expected execution and served model ID.")
    parser.add_argument("--sa-extension-depth", type=int, default=None,
                        help="Expected split SA extension depth; defaults to the manifest value or zero.")
    parser.add_argument("--config", type=Path, help="Ignition configuration for both export and conversion.")
    parser.add_argument("--publisher", type=Path, help="Publisher profile for signed Ember package admission.")
    parser.add_argument("--gpus", help="Comma-separated GPU IDs for DP-EP export and serving.")
    parser.add_argument("--ignition-arg", action="append", default=[], dest="extra_ignition_args")
    parser.add_argument("--timeout", type=float, default=180.0, help="Total seconds, at most 180.")
    parser.add_argument("--json", action="store_true", help="Print the report as JSON (default).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        report = run_seam_smoke(
            workdir=args.workdir,
            keep=args.keep,
            num_layers=args.num_layers,
            shadow_experts=args.shadow_experts,
            total_experts=args.total_experts,
            topk=args.topk,
            package=args.package,
            manifest=args.manifest,
            ember=args.ember,
            ignition=args.ignition, checkpoint=args.checkpoint, config=args.config,
            publisher=args.publisher, gpus=args.gpus, extra_ignition_args=args.extra_ignition_args,
            timeout=args.timeout, model_id=args.model_id,
            sa_extension_depth=args.sa_extension_depth,
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"seam-smoke: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check DeepSeek V4.1 export precision and verify-TBO profile settings offline.

Run `python scripts/deepseek41_lossless_preflight.py export-argv.json` or pass
export metadata, qualification JSON or a group memory report (optionally gzip).
Grouped ranks must cover the declared world exactly. Standalone preparation
reports and the candidate in a combined qualification are both checked. Exit 0
means no guarded opt-in was found; exit 1 means a deviation or invalid input.
This checks settings, not numerical parity or general recipe validity. Inputs
are limited to 128 MiB on disk and after gzip decompression, and JSON must not
repeat keys or contain non-finite numbers.

Supply literal recipe flags, not a shell command. Omitted argv settings use
recipe defaults. Metadata can be sparse: only reported settings are evidence.
Typed ``PreparationManifest`` parameters with ``key`` and protobuf-JSON
``value`` wrappers are accepted alongside legacy ``name``/``value`` entries.
Each source and rank is checked independently so clean argv cannot override a
lossy report. MXFP8 dispatch matches routed W4A8_MX input precision; combine
and DMA must stay BF16. Verify TBO is a profile pin, not a precision change.
Recognized source containers are traversed to a bounded nesting depth; deeper
input fails closed as invalid rather than escaping as a RecursionError.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
import stat
import zlib
from pathlib import Path

MAX_INPUT_BYTES = 128 << 20

CODECS = {
    "ep_dispatch_codec": "mxfp8",
    "ep_combine_codec": "bf16",
    "prefill_ep_dispatch_codec": "auto",
    "prefill_ep_combine_codec": "auto",
    "prefill_dma_codec": "bf16",
}
SWITCHES = (
    "prefill_w4a4_mx",
    "prefill_w4a4_mx_p1_only",
    "dp_ep_verify_w4a4_mx",
    "dp_ep_verify_w4a4_mx_p1_only",
    "draft_w4a4_mx",
    "dp_ep_narrow_dma_mxfp8",
    "dp_ep_verify_tbo",
)
FIELDS = frozenset((*CODECS, *SWITCHES))
MAX_SOURCE_DEPTH = 64


def _argv(tokens: list[str]) -> dict:
    if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
        raise ValueError("argv must be a list of strings")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    options = []
    for name, default in CODECS.items():
        options.extend(parser.add_argument("--" + name.replace("_", "-"), default=default).option_strings)
    for name in SWITCHES:
        action = parser.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction, default=False)
        options.extend(action.option_strings)
    args, remaining = parser.parse_known_args(tokens)
    # A shortened spelling can parse in an older exporter but would otherwise
    # disappear from this exact-name audit. --dp-ep itself is a real mode flag.
    for token in remaining:
        flag = token.partition("=")[0]
        if flag.startswith("--") and flag not in ("--", "--dp-ep", "--no-dp-ep"):
            if any(option.startswith(flag) for option in options):
                raise ValueError(f"spell out the full policy option: {flag}")
    return vars(args)


MAX_PARAMETER_VALUE_DEPTH = 128


def _parameter_value(raw, path: str, depth: int = 0):
    if depth > MAX_PARAMETER_VALUE_DEPTH:
        raise ValueError(
            f"{path}: parameter value nesting exceeds {MAX_PARAMETER_VALUE_DEPTH} levels"
        )
    if not isinstance(raw, dict) or len(raw) != 1:
        return raw
    kind, inner = next(iter(raw.items()))
    kind = kind.replace("Value", "_value")
    if kind not in ("bool_value", "string_value", "uint_value", "int_value", "null_value", "list_value"):
        return raw
    if kind == "bool_value" and type(inner) is bool:
        return inner
    if kind == "string_value" and isinstance(inner, str):
        return inner
    if kind == "uint_value" and type(inner) is int and inner >= 0:
        return inner
    if kind == "int_value" and type(inner) is int:
        return inner
    if kind == "null_value" and inner is None:
        return None
    if (kind == "list_value" and isinstance(inner, dict) and inner.keys() == {"values"}
            and isinstance(inner["values"], list)):
        return [_parameter_value(item, path, depth + 1) for item in inner["values"]]
    raise ValueError(f"{path}: invalid typed parameter value for {kind!r}")


def _parameters(entries: list, path: str) -> dict:
    values = {}
    for entry in entries:
        if not isinstance(entry, dict) or "value" not in entry:
            raise ValueError(f"{path}: expected name/value objects")
        name = entry.get("name")
        key = entry.get("key")
        if name is not None and key is not None and name != key:
            raise ValueError(f"{path}: parameter name and key disagree")
        name = name if name is not None else key
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{path}: expected name/value objects")
        if name in FIELDS:
            if name in values:
                raise ValueError(f"{path}: duplicate {name}")
            values[name] = _parameter_value(entry["value"], f"{path}.{name}")
    return values


def _sources(data: dict, path: str, *, rank_report: bool = False, depth: int = 0):
    if depth > MAX_SOURCE_DEPTH:
        raise ValueError(f"{path}: JSON nested too deeply")
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected an object")
    # recipe.usage accepts either a group or an unwrapped preparation report.
    # Sparse parameter dictionaries need not carry a full channel contract.
    rank_report = rank_report or ("rank" in data and "world_size" in data)
    if rank_report and "dp_ep" in data and type(data["dp_ep"]) is not bool:
        raise ValueError(f"{path}.dp_ep: expected boolean")
    if rank_report and data.get("dp_ep") is True:
        for name in ("ep_dispatch_codec", "ep_combine_codec"):
            if name not in data:
                raise ValueError(f"{path}: missing {name}")
    if FIELDS.intersection(data):
        yield path, data
    elif rank_report:
        raise ValueError(f"{path}: missing policy fields")
    if "argv" in data:
        yield f"{path}.argv", _argv(data["argv"])
    model = data.get("model")
    if isinstance(model, dict) and "candidate" in model:
        yield from _sources(model["candidate"], f"{path}.model.candidate", depth=depth + 1)
    for key in ("preparation", "parallelism", "ep_shadow", "group", "memory_report", "tuning_payload", "parameters"):
        if key not in data:
            continue
        child = data[key]
        child_path = f"{path}.{key}"
        if key == "parameters" and isinstance(child, list):
            child = _parameters(child, child_path)
        yield from _sources(child, child_path, depth=depth + 1)
    if "ranks" in data:
        ranks = data["ranks"]
        if not isinstance(ranks, list) or not ranks:
            raise ValueError(f"{path}.ranks: expected nonempty rank reports")
        world = len(ranks)
        declared = data.get("world_size", world)
        if type(declared) is not int or declared != world:
            raise ValueError(f"{path}: {world} reports for world_size={declared!r}")
        ids = set()
        for index, rank in enumerate(ranks):
            rank_path = f"{path}.ranks[{index}]"
            yield from _sources(rank, rank_path, rank_report=True, depth=depth + 1)
            size = rank.get("world_size", world)
            if type(size) is not int or size != world:
                raise ValueError(f"{rank_path}: {world} reports for world_size={size!r}")
            if "rank" in rank:
                number = rank["rank"]
                if type(number) is not int or not 0 <= number < world or number in ids:
                    raise ValueError(f"{rank_path}: invalid or duplicate rank {number!r}")
                ids.add(number)
        if ids and len(ids) != world:
            raise ValueError(f"{path}: some rank IDs are missing")


def _issues(values: dict):
    # Prefill reuses the base slab. The only widening possible among otherwise
    # lossless combinations is BF16 dispatch over an MXFP8 allocation.
    if values.get("ep_dispatch_codec") == "mxfp8" and values.get("prefill_ep_dispatch_codec") == "bf16":
        yield "prefill_ep_dispatch_codec=bf16 exceeds the mxfp8 dispatch slab"
    for name in SWITCHES:
        value = values.get(name, False)
        if type(value) is not bool:
            yield f"{name}: expected boolean"
        elif value:
            reason = "profile deviation" if name == "dp_ep_verify_tbo" else "lossy opt-in"
            yield f"{name}: {reason}"
    for name in CODECS:
        if name not in values:
            continue
        value = values[name]
        # Non-EP bootstrap rank reports emit nulls for all four EP codecs.
        if value is None and values.get("dp_ep") is False and "ep_" in name:
            continue
        base = name.removeprefix("prefill_")
        if value == "auto" and base in CODECS and base != name:
            value = values.get(base, CODECS[base])
        allowed = ("bf16", "mxfp8") if "dispatch" in name else ("bf16",)
        if value not in allowed:
            yield f"{name}={value!r}: expected {' or '.join(allowed)}"


MAX_POLICY_NESTING = 64


_POLICY_CONTAINER_KEYS = frozenset((
    "model", "candidate", "dp_ep_audit", "preparation", "parallelism",
    "metadata", "manifest", "ep_shadow", "group", "memory_report",
    "tuning_payload", "parameters", "ranks",
))


def _precision_policy_sources(data, path="$"):
    """Yield nested precision-policy records across arbitrary dict/list containers."""
    pending = [(data, path, 0)]
    seen = set()
    while pending:
        node, cur_path, policy_depth = pending.pop()
        if policy_depth > MAX_POLICY_NESTING:
            raise ValueError(f"{cur_path}: JSON nested too deeply")
        if isinstance(node, list):
            marker = id(node)
            if marker in seen:
                continue
            seen.add(marker)
            for index in range(len(node) - 1, -1, -1):
                item = node[index]
                if isinstance(item, (dict, list)):
                    pending.append((item, f"{cur_path}[{index}]", policy_depth))
            continue
        if not isinstance(node, dict):
            continue
        marker = id(node)
        if marker in seen:
            continue
        seen.add(marker)
        if "precision_policy" in node:
            requested = node["precision_policy"]
            if not isinstance(requested, dict) or not FIELDS.intersection(requested):
                raise ValueError(f"{cur_path}.precision_policy: missing policy fields")
            yield f"{cur_path}.precision_policy", requested
        items = list(node.items())
        for key, child in reversed(items):
            if key == "precision_policy":
                continue
            if isinstance(child, (dict, list)):
                next_depth = policy_depth + 1 if key in _POLICY_CONTAINER_KEYS else policy_depth
                pending.append((child, f"{cur_path}.{key}", next_depth))


def audit(payload: dict | list) -> list[str]:
    """Return path-qualified violations; do not infer a pass from unknown metadata."""
    if isinstance(payload, list):
        payload = {"argv": payload}
    findings = []
    seen = False
    for path, values in _sources(payload, "$"):
        seen = True
        findings.extend(f"{path}.{issue}" for issue in _issues(values))
    for path, values in _precision_policy_sources(payload):
        seen = True
        findings.extend(f"{path}.{issue}" for issue in _issues(values))
    if not seen:
        raise ValueError("no recognized policy fields or argv")
    return findings


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON key: {name}")
        result[name] = value
    return result


def _reject_constant(text: str) -> object:
    raise ValueError(f"non-finite JSON number: {text}")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {text}")
    return value


def _identity(info: os.stat_result | object) -> tuple[int, int, int, int, int]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _read_input(path: Path):
    base_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = -1
    try:
        entry_before = os.lstat(path)
        is_symlink = stat.S_ISLNK(entry_before.st_mode)
        if is_symlink:
            target_before = os.stat(path)
            if not stat.S_ISREG(target_before.st_mode):
                raise ValueError(f"{path}: export JSON must be a regular file")
            expected_before = _identity(target_before)
            flags = base_flags
        elif stat.S_ISREG(entry_before.st_mode):
            expected_before = _identity(entry_before)
            flags = base_flags | getattr(os, "O_NOFOLLOW", 0)
        else:
            raise ValueError(f"{path}: export JSON must be a regular file")
        entry_identity = _identity(entry_before)
        fd = os.open(path, flags)
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{path}: export JSON must be a regular file")
        if before.st_size > MAX_INPUT_BYTES:
            raise ValueError(f"{path}: export JSON exceeds 128 MiB")
        identity = _identity(before)
        if identity != expected_before:
            raise ValueError(f"{path}: export JSON changed while reading")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            raw = stream.read(before.st_size + 1)
            after = os.fstat(stream.fileno())
        if len(raw) != before.st_size or _identity(after) != identity:
            raise ValueError(f"{path}: export JSON changed while reading")
        try:
            target_after = os.stat(path)
            entry_after = os.lstat(path)
        except OSError as exc:
            raise ValueError(f"{path}: export JSON changed while reading") from exc
        if _identity(target_after) != identity or not stat.S_ISREG(target_after.st_mode):
            raise ValueError(f"{path}: export JSON changed while reading")
        if is_symlink:
            if _identity(entry_after) != entry_identity or not stat.S_ISLNK(entry_after.st_mode):
                raise ValueError(f"{path}: export JSON changed while reading")
            try:
                target_final = os.stat(path)
            except OSError as exc:
                raise ValueError(f"{path}: export JSON changed while reading") from exc
            if _identity(target_final) != identity or not stat.S_ISREG(target_final.st_mode):
                raise ValueError(f"{path}: export JSON changed while reading")
        elif _identity(entry_after) != identity or not stat.S_ISREG(entry_after.st_mode):
            raise ValueError(f"{path}: export JSON changed while reading")
    except OSError as exc:
        raise ValueError(f"{path}: failed to read export JSON: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)
    if path.suffix == ".gz":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as stream:
                data = stream.read(MAX_INPUT_BYTES + 1)
        except (OSError, EOFError, zlib.error) as exc:
            raise ValueError(f"{path}: invalid gzip export JSON: {exc}") from exc
        if len(data) > MAX_INPUT_BYTES:
            raise ValueError(f"{path}: expanded export JSON exceeds 128 MiB")
    else:
        data = raw
    try:
        return json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except RecursionError as exc:
        raise ValueError(f"{path}: JSON nesting exceeds parser limit") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    path = parser.parse_args().input
    try:
        issues = audit(_read_input(path))
    except (argparse.ArgumentError, EOFError, OSError, ValueError, zlib.error) as exc:
        issues = [str(exc)]
    print(json.dumps({"ok": not issues, "issues": issues}))
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())

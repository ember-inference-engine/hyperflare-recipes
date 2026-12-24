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
This checks settings, not numerical parity or general recipe validity.

Supply literal recipe flags, not a shell command. Omitted argv settings use
recipe defaults. Metadata can be sparse: only reported settings are evidence.
Each source and rank is checked independently so clean argv cannot override a
lossy report. MXFP8 dispatch matches routed W4A8_MX input precision; combine
and DMA must stay BF16. Verify TBO is a profile pin, not a precision change.
"""

from __future__ import annotations

import argparse
import gzip
import json
import zlib
from pathlib import Path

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


def _parameters(entries: list, path: str) -> dict:
    values = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or "value" not in entry:
            raise ValueError(f"{path}: expected name/value objects")
        name = entry["name"]
        if name in FIELDS:
            if name in values:
                raise ValueError(f"{path}: duplicate {name}")
            values[name] = entry["value"]
    return values


def _sources(data: dict, path: str, *, rank_report: bool = False):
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
        yield from _sources(model["candidate"], f"{path}.model.candidate")
    for key in ("preparation", "parallelism", "ep_shadow", "group", "memory_report", "tuning_payload", "parameters"):
        if key not in data:
            continue
        child = data[key]
        child_path = f"{path}.{key}"
        if key == "parameters" and isinstance(child, list):
            child = _parameters(child, child_path)
        yield from _sources(child, child_path)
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
            yield from _sources(rank, rank_path, rank_report=True)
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


def audit(payload: dict | list) -> list[str]:
    """Return path-qualified violations; do not infer a pass from unknown metadata."""
    if isinstance(payload, list):
        payload = {"argv": payload}
    findings = []
    seen = False
    for path, values in _sources(payload, "$"):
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    path = parser.parse_args().input
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8") as stream:
            issues = audit(json.load(stream, object_pairs_hook=_unique_object))
    except (argparse.ArgumentError, EOFError, OSError, ValueError, zlib.error) as exc:
        issues = [str(exc)]
    print(json.dumps({"ok": not issues, "issues": issues}))
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())

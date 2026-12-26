# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline served catalog checks matching Ember contract invariants.

See tools/export-kit/classify.py, ember-core/src/{mtp,payload2/validate}.rs
and ember-cli/src/inspect.rs (Apache-2.0). Tuning graphs are not served.
"""

import math
import re


_KINDS = ("init", "restore", "snapshot", "prefill", "terminal_prefill", "scored_prefill",
          "decode", "speculative", "mixed", "resume", "vision")
_CAPACITIES = ("batch_capacity", "token_capacity", "packed_token_capacity")
_POSITIVE = r"[1-9][0-9]*"
_COMPACT = re.compile(rf"(packed-prefill|packed-terminal-prefill|coexec_packed_terminal_prefill)"
                      rf"-b({_POSITIVE})-w({_POSITIVE})-p({_POSITIVE})")
_WIDE = re.compile(rf"(coexec_cp2_|coexec_|cp2_|cp4_)(terminal_prefill|prefill)({_POSITIVE})")
_DENSE = re.compile(rf"(init|restore|snapshot|decode|resume)({_POSITIVE})")
_SINGLE = re.compile(rf"(prefill|terminal_prefill|scored_prefill|vision|audio)({_POSITIVE})")
_GROUPED = re.compile(rf"(terminal_)?packed_prefill({_POSITIVE})x({_POSITIVE})")
_SPEC = re.compile(r"speculative([0-9]+)x([0-9]+)(?:p([0-9]+))?")
_PACKED = re.compile(r"packed-(proposal|verify|speculative)([0-9]+)x([0-9]+)-drafts([0-9]+)(?:-tokens([0-9]+))?")


def _descriptor(row, kind, batch, tokens, packed):
    return row is None or (row["kind"] == kind and all(
        row[key] == expected for key, expected in zip(_CAPACITIES, (batch, tokens, packed))
    ))


def _spec_matches(row, batch, width, drafts, packed):
    if not (batch <= packed <= batch * width < 1 << 64):
        return False
    if row is None:
        return True
    if not _descriptor(row, "speculative", batch, width, packed) or row.get("draft_tokens") != drafts:
        return False
    # These fields are not printed by every version of `ember inspect`.
    return (row.get("speculation_enabled", True) is True
            and row.get("verify_tokens", width) == width and row.get("draft_source", 1) == 1)


def _valid(name, row):
    if row is not None:
        if row.get("sampling_mode") != "general" or row.get("kind") not in _KINDS:
            return False
        for key in _CAPACITIES + ("draft_tokens", "prefill_capacity", "confidence_width", "verify_tokens", "draft_source"):
            value = row.get(key)
            if key not in _CAPACITIES and value is None:
                continue
            if type(value) is not int or not 0 <= value < 1 << 64:
                return False
    if any(len(n) > 20 or int(n) >= 1 << 64 for n in re.findall(r"[0-9]+", name)):
        return False
    base = name.removesuffix("-no-mtp")
    if match := _WIDE.fullmatch(base):
        prefix, kind, capacity = match.groups()
        tokens = int(capacity)
        if kind == "terminal_prefill":
            allowed = {"cp4_": (2048, 4096), "coexec_": (256, 512, 1024)}
            if tokens not in allowed.get(prefix, ()):
                return False
        elif prefix != "coexec_" and tokens % (8 if prefix == "cp4_" else 4):
            return False
        return _descriptor(row, kind, 1, tokens, 0)
    logical = base.removeprefix("narrow-")
    if match := _COMPACT.fullmatch(logical):
        family = match[1]
        if family.startswith("coexec") and logical != base:
            return False
        batch, width, packed = map(int, match.groups()[1:])
        kind = "prefill" if family == "packed-prefill" else "terminal_prefill"
        return batch > 1 and width <= packed <= batch * width and _descriptor(row, kind, batch, width, packed)
    if match := _GROUPED.fullmatch(logical):
        kind = "terminal_prefill" if match[1] else "prefill"
        batch, tokens = int(match[2]), int(match[3])
        return (_descriptor(row, kind, batch, tokens, 0)
                or (batch > 1 and _descriptor(row, kind, batch, tokens, tokens)))
    if match := _SINGLE.fullmatch(logical):
        if row is None:
            return True
        kind, tokens = match[1], int(match[2])
        if kind == "audio":
            # Audio has no dedicated scheduler kind in this ABI.
            return row["kind"] != "speculative" and _descriptor(row, row["kind"], 1, tokens, 0)
        return (_descriptor(row, kind, 1, tokens, 0)
                and (kind not in ("prefill", "terminal_prefill") or row.get("prefill_capacity") in (None, 0, tokens)))
    cp = base.startswith(("cp2_", "cp4_"))
    if cp:
        logical = base[4:]
    if match := _DENSE.fullmatch(logical):
        return ((not cp or match[1] == "decode") and _descriptor(row, match[1], int(match[2]), 1, 0)
                and (row is None or row.get("prefill_capacity") in (None, 0)))
    if name != base:
        return False
    if match := _SPEC.fullmatch(logical):
        batch, width = int(match[1]), int(match[2])
        packed = int(match[3]) if match[3] else batch * width
        return batch > 0 and 1 <= width <= 128 and _spec_matches(row, batch, width, width - 1, packed)
    if match := _PACKED.fullmatch(logical):
        batch, width, drafts = map(int, match.groups()[1:4])
        fused = match[1] == "speculative"
        if not batch or not (1 if fused else 2) <= width <= 128 or not (0 if fused else 1) <= drafts <= width:
            return False
        if (match[1] == "proposal") != (match[5] is None):
            return False
        packed = batch if match[5] is None else int(match[5])
        return _spec_matches(row, batch, width, drafts, packed)
    return False


def _plane(row, name, dimensions):
    plane = row.get(name)
    if not isinstance(plane, dict) or plane.get("dtype") != "int32":
        raise ValueError(f"packed_tool_mask.{name} must be an int32 plane")
    shape = plane.get("shape")
    if (not isinstance(shape, list) or len(shape) != dimensions
            or any(type(n) is not int or not 0 < n < 1 << 64 for n in shape)):
        raise ValueError(f"invalid packed_tool_mask.{name} shape")
    capacity = plane.get("capacity")
    if type(capacity) is not int or not capacity == 4 * math.prod(shape) < 1 << 64:
        raise ValueError(f"invalid packed_tool_mask.{name} byte capacity")
    return shape


def _check_mask(execution, vocabulary, extension, *, required=True):
    """Recompute inspect.rs packed_tool_mask_row from the unprefixed split graphs."""
    if "packed_tool_mask" not in execution:
        if required:
            raise ValueError("expected declared execution.packed_tool_mask")
        return False
    row = execution["packed_tool_mask"]
    if not isinstance(row, dict):
        raise ValueError("execution.packed_tool_mask must be an object")
    state = row.get("state")
    if state == "absent":
        if required:
            raise ValueError("expected declared execution.packed_tool_mask")
        if row.get("layout_error") is not None or row.get("geometry_error") is not None:
            raise ValueError("absent packed_tool_mask must not report layout or geometry errors")
        return False
    if state != "declared":
        detail = ""
        if state == "incomplete":
            detail = (
                f": layout_error={row.get('layout_error')!r}, "
                f"geometry_error={row.get('geometry_error')!r}"
            )
        raise ValueError(
            f"execution.packed_tool_mask must be declared or absent, got {state!r}{detail}"
        )
    if row.get("layout_error", "") is not None or row.get("geometry_error", "") is not None:
        raise ValueError("packed_tool_mask requires null layout_error and geometry_error")
    batch, depth = _plane(row, "drafts", 2)
    mask_batch, width, words = _plane(row, "mask", 3)
    if (type(extension) is not int or extension < 0 or mask_batch != batch
            or width != depth + 1 + extension or width > 128):
        raise ValueError("packed_tool_mask plane shapes disagree with draft or SA depth")
    if vocabulary is not None and (type(vocabulary) is not int or not 0 < vocabulary < 1 << 64
                                   or words != (vocabulary + 31) // 32):
        raise ValueError("packed_tool_mask words disagree with vocabulary")
    counts = {"proposal": 0, "verify": 0}
    maximum = 0
    for graph in execution["graphs"]:
        name = graph["name"]
        if not name.startswith(("packed-proposal", "packed-verify")):
            continue
        match = _PACKED.fullmatch(name)
        if not match:
            raise ValueError(f"invalid split graph: {name}")
        phase = match[1]
        expected_width = depth + 1 if phase == "proposal" else width
        if int(match[3]) != expected_width or int(match[4]) != depth:
            raise ValueError(f"split graph disagrees with packed_tool_mask: {name}")
        counts[phase] += 1
        maximum = max(maximum, int(match[2]))
    for phase, count in counts.items():
        recorded = row.get(phase + "_graphs")
        if not count or type(recorded) is not int or recorded != count:
            raise ValueError(f"missing or inconsistent packed {phase} count")
    geometry = row.get("split_geometry")
    labels = [f"{w}x{depth}" for w in sorted({depth + 1, width})]
    if (not isinstance(geometry, dict) or geometry.get("mixed") is not False
            or type(geometry.get("max_batch")) is not int or geometry["max_batch"] != maximum
            or maximum > batch or geometry.get("geometries") != labels):
        raise ValueError("inconsistent packed_tool_mask split geometry")
    return True


_RESERVED_TRANSPORT = frozenset({
    "completion_records", "completion_logprobs", "prompt_logprobs", "proposal_confidence",
    "completion_speculative_survival", "readiness_timestamps",
})


def _check_tuning(payload, served):
    """Check the subset of Ember startup tuning declarations visible in inspect JSON."""
    execution = payload.get("execution")
    if not isinstance(execution, dict):
        raise ValueError("tuning checks require an inspect execution catalog")

    def text(value):
        if not isinstance(value, str) or not value:
            raise ValueError("expected a nonempty tuning or contract name")
        return value

    def catalog(key, count_key):
        rows = execution.get(key)
        count = execution.get(count_key)
        if not isinstance(rows, list) or type(count) is not int or count != len(rows):
            raise ValueError(f"{count_key} must match {key}")
        return rows

    version = execution.get("contract_version_parsed")
    prepared = execution.get("prepared_contract_version")
    if (execution.get("contract_error", True) is not None or type(version) is not int
            or type(prepared) is not int or version < 0 or version != prepared):
        raise ValueError("expected a parsed contract matching the prepared contract version")
    names = catalog("contract_graph_names", "contract_graph_count_parsed")
    contract = {text(name) for name in names}
    if len(names) != len(contract) or not served <= contract:
        raise ValueError("contract graph names must be unique and cover served graphs")

    tuning = catalog("tuning_graphs", "tuning_graph_count")
    directory = payload.get("directory")
    count = directory.get("graphs") if isinstance(directory, dict) else None
    if type(count) is not int or count < len(served) + len(tuning):
        raise ValueError("directory.graphs cannot cover served and tuning graphs")
    producers = {}
    statuses = set()
    ordered = {}
    for row in tuning:
        if not isinstance(row, dict) or not isinstance(row.get("outputs"), list) or not row["outputs"]:
            raise ValueError("expected a tuning producer with persistent outputs")
        name = text(row.get("name"))
        if name in served or name in ordered:
            raise ValueError(f"duplicate tuning or served graph {name!r}")
        ordered[name] = False
        status = text(row.get("status_buffer"))
        if status in statuses or status in _RESERVED_TRANSPORT or status in producers:
            raise ValueError(f"conflicting tuning status buffer {status!r}")
        statuses.add(status)
        for output in row["outputs"]:
            buffer = text(output)
            if buffer in statuses or buffer in _RESERVED_TRANSPORT or buffer in producers:
                raise ValueError(f"conflicting tuning output {buffer!r}")
            producers[buffer] = name

    for graph in execution["graphs"]:
        bindings = graph.get("tuned_bindings")
        if not isinstance(bindings, list):
            raise ValueError(f"missing tuned_bindings array for {graph['name']}")
        bound = set()
        for binding in bindings:
            if not isinstance(binding, dict):
                raise ValueError("expected a tuned binding object")
            buffer = text(binding.get("buffer"))
            producer = text(binding.get("tuning_graph"))
            if buffer in bound or producers.get(buffer) != producer:
                raise ValueError(f"duplicate or mismatched tuning producer for {buffer!r}")
            bound.add(buffer)
            ordered[producer] = True
    # manifest.rs reports referenced producers once, in tuning declaration order.
    referenced = [name for name, used in ordered.items() if used]
    if execution.get("referenced_tuning_bindings") != referenced:
        raise ValueError("referenced_tuning_bindings disagrees with the served graphs")
    return {"producers": len(ordered), "referenced": referenced, "outputs": len(producers)}


def audit_graphs(payload, inspection, *, require_mask=False, check_tuning=False, vocabulary=None, sa_depth=0):
    if not isinstance(payload, dict):
        raise ValueError("expected Ember graphs or inspect JSON")
    issues = []
    if inspection is not None:
        identity = payload.get("package_id")
        if not isinstance(identity, str) or not identity or not isinstance(inspection, dict) or identity != inspection.get("package_id"):
            issues.append("graphs package_id differs from inspection or is missing")
    ranked = "rank_views" in payload
    if ranked and "execution" in payload:
        raise ValueError("ambiguous rank and execution catalogs")
    views = payload["rank_views"] if ranked else [payload.get("execution", payload)]
    if not isinstance(views, list) or not views:
        raise ValueError("missing graph views")
    rank_count = None
    if ranked and "ranks" in payload:
        rank_count = payload["ranks"]
        if type(rank_count) is not int or rank_count <= 0:
            raise ValueError("expected a positive integer ranks count")
    ranks = set()
    first = None
    identical = True
    counts = []
    for view in views:
        if not isinstance(view, dict) or not isinstance(view.get("graphs"), list):
            raise ValueError("expected a served graphs array")
        rank = view.get("rank")
        if ranked:
            if type(rank) is not int or rank < 0 or rank in ranks:
                raise ValueError("missing, invalid or repeated graph rank")
            if rank_count is not None and rank >= rank_count:
                raise ValueError(f"graph rank {rank} is not below declared ranks {rank_count}")
            ranks.add(rank)
        rows = view["graphs"]
        counts.append(len(rows))
        if not rows or ("graph_count" in view and (type(view["graph_count"]) is not int or view["graph_count"] != len(rows))):
            issues.append(f"view {rank}: empty or inconsistent graph count")
        names = set()
        for row in rows:
            if isinstance(row, str):
                row = {"name": row}
            if not isinstance(row, dict) or not isinstance(row.get("name"), str):
                raise ValueError("expected a graph name")
            name = row["name"]
            if name in names:
                issues.append(f"view {rank}: duplicate graph {name!r}")
            names.add(name)
            # `ember graphs` rank rows describe stored files, not scheduler dimensions.
            descriptor = "execution" in payload or (not ranked and any(key in row for key in _CAPACITIES))
            if not _valid(name, row if descriptor else None):
                issues.append(f"view {rank}: unsupported graph name or geometry {name!r}")
        if first is None:
            first = names
        elif first != names:
            identical = False
    tuning = None
    if check_tuning and not issues:
        try:
            tuning = _check_tuning(payload, first)
        except ValueError as exc:
            issues.append(str(exc))
    mask_checked = False
    execution = payload.get("execution")
    mask_present = isinstance(execution, dict) and "packed_tool_mask" in execution
    if (require_mask or mask_present) and not issues:
        if "execution" not in payload:
            if require_mask:
                raise ValueError("packed tool mask requires an inspect execution catalog")
        else:
            try:
                mask_checked = _check_mask(
                    payload["execution"], vocabulary, sa_depth, required=require_mask
                )
            except ValueError as exc:
                issues.append(str(exc))
    return {"status": "fail" if issues else "pass", "issues": issues,
            "graphs_per_view": counts, "identical_name_sets": identical,
            "packed_tool_mask_required": require_mask,
            "packed_tool_mask_checked": mask_checked, "tuning": tuning}

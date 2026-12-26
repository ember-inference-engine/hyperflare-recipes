# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VRAM-budgeted Elastic k6-k12 Shadow EPLB optimizer for DeepSeek V4.1 Flash.

Extends the static ``k2``/``k4``/``k6``/``k8`` proportional presets in
``shadow_presets.py`` with:

1. **Globally optimal concave marginal-deflection allocator**
   (``optimize_elastic_shadow_allocation``): given per-layer remote-expert
   selection frequencies across all 40 MoE layers, assigns integer shadow slot
   budgets ``K_l in [0, max_per_layer]`` maximizing exact total remote-EP token
   deflection subject to either an explicit total slot budget or a hard per-rank
   GDDR7 VRAM budget. Accounts for exact dense MXFP4 expert payload
   (``3 * 2304 * 5120 * 17 // 32 = 18,800,640 B``) or real CSF-packed
   ``bytes_per_expert_layer`` from Ember ``/health`` + per-layer redirect tables
   (``384 * 4 = 1,536 B``, matching ``shadow_eplb.rs::compute_shadow_vram_bytes_per_rank``).
2. **Extended deterministic elastic presets** (``k6``, ``k8``, ``k10``, ``k12``)
   under both the current ``shadow_presets.py`` v2 per-layer cap
   (``MAX_ELASTIC_CAP_V2 = 16``) and the opt-in v3 high-skew cap (``32``), with
   explicit RTX PRO 6000 96 GB GDDR7 headroom accounting so KV capacity is never
   starved.
3. **Direct Ember live ``/health`` & routing-histogram ingestion**
   (``optimize_from_ember_health_json``):
   - Directly ingests Ember's real live ``/health`` / ``health-post-*.json``
     schema (``crates/ember-cli/src/dual_mode/shadow_eplb.rs:1149-1165`` &
     ``shadow_oracle.rs:45-63``): reads
     ``dual_mode.shadow_eplb.routing.oracle_curve.elastic_active_k_layer_alloc``
     and honors live ``dual_mode.shadow_eplb.bytes_per_expert_layer`` (CSF or
     dense) to scale the measured per-layer vector to any target slot or VRAM
     budget.
   - Also ingests full per-layer per-expert routing histograms from
     ``{"counts": [...]}`` / ``{"layers": [...]}`` (matching
     ``config.py::load_ep_shadow_profile``) or an attached
     ``dual_mode.shadow_eplb.routing.layer_remote_expert_counts`` matrix for
     exact concave max-heap waterfill.
   - ``render_shadow_profile_json`` fails closed by default if any layer exceeds
     ``MAX_ELASTIC_CAP_V2 = 16`` (the current ``shadow_presets.py`` /
     ``recipe.py`` cap) unless ``allow_v3_cap=True`` is explicitly passed.

Pure Python standard library only (zero torch / CUDA / Ignition imports).
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

NUM_LAYERS = 40
MAX_ELASTIC_CAP_V2 = 16
MAX_ELASTIC_CAP_V3 = 32
DEFAULT_TOTAL_EXPERTS = 384
DEFAULT_WORLD_SIZE = 4
# Exact dense MXFP4 bytes per routed expert on DeepSeek-V4.1 Flash:
# hidden=5120, moe_intermediate=2304 -> 3 * 2304 * 5120 = 35,389,440 elems * 17/32 B = 18,800,640 B.
DSV41_EXPERT_MXFP4_BYTES = (3 * 2304 * 5120 * 17) // 32
# Per-layer int32 shadow_local_expert_id redirect table (384 * 4 = 1,536 B),
# matching crates/ember-cli/src/dual_mode/shadow_eplb.rs::compute_shadow_vram_bytes_per_rank.
DSV41_REDIRECT_TABLE_BYTES = DEFAULT_TOTAL_EXPERTS * 4
# RTX PRO 6000 Blackwell 96 GB workstation VRAM geometry (MiB).
RTX_PRO_6000_TOTAL_VRAM_MIB = 97_887.0
# Base DSV4.1 mapped weights + runtime graphs before shadow & KV (MiB/rank).
DSV41_BASE_WEIGHTS_AND_GRAPHS_MIB = 82_550.0
# Measured v0.4.0 40-layer elastic K=2 vector (34 active layers, 6 cold layers = 0).
MEASURED_ELASTIC_K2_WEIGHTS = (
    2, 1, 3, 7, 3, 3, 4, 5, 5, 3, 4, 4, 1, 2, 3, 3, 4, 4, 2, 1,
    1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0,
)


@dataclass(frozen=True)
class ElasticShadowPlan:
    """Optimal per-layer elastic shadow allocation and exact VRAM/deflection metrics."""

    layer_budgets: tuple[int, ...]
    total_slots: int
    active_layers: int
    zero_slot_layers: int
    max_layer_k: int
    average_k: float
    bytes_per_expert_layer: int
    shadow_vram_bytes: int
    shadow_vram_mib: float
    remaining_kv_vram_mib: float
    deflected_remote_tokens: int
    total_remote_tokens: int
    deflection_ratio: float
    uniform_deflection_ratio: float
    deflection_gain_bps_vs_uniform: int
    profile_sha256: str
    source_mode: str = "routing_histogram"


def _validate_finite_non_negative(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite non-negative number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{label} must be finite and >= 0.0, got {value!r}")
    return out


def _validate_positive_int(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    return value


def shadow_vram_bytes_for_slots(
    total_slots: int,
    num_layers: int = NUM_LAYERS,
    *,
    bytes_per_expert_layer: int = DSV41_EXPERT_MXFP4_BYTES,
    redirect_table_bytes_per_layer: int = DSV41_REDIRECT_TABLE_BYTES,
) -> int:
    """Exact per-rank GDDR7 bytes consumed by ``total_slots`` shadow experts + tables.

    Mirrors ``crates/ember-cli/src/dual_mode/shadow_eplb.rs::compute_shadow_vram_bytes_per_rank``.
    Pass ``bytes_per_expert_layer`` from ``/health`` for CSF-packed packages.
    """
    if isinstance(total_slots, bool) or not isinstance(total_slots, int) or total_slots < 0:
        raise ValueError(f"total_slots must be a non-negative integer, got {total_slots!r}")
    _validate_positive_int(num_layers, "num_layers")
    _validate_positive_int(bytes_per_expert_layer, "bytes_per_expert_layer")
    if (
        isinstance(redirect_table_bytes_per_layer, bool)
        or not isinstance(redirect_table_bytes_per_layer, int)
        or redirect_table_bytes_per_layer < 0
    ):
        raise ValueError(
            f"redirect_table_bytes_per_layer must be a non-negative integer, got {redirect_table_bytes_per_layer!r}"
        )
    if total_slots == 0:
        return 0
    return total_slots * bytes_per_expert_layer + num_layers * redirect_table_bytes_per_layer


def max_slots_for_vram_budget(
    max_shadow_vram_mib: float,
    *,
    num_layers: int = NUM_LAYERS,
    bytes_per_expert_layer: int = DSV41_EXPERT_MXFP4_BYTES,
    redirect_table_bytes_per_layer: int = DSV41_REDIRECT_TABLE_BYTES,
) -> int:
    """Maximum shadow expert slots per rank fitting strictly within ``max_shadow_vram_mib``."""
    vram_mib = _validate_finite_non_negative(max_shadow_vram_mib, "max_shadow_vram_mib")
    _validate_positive_int(num_layers, "num_layers")
    _validate_positive_int(bytes_per_expert_layer, "bytes_per_expert_layer")
    if vram_mib <= 0.0:
        return 0
    budget_bytes = int(vram_mib * 1024.0 * 1024.0)
    overhead = num_layers * redirect_table_bytes_per_layer
    if budget_bytes <= overhead:
        return 0
    return (budget_bytes - overhead) // bytes_per_expert_layer


def _canonical_profile_dict(
    layer_budgets: Sequence[int],
    *,
    label: str,
    allow_v3_cap: bool = False,
) -> dict[str, object]:
    budgets: list[int] = []
    for idx, k in enumerate(layer_budgets):
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError(f"layer_budgets[{idx}] must be a non-negative integer, got {k!r}")
        budgets.append(k)
    max_k = max(budgets) if budgets else 0
    if max_k > MAX_ELASTIC_CAP_V2 and not allow_v3_cap:
        raise ValueError(
            f"profile max_layer_k={max_k} exceeds current shadow_presets.py / recipe.py "
            f"MAX_ELASTIC_SHADOW_EXPERTS={MAX_ELASTIC_CAP_V2}; pass allow_v3_cap=True "
            f"only for v3 preview exports or clamp max_per_layer<={MAX_ELASTIC_CAP_V2}"
        )
    if max_k > MAX_ELASTIC_CAP_V3:
        raise ValueError(f"profile max_layer_k={max_k} exceeds v3 ceiling {MAX_ELASTIC_CAP_V3}")
    schema = (
        "deepseek41.elastic-shadow-preset.v3-preview"
        if max_k > MAX_ELASTIC_CAP_V2
        else "deepseek41.elastic-shadow-preset.v2"
    )
    total = sum(budgets)
    return {
        "schema": schema,
        "preset": label,
        "average_k": round(total / max(1, len(budgets)), 4),
        "num_layers": len(budgets),
        "total_slots": total,
        "max_layer_k": max_k,
        "shadow_experts": budgets,
    }


def render_shadow_profile_json(
    layer_budgets: Sequence[int],
    *,
    label: str = "elastic-custom",
    indent: int | None = 2,
    allow_v3_cap: bool = False,
) -> str:
    """Render a deterministic ``--ep-shadow-profile`` JSON document.

    Enforces ``max(layer_budgets) <= MAX_ELASTIC_CAP_V2 (16)`` by default so
    emitted profiles are immediately accepted by current ``recipe.py`` /
    ``shadow_presets.py``. Pass ``allow_v3_cap=True`` to emit a v3-preview
    profile with ``16 < max_layer_k <= 32``.
    """
    payload = _canonical_profile_dict(layer_budgets, label=label, allow_v3_cap=allow_v3_cap)
    if indent is None:
        return json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    return json.dumps(payload, sort_keys=True, indent=indent) + "\n"


def _profile_sha256(layer_budgets: Sequence[int], label: str) -> str:
    max_k = max(layer_budgets) if layer_budgets else 0
    compact = render_shadow_profile_json(
        layer_budgets,
        label=label,
        indent=None,
        allow_v3_cap=(max_k > MAX_ELASTIC_CAP_V2),
    )
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def _apportion_layer_weights(
    base_weights: Sequence[int],
    target_total: int,
    *,
    max_per_layer: int,
) -> tuple[int, ...]:
    """Apportion ``target_total`` integer slots proportionally to ``base_weights`` under ``max_per_layer``."""
    num_layers = len(base_weights)
    if num_layers == 0:
        raise ValueError("base_weights must be non-empty")
    if isinstance(target_total, bool) or not isinstance(target_total, int) or target_total < 0:
        raise ValueError(f"target_total must be a non-negative integer, got {target_total!r}")
    _validate_positive_int(max_per_layer, "max_per_layer")
    weights: list[int] = []
    for idx, w in enumerate(base_weights):
        if isinstance(w, bool) or not isinstance(w, int) or w < 0:
            raise ValueError(f"base_weights[{idx}] must be a non-negative integer, got {w!r}")
        weights.append(w)
    if target_total == 0:
        return tuple(0 for _ in range(num_layers))
    active = [idx for idx, w in enumerate(weights) if w > 0]
    if not active:
        return tuple(0 for _ in range(num_layers))
    cap_total = len(active) * max_per_layer
    if target_total > cap_total:
        raise ValueError(
            f"target_total={target_total} slots exceeds {len(active)} active layers * max_per_layer={max_per_layer}"
        )
    alloc = [0] * num_layers
    remaining = target_total
    active_set = set(active)
    while active_set:
        layers = sorted(active_set)
        w_sum = sum(weights[layer] for layer in layers)
        pinned = [layer for layer in layers if remaining * weights[layer] > max_per_layer * w_sum]
        if not pinned:
            break
        for layer in pinned:
            alloc[layer] = max_per_layer
            remaining -= max_per_layer
            active_set.remove(layer)
    if active_set:
        layers = sorted(active_set)
        w_sum = sum(weights[layer] for layer in layers)
        remainders: list[tuple[int, int]] = []
        assigned = 0
        for layer in layers:
            num = remaining * weights[layer]
            q = num // w_sum
            alloc[layer] = q
            assigned += q
            remainders.append((num % w_sum, layer))
        remainders.sort(key=lambda item: (-item[0], item[1]))
        for _, layer in remainders[: remaining - assigned]:
            alloc[layer] += 1
    assert sum(alloc) == target_total
    return tuple(alloc)


def _resolve_slot_budget(
    *,
    num_layers: int,
    total_slots: int | None,
    max_shadow_vram_mib: float | None,
    total_vram_mib: float,
    base_weights_mib: float,
    min_kv_headroom_mib: float,
    bytes_per_expert_layer: int,
) -> tuple[int, float, float]:
    tv = _validate_finite_non_negative(total_vram_mib, "total_vram_mib")
    bw = _validate_finite_non_negative(base_weights_mib, "base_weights_mib")
    kv = _validate_finite_non_negative(min_kv_headroom_mib, "min_kv_headroom_mib")
    _validate_positive_int(bytes_per_expert_layer, "bytes_per_expert_layer")
    if total_slots is None and max_shadow_vram_mib is None:
        raise ValueError("specify at least one of total_slots or max_shadow_vram_mib")
    headroom_vram_mib = max(0.0, tv - bw - kv)
    if max_shadow_vram_mib is not None:
        mv = _validate_finite_non_negative(max_shadow_vram_mib, "max_shadow_vram_mib")
        effective_vram_mib = min(mv, headroom_vram_mib)
    else:
        effective_vram_mib = headroom_vram_mib
    vram_slot_cap = max_slots_for_vram_budget(
        effective_vram_mib,
        num_layers=num_layers,
        bytes_per_expert_layer=bytes_per_expert_layer,
    )
    if total_slots is not None:
        if isinstance(total_slots, bool) or not isinstance(total_slots, int) or total_slots < 0:
            raise ValueError(f"total_slots must be a non-negative integer, got {total_slots!r}")
        slot_budget = min(total_slots, vram_slot_cap)
    else:
        slot_budget = vram_slot_cap
    return slot_budget, tv, bw


def optimize_elastic_shadow_allocation(
    layer_remote_expert_counts: Sequence[Sequence[int]],
    *,
    total_slots: int | None = None,
    max_shadow_vram_mib: float | None = None,
    max_per_layer: int = MAX_ELASTIC_CAP_V2,
    min_marginal_tokens: int = 1,
    total_vram_mib: float = RTX_PRO_6000_TOTAL_VRAM_MIB,
    base_weights_mib: float = DSV41_BASE_WEIGHTS_AND_GRAPHS_MIB,
    min_kv_headroom_mib: float = 4_096.0,
    bytes_per_expert_layer: int = DSV41_EXPERT_MXFP4_BYTES,
    label: str = "elastic-opt",
) -> ElasticShadowPlan:
    """Compute the globally optimal per-layer shadow slot budget across all MoE layers.

    Defaults ``max_per_layer=MAX_ELASTIC_CAP_V2 (16)`` for direct compatibility
    with ``shadow_presets.py`` / ``recipe.py --ep-shadow-profile``. Pass
    ``max_per_layer=24`` or ``32`` for v3 high-skew exploration.
    """
    num_layers = len(layer_remote_expert_counts)
    if num_layers == 0:
        raise ValueError("layer_remote_expert_counts must be non-empty")
    _validate_positive_int(max_per_layer, "max_per_layer")
    if max_per_layer > MAX_ELASTIC_CAP_V3:
        raise ValueError(f"max_per_layer {max_per_layer} exceeds v3 ceiling {MAX_ELASTIC_CAP_V3}")
    if isinstance(min_marginal_tokens, bool) or not isinstance(min_marginal_tokens, int) or min_marginal_tokens < 0:
        raise ValueError(f"min_marginal_tokens must be a non-negative integer, got {min_marginal_tokens!r}")

    slot_budget, tv, bw = _resolve_slot_budget(
        num_layers=num_layers,
        total_slots=total_slots,
        max_shadow_vram_mib=max_shadow_vram_mib,
        total_vram_mib=total_vram_mib,
        base_weights_mib=base_weights_mib,
        min_kv_headroom_mib=min_kv_headroom_mib,
        bytes_per_expert_layer=bytes_per_expert_layer,
    )

    sorted_layers: list[list[int]] = []
    total_remote = 0
    for layer_idx, counts in enumerate(layer_remote_expert_counts):
        cleaned = []
        for c in counts:
            if isinstance(c, bool) or not isinstance(c, int) or c < 0:
                raise ValueError(f"negative/invalid expert count at layer {layer_idx}: {c!r}")
            if c > 0:
                cleaned.append(c)
        cleaned.sort(reverse=True)
        total_remote += sum(cleaned)
        sorted_layers.append(cleaned)

    heap: list[tuple[int, int, int]] = []
    for l_idx, curve in enumerate(sorted_layers):
        if curve and curve[0] >= min_marginal_tokens:
            heapq.heappush(heap, (-curve[0], l_idx, 0))

    alloc = [0] * num_layers
    deflected = 0
    remaining = slot_budget
    while remaining > 0 and heap:
        neg_gain, l_idx, pos = heapq.heappop(heap)
        gain = -neg_gain
        if gain < min_marginal_tokens:
            break
        alloc[l_idx] += 1
        deflected += gain
        remaining -= 1
        next_pos = pos + 1
        if next_pos < max_per_layer and next_pos < len(sorted_layers[l_idx]):
            next_gain = sorted_layers[l_idx][next_pos]
            if next_gain >= min_marginal_tokens:
                heapq.heappush(heap, (-next_gain, l_idx, next_pos))

    used_slots = sum(alloc)
    uniform_deflected = 0
    if used_slots > 0:
        base_u = min(max_per_layer, used_slots // num_layers)
        rem_u = used_slots - base_u * num_layers
        for l_idx, curve in enumerate(sorted_layers):
            k_u = min(max_per_layer, base_u + (1 if l_idx < rem_u else 0))
            uniform_deflected += sum(curve[:k_u])

    deflection_ratio = deflected / total_remote if total_remote > 0 else 0.0
    uniform_ratio = uniform_deflected / total_remote if total_remote > 0 else 0.0
    gain_bps = int(round((deflection_ratio - uniform_ratio) * 10_000.0))

    vram_bytes = shadow_vram_bytes_for_slots(
        used_slots,
        num_layers=num_layers,
        bytes_per_expert_layer=bytes_per_expert_layer,
    )
    vram_mib = vram_bytes / (1024.0 * 1024.0)
    remaining_kv_mib = max(0.0, tv - bw - vram_mib)

    return ElasticShadowPlan(
        layer_budgets=tuple(alloc),
        total_slots=used_slots,
        active_layers=sum(1 for k in alloc if k > 0),
        zero_slot_layers=sum(1 for k in alloc if k == 0),
        max_layer_k=max(alloc) if alloc else 0,
        average_k=used_slots / num_layers,
        bytes_per_expert_layer=bytes_per_expert_layer,
        shadow_vram_bytes=vram_bytes,
        shadow_vram_mib=vram_mib,
        remaining_kv_vram_mib=remaining_kv_mib,
        deflected_remote_tokens=deflected,
        total_remote_tokens=total_remote,
        deflection_ratio=deflection_ratio,
        uniform_deflection_ratio=uniform_ratio,
        deflection_gain_bps_vs_uniform=gain_bps,
        profile_sha256=_profile_sha256(alloc, label),
        source_mode="routing_histogram",
    )


def build_extended_elastic_preset(
    target_average_k: int,
    *,
    max_per_layer: int = MAX_ELASTIC_CAP_V3,
    base_weights: Sequence[int] = MEASURED_ELASTIC_K2_WEIGHTS,
) -> tuple[int, ...]:
    """Deterministically scale the measured 40-layer skew weights to ``k6/k8/k10/k12``.

    Zero-weight cold late layers stay strictly at ``0`` slots so their VRAM cost
    remains zero while top-skew layers receive up to ``max_per_layer`` slots.
    """
    _validate_positive_int(target_average_k, "target_average_k")
    _validate_positive_int(max_per_layer, "max_per_layer")
    target_total = target_average_k * len(base_weights)
    return _apportion_layer_weights(base_weights, target_total, max_per_layer=max_per_layer)


def optimize_from_ember_health_json(
    health_payload: dict[str, object],
    *,
    total_slots: int | None = None,
    max_shadow_vram_mib: float | None = None,
    max_per_layer: int = MAX_ELASTIC_CAP_V2,
    total_vram_mib: float = RTX_PRO_6000_TOTAL_VRAM_MIB,
    base_weights_mib: float = DSV41_BASE_WEIGHTS_AND_GRAPHS_MIB,
    min_kv_headroom_mib: float = 4_096.0,
    bytes_per_expert_layer: int | None = None,
    label: str = "elastic-health-opt",
) -> ElasticShadowPlan:
    """Ingest live Ember ``/health`` / ``health-post-*.json`` or routing-histogram JSON.

    Supported producer schemas:
    1. **Live Ember ``/health`` (``shadow_eplb.rs:1149-1165`` & ``shadow_oracle.rs:45-63``):**
       reads ``dual_mode.shadow_eplb.routing.oracle_curve.elastic_active_k_layer_alloc``
       and automatically picks up ``dual_mode.shadow_eplb.bytes_per_expert_layer``
       when ``> 0`` (honoring real CSF-packed slot sizes), proportionally scaling
       the measured vector to ``total_slots`` / ``max_shadow_vram_mib`` while
       preserving zero-slot cold layers.
    2. **Offline per-layer per-expert histograms:** either ``{"counts": [...]}`` /
       ``{"layers": [...]}`` (matching ``config.py::load_ep_shadow_profile``) or
       ``dual_mode.shadow_eplb.routing.layer_remote_expert_counts``, solved via
       exact concave max-heap waterfill.
    """
    if not isinstance(health_payload, dict):
        raise ValueError("health_payload must be a JSON object")

    # Schema 2a: direct config.py routing-counts profile (`{"counts": [...]}` or `{"layers": [...]}`).
    for top_key in ("counts", "layers"):
        if top_key in health_payload and isinstance(health_payload[top_key], list):
            return optimize_elastic_shadow_allocation(
                health_payload[top_key],
                total_slots=total_slots,
                max_shadow_vram_mib=max_shadow_vram_mib,
                max_per_layer=max_per_layer,
                total_vram_mib=total_vram_mib,
                base_weights_mib=base_weights_mib,
                min_kv_headroom_mib=min_kv_headroom_mib,
                bytes_per_expert_layer=(
                    DSV41_EXPERT_MXFP4_BYTES if bytes_per_expert_layer is None else bytes_per_expert_layer
                ),
                label=label,
            )

    dual = health_payload.get("dual_mode")
    if not isinstance(dual, dict):
        raise ValueError("health payload missing 'dual_mode' object (or top-level 'counts'/'layers')")
    shadow = dual.get("shadow_eplb")
    if not isinstance(shadow, dict):
        raise ValueError("health payload missing 'dual_mode.shadow_eplb' object")
    routing = shadow.get("routing")
    if not isinstance(routing, dict):
        raise ValueError("health payload missing 'dual_mode.shadow_eplb.routing' object")

    resolved_bpel = bytes_per_expert_layer
    if resolved_bpel is None:
        raw_bpel = shadow.get("bytes_per_expert_layer")
        if isinstance(raw_bpel, int) and not isinstance(raw_bpel, bool) and raw_bpel > 0:
            resolved_bpel = raw_bpel
        else:
            resolved_bpel = DSV41_EXPERT_MXFP4_BYTES

    # Schema 2b: attached full per-layer histogram under routing.layer_remote_expert_counts.
    hist = routing.get("layer_remote_expert_counts")
    if isinstance(hist, list) and hist:
        return optimize_elastic_shadow_allocation(
            hist,
            total_slots=total_slots,
            max_shadow_vram_mib=max_shadow_vram_mib,
            max_per_layer=max_per_layer,
            total_vram_mib=total_vram_mib,
            base_weights_mib=base_weights_mib,
            min_kv_headroom_mib=min_kv_headroom_mib,
            bytes_per_expert_layer=resolved_bpel,
            label=label,
        )

    # Schema 1: real live Ember /health JSON (`shadow_oracle.rs::ShadowOracleCurve::to_json`).
    oracle_curve = routing.get("oracle_curve")
    if not isinstance(oracle_curve, dict):
        raise ValueError(
            "health payload missing 'dual_mode.shadow_eplb.routing.oracle_curve' "
            "and 'layer_remote_expert_counts'"
        )
    base_alloc = oracle_curve.get("elastic_active_k_layer_alloc")
    if not isinstance(base_alloc, list) or not base_alloc:
        raise ValueError(
            "health payload missing non-empty "
            "'dual_mode.shadow_eplb.routing.oracle_curve.elastic_active_k_layer_alloc'"
        )

    _validate_positive_int(max_per_layer, "max_per_layer")
    if max_per_layer > MAX_ELASTIC_CAP_V3:
        raise ValueError(f"max_per_layer {max_per_layer} exceeds v3 ceiling {MAX_ELASTIC_CAP_V3}")
    num_layers = len(base_alloc)
    slot_budget, tv, bw = _resolve_slot_budget(
        num_layers=num_layers,
        total_slots=total_slots,
        max_shadow_vram_mib=max_shadow_vram_mib,
        total_vram_mib=total_vram_mib,
        base_weights_mib=base_weights_mib,
        min_kv_headroom_mib=min_kv_headroom_mib,
        bytes_per_expert_layer=resolved_bpel,
    )
    active_count = sum(1 for w in base_alloc if isinstance(w, int) and not isinstance(w, bool) and w > 0)
    clamped_budget = min(slot_budget, active_count * max_per_layer)
    alloc = _apportion_layer_weights(base_alloc, clamped_budget, max_per_layer=max_per_layer)
    used_slots = sum(alloc)
    vram_bytes = shadow_vram_bytes_for_slots(
        used_slots,
        num_layers=num_layers,
        bytes_per_expert_layer=resolved_bpel,
    )
    vram_mib = vram_bytes / (1024.0 * 1024.0)
    remaining_kv_mib = max(0.0, tv - bw - vram_mib)

    raw_remote = routing.get("remote_routed_tokens", 0)
    raw_hits = routing.get("shadow_hit_tokens", 0)
    remote_tokens = raw_remote if (isinstance(raw_remote, int) and not isinstance(raw_remote, bool) and raw_remote >= 0) else 0
    hit_tokens = raw_hits if (isinstance(raw_hits, int) and not isinstance(raw_hits, bool) and raw_hits >= 0) else 0
    observed_ratio = hit_tokens / remote_tokens if remote_tokens > 0 else 0.0

    # Extract observed elastic-vs-uniform gain bps at the closest reported K_avg if present.
    gain_bps = 0
    uniform_ratio = observed_ratio
    e_bps_map = oracle_curve.get("elastic_bps")
    u_bps_map = oracle_curve.get("uniform_bps")
    if isinstance(e_bps_map, dict) and isinstance(u_bps_map, dict):
        avg_k = round(used_slots / num_layers)
        key = f"k{avg_k}"
        if key in e_bps_map and key in u_bps_map:
            eb, ub = e_bps_map[key], u_bps_map[key]
            if isinstance(eb, int) and isinstance(ub, int):
                observed_ratio = eb / 10_000.0
                uniform_ratio = ub / 10_000.0
                gain_bps = eb - ub

    return ElasticShadowPlan(
        layer_budgets=alloc,
        total_slots=used_slots,
        active_layers=sum(1 for k in alloc if k > 0),
        zero_slot_layers=sum(1 for k in alloc if k == 0),
        max_layer_k=max(alloc) if alloc else 0,
        average_k=used_slots / num_layers,
        bytes_per_expert_layer=resolved_bpel,
        shadow_vram_bytes=vram_bytes,
        shadow_vram_mib=vram_mib,
        remaining_kv_vram_mib=remaining_kv_mib,
        deflected_remote_tokens=hit_tokens,
        total_remote_tokens=remote_tokens,
        deflection_ratio=observed_ratio,
        uniform_deflection_ratio=uniform_ratio,
        deflection_gain_bps_vs_uniform=gain_bps,
        profile_sha256=_profile_sha256(alloc, label),
        source_mode="oracle_curve_alloc",
    )

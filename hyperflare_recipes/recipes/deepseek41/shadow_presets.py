# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Canonical elastic per-layer EP shadow-expert presets for DeepSeek V4.1 Flash.

DeepSeek V4.1 Flash has 40 main MoE layers and 384 routed experts per layer. Under
DP-EP with elastic shadow budgets, each layer ``l`` replicates ``K_l`` hot remote
experts into local shadow slots, with ``K_l`` in ``[0, 16]`` and a per-rank shadow
weight cost proportional to ``sum(K_l)``. This module holds the measured 40-layer
allocation vector and derives deterministic average-K presets from it for
``--ep-shadow-profile`` or the ``--ep-shadow-layer-experts`` flag.

The measured vector is the ``k2`` allocation (average ``K=2``, 80 slots over 40
layers) recorded by the v0.4.0 reference export receipts in
``ep-shadow-auto-2661/health-post-c128.json`` at
``dual_mode.shadow_eplb.routing.oracle_curve.elastic_active_k_layer_alloc``. It
is zero on the six cold late layers (L30, L31, L33, L35, L38, L39), keeping
their shadow VRAM at zero. The same receipt records modeled remote-selection
deflection of 11.05% at average ``K=2`` and 17.64% at ``K=4``; the ``K=6`` and
``K=8`` vectors below are deterministic proportional apportionments of the same
measured vector under the 16-slot per-layer cap, and their deflection is not a
separately measured quantity.

All functions in this module use only the Python standard library so recipe
configuration and manifest code can import the presets without loading torch,
FlashInfer, or Ignition.
"""

from __future__ import annotations

import hashlib
import json
from types import MappingProxyType

NUM_LAYERS = 40
MAX_ELASTIC_SHADOW_EXPERTS = 16

MEASURED_PRESET = "k2"
MEASURED_SOURCE = (
    "ep-shadow-auto-2661/health-post-c128.json:"
    "dual_mode.shadow_eplb.routing.oracle_curve.elastic_active_k_layer_alloc"
)

# Exact measured 40-layer vector (sum 80, average K=2), zero on cold late layers.
MEASURED_ELASTIC_K2_BUDGETS = (
    2, 1, 3, 7, 3, 3, 4, 5, 5, 3, 4, 4, 1, 2, 3, 3, 4, 4, 2, 1,
    1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0,
)

PRESET_NAMES = ("k2", "k4", "k6", "k8")
PRESET_AVERAGE_K = MappingProxyType({"k2": 2, "k4": 4, "k6": 6, "k8": 8})


def _normalize_preset_name(name: object) -> str:
    if not isinstance(name, str):
        raise ValueError(
            f"elastic shadow preset name must be one of {PRESET_NAMES}, got {name!r}"
        )
    canonical = name.strip().lower()
    if canonical not in PRESET_AVERAGE_K:
        raise ValueError(
            f"unknown elastic shadow preset {name!r}; expected one of {PRESET_NAMES}"
        )
    return canonical


def _validate_num_layers(num_layers: object) -> None:
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers != NUM_LAYERS:
        raise ValueError(
            f"elastic shadow presets define {NUM_LAYERS} layers for DeepSeek V4.1 Flash, "
            f"got num_layers={num_layers!r}"
        )


def _validate_max_per_layer(max_per_layer: object) -> int:
    if isinstance(max_per_layer, bool) or not isinstance(max_per_layer, int) or max_per_layer <= 0:
        raise ValueError(
            f"max_per_layer must be a positive integer, got {max_per_layer!r}"
        )
    return min(max_per_layer, MAX_ELASTIC_SHADOW_EXPERTS)


def _scale_measured_budgets(
    base: tuple[int, ...],
    target_average: int,
    *,
    cap: int,
) -> tuple[int, ...]:
    """Apportion ``target_average * len(base)`` slots proportional to ``base`` under ``cap``.

    Zero layers remain zero. Layers whose proportional quota exceeds ``cap`` are
    pinned at ``cap`` and the remaining quota is reapportioned among the other
    active layers. Integer slots are assigned by largest remainder, breaking
    ties toward lower layer indices, so the result is deterministic and sums
    exactly to ``target_average * len(base)``.
    """
    layer_count = len(base)
    target_total = target_average * layer_count
    active = [layer for layer, budget in enumerate(base) if budget > 0]
    if target_total > len(active) * cap:
        raise ValueError(
            f"average K={target_average} over {layer_count} layers needs {target_total} slots, "
            f"exceeding {len(active)} active layers at max_per_layer={cap}"
        )
    if target_total == sum(base):
        return tuple(base)
    allocation = [0] * layer_count
    remaining = target_total
    active_set = set(active)
    while active_set:
        active_layers = sorted(active_set)
        weight_sum = sum(base[layer] for layer in active_layers)
        pinned = [
            layer
            for layer in active_layers
            if remaining * base[layer] > cap * weight_sum
        ]
        if not pinned:
            break
        for layer in pinned:
            allocation[layer] = cap
            remaining -= cap
            active_set.remove(layer)
    if active_set:
        active_layers = sorted(active_set)
        weight_sum = sum(base[layer] for layer in active_layers)
        remainders: list[tuple[int, int]] = []
        assigned = 0
        for layer in active_layers:
            numerator = remaining * base[layer]
            floor_slots = numerator // weight_sum
            allocation[layer] = floor_slots
            assigned += floor_slots
            remainders.append((numerator % weight_sum, layer))
        leftover = remaining - assigned
        remainders.sort(key=lambda item: (-item[0], item[1]))
        for _, layer in remainders[:leftover]:
            if allocation[layer] >= cap:
                raise ValueError(
                    f"cannot apportion average K={target_average} under max_per_layer={cap}"
                )
            allocation[layer] += 1
    if sum(allocation) != target_total:
        raise AssertionError(
            f"elastic shadow preset apportionment produced {sum(allocation)} slots, "
            f"expected {target_total}"
        )
    return tuple(allocation)


ELASTIC_SHADOW_PRESETS = MappingProxyType(
    {
        preset: _scale_measured_budgets(
            MEASURED_ELASTIC_K2_BUDGETS,
            average_k,
            cap=MAX_ELASTIC_SHADOW_EXPERTS,
        )
        for preset, average_k in PRESET_AVERAGE_K.items()
    }
)


def preset_average_k(name: str) -> int:
    """Return the declared average slots per layer for a validated preset name."""
    return PRESET_AVERAGE_K[_normalize_preset_name(name)]


def preset_layer_budgets(
    name: str,
    *,
    num_layers: int = NUM_LAYERS,
    max_per_layer: int = MAX_ELASTIC_SHADOW_EXPERTS,
) -> tuple[int, ...]:
    """Return the immutable per-layer shadow slot budgets for ``name``.

    ``name`` is one of ``PRESET_NAMES`` (``k2``, ``k4``, ``k6``, ``k8``).
    ``num_layers`` must match the 40-layer DeepSeek V4.1 geometry. ``max_per_layer``
    is an upper bound: values above the 16-slot elastic contract cap still enforce
    16, and values below the preset's hottest layer budget fail closed because the
    preset's published allocation cannot be silently rescaled.
    """
    canonical = _normalize_preset_name(name)
    _validate_num_layers(num_layers)
    effective_cap = _validate_max_per_layer(max_per_layer)
    budgets = ELASTIC_SHADOW_PRESETS[canonical]
    peak = max(budgets)
    if peak > effective_cap:
        raise ValueError(
            f"elastic shadow preset {canonical!r} requires {peak} shadow slots on its hottest "
            f"layer, exceeding max_per_layer ({max_per_layer})"
        )
    return budgets


def preset_profile(
    name: str,
    *,
    num_layers: int = NUM_LAYERS,
    max_per_layer: int = MAX_ELASTIC_SHADOW_EXPERTS,
) -> dict[str, object]:
    """Return the canonical JSON-serializable profile for a preset.

    The returned dictionary is a fresh object safe to mutate. Its ``shadow_experts``
    list is accepted by the ``--ep-shadow-profile`` parser, and the remaining keys
    identify the preset and its totals for manifest hashing and auditability.
    """
    canonical = _normalize_preset_name(name)
    budgets = preset_layer_budgets(
        canonical,
        num_layers=num_layers,
        max_per_layer=max_per_layer,
    )
    return {
        "schema": "deepseek41.elastic-shadow-preset.v1",
        "preset": canonical,
        "average_k": PRESET_AVERAGE_K[canonical],
        "num_layers": NUM_LAYERS,
        "total_slots": sum(budgets),
        "max_layer_k": max(budgets),
        "shadow_experts": list(budgets),
    }


def preset_profile_json(
    name: str,
    *,
    num_layers: int = NUM_LAYERS,
    max_per_layer: int = MAX_ELASTIC_SHADOW_EXPERTS,
    indent: int | None = None,
) -> str:
    """Serialize ``preset_profile`` deterministically with sorted keys and trailing newline."""
    profile = preset_profile(
        name,
        num_layers=num_layers,
        max_per_layer=max_per_layer,
    )
    if indent is None:
        rendered = json.dumps(profile, sort_keys=True, separators=(",", ":"))
    else:
        rendered = json.dumps(profile, sort_keys=True, indent=indent)
    return rendered + "\n"


def preset_profile_sha256(
    name: str,
    *,
    num_layers: int = NUM_LAYERS,
    max_per_layer: int = MAX_ELASTIC_SHADOW_EXPERTS,
) -> str:
    """Return the SHA-256 hex digest of the compact canonical profile JSON bytes."""
    return hashlib.sha256(
        preset_profile_json(
            name,
            num_layers=num_layers,
            max_per_layer=max_per_layer,
        ).encode("utf-8")
    ).hexdigest()

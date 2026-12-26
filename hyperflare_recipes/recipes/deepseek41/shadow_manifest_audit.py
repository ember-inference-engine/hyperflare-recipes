# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Audit exported DeepSeek V4.1 EP shadow metadata against the elastic CSF contract.

The audit consumes serialized ``parallelism`` metadata or manifest parameter
declarations from an exported core (including ``PreparationManifest`` JSON
``parameters`` entries with ``key``/``value`` typed protobuf-JSON values, legacy
``name``/``value`` entries, and plain mappings) and verifies the contract
consumed by Ember's EP shadow runtime:

* ``ep_shadow_experts`` is the per-layer admission cap in ``[0, 64]``; zero
  disables shadow experts and must not carry stale shadow metadata.
* Optional ``ep_shadow_layer_experts`` is the 40-layer elastic budget vector
  with entries in ``[0, ep_shadow_experts]`` and at least one active slot.
  The cap itself cannot exceed 16 for elastic budgets. A zero layer allocates
  no shadow map or CSF sub-arena.
* A CSF shadow export carries signed ``ep_shadow_csf_w13_record_capacity`` and
  ``ep_shadow_csf_w2_record_capacity`` lists matching the 40 layer budgets:
  zero on ``K_l=0`` layers and positive multiples of 16 (at least 16) on
  active layers. Missing capacities are the ``static_only_reason`` condition
  that forces Ember's runtime header-inference fallback.
* Preset or explicit elastic-vector exports carry a canonical 64-digit
  ``ep_shadow_profile_sha256``; a preset identity also carries the resolved
  layer vector.

The module uses only the Python standard library so offline package audits
run without torch, b12x, or ignition installed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
import hashlib
import json
import math
import re
import sys
from typing import Any, TypeGuard

from .shadow_presets import (
    ELASTIC_SHADOW_PRESETS,
    MAX_ELASTIC_SHADOW_EXPERTS as MAX_ELASTIC_EP_SHADOW_EXPERTS,
    NUM_LAYERS as DEFAULT_NUM_LAYERS,
    preset_profile_sha256,
)

MAX_EP_SHADOW_EXPERTS = 64
CSF_CAPACITY_KEYS = ("ep_shadow_csf_w13_record_capacity", "ep_shadow_csf_w2_record_capacity")
CSF_QUANTIZATIONS = frozenset({"mxfp4", "nvfp4"})
_SHADOW_METADATA_KEYS = frozenset({
    "ep_shadow_selection", "ep_shadow_profile_sha256", "ep_shadow_layer_experts",
    "ep_shadow_layer_experts_preset", "ep_shadow_csf_w13_record_capacity",
    "ep_shadow_csf_w2_record_capacity", "ep_shadow_csf_quantization",
})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TARGET_WEIGHT_SCOPES = ("target_weight", "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT")


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_vector(value: object) -> TypeGuard[Sequence[Any]]:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray, memoryview, Mapping, Set)
    )


def _same_declaration(left: object, right: object) -> bool:
    # Python equality alone aliases true with 1, including inside arrays.
    if _is_vector(left) and _is_vector(right):
        return len(left) == len(right) and all(
            type(a) is type(b) and a == b for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


_MAX_VALUE_DEPTH = 128


def _unwrap_proto_value(value: object, depth: int = 0) -> object:
    """Decode one protobuf-JSON ``Value`` wrapper into its plain Python value."""
    if depth > _MAX_VALUE_DEPTH:
        raise ValueError(f"shadow parameter value nesting exceeds {_MAX_VALUE_DEPTH} levels")
    if not isinstance(value, Mapping):
        return value
    if len(value) != 1:
        raise ValueError("expected exactly one shadow parameter value tag")
    key, inner = next(iter(value.items()))
    if key in ("bool_value", "boolValue") and type(inner) is bool:
        return inner
    if key in ("uint_value", "uintValue", "int_value", "intValue") and _is_int(inner):
        return inner
    if key in ("string_value", "stringValue") and isinstance(inner, str):
        return inner
    if key in ("null_value", "nullValue") and inner is None:
        return None
    if (key in ("list_value", "listValue") and isinstance(inner, Mapping)
            and inner.keys() == {"values"} and _is_vector(inner["values"])):
        return [_unwrap_proto_value(item, depth + 1) for item in inner["values"]]
    raise ValueError(f"invalid shadow parameter value for {key!r}")


def _as_metadata_mapping(payload: Mapping[str, Any], issues: list[str], *, include_topology=False) -> dict[str, Any]:
    """Collect each shadow field without letting one representation mask another."""
    if not isinstance(payload, Mapping):
        raise ValueError("shadow manifest payload must be a JSON object")
    metadata = {}
    fields = _SHADOW_METADATA_KEYS | {"expert_scale_compression", "ep_shadow_experts", "dp_ep"}
    if include_topology:
        fields |= {"ep_world_size", "ep_expert_layout"}

    def collect(source, path):
        if not isinstance(source, Mapping):
            raise ValueError(f"{path} must be an object")
        for key in sorted(fields.intersection(source)):
            value = source[key]
            if key == "expert_scale_compression" and isinstance(value, Mapping) and "encoding" in value:
                if len(value) != 1 or not isinstance(value["encoding"], (str, type(None))):
                    raise ValueError("expected only a string or null expert scale encoding")
                value = value["encoding"]
            value = _unwrap_proto_value(value)
            if key in metadata and not _same_declaration(metadata[key], value):
                issues.append(f"{path}.{key} conflicts with another declaration")
            else:
                metadata[key] = value

    sources = [("root", payload)]
    for key in ("parallelism", "parallelism_ep_shadow", "parameters"):
        if key in payload:
            sources.append((key, payload[key]))
    preparation = payload.get("preparation")
    if isinstance(preparation, Mapping) and "parameters" in preparation:
        sources.append(("preparation.parameters", preparation["parameters"]))

    for path, source in sources:
        if path in ("parameters", "preparation.parameters") and isinstance(source, list):
            entries = {}
            for item in source:
                if not isinstance(item, Mapping) or "value" not in item:
                    raise ValueError("parameters entries must be objects with a string key/name and value")
                name = item.get("key", item.get("name"))
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("parameters entries require a nonempty string key or name")
                if "name" in item and item["name"] != name:
                    raise ValueError("parameters entry key and name disagree")
                if name not in fields and name != "ep_shadow":
                    continue
                if "scope" in item:
                    scope = item["scope"]
                    if name == "dp_ep":
                        if scope not in ("deployment", "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT") and not (
                            _is_int(scope) and scope == 1
                        ):
                            issues.append(f"{path}.{name} requires deployment scope")
                    elif scope not in _TARGET_WEIGHT_SCOPES and not (_is_int(scope) and scope == 3):
                        issues.append(f"{path}.{name} requires target_weight scope")
                if name in entries:
                    issues.append(f"duplicate parameter {name}")
                entries[name] = item["value"]
            source = entries
        collect(source, path)
        if "ep_shadow" in source:
            collect(source["ep_shadow"], f"{path}.ep_shadow")
    return metadata


def _validate_layer_budgets(
    raw: Any,
    *,
    num_layers: int,
    shadow_experts: int,
    issues: list[str],
) -> tuple[int, ...] | None:
    if not _is_vector(raw):
        issues.append("ep_shadow_layer_experts must be a list of per-layer integers")
        return None
    if len(raw) != num_layers:
        issues.append(
            f"ep_shadow_layer_experts has {len(raw)} layers; expected {num_layers}"
        )
        return None
    budgets: list[int] = []
    valid = True
    for layer, value in enumerate(raw):
        if not _is_int(value):
            issues.append(
                f"ep_shadow_layer_experts[{layer}] must be an integer, got {value!r}"
            )
            valid = False
            continue
        if value < 0:
            issues.append(f"ep_shadow_layer_experts[{layer}] ({value}) must be non-negative")
            valid = False
        if value > MAX_ELASTIC_EP_SHADOW_EXPERTS:
            issues.append(
                f"ep_shadow_layer_experts[{layer}] ({value}) exceeds elastic maximum "
                f"{MAX_ELASTIC_EP_SHADOW_EXPERTS}"
            )
            valid = False
        if value > shadow_experts:
            issues.append(
                f"ep_shadow_layer_experts[{layer}] ({value}) exceeds ep_shadow_experts "
                f"({shadow_experts})"
            )
            valid = False
        budgets.append(value)
    if valid and not any(budgets):
        issues.append("ep_shadow_layer_experts must allocate at least one shadow slot")
        valid = False
    return tuple(budgets) if valid else None


def _validate_capacity_list(
    raw: Any,
    *,
    key: str,
    budgets: tuple[int, ...] | None,
    num_layers: int,
    issues: list[str],
) -> tuple[int, ...] | None:
    if not _is_vector(raw):
        issues.append(f"{key} must be a list of {num_layers} aligned integers")
        return None
    if len(raw) != num_layers:
        issues.append(f"{key} has {len(raw)} layers; expected {num_layers}")
        return None
    caps: list[int] = []
    valid = True
    for layer, value in enumerate(raw):
        if not _is_int(value) or not 0 <= value < 2**32:
            issues.append(f"{key}[{layer}] must be an unsigned 32-bit integer, got {value!r}")
            valid = False
            continue
        if budgets is not None:
            if budgets[layer] == 0:
                if value != 0:
                    issues.append(
                        f"{key}[{layer}] ({value}) must be 0 for a K_l=0 shadow layer"
                    )
                    valid = False
            elif value < 16 or value % 16 != 0:
                issues.append(
                    f"{key}[{layer}] ({value}) must be >= 16 and divisible by 16 "
                    "for an active shadow layer"
                )
                valid = False
        caps.append(value)
    return tuple(caps) if valid else None


@dataclass(frozen=True)
class ShadowManifestAudit:
    """Result of auditing one exported DeepSeek V4.1 shadow manifest."""

    shadow_experts: int | None
    layer_budgets: tuple[int, ...] | None
    preset: str | None
    profile_sha256: str | None
    csf: bool
    active_layers: tuple[int, ...]
    zero_layers: tuple[int, ...]
    capacities: Mapping[str, tuple[int, ...] | None]
    issues: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "issues": list(self.issues),
            "shadow_experts": self.shadow_experts,
            "layer_budgets": None if self.layer_budgets is None else list(self.layer_budgets),
            "active_layers": list(self.active_layers),
            "zero_layers": list(self.zero_layers),
            "csf": self.csf,
            "profile_sha256": self.profile_sha256,
            "preset": self.preset,
            "capacities": {
                key: None if value is None else list(value)
                for key, value in self.capacities.items()
            },
        }


def _profile_layers(raw, count):
    if isinstance(raw, list) and len(raw) == count:
        return raw
    if isinstance(raw, dict) and len(raw) == count:
        layers = {int(key): value for key, value in raw.items()}
        if len(layers) == count and all(0 <= index < count for index in layers):
            return [layers[index] for index in range(count)]
    raise ValueError(f"profile must cover each of {count} layers exactly once")


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate JSON field {key}")
        fields[key] = value
    return fields


def _is_budget_only_profile(profile):
    """Return True for a decoded profile with only shadow_experts budgets and no routing rows."""
    if (
        not isinstance(profile, dict)
        or "shadow_experts" not in profile
        or not isinstance(profile["shadow_experts"], (list, dict))
    ):
        return False
    if any(key in profile for key in ("counts", "expert_ids", "layers", "rank_expert_ids")):
        return False
    for key in profile:
        if key == "shadow_experts":
            continue
        try:
            int(key)
        except (TypeError, ValueError):
            continue
        return False
    return True


def _finite_number(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {token}")
    return value


def load_shadow_json(text):
    try:
        return json.loads(text, object_pairs_hook=_unique_fields,
                          parse_float=_finite_number, parse_constant=_finite_number)
    except RecursionError as exc:
        raise ValueError("shadow JSON nested too deeply") from exc


def _check_profile(raw, num_layers, cap, preset, budgets, issues, world, layout):
    """Match the routing rows or budget-only vector consumed by weights.load_ep_shadow_profile."""
    profile = load_shadow_json(raw.decode("utf-8"))
    if _is_budget_only_profile(profile):
        if preset is not None:
            issues.append("profile shadow_experts cannot be combined with a named preset")
        vector = _validate_layer_budgets(
            _profile_layers(profile["shadow_experts"], num_layers),
            num_layers=num_layers,
            shadow_experts=cap,
            issues=issues,
        )
        if vector != budgets:
            issues.append("profile shadow_experts differs from ep_shadow_layer_experts")
        return
    schemas = ("counts", "layers", "expert_ids", "rank_expert_ids")
    keys = [key for key in schemas if isinstance(profile, dict) and key in profile]
    if len(keys) > 1:
        raise ValueError("profile must use only one routing schema")
    mode = keys[0] if keys else "counts"
    if mode == "rank_expert_ids" and (
        world is None or not _is_int(profile.get("world_size")) or profile["world_size"] != world
        or profile.get("expert_layout") != layout
    ):
        raise ValueError("rank_expert_ids requires matching export world size and expert layout")

    def owner(expert):
        return expert % world if layout == "interleaved" else expert // (384 // world)

    def validate_ids(ids):
        if any(type(item) is not int or not 0 <= item < 384 for item in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"profile layer {index}: expected unique expert IDs in 0..383")

    rows = _profile_layers(profile[mode] if keys else profile, num_layers)
    for index, row in enumerate(rows):
        if not isinstance(row, list):
            raise ValueError(f"profile layer {index}: expected a list")
        if mode == "rank_expert_ids":
            slots = budgets[index] if budgets is not None else cap
            if len(row) != world:
                raise ValueError(f"profile layer {index}: expected {world} rank lists")
            for source, ids in enumerate(row):
                if not isinstance(ids, list) or len(ids) != slots:
                    raise ValueError(f"profile layer {index} rank {source}: expected {slots} slots")
                validate_ids(ids)
                if any(owner(expert) == source for expert in ids):
                    issues.append(f"profile layer {index} rank {source}: native expert in remote bank")
            continue
        if mode == "expert_ids":
            validate_ids(row)
        elif len(row) != 384 or any(type(n) not in (int, float) or not 0 <= n <= sys.float_info.max for n in row):
            raise ValueError(f"profile layer {index}: expected 384 finite nonnegative counts")
        if budgets is not None and not budgets[index]:
            continue
        candidates = iter(row) if mode == "expert_ids" else (i for i, count in enumerate(row) if count > 0)
        first = next(candidates, None)
        if first is None:
            issues.append(f"profile layer {index}: no active experts")
        elif world is not None:
            # Every rank has a remote choice iff at least two owners are represented.
            rank = owner(first)
            if not any(owner(expert) != rank for expert in candidates):
                issues.append(f"profile layer {index}: no remote expert for rank {rank}")
    if isinstance(profile, dict) and "shadow_experts" in profile:
        if preset is not None:
            issues.append("profile shadow_experts cannot be combined with a named preset")
        vector = _validate_layer_budgets(_profile_layers(profile["shadow_experts"], num_layers),
                                         num_layers=num_layers, shadow_experts=cap, issues=issues)
        if vector != budgets:
            issues.append("profile shadow_experts differs from ep_shadow_layer_experts")
    elif preset is None and budgets is not None:
        issues.append("profile lacks the exported layer budgets")


def audit_shadow_manifest(
    payload: Mapping[str, Any],
    *,
    num_layers: int = DEFAULT_NUM_LAYERS,
    require_csf_capacities: bool | None = None,
    profile_bytes: bytes | None = None,
    world_size: int | None = None,
    expert_layout: str | None = None,
) -> ShadowManifestAudit:
    """Validate exported shadow metadata and return a machine-readable audit report."""
    if type(num_layers) is not int or num_layers <= 0:
        raise ValueError(f"num_layers must be a positive integer, got {num_layers!r}")
    issues: list[str] = []
    if profile_bytes is None and (world_size is not None or expert_layout is not None):
        raise ValueError("profile topology requires original profile bytes")
    metadata = _as_metadata_mapping(payload, issues, include_topology=profile_bytes is not None)

    if "ep_shadow_experts" not in metadata:
        raw_shadow = 0
    else:
        raw_shadow = metadata["ep_shadow_experts"]
    shadow_experts: int | None
    if not _is_int(raw_shadow):
        issues.append(
            f"ep_shadow_experts must be an integer in [0, {MAX_EP_SHADOW_EXPERTS}], "
            f"got {raw_shadow!r}"
        )
        shadow_experts = None
    elif not 0 <= raw_shadow <= MAX_EP_SHADOW_EXPERTS:
        issues.append(
            f"ep_shadow_experts ({raw_shadow}) must be in [0, {MAX_EP_SHADOW_EXPERTS}]"
        )
        shadow_experts = None
    else:
        shadow_experts = raw_shadow

    if "dp_ep" in metadata and type(metadata["dp_ep"]) is not bool:
        issues.append("dp_ep must be a boolean")
    if shadow_experts:
        if metadata.get("dp_ep") is False:
            issues.append("active shadow experts require dp_ep=true")
        if num_layers != DEFAULT_NUM_LAYERS:
            issues.append(f"active DeepSeek V4.1 shadow exports require {DEFAULT_NUM_LAYERS} layers")
    stale_keys = sorted(key for key in _SHADOW_METADATA_KEYS if key in metadata)
    if shadow_experts == 0 and stale_keys:
        issues.append(
            "shadow metadata is present for a disabled export (ep_shadow_experts=0): "
            + ", ".join(stale_keys)
        )
    if (shadow_experts == 0 and stale_keys) or (shadow_experts and num_layers != DEFAULT_NUM_LAYERS):
        return ShadowManifestAudit(
            shadow_experts=shadow_experts,
            layer_budgets=None,
            preset=None,
            profile_sha256=None,
            csf=False,
            active_layers=(),
            zero_layers=(),
            capacities={key: None for key in CSF_CAPACITY_KEYS},
            issues=tuple(issues),
        )

    layer_budgets: tuple[int, ...] | None = None
    effective_budgets: tuple[int, ...] | None = None
    if shadow_experts is not None and shadow_experts > 0:
        effective_budgets = (shadow_experts,) * num_layers
        if "ep_shadow_layer_experts" in metadata:
            if shadow_experts > MAX_ELASTIC_EP_SHADOW_EXPERTS:
                issues.append(
                    f"ep_shadow_layer_experts requires ep_shadow_experts <= {MAX_ELASTIC_EP_SHADOW_EXPERTS}"
                )
            layer_budgets = _validate_layer_budgets(
                metadata["ep_shadow_layer_experts"],
                num_layers=num_layers,
                shadow_experts=shadow_experts,
                issues=issues,
            )
            if layer_budgets is not None:
                effective_budgets = layer_budgets

    preset_raw = metadata.get("ep_shadow_layer_experts_preset")
    preset: str | None = None
    if preset_raw is not None:
        if not isinstance(preset_raw, str) or preset_raw not in ELASTIC_SHADOW_PRESETS:
            issues.append(f"unknown ep_shadow_layer_experts_preset: {preset_raw!r}")
        else:
            preset = preset_raw
            if "ep_shadow_layer_experts" not in metadata:
                issues.append("ep_shadow_layer_experts_preset requires ep_shadow_layer_experts")
            elif layer_budgets is not None and layer_budgets != ELASTIC_SHADOW_PRESETS[preset]:
                issues.append(f"ep_shadow_layer_experts does not match preset {preset}")

    hash_raw = metadata.get("ep_shadow_profile_sha256")
    profile_sha256: str | None = None
    if hash_raw is not None:
        if not isinstance(hash_raw, str) or _SHA256_RE.fullmatch(hash_raw) is None:
            issues.append(
                "ep_shadow_profile_sha256 must be 64 lowercase hexadecimal characters"
            )
        else:
            profile_sha256 = hash_raw
    selection = metadata.get("ep_shadow_selection")
    if "ep_shadow_selection" in metadata and selection not in ("router_correction_bias", "profile"):
        issues.append(f"ep_shadow_selection must be 'router_correction_bias' or 'profile', got {selection!r}")
    elif selection is None and (hash_raw is not None or "ep_shadow_layer_experts" in metadata):
        issues.append("a profile digest or layer vector requires explicit ep_shadow_selection")
    elif selection == "router_correction_bias" and hash_raw is not None and "ep_shadow_layer_experts" not in metadata:
        issues.append("router_correction_bias with ep_shadow_profile_sha256 requires ep_shadow_layer_experts")
    if preset is not None and selection == "router_correction_bias" and profile_sha256 != preset_profile_sha256(preset):
        issues.append("ep_shadow_profile_sha256 does not match the canonical preset")
    if profile_bytes is not None:
        if not shadow_experts:
            issues.append("external profile evidence requires active profile selection")
        else:
            profile_payload = load_shadow_json(profile_bytes.decode("utf-8"))
            budget_only_profile = _is_budget_only_profile(profile_payload)
            expected_selection = (
                "router_correction_bias" if budget_only_profile else "profile"
            )
            if selection != expected_selection:
                issues.append(
                    "budget-only profile requires router_correction_bias selection"
                    if budget_only_profile
                    else "external routing evidence requires active profile selection"
                )
            if hashlib.sha256(profile_bytes).hexdigest() != profile_sha256:
                issues.append("routing profile bytes differ from ep_shadow_profile_sha256")
            else:
                for key, requested in (("ep_world_size", world_size), ("ep_expert_layout", expert_layout)):
                    if requested is not None and key in metadata and not _same_declaration(metadata[key], requested):
                        issues.append(f"{key} conflicts with requested profile topology")
                world = metadata.get("ep_world_size", world_size)
                layout = metadata.get("ep_expert_layout", expert_layout if expert_layout is not None else "interleaved")
                if world is not None and (not _is_int(world) or world < 2 or 384 % world):
                    raise ValueError("profile world size must divide 384 and exceed one")
                if layout not in ("interleaved", "contiguous") or (expert_layout is not None and world is None):
                    raise ValueError("expected profile world size and interleaved or contiguous layout")
                _check_profile(profile_bytes, num_layers, shadow_experts, preset, layer_budgets, issues, world, layout)
    if shadow_experts is not None and shadow_experts > 0 and profile_sha256 is None:
        if selection == "profile" or "ep_shadow_layer_experts" in metadata or preset is not None:
            issues.append(
                "ep_shadow_profile_sha256 is required for profile, preset or elastic-vector shadow exports"
            )

    # Omission uses the recipe default. Explicit null denotes native scales.
    encoding = metadata.get("expert_scale_compression", "csf")
    if encoding not in ("csf", "native", "none", None):
        issues.append(f"unknown expert_scale_compression: {encoding!r}")
    csf = encoding == "csf"
    if require_csf_capacities is not None:
        if "expert_scale_compression" in metadata and csf != require_csf_capacities:
            issues.append("requested CSF mode conflicts with explicit expert_scale_compression")
        csf = require_csf_capacities
    quantization = metadata.get("ep_shadow_csf_quantization")
    if quantization is not None:
        if not csf:
            issues.append("stale ep_shadow_csf_quantization for non-CSF shadow export")
        if not isinstance(quantization, str) or quantization not in CSF_QUANTIZATIONS:
            issues.append(
                "ep_shadow_csf_quantization must be one of "
                f"{sorted(CSF_QUANTIZATIONS)}, got {quantization!r}"
            )

    capacities: dict[str, tuple[int, ...] | None] = {
        key: None for key in CSF_CAPACITY_KEYS
    }
    if shadow_experts is not None and shadow_experts > 0:
        if csf:
            for key in CSF_CAPACITY_KEYS:
                if key not in metadata or metadata[key] is None:
                    issues.append(
                        f"missing signed {key}; exported CSF shadow metadata would fall "
                        "back to runtime header inference"
                    )
                    continue
                caps = _validate_capacity_list(
                    metadata[key],
                    key=key,
                    budgets=layer_budgets if "ep_shadow_layer_experts" in metadata else effective_budgets,
                    num_layers=num_layers,
                    issues=issues,
                )
                capacities[key] = caps
        else:
            for key in CSF_CAPACITY_KEYS:
                if key in metadata and metadata[key] is not None:
                    issues.append(
                        f"stale {key} present for non-CSF shadow export "
                        f"(expert_scale_compression={encoding!r})"
                    )

    if not csf:
        capacities = {key: None for key in CSF_CAPACITY_KEYS}
    active_layers: tuple[int, ...] = ()
    zero_layers: tuple[int, ...] = ()
    if effective_budgets is not None:
        active_layers = tuple(layer for layer, budget in enumerate(effective_budgets) if budget > 0)
        zero_layers = tuple(layer for layer, budget in enumerate(effective_budgets) if budget == 0)
    return ShadowManifestAudit(
        shadow_experts=shadow_experts,
        layer_budgets=layer_budgets,
        preset=preset,
        profile_sha256=profile_sha256,
        csf=csf,
        active_layers=active_layers,
        zero_layers=zero_layers,
        capacities=capacities,
        issues=tuple(issues),
    )

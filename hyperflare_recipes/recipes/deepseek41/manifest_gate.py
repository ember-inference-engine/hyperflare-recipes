# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pre-pack completeness audit for DeepSeek V4.1 export manifest parameters.

The audit maps active DeepSeek V4.1 export CLI flags to the non-null, typed
``PreparationManifest`` contract keys that Ember consumes. Run it on exported
metadata before accepting a package. It does not hook the live exporter.

The module uses only the Python standard library. It composes with
``audit_shadow_manifest`` for shadow vector, digest and CSF capacity checks, and it
does not replace ``deepseek41_lossless_preflight.py`` (lossy-policy detection) or
``deepseek41_shadow_manifest_audit.py`` (post-export shadow audit).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, TypeGuard

from . import export_inputs_audit
from .prefill_dma import PREFILL_DMA_CODECS
from .shadow_manifest_audit import DEFAULT_NUM_LAYERS, audit_shadow_manifest
from .shadow_presets import preset_layer_budgets

EP_DISPATCH_CODECS = ("mxfp8", "bf16")
EP_COMBINE_CODECS = ("bf16", "mxfp8", "mxfp4")
EP_LAYOUTS = ("interleaved", "contiguous")
PROPOSAL_DTYPES = ("auto", "float32", "bfloat16")
SPECULATIVE_SCHEDULES = ("fused", "split", "both")

# Constants mirrored from deepseek41/config.py so this audit stays free of
# ignition imports. They are part of the recipe contract checked by tests.
DP_EP_VERIFY_TBO_MIN_TOKENS = 627

_MISSING = object()

_DP_EP_BASE_KEYS = (
    "dp_ep",
    "ep_dispatch_codec",
    "ep_combine_codec",
    "ep_expert_layout",
    "ep_max_local_tokens",
)

FLAG_MANIFEST_KEYS: Mapping[str, tuple[str, ...]] = {
    "--draft-head-quantization": ("speculation.draft_head_quantization",),
    "--draft-body-quantization": ("speculation.draft_body_quantization",),
    "--markov-head-quantization": ("speculation.markov_head_quantization",),
    "--dp-ep": _DP_EP_BASE_KEYS,
    "--max-concurrency-per-rank": ("dp_ep",),
    "--ep-dispatch-codec": _DP_EP_BASE_KEYS,
    "--ep-combine-codec": _DP_EP_BASE_KEYS,
    "--ep-expert-layout": _DP_EP_BASE_KEYS,
    "--ep-hetero-recv-tokens": (*_DP_EP_BASE_KEYS, "ep_hetero_recv_tokens"),
    "--prefill-ep-dispatch-codec": (*_DP_EP_BASE_KEYS, "prefill_ep_dispatch_codec"),
    "--prefill-ep-combine-codec": (*_DP_EP_BASE_KEYS, "prefill_ep_combine_codec"),
    "--dp-ep-narrow-max-fleet-concurrency": (
        *_DP_EP_BASE_KEYS, "dp_ep_narrow_max_fleet_concurrency",
    ),
    "--dp-ep-narrow-dma-mxfp8": (
        *_DP_EP_BASE_KEYS, "dp_ep_narrow_max_fleet_concurrency", "dp_ep_narrow_dma_mxfp8",
    ),
    "--dp-ep-prefill-tbo": (*_DP_EP_BASE_KEYS, "dp_ep_prefill_tbo"),
    "--dp-ep-verify-tbo": (*_DP_EP_BASE_KEYS, "dp_ep_verify_tbo"),
    "--dp-ep-verify-tbo-min-tokens": (
        *_DP_EP_BASE_KEYS, "dp_ep_verify_tbo", "dp_ep_verify_tbo_min_tokens",
    ),
    "--dp-ep-tbo-reserve-sms": (*_DP_EP_BASE_KEYS, "dp_ep_tbo_reserve_sms"),
    "--dp-ep-coexec-prefill": (
        *_DP_EP_BASE_KEYS, "dp_ep_coexec_prefill", "ep_hetero_recv_tokens",
        "ep_coexec_prefill_max_tokens",
    ),
    "--dp-ep-cp-prefill": (
        *_DP_EP_BASE_KEYS, "dp_ep_cp_prefill", "dp_ep_cp_zigzag",
        "dp_ep_cp_group_sizes", "ep_cp_prefill_max_tokens",
    ),
    "--dp-ep-cp-sharded-kv-decode": (
        *_DP_EP_BASE_KEYS, "dp_ep_narrow_max_fleet_concurrency",
        "dp_ep_cp_sharded_kv_decode", "dp_ep_cp_sharded_kv_group_size",
        "dp_ep_cp_sharded_kv_capacities",
    ),
    "--ep-shadow-experts": (
        *_DP_EP_BASE_KEYS, "ep_shadow_experts", "ep_shadow_selection",
    ),
    "--ep-shadow-profile": (
        *_DP_EP_BASE_KEYS, "ep_shadow_experts", "ep_shadow_selection",
        "ep_shadow_profile_sha256",
    ),
    "--ep-shadow-layer-experts": (
        *_DP_EP_BASE_KEYS, "ep_shadow_experts", "ep_shadow_selection",
        "ep_shadow_profile_sha256", "ep_shadow_layer_experts_preset",
        "ep_shadow_layer_experts",
    ),
    "--dp-ep-verify-w4a4-mx": (
        *_DP_EP_BASE_KEYS, "dp_ep_verify_w4a4_mx", "dp_ep_verify_w4a4_mx_min_tokens",
    ),
    "--dp-ep-verify-w4a4-mx-p1-only": (
        *_DP_EP_BASE_KEYS, "dp_ep_verify_w4a4_mx",
        "dp_ep_verify_w4a4_mx_min_tokens", "dp_ep_verify_w4a4_mx_p1_only",
    ),
    "--dp-ep-verify-w4a4-mx-min-tokens": (
        *_DP_EP_BASE_KEYS, "dp_ep_verify_w4a4_mx", "dp_ep_verify_w4a4_mx_min_tokens",
    ),
    "--prefill-w4a4-mx": ("prefill_w4a4_mx",),
    "--prefill-w4a4-mx-p1-only": ("prefill_w4a4_mx", "prefill_w4a4_mx_p1_only"),
    "--draft-w4a4-mx": ("dp_ep", "prefill_w4a4_mx", "draft_w4a4_mx"),
    "--packed-prefill": ("packed_prefill",),
    "--wide-packed-prefill": ("packed_prefill", "wide_packed_prefill"),
    "--full-4k-packed-prefill": ("packed_prefill", "full_4k_packed_prefill"),
    "--interleaved-kv-pages": ("interleaved_kv_pages",),
    "--prefill-dma-codec": ("prefill_dma_codec",),
    "--speculative-schedule": ("speculative_schedule",),
    "--split-speculative-drafts": ("split_speculative_drafts",),
    "--sa-extension-depth": ("sa_extension_depth",),
    "--packed-grammar-mask": ("packed_grammar_mask",),
    "--proposal-probabilities-dtype": ("proposal_probabilities_dtype",),
    "--vocabulary-parallel-sampling": ("speculation.vocabulary_parallel_sampling",),
    "--mla-compute-mode": ("mla_compute_mode",),
    "--row-shard-prefill": ("row_shard_prefill",),
    "--row-shard-attention": ("row_shard_prefill", "row_shard_attention"),
    "--native-dense-activations": ("native_dense_activations",),
    "--stream-overlap": ("stream_overlap",),
    "--expert-scale-compression": ("expert_scale_compression",),
    "--steering-sidecar": ("steering_sidecar",),
    "--enable-offload": ("tiered_moe_offload",),
    "--offload-predictor": ("tiered_moe_offload", "offload_predictor"),
    "--offload-predictor-weights": ("tiered_moe_offload", "offload_predictor_weights"),
}

_BOOL_FLAGS = (
    "--enable-offload",
    "--vocabulary-parallel-sampling",
    "--packed-grammar-mask",
    "--row-shard-prefill",
    "--row-shard-attention",
    "--packed-prefill",
    "--wide-packed-prefill",
    "--full-4k-packed-prefill",
    "--prefill-w4a4-mx",
    "--prefill-w4a4-mx-p1-only",
    "--dp-ep-verify-w4a4-mx",
    "--dp-ep-verify-w4a4-mx-p1-only",
    "--draft-w4a4-mx",
    "--interleaved-kv-pages",
    "--dp-ep",
    "--dp-ep-narrow-dma-mxfp8",
    "--dp-ep-prefill-tbo",
    "--dp-ep-verify-tbo",
    "--dp-ep-coexec-prefill",
    "--dp-ep-cp-prefill",
    "--dp-ep-cp-sharded-kv-decode",
    "--native-dense-activations",
    "--stream-overlap",
)

_INT_FLAGS = (
    "--split-speculative-drafts",
    "--sa-extension-depth",
    "--dp-ep-verify-w4a4-mx-min-tokens",
    "--max-concurrency-per-rank",
    "--ep-hetero-recv-tokens",
    "--dp-ep-narrow-max-fleet-concurrency",
    "--dp-ep-verify-tbo-min-tokens",
    "--dp-ep-tbo-reserve-sms",
    "--ep-shadow-experts",
)

_CHOICE_FLAGS: Mapping[str, tuple[str, ...]] = {
    "--draft-head-quantization": ("nvfp4", "mxfp8"),
    "--draft-body-quantization": ("mxfp8",),
    "--markov-head-quantization": ("nvfp4", "fp8"),
    "--mla-compute-mode": ("auto", "bf16"),
    "--prefill-dma-codec": PREFILL_DMA_CODECS,
    "--speculative-schedule": SPECULATIVE_SCHEDULES,
    "--proposal-probabilities-dtype": PROPOSAL_DTYPES,
    "--ep-dispatch-codec": EP_DISPATCH_CODECS,
    "--ep-combine-codec": EP_COMBINE_CODECS,
    "--prefill-ep-dispatch-codec": ("auto", "mxfp8", "mxfp4", "bf16"),
    "--prefill-ep-combine-codec": ("auto", "bf16", "mxfp8", "mxfp4"),
    "--ep-expert-layout": EP_LAYOUTS,
    "--offload-predictor": ("auto", "learned", "direct", "none"),
}

_STRING_FLAGS = (
    "--steering-sidecar",
    "--offload-predictor-weights",
    "--ep-shadow-profile",
    "--ep-shadow-layer-experts",
)


@dataclass(frozen=True)
class ManifestGateResult:
    """Machine-readable result of auditing export flags against a pre-pack manifest."""

    issues: tuple[str, ...]
    active_flags: tuple[str, ...]
    required_keys: tuple[str, ...]
    manifest_dp_ep: bool | None

    @property
    def ok(self) -> bool:
        return not self.issues

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "issues": list(self.issues),
            "active_flags": list(self.active_flags),
            "required_keys": list(self.required_keys),
            "manifest_dp_ep": self.manifest_dp_ep,
        }


def _is_vector(value: object) -> TypeGuard[Sequence[Any]]:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray, memoryview, Mapping)
    )


def _same_value(left: object, right: object) -> bool:
    pending = [(left, right)]
    seen = set()
    while pending:
        a, b = pending.pop()
        if _is_vector(a) and _is_vector(b):
            if len(a) != len(b):
                return False
            marker = (id(a), id(b))
            if marker in seen:
                continue
            seen.add(marker)
            pending.extend(zip(a, b))
        elif type(a) is not type(b) or a != b:
            return False
    return True


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--expert-scale-compression", nargs="?", const="csf", choices=("csf", "native"))
    parser.add_argument("--offload-only", action="store_true")
    parser.add_argument("--offload-extents-dir")
    for flag in _BOOL_FLAGS:
        parser.add_argument(
            flag, dest=flag.lstrip("-").replace("-", "_"),
            action=argparse.BooleanOptionalAction, default=None,
        )
    for flag in _INT_FLAGS:
        parser.add_argument(
            flag, dest=flag.lstrip("-").replace("-", "_"),
            type=int, default=None,
        )
    for flag, choices in _CHOICE_FLAGS.items():
        parser.add_argument(
            flag, dest=flag.lstrip("-").replace("-", "_"),
            choices=choices, default=None,
        )
    for flag in _STRING_FLAGS:
        parser.add_argument(
            flag, dest=flag.lstrip("-").replace("-", "_"),
            type=str, default=None,
        )
    return parser


# Current export-kit replacements (Ember tools/export-kit/preflight.py, Apache-2.0).
_OBSOLETE = {
    "--split-speculative": "--speculative-schedule split|fused|both",
    "--packed-grammar": "--packed-grammar-mask",
    "--dp-ep-narrow-lanes": "--dp-ep-narrow-max-fleet-concurrency N",
    "--grammar-continuation": "--packed-grammar-mask",
}


def export_argv_issues(argv):
    """Check explicit export options, not qualification's forwarded rank-local argv."""
    return _option_issues(argv, _parse_argv(argv), False)


def _option_issues(argv, parsed, dp_ep):
    issues = []
    if not parsed["enable_offload"]:
        if parsed["offload_only"]:
            issues.append("--offload-only requires --enable-offload")
        if parsed["offload_predictor"] not in (None, "auto") or parsed["offload_predictor_weights"] is not None:
            issues.append("--offload-predictor and --offload-predictor-weights require --enable-offload")
    selector = export_inputs_audit.command_option(argv, "--graph-allow-list")
    if selector is not None:
        export_inputs_audit.selector_count(selector)
    bare = False
    for token in argv:
        if token == "--":
            break
        flag = token.partition("=")[0]
        if flag in _OBSOLETE:
            issues.append(f"{flag}: obsolete; use {_OBSOLETE[flag]}")
        elif token in ("--dp-ep", "--no-dp-ep"):
            dp_ep = token == "--dp-ep"
        elif flag == "--max-concurrency":
            bare = True
    if bare and dp_ep:
        issues.append("--max-concurrency is ambiguous with --dp-ep; use --max-concurrency-per-rank N")
    return issues


def _parse_argv(argv: Sequence[Any]) -> dict[str, Any]:
    _check_replay_size(argv, "argv")
    parser = _build_parser()
    known = set(parser._option_string_actions)
    try:
        namespace, remaining = parser.parse_known_args(list(argv))
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from exc
    for token in remaining:
        if token == "--":
            break
        flag = token.partition("=")[0]
        if flag in known or flag in _OBSOLETE or flag == "--max-concurrency":
            continue
        if flag.startswith("--") and any(option.startswith(flag) for option in known):
            raise ValueError(f"spell out the full contract option: {flag}")
    return vars(namespace)


_VECTORS = {
    "ep_shadow_layer_experts", "ep_shadow_csf_w13_record_capacity",
    "ep_shadow_csf_w2_record_capacity", "dp_ep_cp_group_sizes", "dp_ep_cp_sharded_kv_capacities",
}
_EXTRA_INTS = {
    "ep_max_local_tokens", "ep_cp_prefill_max_tokens", "ep_cp_terminal_prefill_max_tokens",
    "ep_coexec_prefill_max_tokens", "dp_ep_cp_sharded_kv_group_size", "ep_tbo_hetero_recv_tokens",
    "ep_prefill_tbo_min_tokens",
}
_EXTRA_BOOLS = {"dp_ep_cp_zigzag", "dp_ep_cp_terminal_prefill", "ep_ping_pong", "ep_streaming_bar1", "tiered_moe_offload"}
_KEYS = {key for keys in FLAG_MANIFEST_KEYS.values() for key in keys} | _VECTORS | _EXTRA_INTS | _EXTRA_BOOLS | {
    "ep_shadow_csf_quantization",
}
_DP_KEYS = {key for key in _KEYS if key.startswith(("ep_", "dp_ep", "prefill_ep_"))}
_SCOPES = ("unspecified", "deployment", "combine", "target_weight", "draft_weight")
_OMITTED = {
    "offload_predictor": "auto",
    "prefill_dma_codec": "bf16", "speculative_schedule": "fused", "proposal_probabilities_dtype": "auto",
    "prefill_ep_dispatch_codec": "auto", "prefill_ep_combine_codec": "auto",
    "split_speculative_drafts": 0, "sa_extension_depth": 0, "ep_shadow_experts": 0,
    "dp_ep_narrow_max_fleet_concurrency": 0, "ep_hetero_recv_tokens": 0,
    "dp_ep_verify_tbo_min_tokens": DP_EP_VERIFY_TBO_MIN_TOKENS, "dp_ep_tbo_reserve_sms": 8,
    "dp_ep_verify_w4a4_mx_min_tokens": 128, "expert_scale_compression": "native",
}


def _key(flag: str) -> str:
    if flag == "--enable-offload":
        return "tiered_moe_offload"
    name = flag[2:].replace("-", "_")
    return "speculation." + name if "speculation." + name in _KEYS else name


def _profile_is_budget_only(path: str) -> bool:
    """Return whether a --ep-shadow-profile path uses the budget-only shadow_experts schema."""
    try:
        payload = json.loads(Path(path).expanduser().read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if (
        not isinstance(payload, dict)
        or "shadow_experts" not in payload
        or not isinstance(payload["shadow_experts"], (list, dict))
    ):
        return False
    if any(key in payload for key in ("counts", "expert_ids", "layers", "rank_expert_ids")):
        return False
    for key in payload:
        if key == "shadow_experts":
            continue
        try:
            int(key)
        except (TypeError, ValueError):
            continue
        return False
    return True


def _scope(key: str) -> str:
    if key in ("tiered_moe_offload", "offload_predictor", "offload_predictor_weights"):
        return "deployment"
    if key.startswith("ep_shadow_") or key in ("ep_expert_layout", "expert_scale_compression"):
        return "target_weight"
    if key.endswith("_quantization"):
        return "draft_weight"
    if key in ("native_dense_activations", "stream_overlap", "row_shard_prefill", "row_shard_attention"):
        return "deployment"
    if key in _DP_KEYS and not key.endswith("_codec") and not key.startswith("dp_ep_verify_w4a4") and key != "dp_ep_narrow_dma_mxfp8":
        return "deployment"
    return "combine"


def _scope_name(scope):
    if type(scope) is int and 0 <= scope < len(_SCOPES):
        return _SCOPES[scope]
    if isinstance(scope, str):
        return scope.strip().lower().removeprefix("preparation_parameter_scope_")
    return None


MAX_VALUE_NESTING_DEPTH = 128


def _unwrap(value: Any, depth: int = 0) -> Any:
    if depth > MAX_VALUE_NESTING_DEPTH:
        raise ValueError(
            f"preparation value nesting exceeds {MAX_VALUE_NESTING_DEPTH} levels"
        )
    if not isinstance(value, Mapping):
        return value
    if len(value) != 1:
        raise ValueError("expected one preparation value variant")
    kind, inner = next(iter(value.items()))
    kind = kind.replace("Value", "_value")
    if kind == "list_value" and isinstance(inner, Mapping) and inner.keys() == {"values"} and isinstance(inner["values"], list):
        return [_unwrap(item, depth + 1) for item in inner["values"]]
    if kind in ("uint_value", "int_value") and type(inner) is int and (kind == "int_value" or inner >= 0):
        return inner
    if kind == "float_value" and type(inner) in (float, int) and abs(inner) <= 3.4028234663852886e38:
        return float(inner)
    if (kind == "bool_value" and type(inner) is bool) or (kind == "string_value" and isinstance(inner, str)):
        return inner
    raise ValueError(f"invalid preparation value for {kind!r}")


# Ember tools/export-kit/preflight.py MANIFEST_LIMITS (Apache-2.0).
_MAX_ARGS = 4096
_MAX_ARG_BYTES = 4 << 20
_MAX_TOTAL_BYTES = 16 << 20
_MAX_LIST_VALUES = 65536


def _check_replay_size(tokens, path):
    if not isinstance(tokens, (list, tuple)) or len(tokens) > _MAX_ARGS:
        raise ValueError(f"{path}: expected at most {_MAX_ARGS} arguments")
    total = 0
    for index, token in enumerate(tokens):
        if not isinstance(token, str):
            raise ValueError(f"{path}[{index}]: expected a string")
        size = len(token) if token.isascii() else len(token.encode("utf-8"))
        if size > _MAX_ARG_BYTES:
            raise ValueError(f"{path}[{index}]: exceeds {_MAX_ARG_BYTES} UTF-8 bytes")
        total += size
        if total > _MAX_TOTAL_BYTES:
            raise ValueError(f"{path}: exceeds {_MAX_TOTAL_BYTES} total UTF-8 bytes")


def _check_list_sizes(value, path, depth=0):
    if depth > MAX_VALUE_NESTING_DEPTH:
        raise ValueError(
            f"{path}: value nested too deeply (value nesting exceeds {MAX_VALUE_NESTING_DEPTH} levels)"
        )
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ("list_value", "listValue") and (
                len(value) != 1 or not isinstance(child, dict) or child.keys() != {"values"}
                or not isinstance(child["values"], list)
            ):
                raise ValueError(f"{path}: malformed list value")
            if isinstance(child, (list, dict)):
                _check_list_sizes(child, path, depth + 1)
    elif isinstance(value, list):
        if len(value) > _MAX_LIST_VALUES:
            raise ValueError(f"{path}: exceeds {_MAX_LIST_VALUES} list entries")
        for item in value:
            if isinstance(item, (list, dict)):
                _check_list_sizes(item, path, depth + 1)


_MAX_MANIFEST_DEPTH = MAX_VALUE_NESTING_DEPTH


def manifest_values(payload: Mapping[str, Any], issues: list[str]) -> dict[str, Any]:
    """Normalize typed and presentation forms without hiding conflicting declarations."""
    values = {}

    def record(key, raw, path):
        if key == "expert_scale_compression" and isinstance(raw, Mapping) and "encoding" in raw:
            if len(raw) != 1 or not isinstance(raw["encoding"], (str, type(None))):
                raise ValueError(f"{path}: expected only a string or null expert scale encoding")
            raw = raw["encoding"]
        value = _unwrap(raw)
        if key in values and not _same_value(values[key], value):
            issues.append(f"{path}.{key}: conflicting declarations")
        else:
            values[key] = value

    def collect(source, path, depth=0):
        if depth > _MAX_MANIFEST_DEPTH:
            raise ValueError(
                f"{path}: manifest nesting exceeds {_MAX_MANIFEST_DEPTH} levels"
            )
        if not isinstance(source, Mapping):
            raise ValueError(f"{path}: expected manifest object")
        # Ember renders the resolved topology rather than the recipe's dp_ep
        # boolean. Never infer the mode from a lone codec or a partial row.
        if "attention_parallel" in source or "expert_parallel" in source:
            topology = source.get("attention_parallel"), source.get("expert_parallel")
            if topology not in (("dp", "ep"), ("tp", "tp")):
                raise ValueError(f"{path}: unsupported parallelism pair {topology!r}")
            dp = topology == ("dp", "ep")
            record("dp_ep", dp, path)
            if dp and type(source.get("ep_hetero_recv_tokens")) is not int:
                issues.append(f"{path}.ep_hetero_recv_tokens: DP-EP inspection must emit an integer, including zero")
            world, ep = source.get("dp_world_size"), source.get("ep_world_size")
            if type(world) is not int or type(ep) is not int or ep != world or world not in ((2, 4, 8) if dp else (1,)):
                raise ValueError(f"{path}: inconsistent DP/EP world sizes")
            if "ep_coexec_prefill_max_tokens" in source:
                record("dp_ep_coexec_prefill", True, path)
            if "narrow_mode" in source:
                narrow = source["narrow_mode"]
                if not isinstance(narrow, Mapping) or (narrow.get("attention_parallel"), narrow.get("expert_parallel")) != ("tp", "ep"):
                    raise ValueError(f"{path}: narrow_mode requires TP attention and EP experts")
                lanes = narrow.get("max_lanes")
                if type(lanes) is not int or not 1 <= lanes <= 64:
                    issues.append(f"{path}.narrow_mode.max_lanes: expected integer in [1, 64]")
                record("dp_ep_narrow_max_fleet_concurrency", lanes, path + ".narrow_mode")
            for section, enabled in (("cp_prefill", "dp_ep_cp_prefill"), ("cp_sharded_kv_decode", "dp_ep_cp_sharded_kv_decode")):
                if section in source:
                    record(enabled, True, path)
                    collect(source[section], f"{path}.{section}", depth + 1)
                    if world not in (2, 4):
                        issues.append(f"{path}.{section}: requires world size 2 or 4")
                    groups = source[section].get("dp_ep_cp_group_sizes", [])
                    group = source[section].get("dp_ep_cp_sharded_kv_group_size")
                    if _is_vector(groups) and any(type(n) is int and n > world for n in groups):
                        issues.append(f"{path}.{section}: group size exceeds world size")
                    if group is not None and group != world:
                        issues.append(f"{path}.{section}: expected full-world sharded-KV group")
        for key, value in source.items():
            if key == "parameters" and isinstance(value, dict):
                _check_list_sizes(value, f"{path}.parameters")
            if key == "dp_ep_narrow_lanes":
                record("dp_ep_narrow_max_fleet_concurrency", value, path)
            elif key in _KEYS or "speculation." + key in _KEYS:
                _check_list_sizes(value, f"{path}.{key}")
                record(key if key in _KEYS else "speculation." + key, value, path)
            elif key == "parameters" and isinstance(value, list):
                seen = set()
                for entry in value:
                    if not isinstance(entry, Mapping) or "value" not in entry:
                        raise ValueError(f"{path}.parameters: expected key/value entries")
                    name = entry.get("key", entry.get("name"))
                    if not isinstance(name, str) or not name.strip() or entry.get("name", name) != name:
                        raise ValueError(f"{path}.parameters: ambiguous or missing name")
                    if name in seen:
                        raise ValueError(f"{path}.parameters: duplicate {name}")
                    seen.add(name)
                    _check_list_sizes(entry["value"], f"{path}.parameters.{name}")
                    if name not in _KEYS and "speculation." + name in _KEYS:
                        name = "speculation." + name
                    if name not in _KEYS:
                        continue
                    if "scope" in entry:
                        scope = _scope_name(entry["scope"])
                        if scope != _scope(name):
                            issues.append(f"{name}: expected {_scope(name)} scope")
                    record(name, entry["value"], path + ".parameters")
            elif key in ("parameters", "manifest", "metadata", "preparation", "parallelism",
                         "parallelism_ep_shadow", "ep_shadow", "speculation", "draft_quantization"):
                if value is None and key in ("ep_shadow", "speculation"):
                    continue
                collect(value, f"{path}.{key}", depth + 1)

    try:
        collect(payload, "$")
    except RecursionError as exc:
        raise ValueError("manifest JSON nested too deeply") from exc
    if not values:
        raise ValueError("no recognized export manifest fields")
    return values


def check_values(values, argv, issues):
    """Apply the same flag matrix to requested options and to active metadata."""
    parsed = _parse_argv(argv)
    issues.extend(_option_issues(argv, parsed, values.get("dp_ep") is True))
    if parsed["ep_shadow_layer_experts"] is not None:
        preset = parsed["ep_shadow_layer_experts"].strip()
        parsed["ep_shadow_layer_experts"] = preset
        if parsed["ep_shadow_experts"] in (None, 0):
            parsed["ep_shadow_experts"] = max(preset_layer_budgets(preset))
    active = []
    required = {}
    for flag, keys in FLAG_MANIFEST_KEYS.items():
        key = _key(flag)
        requested = parsed[flag[2:].replace("-", "_")]
        if requested is not None:
            expected = requested
            if flag == "--ep-shadow-profile":
                key = "ep_shadow_selection"
                expected = (
                    "router_correction_bias"
                    if _profile_is_budget_only(str(requested))
                    else "profile"
                )
            elif flag == "--ep-shadow-layer-experts":
                key = "ep_shadow_layer_experts_preset"
            if key in values and not _same_value(values[key], expected):
                if not (key == "expert_scale_compression" and expected == "native" and values[key] is None):
                    issues.append(f"{key}: manifest declares {values[key]!r}, {flag} requests {expected!r}")
            if requested is False and key != "stream_overlap":
                continue
            if requested == _OMITTED.get(key, _MISSING):
                continue
            active.append(flag)
            required.update(dict.fromkeys(keys))
        elif flag != "--ep-shadow-layer-experts" and key in values:
            # Profile files may carry a vector without a named recipe preset.
            value = values[key]
            if value is not None and value is not False and value != _OMITTED.get(key, _MISSING):
                if key in _DP_KEYS or len(keys) > 1:
                    required.update(dict.fromkeys(keys))

    if parsed["offload_only"]:
        required["tiered_moe_offload"] = None
    if values.get("dp_ep") is True:
        if values.get("tiered_moe_offload") is True:
            issues.append("dp_ep cannot accompany --enable-offload")
        if parsed["offload_extents_dir"] is not None:
            issues.append("dp_ep cannot accompany --offload-extents-dir")
    if "ep_shadow_layer_experts" in values:
        required.update(dict.fromkeys(("ep_shadow_experts", "ep_shadow_selection", "ep_shadow_profile_sha256")))
        cap = values.get("ep_shadow_experts")
        if type(cap) is int and cap > 16:
            issues.append("ep_shadow_layer_experts requires ep_shadow_experts <= 16")
    if values.get("ep_shadow_selection") == "router_correction_bias" and values.get("ep_shadow_profile_sha256") is not None:
        required["ep_shadow_layer_experts"] = None
    if values.get("ep_shadow_layer_experts_preset") is not None:
        required.update(dict.fromkeys(FLAG_MANIFEST_KEYS["--ep-shadow-layer-experts"]))
    if values.get("prefill_ep_dispatch_codec") == "mxfp4":
        required["prefill_w4a4_mx"] = None
    if values.get("dp_ep_cp_terminal_prefill") is True or "ep_cp_terminal_prefill_max_tokens" in values:
        required.update(dict.fromkeys(("dp_ep_cp_prefill", "dp_ep_cp_terminal_prefill", "ep_cp_terminal_prefill_max_tokens")))
    if "ep_tbo_hetero_recv_tokens" in values or "ep_prefill_tbo_min_tokens" in values:
        required.update(dict.fromkeys(("ep_tbo_hetero_recv_tokens", "ep_prefill_tbo_min_tokens", "ep_hetero_recv_tokens")))
        if values.get("ep_prefill_tbo_min_tokens") != 1024:
            issues.append("ep_prefill_tbo_min_tokens: expected 1024 for two-strip prefill")
        elif type(values.get("ep_max_local_tokens")) is int and _resolved_local_tokens(values) >= 1024:
            issues.append("ep_max_local_tokens must be below ep_prefill_tbo_min_tokens for two-strip prefill")
    if "dp_ep_cp_group_sizes" in values or "ep_cp_prefill_max_tokens" in values:
        required.update(dict.fromkeys(FLAG_MANIFEST_KEYS["--dp-ep-cp-prefill"]))
    if "dp_ep_cp_sharded_kv_group_size" in values or "dp_ep_cp_sharded_kv_capacities" in values:
        required.update(dict.fromkeys(FLAG_MANIFEST_KEYS["--dp-ep-cp-sharded-kv-decode"]))
    if values.get("dp_ep") is not True:
        for key in sorted(_DP_KEYS.intersection(values) - {"dp_ep"}):
            if values[key] not in (None, False, 0):
                issues.append(f"{key}: stale DP-EP manifest metadata")
        if values.get("draft_w4a4_mx") is True:
            issues.append("draft_w4a4_mx: requires dp_ep=true")
    if values.get("ep_ping_pong") is True:
        issues.append("ep_ping_pong: DeepSeek V4.1 recipe exports ping-pong disabled")

    for key in required:
        if key not in values:
            issues.append(f"{key}: missing required manifest key")
        elif values[key] is None:
            issues.append(f"{key}: required manifest key is null")
        elif type(values[key]) is bool and not values[key] and key != "stream_overlap":
            issues.append(f"{key}: required flag must be true")

    for key, value in values.items():
        flag = "--" + key.removeprefix("speculation.").replace("_", "-")
        if key == "expert_scale_compression" and value is None:
            continue
        if flag in _BOOL_FLAGS or key in _EXTRA_BOOLS:
            if type(value) is not bool:
                issues.append(f"{key}: expected boolean")
        elif flag in _INT_FLAGS or key in _EXTRA_INTS:
            low, high = {
                "dp_ep_verify_tbo_min_tokens": (78, DP_EP_VERIFY_TBO_MIN_TOKENS),
                "dp_ep_verify_w4a4_mx_min_tokens": (1, 4096),
                "ep_max_local_tokens": (1, 32768), "ep_tbo_hetero_recv_tokens": (1, 32768),
                "ep_prefill_tbo_min_tokens": (1, 32768), "ep_coexec_prefill_max_tokens": (1, 32768),
                "dp_ep_tbo_reserve_sms": (0, 32), "ep_shadow_experts": (0, 64),
                "dp_ep_narrow_max_fleet_concurrency": (0, 64), "ep_hetero_recv_tokens": (0, 32768),
                "split_speculative_drafts": (0, None), "sa_extension_depth": (0, None),
            }.get(key, (1, None))
            if type(value) is not int or value < low or (high is not None and value > high):
                issues.append(f"{key}: expected integer in range [{low}, {high}]")
            elif key in required and value == 0 and key != "dp_ep_tbo_reserve_sms":
                issues.append(f"{key}: required capacity must be positive")
        elif key in _VECTORS:
            if not _is_vector(value) or not value or any(type(n) is not int or n < 0 for n in value):
                issues.append(f"{key}: expected nonempty integer vector")
            elif not key.startswith("ep_shadow_") and (min(value) < 1 or list(value) != sorted(set(value))):
                issues.append(f"{key}: expected increasing positive capacities")
        elif not isinstance(value, str) or not value or (flag in _CHOICE_FLAGS and value not in _CHOICE_FLAGS[flag]):
            issues.append(f"{key}: invalid declaration {value!r}")

    groups = values.get("dp_ep_cp_group_sizes")
    tokens = values.get("ep_cp_prefill_max_tokens")
    if _is_vector(groups) and groups and all(type(n) is int for n in groups):
        if not set(groups) <= {2, 4}:
            issues.append("dp_ep_cp_group_sizes: expected groups of 2 or 4")
        elif type(tokens) is int and (tokens > 16384 or tokens % (2 * max(groups))):
            issues.append("ep_cp_prefill_max_tokens: exceeds 16384 or violates double-group alignment")
    group = values.get("dp_ep_cp_sharded_kv_group_size")
    if group is not None and group not in (2, 4):
        issues.append("dp_ep_cp_sharded_kv_group_size: expected 2 or 4")
    elif (
        group is not None
        and values.get("dp_ep_cp_prefill") is True
        and values.get("dp_ep_cp_sharded_kv_decode") is True
        and _is_vector(groups)
        and all(type(n) is int for n in groups)
        and group not in groups
    ):
        issues.append(
            f"dp_ep_cp_sharded_kv_group_size: {group} is not declared in "
            f"dp_ep_cp_group_sizes {list(groups)}"
        )
    caps = values.get("dp_ep_cp_sharded_kv_capacities")
    lanes = values.get("dp_ep_narrow_max_fleet_concurrency")
    if _is_vector(caps) and type(lanes) is int:
        expected = (1,) if lanes == 1 else (1, 2) if lanes == 2 else (1, 2, 4)
        if tuple(caps) != expected:
            issues.append(f"dp_ep_cp_sharded_kv_capacities: expected recipe graph buckets {expected}")
        if any(type(n) is int and n > lanes for n in caps):
            issues.append("dp_ep_cp_sharded_kv_capacities: exceeds Ember narrow lane count")
    schedule = values.get("speculative_schedule", "fused")
    split_enabled = schedule in ("split", "both")
    if values.get("packed_grammar_mask") is True and not split_enabled:
        issues.append("packed_grammar_mask: requires speculative_schedule split or both")
    split_drafts = values.get("split_speculative_drafts", 0)
    if type(split_drafts) is int and split_drafts > 0 and not split_enabled:
        issues.append("split_speculative_drafts: requires speculative_schedule split or both")
    sa_depth = values.get("sa_extension_depth", 0)
    if type(sa_depth) is int and sa_depth > 0:
        if values.get("dp_ep") is not True:
            issues.append("sa_extension_depth: requires dp_ep=true")
        if not split_enabled:
            issues.append("sa_extension_depth: requires speculative_schedule split or both")
        if sa_depth > 14:
            issues.append(
                "sa_extension_depth: exceeds maximum total draft depth 15 with positive draft depth"
            )
        elif type(split_drafts) is int and split_drafts > 0 and split_drafts + sa_depth > 15:
            issues.append(
                f"split_speculative_drafts + sa_extension_depth ({split_drafts + sa_depth}) "
                "exceeds maximum total draft depth 15"
            )
    vocab_parallel = values.get("speculation.vocabulary_parallel_sampling") is True
    markov_nvfp4 = values.get("speculation.markov_head_quantization") == "nvfp4"
    if values.get("dp_ep") is True:
        if values.get("row_shard_prefill") is True or values.get("row_shard_attention") is True:
            issues.append("dp_ep cannot accompany row_shard_prefill or row_shard_attention")
        if vocab_parallel:
            issues.append("dp_ep cannot accompany speculation.vocabulary_parallel_sampling")
    prefill_dma = values.get("prefill_dma_codec", "bf16")
    if (isinstance(prefill_dma, str) and prefill_dma != "bf16"
            and values.get("dp_ep_narrow_dma_mxfp8") is True):
        issues.append("prefill_dma_codec compressed modes cannot accompany dp_ep_narrow_dma_mxfp8")
    if vocab_parallel and markov_nvfp4:
        issues.append(
            "speculation.vocabulary_parallel_sampling cannot accompany "
            "speculation.markov_head_quantization=nvfp4"
        )
    if values.get("proposal_probabilities_dtype") == "bfloat16":
        if markov_nvfp4:
            issues.append(
                "proposal_probabilities_dtype=bfloat16 cannot accompany "
                "speculation.markov_head_quantization=nvfp4"
            )
        if vocab_parallel:
            issues.append(
                "proposal_probabilities_dtype=bfloat16 cannot accompany "
                "speculation.vocabulary_parallel_sampling"
            )
    recv = values.get("ep_hetero_recv_tokens")
    coexec = values.get("ep_coexec_prefill_max_tokens")
    if values.get("dp_ep_coexec_prefill") is True or coexec is not None:
        if values.get("dp_ep_coexec_prefill") is False:
            issues.append("ep_coexec_prefill_max_tokens conflicts with dp_ep_coexec_prefill=false")
        if type(recv) is not int or recv < 512:
            issues.append("dp_ep_coexec_prefill requires ep_hetero_recv_tokens >= 512")
        elif type(coexec) is int and coexec > recv:
            issues.append("ep_coexec_prefill_max_tokens exceeds ep_hetero_recv_tokens")
    if "dp_ep_tbo_reserve_sms" in required and not (values.get("dp_ep_prefill_tbo") or values.get("dp_ep_verify_tbo")):
        issues.append("dp_ep_tbo_reserve_sms requires prefill or verify TBO")
    if values.get("dp_ep_narrow_dma_mxfp8") is True and values.get("stream_overlap") is False:
        issues.append("dp_ep_narrow_dma_mxfp8 requires stream_overlap=true")
    if values.get("dp_ep_cp_zigzag") is True and values.get("dp_ep_cp_prefill") is not True:
        issues.append("dp_ep_cp_zigzag requires dp_ep_cp_prefill=true")
    for channel in ("dispatch", "combine"):
        base = values.get(f"ep_{channel}_codec")
        prefill = values.get(f"prefill_ep_{channel}_codec")
        widths = {"mxfp4": 4, "mxfp8": 8, "bf16": 16}
        if isinstance(base, str) and isinstance(prefill, str) and widths.get(prefill, 0) > widths.get(base, 16):
            issues.append(f"prefill_ep_{channel}_codec exceeds {base} slab")
    return ManifestGateResult(tuple(dict.fromkeys(issues)), tuple(active), tuple(required), values.get("dp_ep"))


# Only compare fields actually exposed by Ember ParallelismContract::to_json.
# Missing optional counters and switches are resolved by the runtime to zero/off.
_INSPECT_DEFAULTS = {
    "ep_hetero_recv_tokens": 0, "ep_tbo_hetero_recv_tokens": 0, "ep_prefill_tbo_min_tokens": 0,
    "ep_coexec_prefill_max_tokens": 0, "dp_ep_narrow_max_fleet_concurrency": 0,
    "ep_shadow_experts": 0, "ep_ping_pong": False, "ep_streaming_bar1": False, "dp_ep_cp_prefill": False,
    "dp_ep_cp_sharded_kv_decode": False,
}
_INSPECT_KEYS = (*_DP_EP_BASE_KEYS, *_INSPECT_DEFAULTS, "dp_ep_cp_group_sizes", "dp_ep_cp_zigzag",
                 "ep_cp_prefill_max_tokens", "dp_ep_cp_sharded_kv_group_size", "dp_ep_cp_sharded_kv_capacities",
                 "ep_shadow_selection", "ep_shadow_profile_sha256", "ep_shadow_layer_experts",
                 "ep_shadow_csf_w13_record_capacity", "ep_shadow_csf_w2_record_capacity")


def _resolved_local_tokens(prepared):
    # Ember preparation.rs clamps legacy prefill and all verify TBO limits.
    local = prepared["ep_max_local_tokens"]
    if prepared.get("dp_ep_prefill_tbo") and not prepared.get("ep_prefill_tbo_min_tokens"):
        local = min(local, 1023)
    if prepared.get("dp_ep_verify_tbo"):
        local = min(local, DP_EP_VERIFY_TBO_MIN_TOKENS - 1)
    return local


def inspect_issues(prepared, inspection):
    """Compare two independent sources, never filling missing preparation keys from runtime data."""
    if not isinstance(inspection, Mapping) or not isinstance(inspection.get("parallelism"), Mapping):
        raise ValueError("expected Ember inspect JSON with a parallelism object")
    row = inspection["parallelism"]
    if "attention_parallel" not in row or "expert_parallel" not in row:
        raise ValueError("inspect.parallelism is missing the resolved topology")
    if "dp_ep" not in prepared:
        raise ValueError("paired inspection requires explicit preparation dp_ep")
    declarations = []
    runtime = manifest_values(row, declarations)
    issues = list(check_values(runtime, [], declarations).issues)
    for key in _INSPECT_KEYS:
        default = _INSPECT_DEFAULTS.get(key, _MISSING)
        before = prepared.get(key, default)
        after = runtime.get(key, default)
        if key == "ep_max_local_tokens" and type(before) is int:
            before = _resolved_local_tokens(prepared)
        if not _same_value(before, after):
            issues.append(f"{key}: inspect disagrees with preparation")
    return issues


def _weight_fields(payload, label):
    """Extract the scoped slices used by Ember export-kit compare_weight_reuse."""
    if not isinstance(payload, Mapping) or ("parameters" in payload and "preparation" in payload):
        raise ValueError(f"{label}: expected a single preparation")
    preparation = payload.get("preparation", payload)
    entries = preparation.get("parameters") if isinstance(preparation, Mapping) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{label}: weight reuse requires a nonempty scoped parameter list")
    seen = set()
    fields = {"dp_ep": False}
    for entry in entries:
        key = entry.get("key") if isinstance(entry, Mapping) else None
        if not isinstance(key, str) or not key.strip() or key in seen or "value" not in entry:
            raise ValueError(f"{label}: missing or duplicate preparation key {key!r}")
        seen.add(key)
        scope = _scope_name(entry.get("scope"))
        if scope not in _SCOPES or (key in _KEYS and scope != _scope(key)):
            raise ValueError(f"{label}.{key}: invalid preparation scope")
        if key == "dp_ep":
            _check_list_sizes(entry["value"], f"{label}.{key}")
            fields[key] = _unwrap(entry["value"])
            if type(fields[key]) is not bool:
                raise ValueError(f"{label}.dp_ep: expected boolean")
        elif scope in ("target_weight", "draft_weight"):
            _check_list_sizes(entry["value"], f"{label}.{key}")
            value = _unwrap(entry["value"])
            if value is None:
                raise ValueError(f"{label}.{key}: null weight parameter")
            fields[f"{scope}:{key}"] = value
    return fields


def weight_reuse_issues(seed, requested):
    before = _weight_fields(seed, "seed")
    after = _weight_fields(requested, "requested")
    needs_draft = any(key.startswith("draft_weight:") for key in after)
    return [
        f"{key}: fresh weight payload required"
        for key in sorted(before.keys() | after.keys())
        if (needs_draft or not key.startswith("draft_weight:"))
        and not _same_value(before.get(key), after.get(key))
    ]


def recorded_commands(payload, path="$"):
    """Yield each recorded export separately so later flags cannot erase earlier evidence."""
    for key in ("argv", "reproduction_args"):
        if key in payload:
            tokens = payload[key]
            if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
                raise ValueError(f"{path}.{key}: expected a list of strings")
            yield f"{path}.{key}", tokens
    for key in ("preparation", "manifest", "metadata"):
        if isinstance(payload.get(key), Mapping):
            yield from recorded_commands(payload[key], f"{path}.{key}")


def check_commands(values, commands, issues):
    if not commands:
        return check_values(values, [], issues)
    active = {}
    required = {}
    for label, tokens in commands:
        result = check_values(values, tokens, [])
        issues.extend(f"{label}: {issue}" for issue in result.issues)
        active.update(dict.fromkeys(result.active_flags))
        required.update(dict.fromkeys(result.required_keys))
    return ManifestGateResult(tuple(dict.fromkeys(issues)), tuple(active), tuple(required), values.get("dp_ep"))


def audit_export_manifest(
    payload, *, argv=None, num_layers=DEFAULT_NUM_LAYERS, require_csf_capacities=None,
) -> ManifestGateResult:
    """Compare the active export flags with preparation fields and audit shadow capacities."""
    issues = []
    values = manifest_values(payload, issues)
    shadow = audit_shadow_manifest(
        values, num_layers=num_layers, require_csf_capacities=require_csf_capacities,
    )
    issues.extend(shadow.issues)
    commands = list(recorded_commands(payload))
    if argv is not None:
        commands.append(("--argv", argv))
    return check_commands(values, commands, issues)

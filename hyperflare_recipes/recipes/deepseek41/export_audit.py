# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed in-export manifest, CSF, and shadow admission checks for DeepSeek V4.1.

These checks run automatically inside ``bootstrap.py::prepare_rank`` and
``recipe.py::prepare`` before ``ignition/cli/serve.py`` / ``export_core`` begins
serializing a full core package. Every helper uses only the Python standard
library and sibling pure-stdlib DeepSeek modules so offline CPU unit tests and
in-process export preparation share the exact same contract without importing
PyTorch, ``b12x``, or ``ignition``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import stat
from types import SimpleNamespace
from typing import Any

from .config import (
    DP_EP_VERIFY_TBO_MIN_TOKENS,
    MAX_ELASTIC_EP_SHADOW_EXPERTS,
    MAX_EP_SHADOW_EXPERTS,
    MAX_EP_SHADOW_PROFILE_BYTES,
    TEXT_GEOMETRY,
    ep_shadow_profile_is_budget_only_profile,
    parse_ep_shadow_layer_budgets_bytes,
    read_ep_shadow_layer_budgets,
)
from .shadow_accounting import (
    _CSF_EXCEPTION_RECORD_WIDTHS,
    dp_ep_shadow_csf_layer_capacities,
    inspect_checkpoint_csf_shadow_metadata_strict,
    mask_ep_shadow_csf_capacities,
)
from .shadow_manifest_audit import (
    CSF_CAPACITY_KEYS,
    CSF_QUANTIZATIONS,
    audit_shadow_manifest,
)
from .shadow_presets import NUM_LAYERS as DEFAULT_NUM_LAYERS, preset_layer_budgets

# Ember's EpShadowContract::validate (ember-core/src/parallelism.rs) stores
# per-layer CSF record capacities as aligned u32 values (multiples of 16).
MAX_U32_ALIGNED_CSF_CAPACITY = (1 << 32) - 16

# Ember's CpPrefillContract::validate and CpShardedKvDecodeContract::validate
# (ember-core/src/parallelism.rs).
SUPPORTED_CP_WORLD_SIZES = (2, 4)
MAX_EP_CP_PREFILL_TOKENS = 16384
MAX_CP_SHARDED_KV_DECODE_BATCH = 64
PREFILL_TBO_MIN_TOKENS = 1024

_DP_EP_MANIFEST_KEY_PREFIXES = ("dp_ep", "ep_", "prefill_ep_")

# Ember's preparation manifest parameter scopes. The numeric mapping follows
# ``helios/proto/runtime_core.proto`` (``DEPLOYMENT=1``, ``COMBINE=2``,
# ``TARGET_WEIGHT=3``, ``DRAFT_WEIGHT=4``) while ignition's Python enum and
# serialized manifests use the short lowercase names.
_PARAMETER_SCOPE_BY_INT = {
    1: "deployment",
    2: "combine",
    3: "target_weight",
    4: "draft_weight",
}
_MANIFEST_PARAMETER_SCOPES = frozenset(_PARAMETER_SCOPE_BY_INT.values())

# Scope is part of the manifest/replay and weight-reuse contract: Ember's
# export-kit keys target/draft weight slices by ``(scope, key)``. Parameters
# declared in ``DeepSeek41Parameters`` and emitted by
# ``_active_dp_ep_parameters`` (or the base component parameter groups) have
# exactly these scopes.
_EXPECTED_MANIFEST_PARAMETER_SCOPES = {
    "expert_scale_compression": "target_weight",
    "online_mxfp8": "target_weight",
    "online_mxfp8_scope": "target_weight",
    "native_dense_activations": "deployment",
    "stream_overlap": "deployment",
    "tiered_moe_offload": "deployment",
    "offload_predictor": "deployment",
    "offload_predictor_weights": "deployment",
    "mla_compute_mode": "combine",
    "speculation.vocabulary_parallel_sampling": "combine",
    "speculation.has_draft": "draft_weight",
    "speculation.draft_head_quantization": "draft_weight",
    "speculation.draft_body_quantization": "draft_weight",
    "speculation.markov_head_quantization": "draft_weight",
    "prefill_dma_codec": "combine",
    "speculative_schedule": "combine",
    "split_speculative_drafts": "combine",
    "sa_extension_depth": "combine",
    "packed_grammar_mask": "combine",
    "proposal_probabilities_dtype": "combine",
    "row_shard_prefill": "deployment",
    "row_shard_attention": "deployment",
    "steering_sidecar": "combine",
    "packed_prefill": "combine",
    "wide_packed_prefill": "combine",
    "full_4k_packed_prefill": "combine",
    "prefill_w4a4_mx": "combine",
    "prefill_w4a4_mx_p1_only": "combine",
    "draft_w4a4_mx": "combine",
    "interleaved_kv_pages": "combine",
    "dp_ep": "deployment",
    "ep_dispatch_codec": "combine",
    "ep_combine_codec": "combine",
    "ep_expert_layout": "target_weight",
    "ep_max_local_tokens": "deployment",
    "dp_ep_verify_w4a4_mx": "combine",
    "dp_ep_verify_w4a4_mx_min_tokens": "combine",
    "dp_ep_verify_w4a4_mx_p1_only": "combine",
    "ep_hetero_recv_tokens": "deployment",
    "dp_ep_narrow_max_fleet_concurrency": "deployment",
    "dp_ep_narrow_dma_mxfp8": "combine",
    "dp_ep_prefill_tbo": "deployment",
    "dp_ep_verify_tbo": "deployment",
    "dp_ep_verify_tbo_min_tokens": "deployment",
    "dp_ep_tbo_reserve_sms": "deployment",
    "dp_ep_coexec_prefill": "deployment",
    "ep_coexec_prefill_max_tokens": "deployment",
    "dp_ep_cp_prefill": "deployment",
    "dp_ep_cp_zigzag": "deployment",
    "dp_ep_cp_group_sizes": "deployment",
    "ep_cp_prefill_max_tokens": "deployment",
    "dp_ep_cp_terminal_prefill": "deployment",
    "ep_cp_terminal_prefill_max_tokens": "deployment",
    "dp_ep_cp_sharded_kv_decode": "deployment",
    "dp_ep_cp_sharded_kv_group_size": "deployment",
    "dp_ep_cp_sharded_kv_capacities": "deployment",
    "ep_tbo_hetero_recv_tokens": "deployment",
    "ep_prefill_tbo_min_tokens": "deployment",
    "prefill_ep_dispatch_codec": "combine",
    "prefill_ep_combine_codec": "combine",
    "ep_shadow_experts": "target_weight",
    "ep_shadow_selection": "target_weight",
    "ep_shadow_profile_sha256": "target_weight",
    "ep_shadow_layer_experts_preset": "target_weight",
    "ep_shadow_layer_experts": "target_weight",
    "ep_shadow_csf_w13_record_capacity": "target_weight",
    "ep_shadow_csf_w2_record_capacity": "target_weight",
    "ep_shadow_csf_quantization": "target_weight",
    "ep_streaming_bar1": "deployment",
}


def _normalize_manifest_scope(scope: object) -> str | None:
    raw = getattr(scope, "value", scope)
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return _PARAMETER_SCOPE_BY_INT.get(raw)
    if not isinstance(raw, str):
        return None
    normalized = raw.strip().lower()
    for prefix in (
        "preparation_parameter_scope_",
        "preparation_parameterscope.",
        "parameterscope.",
        "parameter_scope_",
        "scope.",
    ):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):]
            break
    return normalized if normalized in _MANIFEST_PARAMETER_SCOPES else None


def _is_strict_int(value: object) -> bool:
    return type(value) is int


def _is_sequence_not_bytes(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, memoryview))


def _same_strict_value(left: object, right: object) -> bool:
    if _is_sequence_not_bytes(left) and _is_sequence_not_bytes(right):
        return len(left) == len(right) and all(
            _same_strict_value(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def _validate_strict_capacity_vector(
    raw: object,
    *,
    key: str,
    budgets: tuple[int, ...],
    num_layers: int,
) -> tuple[int, ...]:
    """Validate a per-layer CSF capacity list before any int coercion."""
    if not _is_sequence_not_bytes(raw):
        raise ValueError(f"{key} must be a sequence of {num_layers} integers, got {type(raw).__name__}")
    if len(raw) != num_layers:
        raise ValueError(f"{key} has {len(raw)} layers; expected {num_layers}")
    result: list[int] = []
    for layer, value in enumerate(raw):
        if not _is_strict_int(value):
            raise ValueError(f"{key}[{layer}] must be an integer (not bool/float/str), got {value!r}")
        if value < 0:
            raise ValueError(f"{key}[{layer}] ({value}) must be non-negative")
        if budgets[layer] == 0:
            if value != 0:
                raise ValueError(f"{key}[{layer}] ({value}) must be 0 for a K_l=0 shadow layer")
        else:
            if value < 16 or value % 16 != 0:
                raise ValueError(
                    f"{key}[{layer}] ({value}) must be >= 16 and divisible by 16 for an active shadow layer"
                )
            if value > MAX_U32_ALIGNED_CSF_CAPACITY:
                raise ValueError(
                    f"{key}[{layer}] ({value}) exceeds aligned u32 limit ({MAX_U32_ALIGNED_CSF_CAPACITY})"
                )
        result.append(value)
    return tuple(result)


def _validate_strict_layer_budgets(
    raw: object,
    *,
    shadow_experts: int,
    num_layers: int,
) -> tuple[int, ...]:
    """Validate an elastic per-layer shadow budget vector against Ember admission bounds."""
    if not _is_sequence_not_bytes(raw):
        raise ValueError(
            f"ep_shadow_layer_experts must be a sequence of {num_layers} integers, got {type(raw).__name__}"
        )
    if len(raw) != num_layers:
        raise ValueError(f"ep_shadow_layer_experts has {len(raw)} layers; expected {num_layers}")
    if shadow_experts > MAX_ELASTIC_EP_SHADOW_EXPERTS:
        raise ValueError(
            f"ep_shadow_experts ({shadow_experts}) exceeds elastic maximum "
            f"({MAX_ELASTIC_EP_SHADOW_EXPERTS}) when ep_shadow_layer_experts is present"
        )
    budgets: list[int] = []
    for layer, value in enumerate(raw):
        if not _is_strict_int(value):
            raise ValueError(
                f"ep_shadow_layer_experts[{layer}] must be an integer, got {value!r}"
            )
        if value < 0 or value > MAX_ELASTIC_EP_SHADOW_EXPERTS or value > shadow_experts:
            raise ValueError(
                f"ep_shadow_layer_experts[{layer}] ({value}) must be in "
                f"[0, {min(shadow_experts, MAX_ELASTIC_EP_SHADOW_EXPERTS)}]"
            )
        budgets.append(value)
    if not any(budgets):
        raise ValueError("ep_shadow_layer_experts must allocate at least one active shadow slot")
    return tuple(budgets)


def _shadow_profile_identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _shadow_profile_path_identity(info):
    return (info.st_mode, *_shadow_profile_identity(info))


def _require_regular_ep_shadow_profile_path(profile_path: Path) -> bytes:
    """Read and return a bounded, stable regular-file ``--ep-shadow-profile`` snapshot."""
    try:
        lstat_before = os.lstat(profile_path)
    except OSError as exc:
        raise ValueError(
            f"--ep-shadow-profile file cannot be read at {profile_path}: {exc}"
        ) from exc
    if not (stat.S_ISREG(lstat_before.st_mode) or stat.S_ISLNK(lstat_before.st_mode)):
        raise ValueError(
            f"--ep-shadow-profile file at {profile_path} must be a regular file"
        )
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(profile_path, flags)
    except OSError as exc:
        raise ValueError(
            f"--ep-shadow-profile file cannot be read at {profile_path}: {exc}"
        ) from exc
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(
                f"--ep-shadow-profile file at {profile_path} must be a regular file"
            )
        if before.st_size > MAX_EP_SHADOW_PROFILE_BYTES:
            raise ValueError(
                f"--ep-shadow-profile file at {profile_path} exceeds 128 MiB"
            )
        chunks = []
        remaining = before.st_size + 1
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw_bytes = b"".join(chunks)
        after = os.fstat(fd)
    except OSError as exc:
        raise ValueError(
            f"--ep-shadow-profile file cannot be read at {profile_path}: {exc}"
        ) from exc
    finally:
        os.close(fd)
    if (
        len(raw_bytes) != before.st_size
        or _shadow_profile_identity(before) != _shadow_profile_identity(after)
    ):
        raise ValueError(f"--ep-shadow-profile file at {profile_path} changed while reading")
    try:
        stat_after = os.stat(profile_path)
        lstat_after = os.lstat(profile_path)
    except OSError as exc:
        raise ValueError(
            f"--ep-shadow-profile file at {profile_path} changed while reading: {exc}"
        ) from exc
    if (
        not stat.S_ISREG(stat_after.st_mode)
        or _shadow_profile_identity(stat_after) != _shadow_profile_identity(before)
    ):
        raise ValueError(f"--ep-shadow-profile file at {profile_path} changed while reading")
    if _shadow_profile_path_identity(lstat_after) != _shadow_profile_path_identity(lstat_before):
        raise ValueError(f"--ep-shadow-profile file at {profile_path} changed while reading")
    if stat.S_ISREG(lstat_before.st_mode) and _shadow_profile_identity(lstat_before) != _shadow_profile_identity(before):
        raise ValueError(f"--ep-shadow-profile file at {profile_path} changed while reading")
    if stat.S_ISLNK(lstat_before.st_mode):
        try:
            stat_final = os.stat(profile_path)
        except OSError as exc:
            raise ValueError(
                f"--ep-shadow-profile file at {profile_path} changed while reading: {exc}"
            ) from exc
        if (
            not stat.S_ISREG(stat_final.st_mode)
            or _shadow_profile_identity(stat_final) != _shadow_profile_identity(before)
        ):
            raise ValueError(f"--ep-shadow-profile file at {profile_path} changed while reading")
    return raw_bytes


def _resolve_config_shadow_budgets(config: Any, *, shadow_experts: int, num_layers: int) -> tuple[int, ...] | None:
    resolver = getattr(config, "ep_shadow_layer_budgets", None)
    raw = resolver() if callable(resolver) else resolver
    if raw is not None:
        return _validate_strict_layer_budgets(raw, shadow_experts=shadow_experts, num_layers=num_layers)
    profile = getattr(config, "ep_shadow_profile", None)
    if isinstance(profile, str) and profile.strip():
        profile_path = Path(profile).expanduser()
        raw_bytes = _require_regular_ep_shadow_profile_path(profile_path)
        raw = parse_ep_shadow_layer_budgets_bytes(
            raw_bytes,
            num_layers=num_layers,
            max_shadow_experts=shadow_experts,
            path=profile_path,
        )
        if raw is not None:
            return _validate_strict_layer_budgets(
                raw, shadow_experts=shadow_experts, num_layers=num_layers
            )
    preset = getattr(config, "ep_shadow_layer_experts", None)
    if isinstance(preset, str) and preset.strip():
        raw = preset_layer_budgets(
            preset,
            num_layers=num_layers,
            max_per_layer=min(shadow_experts, MAX_ELASTIC_EP_SHADOW_EXPERTS),
        )
        return _validate_strict_layer_budgets(raw, shadow_experts=shadow_experts, num_layers=num_layers)
    return None


def _resolve_plan_shadow_budgets(plan: Any, *, shadow_experts: int, num_layers: int) -> tuple[int, ...] | None:
    params = getattr(plan, "parameters", None)
    if params is None or shadow_experts <= 0:
        return None
    resolver = getattr(params, "_ep_shadow_layer_budgets", None)
    if callable(resolver):
        raw = resolver()
        if raw is not None:
            return _validate_strict_layer_budgets(raw, shadow_experts=shadow_experts, num_layers=num_layers)
        # A plan resolver that returns None may be hiding a configured but
        # missing/non-regular profile; fall through to the shared config
        # resolver so configured profile paths still fail closed.
    return _resolve_config_shadow_budgets(params, shadow_experts=shadow_experts, num_layers=num_layers)


def validate_rank_export_contract(
    config: Any,
    memory_report: Mapping[str, Any],
    *,
    num_layers: int = DEFAULT_NUM_LAYERS,
) -> None:
    """Fail-closed per-rank export contract audit called inside ``bootstrap.py::prepare_rank``.

    Verifies that the rank's prepared ``memory_report`` matches active preparation flags and
    emits complete, Ember-admission-valid shadow and CSF capacity metadata before returning
    ``PreparedModel`` to ``recipe.prepare`` / ``serve.py``.
    """
    if not isinstance(memory_report, Mapping):
        raise ValueError("prepared rank memory_report must be a mapping")

    dp_ep = bool(getattr(config, "dp_ep", False))
    if memory_report.get("dp_ep") is not dp_ep:
        raise ValueError(
            f"prepared rank memory_report dp_ep ({memory_report.get('dp_ep')!r}) "
            f"does not match config.dp_ep ({dp_ep!r})"
        )

    shadow_experts = getattr(config, "ep_shadow_experts", 0) if dp_ep else 0
    if not _is_strict_int(shadow_experts) or not 0 <= shadow_experts <= MAX_EP_SHADOW_EXPERTS:
        raise ValueError(
            f"config.ep_shadow_experts must be an integer in [0, {MAX_EP_SHADOW_EXPERTS}], "
            f"got {shadow_experts!r}"
        )
    reported_shadow = memory_report.get("ep_shadow_experts", 0)
    if not _is_strict_int(reported_shadow) or reported_shadow != shadow_experts:
        raise ValueError(
            f"prepared rank memory_report ep_shadow_experts ({reported_shadow!r}) "
            f"does not match config ({shadow_experts!r})"
        )

    if dp_ep:
        for key in ("ep_dispatch_codec", "ep_combine_codec", "ep_expert_layout"):
            expected = getattr(config, key, None)
            actual = memory_report.get(key)
            if not isinstance(actual, str) or not actual or actual != expected:
                raise ValueError(
                    f"prepared rank memory_report {key} ({actual!r}) does not match active config ({expected!r})"
                )
        ep_max_local = memory_report.get("ep_max_local_tokens")
        if not _is_strict_int(ep_max_local) or ep_max_local <= 0:
            raise ValueError(
                f"prepared rank memory_report ep_max_local_tokens must be a positive int, got {ep_max_local!r}"
            )
        for flag in (
            "dp_ep_prefill_tbo",
            "dp_ep_verify_tbo",
            "dp_ep_coexec_prefill",
            "dp_ep_cp_prefill",
            "dp_ep_cp_sharded_kv_decode",
        ):
            expected_flag = bool(getattr(config, flag, False))
            if memory_report.get(flag) is not expected_flag:
                raise ValueError(
                    f"prepared rank memory_report {flag} ({memory_report.get(flag)!r}) "
                    f"does not match config ({expected_flag!r})"
                )
        if getattr(config, "dp_ep_cp_prefill", False):
            if memory_report.get("dp_ep_cp_zigzag") is not True:
                raise ValueError("prepared rank memory_report missing dp_ep_cp_zigzag=True for --dp-ep-cp-prefill")
            cfg_world = getattr(config, "world_size", None)
            if _is_strict_int(cfg_world) and cfg_world not in SUPPORTED_CP_WORLD_SIZES:
                raise ValueError(
                    f"Ember admission rejects dp_ep_cp_prefill for world_size={cfg_world}; "
                    f"only world_size in {list(SUPPORTED_CP_WORLD_SIZES)} is supported"
                )
        if getattr(config, "dp_ep_cp_sharded_kv_decode", False):
            cfg_world = getattr(config, "world_size", None)
            if _is_strict_int(cfg_world) and cfg_world not in SUPPORTED_CP_WORLD_SIZES:
                raise ValueError(
                    f"Ember admission rejects dp_ep_cp_sharded_kv_decode for world_size={cfg_world}; "
                    f"only world_size in {list(SUPPORTED_CP_WORLD_SIZES)} is supported"
                )
        if getattr(config, "dp_ep_verify_w4a4_mx", False):
            if memory_report.get("dp_ep_verify_w4a4_mx") is not True:
                raise ValueError("prepared rank memory_report missing dp_ep_verify_w4a4_mx=True")
            expected_min = getattr(config, "dp_ep_verify_w4a4_mx_min_tokens", None)
            if memory_report.get("dp_ep_verify_w4a4_mx_min_tokens") != expected_min:
                raise ValueError(
                    "prepared rank memory_report dp_ep_verify_w4a4_mx_min_tokens mismatch"
                )
        narrow_conc = getattr(config, "dp_ep_narrow_max_fleet_concurrency", 0)
        if narrow_conc > 0:
            if memory_report.get("dp_ep_narrow_max_fleet_concurrency") != narrow_conc:
                raise ValueError(
                    "prepared rank memory_report dp_ep_narrow_max_fleet_concurrency mismatch"
                )
            if getattr(config, "dp_ep_narrow_dma_mxfp8", False) and memory_report.get("dp_ep_narrow_dma_mxfp8") is not True:
                raise ValueError("prepared rank memory_report missing dp_ep_narrow_dma_mxfp8=True")

    prefill_dma = getattr(config, "prefill_dma_codec", "bf16")
    if prefill_dma != "bf16" and memory_report.get("prefill_dma_codec") != prefill_dma:
        raise ValueError(
            f"prepared rank memory_report prefill_dma_codec ({memory_report.get('prefill_dma_codec')!r}) "
            f"does not match active config ({prefill_dma!r})"
        )
    for active_bool in (
        "prefill_w4a4_mx",
        "draft_w4a4_mx",
        "full_4k_packed_prefill",
        "interleaved_kv_pages",
        "packed_grammar_mask",
    ):
        if getattr(config, active_bool, False) and memory_report.get(active_bool) is not True:
            raise ValueError(f"prepared rank memory_report missing {active_bool}=True")
    sa_depth = getattr(config, "sa_extension_depth", 0)
    if sa_depth and memory_report.get("sa_extension_depth") != sa_depth:
        raise ValueError(
            f"prepared rank memory_report sa_extension_depth ({memory_report.get('sa_extension_depth')!r}) "
            f"does not match active config ({sa_depth!r})"
        )
    spec_sched = getattr(config, "speculative_schedule", None)
    if spec_sched is not None and (spec_sched != "fused" or "speculative_schedule" in memory_report):
        if memory_report.get("speculative_schedule") != spec_sched:
            raise ValueError(
                f"prepared rank memory_report speculative_schedule "
                f"({memory_report.get('speculative_schedule')!r}) does not match config ({spec_sched!r})"
            )
    split_drafts = getattr(config, "split_speculative_drafts", None)
    if split_drafts is not None and (bool(split_drafts) or "split_speculative_drafts" in memory_report):
        if memory_report.get("split_speculative_drafts") != split_drafts:
            raise ValueError(
                f"prepared rank memory_report split_speculative_drafts "
                f"({memory_report.get('split_speculative_drafts')!r}) does not match config ({split_drafts!r})"
            )

    # Validate shadow and CSF scale metadata emitted by prepare_rank.
    reported_budgets = memory_report.get("ep_shadow_layer_experts")
    w13 = memory_report.get("ep_shadow_csf_w13_record_capacity")
    w2 = memory_report.get("ep_shadow_csf_w2_record_capacity")
    quant = memory_report.get("ep_shadow_csf_quantization")

    if shadow_experts == 0:
        stale = [
            key
            for key, val in (
                ("ep_shadow_layer_experts", reported_budgets),
                ("ep_shadow_csf_w13_record_capacity", w13),
                ("ep_shadow_csf_w2_record_capacity", w2),
                ("ep_shadow_csf_quantization", quant),
            )
            if val is not None
        ]
        if stale:
            raise ValueError(
                "prepared rank memory_report carries stale shadow metadata when ep_shadow_experts=0: "
                + ", ".join(stale)
            )
        return

    config_budgets = _resolve_config_shadow_budgets(
        config, shadow_experts=shadow_experts, num_layers=num_layers
    )
    if reported_budgets is not None:
        validated_budgets = _validate_strict_layer_budgets(
            reported_budgets, shadow_experts=shadow_experts, num_layers=num_layers
        )
        if config_budgets is None:
            raise ValueError(
                "prepared rank memory_report declared unexpected ep_shadow_layer_experts "
                "for a uniform shadow config"
            )
        if validated_budgets != config_budgets:
            raise ValueError(
                "prepared rank memory_report ep_shadow_layer_experts diverged from config layer budgets"
            )
        effective_budgets = validated_budgets
    else:
        if config_budgets is not None:
            raise ValueError(
                "prepared rank memory_report omitted ep_shadow_layer_experts for an elastic shadow config"
            )
        effective_budgets = (shadow_experts,) * num_layers

    csf_active = getattr(config, "expert_scale_compression", None) == "csf"
    if csf_active:
        if w13 is None or w2 is None:
            raise ValueError(
                "prepared rank memory_report omitted ep_shadow_csf_w13_record_capacity / "
                "ep_shadow_csf_w2_record_capacity for a CSF shadow export"
            )
        _validate_strict_capacity_vector(
            w13, key="ep_shadow_csf_w13_record_capacity", budgets=effective_budgets, num_layers=num_layers
        )
        _validate_strict_capacity_vector(
            w2, key="ep_shadow_csf_w2_record_capacity", budgets=effective_budgets, num_layers=num_layers
        )
        if not isinstance(quant, str) or quant not in CSF_QUANTIZATIONS:
            raise ValueError(
                f"prepared rank memory_report ep_shadow_csf_quantization must be one of "
                f"{sorted(CSF_QUANTIZATIONS)}, got {quant!r}"
            )
    else:
        stale_csf = [
            key
            for key, val in (
                ("ep_shadow_csf_w13_record_capacity", w13),
                ("ep_shadow_csf_w2_record_capacity", w2),
                ("ep_shadow_csf_quantization", quant),
            )
            if val is not None
        ]
        if stale_csf:
            raise ValueError(
                "prepared rank memory_report carries stale CSF metadata for non-CSF shadow export: "
                + ", ".join(stale_csf)
            )


def validate_prepared_csf_rank_reports(
    plan: Any,
    prepared: Any,
    *,
    num_layers: int = DEFAULT_NUM_LAYERS,
) -> tuple[tuple[int, ...], tuple[int, ...], str] | None:
    """Strictly validate per-rank prepared CSF shadow reports before registering capacities.

    Validates types before any ``int`` coercion, rejects partial or diverging rank reports,
    enforces Ember's aligned ``u32`` capacity limit and ``K_l == 0`` zeroing, and rejects
    stale CSF declarations on non-CSF exports.
    """
    params = getattr(plan, "parameters", None)
    checkpoint = getattr(plan, "checkpoint", None)
    if params is None or checkpoint is None:
        return None
    dp_ep = bool(getattr(params, "dp_ep", False))
    shadow_experts = getattr(params, "ep_shadow_experts", 0) if dp_ep else 0
    if not _is_strict_int(shadow_experts) or shadow_experts <= 0:
        return None

    csf_enabled = getattr(getattr(params, "expert_scale_compression", None), "encoding", None) == "csf"
    report = getattr(prepared, "memory_report", None)
    if not isinstance(report, Mapping):
        if csf_enabled:
            raise ValueError(
                "prepared export missing memory_report for a CSF shadow export"
            )
        return None
    ranks = report.get("ranks")
    if isinstance(ranks, (list, tuple)) and ranks:
        rank_reports = list(ranks)
    else:
        rank_reports = [report]

    layer_budgets = _resolve_plan_shadow_budgets(
        plan, shadow_experts=shadow_experts, num_layers=num_layers
    )
    effective_budgets = layer_budgets if layer_budgets is not None else (shadow_experts,) * num_layers

    observed: list[tuple[tuple[int, ...], tuple[int, ...], str]] = []
    for idx, entry in enumerate(rank_reports):
        if not isinstance(entry, Mapping):
            raise ValueError(f"prepared memory_report rank[{idx}] must be a mapping")
        w13 = entry.get("ep_shadow_csf_w13_record_capacity")
        w2 = entry.get("ep_shadow_csf_w2_record_capacity")
        quant = entry.get("ep_shadow_csf_quantization")
        if w13 is None and w2 is None:
            if quant is not None and not csf_enabled:
                raise ValueError(
                    "prepared rank memory_report declared stale ep_shadow_csf_quantization "
                    "for a non-CSF shadow export"
                )
            continue
        if not csf_enabled:
            raise ValueError(
                "prepared rank memory_report declared stale EP shadow CSF capacities "
                "for a non-CSF shadow export"
            )
        if w13 is None or w2 is None:
            raise ValueError(
                "prepared rank memory_report declared only one of "
                "ep_shadow_csf_w13_record_capacity / ep_shadow_csf_w2_record_capacity"
            )
        w13_tuple = _validate_strict_capacity_vector(
            w13,
            key="ep_shadow_csf_w13_record_capacity",
            budgets=effective_budgets,
            num_layers=num_layers,
        )
        w2_tuple = _validate_strict_capacity_vector(
            w2,
            key="ep_shadow_csf_w2_record_capacity",
            budgets=effective_budgets,
            num_layers=num_layers,
        )
        if quant is None:
            raise ValueError(
                "prepared rank memory_report omitted ep_shadow_csf_quantization "
                "alongside EP shadow CSF capacities"
            )
        if not isinstance(quant, str) or quant not in CSF_QUANTIZATIONS:
            raise ValueError(
                f"prepared rank memory_report ep_shadow_csf_quantization must be one of "
                f"{sorted(CSF_QUANTIZATIONS)}, got {quant!r}"
            )
        observed.append((w13_tuple, w2_tuple, quant))

    if not observed:
        if csf_enabled:
            raise ValueError(
                "prepared rank memory_report omitted ep_shadow_csf_w13_record_capacity / "
                "ep_shadow_csf_w2_record_capacity for a CSF shadow export"
            )
        return None
    if len(observed) != len(rank_reports):
        raise ValueError(
            "only a subset of prepared ranks reported EP shadow CSF record capacities"
        )
    first = observed[0]
    if any(item != first for item in observed[1:]):
        raise ValueError(
            "prepared ranks diverged on EP shadow CSF record capacities across ranks"
        )
    return first


@dataclass(frozen=True)
class CheckpointCsfConsistencyResult:
    """Outcome of comparing manifest/prepared CSF shadow capacities against checkpoint headers."""

    checked: bool
    quantization: str | None
    expected_w13: tuple[int, ...] | None
    expected_w2: tuple[int, ...] | None
    issues: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


def _inspect_checkpoint_csf_source(
    source: str | Path | Mapping[str, object] | Any,
    *,
    num_shadow_experts: int,
    layer_shadow_experts: Sequence[int] | None,
    text: Mapping[str, Any] = TEXT_GEOMETRY,
) -> tuple[tuple[int, ...], tuple[int, ...], str] | None:
    """Inspect a checkpoint directory path, tensor header map, or checkpoint object for CSF capacities.

    A present non-directory local ``repository`` path fails closed with ``ValueError``; a
    genuinely absent repository path still returns ``None`` for native-scale checkpoints.
    """
    if source is None:
        return None
    if isinstance(source, (str, Path)):
        return inspect_checkpoint_csf_shadow_metadata_strict(
            source,
            num_shadow_experts=num_shadow_experts,
            layer_shadow_experts=layer_shadow_experts,
            text=text,
        )

    tensors = source if isinstance(source, Mapping) else getattr(source, "tensors", None)
    if isinstance(tensors, Mapping):
        num_layers = int(text["num_hidden_layers"])
        observed_encodings: set[str] = set()
        for key, entry in tensors.items():
            if not isinstance(key, str) or not key.startswith("layers."):
                continue
            matched_suffix = next(
                (suffix for suffix in _CSF_EXCEPTION_RECORD_WIDTHS if key.endswith(suffix)),
                None,
            )
            if matched_suffix is None:
                continue
            record_width, quant_name = _CSF_EXCEPTION_RECORD_WIDTHS[matched_suffix]
            observed_encodings.add(quant_name)
            if isinstance(entry, Mapping) and "nbytes" in entry:
                nbytes = entry["nbytes"]
                if not _is_strict_int(nbytes) or nbytes < 0 or nbytes % record_width != 0:
                    raise ValueError(
                        f"checkpoint CSF tensor {key!r} nbytes ({nbytes!r}) must be a non-negative "
                        f"multiple of {record_width}"
                    )
        if not observed_encodings:
            return None
        if len(observed_encodings) != 1:
            raise ValueError(
                f"checkpoint mixes compact CSF scale encodings across layers: {sorted(observed_encodings)}"
            )
        w13, w2 = dp_ep_shadow_csf_layer_capacities(
            checkpoint_tensors=tensors,
            num_shadow_experts=num_shadow_experts,
            layer_shadow_experts=layer_shadow_experts,
            text=text,
        )
        masked_w13, masked_w2 = mask_ep_shadow_csf_capacities(
            w13_caps=w13,
            w2_caps=w2,
            num_shadow_experts=num_shadow_experts,
            layer_shadow_experts=layer_shadow_experts,
            text=text,
        )
        return masked_w13, masked_w2, next(iter(observed_encodings))

    repo = getattr(source, "repository", None)
    if isinstance(repo, str) and repo:
        repo_path = Path(repo).expanduser()
        try:
            os.lstat(repo_path)
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError as exc:
            raise ValueError(
                f"checkpoint repository path cannot be inspected at {repo_path}: {exc}"
            ) from exc
        if not repo_path.is_dir():
            raise ValueError(f"checkpoint repository path must be a directory: {repo_path}")
        return _inspect_checkpoint_csf_source(
            repo_path,
            num_shadow_experts=num_shadow_experts,
            layer_shadow_experts=layer_shadow_experts,
            text=text,
        )
    return None


def audit_checkpoint_csf_consistency(
    checkpoint_source: str | Path | Mapping[str, object] | Any,
    *,
    w13_caps: Sequence[int],
    w2_caps: Sequence[int],
    quantization: str | None = None,
    num_shadow_experts: int,
    layer_shadow_experts: Sequence[int] | None = None,
    text: Mapping[str, Any] = TEXT_GEOMETRY,
) -> CheckpointCsfConsistencyResult:
    """Compare declared CSF shadow capacities & quantization against checkpoint safetensors headers.

    When ``checkpoint_source`` contains pre-compressed CSF exception tensors on disk (or in a
    header mapping), verifies exact per-layer equality with the masked checkpoint capacities and
    (when declared) quantization encoding. Native-scale checkpoints (compressed online during
    ``prepare_rank``) return ``checked=False, issues=()``.
    """
    try:
        inspected = _inspect_checkpoint_csf_source(
            checkpoint_source,
            num_shadow_experts=num_shadow_experts,
            layer_shadow_experts=layer_shadow_experts,
            text=text,
        )
    except ValueError as exc:
        return CheckpointCsfConsistencyResult(
            checked=True,
            quantization=None,
            expected_w13=None,
            expected_w2=None,
            issues=(f"checkpoint CSF inspection failed: {exc}",),
        )
    if inspected is None:
        return CheckpointCsfConsistencyResult(
            checked=False,
            quantization=None,
            expected_w13=None,
            expected_w2=None,
            issues=(),
        )
    expected_w13, expected_w2, expected_quant = inspected
    issues: list[str] = []
    if quantization is not None and quantization != expected_quant:
        issues.append(
            f"ep_shadow_csf_quantization ({quantization!r}) disagrees with checkpoint "
            f"CSF exception encoding ({expected_quant!r})"
        )
    for key, actual_seq, expected_seq in (
        ("ep_shadow_csf_w13_record_capacity", tuple(w13_caps), expected_w13),
        ("ep_shadow_csf_w2_record_capacity", tuple(w2_caps), expected_w2),
    ):
        if len(actual_seq) != len(expected_seq):
            issues.append(
                f"{key} length ({len(actual_seq)}) disagrees with checkpoint layer count ({len(expected_seq)})"
            )
            continue
        if actual_seq != expected_seq:
            mismatches = [
                f"layer {i}: declared={a} checkpoint={e}"
                for i, (a, e) in enumerate(zip(actual_seq, expected_seq))
                if a != e
            ]
            issues.append(
                f"{key} disagrees with checkpoint safetensors headers ("
                + ", ".join(mismatches[:6])
                + (", ..." if len(mismatches) > 6 else "")
                + ")"
            )
    return CheckpointCsfConsistencyResult(
        checked=True,
        quantization=expected_quant,
        expected_w13=expected_w13,
        expected_w2=expected_w2,
        issues=tuple(issues),
    )


def _check_ember_cp_admission_rules(
    manifest_map: Mapping[str, Any],
    *,
    world_size: int | None,
    issues: list[str],
) -> None:
    """Enforce Ember CpPrefillContract::validate and CpShardedKvDecodeContract::validate bounds.

    Catches recipe->Ember admission mismatches before core serialization (e.g. DP8 enabling
    CP2/4 subgroups rejected by CpPrefillContract::validate, and narrow_lanes=3 rounding to
    batch bucket 4 in ``dp_ep_cp_sharded_kv_capacities`` rejected by
    CpShardedKvDecodeContract::validate). Also mirrors Ember's 16,384-token CP prefill
    ceiling, strictly ascending CP subgroup declaration, sorted unique sharded-KV decode
    capacities bounded by the 64-lane narrow-mode cap, and required narrow-mode/declared
    CP subgroup cross-checks.
    """
    valid_groups: list[int] = []
    if manifest_map.get("dp_ep_cp_prefill") is True:
        if _is_strict_int(world_size) and world_size not in SUPPORTED_CP_WORLD_SIZES:
            issues.append(
                f"Ember admission rejects dp_ep_cp_prefill for world_size={world_size}; "
                f"only world_size in {list(SUPPORTED_CP_WORLD_SIZES)} is supported"
            )
        group_sizes = manifest_map.get("dp_ep_cp_group_sizes")
        if group_sizes is not None:
            if not _is_sequence_not_bytes(group_sizes) or not group_sizes:
                issues.append(
                    f"dp_ep_cp_group_sizes must be a non-empty list of integers in {{2, 4}}, got {group_sizes!r}"
                )
            else:
                previous_group = 0
                reported_unsorted = False
                for g in group_sizes:
                    if not _is_strict_int(g) or g not in SUPPORTED_CP_WORLD_SIZES:
                        issues.append(f"invalid dp_ep_cp_group_sizes entry {g!r}; expected 2 or 4")
                        continue
                    if g <= previous_group:
                        if not reported_unsorted:
                            issues.append(
                                f"dp_ep_cp_group_sizes ({group_sizes!r}) must be strictly ascending "
                                "without duplicates"
                            )
                            reported_unsorted = True
                    else:
                        previous_group = g
                    if _is_strict_int(world_size) and (g > world_size or world_size % g != 0):
                        issues.append(
                            f"dp_ep_cp_group_sizes entry {g} does not divide world_size ({world_size})"
                        )
                    valid_groups.append(g)
        cp_max = manifest_map.get("ep_cp_prefill_max_tokens")
        if cp_max is not None:
            if not _is_strict_int(cp_max) or not 1 <= cp_max <= MAX_EP_CP_PREFILL_TOKENS:
                issues.append(
                    f"ep_cp_prefill_max_tokens ({cp_max!r}) must be an integer in 1..={MAX_EP_CP_PREFILL_TOKENS}"
                )
            elif valid_groups:
                align = 2 * max(valid_groups)
                if cp_max % align != 0:
                    issues.append(
                        f"ep_cp_prefill_max_tokens ({cp_max}) must be divisible by 2 * max_cp_group ({align})"
                    )
        if manifest_map.get("dp_ep_cp_terminal_prefill") is True:
            term_max = manifest_map.get("ep_cp_terminal_prefill_max_tokens")
            if not _is_strict_int(term_max) or term_max <= 0:
                issues.append(
                    "dp_ep_cp_terminal_prefill=True requires positive integer ep_cp_terminal_prefill_max_tokens"
                )

    if manifest_map.get("dp_ep_cp_sharded_kv_decode") is True:
        if _is_strict_int(world_size) and world_size not in SUPPORTED_CP_WORLD_SIZES:
            issues.append(
                f"Ember admission rejects dp_ep_cp_sharded_kv_decode for world_size={world_size}; "
                f"only world_size in {list(SUPPORTED_CP_WORLD_SIZES)} is supported"
            )
        narrow_lanes = manifest_map.get("dp_ep_narrow_max_fleet_concurrency", 0)
        if not _is_strict_int(narrow_lanes) or not 0 <= narrow_lanes <= MAX_CP_SHARDED_KV_DECODE_BATCH:
            issues.append(
                f"dp_ep_narrow_max_fleet_concurrency ({narrow_lanes!r}) must be an integer in "
                f"0..={MAX_CP_SHARDED_KV_DECODE_BATCH} for dp_ep_cp_sharded_kv_decode"
            )
            narrow_lanes = 0
        elif narrow_lanes <= 0:
            issues.append(
                "Ember admission requires positive dp_ep_narrow_max_fleet_concurrency "
                "for dp_ep_cp_sharded_kv_decode"
            )
        group_size = manifest_map.get("dp_ep_cp_sharded_kv_group_size")
        if group_size is None:
            issues.append(
                "Ember admission requires dp_ep_cp_sharded_kv_group_size "
                "for dp_ep_cp_sharded_kv_decode"
            )
        else:
            if not _is_strict_int(group_size) or group_size not in SUPPORTED_CP_WORLD_SIZES:
                issues.append(
                    f"dp_ep_cp_sharded_kv_group_size ({group_size!r}) must be 2 or 4"
                )
            elif _is_strict_int(world_size) and (group_size > world_size or world_size % group_size != 0):
                issues.append(
                    f"dp_ep_cp_sharded_kv_group_size ({group_size}) does not divide world_size ({world_size})"
                )
            if (
                _is_strict_int(group_size)
                and group_size in SUPPORTED_CP_WORLD_SIZES
                and manifest_map.get("dp_ep_cp_prefill") is True
                and valid_groups
                and group_size not in valid_groups
            ):
                issues.append(
                    f"dp_ep_cp_sharded_kv_group_size ({group_size}) is not declared in "
                    f"dp_ep_cp_group_sizes ({manifest_map.get('dp_ep_cp_group_sizes')!r})"
                )
        caps = manifest_map.get("dp_ep_cp_sharded_kv_capacities")
        if caps is None:
            issues.append(
                "Ember admission requires dp_ep_cp_sharded_kv_capacities "
                "for dp_ep_cp_sharded_kv_decode"
            )
        else:
            if not _is_sequence_not_bytes(caps) or not caps or any(not _is_strict_int(c) or c <= 0 for c in caps):
                issues.append(
                    f"dp_ep_cp_sharded_kv_capacities must be a non-empty list of positive ints, got {caps!r}"
                )
            else:
                if list(caps) != sorted(set(caps)):
                    issues.append(
                        f"dp_ep_cp_sharded_kv_capacities ({list(caps)!r}) must be sorted "
                        "without duplicates"
                    )
                max_cap = max(caps)
                if max_cap > MAX_CP_SHARDED_KV_DECODE_BATCH:
                    issues.append(
                        f"dp_ep_cp_sharded_kv_capacities max ({max_cap}) exceeds {MAX_CP_SHARDED_KV_DECODE_BATCH}"
                    )
                if narrow_lanes > 0 and max_cap > narrow_lanes:
                    issues.append(
                        f"Ember admission rejects dp_ep_cp_sharded_kv_capacities max ({max_cap}) > "
                        f"dp_ep_narrow_max_fleet_concurrency ({narrow_lanes})"
                    )


def _check_ember_shadow_admission_rules(
    manifest_map: Mapping[str, Any],
    *,
    num_layers: int,
    csf_expected: bool,
    issues: list[str],
) -> None:
    """Enforce Ember EpShadowContract::validate rules beyond base shadow_manifest_audit.py."""
    shadow_experts = manifest_map.get("ep_shadow_experts", 0)
    if not _is_strict_int(shadow_experts) or shadow_experts <= 0:
        return
    has_layers = "ep_shadow_layer_experts" in manifest_map
    has_digest = "ep_shadow_profile_sha256" in manifest_map
    selection = manifest_map.get("ep_shadow_selection")
    if has_layers and shadow_experts > MAX_ELASTIC_EP_SHADOW_EXPERTS:
        issues.append(
            f"Ember admission rejects ep_shadow_experts ({shadow_experts}) > "
            f"{MAX_ELASTIC_EP_SHADOW_EXPERTS} whenever ep_shadow_layer_experts is present"
        )
    if (has_layers or has_digest) and selection is None:
        issues.append(
            "Ember admission requires explicit ep_shadow_selection when "
            "ep_shadow_profile_sha256 or ep_shadow_layer_experts is present"
        )
    if selection == "router_correction_bias" and has_digest and not has_layers:
        issues.append(
            "Ember admission requires ep_shadow_layer_experts when "
            "ep_shadow_selection='router_correction_bias' carries ep_shadow_profile_sha256"
        )
    if csf_expected:
        for key in CSF_CAPACITY_KEYS:
            caps = manifest_map.get(key)
            if _is_sequence_not_bytes(caps) and len(caps) == num_layers:
                for layer, val in enumerate(caps):
                    if _is_strict_int(val) and val > MAX_U32_ALIGNED_CSF_CAPACITY:
                        issues.append(
                            f"{key}[{layer}] ({val}) exceeds Ember aligned u32 limit "
                            f"({MAX_U32_ALIGNED_CSF_CAPACITY})"
                        )


def _collect_manifest_contract_expectations(
    params: Any,
    *,
    world_size: int | None,
    require_csf_capacities: bool,
) -> tuple[dict[str, Any], dict[str, Any], frozenset[str]]:
    """Return ``(required, known_values, forbidden_keys)`` derived from ``params``.

    - ``required`` maps every active manifest key to its exact expected value, or ``None`` when
      presence with a non-null value is required (e.g. digest or per-layer capacity vectors).
    - ``known_values`` maps manifest keys that may be omitted when at default to their exact
      active-plan value, so stale or contradictory declarations fail closed if present.
    - ``forbidden_keys`` names manifest keys that must not appear because their feature is off.
    """
    required: dict[str, Any] = {}
    known_values: dict[str, Any] = {}
    forbidden: set[str] = set()

    scale_encoding = getattr(getattr(params, "expert_scale_compression", None), "encoding", None)
    if isinstance(scale_encoding, str) and scale_encoding:
        required["expert_scale_compression"] = scale_encoding
        known_values["expert_scale_compression"] = scale_encoding

    prefill_dma = getattr(params, "prefill_dma_codec", "bf16")
    known_values["prefill_dma_codec"] = prefill_dma
    if prefill_dma != "bf16":
        required["prefill_dma_codec"] = prefill_dma

    spec_sched = getattr(params, "speculative_schedule", "fused")
    known_values["speculative_schedule"] = spec_sched
    if spec_sched != "fused":
        required["speculative_schedule"] = spec_sched

    split_drafts = getattr(params, "split_speculative_drafts", 0)
    known_values["split_speculative_drafts"] = split_drafts
    if split_drafts:
        required["split_speculative_drafts"] = split_drafts

    sa_depth = getattr(params, "sa_extension_depth", 0)
    known_values["sa_extension_depth"] = sa_depth
    if sa_depth:
        required["sa_extension_depth"] = sa_depth

    packed_grammar = bool(getattr(params, "packed_grammar_mask", False))
    known_values["packed_grammar_mask"] = packed_grammar
    if packed_grammar:
        required["packed_grammar_mask"] = True

    prop_dtype = getattr(params, "proposal_probabilities_dtype", "auto")
    known_values["proposal_probabilities_dtype"] = prop_dtype
    if prop_dtype != "auto":
        required["proposal_probabilities_dtype"] = prop_dtype

    if hasattr(params, "mla_compute_mode"):
        mla_mode = getattr(params, "mla_compute_mode")
        known_values["mla_compute_mode"] = mla_mode
        if isinstance(mla_mode, str) and mla_mode != "bf16":
            required["mla_compute_mode"] = mla_mode

    nda = getattr(params, "native_dense_activations", None)
    if nda is not None:
        nda_enabled = bool(getattr(nda, "enabled", nda))
        known_values["native_dense_activations"] = nda_enabled
        if nda_enabled:
            required["native_dense_activations"] = True

    stream_overlap = getattr(params, "stream_overlap", None)
    if stream_overlap is not None:
        so_enabled = bool(getattr(stream_overlap, "enabled", stream_overlap))
        known_values["stream_overlap"] = so_enabled
        if not so_enabled:
            required["stream_overlap"] = False

    if hasattr(params, "steering_sidecar"):
        sidecar = getattr(params, "steering_sidecar")
        if isinstance(sidecar, str) and sidecar:
            required["steering_sidecar"] = sidecar
            known_values["steering_sidecar"] = sidecar
        else:
            forbidden.add("steering_sidecar")

    wide_packed = bool(getattr(params, "wide_packed_prefill", False))
    full_4k_packed = bool(getattr(params, "full_4k_packed_prefill", False))
    packed_active = bool(getattr(params, "packed_prefill", False) or wide_packed or full_4k_packed)
    if hasattr(params, "packed_prefill") or packed_active:
        known_values["packed_prefill"] = packed_active
    if packed_active:
        required["packed_prefill"] = True

    row_shard_attn = bool(getattr(params, "row_shard_attention", False))
    row_shard_pref = bool(getattr(params, "row_shard_prefill", False) or row_shard_attn)
    if hasattr(params, "row_shard_prefill") or row_shard_pref:
        known_values["row_shard_prefill"] = row_shard_pref
    if row_shard_pref:
        required["row_shard_prefill"] = True
    if hasattr(params, "row_shard_attention") or row_shard_attn:
        known_values["row_shard_attention"] = row_shard_attn
    if row_shard_attn:
        required["row_shard_attention"] = True

    for flag in (
        "wide_packed_prefill",
        "interleaved_kv_pages",
        "full_4k_packed_prefill",
        "prefill_w4a4_mx",
        "prefill_w4a4_mx_p1_only",
        "draft_w4a4_mx",
    ):
        flag_val = bool(getattr(params, flag, False))
        known_values[flag] = flag_val
        if flag_val:
            required[flag] = True

    offload = getattr(params, "tiered_moe_offload", None)
    if offload is not None:
        offload_enabled = bool(getattr(offload, "enabled", False))
        known_values["tiered_moe_offload"] = offload_enabled
        pred_mode = getattr(offload, "predictor_mode", "auto")
        known_values["offload_predictor"] = pred_mode
        pred_weights = getattr(offload, "predictor_weights", None)
        if offload_enabled:
            required["tiered_moe_offload"] = True
            if isinstance(pred_mode, str) and pred_mode != "auto":
                required["offload_predictor"] = pred_mode
            if isinstance(pred_weights, str) and pred_weights:
                required["offload_predictor_weights"] = pred_weights
                known_values["offload_predictor_weights"] = pred_weights
            else:
                forbidden.add("offload_predictor_weights")
        else:
            forbidden.add("offload_predictor_weights")

    spec = getattr(params, "speculation", None)
    if spec is not None:
        vps = bool(getattr(params, "vocabulary_parallel_sampling", False))
        known_values["speculation.vocabulary_parallel_sampling"] = vps
        if vps:
            required["speculation.vocabulary_parallel_sampling"] = True
        dq = getattr(params, "draft_quantization", None)
        if dq is not None:
            for attr, mkey in (
                ("draft_head_quantization", "speculation.draft_head_quantization"),
                ("draft_body_quantization", "speculation.draft_body_quantization"),
                ("markov_head_quantization", "speculation.markov_head_quantization"),
            ):
                qval = getattr(dq, attr, None)
                if isinstance(qval, str) and qval:
                    required[mkey] = qval
                    known_values[mkey] = qval
                else:
                    forbidden.add(mkey)
    elif hasattr(params, "speculation"):
        forbidden.update(
            {
                "speculation.vocabulary_parallel_sampling",
                "speculation.draft_head_quantization",
                "speculation.draft_body_quantization",
                "speculation.markov_head_quantization",
            }
        )

    if not getattr(params, "dp_ep", False):
        return required, known_values, frozenset(forbidden)

    required["dp_ep"] = True
    required["ep_dispatch_codec"] = params.ep_dispatch_codec
    required["ep_combine_codec"] = params.ep_combine_codec
    required["ep_expert_layout"] = params.ep_expert_layout
    if callable(getattr(params, "effective_ep_max_local_tokens", None)):
        required["ep_max_local_tokens"] = params.effective_ep_max_local_tokens(world_size)

    if getattr(params, "dp_ep_verify_w4a4_mx", False):
        required["dp_ep_verify_w4a4_mx"] = True
        required["dp_ep_verify_w4a4_mx_min_tokens"] = params.dp_ep_verify_w4a4_mx_min_tokens
        p1_only = bool(getattr(params, "dp_ep_verify_w4a4_mx_p1_only", False))
        known_values["dp_ep_verify_w4a4_mx_p1_only"] = p1_only
        if p1_only:
            required["dp_ep_verify_w4a4_mx_p1_only"] = True
    else:
        forbidden.update(
            {
                "dp_ep_verify_w4a4_mx",
                "dp_ep_verify_w4a4_mx_min_tokens",
                "dp_ep_verify_w4a4_mx_p1_only",
            }
        )

    hetero_recv = getattr(params, "ep_hetero_recv_tokens", 0)
    if hetero_recv > 0:
        required["ep_hetero_recv_tokens"] = hetero_recv
    else:
        forbidden.add("ep_hetero_recv_tokens")

    narrow_conc = getattr(params, "dp_ep_narrow_max_fleet_concurrency", 0)
    if narrow_conc > 0:
        required["dp_ep_narrow_max_fleet_concurrency"] = narrow_conc
        narrow_dma = bool(getattr(params, "dp_ep_narrow_dma_mxfp8", False))
        known_values["dp_ep_narrow_dma_mxfp8"] = narrow_dma
        if narrow_dma:
            required["dp_ep_narrow_dma_mxfp8"] = True
    else:
        forbidden.update({"dp_ep_narrow_max_fleet_concurrency", "dp_ep_narrow_dma_mxfp8"})

    if getattr(params, "dp_ep_prefill_tbo", False):
        required["dp_ep_prefill_tbo"] = True
        tbo_hetero_fn = getattr(params, "effective_ep_tbo_hetero_recv_tokens", None)
        if callable(tbo_hetero_fn):
            tbo_hetero_recv = tbo_hetero_fn(world_size)
            if _is_strict_int(tbo_hetero_recv) and tbo_hetero_recv > 0:
                required["ep_tbo_hetero_recv_tokens"] = tbo_hetero_recv
                required["ep_prefill_tbo_min_tokens"] = PREFILL_TBO_MIN_TOKENS
            else:
                forbidden.update({"ep_tbo_hetero_recv_tokens", "ep_prefill_tbo_min_tokens"})
    else:
        forbidden.update(
            {"dp_ep_prefill_tbo", "ep_tbo_hetero_recv_tokens", "ep_prefill_tbo_min_tokens"}
        )

    verify_tbo_min = getattr(params, "dp_ep_verify_tbo_min_tokens", DP_EP_VERIFY_TBO_MIN_TOKENS)
    effective_verify_tbo_min = getattr(params, "effective_dp_ep_verify_tbo_min_tokens", None)
    if callable(effective_verify_tbo_min):
        verify_tbo_min = effective_verify_tbo_min(world_size)
    if getattr(params, "dp_ep_verify_tbo", False):
        required["dp_ep_verify_tbo"] = True
        known_values["dp_ep_verify_tbo_min_tokens"] = verify_tbo_min
        if verify_tbo_min != DP_EP_VERIFY_TBO_MIN_TOKENS:
            required["dp_ep_verify_tbo_min_tokens"] = verify_tbo_min
    else:
        forbidden.update({"dp_ep_verify_tbo", "dp_ep_verify_tbo_min_tokens"})

    reserve_sms = int(getattr(params, "dp_ep_tbo_reserve_sms", 8))
    known_values["dp_ep_tbo_reserve_sms"] = reserve_sms
    if reserve_sms != 8:
        required["dp_ep_tbo_reserve_sms"] = reserve_sms

    if getattr(params, "dp_ep_coexec_prefill", False):
        required["dp_ep_coexec_prefill"] = True
        slab_fn = getattr(params, "effective_ep_slab_max_local_tokens", None)
        if callable(slab_fn):
            coexec_max = min(
                slab_fn(world_size),
                getattr(params, "ep_hetero_recv_tokens", 0),
                getattr(params, "prefill_chunk", 0),
            )
            if coexec_max > 0:
                required["ep_coexec_prefill_max_tokens"] = coexec_max
    else:
        forbidden.update({"dp_ep_coexec_prefill", "ep_coexec_prefill_max_tokens"})

    if getattr(params, "dp_ep_cp_prefill", False):
        required["dp_ep_cp_prefill"] = True
        required["dp_ep_cp_zigzag"] = True
        required["dp_ep_cp_group_sizes"] = None
        required["ep_cp_prefill_max_tokens"] = None
        cp_caps_fn = getattr(params, "effective_cp_prefill_capacities", None)
        if callable(cp_caps_fn):
            cp_catalog = cp_caps_fn(world_size=world_size)
            if cp_catalog:
                required["dp_ep_cp_group_sizes"] = sorted(cp_catalog)
                required["ep_cp_prefill_max_tokens"] = max(max(caps) for caps in cp_catalog.values())
        cp_term_fn = getattr(params, "effective_cp_terminal_prefill_capacities", None)
        if callable(cp_term_fn):
            term_catalog = cp_term_fn(world_size=world_size)
            if term_catalog:
                required["dp_ep_cp_terminal_prefill"] = True
                required["ep_cp_terminal_prefill_max_tokens"] = max(
                    max(caps) for caps in term_catalog.values()
                )
            else:
                forbidden.update({"dp_ep_cp_terminal_prefill", "ep_cp_terminal_prefill_max_tokens"})
    else:
        forbidden.update(
            {
                "dp_ep_cp_prefill",
                "dp_ep_cp_zigzag",
                "dp_ep_cp_group_sizes",
                "ep_cp_prefill_max_tokens",
                "dp_ep_cp_terminal_prefill",
                "ep_cp_terminal_prefill_max_tokens",
            }
        )

    if getattr(params, "dp_ep_cp_sharded_kv_decode", False):
        required["dp_ep_cp_sharded_kv_decode"] = True
        required["dp_ep_cp_sharded_kv_group_size"] = (
            world_size if (_is_strict_int(world_size) and world_size in SUPPORTED_CP_WORLD_SIZES) else None
        )
        required["dp_ep_cp_sharded_kv_capacities"] = None
        sharded_caps_fn = getattr(params, "effective_cp_sharded_kv_decode_capacities", None)
        if callable(sharded_caps_fn):
            sharded_caps = sharded_caps_fn(world_size=world_size)
            if sharded_caps:
                required["dp_ep_cp_sharded_kv_capacities"] = list(sharded_caps)
    else:
        forbidden.update(
            {
                "dp_ep_cp_sharded_kv_decode",
                "dp_ep_cp_sharded_kv_group_size",
                "dp_ep_cp_sharded_kv_capacities",
            }
        )

    prefill_ep_disp = getattr(params, "prefill_ep_dispatch_codec", "auto")
    if prefill_ep_disp != "auto":
        required["prefill_ep_dispatch_codec"] = prefill_ep_disp
    else:
        forbidden.add("prefill_ep_dispatch_codec")

    prefill_ep_comb = getattr(params, "prefill_ep_combine_codec", "auto")
    if prefill_ep_comb != "auto":
        required["prefill_ep_combine_codec"] = prefill_ep_comb
    else:
        forbidden.add("prefill_ep_combine_codec")

    if getattr(params, "ep_shadow_experts", 0) > 0:
        shadow_profile = getattr(params, "ep_shadow_profile", None)
        required["ep_shadow_experts"] = params.ep_shadow_experts
        required["ep_shadow_selection"] = (
            "router_correction_bias"
            if shadow_profile is None or ep_shadow_profile_is_budget_only_profile(shadow_profile)
            else "profile"
        )
        if getattr(params, "ep_shadow_layer_experts", None) is not None:
            required["ep_shadow_layer_experts_preset"] = params.ep_shadow_layer_experts.strip()
        else:
            forbidden.add("ep_shadow_layer_experts_preset")
        if (
            shadow_profile is not None
            or getattr(params, "ep_shadow_layer_experts", None) is not None
        ):
            required.setdefault("ep_shadow_profile_sha256", None)
        else:
            forbidden.add("ep_shadow_profile_sha256")
        if require_csf_capacities:
            required.setdefault("ep_shadow_csf_w13_record_capacity", None)
            required.setdefault("ep_shadow_csf_w2_record_capacity", None)
            required.setdefault("ep_shadow_csf_quantization", None)
        else:
            forbidden.update((*CSF_CAPACITY_KEYS, "ep_shadow_csf_quantization"))
    else:
        forbidden.update(
            {
                "ep_shadow_experts",
                "ep_shadow_selection",
                "ep_shadow_profile_sha256",
                "ep_shadow_layer_experts_preset",
                "ep_shadow_layer_experts",
                *CSF_CAPACITY_KEYS,
                "ep_shadow_csf_quantization",
            }
        )

    streaming_bar1_fn = getattr(params, "effective_ep_streaming_bar1", None)
    if callable(streaming_bar1_fn):
        if streaming_bar1_fn():
            required["ep_streaming_bar1"] = True
        else:
            forbidden.add("ep_streaming_bar1")

    return required, known_values, frozenset(forbidden)


def audit_prepared_export_manifest(
    plan: Any,
    prepared: Any,
    *,
    snapshot: str | Path | None = None,
    num_layers: int = DEFAULT_NUM_LAYERS,
) -> tuple[str, ...]:
    """Audit post-``prepare()`` DeepSeek V4.1 manifest, shadow, and CSF contracts.

    Returns a tuple of human-readable issues (empty tuple means pass). Called by
    ``validate_prepared_export_manifest`` inside ``recipe.py::prepare`` before returning
    ``prepared`` to ``serve.py`` / ``export_core``.
    """
    params = getattr(plan, "parameters", None)
    if params is None:
        return ()
    manifest_fn = getattr(params, "manifest_parameters", None)
    if not callable(manifest_fn):
        return ()

    context = getattr(plan, "parameter_context", None)
    if context is None:
        context = SimpleNamespace(
            checkpoint=getattr(plan, "checkpoint", None),
            world_size=getattr(plan, "world_size", None),
            gpus=(),
            explicit_flags=frozenset(),
        )
    world_size = getattr(context, "world_size", None)
    if world_size is None:
        world_size = getattr(plan, "world_size", None)

    issues: list[str] = []
    entries = manifest_fn(context)
    manifest_map: dict[str, Any] = {}
    for entry in entries:
        if not isinstance(entry, tuple) or len(entry) != 3:
            issues.append(f"malformed manifest_parameters entry: {entry!r}")
            continue
        key, raw_scope, value = entry
        if not isinstance(key, str) or not key:
            issues.append(f"manifest_parameters key must be a non-empty string, got {key!r}")
            continue
        if value is None:
            issues.append(f"manifest parameter {key} must not be null")
            continue
        if key in manifest_map:
            issues.append(f"duplicate manifest parameter {key}")
            continue
        scope = _normalize_manifest_scope(raw_scope)
        if scope is None:
            issues.append(f"manifest parameter {key} has unrecognized scope {raw_scope!r}")
        else:
            expected_scope = _EXPECTED_MANIFEST_PARAMETER_SCOPES.get(key)
            if expected_scope is not None and scope != expected_scope:
                issues.append(
                    f"manifest parameter {key} has scope {scope!r}; expected {expected_scope!r}"
                )
        manifest_map[key] = value

    dp_ep = bool(getattr(params, "dp_ep", False))
    shadow_experts = getattr(params, "ep_shadow_experts", 0) if dp_ep else 0
    scale_encoding = getattr(getattr(params, "expert_scale_compression", None), "encoding", None)
    csf_expected = bool(dp_ep and shadow_experts > 0 and scale_encoding == "csf")

    required, known_values, forbidden = _collect_manifest_contract_expectations(
        params,
        world_size=world_size,
        require_csf_capacities=csf_expected,
    )
    for key, expected_val in required.items():
        if key not in manifest_map:
            issues.append(f"active export setting missing required manifest parameter {key}")
            continue
        if expected_val is not None and not _same_strict_value(manifest_map[key], expected_val):
            issues.append(
                f"manifest parameter {key} ({manifest_map[key]!r}) disagrees with active plan "
                f"setting ({expected_val!r})"
            )

    for key, actual_val in manifest_map.items():
        if key == "ep_ping_pong" and dp_ep:
            if actual_val is not False:
                issues.append(
                    f"manifest parameter ep_ping_pong ({actual_val!r}) is unsupported; "
                    "DeepSeek V4.1 recipe exports ping-pong disabled"
                )
            continue
        if key in forbidden or (
            not dp_ep and key.startswith(_DP_EP_MANIFEST_KEY_PREFIXES)
        ):
            issues.append(
                f"manifest parameter {key} ({actual_val!r}) is stale/unexpected for the active plan"
            )
            continue
        if key == "expert_scale_compression" and scale_encoding is None:
            if actual_val not in ("native", "none"):
                issues.append(
                    f"manifest parameter expert_scale_compression ({actual_val!r}) disagrees with "
                    f"active native scale plan"
                )
            continue
        if key in known_values and not _same_strict_value(actual_val, known_values[key]):
            issues.append(
                f"manifest parameter {key} ({actual_val!r}) disagrees with active plan "
                f"setting ({known_values[key]!r})"
            )

    # Verify elastic layer budget vector matches the active plan when configured (and is absent when uniform).
    if dp_ep and shadow_experts > 0:
        try:
            plan_budgets = _resolve_plan_shadow_budgets(
                plan, shadow_experts=shadow_experts, num_layers=num_layers
            )
        except ValueError as exc:
            issues.append(str(exc))
            plan_budgets = None
        emitted_budgets = manifest_map.get("ep_shadow_layer_experts")
        if plan_budgets is not None:
            if emitted_budgets is None:
                issues.append(
                    "active elastic shadow profile/preset missing ep_shadow_layer_experts in manifest"
                )
            elif not _same_strict_value(emitted_budgets, list(plan_budgets)):
                issues.append(
                    "manifest ep_shadow_layer_experts disagrees with active plan shadow budgets"
                )
        elif emitted_budgets is not None:
            issues.append(
                "manifest declared unexpected ep_shadow_layer_experts for a uniform shadow plan"
            )

    # Project flat metadata for shadow_manifest_audit.audit_shadow_manifest without masking
    # emitted expert_scale_compression declarations, and enforce Ember admission bounds.
    shadow_projection = dict(manifest_map)
    if "expert_scale_compression" not in shadow_projection and scale_encoding is None:
        shadow_projection["expert_scale_compression"] = None
    shadow_audit = audit_shadow_manifest(
        shadow_projection,
        num_layers=num_layers,
        require_csf_capacities=csf_expected if (dp_ep and shadow_experts > 0) else None,
    )
    issues.extend(shadow_audit.issues)
    _check_ember_cp_admission_rules(
        manifest_map,
        world_size=world_size,
        issues=issues,
    )
    _check_ember_shadow_admission_rules(
        manifest_map,
        num_layers=num_layers,
        csf_expected=csf_expected,
        issues=issues,
    )

    # Cross-check prepared rank memory_report(s) against the emitted manifest parameters.
    report = getattr(prepared, "memory_report", None)
    if not isinstance(report, Mapping):
        if csf_expected:
            issues.append("prepared export missing memory_report for CSF shadow export")
    else:
        ranks = report.get("ranks")
        rank_reports = list(ranks) if isinstance(ranks, (list, tuple)) and ranks else [report]
        for idx, entry in enumerate(rank_reports):
            if not isinstance(entry, Mapping):
                issues.append(f"prepared memory_report rank[{idx}] is not a mapping")
                continue
            if dp_ep and shadow_experts > 0 and csf_expected:
                for key in (*CSF_CAPACITY_KEYS, "ep_shadow_csf_quantization"):
                    rank_val = entry.get(key)
                    if rank_val is None:
                        issues.append(
                            f"rank[{idx}] prepared memory_report omitted {key} for CSF shadow export"
                        )
                    elif key in manifest_map and not _same_strict_value(rank_val, manifest_map[key]):
                        issues.append(
                            f"rank[{idx}] prepared {key} disagrees with emitted manifest parameter"
                        )
            if dp_ep and "ep_shadow_layer_experts" in manifest_map:
                rank_budgets = entry.get("ep_shadow_layer_experts")
                if rank_budgets is None:
                    issues.append(
                        f"rank[{idx}] prepared memory_report omitted ep_shadow_layer_experts"
                    )
                elif not _same_strict_value(rank_budgets, manifest_map["ep_shadow_layer_experts"]):
                    issues.append(
                        f"rank[{idx}] prepared ep_shadow_layer_experts disagrees with emitted manifest"
                    )
            elif dp_ep and shadow_experts > 0 and entry.get("ep_shadow_layer_experts") is not None:
                issues.append(
                    f"rank[{idx}] prepared memory_report declared unexpected ep_shadow_layer_experts "
                    f"for uniform shadow export"
                )

    # Checkpoint-header vs manifest CSF consistency check.
    if csf_expected and all(k in manifest_map for k in CSF_CAPACITY_KEYS):
        layer_budgets = manifest_map.get("ep_shadow_layer_experts")
        source = snapshot if snapshot is not None else getattr(plan, "checkpoint", None)
        if source is not None:
            csf_check = audit_checkpoint_csf_consistency(
                source,
                w13_caps=manifest_map["ep_shadow_csf_w13_record_capacity"],
                w2_caps=manifest_map["ep_shadow_csf_w2_record_capacity"],
                quantization=manifest_map.get("ep_shadow_csf_quantization"),
                num_shadow_experts=shadow_experts,
                layer_shadow_experts=layer_budgets,
            )
            issues.extend(csf_check.issues)

    # Deduplicate while preserving deterministic issue order.
    return tuple(dict.fromkeys(issues))


def validate_prepared_export_manifest(
    plan: Any,
    prepared: Any,
    *,
    snapshot: str | Path | None = None,
    num_layers: int = DEFAULT_NUM_LAYERS,
) -> None:
    """Raise ``ValueError`` if post-``prepare()`` export manifest, CSF, or shadow checks fail."""
    issues = audit_prepared_export_manifest(
        plan,
        prepared,
        snapshot=snapshot,
        num_layers=num_layers,
    )
    if issues:
        joined = "; ".join(issues)
        raise ValueError(f"DeepSeek V4.1 pre-pack export audit failed ({len(issues)} issue(s)): {joined}")

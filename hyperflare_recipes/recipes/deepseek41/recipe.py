# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 Flash checkpoint, parameters, and tensor-parallel memory geometry."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import hashlib
import json
import os
from pathlib import Path
import shlex
import stat
from types import MappingProxyType, SimpleNamespace
from typing import Any, ClassVar

from ignition import planning
from ignition.components.capacity import MAX_CONCURRENCY
from ignition.declaration import (
    Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange, SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    EXPLICIT_FLAGS_ATTR,
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
)
from .prefill_dma import PREFILL_DMA_CODECS, prefill_dma_wire_mode, validate_prefill_dma_codec
from .config import (
    DFLY2_REPOSITORY,
    DFLY2_REVISION,
    DP_EP_VERIFY_TBO_MIN_TOKENS,
    EP_MAX_LOCAL_TOKENS,
    TEXT_GEOMETRY,
    _parse_ep_shadow_layer_budgets,
    _split_packed_shapes,
    block_scaled_proposal_probabilities_enabled,
    dp_ep_collective_bytes,
    dp_ep_cp_collective_bytes,
    dp_ep_narrow_collective_bytes,
    dp_ep_narrow_weights_bytes,
    dp_ep_replicated_weights_bytes,
    dp_ep_shadow_experts_bytes,
    MAX_ELASTIC_EP_SHADOW_EXPERTS,
    MAX_EP_SHADOW_EXPERTS,
    ep_shadow_profile_is_budget_only_profile,
    read_ep_shadow_layer_budgets,
    draft_ep_max_local_tokens,
    narrow_batch_capacities,
    narrow_catalog_sizing,
    narrow_packed_speculative_shapes,
    replicated_attention_bytes,
    split_speculative_storage_bytes,
)
from .prefill_policy import cp_terminal_prefill_capacities
from .shadow_presets import PRESET_NAMES, preset_layer_budgets, preset_profile_sha256

_TRELLISMX_HEADROOM_OVERHEAD = 4 << 30
_STANDARD_HEADROOM_OVERHEAD = 8 << 30
_MAX_EP_SHADOW_PROFILE_BYTES = 128 << 20
_MAX_DFLY2_CONFIG_BYTES = 128 << 20
_DS41_WORLD_SIZES = (1, 2, 3, 4, 6, 8)
MAX_EP_SHADOW_PROFILE_BYTES = 128 << 20


def _read_ep_shadow_profile_snapshot(path: Path) -> bytes:
    """Read one regular or stable-symlink ``--ep-shadow-profile`` file as a bounded snapshot."""
    path = Path(path)
    base_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        entry_before = os.lstat(path)
        is_symlink = stat.S_ISLNK(entry_before.st_mode)
        if is_symlink:
            target_before = os.stat(path)
            if not stat.S_ISREG(target_before.st_mode):
                raise ValueError(
                    f"--ep-shadow-profile file must be a regular file at {path}"
                )
            expected_before = (
                target_before.st_dev,
                target_before.st_ino,
                target_before.st_size,
                target_before.st_mtime_ns,
                target_before.st_ctime_ns,
            )
            flags = base_flags
        elif stat.S_ISREG(entry_before.st_mode):
            expected_before = (
                entry_before.st_dev,
                entry_before.st_ino,
                entry_before.st_size,
                entry_before.st_mtime_ns,
                entry_before.st_ctime_ns,
            )
            flags = base_flags | getattr(os, "O_NOFOLLOW", 0)
        else:
            raise ValueError(
                f"--ep-shadow-profile file must be a regular file at {path}"
            )
        entry_identity = (
            entry_before.st_dev,
            entry_before.st_ino,
            entry_before.st_size,
            entry_before.st_mtime_ns,
            entry_before.st_ctime_ns,
        )
        fd = os.open(path, flags)
    except FileNotFoundError:
        raise ValueError(f"--ep-shadow-profile file does not exist: {path}") from None
    except OSError as exc:
        raise ValueError(
            f"--ep-shadow-profile file cannot be read at {path}: {exc}"
        ) from exc
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(
                f"--ep-shadow-profile file must be a regular file at {path}"
            )
        if before.st_size > MAX_EP_SHADOW_PROFILE_BYTES:
            raise ValueError(
                f"--ep-shadow-profile file exceeds 128 MiB at {path}"
            )
        identity = (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        if identity != expected_before:
            raise ValueError(
                f"--ep-shadow-profile file changed while reading at {path}"
            )
        chunks = []
        remaining = before.st_size + 1
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    if len(raw) != before.st_size or identity != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError(
            f"--ep-shadow-profile file changed while reading at {path}"
        )
    try:
        target_after = os.stat(path)
        entry_after = os.lstat(path)
    except OSError as exc:
        raise ValueError(
            f"--ep-shadow-profile file changed while reading at {path}: {exc}"
        ) from exc
    if not stat.S_ISREG(target_after.st_mode) or identity != (
        target_after.st_dev,
        target_after.st_ino,
        target_after.st_size,
        target_after.st_mtime_ns,
        target_after.st_ctime_ns,
    ):
        raise ValueError(
            f"--ep-shadow-profile file changed while reading at {path}"
        )
    if is_symlink:
        if not stat.S_ISLNK(entry_after.st_mode) or entry_identity != (
            entry_after.st_dev,
            entry_after.st_ino,
            entry_after.st_size,
            entry_after.st_mtime_ns,
            entry_after.st_ctime_ns,
        ):
            raise ValueError(
                f"--ep-shadow-profile file changed while reading at {path}"
            )
        try:
            target_final = os.stat(path)
        except OSError as exc:
            raise ValueError(
                f"--ep-shadow-profile file changed while reading at {path}: {exc}"
            ) from exc
        if not stat.S_ISREG(target_final.st_mode) or identity != (
            target_final.st_dev,
            target_final.st_ino,
            target_final.st_size,
            target_final.st_mtime_ns,
            target_final.st_ctime_ns,
        ):
            raise ValueError(
                f"--ep-shadow-profile file changed while reading at {path}"
            )
    elif not stat.S_ISREG(entry_after.st_mode) or identity != (
        entry_after.st_dev,
        entry_after.st_ino,
        entry_after.st_size,
        entry_after.st_mtime_ns,
        entry_after.st_ctime_ns,
    ):
        raise ValueError(
            f"--ep-shadow-profile file changed while reading at {path}"
        )
    return raw


def _rank_costs_table(
    state_row_bytes: int,
    *,
    low_overhead_worlds: tuple[int, ...] = (1,),
) -> MappingProxyType[int, RankCosts]:
    return MappingProxyType({
        world: RankCosts(
            state_row_bytes,
            113_920,
            _TRELLISMX_HEADROOM_OVERHEAD if world in low_overhead_worlds else _STANDARD_HEADROOM_OVERHEAD,
        )
        for world in _DS41_WORLD_SIZES
    })


@dataclass(frozen=True)
class DeepSeek41Checkpoint(Checkpoint):
    """DeepSeek V4.1 checkpoint carrying authoritative TrellisMX sidecar and CSF shadow metadata."""

    trellismx_sidecar_bytes: int | None = None
    ep_shadow_csf_w13_record_capacity: tuple[int, ...] | None = None
    ep_shadow_csf_w2_record_capacity: tuple[int, ...] | None = None
    ep_shadow_csf_quantization: str | None = None


def _trellismx_sidecar_bytes(checkpoint: Checkpoint | None) -> int | None:
    return getattr(checkpoint, "trellismx_sidecar_bytes", None)


_EP_SHADOW_CSF_RUNTIME_CAPACITIES: dict[
    tuple[str, str, tuple[int, ...] | None], tuple[tuple[int, ...], tuple[int, ...], str]
] = {}


def _normalize_ep_shadow_layer_budgets(
    layer_shadow_experts: tuple[int, ...] | list[int] | None,
) -> tuple[int, ...] | None:
    if layer_shadow_experts is None:
        return None
    return tuple(int(value) for value in layer_shadow_experts)


def _stat_identity(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _read_ep_shadow_layer_budgets_snapshot(
    path: Path,
    *,
    num_layers: int,
    max_shadow_experts: int,
) -> tuple[int, ...] | None:
    """Read per-layer shadow budgets from one bounded, non-blocking regular-file snapshot."""
    try:
        lstat_before = os.lstat(path)
    except FileNotFoundError as exc:
        raise ValueError(
            f"--ep-shadow-profile file does not exist or is not a regular file: {path}"
        ) from exc
    except OSError as exc:
        raise ValueError(
            f"--ep-shadow-profile file cannot be read at {path}: {exc}"
        ) from exc
    if not (stat.S_ISREG(lstat_before.st_mode) or stat.S_ISLNK(lstat_before.st_mode)):
        raise ValueError(f"--ep-shadow-profile must be a regular file: {path}")
    symlink_entry = stat.S_ISLNK(lstat_before.st_mode)
    if symlink_entry:
        try:
            target_before = os.stat(path)
        except FileNotFoundError as exc:
            raise ValueError(
                f"--ep-shadow-profile file does not exist or is not a regular file: {path}"
            ) from exc
        except OSError as exc:
            raise ValueError(
                f"--ep-shadow-profile file cannot be read at {path}: {exc}"
            ) from exc
        if not stat.S_ISREG(target_before.st_mode):
            raise ValueError(f"--ep-shadow-profile must be a regular file: {path}")
    else:
        target_before = lstat_before
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    if not symlink_entry:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError as exc:
        raise ValueError(
            f"--ep-shadow-profile file does not exist or is not a regular file: {path}"
        ) from exc
    except OSError as exc:
        raise ValueError(
            f"--ep-shadow-profile file cannot be read at {path}: {exc}"
        ) from exc
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"--ep-shadow-profile must be a regular file: {path}")
        if _stat_identity(before) != _stat_identity(target_before):
            raise ValueError(f"--ep-shadow-profile changed while reading: {path}")
        if before.st_size > _MAX_EP_SHADOW_PROFILE_BYTES:
            raise ValueError(
                f"--ep-shadow-profile exceeds {_MAX_EP_SHADOW_PROFILE_BYTES} bytes at {path}"
            )
        chunks: list[bytes] = []
        total = 0
        while total <= _MAX_EP_SHADOW_PROFILE_BYTES:
            try:
                chunk = os.read(fd, min(1 << 20, _MAX_EP_SHADOW_PROFILE_BYTES + 1 - total))
            except InterruptedError:
                continue
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_EP_SHADOW_PROFILE_BYTES:
                raise ValueError(
                    f"--ep-shadow-profile exceeds {_MAX_EP_SHADOW_PROFILE_BYTES} bytes at {path}"
                )
            chunks.append(chunk)
        after = os.fstat(fd)
        if (
            not stat.S_ISREG(after.st_mode)
            or _stat_identity(before) != _stat_identity(after)
            or total != before.st_size
        ):
            raise ValueError(f"--ep-shadow-profile changed while reading: {path}")
        snapshot_identity = _stat_identity(before)
        raw_bytes = b"".join(chunks)
    finally:
        os.close(fd)
    try:
        target_after = os.stat(path)
        entry_after = os.lstat(path)
        if symlink_entry:
            target_final = os.stat(path)
    except OSError as exc:
        raise ValueError(f"--ep-shadow-profile changed while reading: {path}") from exc
    if not stat.S_ISREG(target_after.st_mode) or _stat_identity(target_after) != snapshot_identity:
        raise ValueError(f"--ep-shadow-profile changed while reading: {path}")
    if symlink_entry:
        if (
            not stat.S_ISLNK(entry_after.st_mode)
            or (entry_after.st_mode, *_stat_identity(entry_after))
            != (lstat_before.st_mode, *_stat_identity(lstat_before))
        ):
            raise ValueError(f"--ep-shadow-profile changed while reading: {path}")
        if not stat.S_ISREG(target_final.st_mode) or _stat_identity(target_final) != snapshot_identity:
            raise ValueError(f"--ep-shadow-profile changed while reading: {path}")
    elif not stat.S_ISREG(entry_after.st_mode) or _stat_identity(entry_after) != snapshot_identity:
        raise ValueError(f"--ep-shadow-profile changed while reading: {path}")
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid --ep-shadow-profile JSON at {path}: {exc}") from exc
    return _parse_ep_shadow_layer_budgets(
        payload,
        num_layers=num_layers,
        max_shadow_experts=max_shadow_experts,
        path=path,
    )


def _checkpoint_cache_identity(checkpoint: Any) -> tuple[str, str] | None:
    repo = getattr(checkpoint, "repository", None)
    if not isinstance(repo, str) or not repo:
        return None
    rev = getattr(checkpoint, "revision", None)
    return repo, rev if isinstance(rev, str) else ""


def _register_ep_shadow_csf_capacities(
    checkpoint: Any,
    w13_caps: tuple[int, ...],
    w2_caps: tuple[int, ...],
    *,
    quantization: str = "mxfp4",
    layer_shadow_experts: tuple[int, ...] | None = None,
) -> None:
    ident = _checkpoint_cache_identity(checkpoint)
    if ident is None:
        return
    repo, rev = ident
    layer_shadow_experts = _normalize_ep_shadow_layer_budgets(layer_shadow_experts)
    entry = (tuple(int(v) for v in w13_caps), tuple(int(v) for v in w2_caps), quantization)
    _EP_SHADOW_CSF_RUNTIME_CAPACITIES[(repo, rev, layer_shadow_experts)] = entry
    if (
        layer_shadow_experts is not None
        and all(v > 0 for v in entry[0])
        and all(v > 0 for v in entry[1])
    ):
        _EP_SHADOW_CSF_RUNTIME_CAPACITIES[(repo, rev, None)] = entry


def _plan_ep_shadow_layer_budgets(plan: Any) -> tuple[int, ...] | None:
    params = getattr(plan, "parameters", None)
    resolver = getattr(params, "_ep_shadow_layer_budgets", None)
    if callable(resolver):
        budgets = resolver()
        if budgets is not None:
            return _normalize_ep_shadow_layer_budgets(budgets)
        return None
    profile = getattr(params, "ep_shadow_profile", None)
    shadow_experts = getattr(params, "ep_shadow_experts", 0)
    if not isinstance(profile, str) or not profile.strip() or int(shadow_experts or 0) <= 0:
        return None
    profile_path = Path(profile).expanduser()
    if not profile_path.is_file():
        raise ValueError(
            f"--ep-shadow-profile file does not exist or is not a regular file: {profile_path}"
        )
    budgets = read_ep_shadow_layer_budgets(
        profile_path,
        num_layers=int(TEXT_GEOMETRY["num_hidden_layers"]),
        max_shadow_experts=int(shadow_experts),
    )
    return _normalize_ep_shadow_layer_budgets(budgets)


def _register_snapshot_ep_shadow_csf_capacities(plan: Any, snapshot: Any) -> None:
    """Register local-checkpoint CSF capacities under the resolved per-layer shadow budgets."""
    params = getattr(plan, "parameters", None)
    if (
        params is None
        or not getattr(params, "dp_ep", False)
        or getattr(params, "ep_shadow_experts", 0) <= 0
        or getattr(getattr(params, "expert_scale_compression", None), "encoding", None) != "csf"
    ):
        return
    from .shadow_accounting import inspect_checkpoint_csf_shadow_metadata

    csf_meta = inspect_checkpoint_csf_shadow_metadata(snapshot)
    if csf_meta is None:
        return
    _register_ep_shadow_csf_capacities(
        plan.checkpoint,
        csf_meta[0],
        csf_meta[1],
        quantization=csf_meta[2],
        layer_shadow_experts=_plan_ep_shadow_layer_budgets(plan),
    )


def _record_prepared_ep_shadow_csf_capacities(plan: Any, prepared: Any) -> None:
    """Validate and register runtime-computed CSF shadow capacities from preparation output."""
    from .export_audit import validate_prepared_csf_rank_reports

    validated = validate_prepared_csf_rank_reports(plan, prepared)
    if validated is None:
        return
    w13_caps, w2_caps, quantization = validated
    layer_budgets = _plan_ep_shadow_layer_budgets(plan)
    _register_ep_shadow_csf_capacities(
        plan.checkpoint,
        w13_caps,
        w2_caps,
        quantization=quantization,
        layer_shadow_experts=layer_budgets,
    )


def _resolve_ep_shadow_csf_metadata(
    checkpoint: Any,
    *,
    num_shadow_experts: int,
    layer_shadow_experts: tuple[int, ...] | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...], str] | None:
    """Resolve per-layer CSF shadow record capacities and quantization for a checkpoint."""
    if checkpoint is None:
        return None
    w13_pre = getattr(checkpoint, "ep_shadow_csf_w13_record_capacity", None)
    w2_pre = getattr(checkpoint, "ep_shadow_csf_w2_record_capacity", None)
    if w13_pre is not None and w2_pre is not None:
        quant = getattr(checkpoint, "ep_shadow_csf_quantization", None) or "mxfp4"
        return tuple(int(v) for v in w13_pre), tuple(int(v) for v in w2_pre), str(quant)

    ident = _checkpoint_cache_identity(checkpoint)
    layer_shadow_experts = _normalize_ep_shadow_layer_budgets(layer_shadow_experts)
    if ident is not None:
        repo, rev = ident
        for budget_key in (layer_shadow_experts, None):
            cached = _EP_SHADOW_CSF_RUNTIME_CAPACITIES.get((repo, rev, budget_key))
            if cached is not None:
                return cached

    from collections.abc import Mapping
    from .shadow_accounting import (
        dp_ep_shadow_csf_layer_capacities,
        inspect_checkpoint_csf_shadow_metadata,
    )

    tensors = getattr(checkpoint, "tensors", None)
    if isinstance(tensors, Mapping):
        active_layer = 0
        if layer_shadow_experts is not None:
            active_layer = next(
                (idx for idx, budget in enumerate(layer_shadow_experts) if budget > 0),
                0,
            )
        probe = f"layers.{active_layer}.ffn.experts.0.w3.scale"
        if any(probe + suffix in tensors for suffix in (".mxfp4_csf_exceptions", ".csf32_exceptions")):
            w13_caps, w2_caps = dp_ep_shadow_csf_layer_capacities(
                checkpoint_tensors=tensors,
                num_shadow_experts=num_shadow_experts,
                layer_shadow_experts=layer_shadow_experts,
            )
            num_layers = int(TEXT_GEOMETRY["num_hidden_layers"])
            encodings: set[str] = set()
            for layer in range(num_layers):
                layer_probe = f"layers.{layer}.ffn.experts.0.w3.scale"
                for suffix, quantization in (
                    (".mxfp4_csf_exceptions", "mxfp4"),
                    (".csf32_exceptions", "nvfp4"),
                ):
                    if layer_probe + suffix in tensors:
                        encodings.add(quantization)
            if len(encodings) != 1:
                raise ValueError(
                    "checkpoint mixes compact CSF scale encodings across layers: "
                    f"{sorted(encodings)}"
                )
            quant = next(iter(encodings))
            return w13_caps, w2_caps, quant
        return None

    repo = getattr(checkpoint, "repository", None)
    if isinstance(repo, str) and repo:
        repo_path = Path(repo).expanduser()
        try:
            repo_info = os.lstat(repo_path)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise ValueError(f"cannot inspect local checkpoint repository {repo_path}: {exc}") from exc
        if stat.S_ISLNK(repo_info.st_mode):
            try:
                repo_info = repo_path.stat()
            except FileNotFoundError as exc:
                raise ValueError(f"local checkpoint repository symlink is dangling: {repo_path}") from exc
            except OSError as exc:
                raise ValueError(f"cannot inspect local checkpoint repository {repo_path}: {exc}") from exc
        if not stat.S_ISDIR(repo_info.st_mode):
            raise ValueError(f"local checkpoint repository path is not a directory: {repo_path}")
        inspected = inspect_checkpoint_csf_shadow_metadata(repo_path)
        if inspected is not None:
            return inspected
    return None


_DP_EP_STATUS_LABEL = "DP-Attn + EP-MoE"


def _validate_local_dfly2_config(local: Path) -> None:
    config_path = local / "config.json"
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(config_path, flags)
    except FileNotFoundError as exc:
        raise ValueError(
            f"local DFly2 config.json is missing or not a regular file: {config_path}"
        ) from exc
    except OSError as exc:
        raise ValueError(
            f"local DFly2 config.json cannot be read at {config_path}: {exc}"
        ) from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(
                f"local DFly2 config.json must be a regular file: {config_path}"
            )
        if info.st_size > _MAX_DFLY2_CONFIG_BYTES:
            raise ValueError(
                f"local DFly2 config.json exceeds {_MAX_DFLY2_CONFIG_BYTES} bytes: {config_path}"
            )
    finally:
        os.close(fd)


def _resolve_dfly2_checkpoint(snapshot, plan):
    local = Path(snapshot) / "dfly2"
    if os.path.lexists(local):
        _validate_local_dfly2_config(local)
        return str(local)
    from huggingface_hub import snapshot_download

    return str(snapshot_download(
        DFLY2_REPOSITORY,
        revision=DFLY2_REVISION,
        cache_dir=plan.hub_cache,
        allow_patterns=("config.json", "model.safetensors*", "*.index.json"),
    ))


@dataclass(frozen=True)
class DeepSeek41Parameters(RecipeParameters):
    """Preparation parameters for DeepSeek V4.1 Flash."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = ExpertScaleCompressionParameters(encoding="csf")
    tiered_moe_offload: TieredMoeOffloadParameters = TieredMoeOffloadParameters(
        offloaded_expert_bytes=288_777_830_400,
        default_predictor_model="deepseek41",
    )
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_body_choices=("mxfp8",),
        markov_head_choices=("nvfp4", "fp8"),
    )
    mla_compute_mode: str = param(
        "bf16",
        flag="--mla-compute-mode",
        group="advanced options",
        choices=("auto", "bf16"),
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="constrain MLA arithmetic while retaining packed KV storage and compatible kernel tuning",
    )
    vocabulary_parallel_sampling: bool = param(
        False,
        flag="--vocabulary-parallel-sampling",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        manifest_key="speculation.vocabulary_parallel_sampling",
        requires_speculation=True,
        default_label="full-vocabulary sampling",
        help="prepare vocabulary-sharded DSpark proposals and block rejection sampling",
        status_label=lambda v: "vocabulary-parallel block sampling" if v else None,
        in_dict=False,
    )
    prefill_dma_codec: str = param(
        "bf16",
        flag="--prefill-dma-codec",
        group="advanced options",
        choices=PREFILL_DMA_CODECS,
        scope=ParameterScope.COMBINE,
        default_label="bf16 lossless",
        help="prefill PCIe DMA all-reduce wire payload codec: 'bf16' lossless default,"
             " 'mxfp8' compresses both ring phases, 'mxfp8-ag' compresses allgather only,"
             " 'mxfp8-a2a' uses quantize-once MXFP8 all-to-all, 'mxfp8-2x2' uses four-rank"
             " 2x2 MXFP8 half exchanges, and 'mxfp4-a2a' uses four-rank MXFP4 all-to-all",
        status_label=lambda v: f"prefill DMA {v}" if v != "bf16" else None,
        in_dict=False,
    )
    speculative_schedule: str = param(
        "fused",
        flag="--speculative-schedule",
        group="advanced options",
        choices=("fused", "split", "both"),
        scope=ParameterScope.COMBINE,
        requires_speculation=True,
        default_label="fused",
        help="export schedule for adaptive packed speculative graphs: 'fused' emits combined"
             " packed-speculative graphs, 'split' emits paired packed-proposal and packed-verify"
             " graphs, and 'both' emits fused and split graphs side by side",
        status_label=lambda v: None if v == "fused" else f"speculative schedule ({v})",
        in_dict=False,
    )
    split_speculative_drafts: int = param(
        0,
        flag="--split-speculative-drafts",
        group="advanced options",
        metavar="N",
        value_type=int,
        scope=ParameterScope.COMBINE,
        requires_speculation=True,
        default_label="full draft depth",
        help="export split packed speculative graphs with a uniform shallow draft depth N"
             " (logical width N+1); 0 retains the configured full draft depth",
        status_label=lambda v: f"split speculative drafts ({v})" if v else None,
        in_dict=False,
    )
    sa_extension_depth: int = param(
        0,
        flag="--sa-extension-depth",
        group="advanced options",
        metavar="N",
        value_type=int,
        scope=ParameterScope.COMBINE,
        requires_speculation=True,
        default_label="off",
        help="extend full-vocabulary split verification width by N zero-DraftProbs point-mass"
             " suffix-automaton tail drafts (total verify width <= 16); requires --dp-ep and"
             " --speculative-schedule split or both",
        status_label=lambda v: f"SA tail extension (+{v})" if v else None,
        in_dict=False,
    )
    packed_grammar_mask: bool = param(
        False,
        flag="--packed-grammar-mask",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        requires_speculation=True,
        default_label="off",
        help="publish split proposal draft token IDs to packed_grammar_drafts and require a"
             " per-position packed_grammar_mask buffer on split verification graphs; requires"
             " --speculative-schedule split or both",
        status_label=lambda v: "per-position split grammar mask" if v else None,
        in_dict=False,
    )
    proposal_probabilities_dtype: str = param(
        "auto",
        flag="--proposal-probabilities-dtype",
        group="advanced options",
        choices=("auto", "float32", "bfloat16"),
        scope=ParameterScope.COMBINE,
        requires_speculation=True,
        default_label="auto",
        help="proposal probability buffer dtype for full-vocabulary DSpark speculation: 'auto'"
             " selects block-scaled BF16 when eligible, 'float32' keeps dense FP32 for A/B"
             " isolation or rollback, and 'bfloat16' requires block-scaled BF16 eligibility",
        status_label=lambda v: None if v == "auto" else f"proposal probabilities ({v})",
        in_dict=False,
    )
    row_shard_prefill: bool = param(
        False,
        flag="--row-shard-prefill",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="full-row all-reduce",
        help="reduce eligible prefill branch outputs into one contiguous row shard per rank,"
             " run row-local residual mixing on that shard, and gather normalized branch inputs back to full rows",
        status_label=lambda v: "row-sharded prefill" if v else None,
    )
    row_shard_attention: bool = param(
        False,
        flag="--row-shard-attention",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="also run eligible prefill attention layers on each rank's row shard using"
             " replicated attention projections and KV gathers; requires --row-shard-prefill",
        status_label=lambda v: "row-sharded attention" if v else None,
    )
    steering_sidecar: str | None = param(
        None,
        flag="--steering-sidecar",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a safetensors steering sidecar removing a layer direction from attention and shared-expert outputs, scaled per request by core_parameters.steering_scale in [0, 1]",
        status_label=lambda v: f"steering sidecar ({Path(v).name})" if v else None,
    )
    packed_prefill: bool = param(
        False,
        flag="--packed-prefill",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="prepare packed multi-request text-only terminal prefill graphs for concurrent"
             " short and prefix-warmed prompt bursts",
        status_label=lambda v: "packed prefill" if v else None,
    )
    wide_packed_prefill: bool = param(
        False,
        flag="--wide-packed-prefill",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="also prepare wide per-request (w > 128, p <= 2048) packed multi-request terminal"
             " prefill shapes using per-request bounded decoder suffix replay; requires --packed-prefill",
        status_label=lambda v: "wide packed prefill" if v else None,
    )
    full_4k_packed_prefill: bool = param(
        False,
        flag="--full-4k-packed-prefill",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="prepare full-4096 packed multi-request terminal prefill shapes"
             " ((2,2048,4096),(4,1024,4096),(8,512,4096),(16,256,4096)) and packed EncoderOnly"
             " prefill shapes (b{2,4,8}-p4096); requires --packed-prefill",
        status_label=lambda v: "full-4K packed prefill" if v else None,
        in_dict=False,
    )
    prefill_w4a4_mx: bool = param(
        False,
        flag="--prefill-w4a4-mx",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="enable SM120 native W4A4_MX (MXFP4xMXFP4) materialized MoE activations for large"
             " prefill chunks (T >= 512) while keeping decode and verify on W4A8_MX",
        status_label=lambda v: "prefill W4A4_MX MoE" if v else None,
        in_dict=False,
    )
    prefill_w4a4_mx_p1_only: bool = param(
        False,
        flag="--prefill-w4a4-mx-p1-only",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="use hybrid W4A4_MX Phase 1 with W4A8_MX Phase 2 for large prefill MoE;"
             " requires --prefill-w4a4-mx",
        status_label=lambda v: "prefill W4A4_MX P1-only" if v else None,
        in_dict=False,
    )
    dp_ep_verify_w4a4_mx: bool = param(
        False,
        flag="--dp-ep-verify-w4a4-mx",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.NONE,  # Emitted as ParameterScope.COMBINE by _active_dp_ep_parameters() when True.
        default_label="off",
        help="enable SM120 native W4A4_MX (MXFP4xMXFP4) materialized MoE activations on"
             " wide DP-EP packed-verify graphs with tokens >= --dp-ep-verify-w4a4-mx-min-tokens"
             " while keeping decode, narrow verify, and prefill on their existing precision;"
             " requires --dp-ep",
        status_label=lambda v: "verify W4A4_MX MoE" if v else None,
        in_dict=False,
    )
    dp_ep_verify_w4a4_mx_p1_only: bool = param(
        False,
        flag="--dp-ep-verify-w4a4-mx-p1-only",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.NONE,  # Emitted as ParameterScope.COMBINE by _active_dp_ep_parameters() when True.
        default_label="off",
        help="use hybrid W4A4_MX Phase 1 with W4A8_MX Phase 2 on wide DP-EP packed-verify MoE;"
             " requires --dp-ep-verify-w4a4-mx",
        status_label=lambda v: "verify W4A4_MX P1-only" if v else None,
        in_dict=False,
    )
    dp_ep_verify_w4a4_mx_min_tokens: int = param(
        128,
        flag="--dp-ep-verify-w4a4-mx-min-tokens",
        group="advanced options",
        metavar="N",
        value_type=int,
        min_value=1,
        max_value=4096,
        scope=ParameterScope.NONE,  # Emitted as ParameterScope.COMBINE by _active_dp_ep_parameters() when enabled.
        help="minimum packed-verify token count for --dp-ep-verify-w4a4-mx (default 128)",
        status_label=lambda v: f"verify W4A4_MX>={v} tokens" if v != 128 else None,
        in_dict=False,
    )
    draft_w4a4_mx: bool = param(
        False,
        flag="--draft-w4a4-mx",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="enable SM120 native W4A4_MX (MXFP4xMXFP4) materialized MoE activations for wide"
             " DP-EP DSpark draft-body graphs with >= 128 tokens (reusing --prefill-w4a4-mx-p1-only"
             " when set) while keeping decode, verify, and narrow proposal graphs on their existing"
             " precision; requires --prefill-w4a4-mx and --dp-ep",
        status_label=lambda v: "draft W4A4_MX MoE" if v else None,
        in_dict=False,
    )
    interleaved_kv_pages: bool = param(
        False,
        flag="--interleaved-kv-pages",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="pack all eight compressed latent and MXFP4 index KV planes into one"
             " 256B-aligned contiguous KV slab (113,920 B/page on DeepSeek V4.1-Flash)"
             " so host/NVMe page transfers and partial-page snapshots issue one"
             " contiguous copy per page",
        status_label=lambda v: "interleaved KV slab" if v else None,
        in_dict=False,
    )
    dp_ep: bool = param(
        False,
        flag="--dp-ep",
        group="advanced options",
        scope=ParameterScope.NONE,
        help="run DP-Attention (replicated 64-head attention, rank-local KV/DSA/Engram/head)"
             " + EP-MoE (token-deduplicated PCIe All-to-All); set concurrency with --max-concurrency-per-rank",
        status_label=lambda v: _DP_EP_STATUS_LABEL if v else None,
        in_dict=False,
    )
    max_concurrency_per_rank: int | None = param(
        None,
        flag="--max-concurrency-per-rank",
        group="advanced options",
        metavar="N",
        value_type=int,
        min_value=1,
        max_attr="max_concurrency_limit",
        scope=ParameterScope.NONE,
        help="maximum simultaneously active requests per DP rank under --dp-ep"
             " (total fleet slots = N * world_size; required instead of --max-concurrency with --dp-ep)",
        in_dict=False,
    )
    ep_dispatch_codec: str = param(
        "mxfp8",
        flag="--ep-dispatch-codec",
        group="advanced options",
        choices=("mxfp8", "bf16"),
        scope=ParameterScope.NONE,
        help="PCIe EP All-to-All dispatch wire codec under --dp-ep (mxfp8 matches W4A8_MX, bf16 is lossless)",
        in_dict=False,
    )
    ep_combine_codec: str = param(
        "bf16",
        flag="--ep-combine-codec",
        group="advanced options",
        choices=("bf16", "mxfp8", "mxfp4"),
        scope=ParameterScope.NONE,
        help="PCIe EP All-to-All combine wire codec under --dp-ep (bf16 is lossless default,"
             " mxfp8 cuts combine wire ~1.94x, mxfp4 cuts combine wire ~3.76x when supported by b12x)",
        in_dict=False,
    )
    prefill_ep_dispatch_codec: str = param(
        "auto",
        flag="--prefill-ep-dispatch-codec",
        group="advanced options",
        choices=("auto", "mxfp8", "mxfp4", "bf16"),
        scope=ParameterScope.NONE,
        help="optional prefill-only PCIe EP dispatch wire codec under --dp-ep aliased onto the base EP slab"
             " (auto inherits --ep-dispatch-codec; mxfp4 cuts dispatch wire 1.93x and feeds W4A4_MX MoE"
             " zero-copy on EncoderOnly and two-strip prefill layers while keeping decode/verify lossless;"
             " mxfp4 requires --prefill-w4a4-mx)",
        status_label=lambda v: f"prefill EP dispatch={v}" if v != "auto" else None,
        in_dict=False,
    )
    prefill_ep_combine_codec: str = param(
        "auto",
        flag="--prefill-ep-combine-codec",
        group="advanced options",
        choices=("auto", "bf16", "mxfp8", "mxfp4"),
        scope=ParameterScope.NONE,
        help="optional prefill/two-strip-TBO PCIe EP combine wire codec under --dp-ep aliased onto"
             " the base EP slab (auto inherits --ep-combine-codec; mxfp8 cuts combine wire ~1.94x"
             " and mxfp4 cuts combine wire ~3.76x on isolated EncoderOnly and two-strip TBO layers"
             " while keeping single-strip decode/verify waves lossless)",
        status_label=lambda v: f"prefill EP combine={v}" if v != "auto" else None,
        in_dict=False,
    )
    ep_expert_layout: str = param(
        "interleaved",
        flag="--ep-expert-layout",
        group="advanced options",
        choices=("interleaved", "contiguous"),
        scope=ParameterScope.NONE,
        help="EP routed expert partitioning across ranks under --dp-ep (interleaved balances hot experts)",
        in_dict=False,
    )
    ep_hetero_recv_tokens: int = param(
        0,
        flag="--ep-hetero-recv-tokens",
        group="advanced options",
        value_type=int,
        min_value=0,
        max_value=32768,
        scope=ParameterScope.NONE,
        help="minimum cross-rank total EP MoE receive token capacity per rank graph under --dp-ep"
             " for heterogeneous waves (summed across all ranks, at most world_size * 4096; 0=off)",
        status_label=lambda v: f"EP hetero-recv>={v}" if v > 0 else None,
        in_dict=False,
    )
    dp_ep_narrow_max_fleet_concurrency: int = param(
        0,
        flag="--dp-ep-narrow-max-fleet-concurrency",
        group="advanced options",
        metavar="N",
        value_type=int,
        min_value=0,
        max_value=64,
        scope=ParameterScope.NONE,  # Emitted as ParameterScope.DEPLOYMENT by _active_dp_ep_parameters() when > 0.
        requires_speculation=True,
        help="maximum fleet-wide concurrent requests served by embedded TP-Attention + EP-local-MoE"
             " (narrow-*) graphs inside a --dp-ep package (0=off, recommended 32, cap min(64,"
             " per-rank concurrency); fleet demand above N switches to wide DP-EP up to"
             " world_size * per-rank concurrency)",
        status_label=lambda v: f"narrow TP<={v} fleet" if v > 0 else None,
        in_dict=False,
    )
    dp_ep_narrow_dma_mxfp8: bool = param(
        False,
        flag="--dp-ep-narrow-dma-mxfp8",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.NONE,
        requires_speculation=True,
        default_label="off",
        help="compress both phases of pipelined narrow prefill TP reductions with lossy block-32"
             " MXFP8; requires narrow DP-EP graphs, stream overlap and at least 1024 prefill rows",
        status_label=lambda v: "narrow prefill DMA MXFP8" if v else None,
        in_dict=False,
    )
    dp_ep_prefill_tbo: bool = param(
        False,
        flag="--dp-ep-prefill-tbo",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.NONE,  # Emitted as ParameterScope.DEPLOYMENT by _active_dp_ep_parameters() when True.
        default_label="off",
        help="enable two-strip dual-channel pipelined DP-EP prefill overlap (T >= 1024) splitting"
             " the EP IPC slab into two half-width channels (0 extra slab VRAM at 4K chunk) to"
             " overlap dispatch(1) with routed MoE(0) and combine(0) with routed MoE(1);"
             " requires --dp-ep",
        status_label=lambda v: "DP-EP prefill TBO" if v else None,
        in_dict=False,
    )
    dp_ep_verify_tbo: bool = param(
        False,
        flag="--dp-ep-verify-tbo",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.NONE,  # Emitted as ParameterScope.DEPLOYMENT by _active_dp_ep_parameters() when True.
        default_label="off",
        help="enable two-strip dual-channel pipelined DP-EP decode/packed-verify overlap (default T >= 627)"
             " overlapping dispatch(1) with routed MoE(0) and combine(0) with routed MoE(1);"
             " requires --dp-ep",
        status_label=lambda v: "DP-EP verify TBO" if v else None,
        in_dict=False,
    )
    dp_ep_verify_tbo_min_tokens: int = param(
        DP_EP_VERIFY_TBO_MIN_TOKENS,
        flag="--dp-ep-verify-tbo-min-tokens",
        group="advanced options",
        metavar="N",
        value_type=int,
        min_value=78,
        max_value=DP_EP_VERIFY_TBO_MIN_TOKENS,
        scope=ParameterScope.NONE,
        help="minimum wide decode/verify graph tokens for --dp-ep-verify-tbo (78..627, default 627;"
             " when enabled at the default floor 627 it is capped to the largest actual wide"
             " speculation graph envelope down to 78); lowering this also limits single-strip"
             " heterogeneous waves below this floor",
        status_label=lambda v: f"DP-EP verify TBO>={v}" if v != DP_EP_VERIFY_TBO_MIN_TOKENS else None,
        in_dict=False,
    )
    dp_ep_tbo_reserve_sms: int = param(
        8,
        flag="--dp-ep-tbo-reserve-sms",
        group="advanced options",
        metavar="N",
        value_type=int,
        min_value=0,
        max_value=32,
        scope=ParameterScope.NONE,  # Emitted as ParameterScope.DEPLOYMENT by _active_dp_ep_parameters() when non-default.
        help="SMs reserved on PreparedRoutedExperts while dual-channel DP-EP TBO overlaps asynchronous"
             " EP dispatch/combine (0..32, default 8); requires --dp-ep with prefill or verify TBO",
        status_label=lambda v: f"DP-EP TBO reserve={v} SMs" if v != 8 else None,
        in_dict=False,
    )
    dp_ep_coexec_prefill: bool = param(
        False,
        flag="--dp-ep-coexec-prefill",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.NONE,  # Emitted as ParameterScope.DEPLOYMENT by _active_dp_ep_parameters() when True.
        default_label="off",
        help="export single-strip FullMainOnly (40-barrier, non-terminal) coexec_prefill{T} graphs"
             " that run live encoder prefill on layers 0..decoder_start-1 and zero-live EP-helper"
             " barriers on layers decoder_start..39 so prefill ranks co-execute lockstep alongside"
             " sibling Decode/SplitVerify ranks in one EP wave; requires --dp-ep and"
             " --ep-hetero-recv-tokens >= 512",
        status_label=lambda v: "DP-EP coexec prefill" if v else None,
        in_dict=False,
    )
    dp_ep_cp_prefill: bool = param(
        False,
        flag="--dp-ep-cp-prefill",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.NONE,  # Emitted as ParameterScope.DEPLOYMENT by _active_dp_ep_parameters() when True.
        default_label="off",
        help="export opt-in Context-Parallel + EP prefill graphs (cp4_prefill{T} and"
             " cp2_prefill{T}) with Zig-Zag balanced half-chunking over replicated DP-EP attention"
             " weights and EP4 MoE slabs (zero extra weight or EP slab VRAM); at world size 4,"
             " also emits chunk-bounded cp4_terminal_prefill{2048,4096} graphs that reuse the CP"
             " KV gather channel to replay the bounded decoder suffix and sample; requires --dp-ep",
        status_label=lambda v: "DP-EP CP prefill" if v else None,
        in_dict=False,
    )
    dp_ep_cp_sharded_kv_decode: bool = param(
        False,
        flag="--dp-ep-cp-sharded-kv-decode",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.NONE,  # Emitted as ParameterScope.DEPLOYMENT by _active_dp_ep_parameters() when True.
        default_label="off",
        help="export opt-in Context-Parallel sharded-KV decode graphs (cp{G}_decode{B},"
             " cp{G}_speculative{B}x1, cp{G}_packed-proposal{B}x{W}-drafts{D},"
             " cp{G}_packed-verify{B}x{V}-drafts{D}-tokens{P}) with page-striped 1/W KV sharding,"
             " DcpAllToAll Q gather + LSE reduce-scatter, and exact global top-512 merge over"
             " Narrow TP4 weights (0 B extra weight VRAM); requires --dp-ep and"
             " --dp-ep-narrow-max-fleet-concurrency > 0 on 2 or 4 GPUs",
        status_label=lambda v: "DP-EP CP sharded-KV decode" if v else None,
        in_dict=False,
    )
    ep_shadow_experts: int = param(
        0,
        flag="--ep-shadow-experts",
        group="advanced options",
        metavar="K",
        value_type=int,
        min_value=0,
        max_value=MAX_EP_SHADOW_EXPERTS,
        scope=ParameterScope.NONE,  # Emitted as ParameterScope.TARGET_WEIGHT by _active_dp_ep_parameters() when > 0.
        help="maximum number of hot remote routed experts replicated per main decoder layer into local"
             " shadow MoE slots under --dp-ep to avoid cross-rank PCIe Dispatch/Combine transfers"
             " (0=off, recommended 4 or 8, up to 64 uniform or 16 with elastic profile shadow_experts"
             " budgets); requires --dp-ep",
        status_label=lambda v: f"EP shadow={v}/layer" if v > 0 else None,
        in_dict=False,
    )
    ep_shadow_profile: str | None = param(
        None,
        flag="--ep-shadow-profile",
        group="advanced options",
        metavar="PATH",
        scope=ParameterScope.NONE,
        help="optional JSON profile of per-layer expert routing counts or remote expert IDs used"
             " with --ep-shadow-experts, or a budget-only profile with only a top-level"
             " shadow_experts per-layer slot budget list/dict (routing then falls back to"
             " checkpoint router correction bias); requires --dp-ep and --ep-shadow-experts > 0",
        status_label=lambda v: "EP shadow profile" if v else None,
        in_dict=False,
    )
    ep_shadow_layer_experts: str | None = param(
        None,
        flag="--ep-shadow-layer-experts",
        group="advanced options",
        metavar="PRESET",
        choices=PRESET_NAMES,
        scope=ParameterScope.NONE,
        help="elastic per-layer shadow-slot preset measured from the v0.4.0 205.6M-token routing"
             " census: k2 (80 slots, average K=2), k4 (160), k6 (240), or k8 (320), with zero slots"
             " on cold layers L30/L31/L33/L35/L38/L39; requires --dp-ep, derives the maximum"
             " --ep-shadow-experts cap when unset, and cannot be combined with a profile"
             " shadow_experts list",
        status_label=lambda v: f"EP shadow preset={v}" if v else None,
        in_dict=False,
    )
    # Recipe capability constraints (never CLI flags or manifest entries).
    # Single-host PCIe TP=3 requires TP=3 support in b12x DcpAllToAll; cross-host SM121
    # (GB10, 1 GPU/host over RoCE) uses roce_oneshot collectives, which support TP3 alongside TP4/TP6.
    vocabulary_parallel_world_sizes: tuple[int, ...] = (2, 4, 6)
    row_shard_prefill_world_sizes: tuple[int, ...] = (2, 4)
    dp_ep_world_sizes: tuple[int, ...] = (2, 4, 8)
    _DP_EP_CONCURRENCY_ERROR: ClassVar[str] = (
        "--max-concurrency is ambiguous with --dp-ep because each DP rank owns independent"
        " request slots and KV cache; pass --max-concurrency-per-rank N instead"
        " (fleet slots = N * world_size; e.g., on 4 GPUs use 16 for 64 fleet slots"
        " or 64 for 256 fleet slots)"
    )
    _DP_EP_DEPENDENT_OPTIONS: ClassVar[tuple[tuple[str, str, Any], ...]] = (
        ("ep_dispatch_codec", "--ep-dispatch-codec", "mxfp8"),
        ("dp_ep_narrow_dma_mxfp8", "--dp-ep-narrow-dma-mxfp8", False),
        ("ep_combine_codec", "--ep-combine-codec", "bf16"),
        ("prefill_ep_dispatch_codec", "--prefill-ep-dispatch-codec", "auto"),
        ("prefill_ep_combine_codec", "--prefill-ep-combine-codec", "auto"),
        ("ep_expert_layout", "--ep-expert-layout", "interleaved"),
        ("ep_hetero_recv_tokens", "--ep-hetero-recv-tokens", 0),
        ("dp_ep_verify_tbo_min_tokens", "--dp-ep-verify-tbo-min-tokens", DP_EP_VERIFY_TBO_MIN_TOKENS),
        ("dp_ep_tbo_reserve_sms", "--dp-ep-tbo-reserve-sms", 8),
        ("dp_ep_narrow_max_fleet_concurrency", "--dp-ep-narrow-max-fleet-concurrency", 0),
        ("dp_ep_prefill_tbo", "--dp-ep-prefill-tbo", False),
        ("dp_ep_verify_tbo", "--dp-ep-verify-tbo", False),
        ("dp_ep_coexec_prefill", "--dp-ep-coexec-prefill", False),
        ("dp_ep_verify_w4a4_mx", "--dp-ep-verify-w4a4-mx", False),
        ("dp_ep_verify_w4a4_mx_p1_only", "--dp-ep-verify-w4a4-mx-p1-only", False),
        ("dp_ep_verify_w4a4_mx_min_tokens", "--dp-ep-verify-w4a4-mx-min-tokens", 128),
        ("dp_ep_cp_prefill", "--dp-ep-cp-prefill", False),
        ("dp_ep_cp_sharded_kv_decode", "--dp-ep-cp-sharded-kv-decode", False),
        ("ep_shadow_experts", "--ep-shadow-experts", 0),
        ("ep_shadow_profile", "--ep-shadow-profile", None),
        ("ep_shadow_layer_experts", "--ep-shadow-layer-experts", None),
    )
    _EP_DISPATCH_CODEC_WIDTH: ClassVar[dict[str, int]] = {"mxfp4": 0, "mxfp8": 1, "bf16": 2}
    _EP_COMBINE_CODEC_WIDTH: ClassVar[dict[str, int]] = {"mxfp4": 0, "mxfp8": 1, "bf16": 2}

    @property
    def effective_prefill_ep_dispatch_codec(self) -> str:
        return self.ep_dispatch_codec if self.prefill_ep_dispatch_codec == "auto" else self.prefill_ep_dispatch_codec

    @property
    def effective_prefill_ep_combine_codec(self) -> str:
        return self.ep_combine_codec if self.prefill_ep_combine_codec == "auto" else self.prefill_ep_combine_codec

    @staticmethod
    def _pcie_ep_supports_mxfp4_dispatch() -> bool:
        try:
            from b12x.comm.pcie._ep_a2a_cute import SUPPORTED_DISPATCH_CODECS
            return "mxfp4" in SUPPORTED_DISPATCH_CODECS
        except Exception:
            return False

    @staticmethod
    def _pcie_ep_supports_mxfp4_combine() -> bool:
        try:
            from b12x.comm.pcie._ep_a2a_cute import SUPPORTED_COMBINE_CODECS
            return "mxfp4" in SUPPORTED_COMBINE_CODECS
        except Exception:
            return False

    @staticmethod
    def _pcie_dma_supports_wire_codec(wire_mode: str | None = None) -> bool:
        try:
            from hyperflare_recipes.components.collectives import dma_all_reduce_supports_wire_codec
            return bool(dma_all_reduce_supports_wire_codec(wire_mode))
        except Exception:
            return False

    @staticmethod
    def _pcie_dcp_supports_tp3() -> bool:
        try:
            from b12x.comm.pcie.pcie_dcp_a2a import SUPPORTED_WORLD_SIZES
            return 3 in SUPPORTED_WORLD_SIZES
        except Exception:
            return False

    @staticmethod
    def _pcie_ep_all_to_all_available() -> bool:
        try:
            from b12x.comm import pcie
            return getattr(pcie, "EpAllToAll", None) is not None
        except Exception:
            return False

    @staticmethod
    def _pcie_ep_supports_shadow() -> bool:
        try:
            from hyperflare_recipes.components.collectives import ep_all_to_all_supports_shadow
            return bool(ep_all_to_all_supports_shadow())
        except Exception:
            return False

    def _ep_shadow_layer_budgets(self, *, fail_if_missing: bool = False) -> tuple[int, ...] | None:
        """Return preset or profile per-layer shadow slot budgets, or ``None`` for uniform ``K``."""
        if self.ep_shadow_experts <= 0:
            return None
        profile_budgets: tuple[int, ...] | None = None
        if self.ep_shadow_profile is not None:
            profile_path = Path(self.ep_shadow_profile).expanduser()
            try:
                profile_budgets = _read_ep_shadow_layer_budgets_snapshot(
                    profile_path,
                    num_layers=int(TEXT_GEOMETRY["num_hidden_layers"]),
                    max_shadow_experts=self.ep_shadow_experts,
                )
            except ValueError:
                if fail_if_missing and not os.path.lexists(profile_path):
                    raise UsageError(
                        f"--ep-shadow-profile file does not exist: {profile_path}"
                    ) from None
                raise
        if self.ep_shadow_layer_experts is not None:
            if profile_budgets is not None:
                raise ValueError(
                    "--ep-shadow-layer-experts cannot be combined with a --ep-shadow-profile "
                    "that defines shadow_experts"
                )
            return preset_layer_budgets(
                self.ep_shadow_layer_experts,
                num_layers=int(TEXT_GEOMETRY["num_hidden_layers"]),
                max_per_layer=min(self.ep_shadow_experts, MAX_ELASTIC_EP_SHADOW_EXPERTS),
            )
        if self.ep_shadow_profile is None:
            return None
        return profile_budgets

    def _ep_shadow_csf_capacities(
        self, context: ParameterContext | None
    ) -> tuple[tuple[int, ...], tuple[int, ...], str] | None:
        """Compute signed per-layer aligned CSF capacities and quantization for CSF shadow scales."""
        if (
            not self.dp_ep
            or self.ep_shadow_experts <= 0
            or self.expert_scale_compression.encoding != "csf"
            or context is None
            or context.checkpoint is None
        ):
            return None
        layer_budgets = self._ep_shadow_layer_budgets()
        resolved = _resolve_ep_shadow_csf_metadata(
            context.checkpoint,
            num_shadow_experts=self.ep_shadow_experts,
            layer_shadow_experts=layer_budgets,
        )
        if resolved is None:
            return None
        w13_caps, w2_caps, quantization = resolved
        quantization = str(quantization)
        if quantization not in ("mxfp4", "nvfp4"):
            raise ValueError(
                f"ep_shadow_csf_quantization must be 'mxfp4' or 'nvfp4', "
                f"got {quantization!r}"
            )
        from .shadow_accounting import mask_ep_shadow_csf_capacities

        masked_w13, masked_w2 = mask_ep_shadow_csf_capacities(
            w13_caps=w13_caps,
            w2_caps=w2_caps,
            num_shadow_experts=self.ep_shadow_experts,
            layer_shadow_experts=layer_budgets,
        )
        return masked_w13, masked_w2, quantization

    @staticmethod
    def _pcie_ep_supports_streaming_bar1() -> bool:
        try:
            from hyperflare_recipes.components.collectives import ep_all_to_all_supports_streaming_bar1
            return bool(ep_all_to_all_supports_streaming_bar1())
        except Exception:
            return False

    def effective_ep_streaming_bar1(self) -> bool:
        """Return True when DP-EP automatically enables SM120 streaming BAR1 (.L1::no_allocate)."""
        return bool(self.dp_ep and self._pcie_ep_supports_streaming_bar1())

    def _allowed_vocabulary_parallel_world_sizes(self, context: ParameterContext) -> tuple[int, ...]:
        sizes = list(self.vocabulary_parallel_world_sizes)
        if (context.gpus and all(gpu.capability == (12, 1) for gpu in context.gpus)) or self._pcie_dcp_supports_tp3():
            sizes.append(3)
        if self.tiered_moe_offload.enabled and not (
            self.speculation is not None and self.speculation.method == "dfly2"
        ):
            sizes.append(1)
        return tuple(sorted(set(sizes)))

    def _allowed_row_shard_prefill_world_sizes(self, context: ParameterContext) -> tuple[int, ...]:
        if (context.gpus and all(gpu.capability == (12, 1) for gpu in context.gpus)) or self._pcie_dcp_supports_tp3():
            return tuple(sorted({3, *self.row_shard_prefill_world_sizes}))
        return self.row_shard_prefill_world_sizes

    def _is_unified_offload_export(self, context: ParameterContext) -> bool:
        return (
            self.tiered_moe_offload.enabled
            and not self.tiered_moe_offload.offload_only
            and getattr(context, "command", None) == "export"
        )

    def _split_speculative_drafts_error(self) -> str | None:
        if type(self.split_speculative_drafts) is not int or self.split_speculative_drafts < 0:
            return "--split-speculative-drafts must be a non-negative integer"
        configured = 0 if self.speculation is None else self.speculation.draft_tokens
        if self.split_speculative_drafts > configured:
            return (
                f"--split-speculative-drafts ({self.split_speculative_drafts}) cannot exceed"
                f" configured draft_tokens ({configured})"
            )
        if self.split_speculative_drafts and self.speculative_schedule == "fused":
            return "--split-speculative-drafts requires --speculative-schedule split or both"
        return None

    def _sa_extension_depth_error(self) -> str | None:
        if type(self.sa_extension_depth) is not int or self.sa_extension_depth < 0:
            return "--sa-extension-depth must be a non-negative integer"
        if not self.sa_extension_depth:
            return None
        if not self.dp_ep:
            return "--sa-extension-depth requires --dp-ep"
        if self.speculative_schedule == "fused":
            return "--sa-extension-depth requires --speculative-schedule split or both"
        configured = 0 if self.speculation is None else self.speculation.draft_tokens
        resolved_split = self.split_speculative_drafts or configured
        if resolved_split < 1:
            return "--sa-extension-depth requires positive learned draft depth"
        if resolved_split + self.sa_extension_depth > 15:
            return (
                f"resolved split draft depth ({resolved_split}) + --sa-extension-depth"
                f" ({self.sa_extension_depth}) exceeds maximum total draft depth 15 (width 16)"
            )
        return None

    def __post_init__(self):
        split_drafts_error = self._split_speculative_drafts_error()
        if split_drafts_error is not None:
            raise ValueError(split_drafts_error)
        sa_ext_error = self._sa_extension_depth_error()
        if sa_ext_error is not None:
            raise ValueError(sa_ext_error)
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")
        if type(self.row_shard_attention) is not bool:
            raise TypeError("row_shard_attention must be a boolean")
        if type(self.packed_prefill) is not bool:
            raise TypeError("packed_prefill must be a boolean")
        if type(self.wide_packed_prefill) is not bool:
            raise TypeError("wide_packed_prefill must be a boolean")
        if self.wide_packed_prefill and not self.packed_prefill:
            raise ValueError("--wide-packed-prefill requires --packed-prefill")
        if type(self.full_4k_packed_prefill) is not bool:
            raise TypeError("full_4k_packed_prefill must be a boolean")
        if self.full_4k_packed_prefill and not self.packed_prefill:
            raise ValueError("--full-4k-packed-prefill requires --packed-prefill")
        if type(self.prefill_w4a4_mx) is not bool:
            raise TypeError("prefill_w4a4_mx must be a boolean")
        if type(self.prefill_w4a4_mx_p1_only) is not bool:
            raise TypeError("prefill_w4a4_mx_p1_only must be a boolean")
        if self.prefill_w4a4_mx_p1_only and not self.prefill_w4a4_mx:
            raise ValueError("--prefill-w4a4-mx-p1-only requires --prefill-w4a4-mx")
        if type(self.dp_ep_verify_w4a4_mx) is not bool:
            raise TypeError("dp_ep_verify_w4a4_mx must be a boolean")
        if type(self.dp_ep_verify_w4a4_mx_p1_only) is not bool:
            raise TypeError("dp_ep_verify_w4a4_mx_p1_only must be a boolean")
        if (
            type(self.dp_ep_verify_w4a4_mx_min_tokens) is not int
            or not 1 <= self.dp_ep_verify_w4a4_mx_min_tokens <= 4096
        ):
            raise ValueError("dp_ep_verify_w4a4_mx_min_tokens must be an integer in [1, 4096]")
        if self.dp_ep_verify_w4a4_mx_p1_only and not self.dp_ep_verify_w4a4_mx:
            raise ValueError("--dp-ep-verify-w4a4-mx-p1-only requires --dp-ep-verify-w4a4-mx")
        if self.dp_ep_verify_w4a4_mx_min_tokens != 128 and not self.dp_ep_verify_w4a4_mx:
            raise ValueError("--dp-ep-verify-w4a4-mx-min-tokens requires --dp-ep-verify-w4a4-mx")
        if type(self.draft_w4a4_mx) is not bool:
            raise TypeError("draft_w4a4_mx must be a boolean")
        if self.draft_w4a4_mx and not self.prefill_w4a4_mx:
            raise ValueError("--draft-w4a4-mx requires --prefill-w4a4-mx")
        if self.draft_w4a4_mx and not self.dp_ep:
            raise ValueError("--draft-w4a4-mx requires --dp-ep")
        if self.draft_w4a4_mx and (
            self.speculation is None or self.speculation.draft_tokens < 1
        ):
            raise ValueError("--draft-w4a4-mx requires positive learned draft depth")
        if self.draft_w4a4_mx and self.speculation is not None and self.speculation.method == "dfly2":
            raise ValueError("--draft-w4a4-mx requires DSpark draft layers")
        if type(self.interleaved_kv_pages) is not bool:
            raise TypeError("interleaved_kv_pages must be a boolean")
        if type(self.dp_ep) is not bool:
            raise TypeError("dp_ep must be a boolean")
        if self.speculative_schedule not in ("fused", "split", "both"):
            raise ValueError("speculative_schedule must be 'fused', 'split', or 'both'")
        if type(self.packed_grammar_mask) is not bool:
            raise TypeError("packed_grammar_mask must be a boolean")
        if self.speculative_schedule != "fused" and (
            self.speculation is None or self.speculation.draft_tokens < 1
        ):
            raise ValueError("--speculative-schedule requires positive learned draft depth")
        if self.packed_grammar_mask and self.speculative_schedule == "fused":
            raise ValueError("--packed-grammar-mask requires --speculative-schedule split or both")
        if self.proposal_probabilities_dtype not in ("auto", "float32", "bfloat16"):
            raise ValueError("proposal_probabilities_dtype must be 'auto', 'float32', or 'bfloat16'")
        if self.proposal_probabilities_dtype != "auto" and (
            self.speculation is None or self.speculation.draft_tokens < 1
        ):
            raise ValueError("--proposal-probabilities-dtype requires positive learned draft depth")
        if self.proposal_probabilities_dtype == "bfloat16" and not block_scaled_proposal_probabilities_enabled(
            is_dfly2=(self.speculation is not None and self.speculation.method == "dfly2"),
            vocabulary_parallel_sampling=self.vocabulary_parallel_sampling,
            markov_head_quantization=self.draft_quantization.markov_head_quantization,
            proposal_probabilities_dtype="bfloat16",
        ):
            raise ValueError(
                "--proposal-probabilities-dtype bfloat16 requires full-vocabulary DSpark without NVFP4 Markov head"
            )
        if self.max_concurrency_per_rank is not None:
            if (
                type(self.max_concurrency_per_rank) is not int
                or not 1 <= self.max_concurrency_per_rank <= self.max_concurrency_limit
            ):
                raise ValueError(
                    f"max_concurrency_per_rank must be an integer in [1, {self.max_concurrency_limit}]"
                )
            if not self.dp_ep:
                raise ValueError("--max-concurrency-per-rank requires --dp-ep")
            object.__setattr__(self, "max_concurrency", self.max_concurrency_per_rank)
            object.__setattr__(self, "max_concurrency_per_rank", None)
        if self.ep_dispatch_codec not in ("mxfp8", "bf16"):
            raise ValueError("ep_dispatch_codec must be 'mxfp8' or 'bf16'")
        if self.ep_combine_codec not in ("bf16", "mxfp8", "mxfp4"):
            raise ValueError("ep_combine_codec must be 'bf16', 'mxfp8', or 'mxfp4'")
        if self.prefill_ep_dispatch_codec not in ("auto", "mxfp8", "mxfp4", "bf16"):
            raise ValueError("prefill_ep_dispatch_codec must be 'auto', 'mxfp8', 'mxfp4', or 'bf16'")
        if self.prefill_ep_combine_codec not in ("auto", "bf16", "mxfp8", "mxfp4"):
            raise ValueError("prefill_ep_combine_codec must be 'auto', 'bf16', 'mxfp8', or 'mxfp4'")
        if self.ep_expert_layout not in ("interleaved", "contiguous"):
            raise ValueError("ep_expert_layout must be 'interleaved' or 'contiguous'")
        if type(self.ep_hetero_recv_tokens) is not int or not 0 <= self.ep_hetero_recv_tokens <= 32768:
            raise ValueError("ep_hetero_recv_tokens must be an integer in [0, 32768]")
        if (
            type(self.dp_ep_narrow_max_fleet_concurrency) is not int
            or not 0 <= self.dp_ep_narrow_max_fleet_concurrency <= 64
        ):
            raise ValueError("dp_ep_narrow_max_fleet_concurrency must be an integer in [0, 64]")
        if type(self.dp_ep_narrow_dma_mxfp8) is not bool:
            raise TypeError("dp_ep_narrow_dma_mxfp8 must be a boolean")
        if type(self.dp_ep_prefill_tbo) is not bool:
            raise TypeError("dp_ep_prefill_tbo must be a boolean")
        if type(self.dp_ep_verify_tbo) is not bool:
            raise TypeError("dp_ep_verify_tbo must be a boolean")
        floor = self.dp_ep_verify_tbo_min_tokens
        if type(floor) is not int or not 78 <= floor <= DP_EP_VERIFY_TBO_MIN_TOKENS:
            raise ValueError(
                f"dp_ep_verify_tbo_min_tokens must be an integer in [78, {DP_EP_VERIFY_TBO_MIN_TOKENS}]"
            )
        if floor != DP_EP_VERIFY_TBO_MIN_TOKENS and not self.dp_ep_verify_tbo:
            raise ValueError("--dp-ep-verify-tbo-min-tokens requires --dp-ep-verify-tbo")
        if type(self.dp_ep_tbo_reserve_sms) is not int or not 0 <= self.dp_ep_tbo_reserve_sms <= 32:
            raise ValueError("dp_ep_tbo_reserve_sms must be an integer in [0, 32]")
        if self.dp_ep_tbo_reserve_sms != 8 and not (self.dp_ep_prefill_tbo or self.dp_ep_verify_tbo):
            raise ValueError(
                "--dp-ep-tbo-reserve-sms requires --dp-ep-prefill-tbo or --dp-ep-verify-tbo"
            )
        if type(self.dp_ep_coexec_prefill) is not bool:
            raise TypeError("dp_ep_coexec_prefill must be a boolean")
        if type(self.dp_ep_cp_prefill) is not bool:
            raise TypeError("dp_ep_cp_prefill must be a boolean")
        if type(self.dp_ep_cp_sharded_kv_decode) is not bool:
            raise TypeError("dp_ep_cp_sharded_kv_decode must be a boolean")
        if type(self.ep_shadow_experts) is not int or not 0 <= self.ep_shadow_experts <= MAX_EP_SHADOW_EXPERTS:
            raise ValueError(f"ep_shadow_experts must be an integer in [0, {MAX_EP_SHADOW_EXPERTS}]")
        if self.ep_shadow_profile is not None:
            if not isinstance(self.ep_shadow_profile, str) or not self.ep_shadow_profile.strip():
                raise ValueError("ep_shadow_profile must be a non-empty file path string")
        if self.ep_shadow_layer_experts is not None:
            if (
                not isinstance(self.ep_shadow_layer_experts, str)
                or self.ep_shadow_layer_experts.strip() not in PRESET_NAMES
            ):
                raise ValueError(
                    f"ep_shadow_layer_experts must be one of {PRESET_NAMES}, "
                    f"got {self.ep_shadow_layer_experts!r}"
                )
        if not self.dp_ep:
            for dest, flag, default in self._DP_EP_DEPENDENT_OPTIONS:
                if getattr(self, dest) != default:
                    raise ValueError(f"{flag} requires --dp-ep")
        else:
            if self.dp_ep_narrow_dma_mxfp8:
                if not self.dp_ep_narrow_max_fleet_concurrency:
                    raise ValueError("--dp-ep-narrow-dma-mxfp8 requires --dp-ep-narrow-max-fleet-concurrency > 0")
                if not self.stream_overlap.enabled or self.prefill_chunk < 1024:
                    raise ValueError("--dp-ep-narrow-dma-mxfp8 requires stream overlap and prefill chunk >= 1024")
            if self.dp_ep_cp_sharded_kv_decode and self.dp_ep_narrow_max_fleet_concurrency <= 0:
                raise ValueError(
                    "--dp-ep-cp-sharded-kv-decode requires --dp-ep-narrow-max-fleet-concurrency > 0"
                )
            if self.ep_shadow_layer_experts is not None:
                preset = self.ep_shadow_layer_experts.strip()
                preset_budgets = preset_layer_budgets(
                    preset,
                    num_layers=int(TEXT_GEOMETRY["num_hidden_layers"]),
                )
                required_cap = max(preset_budgets)
                if self.ep_shadow_experts == 0:
                    object.__setattr__(self, "ep_shadow_experts", required_cap)
                elif self.ep_shadow_experts < required_cap:
                    raise ValueError(
                        f"--ep-shadow-layer-experts {preset} requires --ep-shadow-experts >= "
                        f"{required_cap}, got {self.ep_shadow_experts}"
                    )
                if self.ep_shadow_experts > MAX_ELASTIC_EP_SHADOW_EXPERTS:
                    raise ValueError(
                        f"--ep-shadow-layer-experts requires --ep-shadow-experts <= "
                        f"{MAX_ELASTIC_EP_SHADOW_EXPERTS}, got {self.ep_shadow_experts}"
                    )
            if self.ep_shadow_profile is not None and self.ep_shadow_experts <= 0:
                raise ValueError("--ep-shadow-profile requires --ep-shadow-experts > 0")
            if self.dp_ep_coexec_prefill and self.ep_hetero_recv_tokens < 512:
                raise ValueError("--dp-ep-coexec-prefill requires --ep-hetero-recv-tokens >= 512")
            if self.prefill_ep_dispatch_codec == "mxfp4" and not self.prefill_w4a4_mx:
                raise ValueError("--prefill-ep-dispatch-codec mxfp4 requires --prefill-w4a4-mx")
            if (
                self._EP_DISPATCH_CODEC_WIDTH[self.effective_prefill_ep_dispatch_codec]
                > self._EP_DISPATCH_CODEC_WIDTH[self.ep_dispatch_codec]
            ):
                raise ValueError(
                    f"--prefill-ep-dispatch-codec ({self.effective_prefill_ep_dispatch_codec}) "
                    f"cannot be wider than --ep-dispatch-codec ({self.ep_dispatch_codec})"
                )
            if (
                self._EP_COMBINE_CODEC_WIDTH[self.effective_prefill_ep_combine_codec]
                > self._EP_COMBINE_CODEC_WIDTH[self.ep_combine_codec]
            ):
                raise ValueError(
                    f"--prefill-ep-combine-codec ({self.effective_prefill_ep_combine_codec}) "
                    f"cannot be wider than --ep-combine-codec ({self.ep_combine_codec})"
                )
        if self.dp_ep_narrow_max_fleet_concurrency > 0 and (
            self.speculation is None or self.speculation.draft_tokens < 1
        ):
            raise ValueError("--dp-ep-narrow-max-fleet-concurrency requires positive learned draft depth")
        if self.dp_ep_narrow_max_fleet_concurrency > self.max_concurrency:
            raise ValueError(
                f"--dp-ep-narrow-max-fleet-concurrency ({self.dp_ep_narrow_max_fleet_concurrency})"
                f" cannot exceed per-rank concurrency ({self.max_concurrency})"
            )
        validate_prefill_dma_codec(self.prefill_dma_codec)
        if self.prefill_dma_codec != "bf16" and self.dp_ep_narrow_dma_mxfp8:
            raise ValueError(
                "--prefill-dma-codec compressed modes cannot be combined with --dp-ep-narrow-dma-mxfp8"
            )
        if self.dp_ep and (self.row_shard_prefill or self.row_shard_attention):
            raise ValueError("--dp-ep cannot be combined with --row-shard-prefill or --row-shard-attention")
        if self.dp_ep and self.vocabulary_parallel_sampling:
            raise ValueError("--dp-ep already uses full rank-local vocabulary without --vocabulary-parallel-sampling")
        if self.vocabulary_parallel_sampling and (
            self.speculation is None or self.speculation.draft_tokens < 1
        ):
            raise ValueError("vocabulary-parallel sampling requires positive learned draft depth")
        if self.vocabulary_parallel_sampling and self.draft_quantization.markov_head_quantization == "nvfp4":
            raise ValueError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        if self.dp_ep:
            allowed = (2, 4) if self.dp_ep_cp_sharded_kv_decode else self.dp_ep_world_sizes
            return tuple(size for size in sizes if size in allowed)
        is_trellismx = _trellismx_sidecar_bytes(context.checkpoint) is not None
        is_sm103 = bool(context.gpus and all(gpu.capability == (10, 3) for gpu in context.gpus))
        sizes = tuple(size for size in sizes if size != 8)
        if not self.tiered_moe_offload.enabled:
            if not is_sm103:
                sizes = tuple(size for size in sizes if size != 1)
            if not is_trellismx:
                sizes = tuple(size for size in sizes if size != 2)
        if self.vocabulary_parallel_sampling:
            allowed_vocab = self._allowed_vocabulary_parallel_world_sizes(context)
            sizes = tuple(size for size in sizes if size in allowed_vocab)
        if self.row_shard_prefill and not self._is_unified_offload_export(context):
            allowed_row_shard = self._allowed_row_shard_prefill_world_sizes(context)
            sizes = tuple(size for size in sizes if size in allowed_row_shard)
        return sizes

    @staticmethod
    def _option_explicit(args: Any, dest: str, flag: str) -> bool:
        recorded = getattr(args, EXPLICIT_FLAGS_ATTR, None)
        if isinstance(recorded, dict):
            return dest in recorded or flag in recorded.values()
        return getattr(args, dest, None) is not None

    def resolve(
        self,
        args: Any,
        configuration: Any,
        alias: str,
        context: ParameterContext,
    ) -> DeepSeek41Parameters:
        def _resolve_with_usage_errors(resolved_args: Any) -> DeepSeek41Parameters:
            try:
                return super(DeepSeek41Parameters, self).resolve(
                    resolved_args, configuration, alias, context,
                )
            except (ValueError, TypeError) as exc:
                raise UsageError(str(exc)) from exc

        dp_ep = bool(getattr(args, "dp_ep", False)) or self.dp_ep
        per_rank_explicit = self._option_explicit(args, "max_concurrency_per_rank", "--max-concurrency-per-rank")
        max_conc_explicit = self._option_explicit(args, "max_concurrency", "--max-concurrency")
        if not dp_ep:
            if per_rank_explicit:
                raise UsageError("--max-concurrency-per-rank requires --dp-ep")
            for dest, flag, default in self._DP_EP_DEPENDENT_OPTIONS:
                if self._option_explicit(args, dest, flag) or getattr(self, dest) != default:
                    raise UsageError(f"{flag} requires --dp-ep")
        if dp_ep:
            if max_conc_explicit:
                raise UsageError(self._DP_EP_CONCURRENCY_ERROR)
            if per_rank_explicit:
                raw_per_rank = getattr(args, "max_concurrency_per_rank", None)
                limit = (
                    context.defaults.max_concurrency_limit
                    if context.defaults is not None
                    else self.max_concurrency_limit
                )
                if type(raw_per_rank) is not int or not 1 <= raw_per_rank <= limit:
                    raise UsageError(f"--max-concurrency-per-rank for {alias} must be 1 through {limit}")
                raw_narrow = getattr(args, "dp_ep_narrow_max_fleet_concurrency", None)
                effective_narrow = (
                    raw_narrow if raw_narrow is not None else self.dp_ep_narrow_max_fleet_concurrency
                )
                if type(effective_narrow) is int and effective_narrow > raw_per_rank:
                    raise UsageError(
                        f"--dp-ep-narrow-max-fleet-concurrency ({effective_narrow})"
                        f" cannot exceed per-rank concurrency ({raw_per_rank})"
                    )
                # Forward into canonical per-rank max_concurrency on a shallow copy so
                # RecipeParameters.resolve() propagates it into composed subgroups without
                # mutating the caller's parsed namespace.
                forwarded = SimpleNamespace(**vars(args))
                forwarded.max_concurrency = raw_per_rank
                forwarded.max_concurrency_per_rank = None
                recorded = getattr(args, EXPLICIT_FLAGS_ATTR, None)
                if isinstance(recorded, dict):
                    forwarded_recorded = {
                        dest: opt for dest, opt in recorded.items() if dest != "max_concurrency_per_rank"
                    }
                    forwarded_recorded["max_concurrency"] = "--max-concurrency"
                    setattr(forwarded, EXPLICIT_FLAGS_ATTR, forwarded_recorded)
                return _resolve_with_usage_errors(forwarded)
            if configuration is not None:
                setting = configuration.max_concurrency(alias, self.max_concurrency)
                if setting.source != "recipe":
                    raise UsageError(
                        f"{setting.source} max_concurrency={setting.value} is ambiguous with --dp-ep;"
                        " pass --max-concurrency-per-rank N explicitly (fleet slots = N * world_size)"
                    )
            raw_narrow = getattr(args, "dp_ep_narrow_max_fleet_concurrency", None)
            effective_narrow = (
                raw_narrow if raw_narrow is not None else self.dp_ep_narrow_max_fleet_concurrency
            )
            if type(effective_narrow) is int and effective_narrow > self.max_concurrency:
                raise UsageError(
                    f"--dp-ep-narrow-max-fleet-concurrency ({effective_narrow})"
                    f" cannot exceed per-rank concurrency ({self.max_concurrency})"
                )
        return _resolve_with_usage_errors(args)

    def _shadow_disable_relief_option(self) -> str:
        option = "--ep-shadow-experts 0"
        removals: list[str] = []
        if self.ep_shadow_profile is not None:
            removals.append(f"--ep-shadow-profile {shlex.quote(self.ep_shadow_profile)}")
        if self.ep_shadow_layer_experts is not None:
            removals.append(
                f"--ep-shadow-layer-experts {shlex.quote(self.ep_shadow_layer_experts.strip())}"
            )
        if removals:
            option += " (also remove " + ", ".join(removals) + ")"
        return option

    def capacity_relief_options(self, attempt, context: ParameterContext) -> list[str]:
        if not (self.dp_ep and self.dp_ep_narrow_max_fleet_concurrency > 0):
            options = super().capacity_relief_options(attempt, context)
            if (
                self.dp_ep
                and self.ep_shadow_experts > 0
                and attempt(replace(
                    self,
                    ep_shadow_experts=0,
                    ep_shadow_profile=None,
                    ep_shadow_layer_experts=None,
                )) is not None
            ):
                options.append(self._shadow_disable_relief_option())
            return options
        ctx = replace(context, root=self)
        options: list[str] = []
        for limit in range(self.max_concurrency - 1, 0, -1):
            narrow = min(self.dp_ep_narrow_max_fleet_concurrency, limit)
            candidate = replace(
                self,
                max_concurrency=limit,
                dp_ep_narrow_max_fleet_concurrency=narrow,
            )
            if candidate.vision is not None and candidate.vision.image_concurrency is not None:
                candidate = replace(
                    candidate,
                    vision=replace(candidate.vision, image_concurrency=min(candidate.vision.image_concurrency, limit)),
                )
            if attempt(candidate) is not None:
                suggestion = f"--max-concurrency-per-rank {limit}"
                if narrow < self.dp_ep_narrow_max_fleet_concurrency:
                    suggestion += f" --dp-ep-narrow-max-fleet-concurrency {narrow}"
                options.append(suggestion)
                break
        if attempt(replace(self, dp_ep_narrow_max_fleet_concurrency=0, dp_ep_narrow_dma_mxfp8=False)) is not None:
            suggestion = "--dp-ep-narrow-max-fleet-concurrency 0"
            if self.dp_ep_narrow_dma_mxfp8:
                suggestion += " --no-dp-ep-narrow-dma-mxfp8"
            options.append(suggestion)
        if (
            self.ep_shadow_experts > 0
            and attempt(replace(
                self,
                ep_shadow_experts=0,
                ep_shadow_profile=None,
                ep_shadow_layer_experts=None,
            )) is not None
        ):
            options.append(self._shadow_disable_relief_option())
        if self.vision is not None:
            options.extend(self.vision.capacity_relief_options(attempt, ctx))
        if self.speculation is not None:
            options.extend(self.speculation.capacity_relief_options(attempt, ctx))
        for dc_field, subgroup in self._subgroups():
            if dc_field.name not in ("vision", "speculation"):
                options.extend(subgroup.capacity_relief_options(attempt, ctx))
        return options

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if "--dp-ep-verify-tbo-min-tokens" in context.explicit_flags:
            object.__setattr__(self, "_dp_ep_verify_tbo_min_tokens_explicit", True)
        if self.prefill_dma_codec != "bf16" and not self._pcie_dma_supports_wire_codec(
            prefill_dma_wire_mode(self.prefill_dma_codec)
        ):
            raise UsageError(
                f"--prefill-dma-codec {self.prefill_dma_codec} requires b12x.comm.pcie.DmaAllReduce "
                f"fp8={prefill_dma_wire_mode(self.prefill_dma_codec)!r} support in the installed flashinfer package"
            )
        split_drafts_error = self._split_speculative_drafts_error()
        if split_drafts_error is not None:
            raise UsageError(split_drafts_error)
        sa_ext_error = self._sa_extension_depth_error()
        if sa_ext_error is not None:
            raise UsageError(sa_ext_error)
        if type(self.ep_shadow_experts) is not int or not 0 <= self.ep_shadow_experts <= MAX_EP_SHADOW_EXPERTS:
            raise UsageError(
                f"--ep-shadow-experts ({self.ep_shadow_experts!r}) must be an integer in "
                f"[0, {MAX_EP_SHADOW_EXPERTS}]"
            )
        if self.dp_ep:
            if "--max-concurrency" in context.explicit_flags:
                raise UsageError(self._DP_EP_CONCURRENCY_ERROR)
            if self.multi_host or self.roce_ring or self.roce_chain:
                raise UsageError(
                    "--dp-ep requires single-host PCIe GPUs and does not support multi-host or RoCE placements"
                )
            if self.speculation is not None and self.speculation.method == "dfly2":
                raise UsageError("--dp-ep does not support --speculative-method dfly2")
            if self.tiered_moe_offload.enabled:
                raise UsageError("--enable-offload cannot accompany --dp-ep")
            if self.tiered_moe_offload.extents_dir is not None:
                raise UsageError("--offload-extents-dir cannot accompany --dp-ep")
            if _trellismx_sidecar_bytes(context.checkpoint) is not None:
                raise UsageError("--dp-ep does not support TrellisMX sidecar checkpoints")
            if context.world_size is not None and context.world_size not in self.dp_ep_world_sizes:
                supported = ", ".join(map(str, self.dp_ep_world_sizes))
                raise UsageError(
                    f"--dp-ep is not supported at world size {context.world_size}; supported sizes: {supported}"
                )
            if (
                self.dp_ep_cp_sharded_kv_decode
                and context.world_size is not None
                and context.world_size not in (2, 4)
            ):
                raise UsageError(
                    f"--dp-ep-cp-sharded-kv-decode is supported only at world sizes 2 and 4"
                    f" (got {context.world_size})"
                )
            if (
                context.world_size is not None
                and self.ep_hetero_recv_tokens > context.world_size * EP_MAX_LOCAL_TOKENS
            ):
                max_recv = context.world_size * EP_MAX_LOCAL_TOKENS
                raise UsageError(
                    f"--ep-hetero-recv-tokens ({self.ep_hetero_recv_tokens})"
                    f" exceeds world_size * {EP_MAX_LOCAL_TOKENS} ({max_recv})"
                )
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("--dp-ep is not qualified on SM103; select SM120 GPUs")
            if not self._pcie_ep_all_to_all_available():
                raise UsageError(
                    "--dp-ep requires b12x.comm.pcie.EpAllToAll support in the installed flashinfer package"
                )
            if (
                self.effective_prefill_ep_dispatch_codec == "mxfp4"
                and not self._pcie_ep_supports_mxfp4_dispatch()
            ):
                raise UsageError(
                    "--prefill-ep-dispatch-codec mxfp4 requires b12x.comm.pcie.EpAllToAll "
                    "mxfp4 dispatch support in the installed flashinfer package"
                )
            if (
                (self.ep_combine_codec == "mxfp4" or self.effective_prefill_ep_combine_codec == "mxfp4")
                and not self._pcie_ep_supports_mxfp4_combine()
            ):
                raise UsageError(
                    "mxfp4 EP combine codec requires b12x.comm.pcie.EpAllToAll "
                    "mxfp4 combine support in the installed flashinfer package"
                )
            if (
                self.effective_prefill_ep_dispatch_codec != self.ep_dispatch_codec
                or self.effective_prefill_ep_combine_codec != self.ep_combine_codec
            ):
                from hyperflare_recipes.components.collectives import ep_all_to_all_supports_alias

                if not ep_all_to_all_supports_alias():
                    raise UsageError(
                        "prefill-only EP codec overrides require b12x.comm.pcie.EpAllToAll "
                        "alias_from support in the installed flashinfer package"
                    )
            if self.ep_shadow_experts > 0:
                if context.world_size is not None:
                    total_experts = TEXT_GEOMETRY["n_routed_experts"]
                    max_remote = total_experts - (total_experts // context.world_size)
                    if self.ep_shadow_experts > max_remote:
                        raise UsageError(
                            f"--ep-shadow-experts ({self.ep_shadow_experts}) exceeds remote experts "
                            f"per rank ({max_remote}) at world size {context.world_size}"
                        )
                if not self._pcie_ep_supports_shadow():
                    raise UsageError(
                        "--ep-shadow-experts requires b12x.comm.pcie.EpAllToAll "
                        "shadow_local_expert_id support in the installed flashinfer package"
                    )
                if self.ep_shadow_profile is not None:
                    profile_path = Path(self.ep_shadow_profile).expanduser()
                    if not profile_path.is_file():
                        raise UsageError(f"--ep-shadow-profile file does not exist: {profile_path}")
                    try:
                        budgets = self._ep_shadow_layer_budgets(fail_if_missing=True)
                    except ValueError as exc:
                        raise UsageError(str(exc)) from exc
                    if budgets is not None and self.ep_shadow_experts > MAX_ELASTIC_EP_SHADOW_EXPERTS:
                        raise UsageError(
                            f"--ep-shadow-experts ({self.ep_shadow_experts}) exceeds elastic "
                            f"maximum ({MAX_ELASTIC_EP_SHADOW_EXPERTS}) when profile defines shadow_experts"
                        )
        else:
            if "--max-concurrency-per-rank" in context.explicit_flags:
                raise UsageError("--max-concurrency-per-rank requires --dp-ep")
            for dest, flag, default in self._DP_EP_DEPENDENT_OPTIONS:
                if flag in context.explicit_flags or getattr(self, dest) != default:
                    raise UsageError(f"{flag} requires --dp-ep")
        if self.dp_ep_narrow_max_fleet_concurrency > 0:
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("--dp-ep-narrow-max-fleet-concurrency requires positive learned draft depth")
            if self.dp_ep_narrow_max_fleet_concurrency > self.max_concurrency:
                raise UsageError(
                    f"--dp-ep-narrow-max-fleet-concurrency ({self.dp_ep_narrow_max_fleet_concurrency})"
                    f" cannot exceed per-rank concurrency ({self.max_concurrency})"
                )
        if self.speculative_schedule != "fused":
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("--speculative-schedule requires positive learned draft depth")
            if context.world_size == 1 and any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("reference SM103 preparation does not support --speculative-schedule")
        if self.packed_grammar_mask and self.speculative_schedule == "fused":
            raise UsageError("--packed-grammar-mask requires --speculative-schedule split or both")
        if self.proposal_probabilities_dtype != "auto":
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("--proposal-probabilities-dtype requires positive learned draft depth")
            if self.proposal_probabilities_dtype == "bfloat16" and not block_scaled_proposal_probabilities_enabled(
                is_dfly2=(self.speculation.method == "dfly2"),
                vocabulary_parallel_sampling=self.vocabulary_parallel_sampling,
                markov_head_quantization=self.draft_quantization.markov_head_quantization,
                proposal_probabilities_dtype="bfloat16",
            ):
                raise UsageError(
                    "--proposal-probabilities-dtype bfloat16 requires full-vocabulary DSpark without NVFP4 Markov head"
                )
        if self.interleaved_kv_pages and any(gpu.capability == (10, 3) for gpu in context.gpus):
            raise UsageError("--interleaved-kv-pages is not supported on SM103; select SM120 or SM121 GPUs")
        if self.interleaved_kv_pages:
            from . import pool as _pool_mod

            _require_interleaved = getattr(_pool_mod, "require_interleaved_kv_pages_support", None)
            if callable(_require_interleaved):
                _require_interleaved(UsageError)
        if self.speculation is not None and self.speculation.method == "dfly2":
            if self.speculation.draft_tokens < 1:
                raise UsageError("DeepSeek V4.1 DFly2 requires positive draft depth")
            if self.speculation.draft_tokens > 5:
                raise UsageError("DeepSeek V4.1 DFly2-B6 supports at most five draft tokens")
            if not self.vocabulary_parallel_sampling:
                raise UsageError("DeepSeek V4.1 DFly2 requires --vocabulary-parallel-sampling")
            if self.draft_quantization.markov_head_quantization is not None:
                raise UsageError("DeepSeek V4.1 DFly2 has no Markov transition head")
        elif self.draft_quantization.draft_body_quantization is not None:
            raise UsageError("DeepSeek V4.1 draft body quantization requires --speculative-method dfly2")
        if (
            self.vision is not None
            and self.vision.language_model_only
            and context.world_size == 1
            and any(gpu.capability == (10, 3) for gpu in context.gpus)
        ):
            raise UsageError("DeepSeek V4.1 reference SM103 preparation does not support --language-model-only")
        if self.vocabulary_parallel_sampling:
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("vocabulary-parallel sampling requires positive learned draft depth")
            if self.draft_quantization.markov_head_quantization == "nvfp4":
                raise UsageError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")
            if context.recipe is not None:
                sampling = context.recipe.sampling_defaults
                if (
                    sampling.top_p != 1 or sampling.top_k > 0 or sampling.min_p != 0
                    or {"top_p", "top_k", "min_p"} & sampling.ranges.keys()
                ):
                    raise UsageError(
                        "--vocabulary-parallel-sampling requires a sampling policy without"
                        " top-k, top-p, or min-p filtering"
                    )
            allowed_vocab = self._allowed_vocabulary_parallel_world_sizes(context)
            if context.world_size is not None and context.world_size not in allowed_vocab:
                allowed = " or ".join(map(str, allowed_vocab))
                raise UsageError(
                    f"--vocabulary-parallel-sampling has no TP{context.world_size} gather; select {allowed} GPUs"
                )
        if self.steering_sidecar is not None:
            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
            if context.world_size == 1 and any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("reference SM103 preparation does not support --steering-sidecar")
        if self.row_shard_attention and not self.row_shard_prefill:
            raise UsageError("--row-shard-attention requires --row-shard-prefill")
        if self.tiered_moe_offload.enabled and self.row_shard_prefill and not self._is_unified_offload_export(context):
            raise UsageError("--enable-offload cannot accompany --row-shard-prefill")
        if self.tiered_moe_offload.enabled and self.wide_packed_prefill and not self._is_unified_offload_export(context):
            raise UsageError("--enable-offload cannot accompany --wide-packed-prefill")
        if self.row_shard_prefill and not self._is_unified_offload_export(context):
            if context.world_size is not None:
                if context.world_size < 2:
                    raise UsageError("--row-shard-prefill requires tensor parallelism")
                allowed_row_shard = self._allowed_row_shard_prefill_world_sizes(context)
                if context.world_size not in allowed_row_shard:
                    supported = ", ".join(map(str, allowed_row_shard))
                    raise UsageError(
                        f"--row-shard-prefill is not supported at TP{context.world_size} for {context.alias};"
                        f" supported tensor-parallel sizes: {supported}"
                    )
            if any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("--row-shard-prefill is not qualified on SM103; select SM120 or SM121 GPUs")

    def unified_export_entries(
        self, context: ParameterContext, *, kernel_cache, staging_dir=None,
    ):
        entries = super().unified_export_entries(
            context, kernel_cache=kernel_cache, staging_dir=staging_dir,
        )
        if entries is None or not (self.row_shard_prefill or self.wide_packed_prefill):
            return entries
        adjusted = []
        for entry in entries:
            if entry.parameters.tiered_moe_offload.enabled:
                child_params = replace(
                    entry.parameters,
                    row_shard_prefill=False,
                    row_shard_attention=False,
                    wide_packed_prefill=False,
                )
                strip_flags = tuple(dict.fromkeys((
                    *entry.strip_flags,
                    "--row-shard-prefill",
                    "--row-shard-attention",
                    "--wide-packed-prefill",
                )))
                adjusted.append(replace(entry, parameters=child_params, strip_flags=strip_flags))
            else:
                adjusted.append(entry)
        return tuple(adjusted)

    def adjust_headroom_bytes(self, headroom_bytes: int, context: ParameterContext) -> int:
        headroom_bytes = super().adjust_headroom_bytes(headroom_bytes, context)
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 2
            and _trellismx_sidecar_bytes(context.checkpoint) is not None
        ):
            # TP=2 resident 2.35 bpw TrellisMX keeps ~1.95 GiB free before tuning; _TUNING_GROWTH_BYTES
            # (1 GiB) already reserves physical headroom while plan.reserve_bytes still adds on top.
            return 0
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 4
            and self.tiered_moe_offload.uses_shared_extents
            and context.gpus
            and all(
                gpu.capability == (12, 0) and not getattr(gpu, "integrated", False)
                for gpu in context.gpus
            )
            and min(gpu.total_bytes for gpu in context.gpus) <= (100 << 30)
        ):
            # TP=4 shared-slab MXFP4 on 96 GiB discrete SM120 GPUs keeps ~2.72 GiB free before
            # tuning at concurrency 64; _TUNING_GROWTH_BYTES (1 GiB) reserves base physical
            # headroom while plan.reserve_bytes adds on top, so subtract only the base planning
            # headroom and preserve chunk-size headroom above 4,096 tokens.
            return max(0, headroom_bytes - planning.HEADROOM_BYTES)
        return headroom_bytes

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        if (
            self.tiered_moe_offload.uses_shared_extents
            and context.recipe is not None
            and context.checkpoint is not None
            and context.world_size is not None
        ):
            # Shared-slab and offloaded backbone routed experts bypass CSF scale compression;
            # start from native device bytes so CSF backbone scale savings are not subtracted.
            base = context.recipe.base_weights_bytes(
                context.checkpoint, context.world_size, self.speculation,
            )
            offload_params = self.tiered_moe_offload
            sidecar_bytes = _trellismx_sidecar_bytes(context.checkpoint)
            if sidecar_bytes is not None:
                offload_params = replace(offload_params, offloaded_expert_bytes=sidecar_bytes)
            weights_bytes = offload_params.adjust_weights_bytes(base, context)
        else:
            weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        spec_enabled = self.speculation is not None and self.speculation.draft_tokens > 0
        effective_world = self._effective_world_size(context)
        narrow_vp = (
            effective_world in self.vocabulary_parallel_world_sizes
            and self.draft_quantization.markov_head_quantization != "nvfp4"
        )
        if self.dp_ep and context.world_size is not None and context.world_size > 1:
            replicated = dp_ep_replicated_weights_bytes(
                context.world_size,
                speculation=spec_enabled,
            )
            ep_max_local = self.effective_ep_slab_max_local_tokens(context.world_size)
            ep_tbo_max_local = self.effective_ep_tbo_slab_max_local_tokens(context.world_size)
            draft_max_local = 0
            if spec_enabled:
                from ignition.components.capacity import request_capacity

                draft_max_local = draft_ep_max_local_tokens(
                    request_capacity(self.max_concurrency), self.speculation.draft_tokens
                )
            from hyperflare_recipes.components.collectives import ep_all_to_all_supports_alias

            ep_buffers = dp_ep_collective_bytes(
                context.world_size,
                max_local_tokens=ep_max_local,
                tbo_max_local_tokens=ep_tbo_max_local,
                draft_max_local_tokens=draft_max_local,
                dispatch_codec=self.ep_dispatch_codec,
                combine_codec=self.ep_combine_codec,
                prefill_dispatch_codec=self.effective_prefill_ep_dispatch_codec,
                prefill_combine_codec=self.effective_prefill_ep_combine_codec,
                prefill_only_tbo=self.dp_ep_prefill_tbo and not self.dp_ep_verify_tbo,
                alias_draft=ep_all_to_all_supports_alias(),
            )
            narrow_bytes = 0
            if self.dp_ep_narrow_max_fleet_concurrency > 0:
                narrow_weight_bytes = dp_ep_narrow_weights_bytes(
                    context.world_size,
                    speculation=spec_enabled,
                    draft_head_quantization=self.draft_quantization.draft_head_quantization,
                )
                narrow_coll_bytes = dp_ep_narrow_collective_bytes(
                    context.world_size,
                    max_fleet_concurrency=self.dp_ep_narrow_max_fleet_concurrency,
                    prefill_chunk=self.prefill_chunk,
                    packed_prefill=self.packed_prefill,
                    wide_packed_prefill=self.wide_packed_prefill,
                    speculation=spec_enabled,
                    widths=self.speculation.widths if spec_enabled else (1,),
                    draft_tokens=self.speculation.draft_tokens if spec_enabled else 0,
                    token_capacity=(
                        self.speculation.effective_token_capacity(self.max_concurrency)
                        if spec_enabled else None
                    ),
                    graph_budget=(
                        self.speculation.effective_graph_budget(self.max_concurrency)
                        if spec_enabled else 24
                    ),
                    vocabulary_parallel_sampling=narrow_vp,
                    speculative_schedule=self.speculative_schedule,
                    split_speculative_drafts=self.split_speculative_drafts,
                    sa_extension_depth=self.sa_extension_depth,
                )
                narrow_bytes = narrow_weight_bytes + narrow_coll_bytes
            cp_sharded_decode_max = (
                self.effective_cp_sharded_kv_decode_max_tokens(world_size=context.world_size)
                if self.dp_ep_cp_sharded_kv_decode
                else 0
            )
            cp_catalog = (
                self.effective_cp_prefill_capacities(
                    world_size=context.world_size,
                    ep_max_local_tokens=ep_max_local,
                )
                if self.dp_ep_cp_prefill
                else {}
            )
            cp_terminal_catalog = (
                cp_terminal_prefill_capacities(
                    cp_catalog,
                    self.prefill_chunk,
                    world_size=context.world_size,
                )
                if cp_catalog
                else {}
            )
            cp_coll_bytes = (
                dp_ep_cp_collective_bytes(
                    cp_catalog,
                    cp_terminal_prefill_catalog=cp_terminal_catalog,
                    sharded_kv_decode_world=context.world_size if self.dp_ep_cp_sharded_kv_decode else 0,
                    sharded_kv_decode_max_tokens=cp_sharded_decode_max,
                )
                if (self.dp_ep_cp_prefill or self.dp_ep_cp_sharded_kv_decode)
                else 0
            )
            shadow_bytes = (
                dp_ep_shadow_experts_bytes(
                    context.world_size,
                    num_shadow_experts=self.ep_shadow_experts,
                    layer_shadow_experts=self._ep_shadow_layer_budgets(),
                )
                if self.ep_shadow_experts > 0
                else 0
            )
            weights_bytes += replicated + ep_buffers + narrow_bytes + cp_coll_bytes + shadow_bytes
        elif self.row_shard_attention and context.world_size is not None:
            replicated = replicated_attention_bytes(
                context.world_size,
                prompt_logprobs=bool(self.prompt_logprobs and self.prompt_logprobs.enabled),
                mtp_only=bool(self.speculation and self.speculation.mtp_only),
            )
            if type(replicated) is not int or replicated < 0:
                raise ValueError("replicated_attention_bytes must return a non-negative integer")
            weights_bytes += replicated
        if spec_enabled and self.speculative_schedule in ("split", "both"):
            weights_bytes += split_speculative_storage_bytes(
                world_size=effective_world,
                max_concurrency=self.max_concurrency,
                widths=self.speculation.widths,
                draft_tokens=self.speculation.draft_tokens,
                split_draft_tokens=self.split_speculative_drafts,
                token_capacity=self.speculation.effective_token_capacity(self.max_concurrency),
                graph_budget=self.speculation.effective_graph_budget(self.max_concurrency),
                speculative_schedule=self.speculative_schedule,
                packed_grammar_mask=self.packed_grammar_mask,
                vocabulary_parallel_sampling=self.vocabulary_parallel_sampling,
                dp_ep=self.dp_ep,
                dp_ep_narrow_max_fleet_concurrency=self.dp_ep_narrow_max_fleet_concurrency,
                narrow_vocabulary_parallel_sampling=narrow_vp,
                block_scaled_probabilities=block_scaled_proposal_probabilities_enabled(
                    is_dfly2=(self.speculation.method == "dfly2"),
                    vocabulary_parallel_sampling=False,
                    markov_head_quantization=self.draft_quantization.markov_head_quantization,
                    proposal_probabilities_dtype=self.proposal_probabilities_dtype,
                ),
            )
            if self.sa_extension_depth > 0:
                from ignition.components.capacity import packed_speculative_shapes

                token_cap = self.speculation.effective_token_capacity(self.max_concurrency)
                graph_budget = self.speculation.effective_graph_budget(self.max_concurrency)
                wide_split_shapes = _split_packed_shapes(
                    packed_speculative_shapes(
                        self.max_concurrency,
                        max(self.speculation.widths),
                        token_cap,
                        graph_budget,
                    ),
                    self.split_speculative_drafts,
                )
                narrow_max_batch = 0
                if self.dp_ep and self.dp_ep_narrow_max_fleet_concurrency > 0:
                    narrow_split_shapes = _split_packed_shapes(
                        narrow_packed_speculative_shapes(
                            self.dp_ep_narrow_max_fleet_concurrency,
                            max(self.speculation.widths),
                            token_cap,
                            graph_budget,
                        ),
                        self.split_speculative_drafts,
                    )
                    narrow_max_batch = max((batch for batch, _ in narrow_split_shapes), default=0)
                max_split_batch = max(
                    max((batch for batch, _ in wide_split_shapes), default=0),
                    narrow_max_batch,
                )
                if max_split_batch > 0:
                    # Persistent sa_extension_drafts [B, E] + sa_extension_lengths [B] int32 buffers
                    # (zero DraftProbs delta), plus extra packed_grammar_mask columns when enabled.
                    weights_bytes += max_split_batch * (self.sa_extension_depth + 1) * 4
                    if self.packed_grammar_mask:
                        mask_words = (TEXT_GEOMETRY["vocab_size"] + 31) // 32
                        weights_bytes += max_split_batch * self.sa_extension_depth * mask_words * 4
        if (
            self.dp_ep
            and self.ep_shadow_experts > 0
            and context.world_size is not None
            and context.world_size > 1
            and self.expert_scale_compression.encoding == "csf"
            and context.checkpoint is not None
        ):
            layer_shadow_experts = self._ep_shadow_layer_budgets()
            resolved = _resolve_ep_shadow_csf_metadata(
                context.checkpoint,
                num_shadow_experts=self.ep_shadow_experts,
                layer_shadow_experts=layer_shadow_experts,
            )
            if resolved is not None:
                w13_caps, w2_caps, quantization = resolved
                from .shadow_accounting import (
                    dp_ep_shadow_csf_scale_bytes_from_capacities,
                    dp_ep_shadow_native_scale_bytes,
                )

                try:
                    csf_scale_bytes = dp_ep_shadow_csf_scale_bytes_from_capacities(
                        context.world_size,
                        w13_caps=w13_caps,
                        w2_caps=w2_caps,
                        quantization=quantization,
                        num_shadow_experts=self.ep_shadow_experts,
                        layer_shadow_experts=layer_shadow_experts,
                    )
                except ValueError:
                    csf_scale_bytes = None
                if csf_scale_bytes is not None:
                    native_scale_bytes = dp_ep_shadow_native_scale_bytes(
                        context.world_size,
                        num_shadow_experts=self.ep_shadow_experts,
                        layer_shadow_experts=layer_shadow_experts,
                    )
                    weights_bytes += csf_scale_bytes - native_scale_bytes
        return weights_bytes

    def _effective_world_size(self, context: ParameterContext | None) -> int | None:
        if context is not None:
            if context.world_size is not None:
                return context.world_size
            if context.gpus:
                return len(context.gpus)
        return self.tensor_parallel

    def _ep_token_envelopes(self, world_size: int | None = None) -> tuple[int, int, int]:
        """Return ``(max_prefill_tokens, decode_tokens, ep_hetero_local)`` for DP-EP sizing."""
        from ignition.components.capacity import packed_speculative_shapes, request_capacity

        from hyperflare_recipes.components.packed_prefill import (
            packed_prefill_max_tokens,
            packed_prefill_shapes,
        )

        req_cap = request_capacity(self.max_concurrency)
        decode_tokens = req_cap
        if self.speculation is not None:
            widths = self.speculation.widths
            if max(widths) > 1:
                token_cap = self.speculation.effective_token_capacity(self.max_concurrency)
                raw_spec_shapes = packed_speculative_shapes(
                    self.max_concurrency,
                    max(widths),
                    token_cap,
                    self.speculation.effective_graph_budget(self.max_concurrency),
                )
                split_filtered = self.speculative_schedule == "split" and self.split_speculative_drafts > 0
                spec_shapes = (
                    _split_packed_shapes(raw_spec_shapes, self.split_speculative_drafts)
                    if split_filtered
                    else raw_spec_shapes
                )
                decode_tokens = max(decode_tokens, max((tokens for _, tokens in spec_shapes), default=0))
                if self.sa_extension_depth > 0 and self.speculative_schedule in ("split", "both"):
                    from .config import sa_extended_split_packed_shapes

                    split_d = self.split_speculative_drafts or self.speculation.draft_tokens
                    base_split = (
                        spec_shapes
                        if split_filtered
                        else _split_packed_shapes(raw_spec_shapes, self.split_speculative_drafts)
                    )
                    sa_cap = max((tokens for _, tokens in raw_spec_shapes), default=token_cap or 0)
                    sa_shapes = sa_extended_split_packed_shapes(
                        base_split,
                        split_draft_tokens=split_d,
                        sa_extension_depth=self.sa_extension_depth,
                        max_token_capacity=sa_cap,
                    )
                    decode_tokens = max(
                        decode_tokens,
                        max((tokens for _, tokens in sa_shapes), default=0),
                        split_d + 1 + self.sa_extension_depth,
                    )
        packed_prefill_max = packed_prefill_max_tokens(
            packed_prefill_shapes(
                enabled=self.packed_prefill,
                max_active=self.max_concurrency,
                request_capacity=req_cap,
                prefill_chunk_size=self.prefill_chunk,
                include_wide=self.wide_packed_prefill,
                include_full_4k=self.full_4k_packed_prefill,
            )
        )
        ep_hetero_local = (
            (self.ep_hetero_recv_tokens + world_size - 1) // world_size
            if self.ep_hetero_recv_tokens > 0 and world_size is not None and world_size > 0
            else 0
        )
        return max(self.prefill_chunk, packed_prefill_max), decode_tokens, ep_hetero_local

    def effective_dp_ep_verify_tbo_min_tokens(self, world_size: int | None = None) -> int:
        """Return the effective verify-TBO two-strip token floor for this catalog.

        When ``--dp-ep-verify-tbo`` is enabled and the user leaves
        ``--dp-ep-verify-tbo-min-tokens`` at its default ``627``, a speculative catalog
        whose largest wide decode/verify graph is below 627 would otherwise never
        activate two-strip overlap. Cap that default floor to the largest actual
        decode/verify catalog envelope (at least 78) so the top wide graph rung can
        split; an explicitly supplied floor (including explicit ``627``), disabled
        verify TBO, disabled stream overlap, and non-speculative catalogs retain the
        configured floor unchanged.
        """
        configured = self.dp_ep_verify_tbo_min_tokens
        overlap_enabled = getattr(getattr(self, "stream_overlap", None), "enabled", True)
        if (
            not self.dp_ep_verify_tbo
            or configured != DP_EP_VERIFY_TBO_MIN_TOKENS
            or getattr(self, "_dp_ep_verify_tbo_min_tokens_explicit", False)
            or not overlap_enabled
        ):
            return configured
        speculation = getattr(self, "speculation", None)
        if speculation is None:
            return configured
        widths = getattr(speculation, "widths", ())
        if not widths or max(widths) <= 1:
            return configured
        _, decode_tokens, _ = self._ep_token_envelopes(world_size)
        if not isinstance(decode_tokens, int) or decode_tokens < 78:
            return configured
        return min(configured, decode_tokens)

    def effective_ep_slab_max_local_tokens(self, world_size: int | None = None) -> int:
        """Per-rank primary IPC slab local token capacity for DP-EP MoE All-to-All.

        When dual-channel prefill TBO (``--dp-ep-prefill-tbo`` with stream overlap) splits
        all ``T >= 1024`` even prefill graphs into two half-width strips, every single strip
        across the entire catalog fits within ``max(prefill_chunk // 2, verify_strip_max)``
        (``2,048`` for 4K prefill), letting the two independent TBO channels share the exact
        same total IPC slab VRAM as one ``4,096``-token channel (``243 + 243 = 486 MiB``).
        """
        if not self.dp_ep:
            return 0
        max_prefill_tokens, decode_tokens, ep_hetero_local = self._ep_token_envelopes(world_size)
        floor_method = getattr(self, "effective_dp_ep_verify_tbo_min_tokens", None)
        verify_tbo_floor = (
            int(floor_method(world_size))
            if callable(floor_method)
            else int(self.dp_ep_verify_tbo_min_tokens)
        )
        overlap_enabled = bool(self.stream_overlap.enabled)
        if not (overlap_enabled and (self.dp_ep_prefill_tbo or self.dp_ep_verify_tbo)):
            return min(
                max(max_prefill_tokens, decode_tokens, ep_hetero_local),
                EP_MAX_LOCAL_TOKENS,
            )
        prefill_tbo_active = bool(
            self.dp_ep_prefill_tbo
            and max_prefill_tokens >= 1024
            and max_prefill_tokens % 2 == 0
        )
        if prefill_tbo_active:
            prefill_strip_max = max(max_prefill_tokens // 2, min(max_prefill_tokens, 1023))
        else:
            prefill_strip_max = max_prefill_tokens
        if self.dp_ep_verify_tbo and decode_tokens >= verify_tbo_floor:
            verify_strip_max = max((decode_tokens + 1) // 2, verify_tbo_floor - 1)
        else:
            verify_strip_max = decode_tokens
        single_strip_max = max(prefill_strip_max, verify_strip_max)
        # Active prefill TBO emits no strip wider than single_strip_max, so clamping
        # ep_hetero_local avoids oversizing both TBO slabs. Below-threshold or odd prefill
        # catalogs never split and retain the full single-strip slab and receive floor.
        bounded_hetero = min(ep_hetero_local, single_strip_max) if prefill_tbo_active else ep_hetero_local
        return min(max(single_strip_max, bounded_hetero), EP_MAX_LOCAL_TOKENS)

    def effective_ep_tbo_slab_max_local_tokens(self, world_size: int | None = None) -> int:
        """Per-rank secondary IPC slab local token capacity for dual-channel DP-EP TBO.

        Returns ``0`` when neither ``--dp-ep-prefill-tbo`` nor ``--dp-ep-verify-tbo`` is
        enabled or when ``--no-stream-overlap`` disables auxiliary-stream overlap.
        """
        if not self.dp_ep or not self.stream_overlap.enabled:
            return 0
        if not (self.dp_ep_prefill_tbo or self.dp_ep_verify_tbo):
            return 0
        max_prefill_tokens, decode_tokens, _ = self._ep_token_envelopes(world_size)
        floor_method = getattr(self, "effective_dp_ep_verify_tbo_min_tokens", None)
        verify_tbo_floor = (
            int(floor_method(world_size))
            if callable(floor_method)
            else int(self.dp_ep_verify_tbo_min_tokens)
        )
        prefill_tbo_cap = (
            max_prefill_tokens // 2
            if (self.dp_ep_prefill_tbo and max_prefill_tokens >= 1024 and max_prefill_tokens % 2 == 0)
            else 0
        )
        verify_tbo_cap = (
            (decode_tokens + 1) // 2
            if (self.dp_ep_verify_tbo and decode_tokens >= verify_tbo_floor)
            else 0
        )
        return min(max(prefill_tbo_cap, verify_tbo_cap), EP_MAX_LOCAL_TOKENS)

    def effective_ep_tbo_hetero_recv_tokens(self, world_size: int | None = None) -> int:
        """Per-strip cross-rank EP receive token budget provisioned on two-strip prefill graphs."""
        if (
            not self.dp_ep
            or not self.dp_ep_prefill_tbo
            or not self.stream_overlap.enabled
            or self.ep_hetero_recv_tokens <= 0
            or world_size is None
            or world_size < 2
        ):
            return 0
        max_prefill_tokens, _, _ = self._ep_token_envelopes(world_size)
        if max_prefill_tokens < 1024 or max_prefill_tokens % 2:
            return 0
        strip_cap = min(
            self.effective_ep_slab_max_local_tokens(world_size),
            self.effective_ep_tbo_slab_max_local_tokens(world_size),
        )
        if strip_cap <= 0:
            return 0
        return min(self.ep_hetero_recv_tokens, world_size * strip_cap)

    def effective_ep_max_local_tokens(self, world_size: int | None = None) -> int:
        """Per-rank single-strip local token ceiling declared to Helios.

        Helios treats any Wide graph with ``effective_tokens <= ep_max_local_tokens`` as
        single-strip (1 EP All-to-All round per MoE layer) and eligible for heterogeneous
        waves alongside smaller graphs or ``zero_live_full_main``. When two-strip TBO is
        active (auxiliary-stream overlap enabled and the configured catalog reaches the
        TBO threshold), clamping this manifest boundary strictly below the smallest
        two-strip threshold guarantees multi-strip graphs execute only in homogeneous
        lockstep waves. Without stream overlap, or when the catalog has no eligible
        two-strip shape, the full single-strip ceiling is declared.
        """
        cap = self.effective_ep_slab_max_local_tokens(world_size)
        if cap <= 0:
            return 0
        if self.stream_overlap.enabled and (self.dp_ep_prefill_tbo or self.dp_ep_verify_tbo):
            max_prefill_tokens, decode_tokens, _ = self._ep_token_envelopes(world_size)
            floor_method = getattr(self, "effective_dp_ep_verify_tbo_min_tokens", None)
            verify_tbo_floor = (
                int(floor_method(world_size))
                if callable(floor_method)
                else int(self.dp_ep_verify_tbo_min_tokens)
            )
            if (
                self.dp_ep_prefill_tbo
                and max_prefill_tokens >= 1024
                and max_prefill_tokens % 2 == 0
            ):
                cap = min(cap, 1023)
            if self.dp_ep_verify_tbo and decode_tokens >= verify_tbo_floor:
                cap = min(cap, verify_tbo_floor - 1)
        return cap

    def effective_ep_hetero_peer_max_tokens(self, world_size: int | None = None) -> int:
        """Per-peer single-strip token upper bound in heterogeneous waves.

        Includes ``ep_coexec_prefill_max_tokens`` when ``--dp-ep-coexec-prefill`` is active
        because single-strip ``coexec_prefill`` and non-prefill partner graphs up to that
        cap execute in the same heterogeneous wave as smaller single-strip decode/verify
        graphs.
        """
        cap = self.effective_ep_max_local_tokens(world_size)
        if cap <= 0 or not self.dp_ep_coexec_prefill:
            return cap
        coexec_max = min(
            self.effective_ep_slab_max_local_tokens(world_size),
            self.ep_hetero_recv_tokens,
            self.prefill_chunk,
        )
        return max(cap, coexec_max)

    def effective_coexec_prefill_capacities(
        self,
        terminal_capacities,
        *,
        world_size: int | None = None,
        ep_max_local_tokens: int | None = None,
    ) -> tuple[int, ...]:
        """Single-strip FullMainOnly non-terminal prefill capacities eligible for DP-EP co-execution.

        Every ``coexec_prefill{T}`` graph executes one EP barrier per layer on the primary
        base-codec EP slab (never two-strip TBO or prefill-only codec aliases), so its
        capacity must fit within both the primary EP slab and ``ep_hetero_recv_tokens``.
        """
        if not (self.dp_ep and self.dp_ep_coexec_prefill and self.ep_hetero_recv_tokens > 0):
            return ()
        slab_cap = (
            self.effective_ep_slab_max_local_tokens(world_size)
            if ep_max_local_tokens is None
            else int(ep_max_local_tokens)
        )
        upper = min(slab_cap, self.ep_hetero_recv_tokens)
        if upper <= 0:
            return ()
        return tuple(sorted(int(cap) for cap in terminal_capacities if 0 < int(cap) <= upper))

    def effective_cp_prefill_group_sizes(
        self,
        world_size: int | None = None,
    ) -> tuple[int, ...]:
        """Supported Context-Parallel subgroup sizes (sorted divisors of world_size in {2, 4})."""
        if not (self.dp_ep and self.dp_ep_cp_prefill):
            return ()
        resolved_world = self._effective_world_size(None) if world_size is None else int(world_size)
        if resolved_world is None or resolved_world < 2:
            return ()
        return tuple(size for size in (2, 4) if resolved_world % size == 0)

    def effective_cp_prefill_capacities(
        self,
        *,
        world_size: int | None = None,
        ep_max_local_tokens: int | None = None,
        context: int | None = None,
    ) -> dict[int, tuple[int, ...]]:
        """Non-terminal CP-EP prefill chunk capacities per CP group size.

        Every ``cp{G}_prefill{T}`` graph splits ``T`` into two ``h = T // 2`` half-chunks
        and assigns ``st = h // G = T // (2 * G)`` local rows per rank per half-chunk
        (``2 * st = T // G`` total local rows per rank). Bounding ``st <= ep_slab_max_local``
        and ``2 * st <= prefill_chunk`` guarantees zero extra EP slab VRAM and zero extra
        per-rank decoder scratch VRAM while unlocking ``G``-wide chunk sizes (e.g.
        ``{4096, 8192, 16384}`` for ``CP4`` and ``{4096, 8192}`` for ``DP2-CP2`` at
        ``prefill_chunk = 4096``).
        """
        group_sizes = self.effective_cp_prefill_group_sizes(world_size)
        if not group_sizes:
            return {}
        slab_cap = (
            self.effective_ep_slab_max_local_tokens(world_size)
            if ep_max_local_tokens is None
            else int(ep_max_local_tokens)
        )
        if slab_cap <= 0:
            return {}
        catalog: dict[int, tuple[int, ...]] = {}
        for cp_size in group_sizes:
            align = 256 * cp_size  # Ensures h = T // 2 and st = h // cp_size is 128-aligned.
            upper = min(2 * cp_size * slab_cap, cp_size * self.prefill_chunk)
            if context is not None:
                upper = min(upper, int(context))
            upper = (upper // align) * align
            if upper < align:
                continue
            lower = min(self.prefill_chunk, upper)
            caps: list[int] = []
            cap = align
            while cap <= upper:
                if cap >= lower:
                    caps.append(cap)
                cap *= 2
            if upper not in caps:
                caps.append(upper)
            if caps:
                catalog[cp_size] = tuple(sorted(set(caps)))
        return catalog

    def effective_cp_terminal_prefill_capacities(
        self,
        *,
        world_size: int | None = None,
        ep_max_local_tokens: int | None = None,
        context: int | None = None,
    ) -> dict[int, tuple[int, ...]]:
        """Full-world CP4 terminal-prefill capacities bounded by the configured prefill chunk."""
        catalog = self.effective_cp_prefill_capacities(
            world_size=world_size,
            ep_max_local_tokens=ep_max_local_tokens,
            context=context,
        )
        return cp_terminal_prefill_capacities(
            catalog,
            self.prefill_chunk,
            world_size=world_size,
        )

    def effective_cp_sharded_kv_decode_capacities(
        self,
        *,
        world_size: int | None = None,
    ) -> tuple[int, ...]:
        """Supported Context-Parallel sharded-KV decode batch capacities ``<= narrow_max_batch``."""
        if not (self.dp_ep and self.dp_ep_cp_sharded_kv_decode and self.dp_ep_narrow_max_fleet_concurrency > 0):
            return ()
        resolved_world = self._effective_world_size(None) if world_size is None else int(world_size)
        if resolved_world is not None and resolved_world not in (2, 4):
            return ()
        narrow_batches = set(narrow_batch_capacities(self.dp_ep_narrow_max_fleet_concurrency))
        return tuple(cap for cap in (1, 2, 4) if cap in narrow_batches)

    def effective_cp_sharded_kv_decode_max_tokens(
        self,
        *,
        world_size: int | None = None,
    ) -> int:
        """Maximum token rows exchanged per step across all exported ``cp{G}_*`` decode/verify graphs."""
        caps = self.effective_cp_sharded_kv_decode_capacities(world_size=world_size)
        if not caps:
            return 0
        spec_enabled = self.speculation is not None and self.speculation.draft_tokens > 0
        sizing = narrow_catalog_sizing(
            max_fleet_concurrency=self.dp_ep_narrow_max_fleet_concurrency,
            prefill_chunk=self.prefill_chunk,
            packed_prefill=self.packed_prefill,
            wide_packed_prefill=self.wide_packed_prefill,
            speculation=spec_enabled,
            widths=self.speculation.widths if spec_enabled else (1,),
            draft_tokens=self.speculation.draft_tokens if spec_enabled else 0,
            token_capacity=(
                self.speculation.effective_token_capacity(self.max_concurrency)
                if spec_enabled
                else None
            ),
            graph_budget=(
                self.speculation.effective_graph_budget(self.max_concurrency)
                if spec_enabled
                else 24
            ),
            speculative_schedule=self.speculative_schedule,
            split_speculative_drafts=self.split_speculative_drafts,
            sa_extension_depth=self.sa_extension_depth,
        )
        cap_set = frozenset(caps)
        packed_max = max(
            (tokens for batch, tokens in sizing.packed_speculative_shapes if batch in cap_set),
            default=0,
        )
        split_max = max(
            (tokens for batch, tokens in sizing.split_packed_speculative_shapes if batch in cap_set),
            default=0,
        )
        return max(max(caps), packed_max, split_max)

    def _active_dp_ep_parameters(
        self, context: ParameterContext | None = None,
    ) -> tuple[tuple[str, ParameterScope, Any], ...]:
        if not self.dp_ep:
            return ()
        world_size = self._effective_world_size(context)
        entries: list[tuple[str, ParameterScope, Any]] = [
            ("dp_ep", ParameterScope.DEPLOYMENT, True),
            ("ep_dispatch_codec", ParameterScope.COMBINE, self.ep_dispatch_codec),
            ("ep_combine_codec", ParameterScope.COMBINE, self.ep_combine_codec),
            ("ep_expert_layout", ParameterScope.TARGET_WEIGHT, self.ep_expert_layout),
            (
                "ep_max_local_tokens",
                ParameterScope.DEPLOYMENT,
                self.effective_ep_max_local_tokens(world_size),
            ),
        ]
        if self.dp_ep_verify_w4a4_mx:
            entries.append(("dp_ep_verify_w4a4_mx", ParameterScope.COMBINE, True))
            entries.append((
                "dp_ep_verify_w4a4_mx_min_tokens",
                ParameterScope.COMBINE,
                self.dp_ep_verify_w4a4_mx_min_tokens,
            ))
            if self.dp_ep_verify_w4a4_mx_p1_only:
                entries.append(("dp_ep_verify_w4a4_mx_p1_only", ParameterScope.COMBINE, True))
        if self.ep_hetero_recv_tokens > 0:
            entries.append(("ep_hetero_recv_tokens", ParameterScope.DEPLOYMENT, self.ep_hetero_recv_tokens))
        if self.dp_ep_narrow_max_fleet_concurrency > 0:
            entries.append((
                "dp_ep_narrow_max_fleet_concurrency",
                ParameterScope.DEPLOYMENT,
                self.dp_ep_narrow_max_fleet_concurrency,
            ))
            if self.dp_ep_narrow_dma_mxfp8:
                entries.append(("dp_ep_narrow_dma_mxfp8", ParameterScope.COMBINE, True))
        if self.dp_ep_prefill_tbo:
            entries.append(("dp_ep_prefill_tbo", ParameterScope.DEPLOYMENT, True))
        if self.dp_ep_verify_tbo:
            entries.append(("dp_ep_verify_tbo", ParameterScope.DEPLOYMENT, True))
            verify_tbo_min_tokens = self.effective_dp_ep_verify_tbo_min_tokens(world_size)
            if verify_tbo_min_tokens != DP_EP_VERIFY_TBO_MIN_TOKENS:
                entries.append((
                    "dp_ep_verify_tbo_min_tokens",
                    ParameterScope.DEPLOYMENT,
                    verify_tbo_min_tokens,
                ))
        if self.dp_ep_tbo_reserve_sms != 8:
            entries.append((
                "dp_ep_tbo_reserve_sms",
                ParameterScope.DEPLOYMENT,
                int(self.dp_ep_tbo_reserve_sms),
            ))
        if self.dp_ep_coexec_prefill:
            entries.append(("dp_ep_coexec_prefill", ParameterScope.DEPLOYMENT, True))
            coexec_max = min(
                self.effective_ep_slab_max_local_tokens(world_size),
                self.ep_hetero_recv_tokens,
                self.prefill_chunk,
            )
            if coexec_max > 0:
                entries.append(("ep_coexec_prefill_max_tokens", ParameterScope.DEPLOYMENT, coexec_max))
        if self.dp_ep_cp_prefill:
            entries.append(("dp_ep_cp_prefill", ParameterScope.DEPLOYMENT, True))
            entries.append(("dp_ep_cp_zigzag", ParameterScope.DEPLOYMENT, True))
            cp_catalog = self.effective_cp_prefill_capacities(world_size=world_size)
            if cp_catalog:
                entries.append(("dp_ep_cp_group_sizes", ParameterScope.DEPLOYMENT, sorted(cp_catalog)))
                cp_max = max(max(caps) for caps in cp_catalog.values())
                entries.append(("ep_cp_prefill_max_tokens", ParameterScope.DEPLOYMENT, cp_max))
                terminal_catalog = cp_terminal_prefill_capacities(
                    cp_catalog,
                    self.prefill_chunk,
                    world_size=world_size,
                )
                if terminal_catalog:
                    entries.append(("dp_ep_cp_terminal_prefill", ParameterScope.DEPLOYMENT, True))
                    entries.append((
                        "ep_cp_terminal_prefill_max_tokens",
                        ParameterScope.DEPLOYMENT,
                        max(max(caps) for caps in terminal_catalog.values()),
                    ))
        if self.dp_ep_cp_sharded_kv_decode:
            entries.append(("dp_ep_cp_sharded_kv_decode", ParameterScope.DEPLOYMENT, True))
            if world_size in (2, 4):
                entries.append(("dp_ep_cp_sharded_kv_group_size", ParameterScope.DEPLOYMENT, world_size))
            sharded_caps = self.effective_cp_sharded_kv_decode_capacities(world_size=world_size)
            if sharded_caps:
                entries.append(("dp_ep_cp_sharded_kv_capacities", ParameterScope.DEPLOYMENT, list(sharded_caps)))
        tbo_hetero_recv = self.effective_ep_tbo_hetero_recv_tokens(world_size)
        if tbo_hetero_recv > 0:
            entries.append(("ep_tbo_hetero_recv_tokens", ParameterScope.DEPLOYMENT, tbo_hetero_recv))
            entries.append(("ep_prefill_tbo_min_tokens", ParameterScope.DEPLOYMENT, 1024))
        if self.prefill_ep_dispatch_codec != "auto":
            entries.append(("prefill_ep_dispatch_codec", ParameterScope.COMBINE, self.prefill_ep_dispatch_codec))
        if self.prefill_ep_combine_codec != "auto":
            entries.append(("prefill_ep_combine_codec", ParameterScope.COMBINE, self.prefill_ep_combine_codec))
        if self.ep_shadow_experts > 0:
            entries.append(("ep_shadow_experts", ParameterScope.TARGET_WEIGHT, self.ep_shadow_experts))
            entries.append((
                "ep_shadow_selection",
                ParameterScope.TARGET_WEIGHT,
                (
                    "router_correction_bias"
                    if self.ep_shadow_profile is None
                    or ep_shadow_profile_is_budget_only_profile(self.ep_shadow_profile)
                    else "profile"
                ),
            ))
            if self.ep_shadow_profile is not None:
                profile_path = Path(self.ep_shadow_profile).expanduser()
                try:
                    profile_bytes = _read_ep_shadow_profile_snapshot(profile_path)
                except ValueError as exc:
                    raise UsageError(str(exc)) from exc
                entries.append((
                    "ep_shadow_profile_sha256",
                    ParameterScope.TARGET_WEIGHT,
                    hashlib.sha256(profile_bytes).hexdigest(),
                ))
            elif self.ep_shadow_layer_experts is not None:
                entries.append((
                    "ep_shadow_profile_sha256",
                    ParameterScope.TARGET_WEIGHT,
                    preset_profile_sha256(
                        self.ep_shadow_layer_experts,
                        num_layers=int(TEXT_GEOMETRY["num_hidden_layers"]),
                    ),
                ))
            if self.ep_shadow_layer_experts is not None:
                entries.append((
                    "ep_shadow_layer_experts_preset",
                    ParameterScope.TARGET_WEIGHT,
                    self.ep_shadow_layer_experts.strip(),
                ))
            if self.ep_shadow_profile is not None or self.ep_shadow_layer_experts is not None:
                try:
                    budgets = self._ep_shadow_layer_budgets(fail_if_missing=True)
                    if self.ep_shadow_profile is not None and (
                        _read_ep_shadow_profile_snapshot(profile_path) != profile_bytes
                    ):
                        raise ValueError(
                            f"--ep-shadow-profile file changed while reading: {profile_path}"
                        )
                except ValueError as exc:
                    raise UsageError(str(exc)) from exc
                if budgets is not None:
                    entries.append((
                        "ep_shadow_layer_experts",
                        ParameterScope.TARGET_WEIGHT,
                        list(budgets),
                    ))
            csf_caps = self._ep_shadow_csf_capacities(context)
            if csf_caps is not None:
                w13_caps, w2_caps, quantization = csf_caps
                entries.append((
                    "ep_shadow_csf_w13_record_capacity",
                    ParameterScope.TARGET_WEIGHT,
                    list(w13_caps),
                ))
                entries.append((
                    "ep_shadow_csf_w2_record_capacity",
                    ParameterScope.TARGET_WEIGHT,
                    list(w2_caps),
                ))
                entries.append((
                    "ep_shadow_csf_quantization",
                    ParameterScope.TARGET_WEIGHT,
                    quantization,
                ))
        if self.effective_ep_streaming_bar1():
            entries.append(("ep_streaming_bar1", ParameterScope.DEPLOYMENT, True))
        return tuple(entries)

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        entries = super().manifest_parameters(context)
        if self.prefill_dma_codec == "bf16":
            entries = [item for item in entries if item[0] != "prefill_dma_codec"]
        if self.speculation is None:
            entries = [item for item in entries if item[0] != "speculation.vocabulary_parallel_sampling"]
        if self.speculative_schedule == "fused":
            entries = [item for item in entries if item[0] != "speculative_schedule"]
        if not self.split_speculative_drafts:
            entries = [item for item in entries if item[0] != "split_speculative_drafts"]
        if not self.sa_extension_depth:
            entries = [item for item in entries if item[0] != "sa_extension_depth"]
        if not self.packed_grammar_mask:
            entries = [item for item in entries if item[0] != "packed_grammar_mask"]
        if self.proposal_probabilities_dtype == "auto":
            entries = [item for item in entries if item[0] != "proposal_probabilities_dtype"]
        if not self.wide_packed_prefill:
            # Omit default-off opt-in flag from manifest_parameters so default manifests remain compatible.
            entries = [item for item in entries if item[0] != "wide_packed_prefill"]
        if not self.interleaved_kv_pages:
            entries = [item for item in entries if item[0] != "interleaved_kv_pages"]
        if not self.full_4k_packed_prefill:
            entries = [item for item in entries if item[0] != "full_4k_packed_prefill"]
        if not self.prefill_w4a4_mx:
            entries = [item for item in entries if item[0] != "prefill_w4a4_mx"]
        if not self.prefill_w4a4_mx_p1_only:
            entries = [item for item in entries if item[0] != "prefill_w4a4_mx_p1_only"]
        if not self.draft_w4a4_mx:
            entries = [item for item in entries if item[0] != "draft_w4a4_mx"]
        entries.extend(self._active_dp_ep_parameters(context))
        return entries

    def reproduction_args(self, context: ParameterContext) -> list[str]:
        args = super().reproduction_args(context)
        if not self.dp_ep:
            return args
        rewritten: list[str] = []
        index = 0
        while index < len(args):
            if args[index] == "--max-concurrency" and index + 1 < len(args):
                rewritten.extend(["--max-concurrency-per-rank", args[index + 1]])
                index += 2
                continue
            rewritten.append(args[index])
            index += 1
        return rewritten

    def status_parts(self, context: ParameterContext) -> list[str]:
        parts = super().status_parts(context)
        if not self.dp_ep:
            return parts
        bare_concurrency = f"concurrency {self.max_concurrency}"
        world_size = self._effective_world_size(context)
        if world_size is not None and world_size >= 2:
            concurrency_label = f"concurrency {self.max_concurrency * world_size} fleet ({self.max_concurrency}/rank)"
            topology_label = f"DP{world_size}-EP{world_size} · {world_size} independent KV pools"
        else:
            concurrency_label = f"concurrency {self.max_concurrency}/rank"
            topology_label = _DP_EP_STATUS_LABEL
        rewritten = list(parts)
        if rewritten and rewritten[0] == bare_concurrency:
            rewritten[0] = concurrency_label
        for idx, part in enumerate(rewritten):
            if part == _DP_EP_STATUS_LABEL:
                rewritten[idx] = topology_label
        return rewritten

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        result = super().to_dict(context)
        if self.speculation is not None and isinstance(result.get("speculation"), dict):
            result["speculation"] = {
                **result["speculation"],
                "vocabulary_parallel_sampling": self.vocabulary_parallel_sampling,
            }
        if self.speculative_schedule != "fused":
            result["speculative_schedule"] = self.speculative_schedule
        if self.split_speculative_drafts:
            result["split_speculative_drafts"] = self.split_speculative_drafts
        if self.sa_extension_depth:
            result["sa_extension_depth"] = self.sa_extension_depth
        if self.packed_grammar_mask:
            result["packed_grammar_mask"] = True
        if self.proposal_probabilities_dtype != "auto":
            result["proposal_probabilities_dtype"] = self.proposal_probabilities_dtype
        if self.interleaved_kv_pages:
            result["interleaved_kv_pages"] = True
        for key, _, value in self._active_dp_ep_parameters(context):
            result[key] = value
        return result


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank

    draft_checkpoint = (
        _resolve_dfly2_checkpoint(snapshot, plan)
        if plan.speculation is not None and plan.speculation.method == "dfly2"
        else None
    )
    from .trellismx import resolve_trellismx_source, trellismx_predictor_model_tag

    tmx_source = resolve_trellismx_source(snapshot, world_size=plan.world_size)
    prep_kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if plan.parameters.tiered_moe_offload.enabled:
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        model_tag = trellismx_predictor_model_tag(tmx_source)
        offload_params = plan.parameters.tiered_moe_offload
        if tmx_source is not None:
            offload_params = replace(offload_params, default_predictor_model=model_tag)
        resolved_offload = TieredMoeAttachment.resolve_parameters(
            offload_params,
            model_tag=model_tag,
            hub_cache=plan.hub_cache,
        )
        prep_kwargs["parameters"] = replace(prep_kwargs["parameters"], tiered_moe_offload=resolved_offload)
    extra_config = (
        {
            "trellismx_sidecar_sha256": tmx_source.manifest_sha256,
            "trellismx_source": tmx_source,
        }
        if tmx_source is not None
        else {}
    )
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        draft_checkpoint=draft_checkpoint,
        sm103=getattr(plan, "sm103", None),
        lcm_shards=getattr(getattr(plan, "parameter_context", None), "lcm_shards", None),
        **extra_config,
    )
    _register_snapshot_ep_shadow_csf_capacities(plan, snapshot)
    if plan.world_size == 1:
        prepared = prepare_rank(
            snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage
        )
    else:
        prepared = prepare_group(
            snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
            ranks=ranks, checkpoint=plan.checkpoint,
        )
    prior_csf_cache = dict(_EP_SHADOW_CSF_RUNTIME_CAPACITIES)
    try:
        _record_prepared_ep_shadow_csf_capacities(plan, prepared)
        from .export_audit import validate_prepared_export_manifest

        validate_prepared_export_manifest(plan, prepared, snapshot=snapshot)
    except Exception:
        _EP_SHADOW_CSF_RUNTIME_CAPACITIES.clear()
        _EP_SHADOW_CSF_RUNTIME_CAPACITIES.update(prior_csf_cache)
        close = getattr(prepared, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
        raise
    return prepared


def _inspect_trellismx_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    from .trellismx import resolve_trellismx_source

    source = resolve_trellismx_source(metadata)
    if source is None:
        return None
    non_moe_bytes = max(
        0,
        replacement.device_bytes - RECIPE.parameters.tiered_moe_offload.offloaded_expert_bytes,
    )
    device_bytes = source.total_sidecar_bytes + non_moe_bytes
    base_fields = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    base_fields.update(
        device_bytes=device_bytes,
        draft_bytes=replacement.draft_bytes,
        scale_compressed_device_bytes={"csf": device_bytes},
        ranks=_rank_costs_table(3_043_840, low_overhead_worlds=(1, 2)),
        plain_ranks=_rank_costs_table(2_841_088, low_overhead_worlds=(1, 2)),
    )
    return DeepSeek41Checkpoint(
        **base_fields,
        trellismx_sidecar_bytes=source.total_sidecar_bytes,
    )


def _inspect_deepseek41_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    """Inspect a DeepSeek V4.1 replacement checkpoint for TrellisMX sidecars or CSF shadow capacities."""
    trellismx = _inspect_trellismx_replacement(metadata, replacement)
    if trellismx is not None:
        return trellismx
    from .shadow_accounting import inspect_checkpoint_csf_shadow_metadata

    csf_meta = inspect_checkpoint_csf_shadow_metadata(metadata)
    if csf_meta is None:
        return None
    w13_caps, w2_caps, quantization = csf_meta
    base_fields = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    return DeepSeek41Checkpoint(
        **base_fields,
        ep_shadow_csf_w13_record_capacity=w13_caps,
        ep_shadow_csf_w2_record_capacity=w2_caps,
        ep_shadow_csf_quantization=quantization,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="deepseek41",
    served_model_name="DeepSeek-V4.1-Flash",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_deepseek41_replacement,
    speculative_methods=MappingProxyType({
        "dspark": SpeculativeMethod(_rank_costs_table(3_043_840), draft_bytes=7_932_874_632),
        "dfly2": SpeculativeMethod(
            _rank_costs_table(2_847_232), draft_bytes=8_847_248_264, label="DFly2", mixed_prefill=False,
        ),
    }),
    # Recommended sampling, including top-p 1.0: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017#minimal-inference.
    # Repetition-penalty bounds enable measured use over prompt + output, matching vLLM/HF semantics.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=1., top_k=-1,
        ranges={"repetition_penalty": SamplingRange(1., 1.1)},
    ),
    checkpoints=(
        Checkpoint(
            alias="deepseek-v4.1-flash",
            repository="deepseek-ai/DeepSeek-V4.1-Flash-1017",
            revision="1bae0e1088993b9b82de08f59de5be5a34e42170",
            architecture="DeepseekV41ForCausalLM",
            stored_bytes=510_286_023_000,
            device_bytes=306_557_453_640,
            draft_bytes=7_932_874_632,
            # Estimate half of backbone scale bytes saved; retain the full draft budget.
            scale_compressed_device_bytes={"csf": 298_063_988_040},
        ),
    ),
    context=1048576,
    page_tokens=128,
    verification_rows=0,
    parameters=DeepSeek41Parameters(
        max_concurrency=32,
        max_concurrency_limit=MAX_CONCURRENCY,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=64,
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    max_images=4,
    image_bytes=32 << 20,
    ranks=_rank_costs_table(3_043_840),
    plain_ranks=_rank_costs_table(2_841_088),
)

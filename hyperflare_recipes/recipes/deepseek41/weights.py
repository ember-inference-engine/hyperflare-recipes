# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native FP8/MXFP4 checkpoint transfers and tensor-parallel partitions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import partial
import hashlib
import json
import math
from pathlib import Path

import torch

from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.components.shadow_csf import (
    CompactCsfSubArenaLayout,
    align_csf_record_capacity,
    compact_csf_exception_record_count,
    compact_csf_payload_max_exceptions,
    compact_csf_segment_record_capacity,
    repack_compact_csf_payload,
)
from hyperflare_recipes.components.block_fp8_weights import BlockFP8WeightLoader
from hyperflare_recipes.components.dense_epilogues import should_pack_unpadded_k64
from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head
from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight, fp8_markov_head
from ignition.preparation.persistent import persistent_copy, persistent_empty, allocated_tensor_bytes
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import (
    MAX_ELASTIC_EP_SHADOW_EXPERTS,
    MAX_EP_SHADOW_EXPERTS,
    ModelConfig,
    read_ep_shadow_layer_budgets,
    reconcile_ep_shadow_layer_budgets,
    row_shard_attention_encoder_layers,
    shares_narrow_wo_a,
)
from .steering import SteeringSidecar
from ignition.preparation.rebuild_manifest import (
    CONTAINER_FIELDS,
    Opaque,
    PartitionPart,
    Partitioned,
    Replicated,
    annotate_partition,
    partition_dim0,
    partition_dim1,
    weight_container,
)

_UNSET = object()


@weight_container(('router', 'correction', 'experts', 'shared', 'vision_correction', 'shadow_local_expert_id'))
@dataclass(frozen=True)
class ExpertWeights:
    router: torch.Tensor
    correction: torch.Tensor
    experts: object
    shared: MLPWeights
    vision_correction: torch.Tensor | None = None
    shadow_local_expert_id: torch.Tensor | None = None


@weight_container(('attention', 'experts', 'residual', 'engram'))
@dataclass(frozen=True)
class LayerWeights:
    attention: dict
    experts: ExpertWeights
    residual: dict
    engram: dict | None


@weight_container(('output', 'shared', 'engram_projection', 'q_b', 'wo_b'))
@dataclass(frozen=True)
class NarrowLayerRepacks:
    """TP-sharded projections repacked per layer for dual-mode narrow graphs."""

    output: object | None
    shared: MLPWeights
    engram_projection: object | None = None
    q_b: object | None = None
    wo_b: object | None = None


@weight_container(('layers', 'main_projection', 'markov_head', 'draft_head'))
@dataclass(frozen=True)
class NarrowDraftRepacks:
    """TP-sharded DSpark draft repacks for dual-mode narrow proposal graphs."""

    layers: tuple[NarrowLayerRepacks, ...]
    main_projection: object | None = None
    markov_head: object | None = None
    draft_head: object | None = None


@weight_container(('layers', 'draft', 'head'))
@dataclass(frozen=True)
class NarrowWeights:
    """Newly allocated TP-repacked weights for dual-mode DP-EP narrow graphs.

    Zero-copy shared tensors (EP routed MoE experts, MXFP8 ``q_b``, BF16 ``head``,
    BF16/FP8 ``markov_head``, MXFP8 ``main_projection``, norms, and sinks) stay
    ``None`` here so ``declare_weights`` records each physical allocation once.
    """

    layers: tuple[NarrowLayerRepacks, ...]
    draft: NarrowDraftRepacks | None = None
    head: object | None = None


def _can_zero_copy_slice_mxfp8(linear_weight, start_row: int, stop_row: int) -> bool:
    """True when ``linear_weight`` is a canonical CUDA MXFP8 weight with 128-row-aligned slice bounds."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight

    if not isinstance(linear_weight, MXFP8LinearWeight):
        return False
    w = linear_weight.weight
    if getattr(w, "values_tiled", None) is not None:
        return False
    if w.scale_mma.device.type != "cuda":
        return False
    return (
        0 <= start_row < stop_row <= linear_weight.out_features
        and start_row % 128 == 0
        and (stop_row - start_row) % 128 == 0
    )


def _zero_offset_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return a zero-copy view over the exact element byte span with ``storage_offset() == 0``.

    Shared multi-rank compiled forwards validate ``(shape, stride, storage_offset, dtype,
    device, alias)`` on every tensor input across ranks. Rebasing contiguous rank slices onto
    a tight sub-storage keeps zero extra device bytes while giving every rank identical
    ``storage_offset == 0`` and tight storage extent.
    """
    if not tensor.is_contiguous():
        raise ValueError("zero-offset view requires a contiguous tensor")
    byte_offset = int(tensor.storage_offset()) * tensor.element_size()
    byte_length = tensor.numel() * tensor.element_size()
    if byte_length == 0:
        return tensor
    if byte_offset == 0 and tensor.untyped_storage().nbytes() == byte_length:
        return tensor
    sub_storage = tensor.untyped_storage()[byte_offset:byte_offset + byte_length]
    return torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
        sub_storage, 0, tensor.shape, tensor.stride()
    )


def _narrow_wo_output(wide, wo_b, first, last):
    """Rebase whole WO-A groups onto the same tight layouts as a separate TP pack."""
    a = wide.wo_a
    # b12x stores the group axis first physically but last in the GEMM views.
    values = _zero_offset_view(a.values.permute(2, 0, 1)[first:last])
    scales = None if a.scale_rows is None else _zero_offset_view(a.scale_rows[first:last])
    mma = _zero_offset_view(a.scale_mma.permute(5, 2, 4, 0, 1, 3)[first:last])
    wo_a = replace(
        a,
        values=values[0] if last - first == 1 else values.permute(1, 2, 0),
        scale_rows=scales,
        scale_mma=mma.permute(3, 4, 1, 5, 2, 0),
    )
    return replace(wide, wo_a=wo_a, wo_b=wo_b, groups=last - first)


def slice_mxfp8_linear_rows(linear_weight, start_row: int, stop_row: int):
    """Return a zero-copy 128-row-aligned row slice of an ``MXFP8LinearWeight``.

    Both ``values`` and ``scale_mma`` (``F8_128x4`` tile layout) are rebased onto tight
    sub-storage views over the parent allocation with ``storage_offset() == 0`` and zero
    extra device bytes so all ranks match one shared compiled forward signature.
    """
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization.mxfp8 import MXFP8Rows, dense_scale_storage, dense_scale_view_from_storage

    if not isinstance(linear_weight, MXFP8LinearWeight):
        raise TypeError(f"slice_mxfp8_linear_rows requires MXFP8LinearWeight, got {type(linear_weight).__name__}")
    w = linear_weight.weight
    if getattr(w, "values_tiled", None) is not None:
        raise ValueError("cannot zero-copy slice MXFP8LinearWeight carrying values_tiled")
    if not (0 <= start_row < stop_row <= linear_weight.out_features):
        raise ValueError(
            f"MXFP8 row slice [{start_row}, {stop_row}) out of bounds for out_features={linear_weight.out_features}"
        )
    slice_rows = stop_row - start_row
    if start_row % 128 != 0 or slice_rows % 128 != 0:
        raise ValueError(
            f"MXFP8 F8_128x4 zero-copy slicing requires 128-row alignment, got [{start_row}, {stop_row})"
        )
    values = _zero_offset_view(w.values[start_row:stop_row])
    scale_rows = (
        None
        if w.scale_rows is None
        else _zero_offset_view(w.scale_rows[0, start_row:stop_row, :].unsqueeze(0))
    )
    raw_phys = dense_scale_storage(w.scale_mma)
    start_tile = start_row // 128
    stop_tile = stop_row // 128
    slice_phys = _zero_offset_view(raw_phys[0, start_tile:stop_tile].unsqueeze(0))
    scale_mma = dense_scale_view_from_storage(slice_phys, slice_rows, linear_weight.padded_in_features)
    return MXFP8LinearWeight(
        weight=MXFP8Rows(values=values, scale_rows=scale_rows, scale_mma=scale_mma),
        in_features=linear_weight.in_features,
        padded_in_features=linear_weight.padded_in_features,
        out_features=slice_rows,
    )


def main_projection_partition(hidden_size: int, shard, *, block_size: int = 32):
    """Return this rank's output-row slice for ``mtp.0.main_proj``, or ``None`` if replicated.

    Sharding output rows along ``dim=0`` keeps each rank's full ``K`` reduction intact so a
    subsequent column ``AllGather`` reproduces the replicated BF16 output bit-for-bit (0 ULP)
    while reducing per-rank weight storage and bandwidth by ``world_size``. Sharding requires
    ``world_size > 1`` and 64-column-aligned rank slices matching ``create_all_gather_runtime``
    and checkpoint block-scale alignment.
    """
    alignment = max(64, block_size)
    if shard.world_size > 1 and hidden_size % (shard.world_size * alignment) == 0:
        return shard.partition(hidden_size, alignment=alignment)
    return None


def ep_expert_indices(
    total_experts: int,
    rank: int,
    world_size: int,
    layout: str = "interleaved",
) -> tuple[int, ...]:
    """Return the ordered global expert IDs owned by ``rank`` under EP sharding."""
    if world_size <= 1:
        return tuple(range(total_experts))
    if total_experts % world_size != 0:
        raise ValueError(
            f"EP sharding requires total_experts ({total_experts}) divisible by world_size ({world_size})"
        )
    if layout == "interleaved":
        return tuple(range(rank, total_experts, world_size))
    if layout == "contiguous":
        per_rank = total_experts // world_size
        start = rank * per_rank
        return tuple(range(start, start + per_rank))
    raise ValueError(f"unsupported EP expert layout {layout!r}; expected 'interleaved' or 'contiguous'")


def load_ep_shadow_profile(
    path: str | Path,
    *,
    num_layers: int,
    total_experts: int,
) -> tuple[dict[int, tuple[str, tuple[float | int, ...]]], str]:
    """Load and validate an ``--ep-shadow-profile`` JSON file for per-layer shadow selection.

    Supported top-level schemas:
    - ``{"counts": <list|dict>}``: per-layer length-``total_experts`` non-negative finite routing counts.
    - ``{"expert_ids": <list|dict>}``: per-layer ordered hot global expert ID lists in ``[0, total_experts)``.
    - ``{"layers": <list|dict>}`` or bare ``<list|dict>``: shorthand for ``counts``.

    Returns ``(per_layer_entries, raw_sha256_hex)`` keyed by integer layer index ``0..num_layers - 1``.
    """
    profile_path = Path(path).expanduser()
    raw_bytes = profile_path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid --ep-shadow-profile JSON at {profile_path}: {exc}") from exc

    mode = "counts"
    layer_source: object = payload
    if isinstance(payload, dict):
        schema_keys = [k for k in ("counts", "expert_ids", "layers") if k in payload]
        if len(schema_keys) > 1:
            raise ValueError(
                f"--ep-shadow-profile at {profile_path} must specify at most one of 'counts', 'expert_ids', or 'layers'"
            )
        if len(schema_keys) == 1:
            key = schema_keys[0]
            mode = "expert_ids" if key == "expert_ids" else "counts"
            layer_source = payload[key]

    if isinstance(layer_source, list):
        if len(layer_source) != num_layers:
            raise ValueError(
                f"--ep-shadow-profile layer list length ({len(layer_source)}) != num_layers ({num_layers})"
            )
        raw_layers = {idx: item for idx, item in enumerate(layer_source)}
    elif isinstance(layer_source, dict):
        raw_layers = {}
        for raw_key, item in layer_source.items():
            try:
                layer_idx = int(raw_key)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"--ep-shadow-profile contains non-integer layer key {raw_key!r}") from exc
            if layer_idx in raw_layers:
                raise ValueError(f"--ep-shadow-profile contains duplicate layer key {layer_idx}")
            raw_layers[layer_idx] = item
        expected = set(range(num_layers))
        if set(raw_layers) != expected:
            missing = sorted(expected - set(raw_layers))
            extra = sorted(set(raw_layers) - expected)
            raise ValueError(
                f"--ep-shadow-profile must cover layers 0..{num_layers - 1} exactly "
                f"(missing={missing[:8]}, extra={extra[:8]})"
            )
    else:
        raise ValueError(f"--ep-shadow-profile at {profile_path} must map layers via a list or JSON object")

    parsed: dict[int, tuple[str, tuple[float | int, ...]]] = {}
    for layer_idx in range(num_layers):
        entry = raw_layers[layer_idx]
        if not isinstance(entry, list):
            raise ValueError(f"--ep-shadow-profile layer {layer_idx} must be a list")
        if mode == "counts":
            if len(entry) != total_experts:
                raise ValueError(
                    f"--ep-shadow-profile layer {layer_idx} counts length ({len(entry)}) != total_experts ({total_experts})"
                )
            counts: list[float] = []
            for val in entry:
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
                    raise ValueError(
                        f"--ep-shadow-profile layer {layer_idx} count {val!r} must be a finite non-negative number"
                    )
                counts.append(float(val))
            parsed[layer_idx] = ("counts", tuple(counts))
        else:
            ids: list[int] = []
            seen: set[int] = set()
            for val in entry:
                if isinstance(val, bool) or not isinstance(val, int) or not 0 <= val < total_experts:
                    raise ValueError(
                        f"--ep-shadow-profile layer {layer_idx} expert ID {val!r} out of range [0, {total_experts})"
                    )
                if val in seen:
                    raise ValueError(
                        f"--ep-shadow-profile layer {layer_idx} contains duplicate expert ID {val}"
                    )
                seen.add(val)
                ids.append(val)
            parsed[layer_idx] = ("expert_ids", tuple(ids))
    return parsed, digest


def plan_layer_ep_shadow_experts(
    *,
    rank: int,
    world_size: int,
    total_experts: int,
    num_shadow_experts: int,
    expert_layout: str = "interleaved",
    gate_bias: torch.Tensor | Sequence[float] | None = None,
    profile_entry: tuple[str, Sequence[float | int]] | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Select per-layer shadow weight slots and ``int32[total_experts]`` redirect map for ``rank``.

    Returns ``(slot_global_experts, shadow_local_ids)``:
    - ``slot_global_experts`` always has length ``num_shadow_experts`` containing distinct
      strictly-remote global expert IDs so every rank and layer exports identical ``local + K``
      grouped MoE weight geometry.
    - ``shadow_local_ids`` has length ``total_experts`` with ``local_experts + slot_idx`` for
      active shadowed remote experts and ``-1`` for native or unshadowed experts.
    """
    from b12x.comm.pcie._ep_shadow import (
        build_shadow_expert_map,
        native_expert_owner_and_slot,
        select_hot_remote_experts,
    )

    if isinstance(num_shadow_experts, bool) or not isinstance(num_shadow_experts, int) or num_shadow_experts < 1:
        raise ValueError(f"num_shadow_experts must be a positive integer, got {num_shadow_experts!r}")
    if num_shadow_experts > MAX_EP_SHADOW_EXPERTS:
        raise ValueError(
            f"num_shadow_experts ({num_shadow_experts}) exceeds Ember EpShadowContract "
            f"maximum ({MAX_EP_SHADOW_EXPERTS})"
        )
    if world_size < 2 or total_experts % world_size != 0:
        raise ValueError(
            f"EP shadow planning requires world_size >= 2 dividing total_experts ({total_experts}), got {world_size}"
        )
    local_experts = total_experts // world_size
    max_remote = total_experts - local_experts
    if num_shadow_experts > max_remote:
        raise ValueError(
            f"num_shadow_experts ({num_shadow_experts}) exceeds remote experts per rank ({max_remote})"
        )

    bias_values: list[float] | None = None
    if gate_bias is not None:
        if isinstance(gate_bias, torch.Tensor):
            bias_values = [float(v) for v in gate_bias.detach().float().cpu().reshape(-1).tolist()]
        else:
            bias_values = [float(v) for v in gate_bias]
        if len(bias_values) != total_experts:
            raise ValueError(
                f"gate_bias length ({len(bias_values)}) != total_experts ({total_experts})"
            )
        if any(not math.isfinite(value) for value in bias_values):
            raise ValueError("gate_bias values must be finite")

    def _bias_scores() -> list[float]:
        if bias_values is None:
            return [1.0] * total_experts
        # DeepSeek auxiliary-loss-free load balancing decreases gate.bias for overloaded hot experts;
        # inverting around max(bias) turns the most negative biases into the highest positive scores.
        max_bias = max(bias_values)
        return [(max_bias - b) + 1.0 for b in bias_values]

    if profile_entry is not None:
        if not isinstance(profile_entry, (tuple, list)) or len(profile_entry) != 2:
            raise ValueError("EP shadow profile entry must be a (mode, values) pair")
        mode, values = profile_entry
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise ValueError(f"EP shadow profile ({mode}) values must be a sequence")
        if mode == "counts":
            if len(values) != total_experts:
                raise ValueError(
                    f"EP shadow profile counts length ({len(values)}) != total_experts ({total_experts})"
                )
            for value in values:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(
                        f"EP shadow profile count {value!r} must be a finite non-negative number"
                    )
        elif mode == "expert_ids":
            seen_ids: set[int] = set()
            for value in values:
                if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < total_experts:
                    raise ValueError(
                        f"EP shadow profile expert ID {value!r} out of range [0, {total_experts})"
                    )
                if value in seen_ids:
                    raise ValueError(f"EP shadow profile contains duplicate expert ID {value}")
                seen_ids.add(value)

    if profile_entry is None:
        active_remote = select_hot_remote_experts(
            _bias_scores(),
            rank=rank,
            world_size=world_size,
            local_experts=local_experts,
            num_shadow_slots=num_shadow_experts,
            expert_layout=expert_layout,
            min_count=1.0,
        )
    else:
        mode, values = profile_entry
        if mode == "counts":
            active_remote = select_hot_remote_experts(
                values,
                rank=rank,
                world_size=world_size,
                local_experts=local_experts,
                num_shadow_slots=num_shadow_experts,
                expert_layout=expert_layout,
                min_count=math.nextafter(0.0, math.inf),
            )
        elif mode == "expert_ids":
            chosen: list[int] = []
            seen: set[int] = set()
            for raw_id in values:
                ge = int(raw_id)
                owner, _ = native_expert_owner_and_slot(
                    ge,
                    world_size=world_size,
                    local_experts=local_experts,
                    expert_layout=expert_layout,
                )
                if owner == rank or ge in seen:
                    continue
                seen.add(ge)
                chosen.append(ge)
                if len(chosen) == num_shadow_experts:
                    break
            active_remote = tuple(chosen)
        else:
            raise ValueError(f"unsupported EP shadow profile mode {mode!r}")
        if not active_remote:
            raise ValueError(
                f"--ep-shadow-profile ({mode}) selected zero active remote experts for rank {rank}"
            )

    plan = build_shadow_expert_map(
        active_remote,
        rank=rank,
        world_size=world_size,
        local_experts=local_experts,
        expert_layout=expert_layout,
    )
    slot_experts = list(plan.slot_to_global_expert)
    if len(slot_experts) < num_shadow_experts:
        # Sparse profiles may activate fewer than K remote experts; pad weight slots with
        # deterministic distinct remote experts while keeping their shadow_local_ids entries at -1.
        used = set(slot_experts)
        fallback_order = select_hot_remote_experts(
            _bias_scores(),
            rank=rank,
            world_size=world_size,
            local_experts=local_experts,
            num_shadow_slots=max_remote,
            expert_layout=expert_layout,
            min_count=1.0,
        )
        for ge in fallback_order:
            if ge not in used:
                slot_experts.append(ge)
                used.add(ge)
                if len(slot_experts) == num_shadow_experts:
                    break
    return tuple(slot_experts), plan.shadow_local_ids


@weight_container(('layers', 'main_projection', 'context_kv', 'main_norm', 'norm', 'markov_embedding', 'markov_head', 'confidence_head', 'draft_head'))
@dataclass(frozen=True)
class DSparkWeights:
    layers: tuple[LayerWeights, ...]
    main_projection: object
    context_kv: object
    main_norm: torch.Tensor
    norm: torch.Tensor
    markov_embedding: torch.Tensor
    markov_head: object
    confidence_head: torch.Tensor | None = None
    draft_head: object | None = None

    @classmethod
    def load(cls, loader, *, confidence=False, vocabulary_parallel_sampling=False, markov_head_quantization=None):
        config = loader.config.draft
        last = f"mtp.{config.layers - 1}"
        markov_name = last + ".markov_head.head.weight"
        temporary = markov_head_quantization in ("nvfp4", "fp8")
        main_rows = (
            None
            if getattr(loader, "dp_ep", False)
            else main_projection_partition(
                loader.config.text["hidden_size"], loader.shard, block_size=loader.block_size
            )
        )
        return cls(tuple(loader.load_layer(i, draft=True) for i in range(config.layers)),
            loader.load_linear("mtp.0.main_proj", rows=main_rows),
            # Keep context_kv ([1536, 5120], ~8.1 MB weight read) replicated: TP4 would save
            # ~6.1 MB/rank (~3.7 us at 1.65 TB/s), less than a second AllGather (~4.5 us).
            loader.load_linear_group(tuple(f"mtp.{i}.attn.wkv" for i in range(config.layers))),
            loader.load_tensor("mtp.0.main_norm.weight"),
            loader.load_tensor(last + ".norm.weight"), loader.load_tensor(last + ".markov_head.embed.weight"),
            loader.load_padded_tensor(markov_name, rows=loader.shard.padded_partition(129280, alignment=64),
                                      temporary=temporary) if vocabulary_parallel_sampling
            else loader.load_tensor(markov_name, temporary=temporary),
            loader.load_tensor(last + ".confidence_head.proj.weight") if confidence else None)


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: torch.Tensor
    layers: tuple[LayerWeights, ...]
    draft: DSparkWeights | None
    allocated_bytes: int
    vision: dict | None = None
    replicated_attention: dict | None = None
    steering: SteeringSidecar | None = None
    narrow: NarrowWeights | None = None
    ep_shadow_csf_w13_record_capacity: tuple[int, ...] | None = None
    ep_shadow_csf_w2_record_capacity: tuple[int, ...] | None = None
    ep_shadow_csf_quantization: str | None = None

    def for_narrow(self, *, vocabulary_parallel_sampling: bool = True) -> "ModelWeights":
        """Build a narrow TP-Attention + EP-local-MoE weight view sharing wide EP experts zero-copy."""
        if self.narrow is None:
            raise ValueError("ModelWeights was loaded without narrow TP repacks")
        shard = self.shard
        first, last = shard.padded_partition(8)
        tp_heads = (first * 8 * 512, last * 8 * 512)
        tp_sink = (first * 8, last * 8)

        def _narrow_layer(wide_layer: LayerWeights, repack: NarrowLayerRepacks) -> LayerWeights:
            attn = dict(wide_layer.attention)
            attn["q_b"] = (
                repack.q_b
                if repack.q_b is not None
                else slice_mxfp8_linear_rows(wide_layer.attention["q_b"], tp_heads[0], tp_heads[1])
            )
            attn["output"] = (
                repack.output if repack.output is not None
                else _narrow_wo_output(attn["output"], repack.wo_b, first, last)
            )
            attn["sink"] = _zero_offset_view(wide_layer.attention["sink"][tp_sink[0]:tp_sink[1]])
            experts = replace(wide_layer.experts, shared=repack.shared, shadow_local_expert_id=None)
            engram = None
            if wide_layer.engram is not None:
                engram = {
                    "projection": repack.engram_projection,
                    "projection_full_local": wide_layer.engram["projection"],
                    "weight": wide_layer.engram["weight"],
                }
            return LayerWeights(attn, experts, wide_layer.residual, engram)

        r0, r1 = shard.padded_partition(129280, alignment=64)
        narrow_head = (
            self.narrow.head if self.narrow.head is not None else _zero_offset_view(self.head[r0:r1])
        )
        narrow_layers = tuple(
            _narrow_layer(wide_layer, repack)
            for wide_layer, repack in zip(self.layers, self.narrow.layers, strict=True)
        )
        narrow_draft = None
        if self.draft is not None:
            if self.narrow.draft is None:
                raise ValueError("ModelWeights.narrow is missing draft repacks")
            d_repack = self.narrow.draft
            narrow_draft_layers = tuple(
                _narrow_layer(wide_layer, repack)
                for wide_layer, repack in zip(self.draft.layers, d_repack.layers, strict=True)
            )
            # Dual-mode Wide already holds full [5120, 5120] draft.main_projection on every rank.
            # Reusing it directly in Narrow keeps PreparedContext unsharded (gather=None), reclaiming
            # narrow_collectives.context (-41.5 MiB/GPU persistent IPC VRAM), -493 cold comm.pcie P5
            # candidates, and -647 us Narrow packed prefill at 0 B extra weight VRAM.
            narrow_main_proj = self.draft.main_projection
            if not vocabulary_parallel_sampling:
                narrow_markov = self.draft.markov_head
            elif d_repack.markov_head is not None:
                narrow_markov = d_repack.markov_head
            elif isinstance(self.draft.markov_head, RowScaledFP8MarkovWeight):
                narrow_markov = RowScaledFP8MarkovWeight(
                    _zero_offset_view(self.draft.markov_head.values[r0:r1]),
                    _zero_offset_view(self.draft.markov_head.scale[r0:r1]),
                )
            else:
                narrow_markov = _zero_offset_view(self.draft.markov_head[r0:r1])
            if self.draft.draft_head is None:
                narrow_draft_head = None
            elif self.draft.draft_head is self.head:
                narrow_draft_head = narrow_head
            else:
                narrow_draft_head = d_repack.draft_head
            narrow_draft = DSparkWeights(
                layers=narrow_draft_layers,
                main_projection=narrow_main_proj,
                context_kv=self.draft.context_kv,
                main_norm=self.draft.main_norm,
                norm=self.draft.norm,
                markov_embedding=self.draft.markov_embedding,
                markov_head=narrow_markov,
                confidence_head=self.draft.confidence_head,
                draft_head=narrow_draft_head,
            )
        return ModelWeights(
            config=self.config,
            shard=shard,
            embedding=self.embedding,
            norm=self.norm,
            head=narrow_head,
            layers=narrow_layers,
            draft=narrow_draft,
            allocated_bytes=self.allocated_bytes,
            vision=self.vision,
            replicated_attention=None,
            steering=self.steering,
            narrow=None,
        )

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None, dspark=False, confidence=False,
             expert_scale_compression=None, draft_head_quantization=None, markov_head_quantization=None,
             vocabulary_parallel_sampling=False, engram_full_projection=None,
             row_shard_attention=False, tiered_packer=None, share_expert_slabs=False,
             steering_sidecar=None, lcm_shards=None, trellismx_source=_UNSET,
             dp_ep: bool = False, ep_expert_layout: str = "interleaved",
             ep_shadow_experts: int = 0, ep_shadow_profile: str | None = None,
             layer_shadow_experts: tuple[int, ...] | None = None,
             dp_ep_narrow: bool = False, narrow_vocabulary_parallel_sampling: bool = False,
             language_model_only: bool = False, group=None):
        config = ModelConfig.load(manifest.metadata_path)
        if row_shard_attention and shard.world_size > 1:
            config.require_planned_attention_schedule()
        before = allocated_tensor_bytes(device)
        with DeepSeekWeightLoader(manifest, device, shard=shard, progress=progress, dspark=dspark,
                                 expert_scale_compression=expert_scale_compression,
                                 engram_full_projection=engram_full_projection,
                                 tiered_packer=tiered_packer,
                                 share_expert_slabs=share_expert_slabs,
                                 lcm_shards=lcm_shards,
                                 trellismx_source=trellismx_source,
                                 dp_ep=dp_ep, ep_expert_layout=ep_expert_layout,
                                 ep_shadow_experts=ep_shadow_experts,
                                 ep_shadow_profile=ep_shadow_profile,
                                 layer_shadow_experts=layer_shadow_experts,
                                 dp_ep_narrow=dp_ep_narrow,
                                 language_model_only=language_model_only,
                                 group=group) as loader:
            embedding, norm = loader.load_tensors(("embed.weight", "norm.weight"))
            head = (
                loader.load_tensor("head.weight")
                if (dp_ep and shard.world_size > 1)
                else loader.load_padded_tensor("head.weight", rows=shard.padded_partition(129280, alignment=64))
            )
            narrow_enabled = bool(getattr(loader, "dp_ep_narrow", False))
            layers_list = []
            narrow_layers_list = []
            for i in range(config.layers):
                wide_layer = loader.load_layer(i)
                layers_list.append(wide_layer)
                if narrow_enabled:
                    narrow_layers_list.append(loader.load_narrow_layer_repacks(i, wide_layer))
            layers = tuple(layers_list)
            draft = DSparkWeights.load(loader, confidence=confidence,
                vocabulary_parallel_sampling=vocabulary_parallel_sampling,
                markov_head_quantization=markov_head_quantization) if dspark else None
            if draft is not None:
                if draft_head_quantization == "nvfp4":
                    draft = replace(draft, draft_head=nvfp4_draft_head(head))
                elif draft_head_quantization == "mxfp8":
                    draft = replace(
                        draft,
                        draft_head=mxfp8_draft_head(head, retain_scale_rows=loader.retain_scale_rows),
                    )
                if markov_head_quantization == "nvfp4":
                    draft = replace(draft, markov_head=nvfp4_draft_head(draft.markov_head))
                elif markov_head_quantization == "fp8":
                    draft = replace(draft, markov_head=fp8_markov_head(draft.markov_head))
            narrow = None
            if narrow_enabled:
                r0, r1 = shard.padded_partition(129280, alignment=64)
                padded_vocab = (r1 - r0) * shard.world_size > 129280
                head_slice_bf16 = None
                if padded_vocab or (draft is not None and draft_head_quantization is not None):
                    if padded_vocab:
                        head_slice_bf16 = torch.zeros(
                            (r1 - r0, head.shape[1]), dtype=head.dtype, device=device
                        )
                        valid_rows = max(0, min(r1, 129280) - r0)
                        if valid_rows:
                            head_slice_bf16[:valid_rows].copy_(head[r0:r0 + valid_rows])
                    else:
                        head_slice_bf16 = head[r0:r1].contiguous()
                narrow_head = persistent_copy(head_slice_bf16) if padded_vocab else None
                narrow_draft = None
                if draft is not None:
                    narrow_draft_layers = tuple(
                        loader.load_narrow_layer_repacks(i, draft.layers[i], draft=True)
                        for i in range(config.draft.layers)
                    )
                    # Narrow reuses Wide's already-resident full draft.main_projection directly.
                    narrow_main_proj = None
                    narrow_draft_head = None
                    if draft_head_quantization == "nvfp4":
                        narrow_draft_head = nvfp4_draft_head(head_slice_bf16)
                    elif draft_head_quantization == "mxfp8":
                        narrow_draft_head = mxfp8_draft_head(
                            head_slice_bf16, retain_scale_rows=loader.retain_scale_rows
                        )
                    narrow_markov_head = None
                    if (
                        padded_vocab
                        and narrow_vocabulary_parallel_sampling
                        and markov_head_quantization != "nvfp4"
                    ):
                        last = f"mtp.{config.draft.layers - 1}"
                        markov_name = last + ".markov_head.head.weight"
                        markov_temporary = markov_head_quantization == "fp8"
                        markov_slice = loader.load_padded_tensor(
                            markov_name, rows=(r0, r1), temporary=markov_temporary
                        )
                        if markov_head_quantization == "fp8":
                            narrow_markov_head = fp8_markov_head(markov_slice)
                        else:
                            narrow_markov_head = markov_slice
                    narrow_draft = NarrowDraftRepacks(
                        layers=narrow_draft_layers,
                        main_projection=narrow_main_proj,
                        markov_head=narrow_markov_head,
                        draft_head=narrow_draft_head,
                    )
                del head_slice_bf16
                narrow = NarrowWeights(
                    layers=tuple(narrow_layers_list),
                    draft=narrow_draft,
                    head=narrow_head,
                )
            vision = ({name: loader.load_tensor(name) for name in loader._sources
                       if name.startswith(("vision.", "aligner.", "image_"))}
                      if config.vision is not None and not language_model_only else None)
            replicated_attention = (
                {i: loader.load_replicated_attention(i)
                 for i in row_shard_attention_encoder_layers(config)}
                if row_shard_attention and shard.world_size > 1 else None
            )
            csf_w13_caps = csf_w2_caps = csf_quantization = None
            if loader._ep_shadow_csf_record_capacities:
                csf_w13_caps = tuple(
                    loader._ep_shadow_csf_record_capacities.get(i, (0, 0))[0]
                    for i in range(config.layers)
                )
                csf_w2_caps = tuple(
                    loader._ep_shadow_csf_record_capacities.get(i, (0, 0))[1]
                    for i in range(config.layers)
                )
                csf_quantization = loader._ep_shadow_csf_quantization
        steering = (
            None
            if steering_sidecar is None
            else SteeringSidecar.load(
                steering_sidecar,
                device,
                hidden_size=int(config.text["hidden_size"]),
                layer_count=len(layers),
            )
        )
        result = cls(config, shard, embedding, norm, head, layers, draft,
                     allocated_tensor_bytes(device) - before, vision, replicated_attention, steering, narrow,
                     ep_shadow_csf_w13_record_capacity=csf_w13_caps,
                     ep_shadow_csf_w2_record_capacity=csf_w2_caps,
                     ep_shadow_csf_quantization=csf_quantization)
        if not dp_ep:
            annotate_deepseek41_weights(
                result, lcm_shards=lcm_shards, vocabulary_parallel_sampling=vocabulary_parallel_sampling,
            )
        return result


class DeepSeekWeightLoader(BlockFP8WeightLoader):
    # SM120a blockscaled/WO runtime kernels read only scale_mma, never scale_rows;
    # omitting scale_rows reclaims ~248 MiB/rank of persistent weight VRAM and .pkg bytes.
    retain_scale_rows: bool = False

    def __init__(self, manifest, device, *, shard, progress=None, prefixes=None, dspark=False,
                 expert_scale_compression=None, engram_full_projection=None, tiered_packer=None,
                 share_expert_slabs=False, lcm_shards=None, trellismx_source=_UNSET,
                 dp_ep: bool = False, ep_expert_layout: str = "interleaved",
                 ep_shadow_experts: int = 0, ep_shadow_profile: str | None = None,
                 layer_shadow_experts: tuple[int, ...] | None = None,
                 dp_ep_narrow: bool = False, language_model_only: bool = False, group=None):
        if expert_scale_compression not in (None, "csf"):
            raise ValueError("DeepSeek V4.1 expert scale compression must be None or 'csf'")
        if ep_expert_layout not in ("interleaved", "contiguous"):
            raise ValueError("DeepSeek V4.1 EP expert layout must be 'interleaved' or 'contiguous'")
        if isinstance(ep_shadow_experts, bool) or not isinstance(ep_shadow_experts, int) or ep_shadow_experts < 0:
            raise ValueError(f"ep_shadow_experts must be a non-negative integer, got {ep_shadow_experts!r}")
        if ep_shadow_experts > MAX_EP_SHADOW_EXPERTS:
            raise ValueError(
                f"ep_shadow_experts ({ep_shadow_experts}) exceeds Ember EpShadowContract "
                f"maximum ({MAX_EP_SHADOW_EXPERTS})"
            )
        if ep_shadow_experts > 0 and (not dp_ep or shard.world_size < 2):
            raise ValueError("ep_shadow_experts > 0 requires dp_ep=True with world_size >= 2")
        if ep_shadow_profile is not None and ep_shadow_experts <= 0:
            raise ValueError("ep_shadow_profile requires ep_shadow_experts > 0")
        if layer_shadow_experts is not None and ep_shadow_experts <= 0:
            raise ValueError("layer_shadow_experts requires ep_shadow_experts > 0")
        self.dspark = dspark
        self.language_model_only = bool(language_model_only)
        self.expert_scale_compression = expert_scale_compression
        if trellismx_source is _UNSET:
            from .trellismx import resolve_trellismx_source

            self.trellismx_source = resolve_trellismx_source(manifest.snapshot, world_size=shard.world_size)
        else:
            self.trellismx_source = trellismx_source
        self.tiered_packer = tiered_packer
        self.share_expert_slabs = bool(share_expert_slabs)
        self.lcm_shards = lcm_shards
        self.dp_ep = bool(dp_ep)
        if self.dp_ep and self.lcm_shards is not None:
            raise ValueError("lcm_shards cannot accompany dp_ep")
        if self.dp_ep and self.trellismx_source is not None:
            raise ValueError("TrellisMX sidecars cannot accompany dp_ep")
        if ep_shadow_experts > 0 and self.tiered_packer is not None:
            raise ValueError("ep_shadow_experts requires resident MXFP4 experts without tiered offloading")
        self.dp_ep_narrow = bool(dp_ep_narrow and self.dp_ep and shard.world_size > 1)
        self.ep_expert_layout = ep_expert_layout
        self.ep_shadow_experts = ep_shadow_experts
        self.ep_shadow_profile_path = ep_shadow_profile
        self.engram_full_projection = (
            shard.world_size > 1 if engram_full_projection is None
            else bool(engram_full_projection) and shard.world_size > 1
        ) and not self.dp_ep
        super().__init__(manifest, device, progress=progress, prefixes=prefixes)
        self.config = ModelConfig.load(manifest.metadata_path)
        self.shard = shard
        self._group = group
        self._expert_scale_scratch = {}
        self._ep_shadow_profile: dict[int, tuple[str, tuple[float | int, ...]]] | None = None
        self._ep_shadow_layer_budgets: tuple[int, ...] | None = None
        self._ep_shadow_csf_record_capacities: dict[int, tuple[int, int]] = {}
        self._ep_shadow_csf_quantization: str | None = None
        if self.ep_shadow_experts > 0:
            total_experts = int(self.config.text["n_routed_experts"])
            max_remote = total_experts - (total_experts // shard.world_size)
            if self.ep_shadow_experts > max_remote:
                raise ValueError(
                    f"ep_shadow_experts ({self.ep_shadow_experts}) exceeds remote experts per rank ({max_remote})"
                )
            if self.ep_shadow_profile_path is not None:
                self._ep_shadow_profile, _ = load_ep_shadow_profile(
                    self.ep_shadow_profile_path,
                    num_layers=self.config.layers,
                    total_experts=total_experts,
                )
                profile_budgets = read_ep_shadow_layer_budgets(
                    self.ep_shadow_profile_path,
                    num_layers=self.config.layers,
                    max_shadow_experts=self.ep_shadow_experts,
                )
                layer_shadow_experts = reconcile_ep_shadow_layer_budgets(
                    layer_shadow_experts,
                    profile_budgets,
                )
            if layer_shadow_experts is not None:
                if isinstance(layer_shadow_experts, (str, bytes)):
                    raise ValueError("layer_shadow_experts must be a sequence of non-negative integers")
                budgets = tuple(layer_shadow_experts)
                if len(budgets) != self.config.layers:
                    raise ValueError(
                        f"layer_shadow_experts length ({len(budgets)}) != num_layers ({self.config.layers})"
                    )
                for layer_idx, budget in enumerate(budgets):
                    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
                        raise ValueError(
                            f"layer_shadow_experts[{layer_idx}] must be a non-negative integer, "
                            f"got {budget!r}"
                        )
                    if budget > max_remote:
                        raise ValueError(
                            f"layer_shadow_experts layer {layer_idx} budget ({budget}) "
                            f"exceeds remote experts per rank ({max_remote}) at world size {shard.world_size}"
                        )
                    if budget > MAX_ELASTIC_EP_SHADOW_EXPERTS:
                        raise ValueError(
                            f"layer_shadow_experts layer {layer_idx} budget ({budget}) "
                            f"exceeds elastic limit ({MAX_ELASTIC_EP_SHADOW_EXPERTS})"
                        )
                    if budget > self.ep_shadow_experts:
                        raise ValueError(
                            f"layer_shadow_experts layer {layer_idx} budget ({budget}) "
                            f"exceeds ep_shadow_experts ({self.ep_shadow_experts})"
                        )
                if not any(budgets):
                    raise ValueError("layer_shadow_experts must enable at least one shadow slot")
                self._ep_shadow_layer_budgets = budgets

    def load_experts(self, prefixes, interval, *, scale_compression=..., layer=None, draft=False):
        text = self.config.text
        if not draft and self.trellismx_source is not None:
            if layer is None:
                raise ValueError("load_experts requires layer index when loading TrellisMX sidecars")
            from .trellismx import load_ds41_trellis_experts

            return load_ds41_trellis_experts(
                self.trellismx_source,
                layer=layer,
                rank=self.shard.rank,
                world_size=self.shard.world_size,
                hidden_size=text["hidden_size"],
                global_intermediate_size=text["moe_intermediate_size"],
                num_experts=text["n_routed_experts"],
                top_k=text["num_experts_per_tok"],
                swiglu_limit=text["swiglu_limit"],
                device=self.device,
            )
        compression = self.expert_scale_compression if scale_compression is ... else scale_compression
        return self.load_mxfp4_experts(prefixes, hidden_size=text["hidden_size"],
            intermediate_size=text["moe_intermediate_size"], intermediate_range=interval,
            swiglu_limit=text["swiglu_limit"], scale_name="scale", projection_names=("w3", "w1", "w2"),
            scale_compression=compression, scale_scratch=self._expert_scale_scratch)

    def _ep_shadow_csf_exception_counts(self, *, layer, total_experts, projections, scale_name):
        tensors = getattr(self.manifest, "tensors", None)
        if not isinstance(tensors, Mapping):
            raise ValueError(
                "EP shadow CSF scale sub-arena padding requires checkpoint tensor metadata"
            )
        counts = {}
        for projection in projections:
            projection_counts = []
            for expert in range(total_experts):
                base = f"layers.{layer}.ffn.experts.{expert}.{projection}.{scale_name}"
                candidates = []
                for suffix in (".mxfp4_csf_exceptions", ".csf32_exceptions"):
                    metadata = tensors.get(base + suffix)
                    if metadata is not None:
                        candidates.append((suffix, metadata))
                if not candidates:
                    raise ValueError(
                        f"EP shadow CSF padding requires a CSF exception tensor for {base}"
                    )
                if len(candidates) > 1:
                    raise ValueError(
                        f"EP shadow CSF padding found ambiguous CSF exception tensors for {base}"
                    )
                suffix, metadata = candidates[0]
                projection_counts.append(
                    compact_csf_exception_record_count(metadata, suffix=suffix)
                )
            counts[projection] = tuple(projection_counts)
        return counts

    def _has_precompressed_csf_exception_tensors(self, *, layer, projections, scale_name) -> bool:
        tensors = getattr(self.manifest, "tensors", None)
        if not isinstance(tensors, Mapping):
            return False
        base = f"layers.{layer}.ffn.experts.0.{projections[0]}.{scale_name}"
        return any(
            (base + suffix) in tensors
            for suffix in (".mxfp4_csf_exceptions", ".csf32_exceptions")
        )

    def _pad_ep_shadow_csf_experts(self, experts, *, layer, total_experts, projection_names, scale_name):
        """Repack compact CSF shadow scale payloads into fixed-stride per-slot sub-arenas."""
        impl = getattr(experts, "_impl", experts)
        decoder = getattr(impl, "nvfp4_csf", None)
        if decoder is None:
            return experts
        first, second = getattr(decoder, "first", None), getattr(decoder, "second", None)
        if first is None or second is None:
            raise ValueError("compact CSF decoder is missing an expert projection plane")
        first_payload = getattr(first, "scales", None)
        second_payload = getattr(second, "scales", None)
        if first_payload is None or second_payload is None:
            raise ValueError("compact CSF decoder planes are missing their scale payloads")
        if self._has_precompressed_csf_exception_tensors(
            layer=layer,
            projections=projection_names,
            scale_name=scale_name,
        ):
            counts = self._ep_shadow_csf_exception_counts(
                layer=layer,
                total_experts=total_experts,
                projections=projection_names,
                scale_name=scale_name,
            )
            gate, up, down = projection_names
            cap_w13 = align_csf_record_capacity(
                compact_csf_segment_record_capacity(
                    counts,
                    sections=first_payload.sections,
                    projections=(gate, up),
                )
            )
            cap_w2 = align_csf_record_capacity(
                compact_csf_segment_record_capacity(
                    counts,
                    sections=second_payload.sections,
                    projections=(down,),
                )
            )
        else:
            local_w13 = compact_csf_payload_max_exceptions(
                first_payload.storage,
                rows=first_payload.rows,
                columns=first_payload.columns,
                quantization=first_payload.quantization,
                storage_experts=first_payload.num_experts,
                sections=first_payload.sections,
            )
            local_w2 = compact_csf_payload_max_exceptions(
                second_payload.storage,
                rows=second_payload.rows,
                columns=second_payload.columns,
                quantization=second_payload.quantization,
                storage_experts=second_payload.num_experts,
                sections=second_payload.sections,
            )
            if self._group is not None:
                gathered = [None] * self.shard.world_size
                torch.distributed.all_gather_object(
                    gathered, (local_w13, local_w2), group=self._group
                )
                global_w13 = max(int(pair[0]) for pair in gathered)
                global_w2 = max(int(pair[1]) for pair in gathered)
            elif self.shard.world_size > 1:
                raise ValueError(
                    "EP shadow CSF scale sub-arena padding on online-compressed native checkpoints "
                    "requires a distributed process group to synchronize global record capacities"
                )
            else:
                global_w13, global_w2 = local_w13, local_w2
            cap_w13 = align_csf_record_capacity(global_w13)
            cap_w2 = align_csf_record_capacity(global_w2)

        def repacked(plane, payload, capacity):
            if getattr(payload, "group_record_bytes", None) != 3:
                raise ValueError(
                    "EP shadow CSF scale sub-arena padding requires three-byte compact group records"
                )
            layout = CompactCsfSubArenaLayout(
                rows=payload.rows,
                columns=payload.columns,
                quantization=payload.quantization,
                storage_experts=payload.num_experts,
                sections=payload.sections,
                record_capacity=capacity,
            )
            storage = repack_compact_csf_payload(
                payload.storage,
                rows=layout.rows,
                columns=layout.columns,
                quantization=layout.quantization,
                storage_experts=layout.storage_experts,
                sections=layout.sections,
                record_capacity=layout.record_capacity,
                allocate=persistent_empty,
            )
            record_numeric_tensor(storage)
            payload_updates = {"storage": storage}
            if hasattr(payload, "slot_record_capacity"):
                payload_updates["slot_record_capacity"] = layout.record_capacity
            return replace(plane, scales=replace(payload, **payload_updates))

        new_decoder = replace(
            decoder,
            first=repacked(first, first_payload, cap_w13),
            second=repacked(second, second_payload, cap_w2),
        )
        self._ep_shadow_csf_record_capacities[int(layer)] = (cap_w13, cap_w2)
        self._ep_shadow_csf_quantization = str(first_payload.quantization)
        if getattr(experts, "_impl", None) is not None:
            return replace(experts, _impl=replace(impl, nvfp4_csf=new_decoder))
        return replace(experts, nvfp4_csf=new_decoder)

    def load_logical_experts(self, prefixes, interval):
        """Load raw packed logical MXFP4 expert slices ``(w3_u8, w1_u8, w2_u8)`` for canonical atom packing."""
        text = self.config.text
        return self.load_mxfp4_logical_experts(
            prefixes,
            hidden_size=text["hidden_size"],
            intermediate_size=text["moe_intermediate_size"],
            intermediate_range=interval,
            projection_names=("w3", "w1", "w2"),
        )

    def _selected_names(self):
        return {name for name in super()._selected_names()
                if (name.startswith("layers.") or (self.dspark and name.startswith("mtp."))
                    or (not self.language_model_only and name.startswith(("vision.", "aligner.", "image_")))
                    or name in ("embed.weight", "norm.weight", "head.weight"))
                and ".engram.embed." not in name
                and not (self.language_model_only and name.endswith(".gate.bias_vl"))
                and not (self.trellismx_source is not None
                         and name.startswith("layers.") and ".ffn.experts." in name)}

    def load_replicated_attention(self, layer):
        text = self.config.text
        attn = f"layers.{layer}.attn"
        all_heads = (0, text["num_attention_heads"] * text["head_dim"])
        all_groups = (0, text["o_groups"] * text["o_lora_rank"])
        all_sink = (0, text["num_attention_heads"])
        return {
            "q_b_full": self.load_linear_group((attn + ".wq_b",), row_ranges=(all_heads,), pad=True),
            "output_full": self.load_attention_output(attn, all_groups, pad=True),
            "sink_full": self.load_padded_tensor(attn + ".attn_sink", rows=all_sink),
        }

    def load_layer(self, layer, *, draft=False):
        prefix = f"mtp.{layer}" if draft else f"layers.{layer}"
        text, shard = self.config.text, self.shard
        use_dp_ep = self.dp_ep and shard.world_size > 1
        attn = prefix + ".attn"
        first, last = (0, 8) if use_dp_ep else shard.padded_partition(8)
        heads = first * 8 * 512, last * 8 * 512
        groups = first * 1024, last * 1024
        result = {
            "qkv_a": self.load_linear_group((attn + ".wq_a", attn + ".wkv")),
            "q_b": self.load_linear_group((attn + ".wq_b",), row_ranges=(heads,), pad=True),
            "output": self.load_attention_output(attn, groups, pad=True),
            "q_norm": self.load_tensor(attn + ".q_norm.weight"),
            "kv_norm": self.load_tensor(attn + ".kv_norm.weight"),
            "sink": self.load_padded_tensor(attn + ".attn_sink", rows=(first * 8, last * 8)),
        }
        if not draft and layer in text["kv_source_layer_ids"]:
            ratio = text["compress_ratios"][layer]
            values_name = attn + ".compressor.wkv.weight"
            gates_name = attn + ".compressor.wgate.weight"
            if ratio == 2:
                self._require_open()
                src_v, src_g = self._sources[values_name], self._sources[gates_name]
                if (
                    src_v.ndim == 2
                    and src_g.ndim == 2
                    and src_v.dtype == src_g.dtype
                    and src_v.shape[1] == src_g.shape[1]
                ):
                    v_rows, cols = int(src_v.shape[0]), int(src_v.shape[1])
                    g_rows = int(src_g.shape[0])
                    vg = persistent_empty((v_rows + g_rows, cols), dtype=src_v.dtype, device=self.device)
                    v_view = vg[:v_rows]
                    g_view = vg[v_rows:]
                    self._copy(v_view, src_v)
                    self._copy(g_view, src_g)
                    self._session.flush()
                    from ignition.preparation import provenance

                    packing = str(vg.dtype).removeprefix("torch.")
                    provenance.record(
                        v_view,
                        tensor_name=values_name,
                        ranges=provenance.ranges_of(None, src_v.shape),
                        packing=packing,
                    )
                    provenance.record(
                        g_view,
                        tensor_name=gates_name,
                        ranges=provenance.ranges_of(None, src_g.shape),
                        packing=packing,
                    )
                    result["compressor"] = {
                        "values": v_view,
                        "gates": g_view,
                        "norm": self.load_tensor(attn + ".compressor.norm.weight", dtype=torch.float32),
                    }
                else:
                    result["compressor"] = {
                        "values": self.load_tensor(values_name),
                        "gates": self.load_tensor(gates_name),
                        "norm": self.load_tensor(attn + ".compressor.norm.weight", dtype=torch.float32),
                    }
            else:
                result["compressor"] = {
                    "values": self.load_tensor(values_name),
                    "norm": self.load_tensor(attn + ".compressor.norm.weight", dtype=torch.float32),
                }
            result["index_k"] = self.load_tensor(attn + ".indexer.wk.weight")
            result["index_norm"] = self.load_tensor(attn + ".indexer.k_norm.weight")
        if not draft and layer in text["index_source_layer_ids"]:
            # Replicated index heads avoid a context-sized TP score reduction.
            result["index_q"] = self.load_linear(attn + ".indexer.wq_b")
            result["index_weights"] = self.load_tensor(attn + ".indexer.weights_proj.weight")
        ffn = prefix + ".ffn"
        total_experts = self.config.draft.experts if draft else text["n_routed_experts"]
        gate_bias = self.load_tensor(ffn + ".gate.bias")
        shadow_local_expert_id = None
        if use_dp_ep:
            interval = (0, text["moe_intermediate_size"])
            owned_experts = ep_expert_indices(
                total_experts, shard.rank, shard.world_size, self.ep_expert_layout
            )
            load_indices = owned_experts
            if not draft and self.ep_shadow_experts > 0:
                layer_shadow_budget = (
                    self.ep_shadow_experts
                    if self._ep_shadow_layer_budgets is None
                    else self._ep_shadow_layer_budgets[layer]
                )
            else:
                layer_shadow_budget = 0
            if not draft and layer_shadow_budget > 0:
                profile_entry = (
                    None if self._ep_shadow_profile is None else self._ep_shadow_profile[layer]
                )
                shadow_slots, shadow_local_ids = plan_layer_ep_shadow_experts(
                    rank=shard.rank,
                    world_size=shard.world_size,
                    total_experts=total_experts,
                    num_shadow_experts=layer_shadow_budget,
                    expert_layout=self.ep_expert_layout,
                    gate_bias=gate_bias,
                    profile_entry=profile_entry,
                )
                load_indices = (*owned_experts, *shadow_slots)
                shadow_local_expert_id = persistent_copy(
                    torch.tensor(shadow_local_ids, dtype=torch.int32, device=self.device)
                )
                record_numeric_tensor(shadow_local_expert_id)
            experts = self.load_experts(
                [f"{ffn}.experts.{i}" for i in load_indices],
                interval,
                layer=layer,
                draft=draft,
            )
            if shadow_local_expert_id is not None:
                experts = self._pad_ep_shadow_csf_experts(
                    experts,
                    layer=layer,
                    total_experts=total_experts,
                    projection_names=("w3", "w1", "w2"),
                    scale_name="scale",
                )
        else:
            interval = shard.partition(text["moe_intermediate_size"], alignment=32)
            if not draft and self.tiered_packer is not None:
                if self.trellismx_source is not None:
                    from .trellismx import ds41_inline_csf_options, load_trellismx_layer_payload

                    experts = self.tiered_packer.ingest_trellismx_layer(
                        layer,
                        partial(load_trellismx_layer_payload, self.trellismx_source, rank=shard.rank),
                        global_intermediate_size=text["moe_intermediate_size"],
                        swiglu_limit=text["swiglu_limit"],
                        device=self.device,
                        manifest_sha256=self.trellismx_source.manifest_sha256,
                        options=ds41_inline_csf_options(),
                    )
                else:
                    expert_prefixes = [f"{ffn}.experts.{i}" for i in range(total_experts)]
                    experts = self.tiered_packer.load_or_ingest(
                        layer,
                        lambda: self.load_experts(
                            expert_prefixes,
                            interval,
                            scale_compression=None,
                        ),
                        device=self.device,
                        logical_loader=lambda: self.load_logical_experts(expert_prefixes, interval),
                    )
            else:
                experts = self.load_experts(
                    [f"{ffn}.experts.{i}" for i in range(total_experts)],
                    interval,
                    scale_compression=None if (not draft and self.share_expert_slabs) else ...,
                    layer=layer,
                    draft=draft,
                )
        shared_down = (
            self.load_linear_group((ffn + ".shared_experts.w2",), column_range=interval, k_alignment=64)
            if should_pack_unpadded_k64(interval[1] - interval[0], self.device)
            else self.load_linear(ffn + ".shared_experts.w2", columns=interval)
        )
        shared = MLPWeights(self.load_linear_group((ffn + ".shared_experts.w1", ffn + ".shared_experts.w3"),
            row_ranges=(interval, interval)), shared_down)
        routed = ExpertWeights(
            self.load_tensor(ffn + ".gate.weight"),
            gate_bias,
            experts,
            shared,
            self.load_tensor(ffn + ".gate.bias_vl")
            if self.config.vision is not None and not self.language_model_only else None,
            shadow_local_expert_id=shadow_local_expert_id,
        )
        residual = {name: self.load_tensor(prefix + "." + name) for name in (
            "hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
            "attn_norm.weight", "ffn_norm.weight")}
        engram = None
        if not draft and layer in text["engram_layer_ids"]:
            # At world_size=1 lookup stages all 24 heads in natural order 0..23 while row_mapping
            # addresses the multi-segment LCM table; sharded TP>1 compacts heads in rank_heads order.
            engram_heads = (
                range(24)
                if (shard.world_size == 1 or use_dp_ep)
                else EmbeddingHeadPartition.rank_heads(
                    24, shard.rank, shard.world_size, lcm_shards=self.lcm_shards
                )
            )
            engram = {"projection": self.load_linear_columns(prefix + ".engram.wkv",
                ((head * 256, (head + 1) * 256) for head in engram_heads)),
                "weight": persistent_copy(self.load_tensor(prefix + ".engram.q_weight", dtype=torch.float32, temporary=True)
                          * self.load_tensor(prefix + ".engram.k_weight", dtype=torch.float32, temporary=True))}
            if self.engram_full_projection and not use_dp_ep:
                engram["projection_full"] = self.load_linear_columns(prefix + ".engram.wkv",
                    ((head * 256, (head + 1) * 256)
                     for r in range(shard.world_size)
                     for head in EmbeddingHeadPartition.rank_heads(
                         24, r, shard.world_size, lcm_shards=self.lcm_shards
                     )))
        return LayerWeights(result, routed, residual, engram)

    def load_narrow_layer_repacks(self, layer: int, wide_layer: LayerWeights, *, draft: bool = False) -> NarrowLayerRepacks:
        """Load only the TP-sharded layer projections that cannot zero-copy share wide DP-EP tensors."""
        prefix = f"mtp.{layer}" if draft else f"layers.{layer}"
        text, shard = self.config.text, self.shard
        attn = prefix + ".attn"
        first, last = shard.padded_partition(8)
        tp_heads = (first * 8 * 512, last * 8 * 512)
        tp_groups = (first * 1024, last * 1024)
        narrow_q_b = (
            None
            if _can_zero_copy_slice_mxfp8(wide_layer.attention["q_b"], *tp_heads)
            else self.load_linear_group((attn + ".wq_b",), row_ranges=(tp_heads,), pad=True)
        )
        if shares_narrow_wo_a(shard.world_size):
            # Only WO-B partitions columns. Its scales expand to the same
            # per-32 layout as load_attention_output, without loading WO-A again.
            narrow_wo_b = self.load_linear_group((attn + ".wo_b",), column_range=tp_groups).weight
            narrow_output = None
        else:
            narrow_wo_b = None
            narrow_output = self.load_attention_output(attn, tp_groups, pad=True)
        ffn = prefix + ".ffn"
        tp_interval = shard.partition(text["moe_intermediate_size"], alignment=32)
        narrow_shared_down = (
            self.load_linear_group((ffn + ".shared_experts.w2",), column_range=tp_interval, k_alignment=64)
            if should_pack_unpadded_k64(tp_interval[1] - tp_interval[0], self.device)
            else self.load_linear(ffn + ".shared_experts.w2", columns=tp_interval)
        )
        narrow_shared = MLPWeights(
            self.load_linear_group(
                (ffn + ".shared_experts.w1", ffn + ".shared_experts.w3"),
                row_ranges=(tp_interval, tp_interval),
            ),
            narrow_shared_down,
        )
        narrow_engram_proj = None
        if not draft and layer in text["engram_layer_ids"]:
            engram_heads = EmbeddingHeadPartition.rank_heads(24, shard.rank, shard.world_size)
            narrow_engram_proj = self.load_linear_columns(
                prefix + ".engram.wkv",
                ((head * 256, (head + 1) * 256) for head in engram_heads),
            )
        return NarrowLayerRepacks(
            output=narrow_output,
            wo_b=narrow_wo_b,
            shared=narrow_shared,
            engram_projection=narrow_engram_proj,
            q_b=narrow_q_b,
        )


def _annotate_tree(value, spec, *, seen=None) -> None:
    """Attach ``spec`` to every ``torch.Tensor`` reachable through declared weight containers."""
    if isinstance(value, torch.Tensor):
        annotate_partition(value, spec)
        return
    if value is None:
        return
    if seen is None:
        seen = set()
    obj_id = id(value)
    if obj_id in seen:
        return
    seen.add(obj_id)
    type_key = f"{type(value).__module__}.{type(value).__qualname__}"
    if type_key in CONTAINER_FIELDS:
        children = (getattr(value, name) for name in CONTAINER_FIELDS[type_key])
    elif isinstance(value, Mapping):
        children = (child for key, child in value.items() if isinstance(key, (str, int)))
    elif isinstance(value, (tuple, list)):
        children = iter(value)
    elif isinstance(value, torch.nn.Module):
        children = (
            *(value._parameters.values()),
            *(value._buffers.values()),
            *(value._modules.values()),
        )
    elif is_dataclass(value) and not isinstance(value, type):
        children = (getattr(value, f.name) for f in fields(value))
    else:
        return
    for child in children:
        _annotate_tree(child, spec, seen=seen)


def _partition_contiguous_bytes(
    tensor: torch.Tensor, lcm_shards: int, shard_indices: tuple[int, ...],
) -> Partitioned:
    """Build a contiguous physical-byte partition across ``shard_indices``."""
    count = len(shard_indices)
    total_bytes = tensor.numel() * tensor.element_size()
    if count <= 0 or total_bytes % count != 0:
        raise ValueError(f"tensor byte size {total_bytes} is not divisible by {count} shard indices")
    part_bytes = total_bytes // count
    return Partitioned(
        lcm_shards=lcm_shards,
        parts=tuple(
            PartitionPart(
                shard_index=shard_index,
                byte_offset=pos * part_bytes,
                outer_rows=1,
                outer_stride_bytes=part_bytes,
                atom_row_bytes=part_bytes,
            )
            for pos, shard_index in enumerate(shard_indices)
        ),
    )


def _partition_2d(
    tensor: torch.Tensor, lcm_shards: int, shard_indices: tuple[int, ...], *, outer_rows: int,
) -> Partitioned:
    """Build a 2D physical-byte partition splitting each of ``outer_rows`` across ``shard_indices``."""
    count = len(shard_indices)
    total_bytes = tensor.numel() * tensor.element_size()
    if outer_rows <= 0 or total_bytes % outer_rows != 0:
        raise ValueError(f"tensor byte size {total_bytes} is not divisible by outer_rows={outer_rows}")
    outer_stride_bytes = total_bytes // outer_rows
    if count <= 0 or outer_stride_bytes % count != 0:
        raise ValueError(
            f"outer_stride_bytes {outer_stride_bytes} is not divisible by {count} shard indices"
        )
    atom_row_bytes = outer_stride_bytes // count
    return Partitioned(
        lcm_shards=lcm_shards,
        parts=tuple(
            PartitionPart(
                shard_index=shard_index,
                byte_offset=pos * atom_row_bytes,
                outer_rows=outer_rows,
                outer_stride_bytes=outer_stride_bytes,
                atom_row_bytes=atom_row_bytes,
            )
            for pos, shard_index in enumerate(shard_indices)
        ),
    )


def _mxfp8_rows(linear):
    return getattr(linear, "weight", linear)


def _annotate_mxfp8_dim0(
    linear, lcm_shards: int, shard_indices: tuple[int, ...], *, unpadded: bool,
) -> None:
    rows = _mxfp8_rows(linear)
    count = len(shard_indices)
    values = rows.values
    scale_rows = rows.scale_rows
    scale_mma = rows.scale_mma
    values_tiled = getattr(rows, "values_tiled", None)
    if unpadded and values.is_contiguous() and values.shape[0] % count == 0:
        annotate_partition(values, partition_dim0(values, lcm_shards, shard_indices))
    else:
        annotate_partition(values, Opaque())
    if scale_rows is not None:
        if (
            unpadded
            and scale_rows.is_contiguous()
            and (scale_rows.numel() * scale_rows.element_size()) % count == 0
        ):
            annotate_partition(scale_rows, _partition_contiguous_bytes(scale_rows, lcm_shards, shard_indices))
        else:
            annotate_partition(scale_rows, Opaque())
    # Physical scale_mma storage is [1, m_tiles, k_tiles, 32, 4, 4] viewed as [32, 4, m_tiles, 4, k_tiles, 1].
    m_local = int(values.shape[0])
    m_tiles = int(scale_mma.shape[2])
    if unpadded and m_local % 128 == 0 and m_tiles % count == 0:
        annotate_partition(scale_mma, _partition_contiguous_bytes(scale_mma, lcm_shards, shard_indices))
    else:
        annotate_partition(scale_mma, Opaque())
    if values_tiled is not None:
        annotate_partition(values_tiled, Opaque())


def _annotate_wo_a(
    wo_a, lcm_shards: int, shard_indices: tuple[int, ...], *, groups: int, unpadded: bool,
) -> None:
    count = len(shard_indices)
    can_split = unpadded and groups % count == 0
    # Physical storage is contiguous along the leading group axis for values, scale_rows, and scale_mma.
    for tensor in (wo_a.values, wo_a.scale_rows, wo_a.scale_mma):
        if tensor is None:
            continue
        if can_split and (tensor.numel() * tensor.element_size()) % count == 0:
            annotate_partition(tensor, _partition_contiguous_bytes(tensor, lcm_shards, shard_indices))
        else:
            annotate_partition(tensor, Opaque())
    if getattr(wo_a, "values_tiled", None) is not None:
        annotate_partition(wo_a.values_tiled, Opaque())


def _annotate_mxfp8_dim1(
    linear,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    *,
    unpadded: bool,
    expected_k: int | None = None,
) -> None:
    rows = _mxfp8_rows(linear)
    count = len(shard_indices)
    values = rows.values
    scale_rows = rows.scale_rows
    scale_mma = rows.scale_mma
    values_tiled = getattr(rows, "values_tiled", None)
    m_rows, k_local = int(values.shape[0]), int(values.shape[1])
    in_features = int(getattr(linear, "in_features", k_local))
    padded_in_features = int(getattr(linear, "padded_in_features", k_local))
    is_unpadded = (
        unpadded
        and padded_in_features == in_features
        and k_local == in_features
        and (expected_k is None or k_local == expected_k)
    )
    if is_unpadded and values.is_contiguous() and k_local % count == 0:
        annotate_partition(values, partition_dim1(values, lcm_shards, shard_indices))
    else:
        annotate_partition(values, Opaque())
    if scale_rows is not None:
        # scale_rows has shape [1, m_rows, k_local // 32], row-major across m_rows rows.
        if (
            is_unpadded
            and scale_rows.is_contiguous()
            and (scale_rows.numel() * scale_rows.element_size()) % (m_rows * count) == 0
        ):
            annotate_partition(
                scale_rows, _partition_2d(scale_rows, lcm_shards, shard_indices, outer_rows=m_rows),
            )
        else:
            annotate_partition(scale_rows, Opaque())
    # Physical scale_mma storage is [1, m_tiles, k_tiles, 32, 4, 4] viewed as [32, 4, m_tiles, 4, k_tiles, 1].
    # Splitting across `count` LCM shards along K must land on whole 128-element MMA k_tiles
    # (k_local % (128 * count) == 0), otherwise shards bisect swizzled [32, 4, 4] scale tiles
    # and diverge from TP ranks whose k_local is not a multiple of 128 (e.g. TP=4 on N=2304).
    m_tiles = int(scale_mma.shape[2])
    if (
        is_unpadded
        and k_local % (128 * count) == 0
        and (scale_mma.numel() * scale_mma.element_size()) % (m_tiles * count) == 0
    ):
        annotate_partition(
            scale_mma, _partition_2d(scale_mma, lcm_shards, shard_indices, outer_rows=m_tiles),
        )
    else:
        annotate_partition(scale_mma, Opaque())
    if values_tiled is not None:
        annotate_partition(values_tiled, Opaque())


def _annotate_mxfp8_dual_half(
    linear, lcm_shards: int, shard_indices: tuple[int, ...], *, local_intermediate: int, unpadded: bool,
) -> None:
    rows = _mxfp8_rows(linear)
    count = len(shard_indices)
    values = rows.values
    scale_rows = rows.scale_rows
    scale_mma = rows.scale_mma
    values_tiled = getattr(rows, "values_tiled", None)
    if (
        unpadded
        and values.is_contiguous()
        and (values.numel() * values.element_size()) % (2 * count) == 0
    ):
        annotate_partition(values, _partition_2d(values, lcm_shards, shard_indices, outer_rows=2))
    else:
        annotate_partition(values, Opaque())
    if scale_rows is not None:
        if (
            unpadded
            and scale_rows.is_contiguous()
            and (scale_rows.numel() * scale_rows.element_size()) % (2 * count) == 0
        ):
            annotate_partition(
                scale_rows, _partition_2d(scale_rows, lcm_shards, shard_indices, outer_rows=2),
            )
        else:
            annotate_partition(scale_rows, Opaque())
    if (
        unpadded
        and local_intermediate % (128 * count) == 0
        and (scale_mma.numel() * scale_mma.element_size()) % (2 * count) == 0
    ):
        annotate_partition(scale_mma, _partition_2d(scale_mma, lcm_shards, shard_indices, outer_rows=2))
    else:
        annotate_partition(scale_mma, Opaque())
    if values_tiled is not None:
        annotate_partition(values_tiled, Opaque())


_TRELLISMX_OPAQUE_ATTRS = (
    "w13_sfb",
    "w2_sfb",
    "w13_scale_mx",
    "w2_scale_mx",
    "scale_component_packed",
    "w13_stream",
    "w2_stream",
    "w13_dummy",
    "w2_dummy",
    "w13_expert_base",
    "w2_expert_base",
    "w13_expert_base_upload",
    "w1_fp4",
    "w2_fp4",
    "w1_blockscale",
    "w2_blockscale",
)
_TRELLISMX_REPLICATED_ATTRS = (
    "ones",
    "expert_rate",
    "expert_rate_u8",
    "expert_slot_u16",
    "sentinel",
    "zero_lut",
    "zero_rotation",
    "gate_suh",
    "up_suh",
    "down_svh",
    "gate_up_suh",
    "gate_up_suh_fp16",
    "down_svh_fp16",
    "coupled_sign_draw_u8",
    "a1_gscale",
    "w1_alphas",
    "a2_gscale",
    "w2_alphas",
)


def _is_resident_trellismx_experts(experts) -> bool:
    if getattr(experts, "_trellismx_p8_runtime", None) is not None:
        return True
    from .trellismx import has_trellismx_p8_attachment

    return has_trellismx_p8_attachment(experts)


def _annotate_trellismx_experts(
    experts,
    *,
    lcm_shards: int,
    shard_indices: tuple[int, ...],
    num_experts: int,
    local_intermediate: int,
    unpadded_intermediate: bool,
) -> None:
    """Attach LCM shard partition descriptors to resident or offloaded TrellisMX P8 experts."""
    opaque = Opaque()
    replicated = Replicated()
    _annotate_tree(experts, opaque)

    components: list[object] = [experts]
    impl = getattr(experts, "_impl", None)
    if impl is not None:
        components.append(impl)
    for attr in ("p8_runtime", "_trellismx_p8_runtime"):
        rt = getattr(experts, attr, None)
        if rt is not None:
            components.append(rt)
    try:
        from b12x.moe.fused_moe.trellismx_p8 import _record, trellismx_p8_attachment
    except ImportError:
        trellismx_p8_attachment = None
        _record = None
    if trellismx_p8_attachment is not None:
        att = trellismx_p8_attachment(experts)
        if att is not None and getattr(att, "runtime", None) is not None:
            components.append(att.runtime)
    if _record is not None:
        try:
            rec = _record(experts)
        except Exception:
            rec = None
        if rec is not None:
            components.append(rec)

    count = len(shard_indices)
    seen_ids: set[int] = set()
    for comp in components:
        if id(comp) in seen_ids:
            continue
        seen_ids.add(id(comp))
        for attr in _TRELLISMX_OPAQUE_ATTRS:
            tensor = getattr(comp, attr, None)
            if isinstance(tensor, torch.Tensor):
                annotate_partition(tensor, opaque)
        for payload_attr in ("w13_csf_payload", "w2_csf_payload"):
            payload = getattr(comp, payload_attr, None)
            storage = getattr(payload, "storage", None)
            if isinstance(storage, torch.Tensor):
                annotate_partition(storage, opaque)
        for attr in _TRELLISMX_REPLICATED_ATTRS:
            tensor = getattr(comp, attr, None)
            if isinstance(tensor, torch.Tensor):
                annotate_partition(tensor, replicated)
        inter = getattr(comp, "intermediate_scales_fp16", None)
        if isinstance(inter, torch.Tensor):
            valid_shape = tuple(inter.shape) in (
                (num_experts, 3 * local_intermediate),
                (num_experts, 3, local_intermediate),
            )
            if (
                unpadded_intermediate
                and valid_shape
                and inter.is_contiguous()
                and (inter.numel() * inter.element_size()) % (num_experts * 3 * count) == 0
            ):
                annotate_partition(
                    inter,
                    _partition_2d(inter, lcm_shards, shard_indices, outer_rows=num_experts * 3),
                )
            else:
                annotate_partition(inter, opaque)


def annotate_deepseek41_weights(
    weights: ModelWeights,
    *,
    lcm_shards: int | None,
    vocabulary_parallel_sampling: bool = False,
) -> None:
    """Attach generic LCM shard partition descriptors to every declared weight tensor."""
    if lcm_shards is None or lcm_shards <= 1 or lcm_shards % weights.shard.world_size != 0:
        return
    shard = weights.shard
    text = weights.config.text
    atoms_per_rank = lcm_shards // shard.world_size
    my_shards = tuple(range(shard.rank * atoms_per_rank, (shard.rank + 1) * atoms_per_rank))
    replicated = Replicated()
    opaque = Opaque()

    vocab_size = int(text["vocab_size"])
    unpadded_vocab = (
        vocab_size % (lcm_shards * 64) == 0
        and int(weights.head.shape[0]) * shard.world_size == vocab_size
    )
    o_groups = int(text["o_groups"])
    unpadded_groups = o_groups % lcm_shards == 0
    intermediate_size = int(text["moe_intermediate_size"])
    unpadded_intermediate = intermediate_size % (lcm_shards * 32) == 0
    local_intermediate = intermediate_size // shard.world_size

    annotate_partition(weights.embedding, replicated)
    annotate_partition(weights.norm, replicated)
    if unpadded_vocab and weights.head.is_contiguous() and weights.head.shape[0] % len(my_shards) == 0:
        annotate_partition(weights.head, partition_dim0(weights.head, lcm_shards, my_shards))
    else:
        annotate_partition(weights.head, opaque)

    def _annotate_layer(layer: LayerWeights, *, draft: bool) -> None:
        attn = layer.attention
        _annotate_tree(attn["qkv_a"], replicated)
        _annotate_mxfp8_dim0(attn["q_b"], lcm_shards, my_shards, unpadded=unpadded_groups)
        output = attn["output"]
        _annotate_wo_a(
            output.wo_a, lcm_shards, my_shards, groups=int(output.groups), unpadded=unpadded_groups,
        )
        _annotate_mxfp8_dim1(
            output.wo_b,
            lcm_shards,
            my_shards,
            unpadded=unpadded_groups,
            expected_k=int(output.groups) * int(text["o_lora_rank"]),
        )
        annotate_partition(attn["q_norm"], replicated)
        annotate_partition(attn["kv_norm"], replicated)
        sink = attn["sink"]
        if unpadded_groups and sink.is_contiguous() and sink.shape[0] % len(my_shards) == 0:
            annotate_partition(sink, partition_dim0(sink, lcm_shards, my_shards))
        else:
            annotate_partition(sink, opaque)
        for key in ("compressor", "index_k", "index_norm", "index_q", "index_weights"):
            if key in attn:
                _annotate_tree(attn[key], replicated)

        exp = layer.experts
        annotate_partition(exp.router, replicated)
        annotate_partition(exp.correction, replicated)
        if exp.vision_correction is not None:
            annotate_partition(exp.vision_correction, replicated)
        _annotate_mxfp8_dual_half(
            exp.shared.gate_up,
            lcm_shards,
            my_shards,
            local_intermediate=local_intermediate,
            unpadded=unpadded_intermediate,
        )
        _annotate_mxfp8_dim1(
            exp.shared.down,
            lcm_shards,
            my_shards,
            unpadded=unpadded_intermediate,
            expected_k=local_intermediate,
        )
        if draft:
            _annotate_tree(exp.experts, opaque)
        elif getattr(exp.experts, "_is_trellis_p8", False):
            _annotate_trellismx_experts(
                exp.experts,
                lcm_shards=lcm_shards,
                shard_indices=my_shards,
                num_experts=int(text["n_routed_experts"]),
                local_intermediate=local_intermediate,
                unpadded_intermediate=unpadded_intermediate,
            )
        elif getattr(exp.experts, "_is_offloaded_layer_scales", False):
            _annotate_tree(exp.experts, replicated)
        else:
            # Resident backbone experts keep replicated unit per-expert scales while packed
            # weights and block scales follow TP-specific layouts or StridedInitializer.
            _annotate_tree(exp.experts, opaque)
            impl = getattr(exp.experts, "_impl", None)
            if impl is not None:
                for attr in ("a1_gscale", "w1_alphas", "a2_gscale", "w2_alphas"):
                    tensor = getattr(impl, attr, None)
                    if isinstance(tensor, torch.Tensor):
                        annotate_partition(tensor, replicated)
            if _is_resident_trellismx_experts(exp.experts):
                _annotate_trellismx_experts(
                    exp.experts,
                    lcm_shards=lcm_shards,
                    shard_indices=my_shards,
                    num_experts=int(text["n_routed_experts"]),
                    local_intermediate=local_intermediate,
                    unpadded_intermediate=unpadded_intermediate,
                )

        if exp.shadow_local_expert_id is not None:
            annotate_partition(exp.shadow_local_expert_id, opaque)

        _annotate_tree(layer.residual, replicated)
        if layer.engram is not None:
            annotate_partition(layer.engram["weight"], replicated)
            _annotate_tree(layer.engram["projection"], opaque)
            if "projection_full" in layer.engram:
                _annotate_tree(layer.engram["projection_full"], opaque)

    for layer in weights.layers:
        _annotate_layer(layer, draft=False)

    if weights.draft is not None and isinstance(weights.draft, DSparkWeights):
        draft = weights.draft
        for layer in draft.layers:
            _annotate_layer(layer, draft=True)
        hidden_size = int(text["hidden_size"])
        quant = getattr(weights.config, "quantization", None) or {}
        block_shape = quant.get("weight_block_size", [32, 32])
        block_size = int(block_shape[0]) if block_shape else 32
        main_rows = main_projection_partition(hidden_size, shard, block_size=block_size)
        alignment = max(64, block_size)
        if (main_rows is not None or shard.world_size == 1) and hidden_size % (lcm_shards * alignment) == 0:
            _annotate_mxfp8_dim0(draft.main_projection, lcm_shards, my_shards, unpadded=True)
        elif main_rows is None and all(
            hidden_size % (w * alignment) != 0 for w in (2, 3, 4, 6) if lcm_shards % w == 0
        ):
            _annotate_tree(draft.main_projection, replicated)
        else:
            _annotate_tree(draft.main_projection, opaque)
        _annotate_tree(draft.context_kv, replicated)
        annotate_partition(draft.main_norm, replicated)
        annotate_partition(draft.norm, replicated)
        annotate_partition(draft.markov_embedding, replicated)
        if draft.confidence_head is not None:
            annotate_partition(draft.confidence_head, replicated)
        markov = draft.markov_head
        if vocabulary_parallel_sampling:
            if isinstance(markov, torch.Tensor):
                if unpadded_vocab and markov.is_contiguous() and markov.shape[0] % len(my_shards) == 0:
                    annotate_partition(markov, partition_dim0(markov, lcm_shards, my_shards))
                else:
                    annotate_partition(markov, opaque)
            elif (
                hasattr(markov, "values")
                and hasattr(markov, "scale")
                and isinstance(markov.values, torch.Tensor)
                and isinstance(markov.scale, torch.Tensor)
            ):
                if unpadded_vocab and markov.values.shape[0] % len(my_shards) == 0:
                    annotate_partition(markov.values, partition_dim0(markov.values, lcm_shards, my_shards))
                    annotate_partition(markov.scale, partition_dim0(markov.scale, lcm_shards, my_shards))
                else:
                    _annotate_tree(markov, opaque)
            else:
                _annotate_tree(markov, opaque)
        else:
            _annotate_tree(markov, replicated)
        if draft.draft_head is not None:
            # MXFP8 draft heads use row-local 32-element scales; NVFP4 draft heads derive a
            # shard-local global_scale from the rank's vocabulary slice and stay Opaque.
            if hasattr(draft.draft_head, "weight") and hasattr(draft.draft_head.weight, "scale_mma"):
                _annotate_mxfp8_dim0(draft.draft_head, lcm_shards, my_shards, unpadded=unpadded_vocab)
            else:
                _annotate_tree(draft.draft_head, opaque)
    elif weights.draft is not None:
        _annotate_tree(weights.draft, opaque)

    if weights.vision is not None:
        _annotate_tree(weights.vision, replicated)
    if weights.replicated_attention is not None:
        _annotate_tree(weights.replicated_attention, replicated)
    if weights.steering is not None:
        _annotate_tree(weights.steering, replicated)

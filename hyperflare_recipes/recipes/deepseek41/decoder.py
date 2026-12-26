# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel DeepSeek text stack with lagged hyperconnections."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
import inspect
import math

import torch
import triton
import triton.language as tl
from b12x.preparation import PreparedCall

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.collectives import (
    ConcurrentAllGather, ConcurrentAllReduce, ConcurrentAllToAll, ConcurrentGatherShards,
    ConcurrentReduceScatter, PreparedAllGather, PreparedAllReduce, PreparedAllToAll,
    PreparedChunkedGatherShards, PreparedEpAllToAll, PreparedGatherShards,
    PreparedReduceScatter, _roce_reserve_sms, ep_runtime_max_local_tokens, order_barrier,
    row_shard_surfaces,
)
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.ring_commit import PreparedRingCommit
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mhc import MHCWeights, MHCScratch, PreparedMHC, PreparedMHCPost
from hyperflare_recipes.components.mhc_overlap import (
    PreparedFusedMhcAllReducePostYNorm,
    SplitLaggedMHC,
    link_fused_mhc_layers as _link_fused_mhc_layers,
    pack_mxfp8_scale_mma,
    supports_split_lagged_live_tokens,
)
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import (
    RouteRecord, RouterScratch, PreparedRouter, PreparedRoutedExperts, supports_route_topk_ep_local,
)
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.parallel import TensorParallelShard
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

from .narrow_dma import ConcurrentMXFP8Reduce, PreparedMXFP8Reduce
from .attention import (
    AttentionGeometry, AttentionIndices, AttentionScratch, PreparedAttention,
    PreparedGlobalKV, Rotary, ShardAttentionInputs, normalize,
)
from .dcp_decode import DcpDecodeContext
from .decoder_prefill import PreparedDecoderSuffix, decoder_suffix_capacity
from .prefill_policy import (
    CP_SUFFIX_STATE_BF16_COLS,
    CP_SUFFIX_STATE_STRIPS_PER_TOKEN,
    CP_SUFFIX_STATE_TRANSPORT_COLS,
    cp_terminal_suffix_gather_rows,
)
from .config import DFly2Config
from .engram import EngramScratch, PreparedEngram, PreparedTableRequests
from .steering import LayerSteering, steer_attention, steer_shared_expert
from .trellismx import has_trellismx_p8_attachment
from .config import DP_EP_VERIFY_TBO_MIN_TOKENS
from .head_collapse import HEAD_COLLAPSE_CHUNK_ROWS, collapse_chunk_bounds
from .mhc_stream_init import init_mhc_streams


def _needs_initial_selection(layers, index_capture_layers=(), *, stop_at_boundary: bool = False) -> bool:
    """Return whether any layer can read ``selection[0]`` before a selector populates it."""
    captured = set(index_capture_layers)
    for index, layer in enumerate(layers):
        if stop_at_boundary and getattr(layer, "boundary", None) is not None:
            return False
        attn = getattr(layer, "attention", None)
        if attn is None:
            return True
        if getattr(attn, "dfly_indexed", False):
            return True
        if getattr(attn, "selectors", None):
            return False
        if getattr(attn, "ratio", 0) or index in captured:
            return True
    return False


def _normalized_head(residual, mix, weight, eps, sample_indices=None):
    """Keep the BF16 rounding boundary between hyperconnection collapse and RMSNorm."""
    rows = residual.shape[0] if sample_indices is None else sample_indices.shape[0]
    if rows <= HEAD_COLLAPSE_CHUNK_ROWS:
        if sample_indices is None:
            res_tile, mix_tile = residual, mix
        else:
            res_tile, mix_tile = residual[sample_indices], mix[sample_indices]
        collapsed = (res_tile.float() * mix_tile[:, :, None]).sum(1).bfloat16()
        hidden = torch.empty_like(collapsed)
        normalize(collapsed, weight, hidden, eps)
        return hidden

    # Gather and normalize directly into the final rows per tile, avoiding both
    # a full-sized `(rows, 4, hidden)` BF16 sample gather and a full FP32 tile.
    hidden = torch.empty((rows, residual.shape[-1]), dtype=torch.bfloat16, device=residual.device)
    for start, end in collapse_chunk_bounds(rows):
        if sample_indices is None:
            res_tile = residual[start:end]
            mix_tile = mix[start:end]
        else:
            indices = sample_indices[start:end]
            res_tile = residual[indices]
            mix_tile = mix[indices]
        collapsed = (res_tile.float() * mix_tile[:, :, None]).sum(1).bfloat16()
        normalize(collapsed, weight, hidden[start:end], eps)
    return hidden


class _DeclarationBuffers:
    """Adapt `declaration_tensor` to component scratch allocators' `.zeros`/`.empty` protocol."""

    def __init__(self, examples, prefix: str, device):
        self.examples = examples
        self.prefix = prefix
        self.device = device
        self._index = 0

    def empty(self, shape, dtype):
        role = f"{self.prefix}.{self._index}"
        self._index += 1
        return declaration_tensor(self.examples, role, shape, dtype, self.device)

    def zeros(self, shape, dtype):
        return self.empty(shape, dtype).zero_()


def _dtype_itemsize(dtype) -> int:
    itemsize = getattr(dtype, "itemsize", None)
    if type(itemsize) is int and itemsize > 0:
        return itemsize
    return torch.empty(0, dtype=dtype).element_size()


def _typed_slab_view(slab, offset: int, shape: tuple[int, ...], dtype):
    """Return a contiguous typed view into a byte-declaration slab at ``offset``."""
    elements = math.prod(shape)
    if elements == 0:
        return torch.empty(shape, dtype=dtype, device=slab.device)
    nbytes = elements * _dtype_itemsize(dtype)
    return slab.view(torch.uint8).reshape(-1)[offset:offset + nbytes].view(dtype).view(shape)


_DP_EP_VERIFY_W4A4_MX_MIN_TOKENS_DEFAULT = 128
_DRAFT_W4A4_MX_MIN_TOKENS = 128


def _dp_ep_w4a4_mx_kwargs(
    *,
    mode: str,
    tokens: int,
    prefill_w4a4_mx: bool,
    prefill_w4a4_mx_p1_only: bool,
    ep_dispatch_codec: str = "mxfp8",
    dp_ep_verify_w4a4_mx: bool = False,
    dp_ep_verify_w4a4_mx_p1_only: bool = False,
    dp_ep_verify_w4a4_mx_min_tokens: int = _DP_EP_VERIFY_W4A4_MX_MIN_TOKENS_DEFAULT,
    draft_w4a4_mx: bool = False,
) -> dict[str, bool]:
    """Select routed-expert W4A4_MX activation kwargs for DP-EP graphs."""
    if mode == "prefill":
        if prefill_w4a4_mx and (tokens >= 512 or ep_dispatch_codec == "mxfp4"):
            return {
                "w4a4_mx_activations": True,
                "w4a4_mx_p1_only": bool(prefill_w4a4_mx_p1_only),
            }
        return {}
    if mode == "verify":
        if dp_ep_verify_w4a4_mx and tokens >= dp_ep_verify_w4a4_mx_min_tokens:
            return {
                "w4a4_mx_activations": True,
                "w4a4_mx_p1_only": bool(dp_ep_verify_w4a4_mx_p1_only),
            }
        return {}
    if mode == "draft":
        if draft_w4a4_mx and prefill_w4a4_mx and tokens >= _DRAFT_W4A4_MX_MIN_TOKENS:
            return {
                "w4a4_mx_activations": True,
                "w4a4_mx_p1_only": bool(prefill_w4a4_mx_p1_only),
            }
        return {}
    return {}


@dataclass(frozen=True)
class Scratch:
    """BF16 decoder activations and FP32 target vocabulary logits."""

    logits_dtype = torch.float32
    _include_attention_indexer = True

    embedding: torch.Tensor
    residual: torch.Tensor
    engram_residual: torch.Tensor
    engram: EngramScratch
    pre_mix: torch.Tensor
    attn_mix: torch.Tensor
    attention_hc: MHCScratch
    ffn_hc: MHCScratch
    attention: AttentionScratch
    attention_output: torch.Tensor
    shared: MLPScratch
    router_logits: torch.Tensor
    router: RouterScratch
    routed: torch.Tensor
    mlp_partial: torch.Tensor
    mlp_output: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    def rows(self, tokens, samples):
        def select(value, count):
            if value is None:
                return None
            if isinstance(value, torch.Tensor):
                return value[:count]
            if is_dataclass(value):
                return type(value)(*(select(getattr(value, field.name), count) for field in fields(value)))
            raise TypeError("decoder scratch must contain tensors and tensor dataclasses")
        return type(self)(*(select(getattr(self, field.name), samples if field.name in
            ("hidden", "local_logits", "logits") else tokens) for field in fields(self)))

    @classmethod
    def allocate(cls, tokens, samples, world, device, *, experts=384, top_k=6,
                 candidate_tokens=None, local_logits_rows=None, full_logits_rows=None,
                 examples=None, include_engram=True, dp_ep: bool = False,
                 engram_needs_gathered=True):
        from .attention_logits_overlay import (
            DEDICATED_ATTENTION_ROLES,
            OVERLAY_ALIGNMENT,
            align_up,
            plan_overlay,
        )

        if type(dp_ep) is not bool:
            raise TypeError("dp_ep must be a boolean")

        def alloc(role, shape, dtype=torch.bfloat16):
            if examples is not None:
                return declaration_tensor(examples, role, shape, dtype, device)
            return torch.zeros(shape, dtype=dtype, device=device)

        def sub_buffers(prefix: str):
            return None if examples is None else _DeclarationBuffers(examples, prefix, device)

        if local_logits_rows is not None and (isinstance(local_logits_rows, bool) or not isinstance(local_logits_rows, int) or local_logits_rows < 0):
            raise ValueError("local_logits_rows must be a nonnegative integer")
        if full_logits_rows is not None and (isinstance(full_logits_rows, bool) or not isinstance(full_logits_rows, int) or full_logits_rows < 0):
            raise ValueError("full_logits_rows must be a nonnegative integer")
        _, vocabulary = TensorParallelShard(0, world).padded_partition(129280, alignment=64)
        local_rows = samples if local_logits_rows is None else local_logits_rows
        logits_rows = 0 if full_logits_rows == 0 else (
            samples if full_logits_rows is None else full_logits_rows
        )
        logits_dtype_name = str(cls.logits_dtype).removeprefix("torch.")
        slab_role = f"scratch.attention_logits_overlay.{logits_dtype_name}"
        resolved_device = _canonical_device(device)
        use_overlay = local_rows > 0 and resolved_device.type != "meta"
        prior_slab = None
        external_local = False
        if use_overlay and examples is not None:
            existing_local = examples.get(("scratch.local_logits", cls.logits_dtype, resolved_device))
            prior_slab = examples.get((slab_role, torch.uint8, resolved_device))
            # Preserve an existing external alias (for example a BF16 draft-logits view
            # placed inside target FP32 storage) instead of allocating a duplicate slab.
            # When full vocabulary logits also need storage, keep the external local alias
            # off the slab and still overlay the live attention phase with full logits.
            existing_local_ptr = (
                existing_local.untyped_storage().data_ptr()
                if isinstance(existing_local, torch.Tensor)
                else None
            )
            prior_slab_ptr = (
                prior_slab.untyped_storage().data_ptr()
                if isinstance(prior_slab, torch.Tensor)
                else None
            )
            if (
                isinstance(existing_local, torch.Tensor)
                and existing_local.numel() >= local_rows * vocabulary
                and existing_local_ptr != prior_slab_ptr
            ):
                foreign_attention = any(
                    isinstance(key, tuple) and key
                    and isinstance(key[0], str)
                    and key[0].startswith("attn.")
                    and key[0] not in DEDICATED_ATTENTION_ROLES
                    and isinstance(value, torch.Tensor)
                    and value.untyped_storage().data_ptr() != prior_slab_ptr
                    for key, value in examples.items()
                )
                if full_logits_rows != 0 and not foreign_attention:
                    external_local = True
                else:
                    use_overlay = False

        slab = None
        overlay = None
        overlaid_attention_specs = ()
        existing_slab_attention = {}
        include_attention_indexer = bool(
            getattr(cls, "_include_attention_indexer", True)
        )
        prior_slab_ptr = (
            prior_slab.untyped_storage().data_ptr()
            if isinstance(prior_slab, torch.Tensor)
            else None
        )
        if use_overlay:
            attention_specs = AttentionScratch.declaration_specs(
                tokens, world, device, candidate_tokens=candidate_tokens
            )
            overlaid_attention_specs = tuple(
                (role, shape, dtype)
                for role, shape, dtype, _ in attention_specs
                if role not in DEDICATED_ATTENTION_ROLES
                and (
                    include_attention_indexer
                    or role not in AttentionScratch.ATTENTION_INDEXER_ROLES
                )
            )
            attention_entries = []
            for role, shape, dtype in overlaid_attention_specs:
                role_bytes = math.prod(shape) * _dtype_itemsize(dtype)
                if examples is not None and prior_slab_ptr is not None:
                    existing_attn = examples.get((role, dtype, resolved_device))
                    if (
                        isinstance(existing_attn, torch.Tensor)
                        and existing_attn.untyped_storage().data_ptr() == prior_slab_ptr
                    ):
                        existing_slab_attention[role] = existing_attn
                        role_bytes = max(
                            role_bytes, existing_attn.numel() * _dtype_itemsize(dtype)
                        )
                attention_entries.append((role, role_bytes))
            logits_entries = []
            if not external_local:
                logits_entries.append(
                    ("scratch.local_logits", local_rows * vocabulary * _dtype_itemsize(cls.logits_dtype))
                )
            if full_logits_rows != 0:
                logits_entries.append(
                    ("scratch.logits", logits_rows * 129280 * _dtype_itemsize(cls.logits_dtype))
                )
            overlay = plan_overlay(tuple(attention_entries), tuple(logits_entries))
            if examples is not None:
                slab = declaration_tensor(examples, slab_role, (overlay.slab_bytes,), torch.uint8, device)
                backing_slab = examples[(slab_role, torch.uint8, resolved_device)]
                for role, shape, dtype in overlaid_attention_specs:
                    attn_key = (role, dtype, resolved_device)
                    existing_attn = examples.get(attn_key)
                    cur_numel = math.prod(shape)
                    if role in existing_slab_attention:
                        target_shape = (
                            shape
                            if cur_numel >= existing_attn.numel()
                            else tuple(existing_attn.shape)
                        )
                        examples[attn_key] = _typed_slab_view(
                            backing_slab,
                            overlay.attention.offsets[role],
                            target_shape,
                            dtype,
                        )
                    elif (
                        not isinstance(existing_attn, torch.Tensor)
                        or existing_attn.numel() < cur_numel
                    ):
                        examples[attn_key] = _typed_slab_view(
                            backing_slab,
                            overlay.attention.offsets[role],
                            shape,
                            dtype,
                        )
            else:
                slab = torch.zeros((overlay.slab_bytes,), dtype=torch.uint8, device=device)

        def attention_overlay_allocator(role, shape, dtype):
            return _typed_slab_view(slab, overlay.attention.offsets[role], shape, dtype)

        residual = alloc("scratch.residual", (tokens, 4, 5120))
        engram_residual = alloc("scratch.engram_residual", (tokens, 4, 5120)) if include_engram else residual
        pre_mix = alloc("scratch.pre_mix", (tokens, 4), torch.float32)
        attn_mix = alloc("scratch.attn_mix", (tokens, 4), torch.float32)
        attention_hc = MHCScratch.allocate(tokens, 5120, device, buffers=sub_buffers("scratch.attention_hc"))
        ffn_hc = MHCScratch.allocate(tokens, 5120, device, buffers=sub_buffers("scratch.ffn_hc"))
        attention = AttentionScratch.allocate(
            tokens, world, device, candidate_tokens=candidate_tokens, examples=examples,
            overlay_allocator=attention_overlay_allocator if use_overlay else None,
            include_indexer=include_attention_indexer,
        )
        attention_output = alloc("scratch.attention_output", (tokens, 5120))
        mlp_output = alloc("scratch.mlp_output", (tokens, 5120))
        if use_overlay:
            if external_local:
                local_logits = alloc("scratch.local_logits", (local_rows, vocabulary), cls.logits_dtype)
            else:
                local_logits = _typed_slab_view(
                    slab, overlay.logits.offsets["scratch.local_logits"],
                    (local_rows, vocabulary), cls.logits_dtype,
                )
            if examples is None:
                if full_logits_rows == 0:
                    logits = local_logits
                else:
                    logits = _typed_slab_view(
                        slab, overlay.logits.offsets["scratch.logits"],
                        (logits_rows, 129280), cls.logits_dtype,
                    )
            else:
                slab_key = (slab_role, torch.uint8, resolved_device)
                backing_slab = examples[slab_key]
                slab_ptr = backing_slab.untyped_storage().data_ptr()
                slab_bytes = backing_slab.numel()
                slab_grew = (
                    isinstance(prior_slab, torch.Tensor)
                    and slab_ptr != prior_slab.untyped_storage().data_ptr()
                )
                prior_ptr = prior_slab.untyped_storage().data_ptr() if slab_grew else None
                itemsize = _dtype_itemsize(cls.logits_dtype)
                local_key = ("scratch.local_logits", cls.logits_dtype, resolved_device)
                existing_local = examples.get(local_key)
                if external_local:
                    # The caller seeded a view into external target-logits storage; keep it
                    # untouched instead of rehoming it onto this draft slab.
                    registered_local = existing_local
                else:
                    if not isinstance(existing_local, torch.Tensor) or existing_local.numel() < local_logits.numel():
                        examples[local_key] = local_logits
                    elif slab_grew and existing_local.untyped_storage().data_ptr() == prior_ptr:
                        examples[local_key] = _typed_slab_view(
                            backing_slab, 0, tuple(existing_local.shape), cls.logits_dtype
                        )
                    registered_local = examples[local_key]
                reserved_local_end = align_up(
                    registered_local.storage_offset() * itemsize + registered_local.numel() * itemsize,
                    OVERLAY_ALIGNMENT,
                )
                logits_key = ("scratch.logits", cls.logits_dtype, resolved_device)
                existing_logits = examples.get(logits_key)
                existing_logits_on_slab = (
                    isinstance(existing_logits, torch.Tensor)
                    and existing_logits.untyped_storage().data_ptr() in (slab_ptr, prior_ptr)
                )
                if full_logits_rows == 0:
                    logits = local_logits
                    if existing_logits_on_slab:
                        existing_bytes = existing_logits.numel() * itemsize
                        existing_offset = existing_logits.storage_offset() * itemsize
                        still_valid = (
                            not slab_grew
                            and existing_offset >= reserved_local_end
                            and existing_offset + existing_bytes <= slab_bytes
                        )
                        if not still_valid:
                            if reserved_local_end + existing_bytes <= slab_bytes:
                                examples[logits_key] = _typed_slab_view(
                                    backing_slab,
                                    reserved_local_end,
                                    tuple(existing_logits.shape),
                                    cls.logits_dtype,
                                )
                            else:
                                examples.pop(logits_key, None)
                else:
                    logits_bytes = logits_rows * 129280 * itemsize
                    min_full_offset = overlay.logits.offsets["scratch.logits"]
                    if not external_local:
                        min_full_offset = max(min_full_offset, reserved_local_end)
                    if min_full_offset + logits_bytes <= slab_bytes:
                        logits = _typed_slab_view(
                            backing_slab, min_full_offset, (logits_rows, 129280), cls.logits_dtype
                        )
                        if not isinstance(existing_logits, torch.Tensor) or existing_logits.numel() <= logits.numel():
                            examples[logits_key] = logits
                        elif existing_logits_on_slab:
                            existing_bytes = existing_logits.numel() * itemsize
                            existing_offset = existing_logits.storage_offset() * itemsize
                            still_valid = (
                                not slab_grew
                                and existing_offset >= min_full_offset
                                and existing_offset + existing_bytes <= slab_bytes
                            )
                            if not still_valid:
                                if min_full_offset + existing_bytes <= slab_bytes:
                                    examples[logits_key] = _typed_slab_view(
                                        backing_slab,
                                        min_full_offset,
                                        tuple(existing_logits.shape),
                                        cls.logits_dtype,
                                    )
                                else:
                                    examples[logits_key] = logits
                    else:
                        if existing_logits_on_slab:
                            examples.pop(logits_key, None)
                        logits = alloc("scratch.logits", (logits_rows, 129280), cls.logits_dtype)
        else:
            local_logits = alloc("scratch.local_logits", (local_rows, vocabulary), cls.logits_dtype)
            if full_logits_rows == 0:
                logits = local_logits
            elif full_logits_rows is not None:
                logits = alloc("scratch.logits", (full_logits_rows, 129280), cls.logits_dtype)
            else:
                logits = alloc("scratch.logits", (samples, 129280), cls.logits_dtype)
        embedding = alloc("scratch.embedding", (tokens, 5120))
        engram_kwargs = {} if engram_needs_gathered else {"needs_gathered": False}
        engram = (
            EngramScratch.allocate(
                tokens, device, world=world, buffers=sub_buffers("scratch.engram"),
                **engram_kwargs,
            )
            if include_engram
            else None
        )
        from .scratch_lifetime import alias_shared_mlp_declaration

        shared_views = alias_shared_mlp_declaration(
            tokens=tokens,
            hidden_size=5120,
            intermediate_size=2304 // world,
            query=attention.query,
            attended=attention.attended,
            output=attention.output,
            examples=examples,
        )
        if shared_views is not None and all(
            name in getattr(MLPScratch, "__dataclass_fields__", {})
            for name in ("gate_up", "intermediate", "output")
        ):
            shared = MLPScratch(*shared_views)
        else:
            shared = MLPScratch.allocate(
                tokens, 5120, 2304 // world, device, buffers=sub_buffers("scratch.shared")
            )
        router_logits = alloc(f"scratch.router_logits.{experts}", (tokens, experts), torch.float32)
        router = RouterScratch.allocate(
            tokens, device, experts=experts, top_k=top_k, buffers=sub_buffers("scratch.router")
        )
        if not dp_ep:
            routed = alloc("scratch.routed", (tokens, 5120))
            partial = alloc("scratch.mlp_partial", (tokens, 5120))
        from .scratch_lifetime import (
            alias_decoder_hidden_declaration,
            alias_dp_ep_dead_scratch_slabs,
            alias_scratch_lifetime_slabs,
        )

        embedding, attention_output, mlp_output, attention_hc, ffn_hc = alias_scratch_lifetime_slabs(
            tokens=tokens,
            hidden_size=5120,
            examples=examples,
            embedding=embedding,
            attention_output=attention_output,
            mlp_output=mlp_output,
            attention_hc=attention_hc,
            ffn_hc=ffn_hc,
        )
        if dp_ep:
            # No scratch.routed / scratch.mlp_partial declaration is ever allocated
            # in DP-EP: both views point directly at the embedding backing tensor.
            embedding, routed, partial = alias_dp_ep_dead_scratch_slabs(
                tokens=tokens,
                hidden_size=5120,
                examples=examples,
                embedding=embedding,
                routed=embedding,
                mlp_partial=embedding,
            )
        hidden = alias_decoder_hidden_declaration(
            tokens=tokens,
            hidden_size=5120,
            samples=samples,
            examples=examples,
            embedding=embedding,
            dtype=torch.bfloat16,
            allocate_hidden=lambda: alloc("scratch.hidden", (samples, 5120)),
        )
        return cls(embedding, residual, engram_residual, engram, pre_mix, attn_mix, attention_hc, ffn_hc,
            attention, attention_output, shared, router_logits, router, routed, partial, mlp_output,
            hidden, local_logits, logits)



class DraftScratch(Scratch):
    """Retain BF16 proposal logits independently of FP32 target logits."""

    logits_dtype = torch.bfloat16
    _include_attention_indexer = False

    @classmethod
    def allocate(cls, *args, include_engram=False, **kwargs):
        """Allocate proposal scratch without the target-only Engram workspace.

        DSpark and DFly2 draft layers are loaded with ``draft=True`` and never
        carry Engram weights, so their PreparedLayer instances never read
        ``scratch.engram`` or ``scratch.engram_residual``. An explicit
        ``include_engram=True`` is still honored for callers that need it.
        """
        return super().allocate(*args, include_engram=include_engram, **kwargs)


def _is_dma_runtime(runtime):
    if runtime is None:
        return False
    from b12x.comm import pcie

    return isinstance(runtime, pcie.DmaAllReduce)


def _is_roce_overlap_runtime(runtime):
    return (
        runtime is not None
        and collectives._roce(runtime)
        and row_shard_surfaces(runtime)
    )


def _min_roce_overlap_tokens(device):
    # On SM121 (GB10, 273 GB/s unified memory), splitting <= 8192 chunks into two half-chunks
    # doubles W4A8 MoE weight reads per token; require >= 16384 tokens so each half is >= 8192.
    if device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 1):
        return 16384
    return 1024


def _runtime_accepts(runtime, tensor):
    if runtime is None:
        return True
    if _is_dma_runtime(runtime):
        return runtime.should_allreduce(tensor)
    if getattr(runtime, "algorithm", None) == "oneshot":
        return runtime.for_stream().should_allreduce(tensor)
    accepts = getattr(runtime, "should_allreduce", None)
    return True if accepts is None else accepts(tensor)


def _mhc_weights(weights, kind, norm):
    residual = weights.residual
    return MHCWeights(residual[f"hc_{kind}_fn"], residual[f"hc_{kind}_scale"],
                      residual[f"hc_{kind}_base"], residual[norm + ".weight"])


_mxfp8_scale_mma = pack_mxfp8_scale_mma


_CONCURRENT_INIT_COPY_INPUT: dict[type, bool] = {}
_CONCURRENT_START_COPY_INPUT: dict[type, bool] = {}


def _class_init_supports_copy_input(cls: type) -> bool:
    supported = _CONCURRENT_INIT_COPY_INPUT.get(cls)
    if supported is None:
        try:
            supported = "copy_input" in inspect.signature(cls.__init__).parameters
        except (TypeError, ValueError):
            supported = False
        _CONCURRENT_INIT_COPY_INPUT[cls] = supported
    return supported


def _class_start_supports_copy_input(cls: type) -> bool:
    supported = _CONCURRENT_START_COPY_INPUT.get(cls)
    if supported is None:
        start = getattr(cls, "start", None)
        if start is None:
            supported = False
        else:
            try:
                supported = "copy_input" in inspect.signature(start).parameters
            except (TypeError, ValueError):
                supported = False
        _CONCURRENT_START_COPY_INPUT[cls] = supported
    return supported


for _cr_cls in (
    ConcurrentAllGather,
    ConcurrentAllReduce,
    ConcurrentGatherShards,
    ConcurrentReduceScatter,
    *( (ConcurrentAllToAll,) if ConcurrentAllToAll is not None else () ),
):
    _class_init_supports_copy_input(_cr_cls)
    _class_start_supports_copy_input(_cr_cls)


def _make_concurrent(cls, collective, *, workspace, session, parallel_plans, copy_input: bool = True):
    kwargs = {"workspace": workspace, "session": session, "parallel_plans": parallel_plans}
    if isinstance(collective, PreparedMXFP8Reduce):
        return ConcurrentMXFP8Reduce(collective, **kwargs)
    if not copy_input and _class_init_supports_copy_input(cls):
        kwargs["copy_input"] = False
    return cls(collective, **kwargs)


def _register_reduction_overlap(workspace, concurrent, plan):
    reduce = concurrent.reduce
    reserve = collectives._collective_reserve_sms(getattr(reduce, "runtime", None))
    workspace.register_parallel(reduce.plan, plan, reserve_sms=reserve)
    if isinstance(concurrent, ConcurrentMXFP8Reduce):
        workspace.register_parallel(concurrent.prepared.gather.plan, plan, reserve_sms=reserve)


def _start_concurrent(collective, source, *, dependencies=(), copy_input: bool = True):
    if not copy_input and _class_start_supports_copy_input(type(collective)):
        return collective.start(source, dependencies=dependencies, copy_input=False)
    return collective.start(source, dependencies=dependencies)


@triton.jit
def _pack_ffn_shard_kernel(
    VALS, SROWS, IDS, WEIGHTS, OUT,
    V_I32: tl.constexpr,
    S_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    S_POW2: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Pack row-local MXFP8 values, UE8M0 row scales, and route IDs/weights into one gather row."""
    row = tl.program_id(0).to(tl.int64)
    out_row = OUT + row * TOTAL_I32
    val_row = VALS + row * V_I32
    for off in tl.static_range(0, V_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < V_I32
        tl.store(out_row + idx, tl.load(val_row + idx, mask=mask), mask=mask)
    s_idx = tl.arange(0, S_POW2)
    s_mask = s_idx < S_I32
    tl.store(out_row + V_I32 + s_idx, tl.load(SROWS + row * S_I32 + s_idx, mask=s_mask), mask=s_mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(out_row + V_I32 + S_I32 + k_idx, tl.load(IDS + row * K + k_idx, mask=k_mask), mask=k_mask)
    tl.store(out_row + V_I32 + S_I32 + K + k_idx, tl.load(WEIGHTS + row * K + k_idx, mask=k_mask), mask=k_mask)


@triton.jit
def _unpack_ffn_gathered_kernel(
    PACKED, VALS, SROWS, SMMA, IDS, WEIGHTS,
    V_I32: tl.constexpr,
    S_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    S_POW2: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Unpack gathered FFN rows into MXFP8 values, row scales, MMA-swizzled scales, and route tensors."""
    row = tl.program_id(0).to(tl.int64)
    in_row = PACKED + row * TOTAL_I32
    val_row = VALS + row * V_I32
    for off in tl.static_range(0, V_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < V_I32
        tl.store(val_row + idx, tl.load(in_row + idx, mask=mask), mask=mask)
    s_idx = tl.arange(0, S_POW2)
    s_mask = s_idx < S_I32
    s_val = tl.load(in_row + V_I32 + s_idx, mask=s_mask)
    tl.store(SROWS + row * S_I32 + s_idx, s_val, mask=s_mask)
    m_tile = row >> 7
    rem = row & 127
    r_outer = rem >> 5
    r_inner = rem & 31
    smma_off = ((m_tile * S_I32 + s_idx.to(tl.int64)) * 32 + r_inner) * 4 + r_outer
    tl.store(SMMA + smma_off, s_val, mask=s_mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(IDS + row * K + k_idx, tl.load(in_row + V_I32 + S_I32 + k_idx, mask=k_mask), mask=k_mask)
    tl.store(WEIGHTS + row * K + k_idx, tl.load(in_row + V_I32 + S_I32 + K + k_idx, mask=k_mask), mask=k_mask)


def _pack_ffn_shard(local_vals: torch.Tensor, local_srows: torch.Tensor,
                    route_ids: torch.Tensor, route_weights: torch.Tensor) -> torch.Tensor:
    """Pack [rows, hidden] FP8 values, [1, rows, hidden // 32] UE8M0 scales, and routes into BF16 rows."""
    rows, hidden = local_vals.shape
    top_k = route_ids.shape[1]
    v_i32 = hidden // 4
    s_i32 = hidden // 128
    total_i32 = v_i32 + s_i32 + 2 * top_k
    if not local_vals.is_cuda:
        return torch.cat(
            (
                local_vals.view(torch.uint8).view(rows, hidden).view(torch.bfloat16),
                local_srows.view(rows, hidden // 32).view(torch.bfloat16),
                route_ids.contiguous().view(torch.bfloat16),
                route_weights.contiguous().view(torch.bfloat16),
            ),
            dim=1,
        )
    out = torch.empty((rows, total_i32 * 2), dtype=torch.bfloat16, device=local_vals.device)
    torch.library.wrap_triton(_pack_ffn_shard_kernel)[(rows,)](
        local_vals.view(torch.uint8).view(rows, hidden).view(torch.int32),
        local_srows.view(rows, hidden // 32).view(torch.int32),
        route_ids,
        route_weights.view(torch.int32),
        out.view(torch.int32),
        v_i32,
        s_i32,
        top_k,
        total_i32,
        triton.next_power_of_2(s_i32),
        triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return out


def _unpack_ffn_gathered(packed_full: torch.Tensor, *, hidden: int, top_k: int):
    """Unpack gathered [rows, (hidden + hidden//32 + 8*top_k)//2] BF16 rows into FFN operands."""
    rows = packed_full.shape[0]
    if rows % 128 != 0:
        raise ValueError(f"_unpack_ffn_gathered requires rows divisible by 128, got {rows}")
    dev = packed_full.device
    v_i32 = hidden // 4
    s_i32 = hidden // 128
    total_i32 = v_i32 + s_i32 + 2 * top_k
    if not packed_full.is_cuda:
        vals_bf16_cols = hidden // 2
        scale_bf16_cols = hidden // 64
        full_vals = packed_full[:, :vals_bf16_cols].contiguous().view(torch.uint8).view(torch.float8_e4m3fn)
        full_srows_2d = packed_full[:, vals_bf16_cols:vals_bf16_cols + scale_bf16_cols].contiguous().view(torch.uint8)
        full_srows = full_srows_2d.view(1, rows, hidden // 32)
        full_smma = _mxfp8_scale_mma(full_srows_2d, hidden)
        route_words = packed_full[:, vals_bf16_cols + scale_bf16_cols:].contiguous().view(torch.int32)
        route_ids = route_words[:, :top_k].contiguous()
        route_weights = route_words[:, top_k:].contiguous().view(torch.float32)
        return full_vals, full_srows, full_smma, route_ids, route_weights
    full_vals = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=dev)
    full_srows = torch.empty((1, rows, hidden // 32), dtype=torch.uint8, device=dev)
    full_smma = torch.empty((1, rows // 128, s_i32, 32, 4, 4), dtype=torch.uint8, device=dev)
    route_ids = torch.empty((rows, top_k), dtype=torch.int32, device=dev)
    route_weights = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
    torch.library.wrap_triton(_unpack_ffn_gathered_kernel)[(rows,)](
        packed_full.view(torch.int32),
        full_vals.view(torch.uint8).view(rows, hidden).view(torch.int32),
        full_srows.view(rows, hidden // 32).view(torch.int32),
        full_smma.view(-1).view(torch.int32),
        route_ids,
        route_weights.view(torch.int32),
        v_i32,
        s_i32,
        top_k,
        total_i32,
        triton.next_power_of_2(s_i32),
        triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return full_vals, full_srows, full_smma, route_ids, route_weights


def _canonical_device(device) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


def _suffix_output_scratch(examples, capacity: int, output_world: int, device, *, dp_ep: bool = False):
    """Allocate or reuse suffix-packed decoder scratch without Engram or logits."""
    if examples is None:
        return Scratch.allocate(
            capacity, 0, output_world, device,
            local_logits_rows=0, full_logits_rows=0, include_engram=False, dp_ep=dp_ep,
        )
    output_device = _canonical_device(device)
    output_key = ("decoder.output_scratch", capacity, output_world, output_device, bool(dp_ep))
    if output_key not in examples:
        # Keep suffix declaration tensors in a dedicated sub-dict so different suffix
        # capacities share backing storage without ever aliasing encoder scratch.
        output_examples = examples.setdefault(
            ("decoder.output_scratch_examples", output_world, output_device), {}
        )
        examples[output_key] = Scratch.allocate(
            capacity, 0, output_world, output_device,
            local_logits_rows=0, full_logits_rows=0,
            examples=output_examples, include_engram=False, dp_ep=dp_ep,
        )
    return examples[output_key]


def _boundary_suffix_gather_tensors(examples, suffix_rows: int, world_size: int, device):
    """Allocate or reuse DMA row-shard suffix gather buffers at `suffix_rows`."""
    suffix_in = declaration_tensor(
        examples, "row_shard.boundary_suffix_in", (suffix_rows, 25648), torch.bfloat16, device
    )
    suffix_out = declaration_tensor(
        examples, "row_shard.boundary_suffix_out", (world_size * suffix_rows, 25648), torch.bfloat16, device
    )
    return suffix_in, suffix_out


def _cp_boundary_suffix_gather_tensors(examples, suffix_rows: int, cp_world_size: int, device):
    """Allocate or reuse CP suffix-state transport buffers as 512-column strips."""
    rows = cp_terminal_suffix_gather_rows(suffix_rows)
    shape_in = (rows, CP_SUFFIX_STATE_TRANSPORT_COLS)
    shape_out = (rows, CP_SUFFIX_STATE_TRANSPORT_COLS * cp_world_size)
    if examples is None:
        return (
            torch.zeros(shape_in, dtype=torch.bfloat16, device=device),
            torch.zeros(shape_out, dtype=torch.bfloat16, device=device),
        )
    return (
        declaration_tensor(
            examples, f"cp_ep.suffix_state_in.{cp_world_size}", shape_in, torch.bfloat16, device
        ),
        declaration_tensor(
            examples, f"cp_ep.suffix_state_out.{cp_world_size}", shape_out, torch.bfloat16, device
        ),
    )


def decoder_auxiliary_spec(rows: int, draft_config, hidden_size: int = 5120) -> tuple[tuple[int, ...], torch.dtype]:
    """Return `(shape, dtype)` for `PreparedDecoder.auxiliary` given row count and draft config."""
    if isinstance(draft_config, DFly2Config):
        return (rows, len(draft_config.target_index_layers), draft_config.index_topk), torch.int32
    layers = () if draft_config is None else draft_config.target_layers
    return (rows, len(layers) * hidden_size), torch.bfloat16


def _decoder_auxiliary_tensor(examples, shape, dtype, output_world: int, device):
    """Allocate or reuse a planning-only decoder auxiliary declaration tensor.

    `PreparedDecoder.auxiliary` is consumed only for shape/dtype/device planning
    (`components/paged_generation.py`, `components/dspark.py`), while runtime auxiliary
    tensors are created in `__call__`. Keeping declarations in a per-`(output_world,
    device)` sub-dict prevents Wide and Narrow graphs from aliasing one backing, and
    zeroing returned views preserves pre-reuse zero initialization.
    """
    if 0 in shape or examples is None:
        return torch.zeros(shape, dtype=dtype, device=device)
    aux_device = _canonical_device(device)
    aux_examples = examples.setdefault(("decoder.auxiliary_examples", output_world, aux_device), {})
    tensor = declaration_tensor(aux_examples, "decoder.auxiliary", shape, dtype, aux_device)
    tensor.zero_()
    return tensor


def _dp_ep_replicated_attention_view(layer_attention: Mapping[str, object]) -> dict[str, object] | None:
    """Zero-copy adapter exposing DP-EP's full 64-head attention weights under row-shard keys."""
    q_b = layer_attention.get("q_b")
    output = layer_attention.get("output")
    sink = layer_attention.get("sink")
    if q_b is None or output is None or sink is None:
        return None
    return {"q_b_full": q_b, "output_full": output, "sink_full": sink}


def _cp_shard_offsets(
    half_tokens: int,
    cp_rank: int,
    cp_world_size: int,
    *,
    zigzag: bool = True,
) -> tuple[int, int, int]:
    """Return ``(shard_tokens, offset_a, offset_b)`` for a CP prefill rank.

    Half A assigns rank ``r`` to ``[r * st, (r + 1) * st)``. When ``zigzag=True``,
    half B reverses rank ownership to ``[(G - 1 - r) * st, (G - r) * st)`` inside
    ``[half_tokens, 2 * half_tokens)``, balancing causal attention and DSA indexer
    work uniformly across all ``G`` ranks at every prefix length.
    """
    if type(cp_world_size) is not int or cp_world_size < 2:
        raise ValueError(f"cp_world_size must be an integer >= 2, got {cp_world_size!r}")
    if type(cp_rank) is not int or not 0 <= cp_rank < cp_world_size:
        raise ValueError(f"cp_rank ({cp_rank!r}) out of range for cp_world_size={cp_world_size}")
    if type(half_tokens) is not int or half_tokens <= 0 or half_tokens % cp_world_size != 0:
        raise ValueError(
            f"CP prefill half_tokens ({half_tokens!r}) must be a positive multiple of cp_world_size ({cp_world_size})"
        )
    st = half_tokens // cp_world_size
    s0_a = cp_rank * st
    s0_b = (cp_world_size - 1 - cp_rank) * st if zigzag else cp_rank * st
    return st, s0_a, s0_b


def _unflip_cp_gathered_columns(
    gathered_cols: torch.Tensor,
    *,
    shard_tokens: int,
    cp_world_size: int,
    half_tokens: int,
    kv_cols: int,
    reverse_ranks: bool = False,
) -> torch.Tensor:
    """Reshape column-gathered ``[st * factor, G * 512]`` into chronological ``[half_tokens, kv_cols]``."""
    factor = kv_cols // 512
    if factor == 1:
        arranged = gathered_cols.view(shard_tokens, cp_world_size, 512).permute(1, 0, 2)
    else:
        arranged = gathered_cols.view(shard_tokens, factor, cp_world_size, 512).permute(2, 0, 1, 3)
    if reverse_ranks:
        arranged = arranged.flip(0)
    return arranged.contiguous().view(half_tokens, kv_cols)


class PreparedDecoderBoundary:
    """Produce complete global KV, then optionally gather the decoder's bounded replay rows."""

    def __init__(self, index, weights, source, target, packing, pool, rotary, *, carry,
                 session, name, workspace, window_metadata, source_indices,
                 row_shard_dma=False, row_shard_roce=False, shard=None, runtime=None,
                 coordinator=None, examples=None,
                 dp_ep_cp=False, cp_world_size=1, cp_rank=0, cp_zigzag=True,
                 kv_runtime=None, total_tokens=None):
        self.packing = packing
        self.row_shard_dma = bool(row_shard_dma)
        self.row_shard_roce = bool(row_shard_roce)
        self.dp_ep_cp = bool(dp_ep_cp)
        self.cp_world_size = int(cp_world_size) if self.dp_ep_cp else 1
        self.cp_rank = int(cp_rank) if self.dp_ep_cp else 0
        self.cp_zigzag = bool(cp_zigzag) if self.dp_ep_cp else False
        if sum((self.row_shard_dma, self.row_shard_roce, self.dp_ep_cp)) > 1:
            raise ValueError("decoder boundary cannot combine DMA, RoCE, and DP-EP CP row-sharding")
        text = pool.config.text
        ratio = text["compress_ratios"][index]
        self.shard_csa1 = (self.row_shard_dma or self.dp_ep_cp) and ratio == 1
        self.norm_gather_0 = self.norm_gather_1 = None
        self.val_gather_0 = self.val_gather_1 = None
        self.cr_val_gather_0 = self.cr_val_gather_1 = None
        self.suffix_gather = None
        self.res_gather_0 = self.res_gather_1 = self.state_gather_0 = self.state_gather_1 = None
        self.norm_gather = self.res_gather = self.state_gather = None
        global_kv_source = source.attention_hc.normalized
        global_kv_row_shard = False
        if self.dp_ep_cp:
            if not self.shard_csa1:
                raise ValueError("DP-EP CP boundary requires ratio == 1 at decoder_start")
            if kv_runtime is None:
                raise ValueError("DP-EP CP boundary requires a P2P kv_runtime")
            tokens = source_indices.metadata.positions.numel() if total_tokens is None else int(total_tokens)
            h = tokens // 2
            s, s0_a, s0_b = _cp_shard_offsets(h, self.cp_rank, self.cp_world_size, zigzag=self.cp_zigzag)
            suffix_rows = 0 if packing is None else int(getattr(packing, "capacity", 0) or 0)
            if packing is not None and suffix_rows <= 0:
                raise ValueError("DP-EP CP terminal boundary requires positive packed suffix capacity")
            gather_rows = cp_terminal_suffix_gather_rows(suffix_rows) if suffix_rows > 0 else 0
            max_batch_size = getattr(kv_runtime, "max_batch_size", 0)
            if (getattr(kv_runtime, "world_size", 0) != self.cp_world_size
                    or not 0 < s <= max_batch_size
                    or (gather_rows > 0 and gather_rows > max_batch_size)
                    or getattr(kv_runtime, "heads_per_rank", 0) * getattr(kv_runtime, "query_head_dim", 0) != 512):
                raise ValueError("DP-EP CP boundary kv_runtime geometry does not match CP group")
            self.world_size = self.cp_world_size
            self.half_tokens = h
            self.shard_tokens = s
            dev = source.residual.device
            self.shard_offset_a_i64 = persistent_copy(torch.tensor([s0_a], dtype=torch.int64, device=dev))
            self.shard_offset_b_i64 = persistent_copy(torch.tensor([h + s0_b], dtype=torch.int64, device=dev))
            incoming = ((source.mlp_output[:s], source.ffn_hc.residual[:s], source.ffn_hc.post[:s], source.ffn_hc.comb[:s])
                        if carry else (source.residual[:s],))
            self.mhc = PreparedMHC(incoming, _mhc_weights(weights, "attn", "attn_norm"), source.attention_hc.rows(s),
                session=session, name=name + ".attn_hc", workspace=workspace,
                pre_mix=source.pre_mix[:s], pre_out=source.attn_mix[:s], rms_eps=text["rms_norm_eps"],
                norm_eps=text["rms_norm_eps"], hc_eps=text["hc_eps"], sinkhorn_iters=text["hc_sinkhorn_iters"]).functional()
            self.suffix_gather = None
            if suffix_rows > 0:
                suffix_in, suffix_out = _cp_boundary_suffix_gather_tensors(
                    examples, suffix_rows, self.cp_world_size, dev
                )
                self.suffix_gather = PreparedAllGather(
                    suffix_in, suffix_out, runtime=kv_runtime, session=session, coordinator=coordinator,
                    name=name + ".boundary_suffix_gather",
                ).functional(session=session)
        elif self.row_shard_dma:
            tokens = source.attention.output.shape[0]
            h = tokens // 2
            s = h // shard.world_size
            self.world_size = shard.world_size
            self.half_tokens = h
            self.shard_tokens = s
            dev = source.residual.device
            s0 = shard.rank * s
            self.shard_offset_a_i64 = persistent_copy(torch.tensor([s0], dtype=torch.int64, device=dev))
            self.shard_offset_b_i64 = persistent_copy(torch.tensor([h + s0], dtype=torch.int64, device=dev))
            incoming = ((source.mlp_output[:s], source.ffn_hc.residual[:s], source.ffn_hc.post[:s], source.ffn_hc.comb[:s])
                        if carry else (source.residual[:s],))
            self.mhc = PreparedMHC(incoming, _mhc_weights(weights, "attn", "attn_norm"), source.attention_hc.rows(s),
                session=session, name=name + ".attn_hc", workspace=workspace,
                pre_mix=source.pre_mix[:s], pre_out=source.attn_mix[:s], rms_eps=text["rms_norm_eps"],
                norm_eps=text["rms_norm_eps"], hc_eps=text["hc_eps"], sinkhorn_iters=text["hc_sinkhorn_iters"]).functional()
            if not self.shard_csa1:
                self.norm_gather_0 = PreparedGatherShards(
                    source.attention_hc.normalized[:s], source.attention_hc.normalized[:h],
                    runtime=runtime, session=session, coordinator=coordinator,
                    name=name + ".boundary_norm_gather.0").functional(session=session)
                self.norm_gather_1 = PreparedGatherShards(
                    source.attention_hc.normalized[:s], source.attention_hc.normalized[h:],
                    runtime=runtime, session=session, coordinator=coordinator,
                    name=name + ".boundary_norm_gather.1").functional(session=session)
            if packing is not None:
                suffix_rows = getattr(packing, "capacity", 128)
                suffix_in, suffix_out = _boundary_suffix_gather_tensors(
                    examples, suffix_rows, shard.world_size, dev
                )
                self.suffix_gather = PreparedChunkedGatherShards(
                    suffix_in, suffix_out, runtime=runtime, session=session, coordinator=coordinator,
                    name=name + ".boundary_suffix_gather", examples=examples).functional(session=session)
        elif self.row_shard_roce:
            tokens = source.attention.output.shape[0]
            s = tokens // shard.world_size
            self.shard_tokens = s
            incoming = ((source.mlp_output[:s], source.ffn_hc.residual[:s], source.ffn_hc.post[:s], source.ffn_hc.comb[:s])
                        if carry else (source.residual[:s],))
            self.mhc = PreparedMHC(incoming, _mhc_weights(weights, "attn", "attn_norm"), source.attention_hc.rows(s),
                session=session, name=name + ".attn_hc", workspace=workspace,
                pre_mix=source.pre_mix[:s], pre_out=source.attn_mix[:s], rms_eps=text["rms_norm_eps"],
                norm_eps=text["rms_norm_eps"], hc_eps=text["hc_eps"], sinkhorn_iters=text["hc_sinkhorn_iters"]).functional()
            if packing is None:
                # Encoder-only boundary only needs the compact compressed KV projection.
                global_kv_source = source.attention_hc.normalized[:s]
                global_kv_row_shard = True
            else:
                self.norm_gather = PreparedGatherShards(
                    source.attention_hc.normalized[:s], source.attention_hc.normalized,
                    runtime=runtime, session=session, coordinator=coordinator,
                    name=name + ".boundary_norm_gather").functional(session=session)
                self.res_gather = PreparedChunkedGatherShards(
                    source.attention_hc.residual[:s], source.attention_hc.residual,
                    runtime=runtime, session=session, coordinator=coordinator,
                    name=name + ".boundary_res_gather", examples=examples).functional(session=session)
                dev = source.residual.device
                state_in = declaration_tensor(examples, "row_shard_roce.boundary_state_in", (s, 48), torch.bfloat16, dev)
                state_out = declaration_tensor(examples, "row_shard_roce.boundary_state_out", (tokens, 48), torch.bfloat16, dev)
                self.state_gather = PreparedGatherShards(
                    state_in, state_out, runtime=runtime, session=session, coordinator=coordinator,
                    name=name + ".boundary_state_gather").functional(session=session)
        else:
            incoming = ((source.mlp_output, source.ffn_hc.residual, source.ffn_hc.post, source.ffn_hc.comb)
                        if carry else (source.residual,))
            self.mhc = PreparedMHC(incoming, _mhc_weights(weights, "attn", "attn_norm"), source.attention_hc,
                session=session, name=name + ".attn_hc", workspace=workspace,
                pre_mix=source.pre_mix, pre_out=source.attn_mix, rms_eps=text["rms_norm_eps"],
                norm_eps=text["rms_norm_eps"], hc_eps=text["hc_eps"], sinkhorn_iters=text["hc_sinkhorn_iters"]).functional()
        self.global_kv = PreparedGlobalKV(index, weights.attention, global_kv_source, source.attention,
            source_indices.metadata, pool, rotary, session=session, name=name + ".global_kv",
            indices=source_indices, examples=examples,
            proj_tokens=self.shard_tokens if self.shard_csa1 else None,
            compress_tokens=self.half_tokens if self.shard_csa1 else None,
            row_shard=global_kv_row_shard, runtime=runtime, coordinator=coordinator, workspace=workspace,
            total_tokens=total_tokens if self.dp_ep_cp else None)
        if self.dp_ep_cp:
            dev = source.residual.device
            s = self.shard_tokens
            val_in = declaration_tensor(
                examples, "cp_ep.boundary_val_in", (s, 512), torch.bfloat16, dev
            )
            val_cols_out = declaration_tensor(
                examples,
                "cp_ep.boundary_val_cols_out",
                (s, 512 * self.cp_world_size),
                torch.bfloat16,
                dev,
            )
            self.val_gather_0 = PreparedAllGather(
                val_in, val_cols_out, runtime=kv_runtime, session=session, coordinator=coordinator,
                name=name + ".boundary_val_gather.0",
            )
            self.val_gather_1 = PreparedAllGather(
                val_in, val_cols_out, runtime=kv_runtime, session=session, coordinator=coordinator,
                name=name + ".boundary_val_gather.1",
            )
            prep_plans = tuple(p for p in (
                getattr(self.mhc, "plan", None),
                getattr(getattr(self.global_kv.compressor, "project_values", None), "plan", None),
            ) if p is not None)
            kv_plans = self.global_kv.plans() if hasattr(self.global_kv, "plans") else ()
            if (isinstance(workspace, ScratchArena) and workspace.overlap
                    and not getattr(self.val_gather_0, "single", True)
                    and not getattr(self.val_gather_0, "roce", False)
                    and getattr(self.val_gather_0, "plan", None) is not None
                    and getattr(self.val_gather_1, "plan", None) is not None
                    and prep_plans and kv_plans):
                self.cr_val_gather_0 = ConcurrentAllGather(
                    self.val_gather_0, workspace=workspace, session=session, parallel_plans=prep_plans
                ).functional(session=session)
                self.cr_val_gather_1 = ConcurrentAllGather(
                    self.val_gather_1, workspace=workspace, session=session, parallel_plans=kv_plans
                ).functional(session=session)
            else:
                self.val_gather_0.functional(session=session)
                self.val_gather_1.functional(session=session)
        elif self.shard_csa1:
            dev = source.residual.device
            h, s = self.half_tokens, self.shard_tokens
            val_in = declaration_tensor(examples, "row_shard.boundary_val_in", (s, 512), torch.bfloat16, dev)
            val_out_a = declaration_tensor(examples, "row_shard.boundary_val_out_a", (h, 512), torch.bfloat16, dev)
            val_out_b = declaration_tensor(examples, "row_shard.boundary_val_out_b", (h, 512), torch.bfloat16, dev)
            self.val_gather_0 = PreparedGatherShards(
                val_in, val_out_a, runtime=runtime, session=session, coordinator=coordinator,
                name=name + ".boundary_val_gather.0")
            self.val_gather_1 = PreparedGatherShards(
                val_in, val_out_b, runtime=runtime, session=session, coordinator=coordinator,
                name=name + ".boundary_val_gather.1")
            prep_plans = tuple(p for p in (
                getattr(self.mhc, "plan", None),
                self.global_kv.compressor.project_values.plan,
            ) if p is not None)
            kv_plans = self.global_kv.plans()
            if (isinstance(workspace, ScratchArena) and workspace.overlap
                    and not self.val_gather_0.single and self.val_gather_0.dma
                    and prep_plans and kv_plans):
                self.cr_val_gather_0 = _make_concurrent(
                    ConcurrentGatherShards, self.val_gather_0, workspace=workspace, session=session,
                    parallel_plans=prep_plans, copy_input=False).functional(session=session)
                self.cr_val_gather_1 = _make_concurrent(
                    ConcurrentGatherShards, self.val_gather_1, workspace=workspace, session=session,
                    parallel_plans=kv_plans, copy_input=False).functional(session=session)
            else:
                self.val_gather_0.functional(session=session)
                self.val_gather_1.functional(session=session)
        self.indexer = None
        if packing is None:
            from hyperflare_recipes.components.mxfp4_indexer import PreparedMXFP4Indexer

            query_rows = min(source.attention.index_query.shape[0], 128)
            geometry = source_indices.compressed(self.global_kv.ratio)
            candidates = {}
            if (index == text.get("candidate_source_layer_id")
                    and source.attention.candidates.shape[0] >= query_rows):
                candidates = dict(
                    candidates_out=source.attention.candidates[:query_rows],
                    counts_out=source.attention.candidate_counts[:query_rows],
                )
            self.indexer = PreparedMXFP4Indexer(
                source.attention.index_query[:query_rows],
                source.attention.index_weights[:query_rows],
                pool.pages[f"layer{index}.index_page"],
                source_indices.metadata.token_page_table[:query_rows],
                geometry.lengths[:query_rows],
                geometry.active_width,
                source.attention.selected[:query_rows],
                page_size=128 // self.global_kv.ratio,
                session=session,
                name=name + ".index0",
                workspace=workspace,
                mode="prefill",
                examples=examples,
                **candidates,
            ).functional(session=session)
            if self.cr_val_gather_1 is not None and self.indexer.plan is not None:
                workspace.register_parallel(
                    self.val_gather_1.plan,
                    self.indexer.plan,
                    reserve_sms=collectives._collective_reserve_sms(getattr(self.val_gather_1, "runtime", None)),
                )

    def __call__(self, incoming, pre_mix, metadata, indices, indexer=None):
        suffix = None if self.packing is None else self.packing.begin(metadata)
        active_indexer = getattr(self, "indexer", None) if indexer is None else indexer
        angles_map = getattr(indices, "angles", None)
        kv_angles = None if angles_map is None else angles_map[(True, self.global_kv.ratio)]
        if getattr(self, "dp_ep_cp", False):
            pre_mix_a, pre_mix_b = pre_mix
            if len(incoming) == 8:
                inc_a = incoming[:4]
                inc_b = incoming[4:]
            else:
                inc_a = (incoming[0],)
                inc_b = (incoming[1],)
            geometry = indices.compressed(self.global_kv.ratio)
            attn_mix_a = torch.empty_like(pre_mix_a)
            r_a, p_a, c_a, norm_a_sh = self.mhc(*inc_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
            val_a_sh, _ = self.global_kv.compressor.project_shard(norm_a_sh)
            if self.cr_val_gather_0 is not None and self.cr_val_gather_1 is not None:
                p_val_a = self.cr_val_gather_0.start(val_a_sh, dependencies=(val_a_sh,))
                attn_mix_b = torch.empty_like(pre_mix_b)
                r_b, p_b, c_b, norm_b_sh = self.mhc(*inc_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                val_b_sh, _ = self.global_kv.compressor.project_shard(norm_b_sh)
                val_a_cols = self.cr_val_gather_0.finish(p_val_a, val_b_sh)
                val_a = _unflip_cp_gathered_columns(
                    val_a_cols,
                    shard_tokens=self.shard_tokens,
                    cp_world_size=self.cp_world_size,
                    half_tokens=self.half_tokens,
                    kv_cols=512,
                    reverse_ranks=False,
                )
                p_val_b = self.cr_val_gather_1.start(val_b_sh, dependencies=(val_a,))
                latent_a = self.global_kv.run_half(
                    val_a, None, active_indexer, metadata, geometry, half_idx=0, angles=kv_angles
                )
                val_b_cols = self.cr_val_gather_1.finish(p_val_b, latent_a)
                val_b = _unflip_cp_gathered_columns(
                    val_b_cols,
                    shard_tokens=self.shard_tokens,
                    cp_world_size=self.cp_world_size,
                    half_tokens=self.half_tokens,
                    kv_cols=512,
                    reverse_ranks=self.cp_zigzag,
                )
                kv_dep = self.global_kv.run_half(
                    val_b, None, active_indexer, metadata, geometry, half_idx=1, angles=kv_angles
                )
            else:
                val_a_cols = self.val_gather_0(val_a_sh)
                val_a = (
                    val_a_cols
                    if getattr(self.val_gather_0, "single", False)
                    else _unflip_cp_gathered_columns(
                        val_a_cols,
                        shard_tokens=self.shard_tokens,
                        cp_world_size=self.cp_world_size,
                        half_tokens=self.half_tokens,
                        kv_cols=512,
                        reverse_ranks=False,
                    )
                )
                attn_mix_b = torch.empty_like(pre_mix_b)
                r_b, p_b, c_b, norm_b_sh = self.mhc(*inc_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                val_b_sh, _ = self.global_kv.compressor.project_shard(norm_b_sh)
                val_b_cols = self.val_gather_1(val_b_sh, dependencies=(val_a,))
                val_b = (
                    val_b_cols
                    if getattr(self.val_gather_1, "single", False)
                    else _unflip_cp_gathered_columns(
                        val_b_cols,
                        shard_tokens=self.shard_tokens,
                        cp_world_size=self.cp_world_size,
                        half_tokens=self.half_tokens,
                        kv_cols=512,
                        reverse_ranks=self.cp_zigzag,
                    )
                )
                self.global_kv.run_half(
                    val_a, None, active_indexer, metadata, geometry, half_idx=0, angles=kv_angles
                )
                kv_dep = self.global_kv.run_half(
                    val_b, None, active_indexer, metadata, geometry, half_idx=1, angles=kv_angles
                )
            if suffix is None:
                return None, None, None
            if self.suffix_gather is None:
                raise ValueError("DP-EP CP terminal boundary requires a suffix gather channel")
            h, s = self.half_tokens, self.shard_tokens
            idx = suffix.indices
            in_a = suffix.live & (idx >= self.shard_offset_a_i64) & (idx < self.shard_offset_a_i64 + s)
            in_b = suffix.live & (idx >= self.shard_offset_b_i64) & (idx < self.shard_offset_b_i64 + s)
            loc_a = (idx - self.shard_offset_a_i64).clamp(0, s - 1)
            loc_b = (idx - self.shard_offset_b_i64).clamp(0, s - 1)

            def _select_local_i16(val_a, val_b):
                fa = val_a.contiguous().view(s, -1).view(torch.int16)
                fb = val_b.contiguous().view(s, -1).view(torch.int16)
                sa = fa.index_select(0, loc_a)
                sb = fb.index_select(0, loc_b)
                return torch.where(in_a[:, None], sa, torch.where(in_b[:, None], sb, torch.zeros_like(sa)))

            st_a = torch.cat((p_a, c_a.reshape(s, 16), attn_mix_a), dim=1)
            st_b = torch.cat((p_b, c_b.reshape(s, 16), attn_mix_b), dim=1)
            cap = idx.shape[0]
            local_suffix = torch.cat(
                (_select_local_i16(r_a, r_b), _select_local_i16(norm_a_sh, norm_b_sh),
                 _select_local_i16(st_a, st_b)),
                dim=1,
            ).view(torch.bfloat16)
            strips = CP_SUFFIX_STATE_STRIPS_PER_TOKEN
            strips_cols = strips * CP_SUFFIX_STATE_TRANSPORT_COLS
            padding = torch.zeros(
                (cap, strips_cols - CP_SUFFIX_STATE_BF16_COLS),
                dtype=torch.bfloat16,
                device=local_suffix.device,
            )
            packed = torch.cat((local_suffix, padding), dim=1).contiguous().view(
                cap * strips, CP_SUFFIX_STATE_TRANSPORT_COLS
            )
            gathered = self.suffix_gather(packed, dependencies=(kv_dep,))
            if self.cp_zigzag:
                owner = torch.where(
                    idx < h,
                    idx // s,
                    (self.cp_world_size - 1) - ((idx - h) // s),
                ).clamp(0, self.cp_world_size - 1)
            else:
                owner = torch.where(idx < h, idx // s, (idx - h) // s).clamp(
                    0, self.cp_world_size - 1
                )
            owner_index = owner.view(cap, 1, 1, 1).expand(cap, strips, 1, CP_SUFFIX_STATE_TRANSPORT_COLS)
            state_bf16 = torch.gather(
                gathered.view(cap, strips, self.cp_world_size, CP_SUFFIX_STATE_TRANSPORT_COLS),
                2,
                owner_index,
            ).reshape(cap, strips_cols)[:, :CP_SUFFIX_STATE_BF16_COLS]
            selected_i16 = torch.where(
                suffix.live[:, None], state_bf16.contiguous().view(torch.int16), 0
            )
            residual_suffix = selected_i16[:, :20480].contiguous().view(torch.bfloat16).view(cap, 4, 5120)
            norm_suffix = selected_i16[:, 20480:25600].contiguous().view(torch.bfloat16)
            state_f32 = selected_i16[:, 25600:].contiguous().view(torch.float32)
            post_suffix = state_f32[:, :4].contiguous()
            comb_suffix = state_f32[:, 4:20].contiguous().view(cap, 4, 4)
            attn_mix_suffix = state_f32[:, 20:24].contiguous()
            return suffix, (residual_suffix, post_suffix, comb_suffix, norm_suffix), attn_mix_suffix
        if getattr(self, "row_shard_dma", False):
            pre_mix_a, pre_mix_b = pre_mix
            if len(incoming) == 8:
                inc_a = incoming[:4]
                inc_b = incoming[4:]
            else:
                inc_a = (incoming[0],)
                inc_b = (incoming[1],)
            attn_mix_a = torch.empty_like(pre_mix_a)
            r_a, p_a, c_a, norm_a_sh = self.mhc(*inc_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
            geometry = indices.compressed(self.global_kv.ratio)
            if getattr(self, "shard_csa1", False):
                val_a_sh, _ = self.global_kv.compressor.project_shard(norm_a_sh)
                p_val_a = None
                if self.cr_val_gather_0 is not None:
                    p_val_a = _start_concurrent(
                        self.cr_val_gather_0, val_a_sh, dependencies=(val_a_sh,), copy_input=False)
                attn_mix_b = torch.empty_like(pre_mix_b)
                r_b, p_b, c_b, norm_b_sh = self.mhc(*inc_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                val_b_sh, _ = self.global_kv.compressor.project_shard(norm_b_sh)
                if p_val_a is not None:
                    val_a = self.cr_val_gather_0.finish(p_val_a, val_b_sh)
                    p_val_b = _start_concurrent(
                        self.cr_val_gather_1, val_b_sh, dependencies=(val_a,), copy_input=False)
                    latent_a = self.global_kv.run_half(
                        val_a, None, active_indexer, metadata, geometry, half_idx=0, angles=kv_angles)
                    val_b = self.cr_val_gather_1.finish(p_val_b, latent_a)
                else:
                    val_a = self.val_gather_0(val_a_sh)
                    val_b = self.val_gather_1(val_b_sh, dependencies=(val_a,))
                    self.global_kv.run_half(
                        val_a, None, active_indexer, metadata, geometry, half_idx=0, angles=kv_angles)
                kv_dep = self.global_kv.run_half(
                    val_b, None, active_indexer, metadata, geometry, half_idx=1, angles=kv_angles)
            else:
                attn_mix_b = torch.empty_like(pre_mix_b)
                r_b, p_b, c_b, norm_b_sh = self.mhc(*inc_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                norm_a = self.norm_gather_0(norm_a_sh)
                norm_b = self.norm_gather_1(norm_b_sh, dependencies=(norm_a,))
                normalized = torch.cat((norm_a, norm_b), dim=0)
                self.global_kv(normalized, active_indexer, metadata, geometry, angles=kv_angles)
                kv_dep = normalized
            if suffix is None:
                return None, None, None
            h, s = self.half_tokens, self.shard_tokens
            idx = suffix.indices
            in_a = suffix.live & (idx >= self.shard_offset_a_i64) & (idx < self.shard_offset_a_i64 + s)
            in_b = suffix.live & (idx >= self.shard_offset_b_i64) & (idx < self.shard_offset_b_i64 + s)
            loc_a = (idx - self.shard_offset_a_i64).clamp(0, s - 1)
            loc_b = (idx - self.shard_offset_b_i64).clamp(0, s - 1)

            def _select_local_i16(val_a, val_b):
                fa = val_a.view(s, -1).view(torch.int16)
                fb = val_b.view(s, -1).view(torch.int16)
                sa = fa.index_select(0, loc_a)
                sb = fb.index_select(0, loc_b)
                return torch.where(in_a[:, None], sa, torch.where(in_b[:, None], sb, torch.zeros_like(sa)))

            st_a = torch.cat((p_a, c_a.view(s, 16), attn_mix_a), dim=1)
            st_b = torch.cat((p_b, c_b.view(s, 16), attn_mix_b), dim=1)
            cap = idx.shape[0]
            local_suffix = torch.cat(
                (_select_local_i16(r_a, r_b), _select_local_i16(norm_a_sh, norm_b_sh), _select_local_i16(st_a, st_b)),
                dim=1,
            ).view(torch.bfloat16)
            gathered_i16 = self.suffix_gather(local_suffix, dependencies=(kv_dep,)).view(
                self.world_size, cap, 25648).view(torch.int16)
            owner = torch.where(idx < h, idx // s, (idx - h) // s).clamp(0, self.world_size - 1)
            selected_i16 = gathered_i16[owner, torch.arange(cap, device=idx.device)]
            selected_i16 = torch.where(suffix.live[:, None], selected_i16, 0)
            selected_suffix = selected_i16.view(torch.bfloat16)
            residual_suffix = selected_suffix[:, :20480].contiguous().view(cap, 4, 5120)
            norm_suffix = selected_suffix[:, 20480:25600].contiguous()
            state_f32 = selected_i16[:, 25600:].contiguous().view(torch.float32)
            post_suffix = state_f32[:, :4].contiguous()
            comb_suffix = state_f32[:, 4:20].contiguous().view(cap, 4, 4)
            attn_mix_suffix = state_f32[:, 20:24].contiguous()
            return suffix, (residual_suffix, post_suffix, comb_suffix, norm_suffix), attn_mix_suffix
        if getattr(self, "row_shard_roce", False):
            attn_mix_sh = torch.empty_like(pre_mix)
            r_sh, p_sh, c_sh, norm_sh = self.mhc(*incoming, pre_mix=pre_mix, pre_out=attn_mix_sh)
            kv_kwargs = {} if kv_angles is None else {"angles": kv_angles}
            if suffix is None:
                self.global_kv(norm_sh, active_indexer, metadata,
                    indices.compressed(self.global_kv.ratio), **kv_kwargs)
                return None, None, None
            normalized = self.norm_gather(norm_sh)
            self.global_kv(normalized, active_indexer, metadata,
                indices.compressed(self.global_kv.ratio), **kv_kwargs)
            residual = self.res_gather(r_sh)
            s = self.shard_tokens
            st_sh = torch.cat((p_sh, c_sh.view(s, 16), attn_mix_sh), dim=1).view(torch.bfloat16)
            g = self.state_gather(st_sh).view(torch.float32)
            post = g[:, :4].contiguous()
            comb = g[:, 4:20].contiguous().view(g.shape[0], 4, 4)
            attn_mix = g[:, 20:24].contiguous()
            return suffix, tuple(suffix.gather(value) for value in (residual, post, comb, normalized)), suffix.gather(attn_mix)
        attn_mix = torch.empty_like(pre_mix)
        residual, post, comb, normalized = self.mhc(*incoming, pre_mix=pre_mix, pre_out=attn_mix)
        kv_kwargs = {} if kv_angles is None else {"angles": kv_angles}
        self.global_kv(normalized, active_indexer, metadata,
            indices.compressed(self.global_kv.ratio), **kv_kwargs)
        if suffix is None:
            return None, None, None
        return suffix, tuple(suffix.gather(value) for value in (residual, post, comb, normalized)), suffix.gather(attn_mix)


def _select_page_table_rows(page_table: torch.Tensor, row_indices: torch.Tensor) -> torch.Tensor:
    """Slice rows without materializing a copy when page_table broadcasts a single request (stride(0) == 0)."""
    if page_table.stride(0) == 0:
        return page_table[:row_indices.numel()]
    return torch.index_select(page_table, 0, row_indices)


def _roce_split_mhc_max_tokens(compile_fn=None) -> int:
    """Return the RoCE decode/verify token cap for ``SplitLaggedMHC``.

    Allows up to ``SPLIT_LAGGED_MAX_TOKENS`` (at least 128) when
    ``compile_readonly_fn_sinkhorn`` accepts ``wide_grid_ctas`` for
    ``ReadOnlyFnPartial`` grid capping on low-SM GPUs; falls back to 48 tokens
    on uncapped ``b12x`` builds to avoid SM contention with the RoCE
    communication proxy.
    """
    if compile_fn is None:
        from b12x.norm.mhc import compile_readonly_fn_sinkhorn

        compile_fn = compile_readonly_fn_sinkhorn
    try:
        params = inspect.signature(compile_fn).parameters
    except (TypeError, ValueError):
        return 48
    if "wide_grid_ctas" not in params:
        return 48
    from b12x.norm.mhc import SPLIT_LAGGED_MAX_TOKENS

    return max(128, int(SPLIT_LAGGED_MAX_TOKENS))


def _split_mhc_qkv_encoded(weights, source: torch.Tensor, tokens: int, session, examples):
    """Allocate pre-quantized MXFP8 bases for ``qkv_a`` when ``attention_hc`` emits them."""
    if weights.attention is None or not isinstance(weights.attention, Mapping) or source.device.type != "cuda":
        return None
    hidden = source.shape[-1]
    if hidden % 128 != 0:
        return None
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components import sm103_projection

    if sm103_projection.is_sm103(source.device):
        return None
    qkv_weight = weights.attention.get("qkv_a")
    q_b_weight = weights.attention.get("q_b")
    if (not isinstance(qkv_weight, MXFP8LinearWeight)
            or not isinstance(getattr(qkv_weight, "weight", None), mxfp8.MXFP8Rows)
            or qkv_weight.padded_in_features != hidden):
        return None
    paired_mxfp8 = isinstance(getattr(q_b_weight, "weight", None), mxfp8.MXFP8Rows)
    use_a16_qkv = (paired_mxfp8 and tokens <= 28
                   and not getattr(session, "native_dense_activations", False))
    if use_a16_qkv:
        return None
    shapes = mxfp8.dense_rows_storage_shapes(tokens, hidden)
    vals = declaration_tensor(examples, "split_mhc.attn_vals", shapes[0], torch.float8_e4m3fn, source.device)
    srows = declaration_tensor(examples, "split_mhc.attn_srows", shapes[1], torch.uint8, source.device)
    smma = declaration_tensor(examples, "split_mhc.attn_smma", shapes[2], torch.uint8, source.device)
    return mxfp8.dense_rows_from_bases(vals, srows, smma)


def _split_mhc_shared_encoded(weights, source: torch.Tensor, tokens: int, session, examples):
    """Allocate pre-quantized MXFP8 bases for ``shared.gate_up`` when ``ffn_hc`` emits them."""
    shared = getattr(getattr(weights, "experts", None), "shared", None)
    if shared is None or source.device.type != "cuda":
        return None
    hidden = source.shape[-1]
    if hidden % 128 != 0:
        return None
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components import sm103_projection

    if sm103_projection.is_sm103(source.device):
        return None
    gate_up = getattr(shared, "gate_up", None)
    if (not isinstance(gate_up, MXFP8LinearWeight)
            or not isinstance(getattr(gate_up, "weight", None), mxfp8.MXFP8Rows)
            or gate_up.padded_in_features != hidden):
        return None
    # Match b12x SM120 A16 TC-GEMV auto thresholds so small-token / narrow-N
    # shared projections keep their faster BF16-activation GEMV path.
    use_a16_shared = (
        not getattr(session, "native_dense_activations", False)
        and (
            tokens <= 28
            or (tokens <= 32 and gate_up.out_features <= 2560)
            or (tokens <= 48 and gate_up.out_features <= 1024)
        )
    )
    if use_a16_shared:
        return None
    shapes = mxfp8.dense_rows_storage_shapes(tokens, hidden)
    vals = declaration_tensor(examples, "split_mhc.ffn_vals", shapes[0], torch.float8_e4m3fn, source.device)
    srows = declaration_tensor(examples, "split_mhc.ffn_srows", shapes[1], torch.uint8, source.device)
    smma = declaration_tensor(examples, "split_mhc.ffn_smma", shapes[2], torch.uint8, source.device)
    return mxfp8.dense_rows_from_bases(vals, srows, smma)


def _slice_encoded_bases(encoded_bases, start: int, end: int):
    """Return a zero-copy 128-row-aligned slice of pre-quantized MXFP8 activation bases."""
    if encoded_bases is None:
        return None
    if start % 128 != 0 or end % 128 != 0:
        raise ValueError(f"MXFP8 encoded base strip slice [{start}, {end}) must be 128-row aligned")
    vals, srows, smma = encoded_bases
    return (vals[start:end], srows[:, start:end], smma[:, start // 128:end // 128])


def _pad_tail_encoded_bases(encoded_bases, start: int, strip_len: int, strip_tokens: int):
    """Pad a final unaligned MXFP8 encoded-base tail to a full 128-row-aligned strip.

    The split-mHC producer quantizes the real ``tokens`` rows only, while the
    shared-expert projection is prepared for ``strip_tokens`` rows and therefore
    supplies a padded tail ``norm_s`` to match its fixed output shape. Real tail
    rows reuse the producer's FP8 values and MMA scales bit-for-bit; padding uses
    single functional ``F.pad`` kernels (one for values, one for MMA scales unless
    the source already fills the required tile count) with zero FP8 values and
    neutral UE8M0 unit scales (127), matching the producer's own padded M-tile
    tail convention. The companion row-major scales are unused by the preencoded
    shared projection (which consumes only values and MMA scales), so they stay a
    zero-copy slice of the real tail rows instead of allocating a padded copy.
    """
    if encoded_bases is None:
        return None
    if strip_tokens % 128 != 0:
        raise ValueError(
            f"padded MXFP8 shared prequant strip width {strip_tokens} must be a multiple of 128"
        )
    if start % 128 != 0:
        raise ValueError(f"MXFP8 encoded base tail start {start} must be 128-row aligned")
    if not 0 < strip_len < strip_tokens:
        raise ValueError(
            f"MXFP8 encoded base tail must be a nonempty partial strip, got {strip_len}/{strip_tokens}"
        )
    vals, srows, smma = encoded_bases
    source_tiles = (strip_len + 127) // 128
    start_tile = start // 128
    if start + strip_len > vals.shape[0] or start + strip_len > srows.shape[1]:
        raise ValueError(
            f"MXFP8 encoded bases do not cover tail slice [{start}, {start + strip_len})"
        )
    if start_tile + source_tiles > smma.shape[1]:
        raise ValueError(
            f"MXFP8 encoded MMA scales do not cover tail strip tiles [{start_tile}, {start_tile + source_tiles})"
        )
    pad_rows = strip_tokens - strip_len
    tail_vals = torch.nn.functional.pad(
        vals[start:start + strip_len].view(torch.uint8),
        (0, 0, 0, pad_rows),
        value=0,
    ).view(vals.dtype)
    tail_srows = srows[:, start:start + strip_len]
    tail_tiles = strip_tokens // 128
    if source_tiles == tail_tiles:
        tail_smma = smma[:, start_tile:start_tile + tail_tiles]
    else:
        pad_tiles = tail_tiles - source_tiles
        flat_smma = smma[:, start_tile:start_tile + source_tiles].reshape(
            smma.shape[0], source_tiles, -1
        )
        tail_smma = torch.nn.functional.pad(
            flat_smma, (0, 0, 0, pad_tiles), value=127
        ).view(smma.shape[0], tail_tiles, *smma.shape[2:])
    return (tail_vals, tail_srows, tail_smma)


def _slice_dp_ep_shared_encoded_bases(encoded_bases, start: int, strip_len: int, strip_tokens: int):
    """Return prequantized shared-expert bases for one DP-EP strip, padding a partial tail."""
    if encoded_bases is None:
        return None
    if strip_len == strip_tokens:
        return _slice_encoded_bases(encoded_bases, start, start + strip_tokens)
    return _pad_tail_encoded_bases(encoded_bases, start, strip_len, strip_tokens)


def _mean_four_streams_bf16(residual: torch.Tensor) -> torch.Tensor:
    """Return the BF16 mean across 4 hyperconnection streams matching ATen FP32 order."""
    if residual.ndim == 3 and residual.shape[1] == 4:
        return (
            ((((0.0 + residual[:, 0].float()) + residual[:, 1].float())
              + residual[:, 2].float()) + residual[:, 3].float()) * 0.25
        ).bfloat16()
    return residual.float().mean(1).bfloat16()


_DP_EP_CP_ROUTER_LIVE_GATING_MIN_ROWS = 32


def _dp_ep_cp_benchmark_live_tokens(rows: int) -> int:
    """Return the partial-fill live-row representative for DP-EP CP prefill operators."""
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise ValueError("rows must be a positive integer")
    return min(rows, max(1, (rows * 2) // 3))


def _dp_ep_cp_router_live_gating_enabled(
    mode: str,
    rows: int,
    *,
    has_live_counts: bool,
) -> bool:
    """Return whether the DP-EP CP prefill router projection enables live-row gating.

    The ``dp_ep_cp`` runtime path routes both single-channel and two-strip TBO
    prefill halves through ``_route_half``, which forwards each half's device
    live count to the projection.
    """
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise ValueError("rows must be an integer")
    return bool(
        mode == "prefill"
        and has_live_counts
        and rows >= _DP_EP_CP_ROUTER_LIVE_GATING_MIN_ROWS
    )


_DP_EP_PREFILL_TBO_MIN_TOKENS = 1024
_DP_EP_TBO_RESERVE_SMS = 8



_DP_EP_CP_MHC_LIVE_GATING_MIN_ROWS = 32


def _dp_ep_cp_mhc_benchmark_live_tokens(rows: int) -> int:
    """Return the partial-fill live-row representative for dp_ep_cp mHC tuning."""
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise ValueError("rows must be a positive integer")
    return min(rows, max(1, (rows * 2) // 3))


def _dp_ep_cp_mhc_live_gating_enabled(
    mode: str,
    rows: int,
    *,
    has_live_counts: bool,
) -> bool:
    """Return whether the dp_ep_cp prefill mHC pre/post kernels enable live gating."""
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise ValueError("rows must be an integer")
    return bool(
        mode == "prefill"
        and has_live_counts
        and rows >= _DP_EP_CP_MHC_LIVE_GATING_MIN_ROWS
    )


def _resolve_dp_ep_layer_codecs(
    *,
    mode: str,
    encoder_only: bool,
    ep_num_strips: int,
    ep_runtime,
    ep_runtime_alt,
    ep_dispatch_codec: str,
    prefill_ep_runtime,
    prefill_ep_runtime_alt,
    prefill_ep_dispatch_codec: str,
) -> tuple[object, object, str]:
    """Select base vs prefill-aliased EP runtimes preserving collective-class codec isolation.

    Prefill-only codec overrides (such as ``mxfp4`` dispatch or ``mxfp8``/``mxfp4`` combine) are
    active only on layers whose collective class and strip signature cannot pair with
    single-strip decode or split-verify waves:
    - ``EncoderOnly`` prefill graphs (``mode == "prefill" and encoder_only``), which are
      strictly isolated from ``FullMainOnly`` / ``SplitVerify`` / ``Decode`` waves.
    - Two-strip ``FullMainOnly`` prefill graphs (``mode == "prefill" and ep_num_strips > 1``),
      which never pair with single-strip decode or split-verify waves.
    - Two-strip verify/decode TBO graphs (``mode in ("decode", "verify") and
      ep_num_strips > 1``), which are isolated by the manifest ``ep_max_local_tokens`` cap
      below the two-strip threshold and share only other two-strip waves.

    Single-strip ``FullMainOnly`` prefill layers, single-strip decode/verify layers, and
    draft layers retain the base ``ep_runtime`` so ``HeteroSplit`` and ``Hetero`` waves
    always match wire codecs.
    """
    use_prefill_codec = bool(
        prefill_ep_runtime is not None
        and (
            (mode == "prefill" and (encoder_only or ep_num_strips > 1))
            or (mode in ("decode", "verify") and ep_num_strips > 1)
        )
    )
    if use_prefill_codec:
        return (
            prefill_ep_runtime,
            prefill_ep_runtime_alt if prefill_ep_runtime_alt is not None else ep_runtime_alt,
            prefill_ep_dispatch_codec,
        )
    return ep_runtime, ep_runtime_alt, ep_dispatch_codec


def _dp_ep_tbo_strip_plan(
    mode: str,
    tokens: int,
    ep_cap: int,
    *,
    dp_ep_prefill_tbo: bool,
    dp_ep_verify_tbo: bool,
    overlap_enabled: bool,
    dp_ep_verify_tbo_min_tokens: int = DP_EP_VERIFY_TBO_MIN_TOKENS,
) -> tuple[int, int, bool]:
    """Return ``(ep_strip_tokens, ep_num_strips, tbo_active)`` for a DP-EP MoE layer.

    ``dp_ep_prefill_tbo`` activates two-strip overlap on ``mode == "prefill"`` for even
    ``tokens >= 1024``. ``dp_ep_verify_tbo`` activates two-strip overlap on
    ``mode in ("decode", "verify")`` (covering packed-verify targets constructed with
    ``mode="verify"`` as well as wide ``mode="decode"`` graphs, while excluding
    ``mode="draft"``) at the configured graph width floor (default 627). Odd widths
    use a padded tail strip.
    """
    prefill_tbo_eligible = bool(
        dp_ep_prefill_tbo
        and mode == "prefill"
        and tokens >= _DP_EP_PREFILL_TBO_MIN_TOKENS
        and tokens % 2 == 0
        and overlap_enabled
    )
    verify_tbo_eligible = bool(
        dp_ep_verify_tbo
        and mode in ("decode", "verify")
        and tokens >= dp_ep_verify_tbo_min_tokens
        and overlap_enabled
    )
    tbo_eligible = prefill_tbo_eligible or verify_tbo_eligible
    strip_tokens = _choose_ep_strip_tokens(
        tokens,
        ep_cap,
        tbo_two_strip=tbo_eligible,
        tbo_min_tokens=(
            dp_ep_verify_tbo_min_tokens
            if verify_tbo_eligible
            else _DP_EP_PREFILL_TBO_MIN_TOKENS
        ),
        tbo_allow_odd=verify_tbo_eligible,
    )
    num_strips = (tokens + strip_tokens - 1) // strip_tokens
    return strip_tokens, num_strips, bool(tbo_eligible and num_strips >= 2)


def _choose_ep_strip_tokens(
    tokens: int,
    ep_cap: int,
    *,
    tbo_two_strip: bool = False,
    tbo_min_tokens: int = _DP_EP_PREFILL_TBO_MIN_TOKENS,
    tbo_allow_odd: bool = False,
) -> int:
    """Choose the per-strip local token width within ``ep_cap`` minimizing strip count.

    Uses an exact divisor when ``tokens`` divides evenly across ``ceil(tokens / ep_cap)``
    strips (zero tail padding), and otherwise returns ``ep_cap`` so execution uses
    ``ceil(tokens / ep_cap)`` strips with a single bounded padded tail strip.
    When ``tbo_two_strip`` is True and ``tokens >= tbo_min_tokens`` (and even unless
    ``tbo_allow_odd`` is True), enforces at least two strips (``<= ceil(tokens / 2)``) so
    two-batch DP-EP overlap can pipeline async combine of strip ``i`` with routing of
    strip ``i + 1`` on the single EP channel.
    """
    cap = max(1, int(ep_cap))
    if tbo_two_strip and tokens >= tbo_min_tokens and (tbo_allow_odd or tokens % 2 == 0):
        cap = min(cap, (tokens + 1) // 2)
    if tokens <= cap:
        return tokens
    min_strips = (tokens + cap - 1) // cap
    if tokens % min_strips == 0:
        return tokens // min_strips
    return cap


_DP_EP_HETERO_ENVELOPE_MIN_TOKENS = 2048
_DP_EP_SMALL_M_BENCH_TOKENS = 256
_DP_EP_HETERO_M128_BENCH_FLOOR_TOKENS = 1024
_DP_EP_M128_MIN_ROUTED_ROWS = 2048
_DP_EP_M128_ROWS_PER_EXPERT = 32


def _dp_ep_benchmark_live_tokens(
    *,
    world_size: int,
    max_local_tokens: int,
    max_ep_tokens: int,
    num_experts: int,
    top_k: int,
    mode: str,
) -> int | None:
    """Resolve the P5 ``benchmark_live_tokens`` representative for DP-EP routed experts.

    Under HeteroSplit (``max_ep_tokens >= 2048 > ep_nom_tokens``), coalescing every
    small-M decode/verify/proposal graph up to ``1024`` forces P5 to benchmark C64-class
    shapes (e.g. ``T <= 96``, ``ep_nom <= 384``) at ``6,144`` dense routed rows
    (``64`` rows/expert), locking ``dynamic_tile_m=128`` and ``csf_inline_scales=False``
    (unconditional full-expert ``mode=3`` scale expansion across all 96 experts every
    layer). Split the HeteroSplit benchmark floor at the SM120 wide-intermediate
    prequantized M128 routed-row crossover (``max(32 * num_experts, 2048)``, matching
    ``b12x.moe.fused_moe._impl._heuristic_moe_decode_config``):

    - Shapes strictly above the M128 crossover (Target ``T >= 129`` for ``E=96`` at
      world 4, C128-C1024, and wide packed prefill; Draft proposal shapes at or above
      the crossover) and exact-equality prefill graphs (the 128-token
      ``terminal_prefill`` suffix) retain the ``1024`` floor (preserving wide prefill
      gains and warm P5 cache hits).
    - Shapes strictly below the M128 crossover (Target ``T <= 96``, Draft
      ``proposal{1..32}``) and exact-equality non-prefill graphs (Target ``T=128,
      E=96, top_k=6`` where ``ep_nom * top_k == 32 * E == 3072`` on decode/verify)
      coalesce onto a single SM-saturating small-M band capped at ``256`` tokens,
      keeping ``dynamic_tile_m=64`` and inline CSF scales while adding only 2 P5
      obligations (1 Target + 1 Draft) across the full catalog.

    Exact equality is split by ``mode``: decode/verify/draft graphs share the same
    small-M obligation (and the same ``reserve_sms`` P5 key) already created by their
    ``T <= 96`` siblings, adding no cold P5 key, while prefill graphs (including the
    128-token ``terminal_prefill`` suffix) keep the existing ``1024`` mapping. This is
    a benchmark representative and obligation alignment, not a precision change.
    ``b12x`` P5 races both ``dynamic_tile_m=64`` and ``128`` even at a 256-token
    representative: ``c32``'s 15 shadowed ``E=98`` layers already mapped below the
    crossover and still selected M128 in P5, so their selection is unchanged and
    remains measured. The measured M64/M128 rows are ``214.6 + 103.1 = 317.7`` versus
    ``234.6 + 119.0 = 353.6 us`` on SM120 ``c32``.

    Returns ``None`` when ``ep_bench_target >= max_ep_tokens`` (full-capacity tuning).
    """
    for label, value in (
        ("world_size", world_size),
        ("max_local_tokens", max_local_tokens),
        ("max_ep_tokens", max_ep_tokens),
        ("num_experts", num_experts),
        ("top_k", top_k),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{label} must be a positive integer")
    if mode not in ("prefill", "decode", "verify", "draft"):
        raise ValueError("mode must be 'prefill', 'decode', 'verify', or 'draft'")

    ep_nom_tokens = world_size * max_local_tokens
    if max_ep_tokens <= ep_nom_tokens:
        return None
    if max_ep_tokens < _DP_EP_HETERO_ENVELOPE_MIN_TOKENS:
        return ep_nom_tokens

    m128_crossover_rows = max(
        _DP_EP_M128_ROWS_PER_EXPERT * num_experts,
        _DP_EP_M128_MIN_ROUTED_ROWS,
    )
    routed_rows = ep_nom_tokens * top_k
    if routed_rows > m128_crossover_rows or (
        routed_rows == m128_crossover_rows and mode == "prefill"
    ):
        ep_bench_target = min(
            max_ep_tokens,
            max(ep_nom_tokens, _DP_EP_HETERO_M128_BENCH_FLOOR_TOKENS),
        )
    else:
        small_m_cap = max(1, (m128_crossover_rows - 1) // top_k)
        ep_bench_target = min(max_ep_tokens, _DP_EP_SMALL_M_BENCH_TOKENS, small_m_cap)
    return ep_bench_target if max_ep_tokens > ep_bench_target else None


def filter_local_ep_routes(
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    *,
    rank: int | torch.Tensor,
    world_size: int,
    total_experts: int,
    layout: str = "interleaved",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map global top-k expert IDs to rank-local EP indices, masking non-local entries to -1.

    Used by dual-mode narrow graphs (``TP-Attention + EP-local-MoE``): because post-attention
    activations are already replicated across all ranks after the TP attention AllReduce, each
    rank evaluates only its resident ``total_experts // world_size`` full-width experts and
    relies on the single TP FFN AllReduce to sum routed and shared-expert partials without EP
    All-to-All traffic.

    ``rank`` may be a single-element device tensor (preferred in compiled forwards so every
    rank shares one rank-invariant Dynamo/Inductor artifact) or a Python ``int``.
    """
    if world_size <= 1:
        return route_ids, route_weights
    if total_experts % world_size != 0:
        raise ValueError(
            f"EP route filtering requires total_experts ({total_experts}) divisible by world_size ({world_size})"
        )
    if isinstance(rank, torch.Tensor):
        if rank.numel() != 1:
            raise ValueError(f"EP rank tensor must contain one element, got shape {tuple(rank.shape)}")
        rank_val = rank.to(route_ids.dtype) if rank.ndim <= 1 else rank.reshape((1,)).to(route_ids.dtype)
    else:
        if not 0 <= rank < world_size:
            raise ValueError(f"EP rank {rank} out of range for world_size {world_size}")
        rank_val = rank
    if layout == "interleaved":
        owned = (route_ids >= 0) & ((route_ids % world_size) == rank_val)
        mapped = torch.div(route_ids, world_size, rounding_mode="trunc")
    elif layout == "contiguous":
        per_rank = total_experts // world_size
        lo = rank_val * per_rank
        hi = lo + per_rank
        owned = (route_ids >= lo) & (route_ids < hi)
        mapped = route_ids - lo
    else:
        raise ValueError(f"EP expert layout must be 'interleaved' or 'contiguous', got {layout!r}")
    local_ids = torch.where(owned, mapped, -1).to(route_ids.dtype)
    local_weights = route_weights.masked_fill(~owned, 0.0)
    return local_ids, local_weights


#: Minimum token count for mHC and router live-row gating (matches ReadOnlyFnPartial and prefill_router tile_m=32).
_LAYER_MHC_LIVE_GATING_MIN_TOKENS = 32
_LAYER_ROUTER_LIVE_GATING_MIN_TOKENS = 32
#: Minimum token count for shared-MLP MXFP8 live-row gating (matches SM120 DenseGemmKernel M-tile granularity).
_LAYER_SHARED_LIVE_GATING_MIN_TOKENS = 64


def _layer_benchmark_live_tokens(rows: int) -> int:
    """Return the partial-fill live-row representative for layer operator tuning.

    Uses ``(rows * 2) // 3`` clamped to ``[1, rows]`` so buckets below 192 rows
    benchmark partial fill rather than saturating to capacity, while keeping
    ``rows >= 192`` equal to ``max(128, (rows * 2) // 3)``.
    """
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise ValueError("rows must be a positive integer")
    return min(rows, max(1, (rows * 2) // 3))


def _layer_mhc_live_gating_enabled(
    mode: str | None,
    tokens: int,
    *,
    has_live_counts: bool,
    dp_ep_cp: bool,
    row_shard_dma: bool,
    row_shard_roce: bool,
    pipelined_attn_hc: bool,
    pipelined_ffn: bool,
    pipelined_attn: object,
) -> bool:
    """Return whether PreparedLayer mHC kernels enable device live-row gating."""
    if isinstance(tokens, bool) or not isinstance(tokens, int):
        raise ValueError("tokens must be an integer")
    return bool(
        mode in ("verify", "prefill", "draft")
        and has_live_counts
        and tokens >= _LAYER_MHC_LIVE_GATING_MIN_TOKENS
        and not dp_ep_cp
        and not row_shard_dma
        and not row_shard_roce
        and not pipelined_attn_hc
        and not pipelined_ffn
        and pipelined_attn is None
    )


def _layer_router_live_gating_enabled(
    mode: str | None,
    rows: int,
    *,
    has_valid_tokens: bool,
) -> bool:
    """Return whether PreparedLayer router_projection enables device live-row gating."""
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise ValueError("rows must be an integer")
    return bool(
        mode in ("verify", "prefill", "draft")
        and has_valid_tokens
        and rows >= _LAYER_ROUTER_LIVE_GATING_MIN_TOKENS
    )


def _layer_shared_live_gating_enabled(
    mode: str | None,
    rows: int,
    *,
    has_valid_tokens: bool,
    use_concurrent_shared: bool,
) -> bool:
    """Return whether PreparedLayer shared MLP enables device live-row gating."""
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise ValueError("rows must be an integer")
    return bool(
        mode in ("verify", "prefill", "draft")
        and has_valid_tokens
        and not use_concurrent_shared
        and rows >= _LAYER_SHARED_LIVE_GATING_MIN_TOKENS
    )


#: Shared-MLP live-row gating floor for the ``dp_ep_cp`` packed-prefill branch.
#: Matches the 64-row b12x MXFP8 shared-MLP M tile and the decode-branch
#: threshold in ``_layer_shared_live_gating_enabled``; rows below 64 cannot
#: skip a whole tile, so enabling gating there only adds tuning obligations.
_DP_EP_CP_SHARED_LIVE_GATING_MIN_TOKENS = 64


def _dp_ep_cp_shared_live_kwargs(rows: int, has_valid_tokens: bool) -> dict:
    """Return ``PreparedMLP`` live-row gating kwargs for a ``dp_ep_cp`` shard.

    ``_run_dp_ep_cp`` forwards the per-half live count to ``self.shared``, so
    enabling device gating at 64 rows lets 65..191-row CP4 prefill/terminal
    buckets skip their trailing 64-row M tiles. Keep the P5 benchmark
    representative clamped to ``[1, rows]`` (``min(rows, max(1, 2/3))``) so
    those buckets tune partial fill instead of saturating at 128 rows; rows
    >= 192 keep the exact legacy ``max(128, (rows * 2) // 3)`` value.
    """
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise ValueError("rows must be a positive integer")
    if not has_valid_tokens or rows < _DP_EP_CP_SHARED_LIVE_GATING_MIN_TOKENS:
        return {}
    return {
        "live_tokens_gating": True,
        "benchmark_live_tokens": min(rows, max(1, (rows * 2) // 3)),
    }


class PreparedLayer:
    def __init__(self, index, weights, tables, scratch, metadata, pool, rotary, *, shard, mode,
                 runtime, coordinator, session, name, workspace, carry, defer_post,
                 boundary=None, replay_start=None, window_staging=None, mla_compute_mode="auto",
                 window_metadata=None, examples=None, pipelined_ffn=False, pipelined_attn_hc=False,
                 defer_mlp_b=False, defer_engram_reduce=False, pipelined_attn=None,
                 row_shard_dma=False, row_shard_roce=False, row_shard_attn=False,
                 narrow_dma_mxfp8: bool = False,
                 shard_rows=None, replicated_attention=None,
                 kv_runtime=None, engram_min_gather_chunks=1, incoming_post=None, dfly_target_layer=None,
                 shard_attention_scratch=None, window_target=None,
                 steering: LayerSteering | None = None,
                 prefill_w4a4_mx: bool = False,
                 prefill_w4a4_mx_p1_only: bool = False,
                 dp_ep_verify_w4a4_mx: bool = False,
                 dp_ep_verify_w4a4_mx_p1_only: bool = False,
                 dp_ep_verify_w4a4_mx_min_tokens: int = _DP_EP_VERIFY_W4A4_MX_MIN_TOKENS_DEFAULT,
                 draft_w4a4_mx: bool = False,
                 dp_ep: bool = False, ep_runtime=None, ep_runtime_alt=None,
                 prefill_ep_runtime=None, prefill_ep_runtime_alt=None,
                 ep_dispatch_codec: str = "mxfp8",
                 prefill_ep_dispatch_codec: str = "mxfp8",
                 ep_hetero_recv_tokens: int = 0,
                 ep_max_local_tokens: int = 0,
                 dp_ep_tbo_reserve_sms: int = _DP_EP_TBO_RESERVE_SMS,
                 dp_ep_prefill_tbo: bool = False,
                 dp_ep_verify_tbo_min_tokens: int = DP_EP_VERIFY_TBO_MIN_TOKENS,
                 dp_ep_verify_tbo: bool = False,
                 encoder_only: bool = False,
                 ep_local_only: bool = False,
                 ep_expert_layout: str = "interleaved",
                 ep_rank_tensor: torch.Tensor | None = None,
                 coexec_ep_tail: bool = False,
                 dp_ep_cp: bool = False,
                 cp_world_size: int = 1,
                 cp_rank: int = 0,
                 cp_zigzag: bool = True,
                 total_tokens: int | None = None,
                 dcp_decode: DcpDecodeContext | None = None):
        s, text = scratch, pool.config.text
        self.scratch, self.carry = s, carry
        self.metadata = metadata
        self.steering = steering
        self.dp_ep = bool(dp_ep and ep_runtime is not None and shard.world_size > 1)
        self.dp_ep_cp = bool(dp_ep_cp)
        if self.dp_ep_cp:
            if not self.dp_ep:
                raise ValueError("dp_ep_cp requires dp_ep=True with ep_runtime and world_size > 1")
            if mode != "prefill" or not encoder_only or boundary is not None:
                raise ValueError("dp_ep_cp requires encoder-only prefill without a layer boundary")
            if kv_runtime is None:
                raise ValueError("dp_ep_cp requires a P2P kv_runtime")
            if type(cp_world_size) is not int or cp_world_size < 2 or shard.world_size % cp_world_size != 0:
                raise ValueError(
                    f"dp_ep_cp cp_world_size ({cp_world_size!r}) must be >= 2 and divide world_size ({shard.world_size})"
                )
            if type(cp_rank) is not int or not 0 <= cp_rank < cp_world_size:
                raise ValueError(f"dp_ep_cp cp_rank ({cp_rank!r}) out of range for cp_world_size={cp_world_size}")
            if getattr(kv_runtime, "world_size", 0) != cp_world_size:
                raise ValueError(
                    f"dp_ep_cp kv_runtime world_size ({getattr(kv_runtime, 'world_size', None)})"
                    f" != cp_world_size ({cp_world_size})"
                )
        self.cp_world_size = int(cp_world_size) if self.dp_ep_cp else shard.world_size
        self.cp_rank = int(cp_rank) if self.dp_ep_cp else getattr(shard, "rank", 0)
        self.cp_zigzag = bool(cp_zigzag) if self.dp_ep_cp else False
        self.ep_local_only = bool(ep_local_only and not self.dp_ep and shard.world_size > 1)
        self.ep_total_experts = int(weights.experts.router.shape[0]) if self.ep_local_only else 0
        self.ep_expert_layout = ep_expert_layout
        if self.ep_local_only and (row_shard_dma or row_shard_roce):
            raise ValueError("ep_local_only narrow layers do not support row-sharded prefill")
        if self.ep_local_only:
            if not 0 <= shard.rank < shard.world_size:
                raise ValueError(f"EP rank {shard.rank} out of range for world_size {shard.world_size}")
            if self.ep_total_experts % shard.world_size != 0:
                raise ValueError(
                    f"EP route filtering requires total_experts ({self.ep_total_experts}) "
                    f"divisible by world_size ({shard.world_size})"
                )
            if ep_expert_layout not in ("interleaved", "contiguous"):
                raise ValueError(f"EP expert layout must be 'interleaved' or 'contiguous', got {ep_expert_layout!r}")
            if ep_rank_tensor is None:
                self.ep_rank_tensor = persistent_copy(
                    torch.tensor([shard.rank], dtype=torch.int32, device=s.residual.device)
                )
                record_numeric_tensor(self.ep_rank_tensor)
            else:
                if (
                    not isinstance(ep_rank_tensor, torch.Tensor)
                    or ep_rank_tensor.numel() != 1
                    or ep_rank_tensor.dtype not in (torch.int32, torch.int64)
                    or ep_rank_tensor.device != s.residual.device
                ):
                    raise ValueError("ep_rank_tensor must be a single-element int32/int64 tensor on the layer device")
                self.ep_rank_tensor = ep_rank_tensor
        else:
            self.ep_rank_tensor = None
        ep_router_kwargs = (
            dict(
                ep_world_size=shard.world_size,
                ep_layout=self.ep_expert_layout,
                ep_rank=self.ep_rank_tensor,
            )
            if (
                self.ep_local_only
                and self.ep_rank_tensor is not None
                and self.ep_rank_tensor.dtype == torch.int32
                and self.ep_rank_tensor.shape == (1,)
                and supports_route_topk_ep_local()
            )
            else {}
        )
        ep_experts_kwargs = (
            dict(
                ep_local_world_size=shard.world_size,
                ep_expert_layout=self.ep_expert_layout,
            )
            if self.ep_local_only
            else {}
        )
        self.ep_a2a = None
        self.ep_a2a_alt = None
        self.ep_strip_tokens = 0
        self.ep_num_strips = 1
        self.dp_ep_prefill_tbo = False
        self.ep_tail_live = None
        if type(ep_max_local_tokens) is not int or ep_max_local_tokens < 0:
            raise ValueError("ep_max_local_tokens must be a non-negative integer")
        if type(dp_ep_tbo_reserve_sms) is not int or not 0 <= dp_ep_tbo_reserve_sms <= 32:
            raise ValueError("dp_ep_tbo_reserve_sms must be an integer in [0, 32]")
        self.ep_max_local_tokens = int(ep_max_local_tokens)
        self.dp_ep_tbo_reserve_sms = int(dp_ep_tbo_reserve_sms)
        if self.dp_ep:
            pipelined_ffn = False
            pipelined_attn_hc = False
            if self.dp_ep_cp:
                pipelined_attn = (
                    "full"
                    if ("compressor" not in weights.attention and "index_q" not in weights.attention)
                    else "mla_wo"
                )
            else:
                pipelined_attn = None
            row_shard_dma = False
            row_shard_roce = False
            row_shard_attn = False
            defer_mlp_b = False
            defer_engram_reduce = False
            runtime = None
        self.image_mask = (torch.zeros(metadata.token_ids.shape, dtype=torch.bool, device=metadata.token_ids.device)
                           if mode == "prefill" and weights.experts.vision_correction is not None else None)
        self.boundary = boundary
        self.pipelined_ffn = bool(pipelined_ffn)
        self.pipelined_attn_hc = bool(pipelined_attn_hc)
        self.pipelined_attn = pipelined_attn
        self.defer_mlp_b = bool(defer_mlp_b)
        self.incoming_post = incoming_post
        self.row_shard_dma = bool(row_shard_dma)
        self.row_shard_roce = bool(row_shard_roce)
        self.row_shard_attn = bool(row_shard_attn) and self.row_shard_roce
        if self.row_shard_dma and self.row_shard_roce:
            raise ValueError("a layer cannot combine DMA and RoCE row-sharded prefill")
        self.world_size = shard.world_size
        tokens = (
            (metadata.positions.numel() if total_tokens is None else int(total_tokens))
            if self.dp_ep_cp
            else s.attention.output.shape[0]
        )
        h = tokens // 2
        self.half_tokens = h
        if self.dp_ep_cp:
            st, s0_a, s0_b = _cp_shard_offsets(h, self.cp_rank, self.cp_world_size, zigzag=self.cp_zigzag)
            self.shard_tokens = st
        elif self.row_shard_dma:
            self.shard_tokens = h // shard.world_size
        elif self.row_shard_roce:
            self.shard_tokens = tokens // shard.world_size
        else:
            self.shard_tokens = 0
        self.shard_rows = self.shard_offset = None
        if self.dp_ep_cp:
            if shard_rows is None:
                dev = s.residual.device
                self.shard_rows_a = persistent_copy(torch.arange(s0_a, s0_a + self.shard_tokens, dtype=torch.int64, device=dev))
                self.shard_rows_b = persistent_copy(torch.arange(h + s0_b, h + s0_b + self.shard_tokens, dtype=torch.int64, device=dev))
                self.shard_offset_a = persistent_copy(torch.tensor([s0_a], dtype=torch.int32, device=dev))
                self.shard_offset_b = persistent_copy(torch.tensor([h + s0_b], dtype=torch.int32, device=dev))
            else:
                self.shard_rows_a, self.shard_rows_b, self.shard_offset_a, self.shard_offset_b = shard_rows
        elif self.row_shard_dma:
            if shard_rows is None:
                dev = s.residual.device
                s0 = shard.rank * self.shard_tokens
                self.shard_rows_a = persistent_copy(torch.arange(s0, s0 + self.shard_tokens, dtype=torch.int64, device=dev))
                self.shard_rows_b = persistent_copy(torch.arange(h + s0, h + s0 + self.shard_tokens, dtype=torch.int64, device=dev))
                self.shard_offset_a = persistent_copy(torch.tensor([s0], dtype=torch.int32, device=dev))
                self.shard_offset_b = persistent_copy(torch.tensor([h + s0], dtype=torch.int32, device=dev))
            else:
                self.shard_rows_a, self.shard_rows_b, self.shard_offset_a, self.shard_offset_b = shard_rows
        elif self.row_shard_roce:
            self.shard_rows_a = self.shard_rows_b = self.shard_offset_a = self.shard_offset_b = None
            if shard_rows is None:
                dev = s.residual.device
                s0 = shard.rank * self.shard_tokens
                self.shard_rows = persistent_copy(torch.arange(s0, s0 + self.shard_tokens, dtype=torch.int64, device=dev))
                self.shard_offset = persistent_copy(torch.tensor([s0], dtype=torch.int32, device=dev))
            else:
                self.shard_rows, self.shard_offset = shard_rows
        else:
            self.shard_rows_a = self.shard_rows_b = self.shard_offset_a = self.shard_offset_b = None
        self.attn_quantizer_plan = None
        self.attn_local_shapes = None
        self.attn_vals_bf16_cols = 0
        self.ffn_quantizer_plan = None
        self.ffn_local_shapes = None
        self.ffn_meta_scale_cols = 0
        self.ffn_packed_gather = False
        self.ffn_vals_bf16_cols = 0
        self.ffn_top_k = 0
        self.attn_gather = None
        self.attn_gather_0 = self.attn_gather_1 = None
        self.cr_attn_gather_0 = self.cr_attn_gather_1 = None
        self.kv_gather_0 = self.kv_gather_1 = None
        self.cr_kv_gather_0 = self.cr_kv_gather_1 = None
        if self.dp_ep_cp and replicated_attention is None:
            replicated_attention = _dp_ep_replicated_attention_view(weights.attention)
            if replicated_attention is None:
                raise ValueError("dp_ep_cp requires full DP-EP attention weights (q_b, output, sink)")
        if replicated_attention is not None and not (
            (self.row_shard_dma and self.pipelined_attn in ("full", "mla_wo"))
            or (self.row_shard_roce and self.row_shard_attn)
            or self.dp_ep_cp
        ):
            raise ValueError("replicated attention weights require a row-sharded encoder layer")
        self.row_shard_attention = bool(
            (self.row_shard_dma and self.pipelined_attn in ("full", "mla_wo") and replicated_attention is not None)
            or self.dp_ep_cp
        )
        self.p2p_kv_gather = False
        self.shard_prep_plans = ()
        self.ffn_compute_plans = ()
        self.ffn_packed_0 = self.ffn_packed_1 = None
        self.cr_ffn_packed_0 = self.cr_ffn_packed_1 = None
        self.ffn_vals_gather = self.ffn_meta_gather = None
        self.ffn_vals_0 = self.ffn_vals_1 = self.ffn_meta_0 = self.ffn_meta_1 = None
        self.cr_ffn_vals_0 = self.cr_ffn_vals_1 = self.cr_ffn_meta_0 = self.cr_ffn_meta_1 = None
        engram_deferred_carry = self.row_shard_dma and weights.engram is not None and self.incoming_post is not None
        if self.pipelined_attn_hc and (not self.pipelined_ffn or (not carry and not engram_deferred_carry) or boundary is not None):
            raise ValueError("pipelined attention mHC requires a pipelined carry layer without a boundary")
        if self.pipelined_attn is not None and (not (self.pipelined_ffn or self.dp_ep_cp) or boundary is not None):
            raise ValueError("pipelined attention requires a pipelined FFN layer without a boundary")
        if self.defer_mlp_b and (not self.pipelined_ffn or (not defer_post and not self.row_shard_dma)):
            raise ValueError("deferred mlp_B overlap requires pipelined FFN with deferred post or row-sharded Engram carry")
        if self.row_shard_dma and (not self.pipelined_ffn or boundary is not None
                or self.pipelined_attn not in ("full", "mla_wo") or h % shard.world_size != 0):
            raise ValueError("DMA row-sharded prefill requires pipelined attention/FFN with divisible half-chunks")
        if self.row_shard_roce and (self.pipelined_ffn or boundary is not None
                or tokens % shard.world_size != 0):
            raise ValueError("RoCE row-sharded prefill requires serial execution without a boundary and divisible chunks")
        self.engram = None
        if weights.engram is not None:
            engram_row_shard_indices = None
            if self.dp_ep_cp:
                engram_row_shard = None
                engram_row_shard_indices = torch.cat((self.shard_rows_a, self.shard_rows_b), dim=0)
            elif self.row_shard_dma:
                engram_row_shard = (shard.rank, h, self.shard_tokens)
            elif self.row_shard_roce:
                engram_row_shard = (shard.rank, self.shard_tokens)
            else:
                engram_row_shard = None
            self.engram = PreparedEngram(index, weights.engram, tables, s.residual, s.engram_residual,
                metadata, pool,
                scratch=s.engram, session=session, name=name + ".engram", workspace=workspace,
                runtime=None if self.dp_ep else runtime, coordinator=coordinator, examples=examples,
                defer_reduce_functional=defer_engram_reduce, row_shard=engram_row_shard,
                row_shard_indices=engram_row_shard_indices,
                min_gather_chunks=engram_min_gather_chunks)
            if (self.row_shard_dma or self.row_shard_roce) and self.engram.row_shard is None:
                raise ValueError("row-sharded prefill requires full-projection Engram gather")
        source = s.engram_residual if self.engram is not None else s.residual
        options = dict(rms_eps=text["rms_norm_eps"], norm_eps=text["rms_norm_eps"], hc_eps=text["hc_eps"],
                       sinkhorn_iters=text["hc_sinkhorn_iters"])
        from b12x.norm.mhc import compile_readonly_fn_sinkhorn, supports_split_lagged

        self.split_mhc = (
            mode in ("decode", "verify", "draft")
            and not self.dp_ep_cp
            and not self.pipelined_ffn
            and not self.pipelined_attn_hc
            and self.pipelined_attn is None
            and not self.row_shard_roce
            and boundary is None
            and (runtime is not None or self.dp_ep)
            and shard.world_size > 1
            and isinstance(workspace, ScratchArena)
            and workspace.overlap
            and (
                self.dp_ep
                or not collectives._roce(runtime)
                or tokens <= _roce_split_mhc_max_tokens(compile_readonly_fn_sinkhorn)
            )
            and supports_split_lagged(
                source.device, tokens, source.shape[-1], weights.residual["attn_norm.weight"].dtype)
            and supports_split_lagged(
                source.device, tokens, source.shape[-1], weights.residual["ffn_norm.weight"].dtype)
        )
        self.attn_fused_mhc = None
        self.ffn_fused_mhc = None
        self.shared_uses_prequant = False
        self.ep_uses_prequant = False
        self.defer_mlp_reduce = False
        self.fused_mhc_runtime = None
        has_live_counts = getattr(metadata, "live_counts", None) is not None
        mhc_live_base = _layer_mhc_live_gating_enabled(
            mode,
            tokens,
            has_live_counts=has_live_counts,
            dp_ep_cp=self.dp_ep_cp,
            row_shard_dma=self.row_shard_dma,
            row_shard_roce=self.row_shard_roce,
            pipelined_attn_hc=self.pipelined_attn_hc,
            pipelined_ffn=self.pipelined_ffn,
            pipelined_attn=self.pipelined_attn,
        )
        mhc_live_enabled = bool(mhc_live_base and not self.split_mhc)
        split_mhc_live_enabled = bool(
            mhc_live_base and self.split_mhc and supports_split_lagged_live_tokens()
        )
        mhc_live_kwargs = (
            {
                "live_tokens_gating": True,
                "benchmark_live_tokens": _layer_benchmark_live_tokens(tokens),
            }
            if mhc_live_enabled
            else {}
        )
        split_mhc_live_kwargs = (
            {"live_tokens_gating": True} if split_mhc_live_enabled else {}
        )
        attn_qkv_encoded = None
        cp_mhc_live_enabled = bool(
            self.dp_ep_cp
            and _dp_ep_cp_mhc_live_gating_enabled(
                mode, self.shard_tokens, has_live_counts=has_live_counts
            )
        )
        cp_mhc_live_kwargs = (
            {
                "live_tokens_gating": True,
                "benchmark_live_tokens": _dp_ep_cp_mhc_benchmark_live_tokens(self.shard_tokens),
            }
            if cp_mhc_live_enabled
            else {}
        )
        if self.dp_ep_cp or self.row_shard_dma or self.row_shard_roce:
            st = self.shard_tokens
            attn_incoming = ((s.mlp_output[:st], s.ffn_hc.residual[:st], s.ffn_hc.post[:st], s.ffn_hc.comb[:st])
                             if carry else (source[:st],))
            self.attention_hc = PreparedMHC(
                attn_incoming, _mhc_weights(weights, "attn", "attn_norm"), s.attention_hc.rows(st),
                session=session, name=name + ".attn_hc", workspace=workspace,
                pre_mix=s.pre_mix[:st], pre_out=s.attn_mix[:st], **cp_mhc_live_kwargs, **options)
        elif self.pipelined_attn_hc or self.pipelined_attn == "full":
            attn_incoming = ((s.mlp_output[:h], s.ffn_hc.residual[:h], s.ffn_hc.post[:h], s.ffn_hc.comb[:h])
                             if carry else (source[:h],))
            self.attention_hc = PreparedMHC(
                attn_incoming, _mhc_weights(weights, "attn", "attn_norm"), s.attention_hc.rows(h),
                session=session, name=name + ".attn_hc", workspace=workspace,
                pre_mix=s.pre_mix[:h], pre_out=s.attn_mix[:h], **options)
        elif self.split_mhc:
            incoming = ((s.mlp_output, s.ffn_hc.residual, s.ffn_hc.post, s.ffn_hc.comb) if carry else (source,))
            attn_qkv_encoded = _split_mhc_qkv_encoded(weights, source, tokens, session, examples)
            fused_attn_kwargs = {"emit_mxfp8": True} if attn_qkv_encoded is not None else {}
            split_attn_kwargs = (
                {"emit_mxfp8": True, "emit_mxfp8_mma": True} if attn_qkv_encoded is not None else {}
            )
            self.attention_hc = SplitLaggedMHC(
                incoming, _mhc_weights(weights, "attn", "attn_norm"),
                session=session, workspace=workspace, **split_attn_kwargs, **split_mhc_live_kwargs, **options)
            if carry and not self.dp_ep and PreparedFusedMhcAllReducePostYNorm.fits(
                runtime, tokens, source.shape[-1], weights.residual["attn_norm.weight"].dtype,
                device=source.device,
            ):
                self.attn_fused_mhc = PreparedFusedMhcAllReducePostYNorm(
                    incoming, _mhc_weights(weights, "attn", "attn_norm"),
                    runtime=runtime, session=session, norm_eps=text["rms_norm_eps"],
                    has_addend=True, release_dependents=True, **fused_attn_kwargs,
                )
        else:
            incoming = ((s.mlp_output, s.ffn_hc.residual, s.ffn_hc.post, s.ffn_hc.comb) if carry else (source,))
            self.attention_hc = None if boundary is not None else PreparedMHC(
                incoming, _mhc_weights(weights, "attn", "attn_norm"), s.attention_hc,
                session=session, name=name + ".attn_hc", workspace=workspace, pre_mix=s.pre_mix, pre_out=s.attn_mix,
                **mhc_live_kwargs, **options)
        attn_gather_in = None
        attn_gather_out = None
        if self.row_shard_dma and self.pipelined_attn == "full" and not self.row_shard_attention:
            st = self.shard_tokens
            dev = s.attention_hc.normalized.device
            hidden = s.attention_hc.normalized.shape[1]
            if dev.type == "cuda" and st % 128 == 0 and h % 128 == 0 and h > 28 and hidden % 128 == 0:
                from b12x.gemm.blockscaled import MXFP8LinearWeight
                from b12x.quantization import mxfp8
                from hyperflare_recipes.components import sm103_projection

                qkv_weight = weights.attention["qkv_a"]
                if (not sm103_projection.is_sm103(dev)
                        and isinstance(qkv_weight, MXFP8LinearWeight)
                        and qkv_weight.padded_in_features == hidden):
                    local_shapes = mxfp8.dense_rows_storage_shapes(st, hidden)
                    full_shapes = mxfp8.dense_rows_storage_shapes(h, hidden)
                    local_vals = declaration_tensor(examples, "row_shard.attn_local_vals", local_shapes[0], torch.float8_e4m3fn, dev)
                    local_srows = declaration_tensor(examples, "row_shard.attn_local_srows", local_shapes[1], torch.uint8, dev)
                    local_smma = declaration_tensor(examples, "row_shard.attn_local_smma", local_shapes[2], torch.uint8, dev)
                    full_vals = declaration_tensor(examples, "row_shard.attn_full_vals", full_shapes[0], torch.float8_e4m3fn, dev)
                    full_srows = declaration_tensor(examples, "row_shard.attn_full_srows", full_shapes[1], torch.uint8, dev)
                    full_smma = declaration_tensor(examples, "row_shard.attn_full_smma", full_shapes[2], torch.uint8, dev)
                    vals_bf16_cols = hidden // 2
                    scale_bf16_cols = local_srows.view(st, -1).view(torch.bfloat16).shape[1]
                    local_packed = declaration_tensor(examples, "row_shard.attn_local_packed",
                                                      (st, vals_bf16_cols + scale_bf16_cols), torch.bfloat16, dev)
                    full_packed = declaration_tensor(examples, "row_shard.attn_full_packed",
                                                     (h, vals_bf16_cols + scale_bf16_cols), torch.bfloat16, dev)
                    if PreparedGatherShards.fits(runtime, local_packed, full_packed):
                        local_encoded = mxfp8.dense_rows_from_bases(local_vals, local_srows, local_smma)
                        full_encoded = mxfp8.dense_rows_from_bases(full_vals, full_srows, full_smma)
                        self.attn_local_shapes = local_shapes
                        self.attn_vals_bf16_cols = vals_bf16_cols
                        # Match PreparedAttention's qkv_a min_amax=1e-4 so shard quantization is bit-exact.
                        src_attn_norm = s.attention_hc.normalized[:st]
                        self.attn_quantizer_plan = mxfp8.plan(mxfp8.query_from_call(
                            src_attn_norm, local_encoded.values, local_encoded.scale_rows,
                            local_encoded.scale_mma, min_amax=1e-4))
                        declare(session, (self.attn_quantizer_plan.request(
                            name=name + ".attn_quant",
                            prepare_call=lambda state, src=src_attn_norm, enc=local_encoded: PreparedCall(
                                run=lambda: state.run(src, enc.values, enc.scale_rows, enc.scale_mma))),))
                        attn_qkv_encoded = full_encoded
                        attn_gather_in = local_packed
                        attn_gather_out = full_packed
        if self.row_shard_attn:
            st = self.shard_tokens
            attn_source = s.attention_hc.normalized[:st]
            attn_scratch = (shard_attention_scratch if shard_attention_scratch is not None
                            else AttentionScratch.allocate(tokens, shard.world_size, s.residual.device,
                                                           shard_rows=st, examples=examples))
            attn_window_target = (window_target if window_target is not None
                                  else declaration_tensor(examples, "row_shard_roce.window_full",
                                                          (tokens, 512), torch.bfloat16, s.residual.device))
            self.attention = PreparedAttention(index, weights.attention, attn_source, attn_scratch,
                metadata, pool, rotary, mode=mode, world=shard.world_size,
                session=session, name=name + ".attention", workspace=workspace, replay_start=replay_start,
                window_staging=window_staging, mla_compute_mode=mla_compute_mode,
                window_metadata=window_metadata, examples=examples,
                replicated_weights=replicated_attention,
                shard_rows=self.shard_rows, window_target=attn_window_target,
                runtime=runtime, coordinator=coordinator)
        else:
            self.attention = PreparedAttention(index, weights.attention, s.attention_hc.normalized, s.attention,
                metadata, pool, rotary, mode=mode, world=1 if self.dp_ep else shard.world_size,
                session=session, name=name + ".attention", workspace=workspace, replay_start=replay_start,
                window_staging=window_staging, mla_compute_mode=mla_compute_mode,
                window_metadata=window_metadata, examples=examples, pipelined_mode=self.pipelined_attn,
                qkv_encoded=attn_qkv_encoded,
                shard_tokens=self.shard_tokens if self.row_shard_attention else None,
                replicated_weights=replicated_attention if self.row_shard_attention else None,
                dfly_target_layer=dfly_target_layer,
                total_tokens=tokens if self.dp_ep_cp else None,
                dcp_decode=dcp_decode)
        if self.dp_ep_cp:
            st = self.shard_tokens
            self.attention_reduce = None
            self.att_reduce_0 = self.att_reduce_1 = self.mlp_reduce_0 = self.mlp_reduce_1 = None
            self.cr_att_0 = self.cr_att_1 = self.cr_mlp_0 = self.cr_mlp_1 = None
            kv_cols = self.attention.kv_pack_cols
            kv_factor = kv_cols // 512
            kv_rows = st * kv_factor
            if (kv_cols % 512 != 0
                    or not 0 < kv_rows <= getattr(kv_runtime, "max_batch_size", 0)
                    or getattr(kv_runtime, "heads_per_rank", 0) * getattr(kv_runtime, "query_head_dim", 0) != 512):
                raise ValueError(
                    f"dp_ep_cp kv_runtime geometry does not fit layer {index} "
                    f"(kv_rows={kv_rows}, kv_cols={kv_cols})"
                )
            self.p2p_kv_gather = True
            dev = s.attention.window_values.device
            kv_in = (
                s.attention.window_values[:st]
                if kv_factor == 1
                else declaration_tensor(
                    examples, "cp_ep.kv_p2p_in", (kv_rows, 512), torch.bfloat16, dev
                )
            )
            kv_cols_out = declaration_tensor(
                examples,
                "cp_ep.kv_cols_out",
                (kv_rows, 512 * self.cp_world_size),
                torch.bfloat16,
                dev,
            )
            self.kv_gather_0 = PreparedAllGather(
                kv_in, kv_cols_out,
                runtime=kv_runtime, coordinator=coordinator, session=session, name=name + ".kv_gather.0")
            self.kv_gather_1 = PreparedAllGather(
                kv_in, kv_cols_out,
                runtime=kv_runtime, coordinator=coordinator, session=session, name=name + ".kv_gather.1")
            ffn_hc_scratch = s.ffn_hc.rows(st)
            self.ffn_hc = PreparedMHC(
                (s.attention.output[:st], s.attention_hc.residual[:st], s.attention_hc.post[:st], s.attention_hc.comb[:st]),
                _mhc_weights(weights, "ffn", "ffn_norm"), ffn_hc_scratch,
                session=session, name=name + ".ffn_hc", workspace=workspace,
                pre_mix=s.attn_mix[:st], pre_out=s.pre_mix[:st], **cp_mhc_live_kwargs, **options)
            attn_plans = self.attention.plans() if hasattr(self.attention, "plans") else ()
            cp_kv_parallel_0 = tuple(p for p in (*attn_plans, getattr(self.attention_hc, "plan", None)) if p is not None)
            cp_kv_parallel_1 = tuple(p for p in (*attn_plans, getattr(self.ffn_hc, "plan", None)) if p is not None)
            if (isinstance(workspace, ScratchArena) and workspace.overlap
                    and not getattr(self.kv_gather_0, "single", True)
                    and not getattr(self.kv_gather_0, "roce", False)
                    and getattr(self.kv_gather_0, "plan", None) is not None
                    and getattr(self.kv_gather_1, "plan", None) is not None
                    and cp_kv_parallel_0 and cp_kv_parallel_1):
                self.cr_kv_gather_0 = ConcurrentAllGather(
                    self.kv_gather_0, workspace=workspace, session=session, parallel_plans=cp_kv_parallel_0
                )
                self.cr_kv_gather_1 = ConcurrentAllGather(
                    self.kv_gather_1, workspace=workspace, session=session, parallel_plans=cp_kv_parallel_1
                )
            self.has_valid_tokens = getattr(metadata, "live_counts", None) is not None
            self.ep_strip_tokens = st
            self.ep_num_strips = 1
            router_norm = ffn_hc_scratch.normalized
            router_logits_buf = s.router_logits[:st]
            router_scratch = s.router.rows(st)
            router_image_mask = None if self.image_mask is None else self.image_mask[:st]
            router_live_kwargs = (
                {
                    "live_tokens_gating": True,
                    "benchmark_live_tokens": _dp_ep_cp_benchmark_live_tokens(st),
                }
                if _dp_ep_cp_router_live_gating_enabled(
                    mode,
                    st,
                    has_live_counts=self.has_valid_tokens,
                )
                else {}
            )
            self.router_projection = UnquantizedProjection(
                router_norm, weights.experts.router, router_logits_buf,
                session=session, name=name + ".router", **router_live_kwargs)
            self.router = PreparedRouter(
                router_logits_buf, router_scratch, session=session, name=name + ".topk",
                score_func=text["scoring_func"], renormalize=text["norm_topk_prob"],
                routed_scaling_factor=text["routed_scaling_factor"], correction_bias=weights.experts.correction,
                image_correction_bias=weights.experts.vision_correction if self.image_mask is not None else None,
                image_mask=router_image_mask,
                num_valid_tokens=metadata.live_counts[:1] if self.has_valid_tokens else None,
                **ep_router_kwargs)
            selected_ep_runtime, selected_ep_runtime_alt, selected_ep_dispatch_codec = (
                _resolve_dp_ep_layer_codecs(
                    mode=mode,
                    encoder_only=True,
                    ep_num_strips=2 if dp_ep_prefill_tbo else 1,
                    ep_runtime=ep_runtime,
                    ep_runtime_alt=ep_runtime_alt,
                    ep_dispatch_codec=ep_dispatch_codec,
                    prefill_ep_runtime=prefill_ep_runtime,
                    prefill_ep_runtime_alt=prefill_ep_runtime_alt,
                    prefill_ep_dispatch_codec=prefill_ep_dispatch_codec,
                )
            )
            strip_runtime_cap = ep_runtime_max_local_tokens(selected_ep_runtime)
            if st > strip_runtime_cap:
                raise ValueError(
                    f"dp_ep_cp shard_tokens ({st}) exceed EP runtime capacity ({strip_runtime_cap})"
                )
            overlap_enabled = bool(isinstance(workspace, ScratchArena) and workspace.overlap)
            use_dual_channel_tbo = bool(
                dp_ep_prefill_tbo
                and overlap_enabled
                and selected_ep_runtime_alt is not None
                and st <= ep_runtime_max_local_tokens(selected_ep_runtime_alt)
            )
            self.dp_ep_prefill_tbo = use_dual_channel_tbo
            if use_dual_channel_tbo:
                strip_runtime_cap = min(
                    strip_runtime_cap, ep_runtime_max_local_tokens(selected_ep_runtime_alt)
                )
            resolved_max_ep_tokens = (
                min(ep_hetero_recv_tokens, shard.world_size * strip_runtime_cap)
                if ep_hetero_recv_tokens > 0
                else None
            )
            shadow_map = getattr(weights.experts, "shadow_local_expert_id", None)
            if (
                shadow_map is not None
                and getattr(selected_ep_runtime, "local_experts", 0) > 0
                and getattr(weights.experts.experts, "num_experts", None) is not None
                and int(weights.experts.experts.num_experts) <= int(selected_ep_runtime.local_experts)
            ):
                raise ValueError(
                    f"EP shadow map requires weights.experts.experts.num_experts "
                    f"({weights.experts.experts.num_experts}) > runtime.local_experts "
                    f"({selected_ep_runtime.local_experts})"
                )
            self.ep_a2a = PreparedEpAllToAll(
                selected_ep_runtime,
                max_local_tokens=st,
                hidden_size=source.shape[-1],
                topk=router_scratch.ids.shape[1],
                dispatch_codec=selected_ep_dispatch_codec,
                has_addend=True,
                max_ep_tokens=resolved_max_ep_tokens,
                shadow_local_expert_id=shadow_map,
                session=session,
                workspace=workspace,
            )
            if use_dual_channel_tbo:
                self.ep_a2a_alt = PreparedEpAllToAll(
                    selected_ep_runtime_alt,
                    max_local_tokens=st,
                    hidden_size=source.shape[-1],
                    topk=router_scratch.ids.shape[1],
                    dispatch_codec=selected_ep_dispatch_codec,
                    has_addend=True,
                    max_ep_tokens=resolved_max_ep_tokens,
                    shadow_local_expert_id=shadow_map,
                    session=session,
                    workspace=workspace,
                )
            ep_source = self.ep_a2a.ep_values
            ep_scales = self.ep_a2a.ep_scales if self.ep_a2a.uses_prequantized_scales else None
            ep_ids = self.ep_a2a.ep_topk_ids
            ep_weights = self.ep_a2a.ep_topk_weights
            ep_routed = declaration_tensor(
                examples,
                "dp_ep.routed",
                (self.ep_a2a.max_ep_tokens, source.shape[-1]),
                source.dtype,
                source.device,
            )
            ep_benchmark_live_tokens = _dp_ep_benchmark_live_tokens(
                world_size=self.ep_a2a.world_size,
                max_local_tokens=self.ep_a2a.max_local_tokens,
                max_ep_tokens=self.ep_a2a.max_ep_tokens,
                num_experts=weights.experts.experts.num_experts,
                top_k=int(router_scratch.ids.shape[1]),
                mode=mode,
            )
            tbo_reserve_sms = self.dp_ep_tbo_reserve_sms if self.ep_a2a_alt is not None else 0
            prefill_w4a4_active = bool(
                prefill_w4a4_mx and (st >= 512 or selected_ep_dispatch_codec == "mxfp4")
            )
            w4a4_kwargs = (
                {
                    "w4a4_mx_activations": True,
                    "w4a4_mx_p1_only": bool(prefill_w4a4_mx_p1_only),
                }
                if prefill_w4a4_active
                else {}
            )
            ep_bench_density_kwargs = (
                {
                    "benchmark_ep_world_size": self.ep_a2a.world_size,
                    "benchmark_ep_layout": self.ep_expert_layout,
                }
                if self.ep_a2a.world_size > 1
                else {}
            )
            self.experts = PreparedRoutedExperts(
                ep_source,
                weights.experts.experts,
                ep_ids,
                ep_weights,
                ep_routed,
                session=session,
                name=name + ".experts",
                workspace=workspace,
                reserve_sms=tbo_reserve_sms,
                a_scales=ep_scales,
                benchmark_live_tokens=ep_benchmark_live_tokens,
                **ep_bench_density_kwargs,
                **w4a4_kwargs,
            )
            shared_scratch = s.shared.rows(st)
            shared_live_kwargs = _dp_ep_cp_shared_live_kwargs(st, self.has_valid_tokens)
            self.shared = PreparedMLP(
                ffn_hc_scratch.normalized, weights.experts.shared, shared_scratch.gate_up,
                shared_scratch.intermediate, shared_scratch.output, session=session, name=name + ".shared",
                workspace=workspace, swiglu_limit=text["swiglu_limit"], round_silu=False, activation_mode="auto",
                **shared_live_kwargs)
            self.concurrent_shared = None
            self.mlp_reduce = None
            self.post = None if defer_post else PreparedMHCPost(
                s.mlp_output[:st], ffn_hc_scratch.residual, ffn_hc_scratch.post, ffn_hc_scratch.comb,
                s.residual[:st], session=session, name=name + ".post",
                live_tokens_gating=cp_mhc_live_enabled)
        elif self.row_shard_dma:
            st = self.shard_tokens
            self.attention_reduce = None
            if self.row_shard_attention:
                self.att_reduce_0 = self.att_reduce_1 = None
                self.cr_att_0 = self.cr_att_1 = None
                kv_cols = self.attention.kv_pack_cols
                kv_factor = kv_cols // 512
                self.p2p_kv_gather = bool(
                    self.pipelined_attn in ("full", "mla_wo")
                    and self.pipelined_attn_hc
                    and kv_runtime is not None
                    and kv_cols % 512 == 0
                    and 0 < st * kv_factor <= getattr(kv_runtime, "max_batch_size", 0)
                    and getattr(kv_runtime, "heads_per_rank", 0) * getattr(kv_runtime, "query_head_dim", 0) == 512
                )
                if self.p2p_kv_gather:
                    kv_rows = st * kv_factor
                    dev = s.attention.window_values.device
                    kv_in = (
                        s.attention.window_values[:st] if kv_factor == 1
                        else declaration_tensor(examples, f"row_shard.kv_p2p_in.{kv_factor}",
                                                (kv_rows, 512), torch.bfloat16, dev)
                    )
                    kv_cols_out = declaration_tensor(
                        examples, f"row_shard.kv_cols_out.{kv_factor}",
                        (kv_rows, 512 * shard.world_size), torch.bfloat16, dev)
                    self.kv_gather_0 = PreparedAllGather(
                        kv_in, kv_cols_out,
                        runtime=kv_runtime, coordinator=coordinator, session=session, name=name + ".kv_gather.0")
                    self.kv_gather_1 = PreparedAllGather(
                        kv_in, kv_cols_out,
                        runtime=kv_runtime, coordinator=coordinator, session=session, name=name + ".kv_gather.1")
                else:
                    if kv_cols == 512:
                        kv_in = s.attention.window_values[:st]
                        kv_out_a = s.attention.window_values[:h]
                        kv_out_b = s.attention.window_values[h:]
                    else:
                        dev = s.attention.window_values.device
                        kv_in = declaration_tensor(examples, f"row_shard.kv_pack_in.{kv_cols}",
                                                   (st, kv_cols), torch.bfloat16, dev)
                        kv_out_a = declaration_tensor(examples, f"row_shard.kv_pack_out_a.{kv_cols}",
                                                      (h, kv_cols), torch.bfloat16, dev)
                        kv_out_b = declaration_tensor(examples, f"row_shard.kv_pack_out_b.{kv_cols}",
                                                      (h, kv_cols), torch.bfloat16, dev)
                    self.kv_gather_0 = PreparedGatherShards(
                        kv_in, kv_out_a,
                        runtime=runtime, coordinator=coordinator, session=session, name=name + ".kv_gather.0")
                    self.kv_gather_1 = PreparedGatherShards(
                        kv_in, kv_out_b,
                        runtime=runtime, coordinator=coordinator, session=session, name=name + ".kv_gather.1")
            else:
                self.attn_gather_0 = PreparedGatherShards(
                    s.attention_hc.normalized[:st] if attn_gather_in is None else attn_gather_in,
                    s.attention_hc.normalized[:h] if attn_gather_out is None else attn_gather_out,
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".attn_gather.0")
                self.attn_gather_1 = PreparedGatherShards(
                    s.attention_hc.normalized[:st] if attn_gather_in is None else attn_gather_in,
                    s.attention_hc.normalized[h:] if attn_gather_out is None else attn_gather_out,
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".attn_gather.1")
                self.att_reduce_0 = PreparedReduceScatter(
                    s.attention.output[:h], s.attention_output[:st],
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".attention_rs.0")
                self.att_reduce_1 = PreparedReduceScatter(
                    s.attention.output[h:], s.attention_output[:st],
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".attention_rs.1")
            ffn_hc_scratch = s.ffn_hc.rows(st)
            self.ffn_hc = PreparedMHC((s.attention_output[:st], s.attention_hc.residual[:st],
                s.attention_hc.post[:st], s.attention_hc.comb[:st]),
                _mhc_weights(weights, "ffn", "ffn_norm"), ffn_hc_scratch, session=session,
                name=name + ".ffn_hc", workspace=workspace,
                pre_mix=s.attn_mix[:st], pre_out=s.pre_mix[:st], **options)
            self.router_projection = UnquantizedProjection(ffn_hc_scratch.normalized, weights.experts.router,
                s.router_logits[:st], session=session, name=name + ".router")
            router_scratch = s.router.rows(st)
            self.router = PreparedRouter(s.router_logits[:st], router_scratch, session=session, name=name + ".topk",
                score_func=text["scoring_func"], renormalize=text["norm_topk_prob"],
                routed_scaling_factor=text["routed_scaling_factor"], correction_bias=weights.experts.correction,
                image_correction_bias=weights.experts.vision_correction if self.image_mask is not None else None,
                image_mask=None if self.image_mask is None else self.image_mask[:st],
                num_valid_tokens=metadata.live_counts[:1])
            dev = ffn_hc_scratch.normalized.device
            top_k = router_scratch.ids.shape[1]
            route_bf16_cols = 4 * top_k
            use_mxfp8_gather = False
            ffn_experts_source = s.ffn_hc.normalized[:h]
            ffn_experts_scales = None
            ffn_shared_encoded = None
            if (dev.type == "cuda" and st % 128 == 0 and h % 128 == 0
                    and ffn_hc_scratch.normalized.shape[1] % 128 == 0):
                from b12x.gemm.blockscaled import MXFP8LinearWeight
                from hyperflare_recipes.components import sm103_projection

                experts_plan = getattr(weights.experts.experts, "plan", None)
                quant_modes = getattr(getattr(experts_plan, "_impl", None), "quant_modes", ())
                if (not sm103_projection.is_sm103(dev)
                        and isinstance(weights.experts.shared.gate_up, MXFP8LinearWeight)
                        and "w4a8_mx" in quant_modes
                        and not has_trellismx_p8_attachment(weights.experts.experts)):
                    from b12x.quantization import mxfp8

                    local_shapes = mxfp8.dense_rows_storage_shapes(st, ffn_hc_scratch.normalized.shape[1])
                    full_shapes = mxfp8.dense_rows_storage_shapes(h, s.ffn_hc.normalized.shape[1])
                    local_vals = declaration_tensor(examples, "row_shard.ffn_local_vals", local_shapes[0], torch.float8_e4m3fn, dev)
                    local_srows = declaration_tensor(examples, "row_shard.ffn_local_srows", local_shapes[1], torch.uint8, dev)
                    local_smma = declaration_tensor(examples, "row_shard.ffn_local_smma", local_shapes[2], torch.uint8, dev)
                    full_vals = declaration_tensor(examples, "row_shard.ffn_full_vals", full_shapes[0], torch.float8_e4m3fn, dev)
                    full_srows = declaration_tensor(examples, "row_shard.ffn_full_srows", full_shapes[1], torch.uint8, dev)
                    full_smma = declaration_tensor(examples, "row_shard.ffn_full_smma", full_shapes[2], torch.uint8, dev)
                    vals_bf16_cols = ffn_hc_scratch.normalized.shape[1] // 2
                    scale_bf16_cols = local_srows.view(st, -1).view(torch.bfloat16).shape[1]
                    packed_bf16_cols = vals_bf16_cols + scale_bf16_cols + route_bf16_cols
                    local_packed = declaration_tensor(examples, "row_shard.ffn_local_packed",
                                                      (st, packed_bf16_cols), torch.bfloat16, dev)
                    full_packed = declaration_tensor(examples, "row_shard.ffn_full_packed",
                                                     (h, packed_bf16_cols), torch.bfloat16, dev)
                    packed_fits = PreparedGatherShards.fits(runtime, local_packed, full_packed)
                    local_meta = declaration_tensor(examples, "row_shard.ffn_local_meta",
                                                    (st, scale_bf16_cols + route_bf16_cols), torch.bfloat16, dev)
                    full_meta = declaration_tensor(examples, "row_shard.ffn_full_meta",
                                                   (h, scale_bf16_cols + route_bf16_cols), torch.bfloat16, dev)
                    split_fits = (
                        PreparedGatherShards.fits(runtime, local_vals.view(torch.bfloat16), full_vals.view(torch.bfloat16))
                        and PreparedGatherShards.fits(runtime, local_meta, full_meta)
                    )
                    if packed_fits or split_fits:
                        use_mxfp8_gather = True
                        local_encoded = mxfp8.dense_rows_from_bases(local_vals, local_srows, local_smma)
                        full_encoded = mxfp8.dense_rows_from_bases(full_vals, full_srows, full_smma)
                        self.ffn_local_shapes = local_shapes
                        self.ffn_meta_scale_cols = scale_bf16_cols
                        self.ffn_vals_bf16_cols = vals_bf16_cols
                        self.ffn_top_k = top_k
                        self.ffn_quantizer_plan = mxfp8.plan(mxfp8.query_from_call(
                            ffn_hc_scratch.normalized, local_encoded.values, local_encoded.scale_rows,
                            local_encoded.scale_mma, min_amax=0.0))
                        src_norm = ffn_hc_scratch.normalized
                        declare(session, (self.ffn_quantizer_plan.request(
                            name=name + ".ffn_quant",
                            prepare_call=lambda state, src=src_norm, enc=local_encoded: PreparedCall(
                                run=lambda: state.run(src, enc.values, enc.scale_rows, enc.scale_mma))),))
                        if packed_fits:
                            self.ffn_packed_gather = True
                            self.ffn_packed_0 = PreparedGatherShards(
                                local_packed, full_packed,
                                runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_packed.0")
                            self.ffn_packed_1 = PreparedGatherShards(
                                local_packed, full_packed,
                                runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_packed.1")
                        else:
                            self.ffn_vals_0 = PreparedGatherShards(
                                local_vals.view(torch.bfloat16), full_vals.view(torch.bfloat16),
                                runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_vals.0")
                            self.ffn_vals_1 = PreparedGatherShards(
                                local_vals.view(torch.bfloat16), full_vals.view(torch.bfloat16),
                                runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_vals.1")
                            self.ffn_meta_0 = PreparedGatherShards(
                                local_meta, full_meta,
                                runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_meta.0")
                            self.ffn_meta_1 = PreparedGatherShards(
                                local_meta, full_meta,
                                runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_meta.1")
                        ffn_experts_source = full_vals
                        ffn_experts_scales = full_srows
                        ffn_shared_encoded = full_encoded
            if not use_mxfp8_gather:
                local_meta = declaration_tensor(examples, "row_shard.ffn_route_local_meta",
                                                (st, route_bf16_cols), torch.bfloat16, dev)
                full_meta = declaration_tensor(examples, "row_shard.ffn_route_full_meta",
                                               (h, route_bf16_cols), torch.bfloat16, dev)
                self.ffn_vals_0 = PreparedGatherShards(
                    ffn_hc_scratch.normalized, s.ffn_hc.normalized[:h],
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_vals.0")
                self.ffn_vals_1 = PreparedGatherShards(
                    ffn_hc_scratch.normalized, s.ffn_hc.normalized[h:],
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_vals.1")
                self.ffn_meta_0 = PreparedGatherShards(
                    local_meta, full_meta,
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_meta.0")
                self.ffn_meta_1 = PreparedGatherShards(
                    local_meta, full_meta,
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_meta.1")
            self.experts = PreparedRoutedExperts(ffn_experts_source, weights.experts.experts,
                s.router.ids[:h], s.router.weights[:h], s.routed[:h], session=session, name=name + ".experts",
                workspace=workspace, router_plan=self.router.plan, a_scales=ffn_experts_scales,
                reserve_sms=collectives._collective_reserve_sms(runtime))
            shared_scratch = s.shared.rows(h)
            self.shared = PreparedMLP(s.ffn_hc.normalized[:h], weights.experts.shared, shared_scratch.gate_up,
                shared_scratch.intermediate, shared_scratch.output, session=session, name=name + ".shared",
                workspace=workspace, swiglu_limit=text["swiglu_limit"], round_silu=False, activation_mode="auto",
                encoded=ffn_shared_encoded)
            self.concurrent_shared = None
            self.mlp_reduce = None
            self.mlp_reduce_0 = PreparedReduceScatter(s.mlp_partial[:h], s.mlp_output[:st], runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".mlp_rs.0")
            self.mlp_reduce_1 = PreparedReduceScatter(s.mlp_partial[h:], s.mlp_output[:st], runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".mlp_rs.1")
            self.post = None if defer_post else PreparedMHCPost(s.mlp_output[:st], ffn_hc_scratch.residual,
                ffn_hc_scratch.post, ffn_hc_scratch.comb, s.residual[:st], session=session, name=name + ".post")
            shard_prep_plans = tuple(p for p in (
                getattr(self.ffn_hc, "plan", None),
                self.router_projection.plan,
                self.router.plan,
                self.ffn_quantizer_plan,
            ) if p is not None)
            self.shard_prep_plans = shard_prep_plans
            ffn_compute_plans = tuple(p for p in (
                self.experts.plan,
                getattr(self.experts, "scale_plan", None),
                self.shared.up_projection.plan,
                getattr(self.shared.up_projection, "quantizer_plan", None),
                self.shared.activation_plan,
                self.shared.down_projection.plan,
                getattr(self.shared.down_projection, "quantizer_plan", None),
            ) if p is not None)
            self.ffn_compute_plans = ffn_compute_plans
            attn_parallel = list(self.attention.plans())
            if getattr(self.attention_hc, "plan", None) is not None:
                attn_parallel.append(self.attention_hc.plan)
            if self.attn_quantizer_plan is not None:
                attn_parallel.append(self.attn_quantizer_plan)
            if self.incoming_post is not None and getattr(self.incoming_post, "plan", None) is not None:
                attn_parallel.append(self.incoming_post.plan)
            if self.engram is not None and getattr(self.engram, "mix_plan", None) is not None:
                attn_parallel.append(self.engram.mix_plan)
            if self.row_shard_attention:
                if self.p2p_kv_gather:
                    ffn0_parallel = (*attn_parallel, self.kv_gather_1.plan, *shard_prep_plans)
                else:
                    self.cr_kv_gather_0 = _make_concurrent(ConcurrentGatherShards, self.kv_gather_0,
                        workspace=workspace, session=session, parallel_plans=attn_parallel, copy_input=False)
                    self.cr_kv_gather_1 = _make_concurrent(ConcurrentGatherShards, self.kv_gather_1,
                        workspace=workspace, session=session, parallel_plans=(*attn_parallel, *shard_prep_plans),
                        copy_input=False)
                    ffn0_parallel = (*attn_parallel, *shard_prep_plans)
            else:
                self.cr_attn_gather_0 = _make_concurrent(ConcurrentGatherShards, self.attn_gather_0,
                    workspace=workspace, session=session,
                    parallel_plans=tuple(p for p in (self.attention_hc.plan, self.attn_quantizer_plan) if p is not None),
                    copy_input=False)
                if self.pipelined_attn == "full":
                    self.cr_attn_gather_1 = _make_concurrent(ConcurrentGatherShards, self.attn_gather_1,
                        workspace=workspace, session=session, parallel_plans=attn_parallel, copy_input=False)
                self.cr_att_0 = _make_concurrent(ConcurrentReduceScatter, self.att_reduce_0,
                    workspace=workspace, session=session, parallel_plans=attn_parallel, copy_input=False)
                self.cr_att_1 = _make_concurrent(ConcurrentReduceScatter, self.att_reduce_1,
                    workspace=workspace, session=session, parallel_plans=shard_prep_plans, copy_input=False)
                ffn0_parallel = shard_prep_plans
            if self.ffn_packed_gather:
                self.cr_ffn_packed_0 = _make_concurrent(ConcurrentGatherShards, self.ffn_packed_0,
                    workspace=workspace, session=session, parallel_plans=ffn0_parallel, copy_input=False)
                self.cr_ffn_packed_1 = _make_concurrent(ConcurrentGatherShards, self.ffn_packed_1,
                    workspace=workspace, session=session, parallel_plans=ffn_compute_plans, copy_input=False)
            else:
                self.cr_ffn_vals_0 = _make_concurrent(ConcurrentGatherShards, self.ffn_vals_0,
                    workspace=workspace, session=session, parallel_plans=ffn0_parallel, copy_input=False)
                self.cr_ffn_meta_0 = _make_concurrent(ConcurrentGatherShards, self.ffn_meta_0,
                    workspace=workspace, session=session, parallel_plans=ffn0_parallel, copy_input=False)
                self.cr_ffn_vals_1 = _make_concurrent(ConcurrentGatherShards, self.ffn_vals_1,
                    workspace=workspace, session=session, parallel_plans=ffn_compute_plans, copy_input=False)
                self.cr_ffn_meta_1 = _make_concurrent(ConcurrentGatherShards, self.ffn_meta_1,
                    workspace=workspace, session=session, parallel_plans=ffn_compute_plans, copy_input=False)
            self.cr_mlp_0 = _make_concurrent(ConcurrentReduceScatter, self.mlp_reduce_0,
                workspace=workspace, session=session, parallel_plans=ffn_compute_plans, copy_input=False)
            self.cr_mlp_1 = _make_concurrent(ConcurrentReduceScatter, self.mlp_reduce_1,
                workspace=workspace, session=session,
                parallel_plans=(self.post.plan,) if self.post is not None else ffn_compute_plans,
                copy_input=False)
        elif self.row_shard_roce:
            st = self.shard_tokens
            self.att_reduce_0 = self.att_reduce_1 = self.mlp_reduce_0 = self.mlp_reduce_1 = None
            self.cr_att_0 = self.cr_att_1 = self.cr_mlp_0 = self.cr_mlp_1 = None
            if self.row_shard_attn:
                self.attn_gather = None
                self.attention_reduce = None
            else:
                self.attn_gather = PreparedGatherShards(
                    s.attention_hc.normalized[:st], s.attention_hc.normalized,
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".attn_gather")
                self.attention_reduce = PreparedReduceScatter(
                    s.attention.output, s.attention_output[:st],
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".attention_rs")
            ffn_hc_scratch = s.ffn_hc.rows(st)
            self.ffn_hc = PreparedMHC((s.attention_output[:st], s.attention_hc.residual[:st],
                s.attention_hc.post[:st], s.attention_hc.comb[:st]),
                _mhc_weights(weights, "ffn", "ffn_norm"), ffn_hc_scratch, session=session,
                name=name + ".ffn_hc", workspace=workspace,
                pre_mix=s.attn_mix[:st], pre_out=s.pre_mix[:st], **options)
            self.router_projection = UnquantizedProjection(ffn_hc_scratch.normalized, weights.experts.router,
                s.router_logits[:st], session=session, name=name + ".router")
            router_scratch = s.router.rows(st)
            self.router = PreparedRouter(s.router_logits[:st], router_scratch, session=session, name=name + ".topk",
                score_func=text["scoring_func"], renormalize=text["norm_topk_prob"],
                routed_scaling_factor=text["routed_scaling_factor"], correction_bias=weights.experts.correction,
                image_correction_bias=weights.experts.vision_correction if self.image_mask is not None else None,
                image_mask=None if self.image_mask is None else self.image_mask[:st],
                num_valid_tokens=metadata.live_counts[:1])
            dev = ffn_hc_scratch.normalized.device
            top_k = router_scratch.ids.shape[1]
            route_bf16_cols = 4 * top_k
            use_mxfp8_gather = False
            ffn_experts_source = s.ffn_hc.normalized
            ffn_experts_scales = None
            ffn_shared_encoded = None
            if (dev.type == "cuda" and st % 128 == 0 and tokens % 128 == 0
                    and ffn_hc_scratch.normalized.shape[1] % 128 == 0):
                from b12x.gemm.blockscaled import MXFP8LinearWeight
                from hyperflare_recipes.components import sm103_projection

                experts_plan = getattr(weights.experts.experts, "plan", None)
                quant_modes = getattr(getattr(experts_plan, "_impl", None), "quant_modes", ())
                if (not sm103_projection.is_sm103(dev)
                        and isinstance(weights.experts.shared.gate_up, MXFP8LinearWeight)
                        and "w4a8_mx" in quant_modes
                        and not has_trellismx_p8_attachment(weights.experts.experts)):
                    from b12x.quantization import mxfp8

                    local_shapes = mxfp8.dense_rows_storage_shapes(st, ffn_hc_scratch.normalized.shape[1])
                    full_shapes = mxfp8.dense_rows_storage_shapes(tokens, s.ffn_hc.normalized.shape[1])
                    local_vals = declaration_tensor(examples, "row_shard_roce.ffn_local_vals", local_shapes[0], torch.float8_e4m3fn, dev)
                    local_srows = declaration_tensor(examples, "row_shard_roce.ffn_local_srows", local_shapes[1], torch.uint8, dev)
                    local_smma = declaration_tensor(examples, "row_shard_roce.ffn_local_smma", local_shapes[2], torch.uint8, dev)
                    full_vals = declaration_tensor(examples, "row_shard_roce.ffn_full_vals", full_shapes[0], torch.float8_e4m3fn, dev)
                    full_srows = declaration_tensor(examples, "row_shard_roce.ffn_full_srows", full_shapes[1], torch.uint8, dev)
                    full_smma = declaration_tensor(examples, "row_shard_roce.ffn_full_smma", full_shapes[2], torch.uint8, dev)
                    scale_bf16_cols = local_srows.view(st, -1).view(torch.bfloat16).shape[1]
                    local_meta = declaration_tensor(examples, "row_shard_roce.ffn_local_meta",
                                                    (st, scale_bf16_cols + route_bf16_cols), torch.bfloat16, dev)
                    full_meta = declaration_tensor(examples, "row_shard_roce.ffn_full_meta",
                                                   (tokens, scale_bf16_cols + route_bf16_cols), torch.bfloat16, dev)
                    if (PreparedGatherShards.fits(runtime, local_vals.view(torch.bfloat16), full_vals.view(torch.bfloat16))
                            and PreparedGatherShards.fits(runtime, local_meta, full_meta)):
                        use_mxfp8_gather = True
                        local_encoded = mxfp8.dense_rows_from_bases(local_vals, local_srows, local_smma)
                        full_encoded = mxfp8.dense_rows_from_bases(full_vals, full_srows, full_smma)
                        self.ffn_local_shapes = local_shapes
                        self.ffn_meta_scale_cols = scale_bf16_cols
                        self.ffn_quantizer_plan = mxfp8.plan(mxfp8.query_from_call(
                            ffn_hc_scratch.normalized, local_encoded.values, local_encoded.scale_rows,
                            local_encoded.scale_mma, min_amax=0.0))
                        src_norm = ffn_hc_scratch.normalized
                        declare(session, (self.ffn_quantizer_plan.request(
                            name=name + ".ffn_quant",
                            prepare_call=lambda state, src=src_norm, enc=local_encoded: PreparedCall(
                                run=lambda: state.run(src, enc.values, enc.scale_rows, enc.scale_mma))),))
                        self.ffn_vals_gather = PreparedGatherShards(
                            local_vals.view(torch.bfloat16), full_vals.view(torch.bfloat16),
                            runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_vals")
                        self.ffn_meta_gather = PreparedGatherShards(
                            local_meta, full_meta,
                            runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_meta")
                        ffn_experts_source = full_vals
                        ffn_experts_scales = full_srows
                        ffn_shared_encoded = full_encoded
            if not use_mxfp8_gather:
                local_meta = declaration_tensor(examples, "row_shard_roce.ffn_route_local_meta",
                                                (st, route_bf16_cols), torch.bfloat16, dev)
                full_meta = declaration_tensor(examples, "row_shard_roce.ffn_route_full_meta",
                                               (tokens, route_bf16_cols), torch.bfloat16, dev)
                self.ffn_vals_gather = PreparedGatherShards(
                    ffn_hc_scratch.normalized, s.ffn_hc.normalized,
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_vals")
                self.ffn_meta_gather = PreparedGatherShards(
                    local_meta, full_meta,
                    runtime=runtime, coordinator=coordinator, session=session, name=name + ".ffn_meta")
            roce_reserve_sms = _roce_reserve_sms(runtime) if workspace.overlap else 0
            self.experts = PreparedRoutedExperts(ffn_experts_source, weights.experts.experts,
                s.router.ids, s.router.weights, s.routed, session=session, name=name + ".experts",
                workspace=workspace, router_plan=self.router.plan, a_scales=ffn_experts_scales,
                reserve_sms=roce_reserve_sms)
            self.shared = PreparedMLP(s.ffn_hc.normalized, weights.experts.shared, s.shared.gate_up,
                s.shared.intermediate, s.shared.output, session=session, name=name + ".shared",
                workspace=workspace, swiglu_limit=text["swiglu_limit"], round_silu=False, activation_mode="auto",
                encoded=ffn_shared_encoded)
            self.concurrent_shared = None
            self.ffn_compute_plans = tuple(p for p in (
                self.experts.plan,
                getattr(self.experts, "scale_plan", None),
                self.shared.up_projection.plan,
                getattr(self.shared.up_projection, "quantizer_plan", None),
                self.shared.activation_plan,
                self.shared.down_projection.plan,
                getattr(self.shared.down_projection, "quantizer_plan", None),
            ) if p is not None)
            self.cr_ffn_vals = None
            if isinstance(workspace, ScratchArena) and workspace.overlap and not self.ffn_vals_gather.single:
                router_plans = tuple(p for p in (self.router_projection.plan, self.router.plan) if p is not None)
                if router_plans:
                    self.cr_ffn_vals = _make_concurrent(
                        ConcurrentGatherShards,
                        self.ffn_vals_gather,
                        workspace=workspace,
                        session=session,
                        parallel_plans=router_plans,
                        copy_input=False,
                    )
            self.mlp_reduce = PreparedReduceScatter(s.mlp_partial, s.mlp_output[:st], runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".mlp_rs")
            self.post = None if defer_post else PreparedMHCPost(s.mlp_output[:st], ffn_hc_scratch.residual,
                ffn_hc_scratch.post, ffn_hc_scratch.comb, s.residual[:st], session=session, name=name + ".post")
        elif self.pipelined_ffn:
            self.attention_reduce = None
            # Boundary attention A may be synchronous; retain the native reduction
            # for those layers. Narrow prefill uses 5120-wide, 64-aligned chunks.
            reduce_cls = (
                PreparedMXFP8Reduce
                if (
                    narrow_dma_mxfp8
                    and self.ep_local_only
                    and self.pipelined_attn is not None
                    and h % shard.world_size == 0
                    and s.attention.output.shape[-1] % 512 == 0
                    and _is_dma_runtime(runtime)
                )
                else PreparedAllReduce
            )
            self.att_reduce_0 = reduce_cls(s.attention.output[:h], s.attention_output[:h], runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".attention_reduce.0")
            self.att_reduce_1 = reduce_cls(s.attention.output[h:], s.attention_output[h:], runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".attention_reduce.1")
            ffn_hc_scratch = s.ffn_hc.rows(h)
            self.ffn_hc = PreparedMHC((s.attention_output[:h], s.attention_hc.residual[:h],
                s.attention_hc.post[:h], s.attention_hc.comb[:h]),
                _mhc_weights(weights, "ffn", "ffn_norm"), ffn_hc_scratch, session=session,
                name=name + ".ffn_hc", workspace=workspace,
                pre_mix=s.attn_mix[:h], pre_out=s.pre_mix[:h], **options)
            self.router_projection = UnquantizedProjection(ffn_hc_scratch.normalized, weights.experts.router,
                s.router_logits[:h], session=session, name=name + ".router")
            router_scratch = s.router.rows(h)
            self.has_valid_tokens = getattr(metadata, "live_counts", None) is not None
            self.router = PreparedRouter(s.router_logits[:h], router_scratch, session=session, name=name + ".topk",
                score_func=text["scoring_func"], renormalize=text["norm_topk_prob"],
                routed_scaling_factor=text["routed_scaling_factor"], correction_bias=weights.experts.correction,
                image_correction_bias=weights.experts.vision_correction if self.image_mask is not None else None,
                image_mask=None if self.image_mask is None else self.image_mask[:h],
                num_valid_tokens=metadata.live_counts[:1] if self.has_valid_tokens else None,
                **ep_router_kwargs)
            self.experts = PreparedRoutedExperts(ffn_hc_scratch.normalized, weights.experts.experts,
                router_scratch.ids, router_scratch.weights, s.routed[:h], session=session, name=name + ".experts",
                workspace=workspace, router_plan=self.router.plan,
                reserve_sms=collectives._collective_reserve_sms(runtime),
                **ep_experts_kwargs)
            shared_scratch = s.shared.rows(h)
            self.shared = PreparedMLP(ffn_hc_scratch.normalized, weights.experts.shared, shared_scratch.gate_up,
                shared_scratch.intermediate, shared_scratch.output, session=session, name=name + ".shared",
                workspace=workspace, swiglu_limit=text["swiglu_limit"], round_silu=False, activation_mode="auto")
            self.concurrent_shared = None
            self.mlp_reduce = None
            self.mlp_reduce_0 = reduce_cls(s.mlp_partial[:h], s.mlp_output[:h], runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".mlp_reduce.0")
            self.mlp_reduce_1 = reduce_cls(s.mlp_partial[h:], s.mlp_output[h:], runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".mlp_reduce.1")
            self.post = None if defer_post else PreparedMHCPost(s.mlp_output[:h], ffn_hc_scratch.residual,
                ffn_hc_scratch.post, ffn_hc_scratch.comb, s.residual[:h], session=session, name=name + ".post")
            ffn_plans = tuple(p for p in (
                getattr(self.ffn_hc, "plan", None),
                self.router_projection.plan,
                self.router.plan,
                self.experts.plan,
                getattr(self.experts, "scale_plan", None),
                self.shared.up_projection.plan,
                getattr(self.shared.up_projection, "quantizer_plan", None),
                self.shared.activation_plan,
                self.shared.down_projection.plan,
                getattr(self.shared.down_projection, "quantizer_plan", None),
            ) if p is not None)
            if self.pipelined_attn is not None:
                attn_parallel = list(self.attention.plans())
                if getattr(self.attention_hc, "plan", None) is not None:
                    attn_parallel.append(self.attention_hc.plan)
                self.cr_att_0 = _make_concurrent(ConcurrentAllReduce, self.att_reduce_0,
                    workspace=workspace, session=session, parallel_plans=attn_parallel, copy_input=False)
            else:
                self.cr_att_0 = None
            self.cr_att_1 = _make_concurrent(ConcurrentAllReduce, self.att_reduce_1,
                workspace=workspace, session=session, parallel_plans=ffn_plans, copy_input=False)
            self.cr_mlp_0 = _make_concurrent(ConcurrentAllReduce, self.mlp_reduce_0,
                workspace=workspace, session=session, parallel_plans=ffn_plans, copy_input=False)
            self.cr_mlp_1 = _make_concurrent(ConcurrentAllReduce, self.mlp_reduce_1,
                workspace=workspace, session=session,
                parallel_plans=(self.post.plan,) if self.post is not None else ffn_plans,
                copy_input=False)
        else:
            self.att_reduce_0 = self.att_reduce_1 = self.mlp_reduce_0 = self.mlp_reduce_1 = None
            self.cr_att_0 = self.cr_att_1 = self.cr_mlp_0 = self.cr_mlp_1 = None
            use_ffn_fused_mhc = (
                self.split_mhc
                and not self.dp_ep
                and PreparedFusedMhcAllReducePostYNorm.fits(
                    runtime, tokens, source.shape[-1], weights.residual["ffn_norm.weight"].dtype,
                    device=source.device,
                )
            )
            self.attention_reduce = (
                None if (use_ffn_fused_mhc or self.dp_ep)
                else PreparedAllReduce(s.attention.output, s.attention_output, runtime=runtime,
                    coordinator=coordinator, session=session, name=name + ".attention_reduce")
            )
            self.has_valid_tokens = getattr(metadata, "live_counts", None) is not None
            if self.dp_ep:
                ep_runtime_cap = ep_runtime_max_local_tokens(ep_runtime)
                overlap_enabled = bool(isinstance(workspace, ScratchArena) and workspace.overlap)
                self.ep_strip_tokens, self.ep_num_strips, self.dp_ep_prefill_tbo = _dp_ep_tbo_strip_plan(
                    mode,
                    tokens,
                    ep_runtime_cap,
                    dp_ep_prefill_tbo=dp_ep_prefill_tbo,
                    dp_ep_verify_tbo=dp_ep_verify_tbo,
                    overlap_enabled=overlap_enabled,
                    dp_ep_verify_tbo_min_tokens=dp_ep_verify_tbo_min_tokens,
                )
            router_norm = (
                s.ffn_hc.normalized[:self.ep_strip_tokens]
                if self.dp_ep_prefill_tbo
                else s.ffn_hc.normalized
            )
            router_logits_buf = (
                s.router_logits[:self.ep_strip_tokens]
                if self.dp_ep_prefill_tbo
                else s.router_logits
            )
            router_scratch = (
                s.router.rows(self.ep_strip_tokens)
                if self.dp_ep_prefill_tbo
                else s.router
            )
            router_image_mask = (
                self.image_mask[:self.ep_strip_tokens]
                if (self.dp_ep_prefill_tbo and self.image_mask is not None)
                else self.image_mask
            )
            router_live_kwargs = (
                {
                    "live_tokens_gating": True,
                    "benchmark_live_tokens": _layer_benchmark_live_tokens(router_norm.shape[0]),
                }
                if _layer_router_live_gating_enabled(
                    mode,
                    router_norm.shape[0],
                    has_valid_tokens=self.has_valid_tokens,
                )
                else {}
            )
            self.router_projection = UnquantizedProjection(router_norm, weights.experts.router, router_logits_buf,
                session=session, name=name + ".router", **router_live_kwargs)
            self.router = PreparedRouter(router_logits_buf, router_scratch, session=session, name=name + ".topk",
                score_func=text["scoring_func"], renormalize=text["norm_topk_prob"],
                routed_scaling_factor=text["routed_scaling_factor"], correction_bias=weights.experts.correction,
                image_correction_bias=weights.experts.vision_correction if self.image_mask is not None else None,
                image_mask=router_image_mask,
                num_valid_tokens=metadata.live_counts[:1] if self.has_valid_tokens else None,
                **ep_router_kwargs)
            if self.dp_ep:
                selected_ep_runtime, selected_ep_runtime_alt, selected_ep_dispatch_codec = (
                    _resolve_dp_ep_layer_codecs(
                        mode=mode,
                        encoder_only=encoder_only,
                        ep_num_strips=self.ep_num_strips,
                        ep_runtime=ep_runtime,
                        ep_runtime_alt=ep_runtime_alt,
                        ep_dispatch_codec=ep_dispatch_codec,
                        prefill_ep_runtime=prefill_ep_runtime,
                        prefill_ep_runtime_alt=prefill_ep_runtime_alt,
                        prefill_ep_dispatch_codec=prefill_ep_dispatch_codec,
                    )
                )
                use_dual_channel_tbo = bool(
                    self.dp_ep_prefill_tbo
                    and selected_ep_runtime_alt is not None
                    and self.ep_strip_tokens <= ep_runtime_max_local_tokens(selected_ep_runtime_alt)
                )
                strip_runtime_cap = ep_runtime_max_local_tokens(selected_ep_runtime)
                if use_dual_channel_tbo:
                    strip_runtime_cap = min(
                        strip_runtime_cap, ep_runtime_max_local_tokens(selected_ep_runtime_alt)
                    )
                if ep_hetero_recv_tokens > 0:
                    resolved_max_ep_tokens = (
                        ep_hetero_recv_tokens
                        if self.ep_num_strips == 1
                        else min(ep_hetero_recv_tokens, shard.world_size * strip_runtime_cap)
                    )
                else:
                    resolved_max_ep_tokens = None
                shadow_map = getattr(weights.experts, "shadow_local_expert_id", None)
                if (
                    shadow_map is not None
                    and getattr(selected_ep_runtime, "local_experts", 0) > 0
                    and getattr(weights.experts.experts, "num_experts", None) is not None
                    and int(weights.experts.experts.num_experts) <= int(selected_ep_runtime.local_experts)
                ):
                    raise ValueError(
                        f"EP shadow map requires weights.experts.experts.num_experts "
                        f"({weights.experts.experts.num_experts}) > runtime.local_experts "
                        f"({selected_ep_runtime.local_experts})"
                    )
                resolved_max_ep_tokens = _dp_ep_cap_single_strip_receive(
                    resolved_max_ep_tokens,
                    shard.world_size,
                    self.ep_strip_tokens,
                    num_strips=self.ep_num_strips,
                    ep_max_local_tokens=self.ep_max_local_tokens,
                )
                self.ep_uses_prequant = bool(
                    self.split_mhc
                    and selected_ep_dispatch_codec == "mxfp8"
                    and source.shape[-1] % 128 == 0
                    and collectives._ep_runtime_supports_prequant_mxfp8(selected_ep_runtime)
                    and (
                        not use_dual_channel_tbo
                        or collectives._ep_runtime_supports_prequant_mxfp8(selected_ep_runtime_alt)
                    )
                )
                self.ep_a2a = PreparedEpAllToAll(
                    selected_ep_runtime,
                    max_local_tokens=self.ep_strip_tokens,
                    hidden_size=source.shape[-1],
                    topk=s.router.ids.shape[1],
                    dispatch_codec=selected_ep_dispatch_codec,
                    has_addend=True,
                    has_prequant_mxfp8=self.ep_uses_prequant,
                    max_ep_tokens=resolved_max_ep_tokens,
                    shadow_local_expert_id=shadow_map,
                    session=session,
                    workspace=workspace,
                )
                if use_dual_channel_tbo:
                    self.ep_a2a_alt = PreparedEpAllToAll(
                        selected_ep_runtime_alt,
                        max_local_tokens=self.ep_strip_tokens,
                        hidden_size=source.shape[-1],
                        topk=s.router.ids.shape[1],
                        dispatch_codec=selected_ep_dispatch_codec,
                        has_addend=True,
                        has_prequant_mxfp8=self.ep_uses_prequant,
                        max_ep_tokens=resolved_max_ep_tokens,
                        shadow_local_expert_id=shadow_map,
                        session=session,
                        workspace=workspace,
                    )
                ep_tail_tokens = tokens - (self.ep_num_strips - 1) * self.ep_strip_tokens
                if self.ep_num_strips > 1 and ep_tail_tokens < self.ep_strip_tokens:
                    self.ep_tail_live = self.ep_a2a.live_count_tensor(ep_tail_tokens)
                ep_source = self.ep_a2a.ep_values
                ep_scales = self.ep_a2a.ep_scales if self.ep_a2a.uses_prequantized_scales else None
                ep_ids = self.ep_a2a.ep_topk_ids
                ep_weights = self.ep_a2a.ep_topk_weights
                ep_routed = declaration_tensor(
                    examples,
                    "dp_ep.routed",
                    (self.ep_a2a.max_ep_tokens, source.shape[-1]),
                    source.dtype,
                    source.device,
                )
                ep_benchmark_live_tokens = _dp_ep_benchmark_live_tokens(
                    world_size=self.ep_a2a.world_size,
                    max_local_tokens=self.ep_a2a.max_local_tokens,
                    max_ep_tokens=self.ep_a2a.max_ep_tokens,
                    num_experts=weights.experts.experts.num_experts,
                    top_k=int(s.router.ids.shape[1]),
                    mode=mode,
                )
                tbo_reserve_sms = self.dp_ep_tbo_reserve_sms if self.ep_a2a_alt is not None else 0
                w4a4_kwargs = _dp_ep_w4a4_mx_kwargs(
                    mode=mode,
                    tokens=tokens,
                    prefill_w4a4_mx=prefill_w4a4_mx,
                    prefill_w4a4_mx_p1_only=prefill_w4a4_mx_p1_only,
                    ep_dispatch_codec=selected_ep_dispatch_codec,
                    dp_ep_verify_w4a4_mx=dp_ep_verify_w4a4_mx,
                    dp_ep_verify_w4a4_mx_p1_only=dp_ep_verify_w4a4_mx_p1_only,
                    dp_ep_verify_w4a4_mx_min_tokens=dp_ep_verify_w4a4_mx_min_tokens,
                    draft_w4a4_mx=draft_w4a4_mx,
                )
                ep_bench_density_kwargs = (
                    {
                        "benchmark_ep_world_size": self.ep_a2a.world_size,
                        "benchmark_ep_layout": self.ep_expert_layout,
                    }
                    if self.ep_a2a.world_size > 1
                    else {}
                )
                self.experts = PreparedRoutedExperts(
                    ep_source,
                    weights.experts.experts,
                    ep_ids,
                    ep_weights,
                    ep_routed,
                    session=session,
                    name=name + ".experts",
                    workspace=workspace,
                    reserve_sms=tbo_reserve_sms,
                    a_scales=ep_scales,
                    benchmark_live_tokens=ep_benchmark_live_tokens,
                    **ep_bench_density_kwargs,
                    **w4a4_kwargs,
                )
            else:
                prefill_w4a4_active = bool(
                    prefill_w4a4_mx and mode == "prefill" and tokens >= 512
                )
                w4a4_kwargs = (
                    {
                        "w4a4_mx_activations": True,
                        "w4a4_mx_p1_only": bool(prefill_w4a4_mx_p1_only),
                    }
                    if prefill_w4a4_active
                    else {}
                )
                prequant_bench_kwargs = (
                    {"prequant_mxfp8_benchmark": True}
                    if (
                        self.split_mhc
                        and not getattr(weights.experts.experts, "_is_offloaded_layer_scales", False)
                        and type(weights.experts.experts).__name__ != "Sm103Experts"
                    )
                    else {}
                )
                self.experts = PreparedRoutedExperts(s.ffn_hc.normalized, weights.experts.experts, s.router.ids,
                    s.router.weights, s.routed, session=session, name=name + ".experts", workspace=workspace,
                    router_plan=self.router.plan, **ep_experts_kwargs, **w4a4_kwargs, **prequant_bench_kwargs)
            attn_hc_in = s.attention.output if self.dp_ep else s.attention_output
            shared_norm = (
                s.ffn_hc.normalized[:self.ep_strip_tokens]
                if (self.dp_ep and self.ep_num_strips > 1)
                else s.ffn_hc.normalized
            )
            shared_scratch = s.shared.rows(self.ep_strip_tokens) if (self.dp_ep and self.ep_num_strips > 1) else s.shared
            can_slice_shared_prequant = (
                not self.dp_ep
                or self.ep_num_strips <= 1
                or self.ep_strip_tokens % 128 == 0
            )
            ffn_shared_encoded = (
                _split_mhc_shared_encoded(weights, shared_norm, shared_norm.shape[0], session, examples)
                if (self.split_mhc and can_slice_shared_prequant)
                else None
            )
            self.shared_uses_prequant = ffn_shared_encoded is not None
            if self.split_mhc:
                ffn_weights = _mhc_weights(weights, "ffn", "ffn_norm")
                split_ffn_kwargs = (
                    {"emit_mxfp8": True, "emit_mxfp8_mma": True}
                    if self.shared_uses_prequant
                    else ({"emit_mxfp8": True} if self.ep_uses_prequant else {})
                )
                fused_ffn_kwargs = {"emit_mxfp8": True} if self.shared_uses_prequant else {}
                self.ffn_hc = SplitLaggedMHC(
                    (attn_hc_in, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
                    ffn_weights,
                    session=session, workspace=workspace,
                    experts=None if (use_ffn_fused_mhc or self.dp_ep) else self.experts,
                    compile_post_y=not use_ffn_fused_mhc,
                    **split_ffn_kwargs,
                    **split_mhc_live_kwargs,
                    **options)
                if use_ffn_fused_mhc:
                    self.ffn_fused_mhc = PreparedFusedMhcAllReducePostYNorm(
                        (s.attention.output, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
                        ffn_weights,
                        runtime=runtime, session=session, norm_eps=text["rms_norm_eps"],
                        has_addend=False, release_dependents=True, experts=self.experts,
                        **fused_ffn_kwargs,
                    )
                    self.attention_reduce = self.ffn_fused_mhc
                    self.fused_mhc_runtime = runtime
            else:
                self.ffn_hc = PreparedMHC((attn_hc_in, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
                    _mhc_weights(weights, "ffn", "ffn_norm"), s.ffn_hc, session=session, name=name + ".ffn_hc", workspace=workspace,
                    pre_mix=s.attn_mix, pre_out=s.pre_mix, **mhc_live_kwargs, **options)
            use_concurrent_shared = bool(
                not self.dp_ep
                and mode in ("decode", "verify", "draft")
                and s.ffn_hc.normalized.shape[0] <= 128
                and workspace.overlap
            )
            shared_live_kwargs = (
                {
                    "live_tokens_gating": True,
                    "benchmark_live_tokens": _layer_benchmark_live_tokens(shared_norm.shape[0]),
                }
                if _layer_shared_live_gating_enabled(
                    mode,
                    shared_norm.shape[0],
                    has_valid_tokens=self.has_valid_tokens,
                    use_concurrent_shared=use_concurrent_shared,
                )
                else {}
            )
            shared_encoded_kwargs = {"encoded": ffn_shared_encoded} if ffn_shared_encoded is not None else {}
            self.shared = PreparedMLP(shared_norm, weights.experts.shared, shared_scratch.gate_up,
                shared_scratch.intermediate, shared_scratch.output, session=session, name=name + ".shared", workspace=workspace,
                swiglu_limit=text["swiglu_limit"], round_silu=False, activation_mode="auto",
                **shared_encoded_kwargs, **shared_live_kwargs)
            self.concurrent_shared = None
            if use_concurrent_shared:
                self.concurrent_shared = ConcurrentSharedExpert(self.shared,
                    parallel_plans=(self.router.plan, self.experts.plan),
                    session=session, workspace=workspace,
                    defer_launch=True)
            self.mlp_reduce = (
                None if self.dp_ep
                else PreparedAllReduce(s.mlp_partial, s.mlp_output, runtime=runtime,
                    coordinator=coordinator, session=session, name=name + ".mlp_reduce", has_addend=True)
            )
            self.post = None if defer_post else PreparedMHCPost(s.mlp_output, s.ffn_hc.residual,
                s.ffn_hc.post, s.ffn_hc.comb, s.residual, session=session, name=name + ".post",
                live_tokens_gating=mhc_live_enabled or split_mhc_live_enabled)

        if self.attention_hc is not None:
            self.attention_hc.functional()
        if self.attn_fused_mhc is not None:
            self.attn_fused_mhc.functional(session=session)
        if self.dp_ep_cp:
            if self.cr_kv_gather_0 is not None and self.cr_kv_gather_1 is not None:
                self.cr_kv_gather_0.functional(session=session)
                self.cr_kv_gather_1.functional(session=session)
            else:
                self.kv_gather_0.functional(session=session)
                self.kv_gather_1.functional(session=session)
        elif self.row_shard_dma:
            if self.row_shard_attention:
                if self.p2p_kv_gather:
                    self.kv_gather_0.functional(session=session)
                    self.kv_gather_1.functional(session=session)
                else:
                    self.cr_kv_gather_0.functional(session=session)
                    self.cr_kv_gather_1.functional(session=session)
            else:
                self.cr_attn_gather_0.functional(session=session)
                if self.cr_attn_gather_1 is not None:
                    self.cr_attn_gather_1.functional(session=session)
                else:
                    self.attn_gather_1.functional(session=session)
                self.cr_att_0.functional(session=session)
                self.cr_att_1.functional(session=session)
            if self.ffn_packed_gather:
                self.cr_ffn_packed_0.functional(session=session)
                self.cr_ffn_packed_1.functional(session=session)
            else:
                self.cr_ffn_vals_0.functional(session=session)
                self.cr_ffn_meta_0.functional(session=session)
                self.cr_ffn_vals_1.functional(session=session)
                self.cr_ffn_meta_1.functional(session=session)
            self.cr_mlp_0.functional(session=session)
            self.cr_mlp_1.functional(session=session)
        elif self.row_shard_roce:
            if self.attn_gather is not None:
                self.attn_gather.functional(session=session)
            if self.attention_reduce is not None:
                self.attention_reduce.functional(session=session)
            if getattr(self, "cr_ffn_vals", None) is not None:
                self.cr_ffn_vals.functional(session=session)
            else:
                self.ffn_vals_gather.functional(session=session)
            self.ffn_meta_gather.functional(session=session)
            self.mlp_reduce.functional(session=session)
        elif self.pipelined_ffn:
            if self.cr_att_0 is not None:
                self.cr_att_0.functional(session=session)
            else:
                self.att_reduce_0.functional(session=session)
            self.cr_att_1.functional(session=session)
            self.cr_mlp_0.functional(session=session)
            self.cr_mlp_1.functional(session=session)
        else:
            if self.attention_reduce is not None:
                self.attention_reduce.functional(session=session)
            if self.mlp_reduce is not None:
                self.mlp_reduce.functional(session=session)
        self.ffn_hc.functional()
        self.router_projection.functional(session=session)
        self.router.functional(session=session)
        self.experts.functional(session=session)
        if self.concurrent_shared is None:
            self.shared.functional(session=session)
        else:
            self.concurrent_shared.functional(session=session)
        if self.post is not None:
            self.post.functional()
        self.has_image_mask = self.image_mask is not None
        register_finalizer(session, self.release_examples)

    def release_examples(self):
        self.scratch = self.metadata = self.image_mask = None
        if self.concurrent_shared is not None:
            self.shared = None

    def _prepare_attn_shard(self, normalized):
        if self.attn_quantizer_plan is None:
            return normalized
        from b12x.quantization import mxfp8

        local_vals = torch.empty(self.attn_local_shapes[0], dtype=torch.float8_e4m3fn, device=normalized.device)
        local_srows = torch.empty(self.attn_local_shapes[1], dtype=torch.uint8, device=normalized.device)
        local_smma = torch.empty(self.attn_local_shapes[2], dtype=torch.uint8, device=normalized.device)
        mxfp8.quantize_dense_rows(normalized, local_vals, local_srows, local_smma, plan=self.attn_quantizer_plan)
        return torch.cat(
            (local_vals.view(torch.bfloat16), local_srows.view(normalized.shape[0], -1).view(torch.bfloat16)),
            dim=1,
        )

    def _unpack_attn_gathered(self, packed_full):
        if self.attn_quantizer_plan is None:
            return packed_full, None
        full_rows = packed_full.shape[0]
        full_vals = packed_full[:, :self.attn_vals_bf16_cols].contiguous().view(torch.float8_e4m3fn)
        hidden = full_vals.shape[1]
        full_srows_2d = packed_full[:, self.attn_vals_bf16_cols:].contiguous().view(torch.uint8)
        full_srows = full_srows_2d.view(1, full_rows, hidden // 32)
        full_smma = pack_mxfp8_scale_mma(full_srows_2d, hidden)
        return full_vals, (full_vals, full_srows, full_smma)

    def _prepare_ffn_shard(self, normalized, mask, num_valid_tokens):
        logits = self.router_projection(normalized)
        route = self.router(logits, image_mask=mask, num_valid_tokens=num_valid_tokens)
        if getattr(self, "ffn_packed_gather", False):
            from b12x.quantization import mxfp8

            local_vals = torch.empty(self.ffn_local_shapes[0], dtype=torch.float8_e4m3fn, device=normalized.device)
            local_srows = torch.empty(self.ffn_local_shapes[1], dtype=torch.uint8, device=normalized.device)
            local_smma = torch.empty(self.ffn_local_shapes[2], dtype=torch.uint8, device=normalized.device)
            mxfp8.quantize_dense_rows(normalized, local_vals, local_srows, local_smma, plan=self.ffn_quantizer_plan)
            return _pack_ffn_shard(local_vals, local_srows, route.ids, route.weights)
        packed_routes = RouteRecord.empty(route.ids.shape[0], route.ids.shape[1], route.ids.device)
        packed_routes.write(route.ids, route.weights)
        if self.ffn_quantizer_plan is not None:
            from b12x.quantization import mxfp8

            local_vals = torch.empty(self.ffn_local_shapes[0], dtype=torch.float8_e4m3fn, device=normalized.device)
            local_srows = torch.empty(self.ffn_local_shapes[1], dtype=torch.uint8, device=normalized.device)
            local_smma = torch.empty(self.ffn_local_shapes[2], dtype=torch.uint8, device=normalized.device)
            mxfp8.quantize_dense_rows(normalized, local_vals, local_srows, local_smma, plan=self.ffn_quantizer_plan)
            local_meta = torch.cat(
                (local_srows.view(normalized.shape[0], -1).view(torch.bfloat16), packed_routes.packed),
                dim=1,
            )
            return local_vals.view(torch.bfloat16), local_meta
        return normalized, packed_routes.packed

    def _gather_kv_shard(self, gather, kv_sh, *, dependencies=(), reverse_ranks: bool = False):
        s_tok, kv_cols = kv_sh.shape
        factor = kv_cols // 512
        send = kv_sh if factor == 1 else kv_sh.view(s_tok * factor, 512)
        wv_cols = gather(send, dependencies=dependencies)
        if getattr(gather, "single", False):
            return wv_cols if factor == 1 else wv_cols.view(s_tok, kv_cols)
        cp_size = getattr(self, "cp_world_size", self.world_size)
        return _unflip_cp_gathered_columns(
            wv_cols,
            shard_tokens=s_tok,
            cp_world_size=cp_size,
            half_tokens=self.half_tokens,
            kv_cols=kv_cols,
            reverse_ranks=reverse_ranks,
        )

    def _start_kv_gather_concurrent(self, cr_gather, kv_sh, *, dependencies=()):
        s_tok, kv_cols = kv_sh.shape
        factor = kv_cols // 512
        send = kv_sh if factor == 1 else kv_sh.view(s_tok * factor, 512)
        return cr_gather.start(send, dependencies=dependencies)

    def _finish_kv_gather_concurrent(self, cr_gather, pending, dependency, *, shard_tokens: int,
                                     kv_cols: int, reverse_ranks: bool = False):
        wv_cols = cr_gather.finish(pending, dependency)
        cp_size = getattr(self, "cp_world_size", self.world_size)
        return _unflip_cp_gathered_columns(
            wv_cols,
            shard_tokens=shard_tokens,
            cp_world_size=cp_size,
            half_tokens=self.half_tokens,
            kv_cols=kv_cols,
            reverse_ranks=reverse_ranks,
        )

    def _run_ffn_gathered(self, vals_full_bf16, meta_full=None, *, token_scale=None):
        steering = getattr(self, "steering", None)
        if steering is not None and token_scale is None:
            raise ValueError("steering-enabled decoder layer requires per-token scale")
        if getattr(self, "ffn_packed_gather", False):
            hidden = 2 * self.ffn_vals_bf16_cols
            full_vals, full_srows, full_smma, route_ids, route_weights = _unpack_ffn_gathered(
                vals_full_bf16, hidden=hidden, top_k=self.ffn_top_k
            )
            ffn_encoded_bases = (full_vals, full_srows, full_smma)
            routed = self.experts(full_vals, route_ids, route_weights,
                                  a_scales=full_srows, router_logits=None,
                                  selected_logits=None, image_mask=None)
            if steering is None and getattr(self.shared, "supports_residual", False):
                return self.shared(full_vals, encoded_bases=ffn_encoded_bases, residual=routed), route_ids
            shared = self.shared(full_vals, encoded_bases=ffn_encoded_bases)
            if steering is not None:
                shared = steer_shared_expert(shared, steering, token_scale)
            return routed + shared, route_ids
        full_rows = vals_full_bf16.shape[0]
        if self.ffn_quantizer_plan is not None:
            full_vals = vals_full_bf16.view(torch.float8_e4m3fn)
            hidden = full_vals.shape[1]
            full_srows_2d = meta_full[:, :self.ffn_meta_scale_cols].contiguous().view(torch.uint8)
            full_srows = full_srows_2d.view(1, full_rows, hidden // 32)
            full_smma = pack_mxfp8_scale_mma(full_srows_2d, hidden)
            ffn_encoded_bases = (full_vals, full_srows, full_smma)
            route_words = meta_full[:, self.ffn_meta_scale_cols:].contiguous().view(torch.int32)
            top_k = route_words.shape[1] // 2
            route_ids = torch.empty((full_rows, top_k), dtype=torch.int32, device=meta_full.device)
            route_weights = torch.empty((full_rows, top_k), dtype=torch.float32, device=meta_full.device)
            RouteRecord(route_words).read(route_ids, route_weights)
            routed = self.experts(full_vals, route_ids, route_weights,
                                  a_scales=full_srows, router_logits=None,
                                  selected_logits=None, image_mask=None)
            if steering is None and getattr(self.shared, "supports_residual", False):
                return self.shared(full_vals, encoded_bases=ffn_encoded_bases, residual=routed), route_ids
            shared = self.shared(full_vals, encoded_bases=ffn_encoded_bases)
            if steering is not None:
                shared = steer_shared_expert(shared, steering, token_scale)
            return routed + shared, route_ids
        route_words = meta_full.contiguous().view(torch.int32)
        top_k = route_words.shape[1] // 2
        route_ids = torch.empty((full_rows, top_k), dtype=torch.int32, device=meta_full.device)
        route_weights = torch.empty((full_rows, top_k), dtype=torch.float32, device=meta_full.device)
        RouteRecord(route_words).read(route_ids, route_weights)
        routed = self.experts(vals_full_bf16, route_ids, route_weights,
                              router_logits=None, selected_logits=None, image_mask=None)
        if steering is None and getattr(self.shared, "supports_residual", False):
            return self.shared(vals_full_bf16, residual=routed), route_ids
        shared = self.shared(vals_full_bf16)
        if steering is not None:
            shared = steer_shared_expert(shared, steering, token_scale)
        return routed + shared, route_ids

    def _run_row_shard_dma(self, incoming, pre_mix, metadata, indices, selection, *,
                           window_cache=None, image_mask=None, engram_projected=None,
                           engram_gathered=None, engram_overlap=None, engram_project=None,
                           ffn_engram_overlaps=None, shard_inputs=None):
        s_tok = self.shard_tokens
        steering = getattr(self, "steering", None)
        token_scale = getattr(metadata, "steering_scale", None)
        if steering is not None:
            if token_scale is None:
                raise ValueError("steering-enabled decoder layer requires per-token scale")
            scale_a_sh = torch.index_select(token_scale, 0, self.shard_rows_a)
            scale_b_sh = torch.index_select(token_scale, 0, self.shard_rows_b)
            scale_a_full = token_scale[:self.half_tokens]
            scale_b_full = token_scale[self.half_tokens:]
        else:
            scale_a_sh = scale_b_sh = scale_a_full = scale_b_full = None
        incoming_post = getattr(self, "incoming_post", None)
        deferred_engram = False
        engram_proj = None
        if self.engram is not None:
            if incoming_post is not None and self.pipelined_attn_hc:
                out_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                if engram_projected is not None:
                    engram_proj = engram_projected
                    deferred_engram = True
                elif engram_gathered is not None:
                    engram_proj = self.engram.project_gathered(engram_gathered)
                    deferred_engram = True
                else:
                    # Synchronous Engram fallback must drain the in-flight DMA channel first.
                    mlp_b = self.cr_mlp_1.finish(p_mlp_b, out_a)
                    out_b = incoming_post(mlp_b, prev_res_b, prev_post_b, prev_comb_b)
                    mixed = self.engram(torch.cat((out_a, out_b), dim=0), metadata)
                    incoming = (mixed[:s_tok], mixed[s_tok:])
            else:
                res_cat = torch.cat(incoming, dim=0)
                if engram_gathered is not None:
                    mixed = self.engram.mix(res_cat, self.engram.project_gathered(engram_gathered), metadata)
                elif engram_projected is not None:
                    mixed = self.engram.mix(res_cat, engram_projected, metadata)
                else:
                    mixed = self.engram(res_cat, metadata)
                incoming = (mixed[:s_tok], mixed[s_tok:])
        pre_mix_a, pre_mix_b = pre_mix
        if self.has_image_mask:
            if isinstance(image_mask, tuple):
                mask_a, mask_b = image_mask
            else:
                if image_mask is None:
                    image_mask = metadata.token_ids >= 129280
                mask_a = torch.index_select(image_mask, 0, self.shard_rows_a)
                mask_b = torch.index_select(image_mask, 0, self.shard_rows_b)
        else:
            mask_a = mask_b = None
        valid_a = (metadata.live_counts[:1] - self.shard_offset_a).clamp(0, s_tok).to(torch.int32)
        valid_b = (metadata.live_counts[:1] - self.shard_offset_b).clamp(0, s_tok).to(torch.int32)
        ffn_packed = getattr(self, "ffn_packed_gather", False)

        def _start_ffn_gather(half_idx, shard_data, *, dep):
            if ffn_packed:
                cr_packed = self.cr_ffn_packed_0 if half_idx == 0 else self.cr_ffn_packed_1
                return _start_concurrent(cr_packed, shard_data, dependencies=(dep,), copy_input=False)
            vals_sh, meta_sh = shard_data
            cr_vals = self.cr_ffn_vals_0 if half_idx == 0 else self.cr_ffn_vals_1
            cr_meta = self.cr_ffn_meta_0 if half_idx == 0 else self.cr_ffn_meta_1
            p_vals = _start_concurrent(cr_vals, vals_sh, dependencies=(dep,), copy_input=False)
            p_meta = _start_concurrent(cr_meta, meta_sh, dependencies=(p_vals.output,), copy_input=False)
            return p_vals, p_meta

        def _finish_ffn_gather(half_idx, pending, dep):
            if ffn_packed:
                cr_packed = self.cr_ffn_packed_0 if half_idx == 0 else self.cr_ffn_packed_1
                full_packed = cr_packed.finish(pending, dep)
                return full_packed, None, full_packed
            p_vals, p_meta = pending
            cr_vals = self.cr_ffn_vals_0 if half_idx == 0 else self.cr_ffn_vals_1
            cr_meta = self.cr_ffn_meta_0 if half_idx == 0 else self.cr_ffn_meta_1
            vals_full = cr_vals.finish(p_vals, dep)
            meta_full = cr_meta.finish(p_meta, vals_full)
            return vals_full, meta_full, meta_full

        def _ffn_shard_dep(shard_data):
            return shard_data if ffn_packed else shard_data[1]

        def _ffn_pending_output(pending):
            return pending.output if ffn_packed else pending[1].output

        def _run_attn_hc_half_b(mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b):
            if deferred_engram:
                out_b = incoming_post(mlp_b, prev_res_b, prev_post_b, prev_comb_b)
                src_b = self.engram.mix_half(out_b, engram_proj[s_tok:], metadata, 1)
                return self.attention_hc(src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
            return self.attention_hc(
                mlp_b, prev_res_b, prev_post_b, prev_comb_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)

        if getattr(self, "row_shard_attention", False):
            sh_kw_a = {"half_idx": 0, "shard_inputs": shard_inputs} if shard_inputs is not None else {}
            sh_kw_b = {"half_idx": 1, "shard_inputs": shard_inputs} if shard_inputs is not None else {}
            mla_kw = {"shard_inputs": shard_inputs} if shard_inputs is not None else {}
            if self.pipelined_attn == "mla_wo" and getattr(self, "p2p_kv_gather", False):
                attn_mix_a = torch.empty_like(pre_mix_a)
                if deferred_engram:
                    src_a = self.engram.mix_half(out_a, engram_proj[:s_tok], metadata, 0)
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                else:
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                q_a, kv_a_sh, iq_a, iw_a, angles_a = self.attention.run_shard_mla_wo_local(
                    norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                kv_a_full = self._gather_kv_shard(self.kv_gather_0, kv_a_sh)
                wc = self.attention.init_window_cache(metadata, kv_a_full.device) if window_cache is None else window_cache
                pending_compress = (
                    self.attention.global_kv.compressor.init_pending(metadata, kv_a_full.device)
                    if getattr(self.attention, "global_kv", None) is not None else None
                )
                att_a, sel_a_sh = self.attention.run_shard_mla_wo_source(
                    q_a, kv_a_full, iq_a, iw_a, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=0, shard_rows=self.shard_rows_a, layer_angles=angles_a,
                    pending_compress=pending_compress, **mla_kw)
                if steering is not None:
                    att_a = steer_attention(att_a, steering, scale_a_sh)
                next_mix_a = torch.empty_like(attn_mix_a)
                res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                    att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a)
                ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
                mlp_b = self.cr_mlp_1.finish(p_mlp_b, _ffn_shard_dep(ffn_a_sh))
                p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=mlp_b)
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b)
                q_b, kv_b_sh, iq_b, iw_b, angles_b = self.attention.run_shard_mla_wo_local(
                    norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                kv_b_full = self._gather_kv_shard(self.kv_gather_1, kv_b_sh, dependencies=(kv_a_full,))
                att_b, sel_b_sh = self.attention.run_shard_mla_wo_source(
                    q_b, kv_b_full, iq_b, iw_b, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=1, shard_rows=self.shard_rows_b, layer_angles=angles_b,
                    pending_compress=pending_compress, **mla_kw)
                if steering is not None:
                    att_b = steer_attention(att_b, steering, scale_b_sh)
                if sel_a_sh is not None:
                    selection = ((sel_a_sh, sel_b_sh), selection[1], selection[2])
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                next_mix_b = torch.empty_like(attn_mix_b)
                res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                    att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b)
                ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
                vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))
                attention_normalized = norm_a_sh
            elif self.pipelined_attn == "mla_wo":
                if deferred_engram or (self.pipelined_attn_hc and incoming_post is None):
                    attn_mix_a = torch.empty_like(pre_mix_a)
                    if deferred_engram:
                        src_a = self.engram.mix_half(out_a, engram_proj[:s_tok], metadata, 0)
                        res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                            src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    else:
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                        res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                            mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    q_a, kv_a_sh, iq_a, iw_a, angles_a = self.attention.run_shard_mla_wo_local(
                        norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                    mlp_b = self.cr_mlp_1.finish(p_mlp_b, kv_a_sh)
                    p_kv_a = _start_concurrent(self.cr_kv_gather_0, kv_a_sh, dependencies=(mlp_b,), copy_input=False)
                    attn_mix_b = torch.empty_like(pre_mix_b)
                    res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                        mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b)
                    q_b, kv_b_sh, iq_b, iw_b, angles_b = self.attention.run_shard_mla_wo_local(
                        norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                else:
                    src_a, src_b = incoming
                    attn_mix_a = torch.empty_like(pre_mix_a)
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    q_a, kv_a_sh, iq_a, iw_a, angles_a = self.attention.run_shard_mla_wo_local(
                        norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                    p_kv_a = _start_concurrent(self.cr_kv_gather_0, kv_a_sh, dependencies=(kv_a_sh,), copy_input=False)
                    attn_mix_b = torch.empty_like(pre_mix_b)
                    res_b, post_b, comb_b, norm_b_sh = self.attention_hc(
                        src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                    q_b, kv_b_sh, iq_b, iw_b, angles_b = self.attention.run_shard_mla_wo_local(
                        norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                kv_a_full = self.cr_kv_gather_0.finish(p_kv_a, kv_b_sh)
                p_kv_b = _start_concurrent(self.cr_kv_gather_1, kv_b_sh, dependencies=(kv_a_full,), copy_input=False)
                wc = self.attention.init_window_cache(metadata, kv_a_full.device) if window_cache is None else window_cache
                pending_compress = (
                    self.attention.global_kv.compressor.init_pending(metadata, kv_a_full.device)
                    if getattr(self.attention, "global_kv", None) is not None else None
                )
                att_a, sel_a_sh = self.attention.run_shard_mla_wo_source(
                    q_a, kv_a_full, iq_a, iw_a, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=0, shard_rows=self.shard_rows_a, layer_angles=angles_a,
                    pending_compress=pending_compress, **mla_kw)
                if steering is not None:
                    att_a = steer_attention(att_a, steering, scale_a_sh)
                next_mix_a = torch.empty_like(attn_mix_a)
                res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                    att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a)
                ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
                kv_b_full = self.cr_kv_gather_1.finish(p_kv_b, _ffn_shard_dep(ffn_a_sh))
                p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=kv_b_full)
                att_b, sel_b_sh = self.attention.run_shard_mla_wo_source(
                    q_b, kv_b_full, iq_b, iw_b, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=1, shard_rows=self.shard_rows_b, layer_angles=angles_b,
                    pending_compress=pending_compress, **mla_kw)
                if steering is not None:
                    att_b = steer_attention(att_b, steering, scale_b_sh)
                if sel_a_sh is not None:
                    selection = ((sel_a_sh, sel_b_sh), selection[1], selection[2])
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                next_mix_b = torch.empty_like(attn_mix_b)
                res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                    att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b)
                ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
                vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))
                attention_normalized = norm_a_sh
            elif getattr(self, "p2p_kv_gather", False):
                attn_mix_a = torch.empty_like(pre_mix_a)
                if deferred_engram:
                    src_a = self.engram.mix_half(out_a, engram_proj[:s_tok], metadata, 0)
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                else:
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                q_a, wv_a_sh, angles_a = self.attention.run_shard_qkv_q(
                    norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                wv_a_full = self._gather_kv_shard(self.kv_gather_0, wv_a_sh)
                wc = self.attention.init_window_cache(metadata, wv_a_full.device) if window_cache is None else window_cache
                att_a = self.attention.run_shard_mla_wo(
                    q_a, wv_a_full, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=0, shard_rows=self.shard_rows_a, layer_angles=angles_a, **mla_kw)
                if steering is not None:
                    att_a = steer_attention(att_a, steering, scale_a_sh)
                next_mix_a = torch.empty_like(attn_mix_a)
                res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                    att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a)
                ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
                mlp_b = self.cr_mlp_1.finish(p_mlp_b, _ffn_shard_dep(ffn_a_sh))
                p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=mlp_b)
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b)
                q_b, wv_b_sh, angles_b = self.attention.run_shard_qkv_q(
                    norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                wv_b_full = self._gather_kv_shard(self.kv_gather_1, wv_b_sh, dependencies=(wv_a_full,))
                att_b = self.attention.run_shard_mla_wo(
                    q_b, wv_b_full, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=1, shard_rows=self.shard_rows_b, layer_angles=angles_b, **mla_kw)
                if steering is not None:
                    att_b = steer_attention(att_b, steering, scale_b_sh)
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                next_mix_b = torch.empty_like(attn_mix_b)
                res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                    att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b)
                ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
                vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))
                attention_normalized = norm_a_sh
            else:
                if deferred_engram or (self.pipelined_attn_hc and incoming_post is None):
                    attn_mix_a = torch.empty_like(pre_mix_a)
                    if deferred_engram:
                        src_a = self.engram.mix_half(out_a, engram_proj[:s_tok], metadata, 0)
                        res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                            src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    else:
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                        res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                            mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    q_a, wv_a_sh, angles_a = self.attention.run_shard_qkv_q(
                        norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                    mlp_b = self.cr_mlp_1.finish(p_mlp_b, wv_a_sh)
                    p_kv_a = _start_concurrent(self.cr_kv_gather_0, wv_a_sh, dependencies=(mlp_b,), copy_input=False)
                    attn_mix_b = torch.empty_like(pre_mix_b)
                    res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                        mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b)
                    q_b, wv_b_sh, angles_b = self.attention.run_shard_qkv_q(
                        norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                else:
                    src_a, src_b = incoming
                    attn_mix_a = torch.empty_like(pre_mix_a)
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    q_a, wv_a_sh, angles_a = self.attention.run_shard_qkv_q(
                        norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                    p_kv_a = _start_concurrent(self.cr_kv_gather_0, wv_a_sh, dependencies=(wv_a_sh,), copy_input=False)
                    attn_mix_b = torch.empty_like(pre_mix_b)
                    res_b, post_b, comb_b, norm_b_sh = self.attention_hc(
                        src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                    q_b, wv_b_sh, angles_b = self.attention.run_shard_qkv_q(
                        norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                wv_a_full = self.cr_kv_gather_0.finish(p_kv_a, wv_b_sh)
                p_kv_b = _start_concurrent(self.cr_kv_gather_1, wv_b_sh, dependencies=(wv_a_full,), copy_input=False)
                wc = self.attention.init_window_cache(metadata, wv_a_full.device) if window_cache is None else window_cache
                att_a = self.attention.run_shard_mla_wo(
                    q_a, wv_a_full, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=0, shard_rows=self.shard_rows_a, layer_angles=angles_a, **mla_kw)
                if steering is not None:
                    att_a = steer_attention(att_a, steering, scale_a_sh)
                next_mix_a = torch.empty_like(attn_mix_a)
                res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                    att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a)
                ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
                wv_b_full = self.cr_kv_gather_1.finish(p_kv_b, _ffn_shard_dep(ffn_a_sh))
                p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=wv_b_full)
                att_b = self.attention.run_shard_mla_wo(
                    q_b, wv_b_full, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=1, shard_rows=self.shard_rows_b, layer_angles=angles_b, **mla_kw)
                if steering is not None:
                    att_b = steer_attention(att_b, steering, scale_b_sh)
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                next_mix_b = torch.empty_like(attn_mix_b)
                res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                    att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b)
                ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
                vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))
                attention_normalized = norm_a_sh
        else:
            if deferred_engram or (self.pipelined_attn_hc and incoming_post is None):
                attn_mix_a = torch.empty_like(pre_mix_a)
                if deferred_engram:
                    src_a = self.engram.mix_half(out_a, engram_proj[:s_tok], metadata, 0)
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                else:
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                attn_a_sh = self._prepare_attn_shard(norm_a_sh)
                mlp_b = self.cr_att_0.finish(p_mlp_b, attn_a_sh)
                p_ag_a = _start_concurrent(self.cr_attn_gather_0, attn_a_sh, dependencies=(mlp_b,), copy_input=False)
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b)
                attn_b_sh = self._prepare_attn_shard(norm_b_sh)
            else:
                src_a, src_b = incoming
                attn_mix_a = torch.empty_like(pre_mix_a)
                res_a, post_a, comb_a, norm_a_sh = self.attention_hc(src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                attn_a_sh = self._prepare_attn_shard(norm_a_sh)
                p_ag_a = _start_concurrent(self.cr_attn_gather_0, attn_a_sh, dependencies=(attn_a_sh,), copy_input=False)
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b_sh = self.attention_hc(src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                attn_b_sh = self._prepare_attn_shard(norm_b_sh)
            norm_a = self.cr_attn_gather_0.finish(p_ag_a, attn_b_sh)
            if self.pipelined_attn == "full":
                p_ag_b = _start_concurrent(self.cr_attn_gather_1, attn_b_sh, dependencies=(norm_a,), copy_input=False)
                wc = self.attention.init_window_cache(metadata, norm_a.device) if window_cache is None else window_cache
                src_a_att, enc_a_att = self._unpack_attn_gathered(norm_a)
                out_a = self.attention.run_half(
                    src_a_att, metadata, selection, indices=indices, window_cache=wc, half_idx=0,
                    qkv_encoded_bases=enc_a_att)
                norm_b = self.cr_attn_gather_1.finish(p_ag_b, out_a)
                p_att_a = _start_concurrent(self.cr_att_0, out_a, dependencies=(norm_b,), copy_input=False)
                src_b_att, enc_b_att = self._unpack_attn_gathered(norm_b)
                out_b = self.attention.run_half(
                    src_b_att, metadata, selection, indices=indices, window_cache=wc, half_idx=1,
                    qkv_encoded_bases=enc_b_att)
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                att_a = self.cr_att_0.finish(p_att_a, out_b)
                attention_normalized = src_a_att
            else:
                norm_b = self.attn_gather_1(attn_b_sh, dependencies=(norm_a,))
                normalized = torch.cat((norm_a, norm_b), dim=0)
                attention_normalized = normalized
                pending_engram = None
                if engram_overlap is not None:
                    prepare_engram, cr_engram, bounds, engram_state, use_gather = engram_overlap
                    if prepare_engram is not None:
                        engram_state["engram"] = prepare_engram
                        if use_gather:
                            engram_state["partial"] = prepare_engram.lookup_local(normalized, metadata)
                        else:
                            engram_state["partial"] = prepare_engram.project(normalized, metadata).view(-1, 5120)
                    begin, end = bounds
                    slice_fn = getattr(engram_state.get("engram"), "slice_exchange_chunk", None)
                    eng_src = (
                        slice_fn(engram_state["partial"], begin, end)
                        if slice_fn is not None else engram_state["partial"][begin:end]
                    )
                    pending_engram = _start_concurrent(
                        cr_engram, eng_src, dependencies=(normalized,), copy_input=False)
                prefix_state = self.attention.run_prefix(normalized, metadata, selection,
                    indices=indices, window_cache=window_cache)
                _, wc, selection, _, _, kv_records = prefix_state
                out_a = self.attention.run_mla_wo_half(prefix_state, metadata, indices=indices, half_idx=0)
                att0_deps = ()
                if pending_engram is not None:
                    engram_chunk = cr_engram.finish(pending_engram, out_a)
                    engram_state["chunks"].append(engram_chunk)
                    att0_deps = (engram_chunk,)
                p_att_a = _start_concurrent(self.cr_att_0, out_a, dependencies=att0_deps, copy_input=False)
                out_b = self.attention.run_mla_wo_half(prefix_state, metadata, indices=indices, half_idx=1)
                records = (wc, kv_records)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                att_a = self.cr_att_0.finish(p_att_a, out_b)

            p_att_b = _start_concurrent(self.cr_att_1, out_b, dependencies=(att_a,), copy_input=False)
            if steering is not None:
                att_a = steer_attention(att_a, steering, scale_a_sh)
            next_mix_a = torch.empty_like(attn_mix_a)
            res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a)
            ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
            att_b = self.cr_att_1.finish(p_att_b, _ffn_shard_dep(ffn_a_sh))

            p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=att_b)
            if steering is not None:
                att_b = steer_attention(att_b, steering, scale_b_sh)
            next_mix_b = torch.empty_like(attn_mix_b)
            res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b)
            ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
            vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))

        ffn_eng_0 = ffn_engram_overlaps[0] if ffn_engram_overlaps else None
        ffn_eng_1 = ffn_engram_overlaps[1] if ffn_engram_overlaps and len(ffn_engram_overlaps) > 1 else None
        eng_src_0 = None
        if ffn_eng_0 is not None:
            prep_e0, cr_e0, (b0, e0), st_e0, use_g0 = ffn_eng_0
            if prep_e0 is not None:
                st_e0["engram"] = prep_e0
                st_e0["partial"] = (
                    prep_e0.lookup_local(attention_normalized, metadata)
                    if use_g0 else prep_e0.project(attention_normalized, metadata).view(-1, 5120)
                )
            slice_fn_0 = getattr(st_e0.get("engram"), "slice_exchange_chunk", None)
            eng_src_0 = (
                slice_fn_0(st_e0["partial"], b0, e0)
                if slice_fn_0 is not None else st_e0["partial"][b0:e0]
            )
        p_ffn_b = _start_ffn_gather(1, ffn_b_sh, dep=ffn_a_dep)
        p_eng_0 = None
        if ffn_eng_0 is not None:
            p_eng_0 = _start_concurrent(
                cr_e0, eng_src_0, dependencies=(_ffn_pending_output(p_ffn_b),), copy_input=False)
        partial_a, _ = (
            self._run_ffn_gathered(vals_a_full, meta_a_full, token_scale=scale_a_full)
            if steering is not None else self._run_ffn_gathered(vals_a_full, meta_a_full)
        )
        vals_b_full, meta_b_full, mlp0_dep = _finish_ffn_gather(1, p_ffn_b, partial_a)
        if p_eng_0 is not None:
            eng_chunk_0 = cr_e0.finish(p_eng_0, mlp0_dep)
            st_e0["chunks"].append(eng_chunk_0)
            mlp0_dep = eng_chunk_0

        eng_src_1 = None
        if ffn_eng_1 is not None:
            prep_e1, cr_e1, (b1, e1), st_e1, use_g1 = ffn_eng_1
            if prep_e1 is not None:
                st_e1["engram"] = prep_e1
                st_e1["partial"] = (
                    prep_e1.lookup_local(attention_normalized, metadata)
                    if use_g1 else prep_e1.project(attention_normalized, metadata).view(-1, 5120)
                )
            slice_fn_1 = getattr(st_e1.get("engram"), "slice_exchange_chunk", None)
            eng_src_1 = (
                slice_fn_1(st_e1["partial"], b1, e1)
                if slice_fn_1 is not None else st_e1["partial"][b1:e1]
            )
        p_mlp_a = _start_concurrent(self.cr_mlp_0, partial_a, dependencies=(mlp0_dep,), copy_input=False)
        p_eng_1 = None
        if ffn_eng_1 is not None:
            p_eng_1 = _start_concurrent(
                cr_e1, eng_src_1, dependencies=(p_mlp_a.output,), copy_input=False)
        partial_b, _ = (
            self._run_ffn_gathered(vals_b_full, meta_b_full, token_scale=scale_b_full)
            if steering is not None else self._run_ffn_gathered(vals_b_full, meta_b_full)
        )
        mlp_a = self.cr_mlp_0.finish(p_mlp_a, partial_b)
        mlp1_dep = mlp_a
        if p_eng_1 is not None:
            eng_chunk_1 = cr_e1.finish(p_eng_1, mlp_a)
            st_e1["chunks"].append(eng_chunk_1)
            mlp1_dep = eng_chunk_1

        p_mlp_b = _start_concurrent(self.cr_mlp_1, partial_b, dependencies=(mlp1_dep,), copy_input=False)
        if self.defer_mlp_b and self.post is not None:
            out_a = self.post(mlp_a, res_a, post_a, comb_a)
            if engram_project is not None:
                consumer_engram, engram_state = engram_project
                engram_state["projected"] = consumer_engram.project_gathered(engram_state["chunks"])
            incoming = (out_a, p_mlp_b, res_b, post_b, comb_b)
            next_mix = (next_mix_a, next_mix_b)
        elif self.defer_mlp_b:
            incoming = (mlp_a, res_a, post_a, comb_a, p_mlp_b, res_b, post_b, comb_b)
            next_mix = (next_mix_a, next_mix_b)
        elif self.post is not None:
            out_a = self.post(mlp_a, res_a, post_a, comb_a)
            finish_dep = out_a
            if engram_project is not None:
                consumer_engram, engram_state = engram_project
                projected = consumer_engram.project_gathered(engram_state["chunks"])
                engram_state["projected"] = projected
                finish_dep = projected
            mlp_b = self.cr_mlp_1.finish(p_mlp_b, finish_dep)
            out_b = self.post(mlp_b, res_b, post_b, comb_b)
            incoming = (out_a, out_b)
            next_mix = (next_mix_a, next_mix_b)
        else:
            mlp_b = self.cr_mlp_1.finish(p_mlp_b, res_a)
            incoming = (mlp_a, res_a, post_a, comb_a, mlp_b, res_b, post_b, comb_b)
            next_mix = (next_mix_a, next_mix_b)
        return incoming, next_mix, records, selection

    def _run_row_shard_roce(self, incoming, pre_mix, metadata, indices, selection, *,
                            window_cache=None, image_mask=None, engram_projected=None,
                            engram_gathered=None, ffn_engram_overlaps=None, shard_inputs=None):
        s_tok = self.shard_tokens
        steering = getattr(self, "steering", None)
        token_scale = getattr(metadata, "steering_scale", None)
        if steering is not None and token_scale is None:
            raise ValueError("steering-enabled decoder layer requires per-token scale")
        if self.engram is not None:
            if engram_gathered is not None:
                incoming = (self.engram.mix(incoming[0], self.engram.project_gathered(engram_gathered), metadata),)
            elif engram_projected is not None:
                incoming = (self.engram.mix(incoming[0], engram_projected, metadata),)
            else:
                incoming = (self.engram(incoming[0], metadata),)
        attn_mix = torch.empty_like(pre_mix)
        residual, post, comb, norm_sh = self.attention_hc(*incoming, pre_mix=pre_mix, pre_out=attn_mix)
        if self.row_shard_attn:
            attn_kw = {} if shard_inputs is None else {"shard_inputs": shard_inputs}
            attention_output, records, selection = self.attention(
                norm_sh, metadata, selection, indices=indices, window_cache=window_cache, **attn_kw)
        else:
            norm_full = self.attn_gather(norm_sh)
            attended, records, selection = self.attention(
                norm_full, metadata, selection, indices=indices, window_cache=window_cache)
            attention_output = self.attention_reduce(attended)
        if steering is not None:
            scale_sh = torch.index_select(token_scale, 0, self.shard_rows)
            attention_output = steer_attention(attention_output, steering, scale_sh)
        next_mix = torch.empty_like(attn_mix)
        residual, post, comb, ffn_norm_sh = self.ffn_hc(
            attention_output, residual, post, comb, pre_mix=attn_mix, pre_out=next_mix)
        if self.has_image_mask:
            if image_mask is None:
                image_mask = metadata.token_ids >= 129280
            mask_sh = (image_mask if image_mask.shape[0] == s_tok
                       else torch.index_select(image_mask, 0, self.shard_rows))
        else:
            mask_sh = None
        valid_sh = (metadata.live_counts[:1] - self.shard_offset).clamp(0, s_tok).to(torch.int32)
        if getattr(self, "cr_ffn_vals", None) is not None and not getattr(self, "ffn_packed_gather", False):
            if self.ffn_quantizer_plan is not None:
                from b12x.quantization import mxfp8

                local_vals = torch.empty(self.ffn_local_shapes[0], dtype=torch.float8_e4m3fn, device=ffn_norm_sh.device)
                local_srows = torch.empty(self.ffn_local_shapes[1], dtype=torch.uint8, device=ffn_norm_sh.device)
                local_smma = torch.empty(self.ffn_local_shapes[2], dtype=torch.uint8, device=ffn_norm_sh.device)
                mxfp8.quantize_dense_rows(ffn_norm_sh, local_vals, local_srows, local_smma, plan=self.ffn_quantizer_plan)
                vals_sh = local_vals.view(torch.bfloat16)
                p_vals = self.cr_ffn_vals.start(vals_sh, clone=False)
            else:
                p_vals = self.cr_ffn_vals.start(ffn_norm_sh)
            logits = self.router_projection(ffn_norm_sh)
            route = self.router(logits, image_mask=mask_sh, num_valid_tokens=valid_sh)
            packed_routes = RouteRecord.empty(route.ids.shape[0], route.ids.shape[1], route.ids.device)
            packed_routes.write(route.ids, route.weights)
            if self.ffn_quantizer_plan is not None:
                meta_sh = torch.cat(
                    (local_srows.view(ffn_norm_sh.shape[0], -1).view(torch.bfloat16), packed_routes.packed),
                    dim=1,
                )
            else:
                meta_sh = packed_routes.packed
            vals_full = self.cr_ffn_vals.finish(p_vals, meta_sh)
            meta_full = self.ffn_meta_gather(meta_sh)
        else:
            vals_sh, meta_sh = self._prepare_ffn_shard(ffn_norm_sh, mask_sh, valid_sh)
            vals_full = self.ffn_vals_gather(vals_sh)
            meta_full = self.ffn_meta_gather(meta_sh)
        pending_engrams = []
        if ffn_engram_overlaps:
            for prep_e, cr_e, _, st_e, use_g in ffn_engram_overlaps:
                if prep_e is not None:
                    st_e["engram"] = prep_e
                    st_e["partial"] = (
                        prep_e.lookup_local(meta_full, metadata)
                        if use_g else prep_e.project(meta_full, metadata).view(-1, 5120)
                    )
            eng_dep = meta_full
            for _, cr_e, (b_e, e_e), st_e, _ in ffn_engram_overlaps:
                slice_fn = getattr(st_e.get("engram"), "slice_exchange_chunk", None)
                eng_src = (
                    slice_fn(st_e["partial"], b_e, e_e)
                    if slice_fn is not None else st_e["partial"][b_e:e_e]
                )
                p_eng = _start_concurrent(cr_e, eng_src, dependencies=(eng_dep,), copy_input=False)
                pending_engrams.append((cr_e, p_eng, st_e))
                eng_dep = p_eng.output
        partial, _ = (
            self._run_ffn_gathered(vals_full, meta_full, token_scale=token_scale)
            if steering is not None else self._run_ffn_gathered(vals_full, meta_full)
        )
        if pending_engrams:
            mlp_dep = partial
            for cr_e, p_eng, st_e in pending_engrams:
                eng_chunk = cr_e.finish(p_eng, mlp_dep)
                st_e["chunks"].append(eng_chunk)
                mlp_dep = eng_chunk
            mlp_sh = self.mlp_reduce(partial, dependencies=(mlp_dep,))
        else:
            mlp_sh = self.mlp_reduce(partial)
        incoming = ((self.post(mlp_sh, residual, post, comb),) if self.post is not None
                    else (mlp_sh, residual, post, comb))
        return incoming, next_mix, records, selection

    def _run_dp_ep_cp(self, incoming, pre_mix, metadata, indices, selection, *,
                      window_cache=None, image_mask=None, shard_inputs=None):
        s_tok = self.shard_tokens
        steering = getattr(self, "steering", None)
        token_scale = getattr(metadata, "steering_scale", None)
        if steering is not None:
            if token_scale is None:
                raise ValueError("steering-enabled decoder layer requires per-token scale")
            scale_a_sh = torch.index_select(token_scale, 0, self.shard_rows_a)
            scale_b_sh = torch.index_select(token_scale, 0, self.shard_rows_b)
        else:
            scale_a_sh = scale_b_sh = None
        if self.engram is not None:
            res_cat = torch.cat(incoming, dim=0)
            mixed = self.engram(res_cat, metadata)
            incoming = (mixed[:s_tok], mixed[s_tok:])
        if len(incoming) == 8:
            inc_a = incoming[:4]
            inc_b = incoming[4:]
        else:
            inc_a = (incoming[0],)
            inc_b = (incoming[1],)
        pre_mix_a, pre_mix_b = pre_mix
        if self.has_image_mask:
            if isinstance(image_mask, tuple):
                mask_a, mask_b = image_mask
            else:
                if image_mask is None:
                    image_mask = metadata.token_ids >= 129280
                mask_a = torch.index_select(image_mask, 0, self.shard_rows_a)
                mask_b = torch.index_select(image_mask, 0, self.shard_rows_b)
        else:
            mask_a = mask_b = None
        if self.has_valid_tokens:
            live_a = (metadata.live_counts[:1] - self.shard_offset_a).clamp(0, s_tok).to(torch.int32)
            live_b = (metadata.live_counts[:1] - self.shard_offset_b).clamp(0, s_tok).to(torch.int32)
        else:
            live_a = live_b = None

        def _mhc_live_kwargs(module, live_h):
            return (
                {"live_tokens": live_h}
                if (live_h is not None and getattr(module, "live_tokens_gating", False))
                else {}
            )

        sh_kw_a = {"half_idx": 0, "shard_inputs": shard_inputs} if shard_inputs is not None else {}
        sh_kw_b = {"half_idx": 1, "shard_inputs": shard_inputs} if shard_inputs is not None else {}
        mla_kw = {"shard_inputs": shard_inputs} if shard_inputs is not None else {}

        cr_kv0 = getattr(self, "cr_kv_gather_0", None)
        cr_kv1 = getattr(self, "cr_kv_gather_1", None)
        if cr_kv0 is not None and cr_kv1 is not None:
            attn_mix_a = torch.empty_like(pre_mix_a)
            res_a, post_a, comb_a, norm_a_sh = self.attention_hc(*inc_a, pre_mix=pre_mix_a, pre_out=attn_mix_a, **_mhc_live_kwargs(self.attention_hc, live_a))
            if self.pipelined_attn == "mla_wo":
                q_a, kv_a_sh, iq_a, iw_a, angles_a = self.attention.run_shard_mla_wo_local(
                    norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                p_kv_a = self._start_kv_gather_concurrent(cr_kv0, kv_a_sh, dependencies=(kv_a_sh,))
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b_sh = self.attention_hc(*inc_b, pre_mix=pre_mix_b, pre_out=attn_mix_b, **_mhc_live_kwargs(self.attention_hc, live_b))
                q_b, kv_b_sh, iq_b, iw_b, angles_b = self.attention.run_shard_mla_wo_local(
                    norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                kv_a_full = self._finish_kv_gather_concurrent(
                    cr_kv0, p_kv_a, kv_b_sh, shard_tokens=s_tok, kv_cols=kv_a_sh.shape[1], reverse_ranks=False
                )
                p_kv_b = self._start_kv_gather_concurrent(cr_kv1, kv_b_sh, dependencies=(kv_a_full,))
                wc = self.attention.init_window_cache(metadata, kv_a_full.device) if window_cache is None else window_cache
                pending_compress = (
                    self.attention.global_kv.compressor.init_pending(metadata, kv_a_full.device)
                    if getattr(self.attention, "global_kv", None) is not None else None
                )
                att_a, sel_a_sh = self.attention.run_shard_mla_wo_source(
                    q_a, kv_a_full, iq_a, iw_a, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=0, shard_rows=self.shard_rows_a, layer_angles=angles_a,
                    pending_compress=pending_compress, **mla_kw)
                if steering is not None:
                    att_a = steer_attention(att_a, steering, scale_a_sh)
                next_mix_a = torch.empty_like(attn_mix_a)
                res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                    att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a,
                    **_mhc_live_kwargs(self.ffn_hc, live_a))
                kv_b_full = self._finish_kv_gather_concurrent(
                    cr_kv1, p_kv_b, ffn_norm_a_sh, shard_tokens=s_tok, kv_cols=kv_b_sh.shape[1],
                    reverse_ranks=self.cp_zigzag,
                )
                att_b, sel_b_sh = self.attention.run_shard_mla_wo_source(
                    q_b, kv_b_full, iq_b, iw_b, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=1, shard_rows=self.shard_rows_b, layer_angles=angles_b,
                    pending_compress=pending_compress, **mla_kw)
                if sel_a_sh is not None:
                    selection = ((sel_a_sh, sel_b_sh), selection[1], selection[2])
            else:
                q_a, wv_a_sh, angles_a = self.attention.run_shard_qkv_q(
                    norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                p_kv_a = self._start_kv_gather_concurrent(cr_kv0, wv_a_sh, dependencies=(wv_a_sh,))
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b_sh = self.attention_hc(*inc_b, pre_mix=pre_mix_b, pre_out=attn_mix_b, **_mhc_live_kwargs(self.attention_hc, live_b))
                q_b, wv_b_sh, angles_b = self.attention.run_shard_qkv_q(
                    norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                kv_a_full = self._finish_kv_gather_concurrent(
                    cr_kv0, p_kv_a, wv_b_sh, shard_tokens=s_tok, kv_cols=wv_a_sh.shape[1], reverse_ranks=False
                )
                p_kv_b = self._start_kv_gather_concurrent(cr_kv1, wv_b_sh, dependencies=(kv_a_full,))
                wc = self.attention.init_window_cache(metadata, kv_a_full.device) if window_cache is None else window_cache
                att_a = self.attention.run_shard_mla_wo(
                    q_a, kv_a_full, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=0, shard_rows=self.shard_rows_a, layer_angles=angles_a, **mla_kw)
                if steering is not None:
                    att_a = steer_attention(att_a, steering, scale_a_sh)
                next_mix_a = torch.empty_like(attn_mix_a)
                res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                    att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a,
                    **_mhc_live_kwargs(self.ffn_hc, live_a))
                kv_b_full = self._finish_kv_gather_concurrent(
                    cr_kv1, p_kv_b, ffn_norm_a_sh, shard_tokens=s_tok, kv_cols=wv_b_sh.shape[1],
                    reverse_ranks=self.cp_zigzag,
                )
                att_b = self.attention.run_shard_mla_wo(
                    q_b, kv_b_full, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=1, shard_rows=self.shard_rows_b, layer_angles=angles_b, **mla_kw)
            if steering is not None:
                att_b = steer_attention(att_b, steering, scale_b_sh)
            records = (wc, None)
            if self.attention.mode == "prefill":
                self.attention.commit(metadata.lengths, records, metadata)
            next_mix_b = torch.empty_like(attn_mix_b)
            res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b,
                **_mhc_live_kwargs(self.ffn_hc, live_b))
        else:
            attn_mix_a = torch.empty_like(pre_mix_a)
            res_a, post_a, comb_a, norm_a_sh = self.attention_hc(*inc_a, pre_mix=pre_mix_a, pre_out=attn_mix_a, **_mhc_live_kwargs(self.attention_hc, live_a))
            if self.pipelined_attn == "mla_wo":
                q_a, kv_a_sh, iq_a, iw_a, angles_a = self.attention.run_shard_mla_wo_local(
                    norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                kv_a_full = self._gather_kv_shard(self.kv_gather_0, kv_a_sh, reverse_ranks=False)
                wc = self.attention.init_window_cache(metadata, kv_a_full.device) if window_cache is None else window_cache
                pending_compress = (
                    self.attention.global_kv.compressor.init_pending(metadata, kv_a_full.device)
                    if getattr(self.attention, "global_kv", None) is not None else None
                )
                att_a, sel_a_sh = self.attention.run_shard_mla_wo_source(
                    q_a, kv_a_full, iq_a, iw_a, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=0, shard_rows=self.shard_rows_a, layer_angles=angles_a,
                    pending_compress=pending_compress, **mla_kw)
            else:
                q_a, wv_a_sh, angles_a = self.attention.run_shard_qkv_q(
                    norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a)
                kv_a_full = self._gather_kv_shard(self.kv_gather_0, wv_a_sh, reverse_ranks=False)
                wc = self.attention.init_window_cache(metadata, kv_a_full.device) if window_cache is None else window_cache
                pending_compress = None
                att_a = self.attention.run_shard_mla_wo(
                    q_a, kv_a_full, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=0, shard_rows=self.shard_rows_a, layer_angles=angles_a, **mla_kw)
                sel_a_sh = None
            if steering is not None:
                att_a = steer_attention(att_a, steering, scale_a_sh)
            next_mix_a = torch.empty_like(attn_mix_a)
            res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a,
                **_mhc_live_kwargs(self.ffn_hc, live_a))

            attn_mix_b = torch.empty_like(pre_mix_b)
            res_b, post_b, comb_b, norm_b_sh = self.attention_hc(*inc_b, pre_mix=pre_mix_b, pre_out=attn_mix_b, **_mhc_live_kwargs(self.attention_hc, live_b))
            if self.pipelined_attn == "mla_wo":
                q_b, kv_b_sh, iq_b, iw_b, angles_b = self.attention.run_shard_mla_wo_local(
                    norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                kv_b_full = self._gather_kv_shard(
                    self.kv_gather_1, kv_b_sh, dependencies=(kv_a_full,), reverse_ranks=self.cp_zigzag)
                att_b, sel_b_sh = self.attention.run_shard_mla_wo_source(
                    q_b, kv_b_full, iq_b, iw_b, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=1, shard_rows=self.shard_rows_b, layer_angles=angles_b,
                    pending_compress=pending_compress, **mla_kw)
                if sel_a_sh is not None:
                    selection = ((sel_a_sh, sel_b_sh), selection[1], selection[2])
            else:
                q_b, wv_b_sh, angles_b = self.attention.run_shard_qkv_q(
                    norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b)
                kv_b_full = self._gather_kv_shard(
                    self.kv_gather_1, wv_b_sh, dependencies=(kv_a_full,), reverse_ranks=self.cp_zigzag)
                att_b = self.attention.run_shard_mla_wo(
                    q_b, kv_b_full, metadata, selection, indices=indices, window_cache=wc,
                    half_idx=1, shard_rows=self.shard_rows_b, layer_angles=angles_b, **mla_kw)
            if steering is not None:
                att_b = steer_attention(att_b, steering, scale_b_sh)
            records = (wc, None)
            if self.attention.mode == "prefill":
                self.attention.commit(metadata.lengths, records, metadata)
            next_mix_b = torch.empty_like(attn_mix_b)
            res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b,
                **_mhc_live_kwargs(self.ffn_hc, live_b))

        def _route_half(norm_h, mask_h, live_h):
            router_proj_live_kwargs = (
                {"live_tokens": live_h}
                if (live_h is not None and getattr(self.router_projection, "live_tokens_gating", False))
                else {}
            )
            logits_h = self.router_projection(norm_h, **router_proj_live_kwargs)
            router_kw = {"image_mask": mask_h} if self.has_image_mask else {}
            if live_h is not None:
                router_kw["num_valid_tokens"] = live_h
            routes_h = self.router(logits_h, **router_kw)
            return routes_h.ids, routes_h.weights

        def _run_shared_half(norm_h, scale_h, live_h):
            shared_kw = (
                {"live_tokens": live_h}
                if (live_h is not None and getattr(self.shared, "accepts_live_tokens", False))
                else {}
            )
            out_h = self.shared(norm_h, **shared_kw)
            if steering is not None:
                out_h = steer_shared_expert(out_h, steering, scale_h)
            return out_h

        if self.ep_a2a_alt is not None:
            ch0 = self.ep_a2a
            ch1 = self.ep_a2a_alt
            ids_a, w_a = _route_half(ffn_norm_a_sh, mask_a, live_a)
            p0 = ch0.start_dispatch(
                ffn_norm_a_sh, ids_a, w_a, live_local=live_a, dependencies=(ffn_norm_b_sh,)
            )
            shared_a = _run_shared_half(ffn_norm_a_sh, scale_a_sh, live_a)
            ids_b, w_b = _route_half(ffn_norm_b_sh, mask_b, live_b)
            if getattr(ch0, "supports_async_combine", False) and getattr(ch1, "supports_async_combine", False):
                ch0_tok = (ch0._token,) if hasattr(ch0, "_token") else ()
                ch1_tok = (ch1._token,) if hasattr(ch1, "_token") else ()
                defer_shared_b = bool(getattr(ch1, "supports_deferred_combine_addend", False))
                p1 = ch1.start_dispatch(
                    ffn_norm_b_sh, ids_b, w_b, live_local=live_b, dependencies=ch0_tok
                )
                if not defer_shared_b:
                    # Legacy channel without deferred finish_combine addend runs half-B shared MLP early.
                    shared_b = _run_shared_half(ffn_norm_b_sh, scale_b_sh, live_b)
                    ep_vals_a, ep_scales_a, ep_ids_a, ep_weights_a = ch0.finish_dispatch(
                        p0, dependencies=(shared_a, shared_b, *ch1_tok)
                    )
                else:
                    ep_vals_a, ep_scales_a, ep_ids_a, ep_weights_a = ch0.finish_dispatch(
                        p0, dependencies=(shared_a, *ch1_tok)
                    )
                ep_live_a = getattr(ch0, "ep_valid_tokens", None) if ep_scales_a is not None else None
                live_kw_a = {"live_tokens": ep_live_a} if ep_live_a is not None else {}
                ep_out_a = self.experts(ep_vals_a, ep_ids_a, ep_weights_a, a_scales=ep_scales_a, **live_kw_a)
                comb_p0 = ch0.start_combine(
                    ep_out_a, addend=shared_a, live_local=live_a, dependencies=ch1_tok
                )
                ep_vals_b, ep_scales_b, ep_ids_b, ep_weights_b = ch1.finish_dispatch(
                    p1,
                    dependencies=(ch0_tok if defer_shared_b else (shared_b, *ch0_tok)),
                )
                ep_live_b = getattr(ch1, "ep_valid_tokens", None) if ep_scales_b is not None else None
                live_kw_b = {"live_tokens": ep_live_b} if ep_live_b is not None else {}
                ep_out_b = self.experts(ep_vals_b, ep_ids_b, ep_weights_b, a_scales=ep_scales_b, **live_kw_b)
                if defer_shared_b:
                    # Half-B shared MLP overlaps with ch1's async combine push rather than delaying
                    # ch0.finish_dispatch or sitting idle while ch1 combine runs unoverlapped.
                    comb_p1 = ch1.start_combine(
                        ep_out_b, live_local=live_b, dependencies=ch0_tok
                    )
                    tensor_cls = getattr(torch, "Tensor", None)
                    if (
                        tensor_cls is not None
                        and isinstance(comb_p1, tuple)
                        and len(comb_p1) >= 4
                        and isinstance(comb_p1[3], tensor_cls)
                    ):
                        order_barrier(ffn_norm_b_sh, [comb_p1[3]])
                    shared_b = _run_shared_half(ffn_norm_b_sh, scale_b_sh, live_b)
                    mlp_a = ch0.finish_combine(comb_p0, dependencies=(shared_b, *ch1_tok))
                    mlp_b = ch1.finish_combine(comb_p1, addend=shared_b, dependencies=(mlp_a,))
                else:
                    comb_p1 = ch1.start_combine(
                        ep_out_b, addend=shared_b, live_local=live_b, dependencies=ch0_tok
                    )
                    mlp_a = ch0.finish_combine(comb_p0, dependencies=ch1_tok)
                    mlp_b = ch1.finish_combine(comb_p1, dependencies=(mlp_a,))
            else:
                ep_vals_a, ep_scales_a, ep_ids_a, ep_weights_a = ch0.finish_dispatch(
                    p0, dependencies=(shared_a, ids_b, w_b)
                )
                p1 = ch1.start_dispatch(
                    ffn_norm_b_sh, ids_b, w_b, live_local=live_b, dependencies=(ep_vals_a,)
                )
                ep_live_a = getattr(ch0, "ep_valid_tokens", None) if ep_scales_a is not None else None
                live_kw_a = {"live_tokens": ep_live_a} if ep_live_a is not None else {}
                ep_out_a = self.experts(ep_vals_a, ep_ids_a, ep_weights_a, a_scales=ep_scales_a, **live_kw_a)
                mlp_a = ch0.combine(ep_out_a, addend=shared_a, live_local=live_a)
                shared_b = _run_shared_half(ffn_norm_b_sh, scale_b_sh, live_b)
                ep_vals_b, ep_scales_b, ep_ids_b, ep_weights_b = ch1.finish_dispatch(
                    p1, dependencies=(shared_b, mlp_a)
                )
                ep_live_b = getattr(ch1, "ep_valid_tokens", None) if ep_scales_b is not None else None
                live_kw_b = {"live_tokens": ep_live_b} if ep_live_b is not None else {}
                ep_out_b = self.experts(ep_vals_b, ep_ids_b, ep_weights_b, a_scales=ep_scales_b, **live_kw_b)
                mlp_b = ch1.combine(ep_out_b, addend=shared_b, live_local=live_b)
        else:
            ids_a, w_a = _route_half(ffn_norm_a_sh, mask_a, live_a)
            mlp_a = self._run_dp_ep_ffn(
                ffn_norm_a_sh, ids_a, w_a,
                live_local=live_a, steering=steering, token_scale=scale_a_sh,
                dependencies=(ffn_norm_b_sh,),
            )
            ids_b, w_b = _route_half(ffn_norm_b_sh, mask_b, live_b)
            mlp_b = self._run_dp_ep_ffn(
                ffn_norm_b_sh, ids_b, w_b,
                live_local=live_b, steering=steering, token_scale=scale_b_sh, dependencies=(mlp_a,),
            )

        if self.post is not None:
            out_a = self.post(mlp_a, res_a, post_a, comb_a, **_mhc_live_kwargs(self.post, live_a))
            out_b = self.post(mlp_b, res_b, post_b, comb_b, **_mhc_live_kwargs(self.post, live_b))
            incoming = (out_a, out_b)
        else:
            incoming = (mlp_a, res_a, post_a, comb_a, mlp_b, res_b, post_b, comb_b)
        return incoming, (next_mix_a, next_mix_b), records, selection

    def __call__(self, incoming, pre_mix, metadata, indices, selection, *, boundary=None, window_cache=None,
                 image_mask=None, engram_projected=None, engram_gathered=None, engram_overlap=None,
                 engram_project=None, ffn_engram_overlaps=None, shard_inputs=None, has_draft_ctx: bool = False):
        if getattr(self, "dp_ep_cp", False):
            return self._run_dp_ep_cp(incoming, pre_mix, metadata, indices, selection,
                window_cache=window_cache, image_mask=image_mask, shard_inputs=shard_inputs)
        if getattr(self, "row_shard_dma", False):
            return self._run_row_shard_dma(incoming, pre_mix, metadata, indices, selection,
                window_cache=window_cache, image_mask=image_mask, engram_projected=engram_projected,
                engram_gathered=engram_gathered, engram_overlap=engram_overlap, engram_project=engram_project,
                ffn_engram_overlaps=ffn_engram_overlaps, shard_inputs=shard_inputs)
        if getattr(self, "row_shard_roce", False):
            return self._run_row_shard_roce(incoming, pre_mix, metadata, indices, selection,
                window_cache=window_cache, image_mask=image_mask,
                engram_projected=engram_projected, engram_gathered=engram_gathered,
                ffn_engram_overlaps=ffn_engram_overlaps, shard_inputs=shard_inputs)
        if self.engram is not None:
            if engram_gathered is not None:
                incoming = (self.engram.mix(incoming[0], self.engram.project_gathered(engram_gathered), metadata),)
            elif engram_projected is not None:
                incoming = (self.engram.mix(incoming[0], engram_projected, metadata),)
            else:
                incoming = (self.engram(incoming[0], metadata),)
        h = getattr(self, "half_tokens", 0)
        pipelined_attn = getattr(self, "pipelined_attn", None)
        pipelined_attn_hc = getattr(self, "pipelined_attn_hc", False)
        pipelined_ffn = getattr(self, "pipelined_ffn", False)
        if pipelined_attn == "full":
            if pipelined_attn_hc:
                mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                pre_mix_a, pre_mix_b = pre_mix
                attn_mix_a = torch.empty_like(pre_mix_a)
                res_a, post_a, comb_a, norm_a = self.attention_hc(
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                wc = self.attention.init_window_cache(metadata, norm_a.device) if window_cache is None else window_cache
                out_a = self.attention.run_half(norm_a, metadata, selection, indices=indices, window_cache=wc, half_idx=0)
                mlp_b = self.incoming_mlp_reduce.finish(p_mlp_b, out_a)
                p_att_a = self.cr_att_0.start(out_a, dependencies=(mlp_b,))
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b = self.attention_hc(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                out_b = self.attention.run_half(norm_b, metadata, selection, indices=indices, window_cache=wc, half_idx=1)
            else:
                src = incoming[0]
                attn_mix_a = torch.empty_like(pre_mix[:h])
                res_a, post_a, comb_a, norm_a = self.attention_hc(src[:h], pre_mix=pre_mix[:h], pre_out=attn_mix_a)
                wc = self.attention.init_window_cache(metadata, norm_a.device) if window_cache is None else window_cache
                out_a = self.attention.run_half(norm_a, metadata, selection, indices=indices, window_cache=wc, half_idx=0)
                p_att_a = self.cr_att_0.start(out_a, dependencies=(out_a,))
                attn_mix_b = torch.empty_like(pre_mix[h:])
                res_b, post_b, comb_b, norm_b = self.attention_hc(src[h:], pre_mix=pre_mix[h:], pre_out=attn_mix_b)
                out_b = self.attention.run_half(norm_b, metadata, selection, indices=indices, window_cache=wc, half_idx=1)
            records = (wc, None)
            if self.attention.mode == "prefill":
                self.attention.commit(metadata.lengths, records, metadata)
            att_a = self.cr_att_0.finish(p_att_a, out_b)
        elif pipelined_attn == "mla_wo":
            if pipelined_attn_hc:
                mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                pre_mix_a, pre_mix_b = pre_mix
                attn_mix_a = torch.empty_like(pre_mix_a)
                res_a, post_a, comb_a, norm_a = self.attention_hc(
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                mlp_b = self.incoming_mlp_reduce.finish(p_mlp_b, norm_a)
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b = self.attention_hc(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                normalized = torch.cat((norm_a, norm_b), dim=0)
            else:
                attn_mix = torch.empty_like(pre_mix)
                residual, post, comb, normalized = self.attention_hc(*incoming, pre_mix=pre_mix, pre_out=attn_mix)
                res_a, res_b = residual[:h], residual[h:]
                post_a, post_b = post[:h], post[h:]
                comb_a, comb_b = comb[:h], comb[h:]
                attn_mix_a, attn_mix_b = attn_mix[:h], attn_mix[h:]
            pending_engram = None
            if engram_overlap is not None:
                prepare_engram, cr_engram, bounds, engram_state, use_gather = engram_overlap
                if prepare_engram is not None:
                    engram_state["engram"] = prepare_engram
                    if use_gather:
                        engram_state["partial"] = prepare_engram.lookup_local(normalized, metadata)
                    else:
                        engram_state["partial"] = prepare_engram.project(normalized, metadata).view(-1, 5120)
                begin, end = bounds
                slice_fn = getattr(engram_state.get("engram"), "slice_exchange_chunk", None)
                eng_src = (
                    slice_fn(engram_state["partial"], begin, end)
                    if slice_fn is not None else engram_state["partial"][begin:end]
                )
                pending_engram = _start_concurrent(
                    cr_engram, eng_src, dependencies=(normalized,), copy_input=False)
            prefix_state = self.attention.run_prefix(normalized, metadata, selection,
                indices=indices, window_cache=window_cache)
            _, wc, selection, _, _, kv_records = prefix_state
            out_a = self.attention.run_mla_wo_half(prefix_state, metadata, indices=indices, half_idx=0)
            att0_deps = ()
            if pending_engram is not None:
                engram_chunk = cr_engram.finish(pending_engram, out_a)
                engram_state["chunks"].append(engram_chunk)
                att0_deps = (engram_chunk,)
            p_att_a = self.cr_att_0.start(out_a, dependencies=att0_deps)
            out_b = self.attention.run_mla_wo_half(prefix_state, metadata, indices=indices, half_idx=1)
            records = (wc, kv_records)
            if self.attention.mode == "prefill":
                self.attention.commit(metadata.lengths, records, metadata)
            att_a = self.cr_att_0.finish(p_att_a, out_b)
        else:
            pending_attn_hc = None
            attn_split_live_kwargs = {}
            attn_prequant_v = attn_prequant_s = attn_prequant_smma = None
            if pipelined_attn_hc:
                mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                pre_mix_a, pre_mix_b = pre_mix
                attn_mix_a = torch.empty_like(pre_mix_a)
                res_a, post_a, comb_a, norm_a = self.attention_hc(
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                mlp_b = self.incoming_mlp_reduce.finish(p_mlp_b, norm_a)
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b = self.attention_hc(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                normalized = torch.cat((norm_a, norm_b), dim=0)
                residual = post = comb = attn_mix = None
            elif boundary is None:
                if getattr(self, "split_mhc", False):
                    attn_split_live_kwargs = (
                        {"live_tokens": metadata.live_counts[:1]}
                        if (
                            getattr(self.attention_hc, "live_tokens_gating", False)
                            and getattr(metadata, "live_counts", None) is not None
                        )
                        else {}
                    )
                    if len(incoming) == 5 and getattr(self, "attn_fused_mhc", None) is not None:
                        prev_routed, prev_shared, prev_res, prev_post, prev_comb = incoming
                        residual, normalized, attn_prequant_v, attn_prequant_s = self.attn_fused_mhc(
                            prev_routed, prev_res, prev_post, prev_comb,
                            pre_mix=pre_mix, input_addend=prev_shared,
                        )
                    elif getattr(self.attention_hc, "native_mxfp8_mma", False):
                        (
                            residual,
                            normalized,
                            attn_prequant_v,
                            attn_prequant_s,
                            attn_prequant_smma,
                        ) = self.attention_hc.post_y_norm(
                            *incoming, pre_mix=pre_mix, return_mma=True, **attn_split_live_kwargs
                        )
                    else:
                        residual, normalized, attn_prequant_v, attn_prequant_s = self.attention_hc.post_y_norm(
                            *incoming, pre_mix=pre_mix, **attn_split_live_kwargs)
                    if getattr(self, "ffn_fused_mhc", None) is not None or getattr(self, "dp_ep", False):
                        pending_attn_hc = self.attention_hc.start_sinkhorn(
                            residual, normalized, **attn_split_live_kwargs
                        )
                    post = comb = attn_mix = None
                else:
                    attn_mix = torch.empty_like(pre_mix)
                    attn_hc_live_kwargs = (
                        {"live_tokens": metadata.live_counts[:1]}
                        if (
                            getattr(self.attention_hc, "live_tokens_gating", False)
                            and getattr(metadata, "live_counts", None) is not None
                        )
                        else {}
                    )
                    residual, post, comb, normalized = self.attention_hc(
                        *incoming, pre_mix=pre_mix, pre_out=attn_mix, **attn_hc_live_kwargs
                    )
            else:
                (residual, post, comb, normalized), attn_mix = boundary
            pending_engram = None
            if engram_overlap is not None:
                prepare_engram, cr_engram, bounds, engram_state, use_gather = engram_overlap
                if prepare_engram is not None:
                    engram_state["engram"] = prepare_engram
                    if use_gather:
                        engram_state["partial"] = prepare_engram.lookup_local(normalized, metadata)
                    else:
                        engram_state["partial"] = prepare_engram.project(normalized, metadata).view(-1, 5120)
                begin, end = bounds
                slice_fn = getattr(engram_state.get("engram"), "slice_exchange_chunk", None)
                eng_src = (
                    slice_fn(engram_state["partial"], begin, end)
                    if slice_fn is not None else engram_state["partial"][begin:end]
                )
                pending_engram = _start_concurrent(
                    cr_engram, eng_src, dependencies=(normalized,), copy_input=False)
            attn_kwargs = {}
            if attn_prequant_v is not None and attn_prequant_s is not None:
                hidden = normalized.shape[1]
                qkv_srows = attn_prequant_s.view(1, normalized.shape[0], hidden // 32)
                qkv_smma = (
                    attn_prequant_smma
                    if attn_prequant_smma is not None
                    else pack_mxfp8_scale_mma(attn_prequant_s, hidden)
                )
                attn_kwargs["qkv_encoded_bases"] = (
                    attn_prequant_v.view(torch.float8_e4m3fn),
                    qkv_srows,
                    qkv_smma,
                )
            attended, records, selection = self.attention(normalized, metadata, selection,
                indices=indices, window_cache=window_cache, **attn_kwargs)
            # The argument tuple and its source tensors both retain the QKV bases.
            attn_kwargs = qkv_srows = qkv_smma = None
            attn_prequant_v = attn_prequant_s = attn_prequant_smma = None
            att_reduce_deps = ()
            if pending_engram is not None:
                engram_chunk = cr_engram.finish(pending_engram, attended)
                engram_state["chunks"].append(engram_chunk)
                att_reduce_deps = (engram_chunk,)
        if self.has_image_mask:
            if image_mask is None:
                image_mask = metadata.token_ids >= 129280
        else:
            image_mask = None
        steering = getattr(self, "steering", None)
        token_scale = getattr(metadata, "steering_scale", None)
        if steering is not None and token_scale is None:
            raise ValueError("steering-enabled decoder layer requires per-token scale")
        if pipelined_ffn:
            if self.pipelined_attn is None:
                if not self.pipelined_attn_hc:
                    res_a, res_b = residual[:h], residual[h:]
                    post_a, post_b = post[:h], post[h:]
                    comb_a, comb_b = comb[:h], comb[h:]
                    attn_mix_a, attn_mix_b = attn_mix[:h], attn_mix[h:]
                att_a = self.att_reduce_0(attended[:h], dependencies=att_reduce_deps)
                out_b = attended[h:]
            p_att_b = self.cr_att_1.start(out_b, dependencies=(att_a,))
            if steering is not None:
                att_a = steer_attention(att_a, steering, token_scale[:h])
            next_mix_a = torch.empty_like(attn_mix_a)
            res_a, post_a, comb_a, norm_a = self.ffn_hc(
                att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a)
            valid = metadata.live_counts[:1] if getattr(self, "has_valid_tokens", False) else None
            mask_a = None if image_mask is None else image_mask[:h]
            logits_a = self.router_projection(norm_a)
            route_a_kwargs = {"num_valid_tokens": valid.clamp(0, h).to(torch.int32)} if valid is not None else {}
            route_a = self.router(logits_a, image_mask=mask_a, **route_a_kwargs)
            ids_a, weights_a = self._ep_local_routes(route_a.ids, route_a.weights)
            routed_a = self.experts(norm_a, ids_a, weights_a,
                router_logits=None if getattr(self, "ep_local_only", False) else logits_a,
                selected_logits=None if getattr(self, "ep_local_only", False) else route_a.selected_logits,
                image_mask=mask_a)
            if steering is None and getattr(self.shared, "supports_residual", False):
                partial_a = self.shared(norm_a, residual=routed_a)
            else:
                shared_a = self.shared(norm_a)
                if steering is not None:
                    shared_a = steer_shared_expert(shared_a, steering, token_scale[:h])
                partial_a = routed_a + shared_a
            att_b = self.cr_att_1.finish(p_att_b, partial_a)

            p_mlp_a = self.cr_mlp_0.start(partial_a, dependencies=(att_b,))
            if steering is not None:
                att_b = steer_attention(att_b, steering, token_scale[h:])
            next_mix_b = torch.empty_like(attn_mix_b)
            res_b, post_b, comb_b, norm_b = self.ffn_hc(
                att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b)
            mask_b = None if image_mask is None else image_mask[h:]
            logits_b = self.router_projection(norm_b)
            route_b_kwargs = {"num_valid_tokens": (valid - h).clamp(0, h).to(torch.int32)} if valid is not None else {}
            route_b = self.router(logits_b, image_mask=mask_b, **route_b_kwargs)
            ids_b, weights_b = self._ep_local_routes(route_b.ids, route_b.weights)
            routed_b = self.experts(norm_b, ids_b, weights_b,
                router_logits=None if getattr(self, "ep_local_only", False) else logits_b,
                selected_logits=None if getattr(self, "ep_local_only", False) else route_b.selected_logits,
                image_mask=mask_b)
            if steering is None and getattr(self.shared, "supports_residual", False):
                partial_b = self.shared(norm_b, residual=routed_b)
            else:
                shared_b = self.shared(norm_b)
                if steering is not None:
                    shared_b = steer_shared_expert(shared_b, steering, token_scale[h:])
                partial_b = routed_b + shared_b
            mlp_a = self.cr_mlp_0.finish(p_mlp_a, partial_b)

            p_mlp_b = self.cr_mlp_1.start(partial_b, dependencies=(mlp_a,))
            if self.defer_mlp_b:
                incoming = (mlp_a, res_a, post_a, comb_a, p_mlp_b, res_b, post_b, comb_b)
                next_mix = (next_mix_a, next_mix_b)
            elif self.post is not None:
                out_a = self.post(mlp_a, res_a, post_a, comb_a)
                finish_dep = out_a
                if engram_project is not None:
                    consumer_engram, engram_state = engram_project
                    projected = consumer_engram.project_gathered(engram_state["chunks"])
                    engram_state["projected"] = projected
                    finish_dep = projected
                next_mix = torch.cat((next_mix_a, next_mix_b), dim=0)
                mlp_b = self.cr_mlp_1.finish(p_mlp_b, finish_dep)
                out_b = self.post(mlp_b, res_b, post_b, comb_b)
                incoming = (torch.cat((out_a, out_b), dim=0),)
            else:
                res_full = torch.cat((res_a, res_b), dim=0)
                post_full = torch.cat((post_a, post_b), dim=0)
                comb_full = torch.cat((comb_a, comb_b), dim=0)
                next_mix = torch.cat((next_mix_a, next_mix_b), dim=0)
                mlp_b = self.cr_mlp_1.finish(p_mlp_b, res_full)
                mlp_full = torch.cat((mlp_a, mlp_b), dim=0)
                incoming = (mlp_full, res_full, post_full, comb_full)
            return incoming, next_mix, records, selection

        if getattr(self, "split_mhc", False):
            ffn_split_live_kwargs = (
                {"live_tokens": metadata.live_counts[:1]}
                if (
                    getattr(self.ffn_hc, "live_tokens_gating", False)
                    and getattr(metadata, "live_counts", None) is not None
                )
                else {}
            )
            post_split_live_kwargs = (
                {"live_tokens": metadata.live_counts[:1]}
                if (
                    self.post is not None
                    and getattr(self.post, "live_tokens_gating", False)
                    and getattr(metadata, "live_counts", None) is not None
                )
                else {}
            )
            if getattr(self, "dp_ep", False):
                if self.attention_hc is not None:
                    if pending_attn_hc is None:
                        pending_attn_hc = self.attention_hc.start_sinkhorn(
                            residual, attended, **attn_split_live_kwargs
                        )
                    if steering is not None:
                        attended = steer_attention(attended, steering, token_scale)
                    post, comb, attn_mix = self.attention_hc.finish_sinkhorn(pending_attn_hc, attended)
                    # The joined handle owns FP32 partials and the previous four-stream residual.
                    del pending_attn_hc
                elif steering is not None:
                    attended = steer_attention(attended, steering, token_scale)
                ffn_prequant_smma = None
                if getattr(self.ffn_hc, "native_mxfp8_mma", False):
                    (
                        residual,
                        normalized,
                        ffn_prequant_v,
                        ffn_prequant_s,
                        ffn_prequant_smma,
                    ) = self.ffn_hc.post_y_norm(
                        attended, residual, post, comb, pre_mix=attn_mix, return_mma=True,
                        **ffn_split_live_kwargs,
                    )
                else:
                    residual, normalized, ffn_prequant_v, ffn_prequant_s = self.ffn_hc.post_y_norm(
                        attended, residual, post, comb, pre_mix=attn_mix, **ffn_split_live_kwargs
                    )
                del attended, post, comb, attn_mix
                pending_ffn_hc = self.ffn_hc.start_sinkhorn(
                    residual, normalized, **ffn_split_live_kwargs
                )
                shared_encoded_bases = None
                if getattr(self, "shared_uses_prequant", False):
                    if ffn_prequant_v is None or ffn_prequant_s is None:
                        raise RuntimeError("split mHC shared prequantization expected MXFP8 activation bases")
                    hidden = normalized.shape[1]
                    shared_srows = ffn_prequant_s.view(1, normalized.shape[0], hidden // 32)
                    shared_smma = (
                        ffn_prequant_smma
                        if ffn_prequant_smma is not None
                        else pack_mxfp8_scale_mma(ffn_prequant_s, hidden)
                    )
                    shared_encoded_bases = (
                        ffn_prequant_v.view(torch.float8_e4m3fn),
                        shared_srows,
                        shared_smma,
                    )
                live_local = metadata.live_counts[:1] if getattr(self, "has_valid_tokens", False) else None
                shared_bases_kwargs = (
                    {"shared_encoded_bases": shared_encoded_bases}
                    if shared_encoded_bases is not None
                    else {}
                )
                ep_prequant = None
                if getattr(self, "ep_uses_prequant", False):
                    if ffn_prequant_v is None or ffn_prequant_s is None:
                        raise RuntimeError(
                            "split mHC DP-EP prequantization expected MXFP8 activation tensors"
                        )
                    ep_prequant = (ffn_prequant_v, ffn_prequant_s)
                ep_prequant_kwargs = {"ep_prequant": ep_prequant} if ep_prequant is not None else {}
                if getattr(self, "dp_ep_prefill_tbo", False):
                    output = self._run_dp_ep_ffn_tbo(
                        normalized,
                        image_mask=image_mask,
                        live_local=live_local,
                        steering=steering,
                        token_scale=token_scale,
                        dependencies=(pending_ffn_hc.pre_out,),
                        **shared_bases_kwargs,
                        **ep_prequant_kwargs,
                    )
                else:
                    router_proj_live_kwargs = (
                        {"live_tokens": live_local}
                        if (live_local is not None and getattr(self.router_projection, "live_tokens_gating", False))
                        else {}
                    )
                    router_logits = self.router_projection(normalized, **router_proj_live_kwargs)
                    router_kwargs = {"num_valid_tokens": live_local} if live_local is not None else {}
                    route = self.router(router_logits, image_mask=image_mask, **router_kwargs)
                    output = self._run_dp_ep_ffn(
                        normalized, route.ids, route.weights,
                        live_local=live_local, steering=steering, token_scale=token_scale,
                        dependencies=(pending_ffn_hc.pre_out,),
                        **shared_bases_kwargs,
                        **ep_prequant_kwargs,
                    )
                post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, output)
                incoming = (
                    (self.post(output, residual, post, comb, **post_split_live_kwargs),)
                    if self.post is not None
                    else (output, residual, post, comb)
                )
                return incoming, next_mix, records, selection
            prequant_smma = None
            if getattr(self, "ffn_fused_mhc", None) is not None:
                if pending_attn_hc is None:
                    pending_attn_hc = self.attention_hc.start_sinkhorn(
                        residual, attended, **attn_split_live_kwargs
                    )
                if steering is not None:
                    attended = steer_attention(attended, steering, token_scale)
                post, comb, attn_mix = self.attention_hc.finish_sinkhorn(pending_attn_hc, attended)
                residual, normalized, prequant_v, prequant_s = self.ffn_fused_mhc(
                    attended, residual, post, comb, pre_mix=attn_mix, dependencies=att_reduce_deps)
                pending_ffn_hc = (
                    self.ffn_hc.start_sinkhorn(residual, normalized, **ffn_split_live_kwargs)
                    if getattr(self, "defer_mlp_reduce", False) else None
                )
            else:
                pending_attn_hc = self.attention_hc.start_sinkhorn(
                    residual, attended, **attn_split_live_kwargs
                )
                att_deps = (*att_reduce_deps, pending_attn_hc.pre_out)
                attention_output = self.attention_reduce(attended, dependencies=att_deps)
                if steering is not None:
                    attention_output = steer_attention(attention_output, steering, token_scale)
                post, comb, attn_mix = self.attention_hc.finish_sinkhorn(pending_attn_hc, attention_output)
                if getattr(self.ffn_hc, "native_mxfp8_mma", False):
                    (
                        residual,
                        normalized,
                        prequant_v,
                        prequant_s,
                        prequant_smma,
                    ) = self.ffn_hc.post_y_norm(
                        attention_output, residual, post, comb, pre_mix=attn_mix, return_mma=True,
                        **ffn_split_live_kwargs,
                    )
                else:
                    residual, normalized, prequant_v, prequant_s = self.ffn_hc.post_y_norm(
                        attention_output, residual, post, comb, pre_mix=attn_mix,
                        **ffn_split_live_kwargs,
                    )
                pending_ffn_hc = None
            router_proj_live_kwargs = (
                {"live_tokens": metadata.live_counts[:1]}
                if (
                    getattr(self, "has_valid_tokens", False)
                    and getattr(self.router_projection, "live_tokens_gating", False)
                )
                else {}
            )
            router_logits = self.router_projection(normalized, **router_proj_live_kwargs)
            shared_encoded_bases = None
            if getattr(self, "shared_uses_prequant", False):
                if prequant_v is None or prequant_s is None:
                    raise RuntimeError("split mHC shared prequantization expected MXFP8 activation bases")
                hidden = normalized.shape[1]
                shared_srows = prequant_s.view(1, normalized.shape[0], hidden // 32)
                shared_smma = (
                    prequant_smma
                    if prequant_smma is not None
                    else pack_mxfp8_scale_mma(prequant_s, hidden)
                )
                shared_encoded_bases = (
                    prequant_v.view(torch.float8_e4m3fn),
                    shared_srows,
                    shared_smma,
                )
            concurrent_start_kwargs = (
                {"encoded_bases": shared_encoded_bases} if shared_encoded_bases is not None else {}
            )
            pending = (
                None
                if self.concurrent_shared is None
                else self.concurrent_shared.start(
                    normalized, anchors=(router_logits,), dependencies=(router_logits,),
                    **concurrent_start_kwargs,
                )
            )
            router_kwargs = ({"num_valid_tokens": metadata.live_counts[:1]}
                             if getattr(self, "has_valid_tokens", False) else {})
            route = self.router(router_logits, image_mask=image_mask, **router_kwargs)
            expert_kwargs = dict(router_kwargs)
            if has_draft_ctx and getattr(self.experts, "accepts_draft_ctx", False):
                expert_kwargs["has_draft_ctx"] = True
            route_ids, route_weights = self._ep_local_routes(route.ids, route.weights)
            routed = self.experts(normalized, route_ids, route_weights,
                                  router_logits=None if getattr(self, "ep_local_only", False) else router_logits,
                                  selected_logits=None if getattr(self, "ep_local_only", False) else route.selected_logits,
                                  image_mask=image_mask,
                                  prequant_a_values=prequant_v, prequant_a_scales=prequant_s, **expert_kwargs)
            shared_call_kwargs = (
                {"live_tokens": metadata.live_counts[:1]}
                if (getattr(self, "has_valid_tokens", False) and getattr(self.shared, "accepts_live_tokens", False))
                else {}
            )
            if shared_encoded_bases is not None:
                shared_call_kwargs["encoded_bases"] = shared_encoded_bases
            if pending_ffn_hc is not None:
                shared = (self.shared(normalized, **shared_call_kwargs) if self.concurrent_shared is None
                          else self.concurrent_shared.finish(pending, routed))
                if steering is not None:
                    shared = steer_shared_expert(shared, steering, token_scale)
                post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, shared)
                incoming = (routed, shared, residual, post, comb)
            else:
                if (steering is None
                        and self.concurrent_shared is None
                        and not getattr(self.mlp_reduce, "fused_addend", False)
                        and getattr(self.shared, "supports_residual", False)):
                    summed = self.shared(normalized, residual=routed, **shared_call_kwargs)
                    pending_ffn_hc = self.ffn_hc.start_sinkhorn(
                        residual, summed, **ffn_split_live_kwargs
                    )
                    output = self.mlp_reduce(summed, dependencies=(pending_ffn_hc.pre_out,))
                else:
                    shared = (self.shared(normalized, **shared_call_kwargs) if self.concurrent_shared is None
                              else self.concurrent_shared.finish(pending, routed))
                    if steering is not None:
                        shared = steer_shared_expert(shared, steering, token_scale)
                    pending_ffn_hc = self.ffn_hc.start_sinkhorn(
                        residual, shared, routed, **ffn_split_live_kwargs
                    )
                    output = (self.mlp_reduce(routed, addend=shared, dependencies=(pending_ffn_hc.pre_out,))
                              if getattr(self.mlp_reduce, "fused_addend", False)
                              else self.mlp_reduce(routed + shared, dependencies=(pending_ffn_hc.pre_out,)))
                post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, output)
                incoming = ((self.post(output, residual, post, comb, **post_split_live_kwargs),)
                            if self.post is not None
                            else (output, residual, post, comb))
            return incoming, next_mix, records, selection

        if getattr(self, "dp_ep", False):
            if steering is not None:
                attended = steer_attention(attended, steering, token_scale)
            next_mix = torch.empty_like(attn_mix)
            live_local = metadata.live_counts[:1] if getattr(self, "has_valid_tokens", False) else None
            ffn_hc_live_kwargs = (
                {"live_tokens": live_local}
                if (live_local is not None and getattr(self.ffn_hc, "live_tokens_gating", False))
                else {}
            )
            residual, post, comb, normalized = self.ffn_hc(attended, residual, post, comb,
                pre_mix=attn_mix, pre_out=next_mix, **ffn_hc_live_kwargs)
            if getattr(self, "dp_ep_prefill_tbo", False):
                output = self._run_dp_ep_ffn_tbo(
                    normalized,
                    image_mask=image_mask,
                    live_local=live_local,
                    steering=steering,
                    token_scale=token_scale,
                )
            else:
                router_proj_live_kwargs = (
                    {"live_tokens": live_local}
                    if (live_local is not None and getattr(self.router_projection, "live_tokens_gating", False))
                    else {}
                )
                router_logits = self.router_projection(normalized, **router_proj_live_kwargs)
                router_kwargs = {"num_valid_tokens": live_local} if live_local is not None else {}
                route = self.router(router_logits, image_mask=image_mask, **router_kwargs)
                output = self._run_dp_ep_ffn(
                    normalized, route.ids, route.weights,
                    live_local=live_local, steering=steering, token_scale=token_scale,
                )
            post_live_kwargs = (
                {"live_tokens": live_local}
                if (live_local is not None and self.post is not None and getattr(self.post, "live_tokens_gating", False))
                else {}
            )
            incoming = ((self.post(output, residual, post, comb, **post_live_kwargs),) if self.post is not None
                        else (output, residual, post, comb))
            return incoming, next_mix, records, selection

        attention_output = (self.attention_reduce(attended, dependencies=att_reduce_deps)
                            if att_reduce_deps else self.attention_reduce(attended))
        if steering is not None:
            attention_output = steer_attention(attention_output, steering, token_scale)
        next_mix = torch.empty_like(attn_mix)
        live_local = metadata.live_counts[:1] if getattr(self, "has_valid_tokens", False) else None
        ffn_hc_live_kwargs = (
            {"live_tokens": live_local}
            if (live_local is not None and getattr(self.ffn_hc, "live_tokens_gating", False))
            else {}
        )
        residual, post, comb, normalized = self.ffn_hc(attention_output, residual, post, comb,
            pre_mix=attn_mix, pre_out=next_mix, **ffn_hc_live_kwargs)
        router_proj_live_kwargs = (
            {"live_tokens": live_local}
            if (live_local is not None and getattr(self.router_projection, "live_tokens_gating", False))
            else {}
        )
        router_logits = self.router_projection(normalized, **router_proj_live_kwargs)
        pending = (
            None
            if self.concurrent_shared is None
            else self.concurrent_shared.start(
                normalized, anchors=(router_logits,), dependencies=(router_logits,)
            )
        )
        router_kwargs = ({"num_valid_tokens": metadata.live_counts[:1]}
                         if getattr(self, "has_valid_tokens", False) else {})
        route = self.router(router_logits, image_mask=image_mask, **router_kwargs)
        expert_kwargs = dict(router_kwargs)
        if has_draft_ctx and getattr(self.experts, "accepts_draft_ctx", False):
            expert_kwargs["has_draft_ctx"] = True
        route_ids, route_weights = self._ep_local_routes(route.ids, route.weights)
        routed = self.experts(normalized, route_ids, route_weights,
                              router_logits=None if getattr(self, "ep_local_only", False) else router_logits,
                              selected_logits=None if getattr(self, "ep_local_only", False) else route.selected_logits,
                              image_mask=image_mask, **expert_kwargs)
        shared_live_kwargs = (
            {"live_tokens": metadata.live_counts[:1]}
            if (getattr(self, "has_valid_tokens", False) and getattr(self.shared, "accepts_live_tokens", False))
            else {}
        )
        if (steering is None
                and self.concurrent_shared is None
                and not getattr(self.mlp_reduce, "fused_addend", False)
                and getattr(self.shared, "supports_residual", False)):
            output = self.mlp_reduce(self.shared(normalized, residual=routed, **shared_live_kwargs))
        else:
            shared = (self.shared(normalized, **shared_live_kwargs) if self.concurrent_shared is None
                      else self.concurrent_shared.finish(pending, routed))
            if steering is not None:
                shared = steer_shared_expert(shared, steering, token_scale)
            output = (self.mlp_reduce(routed, addend=shared)
                      if getattr(self.mlp_reduce, "fused_addend", False) else self.mlp_reduce(routed + shared))
        post_live_kwargs = (
            {"live_tokens": live_local}
            if (live_local is not None and self.post is not None and getattr(self.post, "live_tokens_gating", False))
            else {}
        )
        incoming = ((self.post(output, residual, post, comb, **post_live_kwargs),) if self.post is not None
                    else (output, residual, post, comb))
        return incoming, next_mix, records, selection

    def _ep_local_routes(self, route_ids, route_weights):
        if not getattr(self, "ep_local_only", False):
            return route_ids, route_weights
        if getattr(getattr(self, "router", None), "ep_local_fused", False):
            return route_ids, route_weights
        return filter_local_ep_routes(
            route_ids,
            route_weights,
            rank=self.ep_rank_tensor,
            world_size=self.world_size,
            total_experts=self.ep_total_experts,
            layout=self.ep_expert_layout,
        )

    def _run_dp_ep_ffn(
        self,
        normalized,
        route_ids,
        route_weights,
        *,
        live_local=None,
        steering=None,
        token_scale=None,
        dependencies=(),
        shared_encoded_bases=None,
        ep_prequant=None,
    ):
        """Run EP-MoE + Shared MLP across 1 strip or sequential strips."""
        num_strips = getattr(self, "ep_num_strips", 1)
        # Disabled on single-strip and sequential-strip DP-EP decode/verify
        # Wide-decode profiling finding: splitting `shared.forward_down` across
        # `ep_a2a.start_combine()` / `finish_combine()` triggers two compounding
        # wide-decode regressions on 4x RTX PRO 6000 Blackwell (325 W/card):
        # 1. `start_combine()` calls `_materialize_async_input(ep_out)` ->
        #    `torch.ops.flare.snapshot`, emitting `triton_poi_fused_snapshot_8`
        #    (`bf16[8192, 5120]` = 80 MiB x 40 layers = 6.4 GiB/step serial DRAM
        #    copy = +2.14 ms/step at C=32, +2.36 ms/step at C=64).
        # 2. `EpCombinePushLaunch` occupies all 188 SMs, so concurrent side-stream
        #    `shared.forward_down` causes 2.0-4.8x SM contention (+1.0-1.2 ms/step
        #    across DenseGemm, mxfp8FusedAct, and shadow route probe).
        # Running full `self.shared(normalized)` behind `start_dispatch ->
        # finish_dispatch` followed by blocking `self.ep_a2a.combine()` incurs
        # zero `flare.snapshot` copies and zero combine-stage SM contention.
        # (`PreparedEpAllToAll.finish_combine(addend=...)` remains active for
        # two-channel TBO prefill `defer_shared_b`.)
        overlap_shared_down = False
        if num_strips <= 1:
            dispatch_prequant_kwargs = (
                {"prequant_values": ep_prequant[0], "prequant_scales": ep_prequant[1]}
                if ep_prequant is not None
                else {}
            )
            ep_pending = self.ep_a2a.start_dispatch(
                normalized,
                route_ids,
                route_weights,
                live_local=live_local,
                dependencies=dependencies,
                **dispatch_prequant_kwargs,
            )
            shared_live_kwargs = (
                {"live_tokens": live_local}
                if (live_local is not None and getattr(self.shared, "accepts_live_tokens", False))
                else {}
            )
            shared_up_kwargs = dict(shared_live_kwargs)
            if shared_encoded_bases is not None:
                shared_up_kwargs["encoded_bases"] = shared_encoded_bases
            if overlap_shared_down:
                shared_mid = self.shared.forward_up(normalized, **shared_up_kwargs)
                ep_vals, ep_scales, ep_ids, ep_weights = self.ep_a2a.finish_dispatch(
                    ep_pending, dependencies=(shared_mid,)
                )
                ep_live = getattr(self.ep_a2a, "ep_valid_tokens", None) if ep_scales is not None else None
                live_kwargs = {"live_tokens": ep_live} if ep_live is not None else {}
                ep_out = self.experts(ep_vals, ep_ids, ep_weights, a_scales=ep_scales, **live_kwargs)
                comb_pending = self.ep_a2a.start_combine(ep_out, live_local=live_local)
                if comb_pending[3] is not None:
                    order_barrier(shared_mid, [comb_pending[3]])
                shared = self.shared.forward_down(shared_mid, **shared_live_kwargs)
                if steering is not None:
                    shared = steer_shared_expert(shared, steering, token_scale)
                return self.ep_a2a.finish_combine(
                    comb_pending, addend=shared, dependencies=(shared,)
                )
            shared = self.shared(normalized, **shared_up_kwargs)
            if steering is not None:
                shared = steer_shared_expert(shared, steering, token_scale)
            ep_vals, ep_scales, ep_ids, ep_weights = self.ep_a2a.finish_dispatch(
                ep_pending, dependencies=(shared,)
            )
            ep_live = getattr(self.ep_a2a, "ep_valid_tokens", None) if ep_scales is not None else None
            live_kwargs = {"live_tokens": ep_live} if ep_live is not None else {}
            ep_out = self.experts(ep_vals, ep_ids, ep_weights, a_scales=ep_scales, **live_kwargs)
            return self.ep_a2a.combine(ep_out, addend=shared, live_local=live_local)

        s_tok = self.ep_strip_tokens
        total_tokens = normalized.shape[0]
        outputs = []
        prev_out = None
        for idx in range(num_strips):
            start = idx * s_tok
            end = min(start + s_tok, total_tokens)
            strip_len = end - start
            norm_s = normalized[start:end]
            ids_s = route_ids[start:end]
            weights_s = route_weights[start:end]
            scale_s = None if steering is None else token_scale[start:end]
            if strip_len < s_tok:
                pad_rows = s_tok - strip_len
                norm_s = torch.nn.functional.pad(norm_s, (0, 0, 0, pad_rows))
                ids_s = torch.nn.functional.pad(ids_s, (0, 0, 0, pad_rows), value=-1)
                weights_s = torch.nn.functional.pad(weights_s, (0, 0, 0, pad_rows))
                if scale_s is not None:
                    pad_spec = (0, pad_rows) if scale_s.ndim == 1 else (0, 0, 0, pad_rows)
                    scale_s = torch.nn.functional.pad(scale_s, pad_spec)
                if live_local is None:
                    tail_live = getattr(self, "ep_tail_live", None)
                    if tail_live is None:
                        raise RuntimeError(
                            f"PreparedLayer missing pre-allocated ep_tail_live for tail strip of {strip_len} tokens"
                        )
                    live_s = tail_live
                else:
                    live_s = (live_local - start).clamp(0, strip_len).to(torch.int32)
            else:
                live_s = None if live_local is None else (live_local - start).clamp(0, s_tok).to(torch.int32)
            # dependencies enforces TorchInductor graph ordering and is intentionally unread in eager custom ops.
            deps = tuple(dependencies) if prev_out is None else (prev_out,)
            dispatch_prequant_kwargs = (
                self._slice_dp_ep_prequant_kwargs(ep_prequant, start, strip_len, s_tok)
                if ep_prequant is not None
                else {}
            )
            ep_pending = self.ep_a2a.start_dispatch(
                norm_s,
                ids_s,
                weights_s,
                live_local=live_s,
                dependencies=deps,
                **dispatch_prequant_kwargs,
            )
            shared_live_kwargs = (
                {"live_tokens": live_s}
                if (live_s is not None and getattr(self.shared, "accepts_live_tokens", False))
                else {}
            )
            shared_up_kwargs = dict(shared_live_kwargs)
            if shared_encoded_bases is not None:
                shared_up_kwargs["encoded_bases"] = _slice_dp_ep_shared_encoded_bases(
                    shared_encoded_bases, start, strip_len, s_tok
                )
            if overlap_shared_down:
                shared_mid = self.shared.forward_up(norm_s, **shared_up_kwargs)
                ep_vals, ep_scales, ep_ids, ep_weights = self.ep_a2a.finish_dispatch(
                    ep_pending, dependencies=(shared_mid,)
                )
                ep_live = getattr(self.ep_a2a, "ep_valid_tokens", None) if ep_scales is not None else None
                live_kwargs = {"live_tokens": ep_live} if ep_live is not None else {}
                ep_out = self.experts(ep_vals, ep_ids, ep_weights, a_scales=ep_scales, **live_kwargs)
                comb_pending = self.ep_a2a.start_combine(ep_out, live_local=live_s)
                if comb_pending[3] is not None:
                    order_barrier(shared_mid, [comb_pending[3]])
                shared_s = self.shared.forward_down(shared_mid, **shared_live_kwargs)
                if steering is not None:
                    shared_s = steer_shared_expert(shared_s, steering, scale_s)
                prev_out = self.ep_a2a.finish_combine(
                    comb_pending, addend=shared_s, dependencies=(shared_s,)
                )
            else:
                shared_s = self.shared(norm_s, **shared_up_kwargs)
                if steering is not None:
                    shared_s = steer_shared_expert(shared_s, steering, scale_s)
                ep_vals, ep_scales, ep_ids, ep_weights = self.ep_a2a.finish_dispatch(
                    ep_pending, dependencies=(shared_s,)
                )
                ep_live = getattr(self.ep_a2a, "ep_valid_tokens", None) if ep_scales is not None else None
                live_kwargs = {"live_tokens": ep_live} if ep_live is not None else {}
                ep_out = self.experts(ep_vals, ep_ids, ep_weights, a_scales=ep_scales, **live_kwargs)
                prev_out = self.ep_a2a.combine(ep_out, addend=shared_s, live_local=live_s)
            outputs.append(prev_out[:strip_len] if strip_len < s_tok else prev_out)
        return torch.cat(outputs, dim=0)

    def _slice_dp_ep_tbo_strip(
        self,
        normalized,
        idx: int,
        *,
        image_mask=None,
        live_local=None,
        steering=None,
        token_scale=None,
    ):
        s_tok = self.ep_strip_tokens
        total_tokens = normalized.shape[0]
        start = idx * s_tok
        end = min(start + s_tok, total_tokens)
        strip_len = end - start
        norm_s = normalized[start:end]
        mask_s = None if image_mask is None else image_mask[start:end]
        scale_s = None if steering is None else token_scale[start:end]
        if strip_len < s_tok:
            pad_rows = s_tok - strip_len
            norm_s = torch.nn.functional.pad(norm_s, (0, 0, 0, pad_rows))
            snapshot = getattr(getattr(getattr(torch, "ops", None), "flare", None), "snapshot", None)
            if snapshot is not None:
                norm_s = snapshot(norm_s)
            if mask_s is not None:
                mask_s = torch.nn.functional.pad(mask_s, (0, pad_rows), value=False)
            if scale_s is not None:
                pad_spec = (0, pad_rows) if scale_s.ndim == 1 else (0, 0, 0, pad_rows)
                scale_s = torch.nn.functional.pad(scale_s, pad_spec)
            if live_local is None:
                tail_live = getattr(self, "ep_tail_live", None)
                if tail_live is None:
                    raise RuntimeError(
                        f"PreparedLayer missing pre-allocated ep_tail_live for tail strip of {strip_len} tokens"
                    )
                live_s = tail_live
            else:
                live_s = (live_local - start).clamp(0, strip_len).to(torch.int32)
        else:
            live_s = None if live_local is None else (live_local - start).clamp(0, s_tok).to(torch.int32)
        return norm_s, mask_s, scale_s, live_s, strip_len

    def _slice_dp_ep_prequant_kwargs(
        self,
        ep_prequant,
        start: int,
        strip_len: int,
        strip_tokens: int,
    ) -> dict:
        """Return contiguous MXFP8 prequant slices for one DP-EP strip, padding a partial tail.

        Handles arbitrary ``ndim >= 1`` (padding dim 0 cleanly via dynamic pad specs) and
        performs ``uint8`` view round-trips around ``F.pad`` when inputs carry FP8/UE8M0
        dtypes (``float8_e4m3fn`` / ``float8_e8m0fnu``) so TorchInductor + CUDA graph
        capture stay safe (matching ``_pad_tail_encoded_bases``: zero FP8 values ``0``
        and neutral UE8M0 unit scales ``127``).
        """
        if ep_prequant is None or strip_len <= 0:
            return {}
        vals_all, scales_all = ep_prequant
        end = start + strip_len
        if start < 0 or end > vals_all.shape[0] or end > scales_all.shape[0]:
            raise ValueError(
                f"DP-EP prequant slice [{start}, {end}) exceeds tensor rows "
                f"(vals={vals_all.shape[0]}, scales={scales_all.shape[0]})"
            )
        vals = vals_all[start:end]
        scales = scales_all[start:end]
        if strip_len < strip_tokens:
            pad_rows = strip_tokens - strip_len

            def _pad_dim0_safe(tensor, fill_byte: int):
                if tensor.ndim < 1:
                    raise ValueError(f"DP-EP prequant tensor must have ndim >= 1, got {tensor.ndim}")
                pad_spec = (0, 0) * (tensor.ndim - 1) + (0, pad_rows)
                uint8_dtype = getattr(torch, "uint8", None)
                orig_dtype = getattr(tensor, "dtype", None)
                if (
                    uint8_dtype is not None
                    and orig_dtype is not None
                    and orig_dtype != uint8_dtype
                    and hasattr(tensor, "view")
                ):
                    return torch.nn.functional.pad(
                        tensor.view(uint8_dtype), pad_spec, value=fill_byte
                    ).view(orig_dtype)
                return torch.nn.functional.pad(tensor, pad_spec, value=fill_byte)

            vals = _pad_dim0_safe(vals, 0)
            scales = _pad_dim0_safe(scales, 127)
            snapshot = getattr(
                getattr(getattr(torch, "ops", None), "flare", None), "snapshot", None
            )
            if snapshot is not None:
                vals = snapshot(vals)
                scales = snapshot(scales)
        return {
            "prequant_values": vals,
            "prequant_scales": scales,
        }

    def _run_dp_ep_ffn_tbo_dual_channel(
        self,
        normalized,
        *,
        ep_a2a_alt,
        image_mask=None,
        live_local=None,
        steering=None,
        token_scale=None,
        dependencies=(),
        shared_encoded_bases=None,
        ep_prequant=None,
    ):
        """Dual-channel two-strip DP-EP overlap across two independent EP All-to-All channels.

        Channel 0 (``self.ep_a2a``) handles even strips and Channel 1 (``ep_a2a_alt``)
        handles odd strips, with disjoint IPC slabs, epoch rings, and unpacked receive
        scratch buffers. Strict auxiliary-stream ordering
        (``dispatch_start(0) -> dispatch_start(1) -> combine_start(0) -> combine_start(1)``)
        and SM reservation on ``self.experts`` overlap:
        - ``dispatch_start(0)`` (aux) with ``route(1)`` (main),
        - ``dispatch_start(1)`` (aux) with ``shared(0) + dispatch_wait(0) + experts(0)`` (main),
        - ``combine_start(0)`` (aux) with ``dispatch_wait(1) + experts(1)`` (main),
        - ``combine_start(1)`` (aux) with ``shared(1) + combine_wait(0)`` (main) when ``ch1``
          supports deferred combine addends (falling back to running ``shared(1)`` before
          ``dispatch_wait(1)`` otherwise).
        """
        ch0 = self.ep_a2a
        ch1 = ep_a2a_alt
        ch0_tok = (ch0._token,) if hasattr(ch0, "_token") else ()
        ch1_tok = (ch1._token,) if hasattr(ch1, "_token") else ()
        num_strips = self.ep_num_strips
        s_tok = self.ep_strip_tokens

        def _route_strip(norm_s, mask_s, live_s):
            router_proj_kwargs = (
                {"live_tokens": live_s}
                if (live_s is not None and getattr(self.router_projection, "live_tokens_gating", False))
                else {}
            )
            logits_s = self.router_projection(norm_s, **router_proj_kwargs)
            router_kwargs = (
                {"num_valid_tokens": live_s}
                if (live_local is not None and live_s is not None)
                else {}
            )
            return self.router(logits_s, image_mask=mask_s, **router_kwargs)

        def _run_shared(norm_s, scale_s, live_s, strip_idx: int, strip_len: int):
            shared_kwargs = (
                {"live_tokens": live_s}
                if (live_s is not None and getattr(self.shared, "accepts_live_tokens", False))
                else {}
            )
            if shared_encoded_bases is not None:
                shared_kwargs["encoded_bases"] = _slice_dp_ep_shared_encoded_bases(
                    shared_encoded_bases, strip_idx * s_tok, strip_len, s_tok
                )
            shared_s = self.shared(norm_s, **shared_kwargs)
            if steering is not None:
                shared_s = steer_shared_expert(shared_s, steering, scale_s)
            return shared_s

        def _strip_ep_prequant_kwargs(strip_idx: int, strip_len: int) -> dict:
            if ep_prequant is None:
                return {}
            return self._slice_dp_ep_prequant_kwargs(
                ep_prequant, strip_idx * s_tok, strip_len, s_tok
            )

        outputs = []
        prev_out = None
        idx = 0
        while idx < num_strips:
            pair_deps = tuple(dependencies) if prev_out is None else (prev_out,)
            norm_0, mask_0, scale_0, live_0, len_0 = self._slice_dp_ep_tbo_strip(
                normalized, idx, image_mask=image_mask, live_local=live_local,
                steering=steering, token_scale=token_scale,
            )
            route_0 = _route_strip(norm_0, mask_0, live_0)
            if idx + 1 >= num_strips:
                ep_pending_0 = ch0.start_dispatch(
                    norm_0,
                    route_0.ids,
                    route_0.weights,
                    live_local=live_0,
                    dependencies=pair_deps,
                    **_strip_ep_prequant_kwargs(idx, len_0),
                )
                shared_0 = _run_shared(norm_0, scale_0, live_0, idx, len_0)
                ep_vals_0, ep_scales_0, ep_ids_0, ep_weights_0 = ch0.finish_dispatch(
                    ep_pending_0, dependencies=(shared_0,)
                )
                ep_live_0 = getattr(ch0, "ep_valid_tokens", None) if ep_scales_0 is not None else None
                live_kwargs_0 = {"live_tokens": ep_live_0} if ep_live_0 is not None else {}
                ep_out_0 = self.experts(ep_vals_0, ep_ids_0, ep_weights_0, a_scales=ep_scales_0, **live_kwargs_0)
                comb_pending_0 = ch0.start_combine(ep_out_0, addend=shared_0, live_local=live_0)
                prev_out = ch0.finish_combine(comb_pending_0)
                outputs.append(prev_out[:len_0] if len_0 < s_tok else prev_out)
                idx += 1
                continue

            ep_pending_0 = ch0.start_dispatch(
                norm_0,
                route_0.ids,
                route_0.weights,
                live_local=live_0,
                dependencies=pair_deps,
                **_strip_ep_prequant_kwargs(idx, len_0),
            )
            norm_1, mask_1, scale_1, live_1, len_1 = self._slice_dp_ep_tbo_strip(
                normalized, idx + 1, image_mask=image_mask, live_local=live_local,
                steering=steering, token_scale=token_scale,
            )
            route_1 = _route_strip(norm_1, mask_1, live_1)
            ep_pending_1 = ch1.start_dispatch(
                norm_1,
                route_1.ids,
                route_1.weights,
                live_local=live_1,
                dependencies=ch0_tok,
                **_strip_ep_prequant_kwargs(idx + 1, len_1),
            )
            shared_0 = _run_shared(norm_0, scale_0, live_0, idx, len_0)
            ep_vals_0, ep_scales_0, ep_ids_0, ep_weights_0 = ch0.finish_dispatch(
                ep_pending_0, dependencies=(shared_0, *ch1_tok)
            )
            ep_live_0 = getattr(ch0, "ep_valid_tokens", None) if ep_scales_0 is not None else None
            live_kwargs_0 = {"live_tokens": ep_live_0} if ep_live_0 is not None else {}
            ep_out_0 = self.experts(ep_vals_0, ep_ids_0, ep_weights_0, a_scales=ep_scales_0, **live_kwargs_0)
            comb_pending_0 = ch0.start_combine(
                ep_out_0, addend=shared_0, live_local=live_0, dependencies=ch1_tok
            )
            defer_shared_1 = bool(getattr(ch1, "supports_deferred_combine_addend", False))
            if not defer_shared_1:
                shared_1 = _run_shared(norm_1, scale_1, live_1, idx + 1, len_1)
                ep_vals_1, ep_scales_1, ep_ids_1, ep_weights_1 = ch1.finish_dispatch(
                    ep_pending_1, dependencies=(shared_1, *ch0_tok)
                )
            else:
                ep_vals_1, ep_scales_1, ep_ids_1, ep_weights_1 = ch1.finish_dispatch(
                    ep_pending_1, dependencies=ch0_tok
                )
            ep_live_1 = getattr(ch1, "ep_valid_tokens", None) if ep_scales_1 is not None else None
            live_kwargs_1 = {"live_tokens": ep_live_1} if ep_live_1 is not None else {}
            ep_out_1 = self.experts(ep_vals_1, ep_ids_1, ep_weights_1, a_scales=ep_scales_1, **live_kwargs_1)
            if defer_shared_1:
                # Overlap strip-1 shared MLP directly with ch1's async combine push rather than
                # exposing ch1 combine with zero main-stream compute after experts(1).
                comb_pending_1 = ch1.start_combine(
                    ep_out_1, live_local=live_1, dependencies=ch0_tok
                )
                tensor_cls = getattr(torch, "Tensor", None)
                if (
                    tensor_cls is not None
                    and isinstance(comb_pending_1, tuple)
                    and len(comb_pending_1) >= 4
                    and isinstance(comb_pending_1[3], tensor_cls)
                ):
                    order_barrier(norm_1, [comb_pending_1[3]])
                    if shared_encoded_bases is not None:
                        order_barrier(shared_encoded_bases[0], [comb_pending_1[3]])
                        order_barrier(shared_encoded_bases[2], [comb_pending_1[3]])
                shared_1 = _run_shared(norm_1, scale_1, live_1, idx + 1, len_1)
                out_0 = ch0.finish_combine(comb_pending_0, dependencies=(shared_1, *ch1_tok))
                out_1 = ch1.finish_combine(comb_pending_1, addend=shared_1, dependencies=(out_0,))
            else:
                comb_pending_1 = ch1.start_combine(
                    ep_out_1, addend=shared_1, live_local=live_1, dependencies=ch0_tok
                )
                out_0 = ch0.finish_combine(comb_pending_0, dependencies=ch1_tok)
                out_1 = ch1.finish_combine(comb_pending_1, dependencies=(out_0,))
            outputs.append(out_0[:len_0] if len_0 < s_tok else out_0)
            outputs.append(out_1[:len_1] if len_1 < s_tok else out_1)
            prev_out = out_1
            idx += 2
        return torch.cat(outputs, dim=0)

    def _run_dp_ep_ffn_tbo(
        self,
        normalized,
        *,
        image_mask=None,
        live_local=None,
        steering=None,
        token_scale=None,
        dependencies=(),
        shared_encoded_bases=None,
        ep_prequant=None,
    ):
        """Two-strip pipelined DP-EP FFN overlap (dual-channel when ``ep_a2a_alt`` is prepared).

        When a second independent EP channel (``self.ep_a2a_alt``) is present and both
        channels support async combine, delegates to ``_run_dp_ep_ffn_tbo_dual_channel``
        to overlap ``dispatch(1)`` with ``experts(0)`` and ``combine(0)`` with ``experts(1)``.
        Otherwise preserves strict sequential single-channel round ownership
        (``start_dispatch(i) -> finish_dispatch(i) -> start_combine(i) -> finish_combine(i)``
        before ``start_dispatch(i + 1)``) while overlapping ``start_dispatch(i)`` with
        ``shared(i)`` and ``start_combine(i)`` with ``route(i + 1)``.
        """
        ep_a2a_alt = getattr(self, "ep_a2a_alt", None)
        if (
            ep_a2a_alt is not None
            and getattr(self.ep_a2a, "supports_async_combine", False)
            and getattr(ep_a2a_alt, "supports_async_combine", False)
        ):
            return self._run_dp_ep_ffn_tbo_dual_channel(
                normalized,
                ep_a2a_alt=ep_a2a_alt,
                image_mask=image_mask,
                live_local=live_local,
                steering=steering,
                token_scale=token_scale,
                dependencies=dependencies,
                shared_encoded_bases=shared_encoded_bases,
                ep_prequant=ep_prequant,
            )
        num_strips = self.ep_num_strips
        s_tok = self.ep_strip_tokens

        def _route_strip(norm_s, mask_s, live_s):
            router_proj_kwargs = (
                {"live_tokens": live_s}
                if (live_s is not None and getattr(self.router_projection, "live_tokens_gating", False))
                else {}
            )
            logits_s = self.router_projection(norm_s, **router_proj_kwargs)
            # Only pass num_valid_tokens when the router was prepared with dynamic
            # valid-token masking (`live_local is not None`). For padded tail strips
            # without dynamic `live_local`, `ep_tail_live` masks padded rows inside
            # `ep_a2a.start_dispatch` / `combine` instead.
            router_kwargs = (
                {"num_valid_tokens": live_s}
                if (live_local is not None and live_s is not None)
                else {}
            )
            return self.router(logits_s, image_mask=mask_s, **router_kwargs)

        norm_s, mask_s, scale_s, live_s, strip_len = self._slice_dp_ep_tbo_strip(
            normalized, 0, image_mask=image_mask, live_local=live_local,
            steering=steering, token_scale=token_scale,
        )
        route_s = _route_strip(norm_s, mask_s, live_s)
        outputs = []
        prev_out = None
        for idx in range(num_strips):
            deps = tuple(dependencies) if prev_out is None else (prev_out,)
            dispatch_prequant_kwargs = (
                self._slice_dp_ep_prequant_kwargs(ep_prequant, idx * s_tok, strip_len, s_tok)
                if ep_prequant is not None
                else {}
            )
            ep_pending = self.ep_a2a.start_dispatch(
                norm_s,
                route_s.ids,
                route_s.weights,
                live_local=live_s,
                dependencies=deps,
                **dispatch_prequant_kwargs,
            )
            shared_kwargs = (
                {"live_tokens": live_s}
                if (live_s is not None and getattr(self.shared, "accepts_live_tokens", False))
                else {}
            )
            if shared_encoded_bases is not None:
                shared_kwargs["encoded_bases"] = _slice_dp_ep_shared_encoded_bases(
                    shared_encoded_bases, idx * s_tok, strip_len, s_tok
                )
            shared_s = self.shared(norm_s, **shared_kwargs)
            if steering is not None:
                shared_s = steer_shared_expert(shared_s, steering, scale_s)
            ep_vals, ep_scales, ep_ids, ep_weights = self.ep_a2a.finish_dispatch(
                ep_pending, dependencies=(shared_s,)
            )
            ep_live = getattr(self.ep_a2a, "ep_valid_tokens", None) if ep_scales is not None else None
            live_kwargs = {"live_tokens": ep_live} if ep_live is not None else {}
            ep_out = self.experts(ep_vals, ep_ids, ep_weights, a_scales=ep_scales, **live_kwargs)
            if idx + 1 < num_strips:
                comb_pending = self.ep_a2a.start_combine(
                    ep_out, addend=shared_s, live_local=live_s
                )
                next_norm, next_mask, next_scale, next_live, next_len = self._slice_dp_ep_tbo_strip(
                    normalized, idx + 1, image_mask=image_mask, live_local=live_local,
                    steering=steering, token_scale=token_scale,
                )
                next_route = _route_strip(next_norm, next_mask, next_live)
                prev_out = self.ep_a2a.finish_combine(
                    comb_pending, dependencies=(next_route.ids, next_route.weights)
                )
                outputs.append(prev_out[:strip_len] if strip_len < s_tok else prev_out)
                norm_s, mask_s, scale_s, live_s, strip_len = (
                    next_norm, next_mask, next_scale, next_live, next_len
                )
                route_s = next_route
            else:
                comb_pending = self.ep_a2a.start_combine(
                    ep_out, addend=shared_s, live_local=live_s
                )
                prev_out = self.ep_a2a.finish_combine(comb_pending)
                outputs.append(prev_out[:strip_len] if strip_len < s_tok else prev_out)
        return torch.cat(outputs, dim=0)


class PreparedEpHelperLayer:
    """Zero-live DP-EP decoder-tail helper participating in EP All-to-All barriers.

    Used on layers ``decoder_start..num_layers-1`` of ``coexec_prefill`` graphs so a
    non-terminal encoder prefill rank executes all 40 ``FullMainOnly`` EP barriers
    lockstep with sibling ``Decode`` / ``SplitVerify`` / ``SpecWidthOne`` ranks: each
    helper layer dispatches ``live_local = 0``, runs local routed experts only on
    received remote tokens (``ep_valid_tokens``), and combines with ``live_local = 0``
    without touching attention, KV/window caches, mHC, router, or shared MLP.
    """

    def __init__(
        self,
        layer_index: int,
        weights,
        *,
        hidden_size: int,
        top_k: int,
        dtype: torch.dtype,
        device: torch.device,
        ep_runtime,
        ep_dispatch_codec: str,
        ep_hetero_recv_tokens: int,
        ep_expert_layout: str,
        session,
        name: str,
        workspace,
        examples=None,
    ):
        if ep_runtime is None:
            raise ValueError("PreparedEpHelperLayer requires ep_runtime")
        if ep_hetero_recv_tokens <= 0:
            raise ValueError("PreparedEpHelperLayer requires ep_hetero_recv_tokens > 0")
        self.layer_index = int(layer_index)
        self.hidden_size = int(hidden_size)
        self.top_k = int(top_k)
        self.dtype = dtype
        self.ep_a2a = PreparedEpAllToAll(
            ep_runtime,
            max_local_tokens=1,
            hidden_size=self.hidden_size,
            topk=self.top_k,
            dispatch_codec=ep_dispatch_codec,
            has_addend=False,
            max_ep_tokens=ep_hetero_recv_tokens,
            session=session,
            workspace=workspace,
        )
        self.zero_live = self.ep_a2a.live_count_tensor(0)
        ep_source = self.ep_a2a.ep_values
        ep_scales = self.ep_a2a.ep_scales if self.ep_a2a.uses_prequantized_scales else None
        ep_ids = self.ep_a2a.ep_topk_ids
        ep_weights = self.ep_a2a.ep_topk_weights
        ep_routed = declaration_tensor(
            examples,
            "dp_ep.routed",
            (self.ep_a2a.max_ep_tokens, self.hidden_size),
            dtype,
            device,
        )
        ep_benchmark_live_tokens = _dp_ep_benchmark_live_tokens(
            world_size=self.ep_a2a.world_size,
            max_local_tokens=1,
            max_ep_tokens=self.ep_a2a.max_ep_tokens,
            num_experts=weights.experts.experts.num_experts,
            top_k=self.top_k,
            mode="prefill",
        )
        ep_bench_density_kwargs = (
            {
                "benchmark_ep_world_size": self.ep_a2a.world_size,
                "benchmark_ep_layout": ep_expert_layout,
            }
            if self.ep_a2a.world_size > 1
            else {}
        )
        self.experts = PreparedRoutedExperts(
            ep_source,
            weights.experts.experts,
            ep_ids,
            ep_weights,
            ep_routed,
            session=session,
            name=name + ".experts",
            workspace=workspace,
            a_scales=ep_scales,
            benchmark_live_tokens=ep_benchmark_live_tokens,
            **ep_bench_density_kwargs,
        ).functional(session=session)

    def __call__(self, dep: torch.Tensor) -> torch.Tensor:
        device = dep.device
        dummy_src = torch.zeros((1, self.hidden_size), dtype=self.dtype, device=device)
        dummy_ids = torch.full((1, self.top_k), -1, dtype=torch.int32, device=device)
        dummy_weights = torch.zeros((1, self.top_k), dtype=torch.float32, device=device)
        ep_pending = self.ep_a2a.start_dispatch(
            dummy_src,
            dummy_ids,
            dummy_weights,
            live_local=self.zero_live,
            dependencies=(dep,),
        )
        ep_vals, ep_scales, ep_ids, ep_weights = self.ep_a2a.finish_dispatch(ep_pending)
        ep_live = getattr(self.ep_a2a, "ep_valid_tokens", None) if ep_scales is not None else None
        live_kwargs = {"live_tokens": ep_live} if ep_live is not None else {}
        ep_out = self.experts(ep_vals, ep_ids, ep_weights, a_scales=ep_scales, **live_kwargs)
        return self.ep_a2a.combine(ep_out, addend=None, live_local=self.zero_live)


def _engram_consumer_inputs(state, use_gather, incoming):
    if "projected" in state:
        return state["projected"], None
    chunks = state["chunks"]
    if use_gather:
        return None, chunks
    # A single contiguous reduction already has the complete token-major payload.
    projected = chunks[0] if len(chunks) == 1 and chunks[0].is_contiguous() else torch.cat(chunks, dim=0)
    return projected.view(incoming[0].shape[0], 25600), None


#: Multi-row verify vocabulary heads gate where b12x exposes sub-capacity compute
#: tiles: 1-row TC-GEMV / 16-row prefill tiles in (8, 32], multi-tile prefill above
#: 128, or chunked heads >= 128 where trailing empty chunks skip the projection.
_TARGET_HEAD_LIVE_GATING_MIN_ROWS = 8
_TARGET_HEAD_LIVE_GATING_SMALL_MAX_ROWS = 32
_TARGET_HEAD_LIVE_GATING_LARGE_MIN_ROWS = 128


def _target_head_live_gating_enabled(
    mode: str | None,
    head_rows: int,
    *,
    is_bf16_tensor_head: bool,
    has_live_counts: bool,
    compact_head: bool = True,
    chunked: bool = False,
) -> bool:
    """Return whether a target vocabulary head enables device live-row gating.

    BF16 tensor vocabulary heads with ``live_counts`` gate inactive rows in ``verify``
    mode (compact ``live_counts[:1]`` and dense ``live_counts[1:2] * width`` layouts)
    and compact ``prefill`` mode when the row capacity exposes sub-capacity compute
    tiles (monolithic ``9..32`` or ``> 128``, and chunked ``>= 128``). Single-M-tile
    monolithic capacities ``33..128`` stay ungated because ``b12x`` ``bf16_gemv`` uses
    a single ``tile_m=64``/``128`` tile there and cannot skip compute tiles.
    """
    if isinstance(head_rows, bool) or not isinstance(head_rows, int):
        raise ValueError("head_rows must be an integer")
    rows_eligible = (
        head_rows >= _TARGET_HEAD_LIVE_GATING_LARGE_MIN_ROWS
        if chunked
        else (
            _TARGET_HEAD_LIVE_GATING_MIN_ROWS < head_rows <= _TARGET_HEAD_LIVE_GATING_SMALL_MAX_ROWS
            or head_rows > _TARGET_HEAD_LIVE_GATING_LARGE_MIN_ROWS
        )
    )
    if not (is_bf16_tensor_head and has_live_counts and rows_eligible):
        return False
    if mode == "verify":
        return True
    return bool(mode == "prefill" and compact_head)


def _target_head_benchmark_live_rows(head_rows: int) -> int:
    """Return the partial-fill live-row representative for vocabulary-head tuning.

    Uses ``(head_rows * 2) // 3`` clamped to ``[1, head_rows]`` so every bucket
    above one row benchmarks partial fill rather than saturating to 100% capacity
    at or below 128 rows, while keeping ``head_rows >= 192`` equal to
    ``max(128, (head_rows * 2) // 3)``.
    """
    if isinstance(head_rows, bool) or not isinstance(head_rows, int) or head_rows < 1:
        raise ValueError("head_rows must be a positive integer")
    return min(head_rows, max(1, (head_rows * 2) // 3))


def _effective_head_live_gating(head, requested: bool) -> bool:
    """Confirm the constructed vocabulary head projection actually supports live-token gating.

    On SM103 dense paths (`UnquantizedProjection.dense=True`), `projection.live_tokens_gating`
    stays False and `__call__` ignores `live_tokens`. Syncing `PreparedDecoder.head_live_tokens_gating`
    to the actual projection capability ensures downstream consumers (such as compact-chunk
    `zero_tail=not head_live_gating`) only assume live-token skipping when active.
    """
    if not requested:
        return False
    proj = getattr(head, "projection", None)
    if proj is None:
        return True
    inner = getattr(proj, "projection", None)
    if inner is not None and hasattr(inner, "live_tokens_gating"):
        return bool(inner.live_tokens_gating)
    if hasattr(proj, "live_tokens_gating"):
        return bool(proj.live_tokens_gating)
    return True


_COMPACT_VERIFY_STAGING_MIN_SAVINGS_BYTES = 12 << 20


def _should_use_compact_verify_staging(
    *,
    num_layers: int,
    batch: int,
    max_query_tokens: int,
    window_tokens: int = 128,
    record_bytes: int = 528,
) -> bool:
    """Select compact per-layer verify staging only when full staging saves >12 MiB.

    Small-batch verification graphs (for example C=1..C=4 where full per-layer
    staging occupies 2.7..10.8 MiB inside the shared CUDA graph pool) write
    directly into ``staging[index]`` and avoid 40 serial per-layer DtoD
    ``copy_`` graph nodes per verification step.
    """
    if max_query_tokens > window_tokens:
        return False
    if num_layers <= 0 or batch <= 0:
        return False
    return num_layers * batch * window_tokens * record_bytes > _COMPACT_VERIFY_STAGING_MIN_SAVINGS_BYTES


class PreparedDecoder:
    supports_local_compact_logits = True
    supports_chunked_head = True
    supports_compact_chunked_head = True
    supports_deferred_head = True

    def __init__(self, weights, tables, scratch, metadata, pool, *, mode, runtime,
                 vocabulary_runtime, coordinator, session, name, workspace,
                 vision=None, mla_compute_mode="auto", scoring=None, vocabulary_parallel=False, examples=None,
                 metadata_examples=None,
                 narrow_dma_mxfp8: bool = False,
                 suffix_runtime=None, kv_runtime=None, encoder_only=False, row_shard_prefill=False,
                 row_shard_attention=False, lookahead_inputs=None, compact_logits=False,
                 head_chunk_rows: int | None = None,
                 compact_head_chunk_rows: int | None = None,
                 prefill_w4a4_mx: bool = False,
                 prefill_w4a4_mx_p1_only: bool = False,
                 dp_ep_verify_w4a4_mx: bool = False,
                 dp_ep_verify_w4a4_mx_p1_only: bool = False,
                 dp_ep_verify_w4a4_mx_min_tokens: int = _DP_EP_VERIFY_W4A4_MX_MIN_TOKENS_DEFAULT,
                 dp_ep: bool = False, ep_runtime=None, ep_runtime_alt=None,
                 prefill_ep_runtime=None, prefill_ep_runtime_alt=None,
                 ep_dispatch_codec: str = "mxfp8",
                 prefill_ep_dispatch_codec: str = "mxfp8",
                 ep_hetero_recv_tokens: int = 0,
                 ep_max_local_tokens: int = 0,
                 dp_ep_tbo_reserve_sms: int = _DP_EP_TBO_RESERVE_SMS,
                 dp_ep_prefill_tbo: bool = False,
                 dp_ep_verify_tbo_min_tokens: int = DP_EP_VERIFY_TBO_MIN_TOKENS,
                 dp_ep_verify_tbo: bool = False,
                 ep_local_only: bool = False,
                 ep_expert_layout: str = "interleaved",
                 ep_rank_tensor: torch.Tensor | None = None,
                 coexec_ep_tail: bool = False,
                 cp_world_size: int = 1,
                 cp_rank: int = 0,
                 cp_zigzag: bool = True,
                 cp_terminal: bool = False,
                 dcp_decode: DcpDecodeContext | None = None):
        self.dp_ep = bool(dp_ep and ep_runtime is not None and weights.shard.world_size > 1)
        self.ep_local_only = bool(ep_local_only and not self.dp_ep and weights.shard.world_size > 1)
        self.dp_ep_cp = bool(cp_world_size > 1)
        if type(cp_terminal) is not bool:
            raise TypeError("cp_terminal must be a boolean")
        self.cp_terminal = bool(cp_terminal)
        if self.cp_terminal and not self.dp_ep_cp:
            raise ValueError("cp_terminal requires cp_world_size > 1")
        if dcp_decode is not None:
            if not isinstance(dcp_decode, DcpDecodeContext):
                raise TypeError("dcp_decode must be a DcpDecodeContext")
            if mode not in ("decode", "verify"):
                raise ValueError(f"dcp_decode requires decode or verify mode, got {mode!r}")
            if self.dp_ep or self.dp_ep_cp or encoder_only or scoring is not None:
                raise ValueError("dcp_decode cannot be combined with dp_ep, dp_ep_cp, encoder_only, or prompt scoring")
            if not self.ep_local_only:
                raise ValueError("dcp_decode requires narrow TP-attention / ep_local_only weights")
            if weights.shard.world_size != dcp_decode.world_size:
                raise ValueError(
                    f"dcp_decode world_size ({dcp_decode.world_size}) != weights shard world_size "
                    f"({weights.shard.world_size})"
                )
        self.dcp_decode = dcp_decode
        if self.dp_ep_cp:
            if not self.dp_ep:
                raise ValueError("cp_world_size > 1 requires dp_ep=True with ep_runtime and world_size > 1")
            if coexec_ep_tail:
                raise ValueError("dp_ep_cp cannot be combined with coexec_ep_tail")
            if self.cp_terminal and encoder_only:
                raise ValueError("cp_terminal requires non-encoder decoder suffix prefill")
            if not (encoder_only or self.cp_terminal) or mode != "prefill" or scoring is not None:
                raise ValueError("dp_ep_cp requires encoder-only or terminal non-scored prefill")
            if vision is not None:
                raise ValueError("dp_ep_cp graphs are text-only and do not accept vision state")
            if self.cp_terminal and getattr(weights, "steering", None) is not None:
                raise ValueError("dp_ep_cp terminal graphs do not support steering")
            if metadata.starts.numel() != 1:
                raise ValueError("dp_ep_cp requires single-request prefill (rows == 1)")
            if weights.config.decoder_start is None:
                raise ValueError("dp_ep_cp requires a model with a decoder boundary")
            if type(cp_world_size) is not int or cp_world_size < 2 or weights.shard.world_size % cp_world_size != 0:
                raise ValueError(
                    f"dp_ep_cp cp_world_size ({cp_world_size!r}) must be >= 2 and divide world_size "
                    f"({weights.shard.world_size})"
                )
            if type(cp_rank) is not int or not 0 <= cp_rank < cp_world_size:
                raise ValueError(f"dp_ep_cp cp_rank ({cp_rank!r}) out of range for cp_world_size={cp_world_size}")
            if kv_runtime is None or getattr(kv_runtime, "world_size", 0) != cp_world_size:
                raise ValueError("dp_ep_cp requires a P2P kv_runtime matching cp_world_size")
            cp_total_tokens = int(metadata.positions.numel())
            cp_half = cp_total_tokens // 2
            if cp_total_tokens < 2 or cp_total_tokens % (2 * cp_world_size) != 0:
                raise ValueError(
                    f"dp_ep_cp token capacity ({cp_total_tokens}) must be divisible by 2 * cp_world_size "
                    f"({2 * cp_world_size})"
                )
            cp_st = cp_half // cp_world_size
            slab_cap = ep_runtime_max_local_tokens(ep_runtime)
            if cp_st > slab_cap:
                raise ValueError(
                    f"dp_ep_cp per-half shard tokens ({cp_st}) exceed ep_runtime max_local_tokens ({slab_cap})"
                )
            if scratch.embedding.shape[0] < 2 * cp_st:
                raise ValueError(
                    f"dp_ep_cp scratch rows ({scratch.embedding.shape[0]}) smaller than local tokens ({2 * cp_st})"
                )
            if self.cp_terminal and decoder_suffix_capacity(
                metadata.starts.numel(), metadata.max_query_tokens, metadata.positions.numel()
            ) <= 0:
                raise ValueError("cp_terminal requires a bounded decoder suffix packing window")
        self.cp_world_size = int(cp_world_size) if self.dp_ep_cp else 1
        self.cp_rank = int(cp_rank) if self.dp_ep_cp else 0
        self.cp_zigzag = bool(cp_zigzag) if self.dp_ep_cp else False
        if self.ep_local_only and ep_rank_tensor is None:
            ep_rank_tensor = persistent_copy(
                torch.tensor([weights.shard.rank], dtype=torch.int32, device=scratch.residual.device)
            )
            record_numeric_tensor(ep_rank_tensor)
        if self.dp_ep:
            row_shard_prefill = False
            row_shard_attention = False
            vocabulary_parallel = False
            vocabulary_runtime = None
        elif self.ep_local_only:
            row_shard_prefill = False
            row_shard_attention = False
        if scratch.local_logits.dtype != torch.float32 or scratch.logits.dtype != torch.float32:
            raise ValueError("DeepSeek target vocabulary logits require FP32 storage")
        self.weights, self.scratch, self.metadata, self.pool = weights, scratch, metadata, pool
        if type(ep_max_local_tokens) is not int or ep_max_local_tokens < 0:
            raise ValueError("ep_max_local_tokens must be a non-negative integer")
        if type(dp_ep_tbo_reserve_sms) is not int or not 0 <= dp_ep_tbo_reserve_sms <= 32:
            raise ValueError("dp_ep_tbo_reserve_sms must be an integer in [0, 32]")
        self.ep_max_local_tokens = int(ep_max_local_tokens)
        self.dp_ep_tbo_reserve_sms = int(dp_ep_tbo_reserve_sms)
        self._offload_runtime = None
        if weights.layers and getattr(
            getattr(getattr(weights.layers[0], "experts", None), "experts", None),
            "_is_offloaded_layer_scales",
            False,
        ):
            from hyperflare_recipes.components.tiered_moe_offload import TieredMoeRuntime

            self._offload_runtime = TieredMoeRuntime.from_weights(weights)
        self.mode = mode
        self.encoder_only = bool(encoder_only)
        self.coexec_ep_tail = bool(coexec_ep_tail)
        if self.coexec_ep_tail:
            if not self.encoder_only:
                raise ValueError("coexec_ep_tail requires encoder_only=True")
            if not self.dp_ep or ep_runtime is None:
                raise ValueError("coexec_ep_tail requires dp_ep=True with ep_runtime")
            if ep_hetero_recv_tokens <= 0:
                raise ValueError("coexec_ep_tail requires ep_hetero_recv_tokens > 0")
            coexec_tokens = int(metadata.positions.numel())
            slab_cap = ep_runtime_max_local_tokens(ep_runtime)
            if coexec_tokens > slab_cap:
                raise ValueError(
                    f"coexec_ep_tail single-strip prefill tokens ({coexec_tokens}) exceed "
                    f"base ep_runtime max_local_tokens ({slab_cap})"
                )
            if coexec_tokens > ep_hetero_recv_tokens:
                raise ValueError(
                    f"coexec_ep_tail prefill tokens ({coexec_tokens}) exceed "
                    f"ep_hetero_recv_tokens ({ep_hetero_recv_tokens})"
                )
        self._compact_logits_requested = bool(compact_logits)
        self.compact_logits = False
        self._head_chunk_rows_requested = None if head_chunk_rows is None else int(head_chunk_rows)
        self._compact_head_chunk_rows_requested = (
            None if compact_head_chunk_rows is None else int(compact_head_chunk_rows)
        )
        self.head_chunk_rows = None
        self.vision = None if self.dp_ep_cp else (vision if mode == "prefill" and metadata.starts.numel() == 1 else None)
        self.table_requests = PreparedTableRequests(
            tables, metadata, pool, session=session, name=name + ".table_requests",
            lookahead_inputs=lookahead_inputs if mode == "prefill" else None,
        )
        decoder_start = weights.config.decoder_start
        if self.encoder_only:
            if mode != "prefill" or decoder_start is None or scoring is not None:
                raise ValueError("encoder-only prefill requires a non-scored prefill with a decoder boundary")
            if (any(layer.engram is not None for layer in weights.layers[decoder_start:])
                    or any(source.layer > decoder_start for source in weights.config.sources)):
                raise ValueError("encoder-only prefill requires Engram and compressed KV sources before its boundary")
        self.packing = None
        needs_suffix_packing = (
            not self.encoder_only
            and mode == "prefill"
            and decoder_start is not None
            and scoring is None
            and decoder_suffix_capacity(
                metadata.starts.numel(), metadata.max_query_tokens, metadata.positions.numel()
            ) > 0
        )
        if needs_suffix_packing:
            if (any(layer.engram is not None for layer in weights.layers[decoder_start:])
                    or any(source.layer > decoder_start for source in weights.config.sources)):
                raise ValueError("decoder suffix replay requires Engram and compressed KV sources before its boundary")
            self.packing = PreparedDecoderSuffix(metadata, examples=metadata_examples)
        self.output_metadata = metadata if self.packing is None else self.packing.metadata
        output_world = 1 if self.dp_ep else weights.shard.world_size
        # Suffix packing forbids Engram at index >= decoder_start and _prepare_head reads
        # self.scratch exclusively, so output_scratch needs neither EngramScratch nor logits.
        if self.packing is None:
            self.output_scratch = scratch
        else:
            self.output_scratch = _suffix_output_scratch(
                examples, self.packing.capacity, output_world, scratch.embedding.device,
                dp_ep=self.dp_ep,
            )
        if suffix_runtime is not None and not _runtime_accepts(suffix_runtime, self.output_scratch.attention.output):
            suffix_runtime = None
        self.dfly2_indices = (not self.encoder_only and weights.draft is not None
                              and isinstance(weights.config.draft, DFly2Config))
        if self.dfly2_indices:
            self.aux_layers = ()
            self.index_capture_layers = weights.config.draft.target_index_layers
            if self.packing is not None and any(layer <= decoder_start for layer in self.index_capture_layers):
                raise ValueError("bounded decoder index capture requires DFly2 layers after its global-KV boundary")
            self.auxiliary_shape, self.auxiliary_dtype = decoder_auxiliary_spec(
                self.output_metadata.token_ids.numel(), weights.config.draft
            )
            self.auxiliary = _decoder_auxiliary_tensor(
                examples, self.auxiliary_shape, self.auxiliary_dtype, output_world, metadata.positions.device
            )
        else:
            self.index_capture_layers = ()
            self.aux_layers = () if (self.encoder_only or weights.draft is None) else weights.config.draft.target_layers
            if self.packing is not None and any(layer <= decoder_start for layer in self.aux_layers):
                raise ValueError("bounded decoder feedback requires draft target layers after its global-KV boundary")
            if self.encoder_only:
                self.auxiliary_shape = (0, 0)
                self.auxiliary_dtype = torch.bfloat16
                self.auxiliary = None
            else:
                self.auxiliary_shape, self.auxiliary_dtype = decoder_auxiliary_spec(
                    self.output_metadata.token_ids.numel(),
                    None if weights.draft is None else weights.config.draft,
                )
                self.auxiliary = _decoder_auxiliary_tensor(
                    examples, self.auxiliary_shape, self.auxiliary_dtype, output_world, metadata.positions.device
                )
        self.cp_local_rows = None
        self.cp_local_row_count = None
        if self.dp_ep_cp:
            cp_total = int(metadata.positions.numel())
            cp_half = cp_total // 2
            cp_st, cp_s0_a, cp_s0_b = _cp_shard_offsets(
                cp_half, self.cp_rank, self.cp_world_size, zigzag=self.cp_zigzag
            )
            cp_dev = scratch.embedding.device
            self._cp_shard_rows_a = persistent_copy(
                torch.arange(cp_s0_a, cp_s0_a + cp_st, dtype=torch.int64, device=cp_dev)
            )
            self._cp_shard_rows_b = persistent_copy(
                torch.arange(cp_half + cp_s0_b, cp_half + cp_s0_b + cp_st, dtype=torch.int64, device=cp_dev)
            )
            self._cp_shard_offset_a = persistent_copy(torch.tensor([cp_s0_a], dtype=torch.int32, device=cp_dev))
            self._cp_shard_offset_b = persistent_copy(
                torch.tensor([cp_half + cp_s0_b], dtype=torch.int32, device=cp_dev)
            )
            self.cp_local_rows = persistent_copy(torch.cat((self._cp_shard_rows_a, self._cp_shard_rows_b), dim=0))
            self.cp_local_row_count = persistent_copy(torch.tensor([2 * cp_st], dtype=torch.int32, device=cp_dev))
            self.safe_tokens = metadata.token_ids[:2 * cp_st]
            self.embedding = PreparedEmbedding(
                weights.embedding, self.safe_tokens, scratch.embedding[:2 * cp_st],
                num_rows=self.cp_local_row_count, session=session, name=name + ".embedding",
            ).functional(session=session, dynamic_inputs=True)
        else:
            self.safe_tokens = torch.zeros_like(metadata.token_ids) if self.vision is not None else metadata.token_ids
            self.embedding = PreparedEmbedding(weights.embedding, self.safe_tokens, scratch.embedding,
                num_rows=metadata.live_counts[:1], session=session, name=name + ".embedding").functional(session=session, dynamic_inputs=True)
        self.rotary = Rotary(weights.config, scratch.embedding.device)
        self.window_commit = None
        self._compact_verify_staging = False
        verify_layer_staging = None
        if mode == "verify":
            self._compact_verify_staging = _should_use_compact_verify_staging(
                num_layers=len(weights.layers),
                batch=metadata.state_rows.numel(),
                max_query_tokens=metadata.max_query_tokens,
            )
            if self._compact_verify_staging:
                # Verify layers execute sequentially on the main stream (can_overlap is prefill-only),
                # so all layers safely reuse one per-layer full-window staging buffer while keeping
                # only the newly appended suffix tokens per layer in verify.window_staging.
                verify_layer_staging = declaration_tensor(
                    examples,
                    "verify.window_layer_staging",
                    (metadata.state_rows.numel(), (128 + metadata.max_query_tokens) * 528),
                    torch.uint8,
                    metadata.state_rows.device,
                )
            staged_tokens = (
                metadata.max_query_tokens
                if self._compact_verify_staging
                else 128 + metadata.max_query_tokens
            )
            verify_staging = declaration_tensor(
                examples,
                "verify.window_staging",
                (len(weights.layers), metadata.state_rows.numel(), staged_tokens * 528),
                torch.uint8,
                metadata.state_rows.device,
            )
            self.window_commit = PreparedRingCommit(
                pool.reserved_backing,
                [pool.layout.region(f"layer{index}.window").offset for index in range(len(weights.layers))],
                metadata.state_rows,
                metadata.starts,
                token_capacity=metadata.max_query_tokens,
                window_tokens=128,
                record_bytes=528,
                staging=verify_staging,
                compact_staging=self._compact_verify_staging,
            )
        ratios = weights.config.text["compress_ratios"][:len(weights.layers)]
        prefix_ratios = ratios if (self.packing is None and not self.encoder_only) else ratios[:decoder_start + 1]
        self.window_metadata = AttentionIndices(metadata, mode=mode,
            tokens=metadata.positions.numel(),
            page_size=128 if mode == "decode" else 128 + metadata.max_query_tokens, width=128,
            ratios=set(prefix_ratios) - {0},
            dcp_world_size=dcp_decode.world_size if dcp_decode is not None else 1,
            dcp_rank_index=dcp_decode.rank_index if dcp_decode is not None else None)
        self.suffix_window_metadata = None
        if self.packing is not None:
            self.suffix_window_metadata = AttentionIndices(self.output_metadata, mode=mode,
                tokens=self.output_metadata.positions.numel(),
                page_size=128 + self.output_metadata.max_query_tokens, width=128,
                replay_start=self.packing.replay_start, ratios=set(ratios[decoder_start:]) - {0})

        def _layer_runtime(index):
            if self.packing is not None and index >= decoder_start and suffix_runtime is not None:
                return suffix_runtime
            return runtime

        def _layer_tokens(index):
            if self.packing is not None and index >= decoder_start:
                return self.output_scratch.attention.output.shape[0]
            return scratch.attention.output.shape[0]

        can_overlap = isinstance(workspace, ScratchArena) and workspace.overlap and mode == "prefill"
        encoder_tokens = int(metadata.positions.numel()) if self.dp_ep_cp else scratch.attention.output.shape[0]
        world = weights.shard.world_size
        roce_overlap = _is_roce_overlap_runtime(runtime)
        self.row_shard_dma = (
            bool(row_shard_prefill)
            and mode == "prefill"
            and metadata.starts.numel() == 1
            and (self.encoder_only or self.packing is not None)
            and scoring is None
            and can_overlap
            and (_is_dma_runtime(runtime) or roce_overlap)
            and row_shard_surfaces(runtime)
            and world > 1
            and decoder_start is not None
            and encoder_tokens >= 1024
            and (not roce_overlap or encoder_tokens >= _min_roce_overlap_tokens(scratch.residual.device))
            and encoder_tokens % (2 * world) == 0
            and (encoder_tokens // (2 * world)) % 128 == 0
            and (
                not roce_overlap
                or all(
                    layer.engram is None or "projection_full" in layer.engram
                    for layer in weights.layers[:decoder_start]
                )
            )
            and PreparedReduceScatter.fits(
                runtime, scratch.attention.output[:encoder_tokens // 2],
                scratch.attention_output[:encoder_tokens // (2 * world)])
            and PreparedGatherShards.fits(
                runtime, scratch.attention_hc.normalized[:encoder_tokens // (2 * world)],
                scratch.attention_hc.normalized[:encoder_tokens // 2])
        )
        layer_pipelined = [
            can_overlap
            and self._offload_runtime is None
            and (
                _is_dma_runtime(_layer_runtime(i))
                or (self.row_shard_dma and i < decoder_start and _is_roce_overlap_runtime(_layer_runtime(i)))
            )
            and _layer_tokens(i) >= 1024
            and _layer_tokens(i) % 2 == 0
            for i in range(len(weights.layers))
        ]
        self.half_tokens = encoder_tokens // 2
        roce_shard_tokens = encoder_tokens // world if world > 1 else 0
        self.row_shard_roce = (
            bool(row_shard_prefill)
            and mode == "prefill"
            and metadata.starts.numel() == 1
            and (self.encoder_only or self.packing is not None)
            and scoring is None
            and not self.row_shard_dma
            and runtime is not None
            and not _is_dma_runtime(runtime)
            and row_shard_surfaces(runtime)
            and world > 1
            and decoder_start is not None
            and encoder_tokens >= 512
            and encoder_tokens % world == 0
            and roce_shard_tokens % 128 == 0
            and all(
                layer.engram is None or "projection_full" in layer.engram
                for layer in weights.layers[:decoder_start]
            )
            and PreparedReduceScatter.fits(
                runtime, scratch.attention.output,
                scratch.attention_output[:roce_shard_tokens])
            and PreparedGatherShards.fits(
                runtime, scratch.attention_hc.normalized[:roce_shard_tokens],
                scratch.attention_hc.normalized)
            and PreparedChunkedGatherShards.fits(
                runtime, scratch.residual[:roce_shard_tokens],
                scratch.residual)
        )
        if self.dp_ep_cp:
            self.shard_tokens = self.half_tokens // self.cp_world_size
        elif self.row_shard_dma:
            self.shard_tokens = self.half_tokens // world
        elif self.row_shard_roce:
            self.shard_tokens = roce_shard_tokens
        else:
            self.shard_tokens = 0
        rep_attn = getattr(weights, "replicated_attention", None)
        mla_wo_kv_fits = True
        if self.row_shard_dma and any("compressor" in layer.attention and ratios[i] == 2
                                      for i, layer in enumerate(weights.layers[:decoder_start])):
            dev = scratch.residual.device
            mla_wo_kv_in = declaration_tensor(examples, "row_shard.kv_pack_in.2560",
                                              (self.shard_tokens, 2560), torch.bfloat16, dev)
            mla_wo_kv_out = declaration_tensor(examples, "row_shard.kv_pack_out_a.2560",
                                               (self.half_tokens, 2560), torch.bfloat16, dev)
            mla_wo_kv_fits = PreparedGatherShards.fits(runtime, mla_wo_kv_in, mla_wo_kv_out)
        self.row_shard_attention = (
            bool(row_shard_attention)
            and self.row_shard_dma
            and rep_attn is not None
            and all(i in rep_attn for i in range(decoder_start))
            and PreparedGatherShards.fits(
                runtime,
                scratch.attention.window_values[:self.shard_tokens],
                scratch.attention.window_values[:self.half_tokens],
            )
            and mla_wo_kv_fits
        )
        self.row_shard_roce_attn = False
        roce_attn_scratch = None
        roce_window_target = None
        if self.row_shard_roce and bool(row_shard_attention):
            dev = scratch.residual.device
            roce_window_local = declaration_tensor(
                examples, "row_shard_roce.window_local", (roce_shard_tokens, 512), torch.bfloat16, dev)
            roce_window_target = declaration_tensor(
                examples, "row_shard_roce.window_full", (encoder_tokens, 512), torch.bfloat16, dev)
            has_rep_attn = (
                rep_attn is not None
                and all(i in rep_attn for i in range(decoder_start))
            ) or all(
                {"q_b_full", "output_full", "sink_full"} <= set(layer.attention)
                for layer in weights.layers[:decoder_start]
            )
            if has_rep_attn and PreparedGatherShards.fits(runtime, roce_window_local, roce_window_target):
                self.row_shard_roce_attn = True
                roce_attn_scratch = AttentionScratch.allocate(
                    encoder_tokens, world, dev, shard_rows=roce_shard_tokens, examples=examples)
        kv_layer_runtime = (
            kv_runtime
            if (self.row_shard_attention
                and kv_runtime is not None
                and getattr(kv_runtime, "world_size", 0) == world
                and 0 < self.shard_tokens <= getattr(kv_runtime, "max_batch_size", 0)
                and getattr(kv_runtime, "heads_per_rank", 0) * getattr(kv_runtime, "query_head_dim", 0) == 512)
            else None
        )
        self.shard_rows = self.shard_offset = None
        if self.dp_ep_cp:
            self.shard_rows_a = self._cp_shard_rows_a
            self.shard_rows_b = self._cp_shard_rows_b
            self.shard_offset_a = self._cp_shard_offset_a
            self.shard_offset_b = self._cp_shard_offset_b
            shared_shard_rows = (self.shard_rows_a, self.shard_rows_b, self.shard_offset_a, self.shard_offset_b)
        elif self.row_shard_dma:
            r = getattr(weights.shard, "rank", 0)
            dev = scratch.residual.device
            s0 = r * self.shard_tokens
            self.shard_rows_a = persistent_copy(torch.arange(s0, s0 + self.shard_tokens, dtype=torch.int64, device=dev))
            self.shard_rows_b = persistent_copy(torch.arange(self.half_tokens + s0, self.half_tokens + s0 + self.shard_tokens, dtype=torch.int64, device=dev))
            self.shard_offset_a = persistent_copy(torch.tensor([s0], dtype=torch.int32, device=dev))
            self.shard_offset_b = persistent_copy(torch.tensor([self.half_tokens + s0], dtype=torch.int32, device=dev))
            shared_shard_rows = (self.shard_rows_a, self.shard_rows_b, self.shard_offset_a, self.shard_offset_b)
        elif self.row_shard_roce:
            r = getattr(weights.shard, "rank", 0)
            dev = scratch.residual.device
            s0 = r * self.shard_tokens
            self.shard_rows_a = self.shard_rows_b = self.shard_offset_a = self.shard_offset_b = None
            self.shard_rows = persistent_copy(torch.arange(s0, s0 + self.shard_tokens, dtype=torch.int64, device=dev))
            self.shard_offset = persistent_copy(torch.tensor([s0], dtype=torch.int32, device=dev))
            shared_shard_rows = (self.shard_rows, self.shard_offset)
        else:
            self.shard_rows_a = self.shard_rows_b = self.shard_offset_a = self.shard_offset_b = None
            shared_shard_rows = None
        self.layers, carry, prev_defer_mlp_b = [], False, False
        self.engram_overlaps = {}
        self.ffn_engram_overlaps = {}
        self.engram_consumers = {}
        self.engram_projects = {}
        active_layers = weights.layers[:decoder_start] if self.encoder_only else weights.layers
        layer_examples = {} if (self.dp_ep and examples is None) else examples
        for index, layer in enumerate(active_layers):
            boundary = replay_start = None
            layer_scratch, layer_metadata = scratch, metadata
            layer_runtime = _layer_runtime(index)
            if self.packing is not None and index >= decoder_start:
                layer_scratch, layer_metadata = self.output_scratch, self.output_metadata
                replay_start = self.packing.replay_start
                if index == decoder_start:
                    cp_boundary = self.dp_ep_cp and self.cp_terminal
                    boundary = PreparedDecoderBoundary(index, layer, scratch, layer_scratch, self.packing,
                        pool, self.rotary, carry=carry, session=session, name=f"{name}.layer{index}", workspace=workspace,
                        window_metadata=self.suffix_window_metadata,
                        source_indices=self.window_metadata,
                        row_shard_dma=self.row_shard_dma, row_shard_roce=self.row_shard_roce,
                        shard=weights.shard, runtime=runtime, coordinator=coordinator, examples=examples,
                        dp_ep_cp=cp_boundary,
                        cp_world_size=self.cp_world_size if cp_boundary else 1,
                        cp_rank=self.cp_rank if cp_boundary else 0,
                        cp_zigzag=self.cp_zigzag if cp_boundary else True,
                        kv_runtime=kv_runtime if cp_boundary else None,
                        total_tokens=encoder_tokens if cp_boundary else None)
                    layer = replace(layer, attention={key: value for key, value in layer.attention.items()
                                                      if key not in ("compressor", "index_k", "index_norm")})
            defer = (index + 1 < len(weights.layers) and weights.layers[index + 1].engram is None
                     and index + 1 not in self.aux_layers)
            pipelined_ffn = layer_pipelined[index]
            layer_row_shard_dma = self.row_shard_dma and index < decoder_start and pipelined_ffn
            layer_row_shard_roce = self.row_shard_roce and index < decoder_start
            layer_row_shard_roce_attn = layer_row_shard_roce and self.row_shard_roce_attn
            layer_dp_ep_cp = self.dp_ep_cp and (not self.cp_terminal or index < decoder_start)
            layer_encoder_only = self.encoder_only or (
                self.cp_terminal and index < decoder_start
            )
            pipelined_attn = None
            if pipelined_ffn and boundary is None:
                if "compressor" not in layer.attention and "index_q" not in layer.attention:
                    pipelined_attn = "full"
                else:
                    pipelined_attn = "mla_wo"
            pipelined_attn_hc = prev_defer_mlp_b
            next_has_boundary = (self.packing is not None or self.encoder_only) and index + 1 == decoder_start
            next_engram_defer = False
            if (layer_row_shard_dma and not defer and index + 1 < len(active_layers)
                    and weights.layers[index + 1].engram is not None
                    and index + 1 not in self.aux_layers
                    and layer_pipelined[index + 1] and not next_has_boundary
                    and _is_dma_runtime(_layer_runtime(index + 1)) and world > 1):
                next_idx = index + 1
                next_rt = _layer_runtime(next_idx)
                local_eng_cols = 6144 // world
                max_eng_rows = getattr(next_rt, "shard_capacity", 0) // (local_eng_cols * 2)
                max_bytes = getattr(next_rt, "max_bytes", 0)
                max_a2a_rows = (
                    min(max_eng_rows, max_bytes // (world * local_eng_cols * 2))
                    if PreparedAllToAll is not None and max_bytes > 0
                    else 0
                )
                if next_idx == 1:
                    target_count = 1
                else:
                    prev_eng = max((i for i in range(next_idx) if weights.layers[i].engram is not None), default=-1)
                    target_count = sum(
                        1 for t in range(max(2, prev_eng + 1), next_idx - 1)
                        if getattr(self.layers[t], "row_shard_dma", False)
                        and getattr(self.layers[t], "ffn_compute_plans", ())
                        and t not in self.ffn_engram_overlaps
                        and t not in self.engram_overlaps
                    )
                min_eng_chunks = 2 if next_idx == 1 else 4
                if max_a2a_rows >= 1:
                    total_a2a_rows = encoder_tokens // world
                    needed_chunks = max(min_eng_chunks, (total_a2a_rows + max_a2a_rows - 1) // max_a2a_rows)
                    next_engram_defer = needed_chunks <= 2 * target_count
                elif max_eng_rows >= 1:
                    needed_chunks = max(min_eng_chunks, (encoder_tokens + max_eng_rows - 1) // max_eng_rows)
                    next_engram_defer = needed_chunks <= 2 * target_count
            defer_mlp_b = (pipelined_ffn and (defer or next_engram_defer)
                           and index + 1 < len(active_layers)
                           and layer_pipelined[index + 1] and not next_has_boundary)
            overlap_engram = (
                can_overlap
                and (
                    _is_dma_runtime(layer_runtime)
                    or ((layer_row_shard_dma or layer_row_shard_roce) and row_shard_surfaces(layer_runtime))
                )
                and layer.engram is not None and weights.shard.world_size > 1
                and (index >= 1 if (layer_row_shard_dma or layer_row_shard_roce) else index >= 8)
                and ((self.packing is None and not self.encoder_only) or index < decoder_start)
            )
            engram_min_chunks = (2 if index == 1 else 4) if (overlap_engram and layer_row_shard_dma) else 1
            layer_kv_factor = 1
            if pipelined_attn == "mla_wo" and "compressor" in layer.attention:
                layer_kv_factor = 5 if ratios[index] == 2 else 2
            layer_kv_runtime = (
                kv_layer_runtime
                if (kv_layer_runtime is not None
                    and self.row_shard_attention and layer_row_shard_dma
                    and pipelined_attn in ("full", "mla_wo") and pipelined_attn_hc
                    and self.shard_tokens * layer_kv_factor <= getattr(kv_layer_runtime, "max_batch_size", 0))
                else None
            )
            incoming_post = (
                self.layers[index - 1].post
                if (pipelined_attn_hc and not carry and layer_row_shard_dma and layer.engram is not None)
                else None
            )
            prepared_layer = PreparedLayer(index, layer, tables, layer_scratch, layer_metadata, pool, self.rotary,
                shard=weights.shard, mode=mode, runtime=layer_runtime,
                coordinator=coordinator, session=session, name=f"{name}.layer{index}", workspace=workspace,
                carry=carry, defer_post=defer, boundary=boundary, replay_start=replay_start,
                window_staging=(
                    None if self.window_commit is None
                    else (verify_layer_staging if verify_layer_staging is not None else self.window_commit.staging[index])
                ),
                mla_compute_mode=mla_compute_mode,
                narrow_dma_mxfp8=narrow_dma_mxfp8,
                window_metadata=(self.window_metadata if layer_metadata is metadata else self.suffix_window_metadata),
                examples=layer_examples, pipelined_ffn=pipelined_ffn, pipelined_attn_hc=pipelined_attn_hc,
                defer_mlp_b=defer_mlp_b, defer_engram_reduce=overlap_engram, pipelined_attn=pipelined_attn,
                row_shard_dma=layer_row_shard_dma, row_shard_roce=layer_row_shard_roce,
                row_shard_attn=layer_row_shard_roce_attn,
                shard_rows=shared_shard_rows if (layer_dp_ep_cp or layer_row_shard_dma or layer_row_shard_roce) else None,
                replicated_attention=(
                    rep_attn.get(index)
                    if rep_attn is not None and (
                        (self.row_shard_attention and layer_row_shard_dma and pipelined_attn in ("full", "mla_wo"))
                        or layer_row_shard_roce_attn
                    )
                    else None
                ),
                kv_runtime=kv_runtime if layer_dp_ep_cp else layer_kv_runtime,
                engram_min_gather_chunks=engram_min_chunks,
                incoming_post=incoming_post,
                shard_attention_scratch=roce_attn_scratch if layer_row_shard_roce_attn else None,
                window_target=roce_window_target if layer_row_shard_roce_attn else None,
                steering=None if getattr(weights, "steering", None) is None else weights.steering.layers.get(index),
                prefill_w4a4_mx=False if self.coexec_ep_tail else prefill_w4a4_mx,
                prefill_w4a4_mx_p1_only=False if self.coexec_ep_tail else prefill_w4a4_mx_p1_only,
                dp_ep_verify_w4a4_mx=False if self.coexec_ep_tail else dp_ep_verify_w4a4_mx,
                dp_ep_verify_w4a4_mx_p1_only=False if self.coexec_ep_tail else dp_ep_verify_w4a4_mx_p1_only,
                dp_ep_verify_w4a4_mx_min_tokens=dp_ep_verify_w4a4_mx_min_tokens,
                dp_ep=self.dp_ep, ep_runtime=ep_runtime,
                ep_runtime_alt=None if self.coexec_ep_tail else ep_runtime_alt,
                prefill_ep_runtime=None if self.coexec_ep_tail else prefill_ep_runtime,
                prefill_ep_runtime_alt=None if self.coexec_ep_tail else prefill_ep_runtime_alt,
                ep_max_local_tokens=self.ep_max_local_tokens,
                dp_ep_tbo_reserve_sms=self.dp_ep_tbo_reserve_sms,
                dp_ep_verify_tbo_min_tokens=dp_ep_verify_tbo_min_tokens,
                ep_dispatch_codec=ep_dispatch_codec,
                prefill_ep_dispatch_codec=(
                    ep_dispatch_codec if self.coexec_ep_tail else prefill_ep_dispatch_codec
                ),
                ep_hetero_recv_tokens=ep_hetero_recv_tokens,
                dp_ep_prefill_tbo=False if self.coexec_ep_tail else dp_ep_prefill_tbo,
                dp_ep_verify_tbo=dp_ep_verify_tbo,
                encoder_only=layer_encoder_only,
                ep_local_only=self.ep_local_only,
                ep_expert_layout=ep_expert_layout,
                ep_rank_tensor=ep_rank_tensor,
                dp_ep_cp=layer_dp_ep_cp,
                cp_world_size=self.cp_world_size if layer_dp_ep_cp else 1,
                cp_rank=self.cp_rank if layer_dp_ep_cp else 0,
                cp_zigzag=self.cp_zigzag if layer_dp_ep_cp else True,
                total_tokens=encoder_tokens if layer_dp_ep_cp else None,
                dcp_decode=self.dcp_decode)
            if pipelined_attn_hc:
                # A deferred B owns the codec and join for both DMA phases.
                previous = self.layers[index - 1].cr_mlp_1
                prepared_layer.incoming_mlp_reduce = previous
                if (prepared_layer.engram is not None
                        and getattr(prepared_layer.engram, "mix_plan", None) is not None):
                    _register_reduction_overlap(workspace, previous, prepared_layer.engram.mix_plan)
                if getattr(prepared_layer.attention_hc, "plan", None) is not None:
                    _register_reduction_overlap(workspace, previous, prepared_layer.attention_hc.plan)
                if pipelined_attn == "full" or getattr(prepared_layer, "row_shard_attention", False):
                    for plan in prepared_layer.attention.plans():
                        _register_reduction_overlap(workspace, previous, plan)
                if getattr(prepared_layer, "p2p_kv_gather", False):
                    _register_reduction_overlap(workspace, previous, prepared_layer.kv_gather_0.plan)
                    for plan in getattr(prepared_layer, "shard_prep_plans", ()):
                        _register_reduction_overlap(workspace, previous, plan)
            if overlap_engram and prepared_layer.engram is not None:
                engram = prepared_layer.engram
                if engram.use_all_gather:
                    parts = engram.gather_parts
                    bounds = engram.gather_bounds
                    cr_engram_cls = (
                        ConcurrentGatherShards
                        if parts and isinstance(parts[0], PreparedGatherShards)
                        else (
                            ConcurrentAllToAll
                            if getattr(engram, "use_all_to_all", False) and ConcurrentAllToAll is not None
                            else ConcurrentAllGather
                        )
                    )
                    placed = False
                    if layer_row_shard_dma or layer_row_shard_roce:
                        prev_engram_idx = max(
                            (i for i in range(index) if weights.layers[i].engram is not None),
                            default=-1,
                        )
                        if layer_row_shard_dma:
                            start_target = 0 if index == 1 else max(2, prev_engram_idx + 1)
                            stop_target = index if index == 1 else index - 1
                            target_attr = "row_shard_dma"
                        else:
                            start_target = max(0, prev_engram_idx + 1)
                            stop_target = index
                            target_attr = "row_shard_roce"
                        ffn_targets = [
                            t for t in range(start_target, stop_target)
                            if getattr(self.layers[t], target_attr, False)
                            and getattr(self.layers[t], "ffn_compute_plans", ())
                            and t not in self.ffn_engram_overlaps
                            and t not in self.engram_overlaps
                        ]
                        if len(parts) <= len(ffn_targets):
                            chosen_slots = [(t,) for t in ffn_targets[-len(parts):]]
                        elif len(parts) <= 2 * len(ffn_targets):
                            needed_layers = (len(parts) + 1) // 2
                            chosen_layers = ffn_targets[-needed_layers:]
                            flat_slots = [t for t in chosen_layers for _ in range(2)][:len(parts)]
                            chosen_slots = [(t,) for t in flat_slots]
                        else:
                            chosen_slots = None
                        if chosen_slots is not None:
                            for ordinal, ((target,), part, bound) in enumerate(
                                zip(chosen_slots, parts, bounds, strict=True)
                            ):
                                cr_part = _make_concurrent(
                                    cr_engram_cls, part, workspace=workspace, session=session,
                                    parallel_plans=self.layers[target].ffn_compute_plans,
                                    copy_input=False,
                                ).functional(session=session)
                                self.ffn_engram_overlaps.setdefault(target, []).append(
                                    (index, engram if ordinal == 0 else None, cr_part, bound, True)
                                )
                            self.engram_consumers[index] = (len(parts), True)
                            placed = True
                    else:
                        mla_wo_targets = [
                            t for t in range(2, index)
                            if self.layers[t].pipelined_attn == "mla_wo"
                            and not getattr(self.layers[t], "row_shard_attention", False)
                            and t not in self.engram_overlaps
                        ]
                        non_pipe_targets = [t for t in range(2, index)
                                            if self.layers[t].pipelined_attn is None and t not in self.engram_overlaps]
                        candidates = mla_wo_targets if len(mla_wo_targets) >= len(parts) else non_pipe_targets
                        if len(candidates) >= len(parts):
                            chosen = candidates[-len(parts):]
                            for ordinal, (target, part, bound) in enumerate(zip(chosen, parts, bounds, strict=True)):
                                cr_part = _make_concurrent(
                                    cr_engram_cls, part, workspace=workspace, session=session,
                                    parallel_plans=self.layers[target].attention.plans(),
                                    copy_input=False,
                                ).functional(session=session)
                                self.engram_overlaps[target] = (index, engram if ordinal == 0 else None, cr_part, bound, True)
                            self.engram_consumers[index] = (len(parts), True)
                            placed = True
                    if placed:
                        prev_layer = self.layers[index - 1]
                        if prev_layer.pipelined_ffn and prev_layer.post is not None:
                            self.engram_projects[index - 1] = (index, engram)
                            previous = prev_layer.cr_mlp_1
                            _register_reduction_overlap(workspace, previous, engram.projection.plan)
                            if getattr(engram.projection, "quantizer_plan", None) is not None:
                                _register_reduction_overlap(workspace, previous, engram.projection.quantizer_plan)
                    else:
                        for part in parts:
                            part.functional(session=session)
                elif engram.reduce is not None:
                    parts = engram.reduce.parts
                    bounds = engram.reduce.bounds
                    start_layer = index - 1 - len(parts)
                    if (start_layer >= 2
                            and all(self.layers[target].pipelined_attn is None and target not in self.engram_overlaps
                                    for target in range(start_layer, index - 1))):
                        for ordinal, (part, bound) in enumerate(zip(parts, bounds, strict=True)):
                            target = start_layer + ordinal
                            cr_part = ConcurrentAllReduce(part, workspace=workspace, session=session,
                                parallel_plans=self.layers[target].attention.plans()).functional(session=session)
                            self.engram_overlaps[target] = (index, engram if ordinal == 0 else None, cr_part, bound, False)
                        engram.reduce.functional(session=session)
                        self.engram_consumers[index] = (len(parts), False)
                    else:
                        engram.reduce.functional(session=session)
            self.layers.append(prepared_layer)
            carry = defer
            prev_defer_mlp_b = defer_mlp_b
        _link_fused_mhc_layers(self.layers)
        self.encoder_boundary = None
        self.ep_helper_layers = ()
        if self.encoder_only:
            self.encoder_boundary = PreparedDecoderBoundary(
                decoder_start, weights.layers[decoder_start], scratch, None, None,
                pool, self.rotary, carry=carry, session=session,
                name=f"{name}.layer{decoder_start}", workspace=workspace,
                window_metadata=None, source_indices=self.window_metadata,
                row_shard_dma=self.row_shard_dma, row_shard_roce=self.row_shard_roce,
                shard=weights.shard, runtime=runtime, coordinator=coordinator, examples=examples,
                dp_ep_cp=self.dp_ep_cp, cp_world_size=self.cp_world_size,
                cp_rank=self.cp_rank, cp_zigzag=self.cp_zigzag,
                kv_runtime=kv_runtime if self.dp_ep_cp else None,
                total_tokens=encoder_tokens if self.dp_ep_cp else None,
            )
            if self.coexec_ep_tail:
                helper_hidden = int(scratch.embedding.shape[-1])
                helper_topk = int(scratch.router.ids.shape[1])
                self.ep_helper_layers = tuple(
                    PreparedEpHelperLayer(
                        index,
                        weights.layers[index],
                        hidden_size=helper_hidden,
                        top_k=helper_topk,
                        dtype=scratch.embedding.dtype,
                        device=scratch.embedding.device,
                        ep_runtime=ep_runtime,
                        ep_dispatch_codec=ep_dispatch_codec,
                        ep_hetero_recv_tokens=ep_hetero_recv_tokens,
                        ep_expert_layout=ep_expert_layout,
                        session=session,
                        name=f"{name}.layer{index}",
                        workspace=workspace,
                        examples=layer_examples,
                    )
                    for index in range(decoder_start, len(weights.layers))
                )
            self.scoring = self.head = self.head_hidden = self.local_logits = None
            self.compact_head = False
        else:
            self.scoring = None if scoring is None else scoring.prepare(scratch.embedding, weights.head,
                vocabulary=129280, session=session, coordinator=coordinator, name=name + ".prompt",
                logits_dtype=torch.float32)
            self._prepare_head(vocabulary_parallel=vocabulary_parallel, vocabulary_runtime=vocabulary_runtime,
                coordinator=coordinator, session=session, name=name, workspace=workspace)
        self.window_metadata.functional()
        if self.suffix_window_metadata is not None:
            self.suffix_window_metadata.functional()
            self.packing.functional()
        self.staging_shape = None if self.window_commit is None else tuple(self.window_commit.staging.shape)
        self.layer_staging_shape = None if verify_layer_staging is None else tuple(verify_layer_staging.shape)
        if self.window_commit is not None:
            self.window_commit.functional()
        table_layers = getattr(self.table_requests, "layer_ids", ())
        self._first_engram_layer = table_layers[0] if table_layers else None
        self.defer_l15_engram_publish = bool(
            mode in ("decode", "verify")
            and not self.encoder_only
            and lookahead_inputs is None
            and len(getattr(self.table_requests, "operations", ())) > 1
            and self._first_engram_layer is not None
            and 0 <= self._first_engram_layer < len(self.layers)
            and all(layer_id > self._first_engram_layer for layer_id in table_layers[1:])
            and not self.engram_overlaps
            and not self.ffn_engram_overlaps
        )
        self._needs_initial_selection = _needs_initial_selection(
            self.layers, self.index_capture_layers, stop_at_boundary=True
        )
        self._boundary_needs_selection = {
            i: _needs_initial_selection(
                self.layers[i:],
                {layer_idx - i for layer_idx in self.index_capture_layers if layer_idx >= i},
            )
            for i, layer in enumerate(self.layers)
            if getattr(layer, "boundary", None) is not None
        }
        register_finalizer(session, self.release_outputs)

    def _prepare_head(self, *, vocabulary_parallel, vocabulary_runtime, coordinator, session, name, workspace=None):
        scratch, weights = self.scratch, self.weights
        samples_rows = scratch.hidden.shape[0]
        token_rows = self.output_metadata.token_ids.numel()
        dp_ep = getattr(self, "dp_ep", False)
        can_compact_logits = bool(
            getattr(self, "_compact_logits_requested", False)
            and getattr(self, "scoring", None) is None
            and (vocabulary_parallel or dp_ep or (vocabulary_runtime is None and weights.shard.world_size == 1))
        )
        self.compact_head = bool(
            samples_rows > token_rows or (samples_rows == token_rows and can_compact_logits)
        )
        head_rows = token_rows if self.compact_head else samples_rows
        self.head_hidden = scratch.hidden[:head_rows]
        head_mode = getattr(self, "mode", None)
        is_bf16_tensor_head = isinstance(weights.head, torch.Tensor)
        has_live_counts = getattr(self.output_metadata, "live_counts", None) is not None
        self.head_live_tokens_gating = _target_head_live_gating_enabled(
            head_mode,
            head_rows,
            is_bf16_tensor_head=is_bf16_tensor_head,
            has_live_counts=has_live_counts,
            compact_head=self.compact_head,
        )
        head_live_kwargs = (
            {
                "live_tokens_gating": True,
                "benchmark_live_tokens": _target_head_benchmark_live_rows(head_rows),
            }
            if self.head_live_tokens_gating
            else {}
        )
        self.compact_logits = bool(can_compact_logits and self.compact_head)
        if self.compact_logits:
            compact_chunk_rows = getattr(self, "_compact_head_chunk_rows_requested", None)
            if (
                compact_chunk_rows is not None
                and compact_chunk_rows >= 128
                and not vocabulary_parallel
                and (dp_ep or (vocabulary_runtime is None and weights.shard.world_size == 1))
                and head_rows > compact_chunk_rows
                and is_bf16_tensor_head
            ):
                self.head_live_tokens_gating = _target_head_live_gating_enabled(
                    head_mode,
                    compact_chunk_rows,
                    is_bf16_tensor_head=is_bf16_tensor_head,
                    has_live_counts=has_live_counts,
                    compact_head=True,
                    chunked=True,
                )
                compact_chunk_live_kwargs = (
                    {
                        "live_tokens_gating": True,
                        "benchmark_live_tokens": _target_head_benchmark_live_rows(compact_chunk_rows),
                    }
                    if self.head_live_tokens_gating
                    else {}
                )
                self.head_chunk_rows = compact_chunk_rows
                self.head_hidden = scratch.hidden[:compact_chunk_rows]
                local_slice = scratch.local_logits[:compact_chunk_rows]
                self.head = PreparedVocabularyProjection(self.head_hidden, weights.head, local_slice,
                    local_slice, runtime=None, coordinator=coordinator,
                    session=session, name=name + ".head", row_indices=None, gather=False, workspace=workspace,
                    **compact_chunk_live_kwargs)
                self.head_live_tokens_gating = _effective_head_live_gating(self.head, self.head_live_tokens_gating)
                self.local_logits = local_slice
                self.head.functional(session=session, dynamic_indices=False)
                return
            local_slice = scratch.local_logits[:head_rows]
            self.head = PreparedVocabularyProjection(self.head_hidden, weights.head, local_slice,
                local_slice, runtime=None if dp_ep else vocabulary_runtime, coordinator=coordinator,
                session=session, name=name + ".head", row_indices=None, gather=False, workspace=workspace,
                **head_live_kwargs)
            self.head_live_tokens_gating = _effective_head_live_gating(self.head, self.head_live_tokens_gating)
            self.local_logits = local_slice
            self.head.functional(session=session, dynamic_indices=False)
            return
        chunk_rows = getattr(self, "_head_chunk_rows_requested", None)
        if (
            chunk_rows is not None
            and chunk_rows >= 128
            and not self.compact_head
            and not vocabulary_parallel
            and (dp_ep or (vocabulary_runtime is None and weights.shard.world_size == 1))
            and head_rows > chunk_rows
            and head_rows % chunk_rows == 0
            and is_bf16_tensor_head
        ):
            self.head_live_tokens_gating = _target_head_live_gating_enabled(
                head_mode,
                chunk_rows,
                is_bf16_tensor_head=is_bf16_tensor_head,
                has_live_counts=has_live_counts,
                compact_head=False,
                chunked=True,
            )
            chunk_live_kwargs = (
                {
                    "live_tokens_gating": True,
                    "benchmark_live_tokens": _target_head_benchmark_live_rows(chunk_rows),
                }
                if self.head_live_tokens_gating
                else {}
            )
            self.head_chunk_rows = chunk_rows
            self.head_hidden = scratch.hidden[:chunk_rows]
            local_slice = scratch.local_logits[:chunk_rows]
            self.head = PreparedVocabularyProjection(self.head_hidden, weights.head, local_slice,
                local_slice, runtime=None, coordinator=coordinator,
                session=session, name=name + ".head", row_indices=None, gather=False, workspace=workspace,
                **chunk_live_kwargs)
            self.head_live_tokens_gating = _effective_head_live_gating(self.head, self.head_live_tokens_gating)
            self.local_logits = local_slice
            self.head.functional(session=session, dynamic_indices=False)
            return
        head_output = scratch.logits
        if vocabulary_parallel and self.compact_head:
            # Declare expanded local logits independently of the physical projection rows.
            head_output = scratch.logits.view(-1)[:scratch.local_logits.numel()].view_as(scratch.local_logits)
        self.head = PreparedVocabularyProjection(self.head_hidden, weights.head, scratch.local_logits[:head_rows],
            head_output, runtime=None if dp_ep else vocabulary_runtime, coordinator=coordinator,
            session=session, name=name + ".head",
            row_indices=self.output_metadata.sample_indices if self.compact_head else None,
            gather=not vocabulary_parallel and not dp_ep,
            workspace=workspace,
            **head_live_kwargs)
        self.head_live_tokens_gating = _effective_head_live_gating(self.head, self.head_live_tokens_gating)

        self.local_logits = self.head.output if vocabulary_parallel else scratch.local_logits
        self.head.functional(session=session, dynamic_indices=True)

    def release_outputs(self):
        self.scratch = self.metadata = self.output_scratch = self.output_metadata = None
        self.auxiliary = self.safe_tokens = self.head_hidden = self.local_logits = None

    @property
    def accepts_draft_ctx(self) -> bool:
        rt = getattr(self, "_offload_runtime", None)
        return bool(rt is not None and getattr(rt, "uses_draft_ctx", False))

    @property
    def accepts_draft_surv(self) -> bool:
        rt = getattr(self, "_offload_runtime", None)
        return bool(
            rt is not None
            and self.mode in ("decode", "verify")
            and getattr(getattr(rt, "config", None), "predictor_mode", None) == "learned"
        )

    @property
    def supports_early_embed_prefetch(self) -> bool:
        rt = getattr(self, "_offload_runtime", None)
        emb_weight = getattr(getattr(self, "weights", None), "embedding", None)
        return bool(
            rt is not None
            and self.mode in ("decode", "verify")
            and getattr(rt, "supports_early_embed_prefetch", False)
            and emb_weight is not None
        )

    def prefetch_early_from_draft(
        self,
        token_ids: torch.Tensor,
        draft_ctx: torch.Tensor,
        *,
        spec_width: int,
        draft_surv: torch.Tensor | None = None,
    ) -> bool:
        if not self.supports_early_embed_prefetch:
            return False
        kw = {"draft_ctx": draft_ctx, "spec_width": spec_width}
        if draft_surv is not None:
            kw["draft_surv"] = draft_surv
        return bool(
            self._offload_runtime.prefetch_early_from_tokens(
                token_ids,
                self.weights.embedding,
                **kw,
            )
        )

    @property
    def head_weight(self) -> torch.Tensor | None:
        head = getattr(self.weights, "head", None)
        return head if isinstance(head, torch.Tensor) else None

    def project_head(
        self,
        hidden_chunk: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
        live_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if live_tokens is not None and getattr(self, "head_live_tokens_gating", False):
            return self.head.projection(hidden_chunk, output=output, live_tokens=live_tokens)
        return self.head.projection(hidden_chunk, output=output)

    def project_deferred_head(
        self,
        hidden: torch.Tensor,
        metadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the deferred target vocabulary head and compact-hidden expansion."""
        samples = metadata.sample_indices
        if getattr(self, "head_chunk_rows", None) is not None:
            chunk = self.head_chunk_rows
            head = self.weights.head
            head_cols = head.shape[0] if isinstance(head, torch.Tensor) else head.out_features
            logits_dtype = torch.float32 if isinstance(head, torch.Tensor) else torch.bfloat16
            logits = torch.empty(
                (hidden.shape[0], head_cols),
                dtype=logits_dtype,
                device=hidden.device,
            )
            chunk_head_live = None
            if (
                getattr(self, "head_live_tokens_gating", False)
                and getattr(metadata, "live_counts", None) is not None
                and self.mode == "verify"
            ):
                if self.compact_head:
                    chunk_head_live = metadata.live_counts[:1].to(torch.int32)
                elif (
                    samples.numel() > 0
                    and metadata.starts.numel() > 0
                    and samples.numel() % metadata.starts.numel() == 0
                ):
                    width = samples.numel() // metadata.starts.numel()
                    chunk_head_live = (metadata.live_counts[1:2] * width).to(torch.int32)
            for r0 in range(0, hidden.shape[0], chunk):
                rem = min(chunk, hidden.shape[0] - r0)
                proj_kwargs = {}
                if chunk_head_live is not None:
                    proj_kwargs["live_tokens"] = (chunk_head_live - r0).clamp(0, rem).to(torch.int32)
                if rem == chunk:
                    self.project_head(hidden[r0:r0 + chunk], output=logits[r0:r0 + chunk], **proj_kwargs)
                else:
                    pad_h = torch.zeros((chunk, hidden.shape[1]), dtype=hidden.dtype, device=hidden.device)
                    pad_h[:rem].copy_(hidden[r0:r0 + rem])
                    pad_out = torch.empty((chunk, logits.shape[1]), dtype=logits.dtype, device=logits.device)
                    self.project_head(pad_h, output=pad_out, **proj_kwargs)
                    logits[r0:r0 + rem].copy_(pad_out[:rem])
        else:
            head_live = None
            if (
                getattr(self, "head_live_tokens_gating", False)
                and getattr(metadata, "live_counts", None) is not None
            ):
                if self.compact_head:
                    head_live = metadata.live_counts[:1]
                elif (
                    self.mode == "verify"
                    and samples.numel() > 0
                    and metadata.starts.numel() > 0
                    and samples.numel() % metadata.starts.numel() == 0
                ):
                    width = samples.numel() // metadata.starts.numel()
                    head_live = (metadata.live_counts[1:2] * width).to(torch.int32)
            head_call_kwargs = {"live_tokens": head_live} if head_live is not None else {}
            logits = self.head(
                hidden,
                row_indices=samples if (self.compact_head and not self.compact_logits) else None,
                **head_call_kwargs,
            )
        if self.compact_head and not self.compact_logits:
            hidden = hidden[samples]
        return hidden, logits

    def __call__(
        self,
        metadata,
        *,
        draft_ctx: torch.Tensor | None = None,
        draft_surv: torch.Tensor | None = None,
        skip_embed_prefetch: bool = False,
        defer_head: bool = False,
        prepublished_raw_history: torch.Tensor | None = None,
    ):
        source_metadata = metadata
        if getattr(self.weights, "steering", None) is not None and getattr(metadata, "steering_scale", None) is None:
            raise ValueError("steering-enabled decoder requires per-token scale metadata")
        if prepublished_raw_history is not None:
            raw_history = prepublished_raw_history
        elif getattr(self, "defer_l15_engram_publish", False):
            raw_history = self.table_requests.publish_first_layer(metadata)
        else:
            raw_history = self.table_requests(metadata)
        tokens = (metadata.token_ids.clamp(0, self.weights.embedding.shape[0] - 1)
                  if self.vision is not None else metadata.token_ids)
        if getattr(self, "dp_ep_cp", False):
            local_tokens = torch.index_select(tokens, 0, self.cp_local_rows)
            embedding = self.embedding(token_ids=local_tokens, num_rows=self.cp_local_row_count)
        else:
            embedding = self.embedding(token_ids=tokens, num_rows=metadata.live_counts[:1])
            if self.vision is not None:
                self.vision.inject(metadata, embedding)
        offload_runtime = getattr(self, "_offload_runtime", None)
        if offload_runtime is not None and self.mode in ("decode", "verify"):
            offload_runtime.prepare_step_context(
                embedding,
                metadata.live_counts[:1],
                draft_ctx=draft_ctx,
                draft_surv=draft_surv,
                skip_embed_prefetch=skip_embed_prefetch,
            )
        has_draft_ctx = draft_ctx is not None
        if getattr(self, "dp_ep_cp", False):
            s_tok = self.shard_tokens
            res_a, pre_mix_a = init_mhc_streams(embedding[:s_tok])
            res_b, pre_mix_b = init_mhc_streams(embedding[s_tok:2 * s_tok])
            incoming = (res_a, res_b)
            pre_mix = (pre_mix_a, pre_mix_b)
        elif getattr(self, "row_shard_dma", False):
            res_a, pre_mix_a = init_mhc_streams(embedding, row_indices=self.shard_rows_a)
            res_b, pre_mix_b = init_mhc_streams(embedding, row_indices=self.shard_rows_b)
            incoming = (res_a, res_b)
            pre_mix = (pre_mix_a, pre_mix_b)
        elif getattr(self, "row_shard_roce", False):
            res_sh, pre_mix = init_mhc_streams(embedding, row_indices=self.shard_rows)
            incoming = (res_sh,)
        else:
            residual, pre_mix = init_mhc_streams(embedding)
            incoming = (residual,)
        indices = self.window_metadata(metadata)
        shard_inputs = None
        if (getattr(self, "row_shard_attention", False) or getattr(self, "dp_ep_cp", False)) and isinstance(indices, AttentionGeometry):
            ra, rb = self.shard_rows_a, self.shard_rows_b
            sh_angles = {
                key: (torch.index_select(val, 0, ra), torch.index_select(val, 0, rb))
                for key, val in (indices.angles or {}).items()
                if key[1] == 0
            }
            sh_idx_len = sh_comp_len = sh_pt = active_a = None
            if 2 in indices.ratios:
                r2 = indices.ratios[2]
                sh_idx_len = (torch.index_select(r2.index_lengths, 0, ra), torch.index_select(r2.index_lengths, 0, rb))
                sh_comp_len = (torch.index_select(r2.lengths, 0, ra), torch.index_select(r2.lengths, 0, rb))
                sh_pt = (
                    _select_page_table_rows(metadata.token_page_table, ra),
                    _select_page_table_rows(metadata.token_page_table, rb),
                )
                active_a = r2.lengths[:self.half_tokens].amax().view(1)
            shard_inputs = ShardAttentionInputs(
                window_indices=(
                    torch.index_select(indices.window_indices, 0, ra),
                    torch.index_select(indices.window_indices, 0, rb),
                ),
                window_lengths=(
                    torch.index_select(indices.window_lengths, 0, ra),
                    torch.index_select(indices.window_lengths, 0, rb),
                ),
                angles=sh_angles,
                index_lengths=sh_idx_len,
                compressed_lengths=sh_comp_len,
                page_table=sh_pt,
                active_width_a=active_a,
            )
        elif getattr(self, "row_shard_roce_attn", False) and isinstance(indices, AttentionGeometry):
            rs = self.shard_rows
            decoder_start = self.weights.config.decoder_start
            sh_angles = {
                key: torch.index_select(val, 0, rs)
                for key, val in (indices.angles or {}).items()
                if key[1] == 0
            }
            sh_idx_len = {
                ratio: torch.index_select(geom.index_lengths, 0, rs)
                for ratio, geom in indices.ratios.items()
            }
            sh_comp_len = {
                ratio: torch.index_select(geom.lengths, 0, rs)
                for ratio, geom in indices.ratios.items()
            }
            sh_pt = _select_page_table_rows(metadata.token_page_table, rs) if indices.ratios else None
            needs_req = any(
                getattr(getattr(layer, "attention", None), "use_request_page_table", False)
                for layer in self.layers[:decoder_start]
            )
            sh_req = torch.index_select(metadata.requests, 0, rs) if needs_req else None
            shard_inputs = ShardAttentionInputs(
                window_indices=torch.index_select(indices.window_indices, 0, rs),
                window_lengths=torch.index_select(indices.window_lengths, 0, rs),
                angles=sh_angles,
                index_lengths=sh_idx_len,
                compressed_lengths=sh_comp_len,
                page_table=sh_pt,
                requests=sh_req,
            )
        if getattr(self, "row_shard_attention", False) or getattr(self, "dp_ep_cp", False):
            selection = ((None, None), None, None)
        elif getattr(self, "_needs_initial_selection", True):
            selection_rows = self.shard_tokens if getattr(self, "row_shard_roce_attn", False) else embedding.shape[0]
            selection = (torch.full((selection_rows, 512), -1, dtype=torch.int32, device=embedding.device), None, None)
        else:
            selection = (None, None, None)
        staging = (None if self.staging_shape is None else torch.empty(
            self.staging_shape, dtype=torch.uint8, device=embedding.device))
        layer_staging = (None if self.layer_staging_shape is None else torch.empty(
            self.layer_staging_shape, dtype=torch.uint8, device=embedding.device))
        if self.encoder_only:
            auxiliary = None
            aux_parts = None
            aux_slots = None
            aux_captured = 0
        elif self.dfly2_indices or not self.aux_layers:
            auxiliary = torch.empty(self.auxiliary_shape, dtype=self.auxiliary_dtype, device=embedding.device)
            aux_parts = None
            aux_slots = None
            aux_captured = 0
        else:
            auxiliary = None
            aux_parts = [None] * len(self.aux_layers)
            aux_slots = {}
            for slot, layer_index in enumerate(self.aux_layers):
                aux_slots.setdefault(layer_index, []).append(slot)
            aux_captured = 0
        suffix, records = None, []
        has_image_mask = any(layer.has_image_mask for layer in self.layers)
        image_mask = metadata.token_ids >= 129280 if has_image_mask else None
        image_mask_dma = (
            (
                torch.index_select(image_mask, 0, self.shard_rows_a),
                torch.index_select(image_mask, 0, self.shard_rows_b),
            )
            if image_mask is not None and (getattr(self, "row_shard_dma", False) or getattr(self, "dp_ep_cp", False))
            else None
        )
        image_mask_sh = (
            torch.index_select(image_mask, 0, self.shard_rows)
            if image_mask is not None and getattr(self, "row_shard_roce", False)
            else None
        )
        # Only incoming and pre_mix need to own the initial streams during the layer loop.
        residual = res_a = res_b = res_sh = pre_mix_a = pre_mix_b = None
        engram_states = {consumer: {"partial": None, "chunks": []} for consumer in self.engram_consumers}
        decoder_start = self.weights.config.decoder_start
        for index, layer in enumerate(self.layers):
            boundary = None
            if layer.boundary is not None:
                suffix, state, attn_mix = layer.boundary(incoming, pre_mix, metadata, indices,
                                                        layer.attention.selectors[0])
                metadata = suffix.metadata
                indices = self.suffix_window_metadata(metadata, replay_start=suffix.replay_start)
                boundary = state, attn_mix
                if getattr(self, "_boundary_needs_selection", {}).get(index, True):
                    selection = (torch.full((metadata.positions.numel(), 512), -1,
                                           dtype=torch.int32, device=embedding.device), None, None)
                else:
                    selection = (None, None, None)
                image_mask = metadata.token_ids >= 129280 if has_image_mask else None
            if aux_parts is not None and index in aux_slots:
                part = _mean_four_streams_bf16(incoming[0])
                if suffix is not None:
                    part = torch.where(suffix.live[:, None], part, 0)
                for slot in aux_slots[index]:
                    aux_parts[slot] = part
                    aux_captured += 1
                part = None
                if aux_captured == len(aux_parts):
                    auxiliary = aux_parts[0] if len(aux_parts) == 1 else torch.cat(aux_parts, dim=1)
                    aux_parts = None
            engram_projected = None
            engram_gathered = None
            if index in engram_states:
                # All overlap producers precede their consumer. Keep only the mix inputs.
                engram_projected, engram_gathered = _engram_consumer_inputs(
                    engram_states.pop(index), self.engram_consumers[index][1], incoming
                )
            engram_overlap = None
            if index in self.engram_overlaps:
                consumer, prepare_engram, cr_part, bound, use_gather = self.engram_overlaps[index]
                engram_overlap = (prepare_engram, cr_part, bound, engram_states[consumer], use_gather)
            ffn_engram_overlaps = None
            if index in self.ffn_engram_overlaps:
                ffn_engram_overlaps = tuple(
                    (prepare_engram, cr_part, bound, engram_states[consumer], use_gather)
                    for consumer, prepare_engram, cr_part, bound, use_gather in self.ffn_engram_overlaps[index]
                )
            engram_project = None
            if index in self.engram_projects:
                consumer, consumer_engram = self.engram_projects[index]
                engram_project = (consumer_engram, engram_states[consumer])
            layer_kw = {}
            if ffn_engram_overlaps is not None:
                layer_kw["ffn_engram_overlaps"] = ffn_engram_overlaps
            if shard_inputs is not None and (decoder_start is None or index < decoder_start):
                layer_kw["shard_inputs"] = shard_inputs
            if has_draft_ctx:
                layer_kw["has_draft_ctx"] = True
            if getattr(layer, "row_shard_dma", False) or getattr(layer, "dp_ep_cp", False):
                layer_image_mask = image_mask_dma
            elif getattr(layer, "row_shard_roce", False):
                layer_image_mask = image_mask_sh
            else:
                layer_image_mask = image_mask
            layer_window_cache = (
                layer_staging if layer_staging is not None
                else (None if staging is None else staging[index])
            )
            incoming, pre_mix, record, selection = layer(incoming, pre_mix, metadata, indices, selection,
                boundary=boundary, window_cache=layer_window_cache,
                image_mask=layer_image_mask, engram_projected=engram_projected, engram_gathered=engram_gathered,
                engram_overlap=engram_overlap, engram_project=engram_project, **layer_kw)
            if layer_staging is not None and staging is not None:
                staging[index].copy_(layer_staging[:, 128 * 528:])
                record = (None, record[1])
            if self.index_capture_layers and index in self.index_capture_layers:
                column = self.index_capture_layers.index(index)
                auxiliary[:, column, :].copy_(selection[0])
            records.append(record)
            if (
                getattr(self, "defer_l15_engram_publish", False)
                and index == getattr(self, "_first_engram_layer", None)
            ):
                self.table_requests.publish_remaining_layers(
                    source_metadata, raw_history, dependencies=(incoming[0],),
                )
        if self.encoder_only:
            self.encoder_boundary(incoming, pre_mix, metadata, indices)
            helper_layers = getattr(self, "ep_helper_layers", ())
            if helper_layers:
                ep_dep = incoming[0]
                for helper_layer in helper_layers:
                    ep_dep = helper_layer(ep_dep)
                order_barrier(raw_history, [ep_dep])
            self.table_requests.commit(source_metadata.lengths, raw_history, source_metadata)
            return None, None, None, (staging, tuple(records), raw_history)
        # Drop layer scratch and final-iteration aliases before projecting logits.
        # Commit still owns staging, records and raw_history.
        embedding = layer_staging = layer_window_cache = selection = indices = None
        shard_inputs = layer_kw = layer_image_mask = image_mask = image_mask_dma = image_mask_sh = None
        engram_states = engram_overlap = ffn_engram_overlaps = engram_project = None
        engram_projected = engram_gathered = boundary = state = attn_mix = None
        residual, = incoming
        samples = metadata.sample_indices
        all_rows = self.scoring is not None or self.compact_head
        hidden = _normalized_head(
            residual,
            pre_mix,
            self.weights.norm,
            self.weights.config.text["rms_norm_eps"],
            sample_indices=None if all_rows else samples,
        )
        incoming = residual = pre_mix = None
        if self.scoring is not None:
            self.scoring(hidden)
            hidden = hidden[samples]
        if defer_head:
            logits = None
        else:
            hidden, logits = self.project_deferred_head(hidden, metadata)
        if aux_parts is not None:
            missing = [
                layer_index
                for layer_index, part in zip(self.aux_layers, aux_parts, strict=True)
                if part is None
            ]
            raise RuntimeError(
                f"decoder aux_layers {missing} were not captured across {len(self.layers)} layers"
            )
        if self.mode != "verify":
            self.table_requests.commit(source_metadata.lengths, raw_history, source_metadata)
        return hidden, logits, auxiliary, (staging, tuple(records), raw_history)

    def commit(self, counts, records, metadata):
        if self.window_commit is None:
            raise ValueError("accepted decoder commits require verification staging")
        staging, layers, raw_history = records
        self.window_commit(counts, staging=staging, rows=metadata.state_rows, starts=metadata.starts)
        for layer, record in zip(self.layers, layers, strict=True):
            layer.attention.commit_pending(counts, record, metadata)
        self.table_requests.commit(counts, raw_history, metadata)


def _dp_ep_cap_single_strip_receive(
    max_ep_tokens: int | None,
    world_size: int,
    strip_tokens: int,
    *,
    num_strips: int,
    ep_max_local_tokens: int,
) -> int | None:
    """Cap a single-strip wide DP-EP graph's ``max_ep_tokens`` by the single-strip peer cap.

    Every peer admissible in a single-strip heterogeneous wave has local capacity at most
    ``ep_max_local_tokens`` (which includes ``ep_coexec_prefill_max_tokens`` when
    ``--dp-ep-coexec-prefill`` is enabled). Graphs above the cap, multi-strip waves, and
    callers without a cap keep their existing receive envelope.
    """
    if max_ep_tokens is None or num_strips != 1 or ep_max_local_tokens <= 0:
        return max_ep_tokens
    if 0 < strip_tokens <= ep_max_local_tokens:
        return min(max_ep_tokens, world_size * ep_max_local_tokens)
    return max_ep_tokens

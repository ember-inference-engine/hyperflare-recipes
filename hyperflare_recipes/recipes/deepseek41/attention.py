# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Windowed MLA, source-shared compression, and two-level sparse selection."""

import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import torch
from b12x.gemm import wo_projection
from b12x.quantization import mla_norm_mxfp8, mxfp8
import triton
import triton.language as tl
from b12x.attention import mla_compress
from b12x.preparation import PreparedCall

from hyperflare_recipes.components import sm103_projection
from hyperflare_recipes.components.attention_prologue import (
    can_fuse_attention_prologue,
    run_attention_prologue,
)
from hyperflare_recipes.components.collectives import ConcurrentGatherShards, PreparedAllGather, PreparedGatherShards
from hyperflare_recipes.components.compressed_mla import (
    PreparedCompressedCacheWriter,
    PreparedCompressedMLA,
    supports_fused_mxfp8_wo,
)
from hyperflare_recipes.components.attention_output import PreparedGroupedOutputProjection
from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter
from hyperflare_recipes.components.dense_epilogues import (
    register_dense_gemm_rope,
    run_encoded_projection_rope,
)
from hyperflare_recipes.components.linear import (
    BatchedUnquantizedProjection,
    QuantizedProjection,
    UnquantizedProjection,
    _callable_accepts_kwarg,
)
from hyperflare_recipes.components.mla_norm_quant import PreparedMLANormQuant
from hyperflare_recipes.components.mxfp4_indexer import (
    PreparedMXFP4Indexer,
    supports_compact_block_candidates,
    supports_mxfp4_query_start_loc,
    supports_mxfp4_request_ids,
    supports_wide_mxfp4_indexer,
)
from hyperflare_recipes.components.projection_overlap import (
    ConcurrentAttentionAux,
    register_tc_gemv_rope,
    run_mxfp8_projection_rope,
)
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from ignition.components.state import gather_rows, gather_rows_three, save_hidden
from hyperflare_recipes.components.window_indices import PreparedWindowIndices, WindowIndices
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer
from ignition.preparation.scratch import ScratchArena

from hyperflare_recipes.components.rotary import CompressedRotary as Rotary, PreparedRotaryAngles
from hyperflare_recipes.components.parallel import TensorParallelShard

from .dcp_decode import (
    DcpDecodeContext,
    PreparedDcpTopKMerge,
    sharded_local_geometry,
    sharded_swa_lengths,
)
from .pool import PAGE_TOKENS


def indexer_query_rows() -> int:
    """Return the safe MXFP4 selector batch row limit for the installed b12x pin."""
    return 2048 if supports_wide_mxfp4_indexer() else 512


# Bound indexer workspace while amortizing prefill selection launches.
# Dense encoder layers (< candidate_source) use tiny partial scratch and widen
# to 2048 rows when supported; hierarchical layers (>= candidate_source) stay
# capped at 512 rows so scored_prefill4096 never bloats permanent scratch.
INDEXER_QUERY_ROWS = indexer_query_rows()
HIERARCHICAL_INDEXER_QUERY_ROWS = 512


def indexer_query_rows_for_layer(layer: int, candidate_source: int) -> int:
    """Return the per-selector query row bound for ``layer``."""
    return indexer_query_rows() if layer < candidate_source else HIERARCHICAL_INDEXER_QUERY_ROWS


@dataclass(frozen=True)
class ShardAttentionInputs:
    """Rank-local slices of shared encoder attention geometry across microbatch halves or a RoCE shard."""

    window_indices: tuple[torch.Tensor, torch.Tensor] | torch.Tensor
    window_lengths: tuple[torch.Tensor, torch.Tensor] | torch.Tensor
    angles: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor] | torch.Tensor]
    index_lengths: tuple[torch.Tensor, torch.Tensor] | dict[int, torch.Tensor] | torch.Tensor | None = None
    compressed_lengths: tuple[torch.Tensor, torch.Tensor] | dict[int, torch.Tensor] | torch.Tensor | None = None
    page_table: tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None = None
    active_width_a: torch.Tensor | None = None
    requests: torch.Tensor | None = None


@dataclass(frozen=True)
class CompressionGeometry:
    slots: torch.Tensor
    lengths: torch.Tensor
    index_lengths: torch.Tensor
    active_width: torch.Tensor
    position: torch.Tensor


def _selector_request_ids(metadata):
    """Clamp metadata request rows to the request table in int32 once per forward."""
    page_table = getattr(metadata, "page_table", None)
    if page_table is None or page_table.shape[0] < 1:
        return None
    return metadata.requests.clamp(0, page_table.shape[0] - 1).to(torch.int32).contiguous()


def _resolve_selector_request_ids(metadata, request_ids, shard_inputs, rank_rows, total_rows):
    """Use the shared per-forward int32 request ids when the full mapping applies."""
    if (request_ids is not None and shard_inputs is None and rank_rows is None
            and request_ids.shape[0] >= total_rows):
        return request_ids[:total_rows]
    req_source = (
        shard_inputs.requests
        if shard_inputs is not None and shard_inputs.requests is not None
        else (metadata.requests if rank_rows is None else rank_rows(metadata.requests))
    )[:total_rows]
    return req_source.clamp(0, metadata.page_table.shape[0] - 1).to(torch.int32).contiguous()


@dataclass(frozen=True)
class AttentionGeometry(WindowIndices):
    position: torch.Tensor
    ratios: dict
    angles: dict = None
    selector_request_ids: torch.Tensor | None = None

    def compressed(self, ratio):
        return self.ratios[ratio]


class AttentionIndices(PreparedWindowIndices):
    """Window, compression, and shared rotary angles for layers with identical metadata."""

    def __init__(self, metadata, *, mode, tokens, page_size, width, ratios=(), visible=None,
                 replay_start=None, dcp_world_size: int = 1, dcp_rank_index: torch.Tensor | None = None):
        super().__init__(metadata, mode=mode, tokens=tokens, page_size=page_size, width=width,
                         visible=visible, replay_start=replay_start)
        self.ratio_ids = tuple(sorted(set(ratios)))
        if any(type(ratio) is not int or ratio not in (1, 2) for ratio in self.ratio_ids):
            raise ValueError("DeepSeek V4.1 compression ratios must be one or two")
        if type(dcp_world_size) is not int or dcp_world_size not in (1, 2, 4):
            raise ValueError(f"AttentionIndices dcp_world_size must be 1, 2, or 4, got {dcp_world_size!r}")
        if dcp_world_size > 1 and (
            not isinstance(dcp_rank_index, torch.Tensor)
            or tuple(dcp_rank_index.shape) != (1,)
            or dcp_rank_index.dtype != torch.int64
        ):
            raise ValueError("AttentionIndices with dcp_world_size > 1 requires a 1-element int64 dcp_rank_index tensor")
        self.dcp_world_size = dcp_world_size
        self.dcp_rank_index = dcp_rank_index if dcp_world_size > 1 else None
        self.position = torch.zeros_like(metadata.positions)
        self.ratios = {ratio: CompressionGeometry(
            slots=torch.full_like(metadata.positions, -1),
            lengths=torch.zeros(tokens, dtype=torch.int32, device=metadata.positions.device),
            index_lengths=torch.zeros(tokens, dtype=torch.int32, device=metadata.positions.device),
            active_width=torch.zeros(1, dtype=torch.int32, device=metadata.positions.device),
            position=torch.zeros_like(metadata.positions)) for ratio in self.ratio_ids}
        self.angles = {}
        self.token_offsets = persistent_copy(torch.arange(tokens, dtype=torch.int64, device=metadata.positions.device))
        record_numeric_tensor(self.token_offsets)
        self.need_selector_request_ids = False

    def rotary_angles(self, rotary, *, compressed, ratio=0):
        if rotary is None:
            return None
        key = (bool(compressed), int(ratio))
        if key not in self.angles:
            freqs = rotary.frequencies[key[0]]
            # For ratio == 1, (pos + 1) // 1 * 1 - 1 == pos identically, so (compressed, 1)
            # and (compressed, 0) share bit-identical outputs iff they use the exact same
            # frequency table (distinct rotary instances with different frequencies stay separate).
            alias_key = (key[0], 0 if key[1] == 1 else (1 if key[1] == 0 else -1))
            alias_op = self.angles.get(alias_key)
            if alias_op is not None and getattr(alias_op, "frequencies", None) is freqs:
                if key[1] == 1:
                    self.compressed(1)  # preserve validation that ratio 1 was declared
                self.angles[key] = alias_op
            else:
                positions = self.position if ratio == 0 else self.compressed(ratio).position
                self.angles[key] = PreparedRotaryAngles(positions, freqs, split=True)
        return self.angles[key]

    def compressed(self, ratio):
        if ratio not in self.ratios:
            raise ValueError("compression geometry must be declared before preparing attention")
        return self.ratios[ratio]

    def functional(self):
        super().functional()
        self.position = self.ratios = None
        seen = set()
        for operation in self.angles.values():
            if id(operation) not in seen:
                seen.add(id(operation))
                operation.functional()
        return self

    def __call__(self, metadata, visible=None, replay_start=None):
        if can_fuse_attention_prologue(
            metadata,
            mode=self.mode,
            width=self.width,
            ratio_ids=self.ratio_ids,
            dcp_world_size=self.dcp_world_size,
            angles=self.angles,
            visible=visible,
            replay_start=replay_start,
        ):
            w_slots, w_indices, w_lengths, position, ratio_raw, angles = run_attention_prologue(
                metadata,
                mode=self.mode,
                width=self.width,
                window_page_size=self.window_page_size,
                ratio_ids=self.ratio_ids,
                angles=self.angles,
                visible=visible,
                replay_start=replay_start,
            )
            ratios = {
                ratio: CompressionGeometry(
                    slots=vals[0],
                    lengths=vals[1],
                    index_lengths=vals[2],
                    active_width=vals[3],
                    position=vals[4],
                )
                for ratio, vals in ratio_raw.items()
            }
            return AttentionGeometry(w_slots, w_indices, w_lengths,
                                     self.window_page_size, position, ratios, angles,
                                     selector_request_ids=(
                                         _selector_request_ids(metadata)
                                         if self.need_selector_request_ids else None
                                     ))

        window = super().__call__(metadata, visible=visible, replay_start=replay_start)
        m = metadata
        live, position = m.positions >= 0, m.positions.clamp_min(0)
        ratios = {}
        if self.dcp_world_size > 1:
            for ratio in self.ratio_ids:
                page_records = PAGE_TOKENS // ratio
                lengths, local_page_col, is_owner = sharded_local_geometry(
                    position,
                    live,
                    ratio=ratio,
                    rank_index=self.dcp_rank_index,
                    world_size=self.dcp_world_size,
                    page_tokens=PAGE_TOKENS,
                )
                pages = m.page_table[m.requests, local_page_col.clamp(max=m.page_table.shape[1] - 1)]
                ratios[ratio] = CompressionGeometry(
                    lengths=lengths,
                    index_lengths=lengths.clamp(max=512),
                    active_width=lengths.amax().view(1),
                    slots=torch.where(
                        is_owner & (pages >= 0),
                        pages.long() * page_records + (position % PAGE_TOKENS) // ratio,
                        -1,
                    ),
                    position=(position + 1) // ratio * ratio - ratio,
                )
        else:
            if self.ratio_ids:
                pages = m.page_table[m.requests, (position // PAGE_TOKENS).clamp(max=m.page_table.shape[1] - 1)]
            for ratio in self.ratio_ids:
                lengths = torch.where(live, (position + 1) // ratio, 0).to(torch.int32)
                ratios[ratio] = CompressionGeometry(lengths=lengths, index_lengths=lengths.clamp(max=512),
                    active_width=lengths.amax().view(1),
                    slots=torch.where(live, pages.long() * (PAGE_TOKENS // ratio) + (position % PAGE_TOKENS) // ratio, -1),
                    position=(position + 1) // ratio * ratio - ratio)
        angles = {}
        computed_ops = {}
        for key, operation in self.angles.items():
            op_id = id(operation)
            if op_id not in computed_ops:
                computed_ops[op_id] = operation(position if key[1] == 0 else ratios[key[1]].position)
            angles[key] = computed_ops[op_id]
        return AttentionGeometry(window.window_slots, window.window_indices, window.window_lengths,
                                 window.window_page_size, position, ratios, angles,
                                 selector_request_ids=(
                                     _selector_request_ids(m)
                                     if self.need_selector_request_ids else None
                                 ))


@lru_cache(maxsize=16)
def _device_supports_pdl(device_index: int) -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device_index)
    return major >= 9


def _supports_pdl(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    return _device_supports_pdl(index)


def normalize(source, weight, out, eps):
    value = source.float()
    out.copy_((value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)) * weight.float())


@triton.jit
def _q_kv_norm_rope_impl(
    X, QW, KW, ANGLES, Q_OUT, KV_OUT, EPS: tl.constexpr, USE_PDL: tl.constexpr
):
    """Fused Q RMSNorm (1280) + KV RMSNorm (512) + KV RoPE (last 64), bit-exact BF16 seam."""
    row = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    if task == 0:
        c0 = tl.arange(0, 1024)
        c1 = 1024 + tl.arange(0, 256)
        qw0 = tl.load(QW + c0).to(tl.float32)
        qw1 = tl.load(QW + c1).to(tl.float32)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        x_base = X + row * 1792
        qx0 = tl.load(x_base + c0, eviction_policy="evict_first").to(tl.float32)
        qx1 = tl.load(x_base + c1, eviction_policy="evict_first").to(tl.float32)
        ss0 = tl.sum(tl.reshape(qx0 * qx0, (256, 4)), 1)
        ss = tl.sum(ss0 + qx1 * qx1, 0)
        qinv = tl.rsqrt(ss * (1.0 / 1280.0) + EPS)
        q_base = Q_OUT + row * 1280
        tl.store(q_base + c0, (qx0 * qinv * qw0).to(tl.bfloat16))
        tl.store(q_base + c1, (qx1 * qinv * qw1).to(tl.bfloat16))
    else:
        kc = tl.arange(0, 512)
        kw = tl.load(KW + kc).to(tl.float32)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        kx = tl.load(X + row * 1792 + 1280 + kc, eviction_policy="evict_first").to(tl.float32)
        kinv = tl.rsqrt(tl.sum(kx * kx, 0) * (1.0 / 512.0) + EPS)
        ky = (kx * kinv * kw).to(tl.bfloat16)
        a_bf16, b_bf16 = tl.split(tl.reshape(ky, (256, 2)))
        pair = tl.arange(0, 256)
        in_rope = pair >= 224
        ang_off = pair - 224
        cos = tl.load(ANGLES + row * 64 + ang_off, mask=in_rope, other=1.0)
        sin = tl.load(ANGLES + row * 64 + 32 + ang_off, mask=in_rope, other=0.0)
        a = a_bf16.to(tl.float32)
        b = b_bf16.to(tl.float32)
        out_a = tl.where(in_rope, (a * cos - b * sin).to(tl.bfloat16), a_bf16)
        out_b = tl.where(in_rope, (a * sin + b * cos).to(tl.bfloat16), b_bf16)
        tl.store(KV_OUT + row * 512 + kc, tl.reshape(tl.join(out_a, out_b), (512,)))
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _q_kv_norm_rope_kernel(X, QW, KW, ANGLES, Q_OUT, KV_OUT, EPS: tl.constexpr):
    """Fused Q RMSNorm (1280) + KV RMSNorm (512) + KV RoPE (last 64), bit-exact BF16 seam."""
    _q_kv_norm_rope_impl(X, QW, KW, ANGLES, Q_OUT, KV_OUT, EPS=EPS, USE_PDL=False)


@triton.jit
def _q_kv_norm_rope_kernel_pdl(X, QW, KW, ANGLES, Q_OUT, KV_OUT, EPS: tl.constexpr):
    """SM90+/SM120 PDL variant of ``_q_kv_norm_rope_kernel``."""
    _q_kv_norm_rope_impl(X, QW, KW, ANGLES, Q_OUT, KV_OUT, EPS=EPS, USE_PDL=True)


def _q_kv_norm_rope(projected, qw, kw, angles, eps):
    rows = projected.shape[0]
    query_low = torch.empty((rows, 1280), dtype=torch.bfloat16, device=projected.device)
    window_values = torch.empty((rows, 512), dtype=torch.bfloat16, device=projected.device)
    if rows == 0:
        return query_low, window_values
    use_pdl = _supports_pdl(projected.device)
    kernel = _q_kv_norm_rope_kernel_pdl if use_pdl else _q_kv_norm_rope_kernel
    launch_kwargs = {"num_warps": 4, "launch_pdl": True} if use_pdl else {"num_warps": 4}
    torch.library.wrap_triton(kernel)[(rows, 2)](
        projected, qw, kw, angles, query_low, window_values, eps, **launch_kwargs)
    return query_low, window_values


@triton.jit
def _index_norm_and_rotate_impl(
    KEYS_IN, KW, ANGLES, KEYS_OUT, LATENT, SLOTS,
    EPS: tl.constexpr, HAS_SLOTS: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Single-warp fused index_k RMSNorm (128) + index_k RoPE (last 64) + latent RoPE (last 64)."""
    row = tl.program_id(0).to(tl.int64)
    c64 = tl.arange(0, 64)
    kw0 = tl.load(KW + c64).to(tl.float32)
    kw1 = tl.load(KW + 64 + c64).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if HAS_SLOTS:
        if tl.load(SLOTS + row) < 0:
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
    pair = tl.arange(0, 32)
    ang_base = ANGLES + row * 64
    cos = tl.load(ang_base + pair)
    sin = tl.load(ang_base + 32 + pair)
    k_in = KEYS_IN + row * 128
    kx0 = tl.load(k_in + c64, eviction_policy="evict_first").to(tl.float32)
    kx1 = tl.load(k_in + 64 + c64, eviction_policy="evict_first").to(tl.float32)
    kinv = tl.rsqrt(tl.sum(kx0 * kx0 + kx1 * kx1, 0) * (1.0 / 128.0) + EPS)
    k_out = KEYS_OUT + row * 128
    tl.store(k_out + c64, (kx0 * kinv * kw0).to(tl.bfloat16))
    kr = (kx1 * kinv * kw1).to(tl.bfloat16)
    ka, kb = tl.split(tl.reshape(kr, (32, 2)))
    ka = ka.to(tl.float32)
    kb = kb.to(tl.float32)
    tl.store(
        k_out + 64 + c64,
        tl.reshape(tl.join((ka * cos - kb * sin).to(tl.bfloat16), (ka * sin + kb * cos).to(tl.bfloat16)), (64,)),
    )
    lat_ptr = LATENT + row * 512 + 448 + c64
    lv = tl.load(lat_ptr)
    la, lb = tl.split(tl.reshape(lv, (32, 2)))
    la = la.to(tl.float32)
    lb = lb.to(tl.float32)
    tl.store(
        lat_ptr,
        tl.reshape(tl.join((la * cos - lb * sin).to(tl.bfloat16), (la * sin + lb * cos).to(tl.bfloat16)), (64,)),
    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _index_norm_and_rotate_kernel(KEYS_IN, KW, ANGLES, KEYS_OUT, LATENT, EPS: tl.constexpr):
    """Fused index_k RMSNorm (128) + index_k RoPE (last 64) + latent RoPE (last 64)."""
    _index_norm_and_rotate_impl(
        KEYS_IN, KW, ANGLES, KEYS_OUT, LATENT, KEYS_IN, EPS=EPS, HAS_SLOTS=False, USE_PDL=False,
    )


@triton.jit
def _index_norm_and_rotate_kernel_pdl(KEYS_IN, KW, ANGLES, KEYS_OUT, LATENT, EPS: tl.constexpr):
    """SM90+/SM120 PDL variant of ``_index_norm_and_rotate_kernel``."""
    _index_norm_and_rotate_impl(
        KEYS_IN, KW, ANGLES, KEYS_OUT, LATENT, KEYS_IN, EPS=EPS, HAS_SLOTS=False, USE_PDL=True,
    )


@triton.jit
def _index_norm_and_rotate_slots_kernel(KEYS_IN, KW, ANGLES, KEYS_OUT, LATENT, SLOTS, EPS: tl.constexpr):
    """Slot-gated variant of ``_index_norm_and_rotate_kernel`` skipping ``SLOTS[row] < 0``."""
    _index_norm_and_rotate_impl(
        KEYS_IN, KW, ANGLES, KEYS_OUT, LATENT, SLOTS, EPS=EPS, HAS_SLOTS=True, USE_PDL=False,
    )


@triton.jit
def _index_norm_and_rotate_slots_kernel_pdl(KEYS_IN, KW, ANGLES, KEYS_OUT, LATENT, SLOTS, EPS: tl.constexpr):
    """SM90+/SM120 PDL slot-gated variant of ``_index_norm_and_rotate_kernel``."""
    _index_norm_and_rotate_impl(
        KEYS_IN, KW, ANGLES, KEYS_OUT, LATENT, SLOTS, EPS=EPS, HAS_SLOTS=True, USE_PDL=True,
    )


def _index_norm_and_rotate(keys_raw, kw, latent, angles, eps, slots=None):
    rows = keys_raw.shape[0]
    keys = torch.empty((rows, 128), dtype=torch.bfloat16, device=keys_raw.device)
    if rows == 0:
        return keys
    use_pdl = _supports_pdl(keys_raw.device)
    launch_kwargs = {"num_warps": 1, "launch_pdl": True} if use_pdl else {"num_warps": 1}
    use_slots = (
        slots is not None
        and isinstance(slots, torch.Tensor)
        and slots.ndim == 1
        and slots.shape[0] == rows
        and slots.is_contiguous()
        and slots.device == keys_raw.device
    )
    if use_slots:
        kernel = _index_norm_and_rotate_slots_kernel_pdl if use_pdl else _index_norm_and_rotate_slots_kernel
        torch.library.wrap_triton(kernel)[(rows,)](
            keys_raw, kw, angles, keys, latent, slots, eps, **launch_kwargs)
    else:
        kernel = _index_norm_and_rotate_kernel_pdl if use_pdl else _index_norm_and_rotate_kernel
        torch.library.wrap_triton(kernel)[(rows,)](
            keys_raw, kw, angles, keys, latent, eps, **launch_kwargs)
    return keys


@dataclass(frozen=True)
class AttentionScratch:
    ATTENTION_INDEXER_ROLES = frozenset(
        {
            "attn.selected",
            "attn.candidates",
            "attn.candidate_counts",
            "attn.index_query",
            "attn.index_weights",
            "attn.index_keys",
            "attn.normalized_keys",
        }
    )

    projected: torch.Tensor
    query_low: torch.Tensor
    query: torch.Tensor
    window_values: torch.Tensor
    attended: torch.Tensor
    output: torch.Tensor
    selected: torch.Tensor
    candidates: torch.Tensor
    candidate_counts: torch.Tensor
    index_query: torch.Tensor
    index_weights: torch.Tensor
    index_keys: torch.Tensor
    normalized_keys: torch.Tensor

    @classmethod
    def declaration_specs(cls, tokens, world, device, *, candidate_tokens=None, shard_rows=None):
        """Return ordered ``(role, shape, dtype, fill)`` AttentionScratch declarations."""
        del device
        candidate_tokens = tokens if candidate_tokens is None else candidate_tokens
        if type(candidate_tokens) is not int or not 0 < candidate_tokens <= tokens:
            raise ValueError("candidate row capacity must fit the attention token capacity")
        first, last = TensorParallelShard(0, world).padded_partition(8)
        if shard_rows is not None:
            rows, candidates, heads = shard_rows, min(candidate_tokens, shard_rows), 64
        else:
            rows, candidates, heads = tokens, candidate_tokens, (last - first) * 8
        try:
            from hyperflare_recipes.components.mxfp4_indexer import (
                mxfp4_candidate_buffer_width,
            )

            candidate_width = mxfp4_candidate_buffer_width()
        except ImportError:
            candidate_width = 16384
        return (
            ("attn.projected", (rows, 1792), torch.bfloat16, None),
            ("attn.query_low", (rows, 1280), torch.bfloat16, None),
            ("attn.query", (rows, heads, 512), torch.bfloat16, None),
            ("attn.window_values", (rows, 512), torch.bfloat16, None),
            ("attn.attended", (rows, heads, 512), torch.bfloat16, None),
            ("attn.output", (rows, 5120), torch.bfloat16, None),
            ("attn.selected", (rows, 512), torch.int32, -1),
            ("attn.candidates", (candidates, candidate_width), torch.int32, -1),
            ("attn.candidate_counts", (candidates,), torch.int32, None),
            ("attn.index_query", (rows, 32, 128), torch.bfloat16, None),
            ("attn.index_weights", (rows, 32), torch.bfloat16, None),
            ("attn.index_keys", (tokens, 128), torch.bfloat16, None),
            ("attn.normalized_keys", (tokens, 128), torch.bfloat16, None),
        )

    @classmethod
    def allocate(cls, tokens, world, device, *, candidate_tokens=None, shard_rows=None, examples=None,
                 overlay_allocator=None, include_indexer=True):
        from .attention_logits_overlay import DEDICATED_ATTENTION_ROLES

        indexer_roles = cls.ATTENTION_INDEXER_ROLES

        def existing_declaration(role, dtype):
            resolved_device = torch.device(device)
            if resolved_device.type == "cuda" and resolved_device.index is None:
                resolved_device = torch.device("cuda", torch.cuda.current_device())
            for key, value in examples.items():
                if not isinstance(key, tuple) or len(key) != 3:
                    continue
                key_role, key_dtype, key_device = key
                if key_role != role or key_dtype != dtype:
                    continue
                if key_device == resolved_device:
                    return value
            return None

        def alloc(role, shape, dtype=torch.bfloat16):
            if not include_indexer and role in indexer_roles:
                # Draft layers never load selector/indexer weights, so keep the
                # dataclass attributes as zero-extent placeholders instead of
                # reserving or declaring their storage.
                skipped_shape = (0, *shape[1:]) if len(shape) > 1 else (0,)
                if (
                    overlay_allocator is None
                    and examples is not None
                    and role not in DEDICATED_ATTENTION_ROLES
                ):
                    # Preserve the existing aliased-view contract for callers
                    # that share a pre-existing declaration catalog without
                    # creating a new zero-element declaration entry.
                    existing = existing_declaration(role, dtype)
                    if existing is not None:
                        try:
                            return existing.reshape(-1)[:0].view(skipped_shape)
                        except (AttributeError, RuntimeError):
                            pass
                return torch.zeros(skipped_shape, dtype=dtype, device=device)
            if overlay_allocator is not None and role not in DEDICATED_ATTENTION_ROLES:
                return overlay_allocator(role, shape, dtype)
            if examples is not None:
                return declaration_tensor(examples, role, shape, dtype, device)
            return torch.zeros(shape, dtype=dtype, device=device)
        values = []
        for role, shape, dtype, fill in cls.declaration_specs(
                tokens, world, device, candidate_tokens=candidate_tokens, shard_rows=shard_rows):
            tensor = alloc(role, shape, dtype)
            if fill is not None:
                tensor.fill_(fill)
            values.append(tensor)
        return cls(*values)


@triton.jit
def _commit_ratio2_pending_impl(
    Values, Gates, QueryStart, Starts, StateRows, Counts,
    DestValues, DestGates, DestPosition,
    vs, gs, dvs, dgs, dps,
    MAX_ROW: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    count = tl.load(Counts + row).to(tl.int64)
    if count <= 0:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    slot = tl.load(StateRows + row).to(tl.int64)
    position = tl.load(Starts + row).to(tl.int64) + count - 1
    is_even = (position & 1) == 0
    tl.store(DestPosition + slot * dps, tl.where(is_even, position, -1))
    if is_even:
        src = tl.load(QueryStart + row).to(tl.int64) + count - 1
        src = tl.minimum(tl.maximum(src, 0), MAX_ROW)
        cols = tl.arange(0, BLOCK)
        if WIDTH == BLOCK:
            tl.store(
                DestValues + slot * dvs + cols,
                tl.load(Values + src * vs + cols, eviction_policy="evict_first"),
            )
            tl.store(
                DestGates + slot * dgs + cols,
                tl.load(Gates + src * gs + cols, eviction_policy="evict_first"),
            )
        else:
            mask = cols < WIDTH
            tl.store(
                DestValues + slot * dvs + cols,
                tl.load(Values + src * vs + cols, mask=mask, eviction_policy="evict_first"),
                mask=mask,
            )
            tl.store(
                DestGates + slot * dgs + cols,
                tl.load(Gates + src * gs + cols, mask=mask, eviction_policy="evict_first"),
                mask=mask,
            )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _commit_ratio2_pending(
    Values, Gates, QueryStart, Starts, StateRows, Counts,
    DestValues, DestGates, DestPosition,
    vs, gs, dvs, dgs, dps,
    MAX_ROW: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    _commit_ratio2_pending_impl(
        Values, Gates, QueryStart, Starts, StateRows, Counts,
        DestValues, DestGates, DestPosition,
        vs, gs, dvs, dgs, dps,
        MAX_ROW=MAX_ROW, WIDTH=WIDTH, BLOCK=BLOCK, USE_PDL=False,
    )


@triton.jit
def _commit_ratio2_pending_pdl(
    Values, Gates, QueryStart, Starts, StateRows, Counts,
    DestValues, DestGates, DestPosition,
    vs, gs, dvs, dgs, dps,
    MAX_ROW: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    _commit_ratio2_pending_impl(
        Values, Gates, QueryStart, Starts, StateRows, Counts,
        DestValues, DestGates, DestPosition,
        vs, gs, dvs, dgs, dps,
        MAX_ROW=MAX_ROW, WIDTH=WIDTH, BLOCK=BLOCK, USE_PDL=True,
    )


@triton.jit(do_not_specialize=("offset", "half_rows", "rows"))
def _prepare_compress_half_meta_kernel(
    LiveCounts,
    QueryStartLoc,
    StartsIn,
    QslOut,
    CountsOut,
    StartsOut,
    offset,
    half_rows,
    rows,
    SHIFT_STARTS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Build half-chunk compressor qsl, live_counts, and shifted starts in one CTA."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    offset64 = tl.full((), 0, tl.int64) + offset
    half64 = tl.full((), 0, tl.int64) + half_rows
    live0 = tl.load(LiveCounts).to(tl.int64)
    live1 = tl.load(LiveCounts + 1).to(tl.int32)
    qsl0 = tl.load(QueryStartLoc).to(tl.int32)
    nt = tl.minimum(tl.maximum(live0 - offset64, 0), half64).to(tl.int32)
    tl.store(QslOut, qsl0)
    tl.store(QslOut + 1, nt)
    tl.store(CountsOut, nt)
    tl.store(CountsOut + 1, live1)
    if SHIFT_STARTS:
        rows64 = tl.full((), 0, tl.int64) + rows
        r = tl.arange(0, BLOCK_R).to(tl.int64)
        mask = r < rows64
        base = tl.load(StartsIn + r, mask=mask, other=0)
        tl.store(StartsOut + r, base + half64.to(StartsOut.dtype.element_ty), mask=mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _can_fuse_compress_half_meta(metadata, half_rows: int, half_idx: int) -> bool:
    if isinstance(half_rows, bool) or not isinstance(half_rows, int) or not (0 < half_rows < (1 << 31)):
        return False
    if isinstance(half_idx, bool) or half_idx not in (0, 1):
        return False
    lc = getattr(metadata, "live_counts", None)
    qsl = getattr(metadata, "query_start_loc", None)
    starts = getattr(metadata, "starts", None)
    if lc is None or qsl is None or starts is None:
        return False
    if not (lc.is_cuda and qsl.device == lc.device and starts.device == lc.device):
        return False
    if not (lc.ndim == 1 and lc.shape[0] >= 2 and lc.is_contiguous() and lc.dtype == torch.int32):
        return False
    if not (qsl.ndim == 1 and qsl.shape[0] >= 1 and qsl.is_contiguous() and qsl.dtype == torch.int32):
        return False
    if half_idx == 1:
        if not (
            starts.ndim == 1
            and 1 <= starts.shape[0] <= 1024
            and starts.is_contiguous()
            and starts.dtype in (torch.int32, torch.int64)
        ):
            return False
    return True


def _prepare_compress_half_meta(metadata, half_rows: int, half_idx: int):
    if _can_fuse_compress_half_meta(metadata, half_rows, half_idx):
        device = metadata.live_counts.device
        qsl = torch.empty((2,), dtype=torch.int32, device=device)
        counts = torch.empty((2,), dtype=torch.int32, device=device)
        shift_starts = half_idx != 0
        starts = torch.empty_like(metadata.starts) if shift_starts else metadata.starts
        rows = int(metadata.starts.shape[0]) if shift_starts else 1
        block_r = max(16, triton.next_power_of_2(rows)) if shift_starts else 16
        use_pdl = _supports_pdl(device)
        launch_kwargs = (
            {"num_warps": 1, "USE_PDL": True, "launch_pdl": True}
            if use_pdl
            else {"num_warps": 1, "USE_PDL": False}
        )
        torch.library.wrap_triton(_prepare_compress_half_meta_kernel)[(1,)](
            metadata.live_counts,
            metadata.query_start_loc,
            metadata.starts if shift_starts else metadata.query_start_loc,
            qsl,
            counts,
            starts if shift_starts else qsl,
            0 if half_idx == 0 else half_rows,
            half_rows,
            rows,
            SHIFT_STARTS=shift_starts,
            BLOCK_R=block_r,
            **launch_kwargs,
        )
        return qsl, counts, starts
    offset = 0 if half_idx == 0 else half_rows
    nt = (metadata.live_counts[:1] - offset).clamp(0, half_rows).to(torch.int32)
    qsl = torch.cat((metadata.query_start_loc[:1], nt), dim=0)
    counts = torch.cat((nt, metadata.live_counts[1:2]), dim=0)
    starts = metadata.starts if half_idx == 0 else metadata.starts + half_rows
    return qsl, counts, starts


@triton.jit(do_not_specialize=("pvs", "pgs", "pps", "dvs", "dgs", "dps", "dest_rows"))
def _save_ratio2_pending_kernel(
    PendingValues,
    PendingGates,
    PendingPosition,
    Lengths,
    StateRows,
    DestValues,
    DestGates,
    DestPosition,
    pvs,
    pgs,
    pps,
    dvs,
    dgs,
    dps,
    dest_rows,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    GATE_CARRY_BY_POS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Save ratio-2 pending values, gates, and position into continuation pool rows in one launch."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    length = tl.load(Lengths + row).to(tl.int64)
    dest_rows64 = tl.full((), 0, tl.int64) + dest_rows
    if length > 0:
        slot = tl.load(StateRows + row).to(tl.int64)
        if (slot > 0) & (slot < dest_rows64):
            pvs64 = tl.full((), 0, tl.int64) + pvs
            pgs64 = tl.full((), 0, tl.int64) + pgs
            pps64 = tl.full((), 0, tl.int64) + pps
            dvs64 = tl.full((), 0, tl.int64) + dvs
            dgs64 = tl.full((), 0, tl.int64) + dgs
            dps64 = tl.full((), 0, tl.int64) + dps
            pos = tl.load(PendingPosition + row * pps64)
            tl.store(DestPosition + slot * dps64, pos)
            if GATE_CARRY_BY_POS:
                write_carry = pos >= 0
            else:
                write_carry = tl.full((), 1, tl.int32) != 0
            if write_carry:
                cols = tl.arange(0, BLOCK).to(tl.int64)
                if WIDTH == BLOCK:
                    tl.store(
                        DestValues + slot * dvs64 + cols,
                        tl.load(PendingValues + row * pvs64 + cols, eviction_policy="evict_first"),
                    )
                    tl.store(
                        DestGates + slot * dgs64 + cols,
                        tl.load(PendingGates + row * pgs64 + cols, eviction_policy="evict_first"),
                    )
                else:
                    mask = cols < WIDTH
                    tl.store(
                        DestValues + slot * dvs64 + cols,
                        tl.load(PendingValues + row * pvs64 + cols, mask=mask, eviction_policy="evict_first"),
                        mask=mask,
                    )
                    tl.store(
                        DestGates + slot * dgs64 + cols,
                        tl.load(PendingGates + row * pgs64 + cols, mask=mask, eviction_policy="evict_first"),
                        mask=mask,
                    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _can_fuse_save_ratio2_pending(
    pending_values,
    pending_gates,
    pending_position,
    lengths,
    state_rows,
    dest_values,
    dest_gates,
    dest_position,
) -> bool:
    if not dest_values.is_cuda:
        return False
    device = dest_values.device
    for tensor in (
        pending_values,
        pending_gates,
        pending_position,
        lengths,
        state_rows,
        dest_gates,
        dest_position,
    ):
        if tensor.device != device:
            return False
    if pending_values is dest_values or pending_gates is dest_gates or pending_position is dest_position:
        return False
    if pending_values.ndim != 2 or pending_gates.ndim != 2:
        return False
    rows, width = int(pending_values.shape[0]), int(pending_values.shape[1])
    if rows <= 0 or not (0 < width <= 2048):
        return False
    if tuple(pending_gates.shape) != (rows, width):
        return False
    if pending_values.stride(1) != 1 or pending_gates.stride(1) != 1:
        return False
    if pending_values.stride(0) < width or pending_gates.stride(0) < width:
        return False
    if pending_position.ndim == 1:
        if pending_position.shape[0] != rows or pending_position.stride(0) < 1:
            return False
    elif pending_position.ndim == 2:
        if tuple(pending_position.shape) != (rows, 1) or pending_position.stride(1) != 1 or pending_position.stride(0) < 1:
            return False
    else:
        return False
    if dest_values.ndim != 2 or dest_gates.ndim != 2 or dest_position.ndim != 2:
        return False
    dest_rows = int(dest_values.shape[0])
    if dest_rows <= 0 or dest_gates.shape[0] != dest_rows or dest_position.shape[0] != dest_rows:
        return False
    if dest_values.shape[1] != width or dest_gates.shape[1] != width or dest_position.shape[1] != 1:
        return False
    if dest_values.stride(1) != 1 or dest_gates.stride(1) != 1:
        return False
    if dest_values.stride(0) < width or dest_gates.stride(0) < width or dest_position.stride(0) < 1:
        return False
    if pending_values.dtype != dest_values.dtype or pending_gates.dtype != dest_gates.dtype:
        return False
    if pending_position.dtype != dest_position.dtype or pending_position.dtype not in (torch.int32, torch.int64):
        return False
    if not (lengths.ndim == 1 and lengths.shape[0] == rows and lengths.is_contiguous() and lengths.dtype in (torch.int32, torch.int64)):
        return False
    if not (state_rows.ndim == 1 and state_rows.shape[0] == rows and state_rows.is_contiguous() and state_rows.dtype in (torch.int32, torch.int64)):
        return False
    return True


def _save_ratio2_pending(
    pending_values,
    pending_gates,
    pending_position,
    lengths,
    state_rows,
    dest_values,
    dest_gates,
    dest_position,
    *,
    gate_carry_by_pos: bool,
) -> None:
    rows = int(pending_values.shape[0])
    if rows == 0:
        return
    if _can_fuse_save_ratio2_pending(
        pending_values,
        pending_gates,
        pending_position,
        lengths,
        state_rows,
        dest_values,
        dest_gates,
        dest_position,
    ):
        width = int(pending_values.shape[1])
        use_pdl = _supports_pdl(dest_values.device)
        launch_kwargs = (
            {"num_warps": 4, "USE_PDL": True, "launch_pdl": True}
            if use_pdl
            else {"num_warps": 4, "USE_PDL": False}
        )
        torch.library.wrap_triton(_save_ratio2_pending_kernel)[(rows,)](
            pending_values,
            pending_gates,
            pending_position,
            lengths,
            state_rows,
            dest_values,
            dest_gates,
            dest_position,
            pending_values.stride(0),
            pending_gates.stride(0),
            pending_position.stride(0),
            dest_values.stride(0),
            dest_gates.stride(0),
            dest_position.stride(0),
            dest_values.shape[0],
            WIDTH=width,
            BLOCK=max(16, triton.next_power_of_2(width)),
            GATE_CARRY_BY_POS=gate_carry_by_pos,
            **launch_kwargs,
        )
        return
    active = lengths > 0
    carry_mask = active & (pending_position.view(-1) >= 0) if gate_carry_by_pos else active
    save_hidden(pending_values.view(rows, -1), dest_values, state_rows, carry_mask)
    save_hidden(pending_gates.view(rows, -1), dest_gates, state_rows, carry_mask)
    save_hidden(pending_position.view(rows, -1), dest_position, state_rows, active)


def _supports_strided_vg() -> bool:
    fn = getattr(mla_compress, "supports_strided_vg", None)
    if callable(fn):
        return bool(fn())
    return bool(getattr(mla_compress, "SUPPORTS_STRIDED_VG", False))


_COMPRESSOR_VG_WEIGHT_CACHE: dict[
    int,
    tuple[
        weakref.ReferenceType[torch.Tensor],
        weakref.ReferenceType[torch.Tensor],
        int,
        int,
        torch.Tensor,
    ],
] = {}


def _evict_compressor_vg_weight(key: int, expected_ref: weakref.ReferenceType[torch.Tensor]) -> None:
    entry = _COMPRESSOR_VG_WEIGHT_CACHE.get(key)
    if entry is not None and entry[0] is expected_ref:
        _COMPRESSOR_VG_WEIGHT_CACHE.pop(key, None)


def _compressor_vg_weight(values_weight: torch.Tensor, gates_weight: torch.Tensor) -> torch.Tensor:
    """Return a contiguous ``cat((values, gates), dim=0)`` weight shared across catalog graphs.

    When ``values_weight`` and ``gates_weight`` are already adjacent row slices of one
    contiguous resident allocation (as loaded by ``DeepSeekWeightLoader``), return a
    zero-copy view without allocating a duplicate 10 MiB/layer buffer in
    ``_COMPRESSOR_VG_WEIGHT_CACHE`` (reclaiming 30 MiB/rank of untracked storage).
    Otherwise fall back to the weak-ref cache keyed by ``id(values_weight)`` (preserving
    ``--reuse-weights`` compatibility with legacy exports that stored them separately).
    """
    if (
        values_weight.ndim == 2
        and gates_weight.ndim == 2
        and values_weight.is_contiguous()
        and gates_weight.is_contiguous()
        and values_weight.device == gates_weight.device
        and values_weight.device.type != "meta"
        and values_weight.dtype == gates_weight.dtype
        and values_weight.shape[1] == gates_weight.shape[1]
        and values_weight.numel() > 0
        and gates_weight.numel() > 0
    ):
        try:
            v_storage = values_weight.untyped_storage()
            g_storage = gates_weight.untyped_storage()
            v_ptr = int(v_storage.data_ptr())
            g_ptr = int(g_storage.data_ptr())
        except (RuntimeError, NotImplementedError):
            v_ptr = g_ptr = 0
        if (
            v_ptr != 0
            and v_ptr == g_ptr
            and int(gates_weight.storage_offset())
            == int(values_weight.storage_offset()) + values_weight.numel()
        ):
            total_rows = values_weight.shape[0] + gates_weight.shape[0]
            width = values_weight.shape[1]
            return torch.empty(0, dtype=values_weight.dtype, device=values_weight.device).set_(
                v_storage,
                values_weight.storage_offset(),
                (total_rows, width),
                (width, 1),
            )
    key = id(values_weight)
    v_ver = int(values_weight._version)
    g_ver = int(gates_weight._version)
    entry = _COMPRESSOR_VG_WEIGHT_CACHE.get(key)
    if entry is not None:
        v_ref, g_ref, cached_v_ver, cached_g_ver, cached_vg = entry
        if (
            v_ref() is values_weight
            and g_ref() is gates_weight
            and cached_v_ver == v_ver
            and cached_g_ver == g_ver
            and cached_vg.device == values_weight.device
            and cached_vg.dtype == values_weight.dtype
            and cached_vg.shape == (values_weight.shape[0] + gates_weight.shape[0], values_weight.shape[1])
        ):
            return cached_vg
    vg_weight = torch.cat((values_weight, gates_weight), dim=0).contiguous()
    v_ref_box: list[weakref.ReferenceType[torch.Tensor]] = []
    v_ref = weakref.ref(
        values_weight,
        lambda _ref, k=key, box=v_ref_box: _evict_compressor_vg_weight(k, box[0]),
    )
    v_ref_box.append(v_ref)
    g_ref = weakref.ref(
        gates_weight,
        lambda _ref, k=key, vr=v_ref: _evict_compressor_vg_weight(k, vr),
    )
    _COMPRESSOR_VG_WEIGHT_CACHE[key] = (v_ref, g_ref, v_ver, g_ver, vg_weight)
    return vg_weight


_COMPRESSOR_VG_LIVE_GATING_MIN_TOKENS = 64
_ATTENTION_PROJECTION_LIVE_GATING_MIN_TOKENS = 64
# Keep single-pass MLA live-row gating at >= 96 tokens (v0.4.0 floor):
# lowering this floor to 32 pushed b8w16p48v (C=32) and b16w16p64v (C=64)
# onto `mapped_live_UnifiedPrefillMGKernel` for +513.2 us (+34%) and
# +655.1 us (+41%) across 38 calls in wide-decode profiling.
_ATTENTION_MLA_LIVE_GATING_MIN_TOKENS = 96


def _attention_benchmark_live_tokens(tokens: int) -> int:
    """Return a two-thirds partial-fill benchmark row count bounded to ``[1, tokens]``."""
    return min(int(tokens), max(1, (int(tokens) * 2) // 3))


def _attention_mla_benchmark_live_tokens(mla_tokens: int, *, mode: str) -> int:
    """Return the partial-fill benchmark row count for single-pass MLA live-row gating."""
    tokens = int(mla_tokens)
    if mode == "prefill":
        return _attention_benchmark_live_tokens(tokens)
    return min(tokens, max(1, (tokens * 43) // 100))


def _compressor_vg_live_gating_enabled(
    *, row_shard: bool, proj_tokens: int, compress_tokens: int, has_live_counts: bool
) -> bool:
    """Return True when compressor V/G projections gate inactive tail rows.

    BF16 compressor projections (``N=512`` or fused ``N=1024``, ``K=5120``) use
    32-row prefill tiles from ``64`` rows upward, exposing at least two M-tiles.
    """
    return bool(
        not row_shard
        and int(proj_tokens) == int(compress_tokens)
        and int(proj_tokens) >= _COMPRESSOR_VG_LIVE_GATING_MIN_TOKENS
        and has_live_counts
    )


def _attention_projection_live_gating_enabled(
    *,
    mode: str,
    sharded: bool,
    row_shard_attention: bool,
    prefix_tokens: int,
    mla_tokens: int,
    tokens: int,
    has_live_counts: bool,
) -> bool:
    """Return True when attention norm, projections, and output gate inactive tail rows.

    At ``64`` rows and above, ``PreparedMLANormQuant`` and MXFP8 row quantization
    gate per row, ``index_weight`` gates per row (TC-GEMV at ``64``) or in 32-row
    tiles (prefill router from ``65``), ``index_query`` uses preencoded inputs, and
    MXFP8 dense/WO projections expose 16- or 32-row tiles with at least two M-tiles.
    """
    cap = int(tokens)
    return bool(
        mode in ("verify", "prefill", "draft")
        and not sharded
        and not row_shard_attention
        and int(prefix_tokens) == cap
        and int(mla_tokens) == cap
        and cap >= _ATTENTION_PROJECTION_LIVE_GATING_MIN_TOKENS
        and has_live_counts
    )


def _attention_mla_live_gating_enabled(
    *,
    mode: str,
    mla_mode: str,
    sharded: bool,
    row_shard_attention: bool,
    mla_tokens: int,
    tokens: int,
    has_live_counts: bool,
) -> bool:
    """Return True when single-pass compressed MLA gates inactive tail rows.

    Single-pass compressed MLA and indexed-page mapping gate per token row and
    enable 16/32 head-block selection for V4.1 BF16 when live-row gating is declared.
    """
    cap = int(tokens)
    return bool(
        mode in ("verify", "prefill", "draft")
        and mla_mode in ("extend", "verify", "draft_extend")
        and not sharded
        and not row_shard_attention
        and int(mla_tokens) == cap
        and cap >= _ATTENTION_MLA_LIVE_GATING_MIN_TOKENS
        and has_live_counts
    )


class PreparedCompressor:
    def __init__(self, layer, weights, source, metadata, pool, slots, *, session, name,
                 deferred=False, examples=None, proj_tokens=None, compress_tokens=None,
                 row_shard=False, runtime=None, coordinator=None, workspace=None,
                 total_tokens=None):
        self.pool, self.layer = pool, layer
        self.weight = weights["norm"]
        self.deferred = deferred
        ratio = pool.config.text["compress_ratios"][layer]
        self.ratio = ratio
        resolved_total = source.shape[0] if total_tokens is None else int(total_tokens)
        rows = metadata.starts.numel()
        if row_shard:
            if proj_tokens is not None or compress_tokens is not None:
                raise ValueError("row-sharded compressor cannot combine with half-chunk projection capacities")
            c_tokens = metadata.positions.numel()
            p_tokens = source.shape[0]
        else:
            c_tokens = resolved_total if compress_tokens is None else compress_tokens
            p_tokens = c_tokens if proj_tokens is None else proj_tokens
            if not (0 < p_tokens <= source.shape[0] and p_tokens <= c_tokens <= resolved_total):
                raise ValueError("compressor projection and compression capacities must fit the source rows")
        self.total = c_tokens
        device = source.device
        def zeros(shape, dtype):
            return torch.zeros(shape, device=device, dtype=dtype)
        values_dtype = torch.float32 if ratio == 2 else torch.bfloat16
        self.vg_live_tokens_gating = _compressor_vg_live_gating_enabled(
            row_shard=row_shard,
            proj_tokens=p_tokens,
            compress_tokens=c_tokens,
            has_live_counts=getattr(metadata, "live_counts", None) is not None,
        )
        proj_live_kwargs = (
            {
                "live_tokens_gating": True,
                "benchmark_live_tokens": _attention_benchmark_live_tokens(p_tokens),
            }
            if self.vg_live_tokens_gating
            else {}
        )
        self.fused_vg = bool(
            ratio == 2
            and _supports_strided_vg()
            and isinstance(weights.get("values"), torch.Tensor)
            and isinstance(weights.get("gates"), torch.Tensor)
            and weights["values"].ndim == 2
            and weights["values"].shape[0] == 512
            and tuple(weights["values"].shape) == tuple(weights["gates"].shape)
            and weights["values"].dtype == weights["gates"].dtype
            and weights["values"].device == weights["gates"].device
        )
        self.vg = self.local_vg = self.vg_gather = self.project_vg = None
        self.gates_gather = None
        self.cr_gates_gather = None
        if self.fused_vg:
            vg_weight = _compressor_vg_weight(weights["values"], weights["gates"])
            self.vg = declaration_tensor(examples, "compressor.vg.r2",
                (c_tokens, 1024), values_dtype, device)
            self.values = self.vg[:, :512]
            self.gates = self.vg[:, 512:]
            self.local_vg = (
                declaration_tensor(examples, "compressor.local_vg.r2", (p_tokens, 1024), values_dtype, device)
                if row_shard else self.vg[:p_tokens]
            )
            self.local_values = self.local_vg[:, :512]
            self.local_gates = self.local_vg[:, 512:]
            self.vg_gather = (
                PreparedGatherShards(
                    self.local_vg.view(torch.bfloat16), self.vg.view(torch.bfloat16),
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{name}.vg_gather")
                if row_shard else None
            )
            self.values_gather = self.vg_gather
            self.project_vg = UnquantizedProjection(source[:p_tokens], vg_weight, self.local_vg,
                session=session, name=f"{name}.vg", **proj_live_kwargs).functional(session=session)
            self.project_values = self.project_vg
            self.project_gates = None
        else:
            self.values = declaration_tensor(examples, f"compressor.values.r{ratio}",
                (c_tokens, 512), values_dtype, device)
            self.local_values = (
                declaration_tensor(examples, f"compressor.local_values.r{ratio}", (p_tokens, 512), values_dtype, device)
                if row_shard else self.values[:p_tokens]
            )
            self.values_gather = (
                PreparedGatherShards(
                    self.local_values.view(torch.bfloat16), self.values.view(torch.bfloat16),
                    runtime=runtime, session=session, coordinator=coordinator, name=f"{name}.values_gather")
                if row_shard else None
            )
            self.project_values = UnquantizedProjection(source[:p_tokens], weights["values"], self.local_values,
                session=session, name=f"{name}.values", **proj_live_kwargs).functional(session=session)
        self.output = declaration_tensor(examples, "compressor.output", (c_tokens, 512), torch.bfloat16, device)
        self.emitted = declaration_tensor(examples, "compressor.emitted", (c_tokens,), torch.bool, device)
        self.slots = declaration_tensor(examples, "compressor.slots", (c_tokens,), torch.int64, device)
        if examples is None:
            self.slots.fill_(-1)
        self.state_ids = persistent_copy(torch.arange(rows, dtype=torch.int64, device=device))
        record_numeric_tensor(self.state_ids)
        self.arguments = dict(values=self.values, weight=weights["norm"], query_start_loc=metadata.query_start_loc,
            positions=metadata.starts, state_ids=self.state_ids, destination_slots=slots[:c_tokens],
            live_counts=metadata.live_counts, out=self.output, emitted=self.emitted, emitted_slots=self.slots)
        if ratio == 2:
            if not self.fused_vg:
                self.gates = declaration_tensor(examples, "compressor.gates",
                    self.values.shape, self.values.dtype, device)
                self.local_gates = (
                    declaration_tensor(examples, "compressor.local_gates", self.local_values.shape, values_dtype, device)
                    if row_shard else self.gates[:p_tokens]
                )
                self.gates_gather = (
                    PreparedGatherShards(
                        self.local_gates.view(torch.bfloat16), self.gates.view(torch.bfloat16),
                        runtime=runtime, session=session, coordinator=coordinator, name=f"{name}.gates_gather")
                    if row_shard else None
                )
                self.project_gates = UnquantizedProjection(source[:p_tokens], weights["gates"], self.local_gates,
                    session=session, name=f"{name}.gates", **proj_live_kwargs).functional(session=session)
                if (self.gates_gather is not None
                        and isinstance(workspace, ScratchArena) and workspace.overlap
                        and not self.gates_gather.single
                        and self.project_values.plan is not None):
                    self.cr_gates_gather = ConcurrentGatherShards(
                        self.gates_gather, workspace=workspace, session=session,
                        parallel_plans=(self.project_values.plan,))
            self.pending = {key: zeros((rows, 512) if key != "pending_position" else (rows,),
                torch.float32 if key != "pending_position" else torch.int64)
                for key in ("pending_values", "pending_gates", "pending_position")}
            self.arguments.update(gates=self.gates, **self.pending)
        self.plan = mla_compress.plan(mla_compress.Caps(device=device, max_tokens=c_tokens,
            max_requests=rows, max_states=rows, ratio=ratio))

        declaration = self.arguments
        fused_vg = self.fused_vg
        vg_decl = self.vg

        def prepare(state):
            if fused_vg:
                vg_zero = torch.zeros_like(vg_decl)
                arguments = {}
                for key, value in declaration.items():
                    if key in ("weight", "state_ids"):
                        arguments[key] = value
                    elif key == "values":
                        arguments[key] = vg_zero[:, :512]
                    elif key == "gates":
                        arguments[key] = vg_zero[:, 512:]
                    else:
                        arguments[key] = torch.zeros_like(value)
            else:
                arguments = {key: value if key in ("weight", "state_ids") else torch.zeros_like(value)
                             for key, value in declaration.items()}
            arguments["query_start_loc"].copy_(torch.arange(rows + 1, device=device) * c_tokens // rows)
            arguments["live_counts"].copy_(torch.tensor([c_tokens, rows], dtype=torch.int32, device=device))
            arguments["destination_slots"].copy_(torch.arange(c_tokens, device=device))
            if ratio == 2:
                arguments["pending_position"].fill_(-1)
            binding = state.bind(**arguments)
            return PreparedCall(run=lambda: state.run(binding))

        declare(session, (self.plan.request(name=name, prepare_call=prepare),))
    def functional(self, *, session):
        register_finalizer(session, self.release_examples)
        if self.values_gather is not None:
            self.values_gather.functional(session=session)
        if getattr(self, "cr_gates_gather", None) is not None:
            self.cr_gates_gather.functional(session=session)
        elif self.gates_gather is not None:
            self.gates_gather.functional(session=session)
        return self

    def release_examples(self):
        self.values = self.local_values = self.output = self.emitted = self.slots = self.arguments = None
        if self.ratio == 2:
            self.gates = self.local_gates = self.pending = None
        if getattr(self, "fused_vg", False):
            self.vg = self.local_vg = None

    def project_shard_vg(self, source_shard):
        if not getattr(self, "fused_vg", False):
            raise RuntimeError("project_shard_vg requires fused ratio-2 V+G projection")
        return self.project_vg(source_shard)

    def project_shard(self, source_shard):
        if getattr(self, "fused_vg", False):
            vg = self.project_vg(source_shard)
            return vg[:, :512].contiguous(), vg[:, 512:].contiguous()
        values = self.project_values(source_shard)
        gates = self.project_gates(source_shard) if self.ratio == 2 else None
        return values, gates

    def init_pending(self, metadata, device):
        if self.ratio != 2:
            return None
        rows = metadata.starts.numel()
        pending = {
            key: torch.empty(
                (rows, 512) if key != "pending_position" else (rows,),
                dtype=torch.float32 if key != "pending_position" else torch.int64,
                device=device,
            )
            for key in ("pending_values", "pending_gates", "pending_position")
        }
        gather_rows_three(
            tuple(self.pool.region(f"layer{self.layer}.{key}") for key in pending),
            metadata.state_rows,
            tuple(pending.values()),
        )
        return pending

    def compress_half(self, values_half, gates_half, metadata, slots_half, *, half_idx, pending=None):
        from b12x.attention.mla_compress import run_ratio1 as _run_ratio1, run_ratio2 as _run_ratio2

        m = metadata
        h = values_half.shape[0]
        qsl, counts, starts = _prepare_compress_half_meta(m, h, half_idx)
        output = torch.empty((h, 512), dtype=torch.bfloat16, device=values_half.device)
        emitted = torch.empty(h, dtype=torch.bool, device=values_half.device)
        emitted_slots = torch.empty((h,), dtype=torch.int64, device=values_half.device)
        if self.ratio == 2:
            if pending is None:
                raise ValueError("ratio 2 half-chunk compression requires pending carry tensors")
            _run_ratio2(self.plan.handle, values_half, gates_half, self.weight, qsl, starts,
                self.state_ids, slots_half, counts, *pending.values(), output, emitted, emitted_slots)
            if half_idx == 1 and not self.deferred:
                _save_ratio2_pending(
                    pending["pending_values"],
                    pending["pending_gates"],
                    pending["pending_position"],
                    m.lengths,
                    m.state_rows,
                    self.pool.region(f"layer{self.layer}.pending_values"),
                    self.pool.region(f"layer{self.layer}.pending_gates"),
                    self.pool.region(f"layer{self.layer}.pending_position"),
                    gate_carry_by_pos=True,
                )
        else:
            _run_ratio1(self.plan.handle, values_half, self.weight, qsl, starts,
                self.state_ids, slots_half, counts, output, emitted, emitted_slots)
        return output, emitted_slots

    def __call__(self, source, metadata, slots):
        from b12x.attention.mla_compress import run_ratio1 as _run_ratio1, run_ratio2 as _run_ratio2

        m = metadata
        total = self.total if self.values_gather is not None else source.shape[0]
        output = torch.empty((total, 512), dtype=torch.bfloat16, device=source.device)
        emitted = torch.empty(total, dtype=torch.bool, device=source.device)
        emitted_slots = torch.empty((total,), dtype=torch.int64, device=source.device)
        state_ids = self.state_ids
        gates = None
        proj_live = (
            {"live_tokens": m.live_counts[:1]}
            if (getattr(self, "vg_live_tokens_gating", False) and getattr(m, "live_counts", None) is not None)
            else {}
        )
        if self.ratio == 2:
            pending = {key: torch.empty((m.starts.numel(), 512) if key != "pending_position" else (m.starts.numel(),),
                dtype=torch.float32 if key != "pending_position" else torch.int64, device=source.device)
                for key in ("pending_values", "pending_gates", "pending_position")}
            gather_rows_three(tuple(self.pool.region(f"layer{self.layer}.{key}") for key in pending),
                              m.state_rows, tuple(pending.values()))
            if getattr(self, "fused_vg", False):
                vg = self.project_vg(source, **proj_live)
                if getattr(self, "vg_gather", None) is not None:
                    vg = self.vg_gather(vg.view(torch.bfloat16)).view(torch.float32)
                values, gates = vg[:, :512], vg[:, 512:]
            else:
                gates = self.project_gates(source, **proj_live) if proj_live else self.project_gates(source)
                if getattr(self, "cr_gates_gather", None) is not None:
                    p_gates = self.cr_gates_gather.start(gates.view(torch.bfloat16), anchors=(source,))
                    values = self.project_values(source, **proj_live) if proj_live else self.project_values(source)
                    gates = self.cr_gates_gather.finish(p_gates, values).view(torch.float32)
                else:
                    if self.gates_gather is not None:
                        gates = self.gates_gather(gates.view(torch.bfloat16)).view(torch.float32)
                    values = self.project_values(source, **proj_live) if proj_live else self.project_values(source)
                if self.values_gather is not None:
                    values = self.values_gather(values.view(torch.bfloat16)).view(torch.float32)
            _run_ratio2(self.plan.handle, values, gates, self.weight, m.query_start_loc, m.starts,
                state_ids, slots, m.live_counts, *pending.values(), output, emitted, emitted_slots)
            if not self.deferred:
                _save_ratio2_pending(
                    pending["pending_values"],
                    pending["pending_gates"],
                    pending["pending_position"],
                    m.lengths,
                    m.state_rows,
                    self.pool.region(f"layer{self.layer}.pending_values"),
                    self.pool.region(f"layer{self.layer}.pending_gates"),
                    self.pool.region(f"layer{self.layer}.pending_position"),
                    gate_carry_by_pos=False,
                )
        else:
            values = self.project_values(source, **proj_live) if proj_live else self.project_values(source)
            if self.values_gather is not None:
                values = self.values_gather(values.view(torch.bfloat16))
            _run_ratio1(self.plan.handle, values, self.weight, m.query_start_loc, m.starts,
                       state_ids, slots, m.live_counts, output, emitted, emitted_slots)
        return output, emitted_slots, (values, gates)

    def commit(self, counts, records, metadata):
        if self.ratio != 2:
            return
        m = metadata
        values, gates = records
        dest_values = self.pool.region(f"layer{self.layer}.pending_values")
        dest_gates = self.pool.region(f"layer{self.layer}.pending_gates")
        dest_position = self.pool.region(f"layer{self.layer}.pending_position")
        if dest_values.is_cuda:
            rows = m.starts.numel()
            if rows == 0:
                return
            use_pdl = _supports_pdl(dest_values.device)
            kernel = _commit_ratio2_pending_pdl if use_pdl else _commit_ratio2_pending
            launch_kwargs = {"num_warps": 4, "launch_pdl": True} if use_pdl else {"num_warps": 4}
            torch.library.wrap_triton(kernel)[(rows,)](
                values, gates, m.query_start_loc, m.starts, m.state_rows, counts,
                dest_values, dest_gates, dest_position,
                values.stride(0), gates.stride(0),
                dest_values.stride(0), dest_gates.stride(0), dest_position.stride(0),
                values.shape[0] - 1, values.shape[1], triton.next_power_of_2(values.shape[1]),
                **launch_kwargs,
            )
            return
        last = (m.query_start_loc[:-1] + counts - 1).long().clamp(0, values.shape[0] - 1)
        position = m.starts + counts - 1
        pending = (counts > 0) & (position % 2 == 0)
        for source, destination in ((values, dest_values), (gates, dest_gates)):
            save_hidden(source[last], destination, m.state_rows, pending)
        tags = torch.where(position % 2 == 0, position, -1).view(-1, 1)
        save_hidden(tags, dest_position, m.state_rows, counts > 0)


class PreparedGlobalKV:
    """Project and store every source row before decoder queries are packed."""

    def __init__(self, layer, weights, source, scratch, metadata, pool, rotary, *,
                 session, name, indices, deferred=False, examples=None,
                 proj_tokens=None, compress_tokens=None,
                 row_shard=False, runtime=None, coordinator=None, workspace=None,
                 total_tokens=None):
        self.rotary = rotary
        self.ratio = pool.config.text["compress_ratios"][layer]
        total = (
            metadata.positions.numel()
            if row_shard
            else (source.shape[0] if total_tokens is None else int(total_tokens))
        )
        if indices.metadata is not metadata or indices.position.shape != (total,):
            raise ValueError("global KV indices must describe every source row")
        c_tokens = total if compress_tokens is None else compress_tokens
        slots = indices.compressed(self.ratio).slots
        self.angles = indices.rotary_angles(rotary, compressed=True, ratio=self.ratio)
        self.compressor = PreparedCompressor(layer, weights["compressor"], source, metadata,
            pool, slots, session=session, name=f"{name}.compress", deferred=deferred,
            examples=examples, proj_tokens=proj_tokens, compress_tokens=compress_tokens,
            row_shard=row_shard, runtime=runtime, coordinator=coordinator, workspace=workspace,
            total_tokens=total_tokens)
        index_keys_buf = (
            scratch.index_keys[:c_tokens]
            if scratch.index_keys.shape[0] >= c_tokens
            else declaration_tensor(examples, "row_shard.index_keys", (c_tokens, 128), torch.bfloat16, source.device)
        )
        norm_keys_buf = (
            scratch.normalized_keys[:c_tokens]
            if scratch.normalized_keys.shape[0] >= c_tokens
            else declaration_tensor(
                examples, "row_shard.normalized_keys", (c_tokens, 128), torch.bfloat16, source.device
            )
        )
        self.index_key = UnquantizedProjection(self.compressor.output, weights["index_k"],
            index_keys_buf, session=session, name=f"{name}.index_key").functional(session=session)
        self.eps = pool.config.text["rms_norm_eps"]
        self.index_norm_weight = weights["index_norm"]
        record_numeric_tensor(self.index_norm_weight)
        self.index_norm = (None if self.angles.split else PreparedRMSNorm(
            index_keys_buf, weights["index_norm"], norm_keys_buf,
            eps=self.eps, session=session, name=name + ".index_norm").functional())
        self.writer = PreparedCompressedCacheWriter(self.compressor.output,
            pool.pages[f"layer{layer}.latent_page"], self.compressor.slots,
            page_size=PAGE_TOKENS // self.ratio, kind="indexed", session=session,
            name=f"{name}.compressed_write").functional(session=session)
        self.compressor.functional(session=session)

    def plans(self):
        result = [self.compressor.project_values.plan, self.compressor.plan,
                  self.index_key.plan, self.writer.plan]
        if self.index_norm is not None:
            result.append(self.index_norm.plan)
        if getattr(self.compressor, "project_gates", None) is not None:
            result.append(self.compressor.project_gates.plan)
        return tuple(p for p in result if p is not None)

    def run_half(self, values_half, gates_half, indexer, metadata, geometry, *,
                 half_idx, pending=None, angles=None):
        h = values_half.shape[0]
        sl = slice(0, h) if half_idx == 0 else slice(h, 2 * h)
        latent, slots = self.compressor.compress_half(
            values_half, gates_half, metadata, geometry.slots[sl],
            half_idx=half_idx, pending=pending)
        keys_raw = self.index_key(latent)
        half_angles = None if angles is None else angles[sl]
        if half_angles is not None and self.angles.split:
            keys = _index_norm_and_rotate(keys_raw, self.index_norm_weight, latent, half_angles, self.eps, slots=slots)
            indexer.write_keys(keys, slots)
        elif half_angles is not None:
            keys = self.index_norm(keys_raw)
            self.angles.apply(keys, half_angles)
            indexer.write_keys(keys, slots)
            self.angles.apply(latent, half_angles)
        else:
            keys = torch.empty_like(keys_raw) if self.index_norm is None else self.index_norm(keys_raw)
            if self.index_norm is None:
                normalize(keys_raw, self.index_norm_weight, keys, self.eps)
            self.rotary.apply(keys, geometry.position[sl], compressed=True)
            indexer.write_keys(keys, slots)
            self.rotary.apply(latent, geometry.position[sl], compressed=True)
        self.writer(latent, slots)
        return latent

    def __call__(self, source, indexer, metadata, geometry, angles=None):
        latent, slots, records = self.compressor(source, metadata, geometry.slots)
        keys_raw = self.index_key(latent)
        if angles is not None and self.angles.split:
            keys = _index_norm_and_rotate(keys_raw, self.index_norm_weight, latent, angles, self.eps, slots=slots)
            indexer.write_keys(keys, slots)
        elif angles is not None:
            keys = self.index_norm(keys_raw)
            self.angles.apply(keys, angles)
            indexer.write_keys(keys, slots)
            self.angles.apply(latent, angles)
        else:
            keys = torch.empty_like(keys_raw) if self.index_norm is None else self.index_norm(keys_raw)
            if self.index_norm is None:
                normalize(keys_raw, self.index_norm_weight, keys, self.eps)
            self.rotary.apply(keys, geometry.position, compressed=True)
            indexer.write_keys(keys, slots)
            self.rotary.apply(latent, geometry.position, compressed=True)
        self.writer(latent, slots)
        return records


@triton.jit
def _commit_window_impl(
    Staged, Window, State, Starts, Lengths,
    STRIDE: tl.constexpr, STAGED_STRIDE: tl.constexpr, BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    item = tl.program_id(0).to(tl.int64)
    request = tl.program_id(1).to(tl.int64)
    length = tl.load(Lengths + request).to(tl.int64)
    token = tl.maximum(0, length - 128) + item
    if token >= length:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    row = tl.load(State + request).to(tl.int64)
    if row <= 0:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    start = tl.load(Starts + request).to(tl.int64)
    offset = tl.arange(0, BLOCK)
    valid = offset < 528
    value = tl.load(
        Staged + request * STAGED_STRIDE + (128 + token) * 528 + offset,
        mask=valid,
        other=0,
        eviction_policy="evict_first",
    )
    tl.store(Window + row * STRIDE + ((start + token) & 127) * 528 + offset, value, mask=valid)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _commit_window(Staged, Window, State, Starts, Lengths, STRIDE: tl.constexpr,
                   STAGED_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    _commit_window_impl(
        Staged, Window, State, Starts, Lengths,
        STRIDE=STRIDE, STAGED_STRIDE=STAGED_STRIDE, BLOCK=BLOCK, USE_PDL=False,
    )


@triton.jit
def _commit_window_pdl(Staged, Window, State, Starts, Lengths, STRIDE: tl.constexpr,
                       STAGED_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    _commit_window_impl(
        Staged, Window, State, Starts, Lengths,
        STRIDE=STRIDE, STAGED_STRIDE=STAGED_STRIDE, BLOCK=BLOCK, USE_PDL=True,
    )


@triton.jit
def _commit_window_i64_impl(
    Staged, Window, State, Starts, Lengths,
    STRIDE_I64: tl.constexpr, STAGED_STRIDE_I64: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Vectorized int64 SWA window commit (66 x 8B = 528B via LDG.E.EF.128 / STG.E.128)."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    item = tl.program_id(0).to(tl.int64)
    request = tl.program_id(1).to(tl.int64)
    length = tl.load(Lengths + request).to(tl.int64)
    token = tl.maximum(0, length - 128) + item
    if token >= length:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    row = tl.load(State + request).to(tl.int64)
    if row <= 0:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    start = tl.load(Starts + request).to(tl.int64)
    offset = tl.arange(0, 128)
    valid = offset < 66
    value = tl.load(
        Staged + request * STAGED_STRIDE_I64 + (128 + token) * 66 + offset,
        mask=valid,
        other=0,
        eviction_policy="evict_first",
    )
    tl.store(Window + row * STRIDE_I64 + ((start + token) & 127) * 66 + offset, value, mask=valid)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _commit_window_i64(Staged, Window, State, Starts, Lengths,
                       STRIDE_I64: tl.constexpr, STAGED_STRIDE_I64: tl.constexpr):
    _commit_window_i64_impl(
        Staged, Window, State, Starts, Lengths,
        STRIDE_I64=STRIDE_I64, STAGED_STRIDE_I64=STAGED_STRIDE_I64, USE_PDL=False,
    )


@triton.jit
def _commit_window_i64_pdl(Staged, Window, State, Starts, Lengths,
                           STRIDE_I64: tl.constexpr, STAGED_STRIDE_I64: tl.constexpr):
    _commit_window_i64_impl(
        Staged, Window, State, Starts, Lengths,
        STRIDE_I64=STRIDE_I64, STAGED_STRIDE_I64=STAGED_STRIDE_I64, USE_PDL=True,
    )


class PreparedBF16GroupedOutputProjection:
    """BF16 grouped low-rank attention output projection with inverse RoPE."""

    def __init__(self, source, weights, output, *, session, name, angles=None):
        self.groups = int(weights["groups"])
        self.angles = angles
        tokens, _, head_dim = source.shape
        group_width = source.shape[1] * head_dim // self.groups
        rank = weights["wo_a"].shape[0] // self.groups
        wo_a_g = weights["wo_a"].view(self.groups, rank, group_width).transpose(1, 2).contiguous()
        self.mid_shape = (self.groups, tokens, rank)
        # These two tensors are construction-time layout templates: ``functional()``
        # records their shapes/strides and clears the outputs, so runtime calls allocate
        # fresh tensors. They have identical contiguous BF16 storage, so share one
        # buffer; likewise validate ``wo_a`` against a zero-copy grouped view of source.
        template = torch.zeros((self.groups * tokens * rank,), dtype=torch.bfloat16, device=source.device)
        mid = template.view(self.groups, tokens, rank)
        flat = template.view(tokens, self.groups * rank)
        grouped_source = (
            source.view(tokens, self.groups, group_width).transpose(0, 1)
            if source.is_contiguous()
            else torch.zeros(
                (self.groups, tokens, group_width), dtype=torch.bfloat16, device=source.device
            )
        )
        self.wo_a = BatchedUnquantizedProjection(
            grouped_source, wo_a_g, mid, major="n", session=session, name=name + ".wo_a",
        )
        self.wo_b = UnquantizedProjection(flat, weights["wo_b"], output, session=session, name=name + ".wo_b")
        self.plan = self.wo_b.plan

    def functional(self, *, session):
        self.wo_a.functional(session=session)
        self.wo_b.functional(session=session)
        return self

    def __call__(self, source, *, positions=None, cos_sin_cache=None):
        del positions
        x = source.clone() if self.angles is not None else source
        if self.angles is not None:
            self.angles.apply(x, cos_sin_cache, inverse=True)
        tokens = x.shape[0]
        grouped = x.reshape(tokens, self.groups, -1).transpose(0, 1).contiguous()
        mid = self.wo_a(grouped).transpose(0, 1).contiguous().reshape(tokens, -1)
        return self.wo_b(mid)


def _should_use_multiquery_indexer(
    *,
    mode: str,
    allowed_modes: tuple[str, ...],
    capability_check,
    row_shard_attention: bool,
    layer: int,
    candidate_source: int,
    idx_tokens: int,
    num_requests: int,
    width_cap: int,
    page_table_stride0: int = 1,
) -> bool:
    max_query_rows = indexer_query_rows_for_layer(layer, candidate_source)
    return (
        mode in allowed_modes
        and not row_shard_attention
        and capability_check()
        and layer <= candidate_source
        and 16 <= idx_tokens <= max_query_rows
        and 2 <= num_requests < idx_tokens
        and page_table_stride0 != 0
        and width_cap > 512
        and (layer < candidate_source or (width_cap + 7) // 8 <= 32768)
    )


def _should_use_request_page_table(
    *,
    mode: str,
    row_shard_attention: bool,
    layer: int,
    candidate_source: int,
    idx_tokens: int,
    num_requests: int,
    width_cap: int,
    page_table_stride0: int = 1,
) -> bool:
    """Return True when verify/draft indexing should pass [B, blocks] pages with request_ids."""
    return _should_use_multiquery_indexer(
        mode=mode,
        allowed_modes=("verify", "draft"),
        capability_check=supports_mxfp4_request_ids,
        row_shard_attention=row_shard_attention,
        layer=layer,
        candidate_source=candidate_source,
        idx_tokens=idx_tokens,
        num_requests=num_requests,
        width_cap=width_cap,
        page_table_stride0=page_table_stride0,
    )


def _should_use_query_start_loc(
    *,
    mode: str,
    row_shard_attention: bool,
    layer: int,
    candidate_source: int,
    idx_tokens: int,
    num_requests: int,
    width_cap: int,
    page_table_stride0: int = 1,
) -> bool:
    """Return True when packed multi-request prefill indexing should use CSR query_start_loc."""
    return _should_use_multiquery_indexer(
        mode=mode,
        allowed_modes=("prefill",),
        capability_check=supports_mxfp4_query_start_loc,
        row_shard_attention=row_shard_attention,
        layer=layer,
        candidate_source=candidate_source,
        idx_tokens=idx_tokens,
        num_requests=num_requests,
        width_cap=width_cap,
        page_table_stride0=page_table_stride0,
    )


_EXTEND_HEAD_TOKEN_THRESHOLD = 1536


def _is_wide_extend_stage(*, mode: str, mla_tokens: int, heads: int) -> bool:
    """Return True when decode, verify, or draft has enough occupancy for single-pass extend.

    Prefill always runs ``extend``. Wide-head configurations (``heads >= 32``,
    e.g., DP-Attention 64H or TP2 32H) qualify for ``decode``, ``verify``, and
    ``draft`` once ``mla_tokens > 32`` and ``mla_tokens * heads >= 1536``
    (``mla_tokens >= 33`` at 64H, ``>= 48`` at 32H). Narrower head partitions
    (``heads < 32``, e.g., TP3 24H, TP4 16H, or TP8 8H) keep ``decode`` on
    split-KV and qualify ``verify`` and ``draft`` once ``mla_tokens >= 128``
    and ``mla_tokens * heads >= 1536`` (``>= 128`` at 24H/16H, ``>= 192`` at 8H).
    """
    tokens = int(mla_tokens)
    local_heads = int(heads)
    if tokens <= 32 or tokens * local_heads < _EXTEND_HEAD_TOKEN_THRESHOLD:
        return False
    if mode in ("verify", "draft"):
        return local_heads >= 32 or tokens >= 128
    if mode == "decode":
        return local_heads >= 32
    return False


def _select_page_table_rows(page_table: torch.Tensor, row_indices: torch.Tensor) -> torch.Tensor:
    """Slice rows without materializing a copy when page_table broadcasts a single request (stride(0) == 0)."""
    if page_table.stride(0) == 0:
        return page_table[:row_indices.numel()]
    return torch.index_select(page_table, 0, row_indices)


def _supports_fused_mxfp8_wo(*, mode: str, mla_tokens: int, heads: int, output_weight, angles, device,
                             dfly_indexed: bool = False) -> bool:
    """Return True when SM120/SM121 single-pass extend can fuse inv-RoPE MXFP8 WO into MLA."""
    return (
        not dfly_indexed
        and (mode == "prefill" or _is_wide_extend_stage(mode=mode, mla_tokens=mla_tokens, heads=heads))
        and mla_tokens > 32
        and heads % 8 == 0
        and angles is not None
        and angles.split
        and isinstance(output_weight, wo_projection.Weights)
        and output_weight.group_width % 512 == 0
        and output_weight.groups * (output_weight.group_width // 512) == heads
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))
        and supports_fused_mxfp8_wo()
    )


def _resolve_mla_indexed_indices(scratch_selected, mla_tokens, *, dfly_indexed, examples, device):
    """Return a valid ``(mla_tokens, width)`` int32 template for PreparedCompressedMLA.

    ``DraftScratch`` skips indexer declarations (0-row placeholder), so DFly2
    draft layers—which consume target-layer selected indices via ``layer_sel``
    at runtime—must source a nonzero declaration template during preparation
    without re-allocating persistent draft scratch.
    """
    indexed_indices = scratch_selected[:mla_tokens]
    if dfly_indexed and indexed_indices.shape[0] < mla_tokens:
        width = scratch_selected.shape[1] if len(scratch_selected.shape) > 1 else 512
        if examples is not None:
            indexed_indices = declaration_tensor(
                examples,
                "attn.selected",
                (mla_tokens, width),
                scratch_selected.dtype,
                device,
            )
            indexed_indices.fill_(-1)
        else:
            indexed_indices = torch.full(
                (mla_tokens, width),
                -1,
                dtype=scratch_selected.dtype,
                device=device,
            )
    return indexed_indices


class PreparedAttention:
    q_b_fused_rope = False
    q_b_dense_rope = False
    index_query_fused_rope = False
    index_query_dense_rope = False
    use_request_page_table = False
    use_query_start_loc = False
    fused_mxfp8_wo = False
    dcp_decode = None

    def __init__(self, layer, weights, source, scratch, metadata, pool, rotary, *, mode,
                 world, session, name, workspace, replay_start=None, window_staging=None,
                 mla_compute_mode="auto", window_metadata=None, examples=None, pipelined_mode=None,
                 qkv_encoded=None, shard_tokens=None, replicated_weights=None, dfly_target_layer=None,
                 shard_rows=None, window_target=None, runtime=None, coordinator=None,
                 total_tokens=None, dcp_decode: DcpDecodeContext | None = None):
        self.layer, self.weights, self.scratch, self.metadata = layer, weights, scratch, metadata
        self.pool, self.rotary, self.mode = pool, rotary, mode
        self.replay_start = replay_start
        self.dfly_target_layer = dfly_target_layer
        if dfly_target_layer is not None and mode != "draft":
            raise ValueError("dfly_target_layer is only valid in draft attention mode")
        if pipelined_mode not in (None, "full", "mla_wo"):
            raise ValueError(f"unsupported pipelined attention mode: {pipelined_mode!r}")
        if qkv_encoded is not None and (
            (mode == "prefill" and pipelined_mode != "full")
            or (mode != "prefill" and pipelined_mode is not None)
        ):
            raise ValueError("preencoded qkv_a requires full pipelined attention")
        if pipelined_mode == "full" and ("compressor" in weights or "index_q" in weights):
            raise ValueError("full pipelined attention requires a non-source, non-indexer layer")
        if pipelined_mode == "mla_wo" and "compressor" not in weights and "index_q" not in weights:
            raise ValueError("mla_wo pipelined attention requires a source or indexer layer")
        sharded = shard_rows is not None
        if sharded and pipelined_mode is not None:
            raise ValueError("row-sharded attention cannot be combined with half-chunk pipelined attention")
        if sharded and shard_tokens is not None:
            raise ValueError("row-sharded attention cannot combine DMA shard_tokens and RoCE shard_rows")
        if not sharded and (shard_tokens is None) != (replicated_weights is None):
            raise ValueError("row-sharded attention requires both shard_tokens and replicated_weights")
        self.row_shard_attention = shard_tokens is not None
        if dcp_decode is not None:
            if not isinstance(dcp_decode, DcpDecodeContext):
                raise TypeError("dcp_decode must be a DcpDecodeContext")
            if mode not in ("decode", "verify"):
                raise ValueError(f"DCP sharded-KV decode requires mode in ('decode', 'verify'), got {mode!r}")
            if self.row_shard_attention or sharded or pipelined_mode is not None or dfly_target_layer is not None:
                raise ValueError("DCP sharded-KV decode cannot be combined with row-sharded, pipelined, or DFly2 attention")
        if self.row_shard_attention:
            if mode != "prefill" or pipelined_mode not in ("full", "mla_wo"):
                raise ValueError("row-sharded attention requires prefill mode with pipelined attention")
            if qkv_encoded is not None:
                raise ValueError("row-sharded attention owns shard-local qkv_a quantization and rejects preencoded qkv_a")
            if "index_q" in weights and layer >= pool.config.text["candidate_source_layer_id"]:
                raise ValueError("row-sharded attention indexer requires an encoder layer before candidate selection")
        self.pipelined_mode = pipelined_mode
        config = pool.config
        draft = mode == "draft"
        self.ratio = 0 if draft else config.text["compress_ratios"][layer]
        self.dcp_decode = dcp_decode if (dcp_decode is not None and self.ratio > 0) else None
        self._dcp_rank_index = None if self.dcp_decode is None else self.dcp_decode.rank_index
        self._dcp_total_heads = 0 if self.dcp_decode is None else int(self.dcp_decode.total_heads)
        self._dcp_head_dim = 0 if self.dcp_decode is None else int(self.dcp_decode.head_dim)
        self.source = (config.source(dfly_target_layer) if dfly_target_layer is not None
                       else (None if draft else config.source(layer)))
        self.dfly_indexed = dfly_target_layer is not None
        self.use_compressed_rope = bool(self.ratio) or self.dfly_indexed
        self.eps = config.text["rms_norm_eps"]
        if total_tokens is not None and not self.row_shard_attention:
            raise ValueError("explicit total_tokens override requires row-sharded attention")
        tokens = source.shape[0] if total_tokens is None else int(total_tokens)
        device = source.device
        total = metadata.positions.numel() if sharded else tokens
        self.shard_rows = shard_rows
        self.total = total
        if pipelined_mode is not None and (tokens < 2 or tokens % 2 != 0):
            raise ValueError("pipelined attention requires an even token capacity >= 2")
        self.half_tokens = tokens // 2
        if self.row_shard_attention:
            if type(shard_tokens) is not int or shard_tokens <= 0 or self.half_tokens % shard_tokens != 0:
                raise ValueError("row-sharded attention shard_tokens must be a positive divisor of half_tokens")
            if (not isinstance(replicated_weights, Mapping)
                    or any(replicated_weights.get(k) is None for k in ("q_b_full", "output_full", "sink_full"))):
                raise ValueError("row-sharded attention requires q_b_full, output_full, and sink_full weights")
            num_heads = config.text.get("num_attention_heads", 64)
            head_dim = config.text.get("head_dim", 512)
            o_groups = config.text.get("o_groups", 8)
            q_b_weight = replicated_weights["q_b_full"]
            output_weight = replicated_weights["output_full"]
            sink_weight = replicated_weights["sink_full"]
            q_b_out = getattr(q_b_weight, "out_features", None)
            out_groups = getattr(output_weight, "groups", None)
            if ((q_b_out is not None and q_b_out != num_heads * head_dim)
                    or (out_groups is not None and out_groups != o_groups)
                    or not isinstance(sink_weight, torch.Tensor)
                    or sink_weight.shape != (num_heads,)
                    or sink_weight.dtype != torch.float32
                    or sink_weight.device != device):
                raise ValueError("row-sharded attention replicated weights must span all heads and output groups")
            self.shard_tokens = shard_tokens
            prefix_tokens = shard_tokens
            mla_tokens = shard_tokens
            window_tokens = self.half_tokens
        else:
            self.shard_tokens = 0
            prefix_tokens = self.half_tokens if pipelined_mode == "full" else tokens
            mla_tokens = self.half_tokens if pipelined_mode in ("full", "mla_wo") else tokens
            window_tokens = prefix_tokens
        rows = metadata.starts.numel()
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)
        self.window_page_size = 128 if mode == "decode" else 128 + metadata.max_query_tokens
        self.window = (pool.window(dfly_target_layer, draft=False) if dfly_target_layer is not None
                       else pool.window(layer, draft=draft))
        if window_staging is not None:
            if (mode != "verify" or window_staging.shape != (rows, self.window_page_size * 528)
                    or window_staging.dtype != torch.uint8 or window_staging.device != device
                    or not window_staging.is_contiguous()):
                raise ValueError("verification window staging must match the contiguous cache geometry")
            self.window_cache = window_staging
        else:
            self.window_cache = self.window if mode == "decode" else declaration_tensor(
                examples, "attention.window_cache", (rows, self.window_page_size * 528), torch.uint8, device)
        self._refresh_commit_window_alignment()
        window_width = self.window_page_size if draft else 128
        self.owns_window_metadata = window_metadata is None
        if window_metadata is None:
            window_metadata = AttentionIndices(metadata, mode=mode, tokens=total,
                page_size=self.window_page_size, width=window_width, replay_start=replay_start,
                ratios=(self.ratio,) if self.ratio else (),
                dcp_world_size=dcp_decode.world_size if dcp_decode is not None else 1,
                dcp_rank_index=dcp_decode.rank_index if dcp_decode is not None else None)
        elif (window_metadata.metadata is not metadata or window_metadata.mode != mode
                or window_metadata.window_page_size != self.window_page_size
                or window_metadata.window_indices.shape != (total, window_width)
                or window_metadata.replay_start is not replay_start or window_metadata.visible is not None
                or not isinstance(window_metadata, AttentionIndices)
                or window_metadata.dcp_world_size != (dcp_decode.world_size if dcp_decode is not None else 1)):
            raise ValueError("shared window indices must match the attention metadata and cache geometry")
        self.window_metadata = window_metadata
        self.window_slots = window_metadata.window_slots
        self.window_indices = window_metadata.window_indices[:tokens] if sharded else window_metadata.window_indices
        self.window_lengths = window_metadata.window_lengths[:tokens] if sharded else window_metadata.window_lengths
        self.token_offsets = window_metadata.token_offsets[:tokens] if sharded else window_metadata.token_offsets
        self.angles = window_metadata.rotary_angles(rotary, compressed=self.use_compressed_rope, ratio=0)
        self.index_angles = (window_metadata.rotary_angles(rotary, compressed=True, ratio=0)
                             if "index_q" in weights else None)
        geometry = window_metadata.compressed(self.ratio) if self.ratio else None
        self.lengths = (zeros(tokens, torch.int32) if geometry is None
                        else (geometry.lengths[:tokens] if sharded else geometry.lengths))
        self.active_width = zeros(1, torch.int32) if geometry is None else geometry.active_width
        self.index_lengths = (zeros(tokens, torch.int32) if geometry is None
                              else (geometry.index_lengths[:tokens] if sharded else geometry.index_lengths))
        self.page_table = metadata.token_page_table[:tokens] if sharded else metadata.token_page_table
        self.projections = {}
        if self.row_shard_attention:
            query_buf = (
                scratch.query[:prefix_tokens]
                if (scratch.query.shape[0] >= prefix_tokens
                    and tuple(scratch.query.shape[1:]) == (num_heads, head_dim)
                    and scratch.query.dtype == torch.bfloat16
                    and scratch.query.device == device
                    and scratch.query.is_contiguous())
                else declaration_tensor(
                    examples, "row_shard.attn_query", (prefix_tokens, num_heads, head_dim), torch.bfloat16, device)
            )
            attended_buf = None
        elif sharded:
            rep = replicated_weights if replicated_weights is not None else weights
            if (not isinstance(rep, Mapping)
                    or any(rep.get(k) is None for k in ("q_b_full", "output_full", "sink_full"))):
                raise ValueError("row-sharded attention requires replicated attention weights")
            q_b_weight = rep["q_b_full"]
            output_weight = rep["output_full"]
            sink_weight = rep["sink_full"]
            query_buf = scratch.query[:prefix_tokens]
            attended_buf = scratch.attended[:mla_tokens]
        else:
            q_b_weight = weights["q_b"]
            output_weight = weights["output"]
            sink_weight = weights["sink"]
            query_buf = scratch.query[:prefix_tokens]
            attended_buf = scratch.attended[:mla_tokens]
        local_heads = int(query_buf.shape[1])
        self.fused_mxfp8_wo = (
            False
            if self.dcp_decode is not None
            else _supports_fused_mxfp8_wo(
                mode=mode, mla_tokens=mla_tokens, heads=local_heads,
                output_weight=output_weight, angles=self.angles, device=device,
                dfly_indexed=self.dfly_indexed,
            )
        )
        # Switch decode/verify to single-pass extend only when fused MXFP8 WO activates
        # so unfused builds (pre-flashinfer#324, SM103, or mla_tokens <= 32) stay on split-KV decode.
        mla_mode = "extend" if (mode == "prefill" or self.fused_mxfp8_wo) else "decode"
        self.mla_mode = mla_mode
        self.dcp_q_gather = None
        self.dcp_lse_combine = None
        self.dcp_topk_merge = None
        if self.dcp_decode is not None:
            if mla_tokens != prefix_tokens or mla_tokens > self.dcp_decode.max_tokens:
                raise ValueError(
                    f"DCP sharded-KV decode token count ({mla_tokens}) exceeds channel capacity "
                    f"({self.dcp_decode.max_tokens})"
                )
            if local_heads != self.dcp_decode.heads_per_rank:
                raise ValueError(
                    f"DCP sharded-KV decode requires local_heads={self.dcp_decode.heads_per_rank}, got {local_heads}"
                )
            dcp_query_full = declaration_tensor(
                examples,
                "dcp_decode.query_full",
                (mla_tokens, self.dcp_decode.total_heads, self.dcp_decode.head_dim),
                torch.bfloat16,
                device,
            )
            dcp_attended_full = declaration_tensor(
                examples,
                "dcp_decode.attended_full",
                (mla_tokens, self.dcp_decode.total_heads, self.dcp_decode.head_dim),
                torch.bfloat16,
                device,
            )
            dcp_lse_full = declaration_tensor(
                examples,
                "dcp_decode.lse_full",
                (mla_tokens, self.dcp_decode.total_heads),
                torch.float32,
                device,
            )
            self.dcp_q_gather = PreparedAllGather(
                query_buf[:mla_tokens].view(mla_tokens, -1),
                dcp_query_full.view(mla_tokens, -1),
                runtime=self.dcp_decode.head_exchange,
                session=session,
                coordinator=self.dcp_decode.coordinator,
                name=f"{name}.dcp_q_gather",
            )
            self.dcp_lse_combine = PreparedLseReduceScatter(
                dcp_attended_full,
                dcp_lse_full,
                attended_buf,
                runtime=self.dcp_decode.head_exchange,
                session=session,
                coordinator=self.dcp_decode.coordinator,
                name=f"{name}.dcp_lse_combine",
            )
        else:
            dcp_query_full = dcp_attended_full = dcp_lse_full = None
        attended_mxfp8_bases = None
        if self.fused_mxfp8_wo:
            val_shape, sr_shape, sm_shape = wo_projection.input_storage_shapes(
                mla_tokens, output_weight.groups, output_weight.group_width)
            prefix = "attn.attended_mxfp8"
            def alloc_mxfp8(suffix, shape, dtype):
                if examples is not None:
                    return declaration_tensor(examples, prefix + suffix, shape, dtype, device)
                return torch.zeros(shape, dtype=dtype, device=device)
            attended_mxfp8_bases = (
                alloc_mxfp8(".values", val_shape, torch.float8_e4m3fn),
                alloc_mxfp8(".scale_rows", sr_shape, torch.uint8),
                alloc_mxfp8(".scale_mma", sm_shape, torch.uint8),
            )
        elif self.row_shard_attention:
            attended_buf = (
                scratch.attended[:mla_tokens]
                if (scratch.attended.shape[0] >= mla_tokens
                    and tuple(scratch.attended.shape[1:]) == (num_heads, head_dim)
                    and scratch.attended.dtype == torch.bfloat16
                    and scratch.attended.device == device
                    and scratch.attended.is_contiguous())
                else declaration_tensor(
                    examples, "row_shard.attn_attended", (mla_tokens, num_heads, head_dim), torch.bfloat16, device)
            )
        use_b12x_mxfp8 = not sm103_projection.is_sm103(device)
        paired_mxfp8 = use_b12x_mxfp8 and all(
            isinstance(getattr(w, "weight", None), mxfp8.MXFP8Rows)
            for w in (weights["qkv_a"], q_b_weight))
        use_a16_qkv = (paired_mxfp8 and prefix_tokens <= 28
                       and not getattr(session, "native_dense_activations", False))
        use_norm_quant = (
            paired_mxfp8 and not use_a16_qkv and self.eps == 1e-20 and mla_norm_mxfp8.is_supported(device)
        )
        idx_tokens = self.shard_tokens if self.row_shard_attention else tokens
        index_q_weight = weights.get("index_q")
        index_q_preencoded = bool(
            index_q_weight is not None
            and use_b12x_mxfp8
            and use_norm_quant
            and idx_tokens == prefix_tokens
            and isinstance(getattr(index_q_weight, "weight", None), mxfp8.MXFP8Rows)
            and getattr(index_q_weight, "padded_in_features", scratch.query_low.shape[1])
            == scratch.query_low.shape[1]
            and (
                getattr(index_q_weight, "out_features", 4096) > 2560
                or idx_tokens > 48
                or bool(getattr(session, "native_dense_activations", False))
            )
        )
        norm_quant_kv_rope_dim = (
            64 if (self.angles is not None and self.angles.split
                   and getattr(PreparedMLANormQuant, "supports_kv_rope", lambda: False)())
            else 0
        )
        norm_quant_rope_kwargs = (
            {"kv_rope_dim": norm_quant_kv_rope_dim, "angles": self.angles.values[:prefix_tokens]}
            if norm_quant_kv_rope_dim > 0 else {}
        )
        supports_norm_opt = getattr(PreparedMLANormQuant, "supports_optional_outputs", lambda: False)()
        norm_quant_opt_kwargs = (
            {
                "write_qbf": not (index_q_weight is None or index_q_preencoded),
                "write_scale_rows": False,
            }
            if supports_norm_opt
            else {}
        )
        self.live_tokens_gating = _attention_projection_live_gating_enabled(
            mode=mode,
            sharded=sharded,
            row_shard_attention=self.row_shard_attention,
            prefix_tokens=prefix_tokens,
            mla_tokens=mla_tokens,
            tokens=tokens,
            has_live_counts=getattr(metadata, "live_counts", None) is not None,
        )
        live_init_kwargs = (
            {
                "live_tokens_gating": True,
                "benchmark_live_tokens": _attention_benchmark_live_tokens(tokens),
            }
            if self.live_tokens_gating
            else {}
        )
        norm_quant_live_kwargs = (
            live_init_kwargs
            if (
                self.live_tokens_gating
                and getattr(PreparedMLANormQuant, "supports_live_tokens", lambda: False)()
            )
            else {}
        )
        self.norm_quant = (PreparedMLANormQuant(scratch.projected[:prefix_tokens],
            (weights["q_norm"], weights["kv_norm"]), scratch.query_low[:prefix_tokens],
            scratch.window_values[:prefix_tokens],
            eps=self.eps, session=session, name=name + ".qkv_norm",
            release_dependents=True, examples=examples, **norm_quant_rope_kwargs,
            **norm_quant_opt_kwargs, **norm_quant_live_kwargs)
            if use_norm_quant else None)
        self.norm_quant_fused_kv_rope = (
            self.norm_quant is not None and getattr(self.norm_quant, "kv_rope_dim", 0) > 0
        )
        for key, w, values, out in (
            ("qkv_a", weights["qkv_a"], source[:prefix_tokens], scratch.projected[:prefix_tokens]),
            ("q_b", q_b_weight, scratch.query_low[:prefix_tokens], query_buf.view(prefix_tokens, -1)),
        ):
            if isinstance(w, torch.Tensor):
                self.projections[key] = UnquantizedProjection(values, w, out,
                    session=session, name=f"{name}.{key}", **live_init_kwargs)
                continue
            packed_mxfp8 = use_b12x_mxfp8 and isinstance(
                getattr(w, "weight", None), mxfp8.MXFP8Rows)
            use_quantized_seam = packed_mxfp8 and not use_a16_qkv
            qkv_preencoded = key == "qkv_a" and qkv_encoded is not None
            if qkv_preencoded and not use_quantized_seam:
                raise ValueError("preencoded qkv_a requires an MXFP8 quantized attention seam")
            self.projections[key] = QuantizedProjection(values, w, out,
                session=session, name=f"{name}.{key}", workspace=workspace, activation_mode="auto",
                mxfp8_min_amax=(1e-4 if use_quantized_seam and not qkv_preencoded
                                and (key != "q_b" or self.norm_quant is None) else None),
                encoded=(qkv_encoded if qkv_preencoded else
                         (self.norm_quant.encoded if key == "q_b" and self.norm_quant is not None else None)),
                rhs_prefetch_ready=use_quantized_seam,
                allow_bf16_atomic_reduction=not packed_mxfp8,
                examples=examples, example_role="attention." + key,
                **live_init_kwargs)
        self.fused_qkv_norm_rope = (self.norm_quant is None and self.angles is not None and self.angles.split)
        if self.fused_qkv_norm_rope:
            self.q_norm_weight = weights["q_norm"]
            self.kv_norm_weight = weights["kv_norm"]
            record_numeric_tensor(self.q_norm_weight)
            record_numeric_tensor(self.kv_norm_weight)
            self.query_norm = self.window_norm = None
        else:
            self.q_norm_weight = self.kv_norm_weight = None
            self.query_norm = (PreparedRMSNorm(scratch.projected[:prefix_tokens, :1280], weights["q_norm"],
                scratch.query_low[:prefix_tokens], eps=self.eps, session=session, name=name + ".q_norm")
                if self.norm_quant is None else None)
            self.window_norm = (PreparedRMSNorm(scratch.projected[:prefix_tokens, 1280:], weights["kv_norm"],
                scratch.window_values[:prefix_tokens], eps=self.eps, session=session, name=name + ".kv_norm")
                if self.norm_quant is None else None)
        if isinstance(output_weight, dict):
            self.output_projection = PreparedBF16GroupedOutputProjection(
                attended_buf, output_weight, scratch.output[:mla_tokens],
                session=session, name=name + ".output", angles=self.angles)
        elif self.fused_mxfp8_wo:
            self.output_projection = PreparedGroupedOutputProjection(
                attended_mxfp8_bases, output_weight, scratch.output[:mla_tokens],
                session=session, name=name + ".output", workspace=workspace,
                prequantized=True, **live_init_kwargs)
        else:
            self.output_projection = PreparedGroupedOutputProjection(
                attended_buf, output_weight, scratch.output[:mla_tokens],
                session=session, name=name + ".output", workspace=workspace,
                inv_rope=self.angles is not None,
                heads_per_group=attended_buf.shape[1] // getattr(output_weight, "groups", 1),
                nope_dim=448, rope_dim=64, positions=self.token_offsets[:mla_tokens],
                cos_sin_cache=None if self.angles is None else self.angles.values[:mla_tokens],
                **live_init_kwargs)
        if sharded:
            if window_target is None or window_target.shape != (total, 512):
                raise ValueError("row-sharded attention gathers its KV latent into a full-row buffer")
            self.window_gather = PreparedGatherShards(scratch.window_values[:prefix_tokens], window_target,
                runtime=runtime, session=session, coordinator=coordinator, name=name + ".window_gather")
            writer_values = window_target
            writer_slots = self.window_slots
        else:
            if window_target is not None:
                raise ValueError("a full-row attention writes its own KV latent")
            self.window_gather = None
            writer_values = (
                scratch.window_values[:window_tokens]
                if scratch.window_values.shape[0] >= window_tokens
                else declaration_tensor(
                    examples, "row_shard.window_values", (window_tokens, 512), torch.bfloat16, device
                )
            )
            writer_slots = self.window_slots[:window_tokens]
        self.window_writer = PreparedCompressedCacheWriter(writer_values, self.window_cache,
            writer_slots, page_size=self.window_page_size, kind="swa", session=session,
            name=f"{name}.window_write",
            history=self.window if mode in ("verify", "draft") else None,
            history_rows=metadata.state_rows if mode in ("verify", "draft") else None,
            snapshot_tokens=128 if mode in ("verify", "draft") else 0)
        self.global_kv = None
        self.selectors = []
        if "compressor" in weights:
            self.global_kv = PreparedGlobalKV(layer, weights, source, scratch, metadata, pool, rotary,
                session=session, name=name, indices=window_metadata, deferred=mode == "verify",
                examples=examples,
                proj_tokens=self.shard_tokens if self.row_shard_attention else None,
                compress_tokens=self.half_tokens if self.row_shard_attention else None,
                row_shard=sharded, runtime=runtime, coordinator=coordinator, workspace=workspace,
                total_tokens=total_tokens)
        self.kv_pack_cols = 512 + (0 if self.global_kv is None else (2048 if self.ratio == 2 else 512))
        self.candidate_source = config.text["candidate_source_layer_id"]
        self.indexer_query_rows = indexer_query_rows_for_layer(layer, self.candidate_source)
        self.use_request_page_table = False
        self.use_query_start_loc = False
        if "index_q" in weights:
            idx_live_kwargs = live_init_kwargs if (self.live_tokens_gating and idx_tokens == tokens) else {}
            index_q_preencoded = index_q_preencoded and self.norm_quant is not None
            self.index_query = QuantizedProjection(scratch.query_low[:idx_tokens], index_q_weight,
                scratch.index_query[:idx_tokens].view(idx_tokens, -1), session=session, name=f"{name}.index_query",
                workspace=workspace, activation_mode="auto",
                encoded=self.norm_quant.encoded if index_q_preencoded else None,
                examples=examples, example_role="attention.index_query",
                **idx_live_kwargs)
            self.index_weight = UnquantizedProjection(source[:idx_tokens], weights["index_weights"],
                scratch.index_weights[:idx_tokens], session=session, name=f"{name}.index_weight",
                **idx_live_kwargs)
            candidate_source = self.candidate_source
            if layer >= candidate_source and scratch.candidates.shape[0] < idx_tokens:
                raise ValueError("hierarchical selection exceeds candidate row capacity")
            index_page_size = 128 // self.ratio
            width_cap = metadata.page_table.shape[1] * index_page_size
            num_requests = metadata.page_table.shape[0]
            self.use_request_page_table = (
                False
                if self.dcp_decode is not None
                else _should_use_request_page_table(
                    mode=mode,
                    row_shard_attention=self.row_shard_attention,
                    layer=layer,
                    candidate_source=candidate_source,
                    idx_tokens=idx_tokens,
                    num_requests=num_requests,
                    width_cap=width_cap,
                    page_table_stride0=metadata.page_table.stride(0),
                )
            )
            # RoCE row-sharding can index_select per-token metadata.requests, whereas CSR
            # query_start_loc requires contiguous global query rows and therefore excludes sharded prefill.
            self.use_query_start_loc = (
                False
                if self.dcp_decode is not None
                else (
                    not self.use_request_page_table
                    and _should_use_query_start_loc(
                        mode=mode,
                        row_shard_attention=self.row_shard_attention or sharded,
                        layer=layer,
                        candidate_source=candidate_source,
                        idx_tokens=idx_tokens,
                        num_requests=num_requests,
                        width_cap=width_cap,
                        page_table_stride0=metadata.page_table.stride(0),
                    )
                )
            )
            if self.use_query_start_loc and idx_tokens > self.indexer_query_rows:
                raise ValueError("CSR query_start_loc indexing requires a single-chunk selector")
            decl_request_ids = (
                metadata.requests[:idx_tokens].clamp(0, num_requests - 1).to(torch.int32).contiguous()
                if self.use_request_page_table
                else None
            )
            decl_query_start_loc = (
                metadata.query_start_loc.to(torch.int32).contiguous()
                if self.use_query_start_loc
                else None
            )
            use_compact_pages = self.use_request_page_table or self.use_query_start_loc
            cand_block_size = 8 if supports_compact_block_candidates() else 1
            for first in range(0, idx_tokens, self.indexer_query_rows):
                last = min(idx_tokens, first + self.indexer_query_rows)
                candidates = {}
                if layer == candidate_source:
                    candidates = dict(
                        candidates_out=scratch.candidates[first:last],
                        counts_out=scratch.candidate_counts[first:last],
                        candidate_block_size=cand_block_size,
                    )
                elif layer > candidate_source:
                    candidates = dict(
                        candidates=scratch.candidates[first:last],
                        counts=scratch.candidate_counts[first:last],
                        candidate_block_size=cand_block_size,
                    )
                score_kwargs = (
                    dict(
                        output_scores=declaration_tensor(
                            examples,
                            "dcp_decode.index_scores",
                            (last - first, 512),
                            torch.float32,
                            device,
                        )
                    )
                    if self.dcp_decode is not None
                    else {}
                )
                selector = PreparedMXFP4Indexer(scratch.index_query[first:last], scratch.index_weights[first:last],
                    pool.pages[f"layer{self.source.layer}.index_page"],
                    metadata.page_table if use_compact_pages else self.page_table[first:last],
                    self.lengths[first:last], self.active_width, scratch.selected[first:last],
                    page_size=index_page_size, session=session, name=f"{name}.index{first}", workspace=workspace,
                    mode="prefill" if mode == "prefill" else "decode",
                    request_ids=None if decl_request_ids is None else decl_request_ids[first:last],
                    query_start_loc=decl_query_start_loc,
                    token_pages=self.page_table[first:last] if use_compact_pages else None,
                    examples=examples,
                    **score_kwargs,
                    **candidates)
                self.selectors.append(selector)
            if (self.use_request_page_table
                    and not self.row_shard_attention
                    and getattr(self, "shard_rows", None) is None
                    and any(getattr(selector, "uses_multiquery", False) for selector in self.selectors)):
                self.window_metadata.need_selector_request_ids = True
            if self.dcp_decode is not None:
                self.dcp_topk_merge = PreparedDcpTopKMerge(
                    idx_tokens,
                    dcp_decode=self.dcp_decode,
                    page_records=index_page_size,
                    session=session,
                    name=name,
                    device=device,
                    examples=examples,
                )
        indexed = ({} if (not self.ratio and not self.dfly_indexed) else dict(
            indexed=pool.pages[f"layer{self.source.layer}.latent_page"],
            indexed_indices=_resolve_mla_indexed_indices(
                scratch.selected,
                mla_tokens,
                dfly_indexed=self.dfly_indexed,
                examples=examples,
                device=device,
            ),
            indexed_lengths=self.index_lengths[:mla_tokens],
            page_table=self.page_table[:mla_tokens],
            indexed_page_size=128 // (1 if self.dfly_indexed else self.ratio)))
        mla_fused_kwargs = (
            dict(
                mxfp8_wo_bases=attended_mxfp8_bases,
                positions=self.token_offsets[:mla_tokens],
                cos_sin_cache=self.angles.values[:mla_tokens],
                mxfp8_heads_per_group=output_weight.group_width // 512,
            )
            if self.fused_mxfp8_wo
            else {}
        )
        self.mla_live_tokens_gating = _attention_mla_live_gating_enabled(
            mode=mode,
            mla_mode=mla_mode,
            sharded=sharded,
            row_shard_attention=self.row_shard_attention,
            mla_tokens=mla_tokens,
            tokens=tokens,
            has_live_counts=getattr(metadata, "live_counts", None) is not None,
        )
        mla_live_kwargs = (
            {
                "live_tokens_gating": True,
                "benchmark_live_tokens": _attention_mla_benchmark_live_tokens(
                    mla_tokens, mode=mode
                ),
            }
            if self.mla_live_tokens_gating
            else {}
        )
        mla_query_buf = dcp_query_full if self.dcp_decode is not None else query_buf[:mla_tokens]
        mla_out_buf = (
            dcp_attended_full
            if self.dcp_decode is not None
            else (None if self.fused_mxfp8_wo else attended_buf)
        )
        mla_sink_weight = self.dcp_decode.layer_sink(layer) if self.dcp_decode is not None else sink_weight
        mla_lse_kwargs = (
            dict(return_lse=True, lse_scale="natural", lse=dcp_lse_full)
            if self.dcp_decode is not None
            else {}
        )
        self.attention = PreparedCompressedMLA(mla_query_buf, self.window_cache,
            self.window_indices[:mla_tokens], self.window_lengths[:mla_tokens], mla_sink_weight,
            mla_out_buf,
            window_page_size=self.window_page_size,
            # Speculative rows supply explicit indices into staged caches, which single-pass
            # extend accepts directly; keep decode_row_capacity set only for split-KV decode.
            mode=mla_mode,
            decode_row_capacity=mla_tokens if mla_mode == "decode" else None,
            session=session, name=f"{name}.attention",
            workspace=workspace, compute_mode=mla_compute_mode, **mla_fused_kwargs,
            **mla_live_kwargs, **mla_lse_kwargs, **indexed)
        self.concurrent_query = None
        overlap_indexer = False
        if (self.dcp_decode is None
                and mode in ("decode", "verify", "draft") and not (mode == "decode" and tokens == 1)
                and isinstance(workspace, ScratchArena) and workspace.overlap
                and self.angles is not None and self.angles.split
                and isinstance(self.projections["q_b"], QuantizedProjection)
                and not (self.projections["q_b"].encoded is not None
                         and self.projections["q_b"].quantizer_plan is not None)):
            overlap_indexer = (self.global_kv is not None and bool(self.selectors)
                               and self.index_angles is not None and self.index_angles.split
                               and not (self.index_query.encoded is not None
                                        and getattr(self.index_query, "quantizer_plan", None) is not None))
            parallel_plans = [self.window_writer.plan]
            if self.window_norm is not None:
                parallel_plans.append(self.window_norm.plan)
            if self.global_kv is not None:
                global_kv = self.global_kv
                compressor = global_kv.compressor
                parallel_plans.extend((compressor.project_values.plan, compressor.plan,
                    global_kv.index_key.plan, global_kv.writer.plan))
                if global_kv.index_norm is not None:
                    parallel_plans.append(global_kv.index_norm.plan)
                if getattr(compressor, "project_gates", None) is not None:
                    parallel_plans.append(compressor.project_gates.plan)
            if self.selectors and not overlap_indexer:
                parallel_plans.extend((self.index_query.plan, self.index_weight.plan))
                parallel_plans.extend(selector.plan for selector in self.selectors)
            self.concurrent_query = ConcurrentAttentionAux(
                self.projections["q_b"], parallel_plans=parallel_plans, session=session,
                workspace=workspace,
                index_query=self.index_query if overlap_indexer else None,
                index_weight=self.index_weight if overlap_indexer else None,
                selectors=self.selectors if overlap_indexer else (),
                selector_rows=self.indexer_query_rows)

        self.query_shape = (prefix_tokens, query_buf.shape[1], query_buf.shape[2])
        self.q_b_fused_rope = False
        self.q_b_dense_rope = False
        self.index_query_fused_rope = False
        self.index_query_dense_rope = False
        self.projections["qkv_a"].functional(session=session)
        if self.concurrent_query is None:
            self.projections["q_b"].functional(session=session)
        else:
            self.concurrent_query.functional(session=session)
        if self.norm_quant is not None:
            self.norm_quant.functional(session=session)
        elif not self.fused_qkv_norm_rope:
            self.query_norm = self.query_norm.functional()
            self.window_norm = self.window_norm.functional()
        self.output_projection.functional(session=session)
        self.cr_window_gather = None
        if self.window_gather is not None:
            q_b_plans = tuple(
                p for p in (self.projections["q_b"].plan, getattr(self.projections["q_b"], "quantizer_plan", None))
                if p is not None
            )
            if (self.concurrent_query is None and isinstance(workspace, ScratchArena)
                    and workspace.overlap and not self.window_gather.single and q_b_plans):
                self.cr_window_gather = ConcurrentGatherShards(
                    self.window_gather, workspace=workspace, session=session, parallel_plans=q_b_plans
                ).functional(session=session)
            else:
                self.window_gather.functional(session=session)
        self.window_writer.functional(session=session, cache=None)
        self.attention.functional(session=session, window=None)
        if self.dcp_q_gather is not None:
            self.dcp_q_gather.functional(session=session)
        if self.dcp_lse_combine is not None:
            self.dcp_lse_combine.functional(session=session)
        if self.dcp_topk_merge is not None:
            self.dcp_topk_merge.functional(session=session)
        if self.selectors and not overlap_indexer:
            self.index_query.functional(session=session)
            self.index_weight.functional(session=session)
            for selector in self.selectors:
                selector.functional(session=session)
        if self.owns_window_metadata:
            self.window_metadata.functional()
        register_finalizer(session, self._finalize_standalone_rope)
        register_finalizer(session, self.release_examples)

    def _finalize_standalone_rope(self):
        q_b = self.projections["q_b"]
        if (not self.row_shard_attention and self.shard_rows is None
                and self.concurrent_query is None
                and self.angles is not None and self.angles.split
                and isinstance(q_b, QuantizedProjection)
                and q_b.encoded is None and q_b.encoded_layout is None):
            self.q_b_fused_rope = register_tc_gemv_rope(q_b.plan, head_dim=512, rope_dim=64)
        if (not self.q_b_fused_rope and self.concurrent_query is None
                and self.angles is not None and self.angles.split
                and isinstance(q_b, QuantizedProjection)):
            self.q_b_dense_rope = register_dense_gemm_rope(
                q_b.plan, head_dim=512, rope_dim=64, rope_split=True)
        if (not self.row_shard_attention and self.shard_rows is None and self.selectors
                and (self.concurrent_query is None or not self.concurrent_query.has_indexer)
                and self.index_angles is not None and self.index_angles.split
                and self.index_query.encoded is None and self.index_query.encoded_layout is None):
            self.index_query_fused_rope = register_tc_gemv_rope(
                self.index_query.plan, head_dim=128, rope_dim=64)
        if (not self.index_query_fused_rope and self.selectors
                and (self.concurrent_query is None or not self.concurrent_query.has_indexer)
                and self.index_angles is not None and self.index_angles.split):
            self.index_query_dense_rope = register_dense_gemm_rope(
                self.index_query.plan, head_dim=128, rope_dim=64, rope_split=True)

    def _project_q_b_with_rope(self, query_low, layer_angles, *, encoded_bases=None, live_tokens=None):
        q_b = self.projections["q_b"]
        if self.q_b_fused_rope:
            return run_mxfp8_projection_rope(
                q_b, query_low, layer_angles, head_dim=512, live_tokens=live_tokens
            ).view(self.query_shape)
        if self.q_b_dense_rope:
            if q_b.encoded_layout is not None:
                if encoded_bases is None and q_b.quantizer_plan is not None:
                    encoded_bases = tuple(
                        torch.empty(shape, dtype=dtype, device=query_low.device)
                        for shape, dtype in q_b.encoded_layout
                    )
                    quant_live_kwargs = (
                        {"live_tokens": live_tokens}
                        if (
                            live_tokens is not None
                            and getattr(q_b, "quantizer_live_tokens_gating", False)
                            and _callable_accepts_kwarg(mxfp8.quantize_dense_rows, "live_tokens")
                        )
                        else {}
                    )
                    mxfp8.quantize_dense_rows(
                        query_low, *encoded_bases, plan=q_b.quantizer_plan, **quant_live_kwargs
                    )
                if encoded_bases is not None:
                    return run_encoded_projection_rope(
                        q_b, encoded_bases[0], encoded_bases[2], layer_angles,
                        head_dim=512, rope_dim=64, rope_split=True, live_tokens=live_tokens,
                    ).view(self.query_shape)
            else:
                return run_mxfp8_projection_rope(
                    q_b, query_low, layer_angles, head_dim=512, live_tokens=live_tokens
                ).view(self.query_shape)
        live_kwargs = {"live_tokens": live_tokens} if live_tokens is not None else {}
        query = (q_b(query_low, encoded_bases=encoded_bases, **live_kwargs) if isinstance(q_b, QuantizedProjection)
                 else q_b(query_low, **live_kwargs)).view(self.query_shape)
        self.angles.apply(query, layer_angles)
        return query

    def _project_index_q_with_rope(self, query_low, index_angles, rows, *, encoded_bases=None, live_tokens=None):
        index_query_proj = self.index_query
        if self.index_query_fused_rope:
            return run_mxfp8_projection_rope(
                index_query_proj, query_low, index_angles, head_dim=128, live_tokens=live_tokens
            ).view(rows, 32, 128)
        if self.index_query_dense_rope:
            if index_query_proj.encoded_layout is not None:
                if encoded_bases is None and index_query_proj.quantizer_plan is not None:
                    encoded_bases = tuple(
                        torch.empty(shape, dtype=dtype, device=query_low.device)
                        for shape, dtype in index_query_proj.encoded_layout
                    )
                    quant_live_kwargs = (
                        {"live_tokens": live_tokens}
                        if (
                            live_tokens is not None
                            and getattr(index_query_proj, "quantizer_live_tokens_gating", False)
                            and _callable_accepts_kwarg(mxfp8.quantize_dense_rows, "live_tokens")
                        )
                        else {}
                    )
                    mxfp8.quantize_dense_rows(
                        query_low,
                        *encoded_bases,
                        plan=index_query_proj.quantizer_plan,
                        **quant_live_kwargs,
                    )
                if encoded_bases is not None:
                    return run_encoded_projection_rope(
                        index_query_proj, encoded_bases[0], encoded_bases[2], index_angles,
                        head_dim=128, rope_dim=64, rope_split=True, live_tokens=live_tokens,
                    ).view(rows, 32, 128)
            else:
                return run_mxfp8_projection_rope(
                    index_query_proj, query_low, index_angles, head_dim=128, live_tokens=live_tokens
                ).view(rows, 32, 128)
        live_kwargs = {"live_tokens": live_tokens} if live_tokens is not None else {}
        if encoded_bases is not None and (
            getattr(index_query_proj, "encoded", None) is not None
            or getattr(index_query_proj, "encoded_layout", None) is not None
        ):
            live_kwargs["encoded_bases"] = encoded_bases
        index_query = index_query_proj(query_low, **live_kwargs).view(rows, 32, 128)
        self.index_angles.apply(index_query, index_angles)
        return index_query

    def plans(self):
        result = []
        for proj in self.projections.values():
            result.append(proj.plan)
            if getattr(proj, "quantizer_plan", None) is not None:
                result.append(proj.quantizer_plan)
        if self.norm_quant is not None:
            result.append(self.norm_quant.plan)
        else:
            if self.query_norm is not None:
                result.append(self.query_norm.plan)
            if self.window_norm is not None:
                result.append(self.window_norm.plan)
        result.append(self.window_writer.plan)
        if self.global_kv is not None:
            global_kv = self.global_kv
            compressor = global_kv.compressor
            result.extend((compressor.project_values.plan, compressor.plan,
                global_kv.index_key.plan, global_kv.writer.plan))
            if global_kv.index_norm is not None:
                result.append(global_kv.index_norm.plan)
            if getattr(compressor, "project_gates", None) is not None:
                result.append(compressor.project_gates.plan)
        if self.selectors:
            result.extend((self.index_query.plan, self.index_weight.plan))
            if getattr(self.index_query, "quantizer_plan", None) is not None:
                result.append(self.index_query.quantizer_plan)
            result.extend(selector.plan for selector in self.selectors)
        if getattr(self, "dcp_q_gather", None) is not None:
            result.append(self.dcp_q_gather.plan)
        if getattr(self, "dcp_lse_combine", None) is not None:
            result.append(self.dcp_lse_combine.plan)
        if getattr(self, "dcp_topk_merge", None) is not None:
            result.append(self.dcp_topk_merge.gather.plan)
        result.extend((self.attention.plan, self.output_projection.plan))
        return tuple(plan for plan in result if plan is not None)

    def release_examples(self):
        self.scratch = self.metadata = self.replay_start = self.window_cache = None
        self.window_slots = self.window_indices = self.window_lengths = None
        self.lengths = self.active_width = self.index_lengths = self.page_table = None

    def init_window_cache(self, metadata, device):
        window_cache = torch.empty(
            (metadata.starts.numel(), self.window_page_size * 528), dtype=torch.uint8, device=device)
        if self.mode == "prefill":
            gather_rows(self.window, metadata.state_rows, window_cache[:, :128 * 528])
        return window_cache

    def _run_shard_qkv_core(self, source_shard, *, indices, shard_rows, half_idx=None, shard_inputs=None,
                            return_encoded: bool = False):
        qkv = self.projections["qkv_a"]
        qkv_encoded_bases = (None if qkv.encoded_layout is None else tuple(
            torch.empty(shape, dtype=dtype, device=source_shard.device) for shape, dtype in qkv.encoded_layout))
        projected = qkv(source_shard, encoded_bases=qkv_encoded_bases)
        encoded_bases = None
        angle_key = (bool(self.ratio), 0)
        layer_angles = (
            shard_inputs.angles[angle_key][half_idx]
            if shard_inputs is not None and half_idx is not None and angle_key in shard_inputs.angles
            else torch.index_select(indices.angles[angle_key], 0, shard_rows)
        )
        if self.fused_qkv_norm_rope:
            query_low, window_values = _q_kv_norm_rope(
                projected, self.q_norm_weight, self.kv_norm_weight, layer_angles, self.eps)
        elif self.norm_quant is None:
            query_low = self.query_norm(projected[:, :1280])
            window_values = self.window_norm(projected[:, 1280:])
            self.angles.apply(window_values, layer_angles)
        elif getattr(self, "norm_quant_fused_kv_rope", False):
            query_low, window_values, encoded_bases = self.norm_quant(
                projected, cos=layer_angles[:, :32], sin=layer_angles[:, 32:])
        else:
            query_low, window_values, encoded_bases = self.norm_quant(projected)
            self.angles.apply(window_values, layer_angles)
        query = self._project_q_b_with_rope(query_low, layer_angles, encoded_bases=encoded_bases)
        if return_encoded:
            return query, query_low, window_values, layer_angles, encoded_bases
        return query, query_low, window_values, layer_angles

    def run_shard_qkv_q(self, source_shard, *, indices, shard_rows, half_idx=None, shard_inputs=None):
        """Run rank-local [st, 5120] through qkv_a, norm_quant, KV RoPE, q_b_full, and Q RoPE."""
        if not getattr(self, "row_shard_attention", False):
            raise ValueError("run_shard_qkv_q requires row-sharded attention")
        query, _, window_values, layer_angles = self._run_shard_qkv_core(
            source_shard, indices=indices, shard_rows=shard_rows, half_idx=half_idx, shard_inputs=shard_inputs)
        return query, window_values, layer_angles

    def run_shard_mla_wo_local(self, source_shard, *, indices, shard_rows, half_idx=None, shard_inputs=None):
        """Run rank-local QKV, compressor projections, and indexer query/weight projections."""
        if not getattr(self, "row_shard_attention", False):
            raise ValueError("run_shard_mla_wo_local requires row-sharded attention")
        query, query_low, window_values, layer_angles, encoded_bases = self._run_shard_qkv_core(
            source_shard, indices=indices, shard_rows=shard_rows, half_idx=half_idx, shard_inputs=shard_inputs,
            return_encoded=True)
        if self.global_kv is not None:
            if self.ratio == 2 and getattr(self.global_kv.compressor, "fused_vg", False):
                vg_sh = self.global_kv.compressor.project_shard_vg(source_shard)
                kv_pack_sh = torch.cat((window_values, vg_sh.view(torch.bfloat16)), dim=1)
            else:
                values_sh, gates_sh = self.global_kv.compressor.project_shard(source_shard)
                if self.ratio == 2:
                    kv_pack_sh = torch.cat((window_values, values_sh.view(torch.bfloat16), gates_sh.view(torch.bfloat16)), dim=1)
                else:
                    kv_pack_sh = torch.cat((window_values, values_sh), dim=1)
        else:
            kv_pack_sh = window_values
        if self.selectors:
            idx_angles = (
                shard_inputs.angles[(True, 0)][half_idx]
                if shard_inputs is not None and half_idx is not None and (True, 0) in shard_inputs.angles
                else torch.index_select(indices.angles[(True, 0)], 0, shard_rows)
            )
            idx_encoded_kwargs = {"encoded_bases": encoded_bases} if encoded_bases is not None else {}
            iq_sh = self._project_index_q_with_rope(
                query_low, idx_angles, self.shard_tokens, **idx_encoded_kwargs
            )
            iw_sh = self.index_weight(source_shard)
            iw_sh.mul_(128 ** -.5 * 32 ** -.5)
        else:
            iq_sh = iw_sh = None
        return query, kv_pack_sh, iq_sh, iw_sh, layer_angles

    def _attend(self, query, window_indices, window_lengths, *,
                indexed_indices, indexed_lengths, page_table, window,
                positions, layer_angles, live_tokens=None, mla_live_tokens=None):
        mla_live = live_tokens if mla_live_tokens is None else mla_live_tokens
        mla_live_kwargs = (
            {"live_tokens": mla_live}
            if (mla_live is not None and getattr(self.attention, "live_tokens_gating", False))
            else {}
        )
        if getattr(self, "dcp_decode", None) is not None:
            query_full = self.dcp_q_gather(
                query.contiguous().view(query.shape[0], -1)
            ).view(query.shape[0], self._dcp_total_heads, self._dcp_head_dim)
            win_len = sharded_swa_lengths(window_lengths, self._dcp_rank_index)
            attended_full, lse_full = self.attention(
                query_full, window_indices, win_len,
                indexed_indices=indexed_indices, indexed_lengths=indexed_lengths,
                page_table=page_table, window=window,
                **mla_live_kwargs,
            )
            return self.dcp_lse_combine(attended_full, lse_full)
        if self.fused_mxfp8_wo:
            return self.attention(
                query, window_indices, window_lengths,
                indexed_indices=indexed_indices, indexed_lengths=indexed_lengths,
                page_table=page_table, window=window,
                positions=positions, cos_sin_cache=layer_angles,
                **mla_live_kwargs,
            )
        return self.attention(
            query, window_indices, window_lengths,
            indexed_indices=indexed_indices, indexed_lengths=indexed_lengths,
            page_table=page_table, window=window,
            **mla_live_kwargs,
        )

    def _project_attended(self, attended, positions, layer_angles, live_tokens=None):
        wo_live_kwargs = (
            {"live_tokens": live_tokens}
            if (live_tokens is not None and isinstance(self.output_projection, PreparedGroupedOutputProjection))
            else {}
        )
        if self.fused_mxfp8_wo:
            return self.output_projection(attended, **wo_live_kwargs)
        return self.output_projection(
            attended, positions=positions, cos_sin_cache=layer_angles, **wo_live_kwargs
        )

    def run_shard_mla_wo(self, query_shard, window_values_full, metadata, selection, *,
                         indices, window_cache, half_idx, shard_rows, layer_angles, shard_inputs=None):
        """Write full half-chunk SWA KV cache [h, 512], then run rank-local [st, 64, 512] MLA + Wo."""
        if not getattr(self, "row_shard_attention", False):
            raise ValueError("run_shard_mla_wo requires row-sharded attention")
        m = metadata
        h = self.half_tokens
        sl = slice(0, h) if half_idx == 0 else slice(h, 2 * h)
        self.window_writer(window_values_full, indices.window_slots[sl], cache=window_cache)
        selected, _, _ = selection
        geometry = indices.compressed(self.ratio) if self.ratio else None
        if shard_inputs is not None:
            win_idx = shard_inputs.window_indices[half_idx]
            win_len = shard_inputs.window_lengths[half_idx]
        else:
            win_idx = torch.index_select(indices.window_indices, 0, shard_rows)
            win_len = torch.index_select(indices.window_lengths, 0, shard_rows)
        if self.ratio:
            if isinstance(selected, tuple):
                idx_sel = selected[half_idx]
            elif selected.shape[0] == self.shard_tokens:
                idx_sel = selected
            elif selected.shape[0] == 2 * self.shard_tokens:
                idx_sel = selected[:self.shard_tokens] if half_idx == 0 else selected[self.shard_tokens:]
            else:
                idx_sel = torch.index_select(selected, 0, shard_rows)
            idx_len = (
                shard_inputs.index_lengths[half_idx]
                if shard_inputs is not None and shard_inputs.index_lengths is not None
                else torch.index_select(geometry.index_lengths, 0, shard_rows)
            )
            pt_sh = (
                shard_inputs.page_table[half_idx]
                if shard_inputs is not None and shard_inputs.page_table is not None
                else _select_page_table_rows(m.token_page_table, shard_rows)
            )
        else:
            idx_sel = idx_len = pt_sh = None
        positions = self.token_offsets[:self.shard_tokens]
        attended = self._attend(
            query_shard, win_idx, win_len,
            indexed_indices=idx_sel,
            indexed_lengths=idx_len,
            page_table=pt_sh,
            window=window_cache,
            positions=positions,
            layer_angles=layer_angles,
        )
        return self._project_attended(attended, positions, layer_angles)

    def run_shard_mla_wo_source(self, query_shard, kv_pack_full, iq_sh, iw_sh, metadata, selection, *,
                                indices, window_cache, half_idx, shard_rows, layer_angles,
                                pending_compress=None, shard_inputs=None):
        """Compress half-chunk global KV, run rank-local MXFP4 selection, then run MLA + Wo."""
        if not getattr(self, "row_shard_attention", False):
            raise ValueError("run_shard_mla_wo_source requires row-sharded attention")
        if self.global_kv is not None:
            window_values_full = kv_pack_full[:, :512].contiguous()
            geometry = indices.compressed(self.ratio)
            if self.ratio == 2:
                values_half = kv_pack_full[:, 512:1536].contiguous().view(torch.float32)
                gates_half = kv_pack_full[:, 1536:2560].contiguous().view(torch.float32)
            else:
                values_half = kv_pack_full[:, 512:1024].contiguous()
                gates_half = None
            self.global_kv.run_half(
                values_half, gates_half, self.selectors[0], metadata, geometry,
                half_idx=half_idx, pending=pending_compress, angles=indices.angles[(True, self.ratio)])
        else:
            window_values_full = kv_pack_full
        if self.selectors:
            geometry = indices.compressed(self.ratio)
            pt_sh = (
                shard_inputs.page_table[half_idx]
                if shard_inputs is not None and shard_inputs.page_table is not None
                else _select_page_table_rows(metadata.token_page_table, shard_rows)
            )
            len_sh = (
                shard_inputs.compressed_lengths[half_idx]
                if shard_inputs is not None and shard_inputs.compressed_lengths is not None
                else torch.index_select(geometry.lengths, 0, shard_rows)
            )
            if half_idx == 0:
                active = (
                    shard_inputs.active_width_a
                    if shard_inputs is not None and shard_inputs.active_width_a is not None
                    else geometry.lengths[:self.half_tokens].amax().view(1)
                )
            else:
                active = geometry.active_width
            outputs = []
            step = getattr(self, "indexer_query_rows", None)
            if step is None:
                step = indexer_query_rows_for_layer(self.layer, self.candidate_source)
            for ordinal, selector in enumerate(self.selectors):
                first = ordinal * step
                last = min(self.shard_tokens, first + step)
                outputs.append(selector(iq_sh[first:last], iw_sh[first:last],
                                        pt_sh[first:last], len_sh[first:last], active))
            sel_sh = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
            half_selection = (sel_sh, selection[1], selection[2])
        else:
            sel_sh = None
            half_selection = selection
        att_sh = self.run_shard_mla_wo(
            query_shard, window_values_full, metadata, half_selection,
            indices=indices, window_cache=window_cache, half_idx=half_idx,
            shard_rows=shard_rows, layer_angles=layer_angles, shard_inputs=shard_inputs)
        return att_sh, sel_sh

    def run_half(self, source_half, metadata, selection, *, indices, window_cache, half_idx,
                 qkv_encoded_bases=None):
        """Run one half-chunk [h, 5120] through QKV, SWA cache write, MLA, and Wo."""
        m = metadata
        h = self.half_tokens
        sl = slice(0, h) if half_idx == 0 else slice(h, 2 * h)
        qkv = self.projections["qkv_a"]
        if qkv_encoded_bases is None and qkv.quantizer_plan is not None and qkv.encoded_layout is not None:
            qkv_encoded_bases = tuple(
                torch.empty(shape, dtype=dtype, device=source_half.device) for shape, dtype in qkv.encoded_layout)
        projected = qkv(source_half, encoded_bases=qkv_encoded_bases)
        encoded_bases = None
        layer_angles = indices.angles[(bool(self.ratio), 0)][sl]
        if self.fused_qkv_norm_rope:
            query_low, window_values = _q_kv_norm_rope(
                projected, self.q_norm_weight, self.kv_norm_weight, layer_angles, self.eps)
        elif self.norm_quant is None:
            query_low = self.query_norm(projected[:, :1280])
            window_values = self.window_norm(projected[:, 1280:])
            self.angles.apply(window_values, layer_angles)
        elif getattr(self, "norm_quant_fused_kv_rope", False):
            query_low, window_values, encoded_bases = self.norm_quant(
                projected, cos=layer_angles[:, :32], sin=layer_angles[:, 32:])
        else:
            query_low, window_values, encoded_bases = self.norm_quant(projected)
            self.angles.apply(window_values, layer_angles)
        query = self._project_q_b_with_rope(query_low, layer_angles, encoded_bases=encoded_bases)
        self.window_writer(window_values, indices.window_slots[sl], cache=window_cache)
        selected, _, _ = selection
        geometry = indices.compressed(self.ratio) if self.ratio else None
        positions = self.token_offsets[:h]
        attended = self._attend(
            query, indices.window_indices[sl], indices.window_lengths[sl],
            indexed_indices=selected[sl] if self.ratio else None,
            indexed_lengths=geometry.index_lengths[sl] if self.ratio else None,
            page_table=m.token_page_table[sl] if self.ratio else None,
            window=window_cache,
            positions=positions,
            layer_angles=layer_angles,
        )
        del query, projected, query_low, encoded_bases, window_values, qkv_encoded_bases
        return self._project_attended(attended, positions, layer_angles)

    def run_prefix(self, source, metadata, selection, *, indices, window_cache=None):
        """Run full-chunk QKV, window write, global KV compression, and indexer before half-MLA."""
        m = metadata
        if window_cache is None:
            window_cache = self.init_window_cache(m, source.device)
        qkv = self.projections["qkv_a"]
        qkv_encoded_bases = (None if qkv.encoded_layout is None else tuple(
            torch.empty(shape, dtype=dtype, device=source.device) for shape, dtype in qkv.encoded_layout))
        projected = qkv(source, encoded_bases=qkv_encoded_bases)
        encoded_bases = None
        layer_angles = indices.angles[(bool(self.ratio), 0)]
        if self.fused_qkv_norm_rope:
            query_low, window_values = _q_kv_norm_rope(
                projected, self.q_norm_weight, self.kv_norm_weight, layer_angles, self.eps)
        elif self.norm_quant is None:
            query_low = self.query_norm(projected[:, :1280])
            window_values = self.window_norm(projected[:, 1280:])
            self.angles.apply(window_values, layer_angles)
        elif getattr(self, "norm_quant_fused_kv_rope", False):
            query_low, window_values, encoded_bases = self.norm_quant(
                projected, cos=layer_angles[:, :32], sin=layer_angles[:, 32:])
        else:
            query_low, window_values, encoded_bases = self.norm_quant(projected)
            self.angles.apply(window_values, layer_angles)
        query = self._project_q_b_with_rope(query_low, layer_angles, encoded_bases=encoded_bases)
        self.window_writer(window_values, indices.window_slots, cache=window_cache)
        selected, candidates, candidate_counts = selection
        records = None
        geometry = None
        if self.ratio:
            geometry = indices.compressed(self.ratio)
            if self.global_kv is not None:
                records = self.global_kv(source, self.selectors[0], m, geometry,
                    angles=indices.angles[(True, self.ratio)])
            if self.selectors:
                idx_encoded_kwargs = {"encoded_bases": encoded_bases} if encoded_bases is not None else {}
                index_query = self._project_index_q_with_rope(
                    query_low, indices.angles[(True, 0)], source.shape[0], **idx_encoded_kwargs
                )
                index_weights = self.index_weight(source)
                index_weights.mul_(128 ** -.5 * 32 ** -.5)
                selected, candidates, candidate_counts = self._run_selectors(
                    index_query, index_weights, m, m.token_page_table, geometry.lengths,
                    geometry.active_width, candidates, candidate_counts,
                    request_ids=(
                        getattr(indices, "selector_request_ids", None)
                        if getattr(self, "shard_rows", None) is None else None
                    ),
                )
        return (query, window_cache, (selected, candidates, candidate_counts), geometry, layer_angles, records)

    def _run_selectors(
        self,
        index_query,
        index_weights,
        metadata,
        token_page_table,
        lengths,
        active_width,
        candidates,
        candidate_counts,
        *,
        shard_inputs=None,
        rank_rows=None,
        quantized_list=None,
        request_ids=None,
    ):
        use_req_table = getattr(self, "use_request_page_table", False)
        use_qstart_table = getattr(self, "use_query_start_loc", False)
        use_req_any = use_req_table and any(getattr(sel, "uses_multiquery", False) for sel in self.selectors)
        use_qstart_any = use_qstart_table and any(getattr(sel, "uses_multiquery", False) for sel in self.selectors)
        total_rows = index_query.shape[0]
        if use_req_any:
            selector_req_ids = _resolve_selector_request_ids(
                metadata, request_ids, shard_inputs, rank_rows, total_rows)
        else:
            selector_req_ids = None
        selector_qstart = (
            metadata.query_start_loc.to(torch.int32).contiguous()
            if use_qstart_any
            else None
        )
        outputs, score_outputs = [], []
        dcp_merge = getattr(self, "dcp_topk_merge", None)
        step = getattr(self, "indexer_query_rows", None)
        if step is None:
            step = indexer_query_rows_for_layer(self.layer, self.candidate_source)
        shared_candidates = self.layer == self.candidate_source and len(self.selectors) > 1
        if shared_candidates:
            # Write each 16K-wide tile directly into the plane consumed by later layers.
            layouts = self.selectors[0].layouts
            shape, _, dtype = layouts["candidate_output"]
            candidates = torch.empty((total_rows, shape[1]), device=index_query.device, dtype=dtype)
            candidate_counts = torch.empty(total_rows, device=index_query.device,
                                           dtype=layouts["candidate_output_lengths"][2])
        for ordinal, selector in enumerate(self.selectors):
            first = ordinal * step
            last = min(total_rows, first + step)
            use_req = use_req_table and getattr(selector, "uses_multiquery", False)
            use_qstart = use_qstart_table and getattr(selector, "uses_multiquery", False)
            kwargs = {
                "candidates": None if self.layer <= self.candidate_source else candidates[first:last],
                "counts": None if self.layer <= self.candidate_source else candidate_counts[first:last],
                "request_ids": None if not use_req else selector_req_ids[first:last],
                "query_start_loc": None if not use_qstart else selector_qstart,
            }
            if shared_candidates:
                kwargs["candidates_out"] = candidates[first:last]
                kwargs["counts_out"] = candidate_counts[first:last]
            if quantized_list is not None:
                kwargs["quantized"] = quantized_list[ordinal]
            result = selector(
                index_query[first:last],
                index_weights[first:last],
                metadata.page_table if (use_req or use_qstart) else token_page_table[first:last],
                lengths[first:last],
                active_width,
                **kwargs,
            )
            if self.layer == self.candidate_source:
                if dcp_merge is not None:
                    result, next_candidates, next_counts, next_scores = result
                    score_outputs.append(next_scores)
                else:
                    result, next_candidates, next_counts = result
                if not shared_candidates:
                    candidates, candidate_counts = next_candidates, next_counts
            elif dcp_merge is not None:
                result, next_scores = result
                score_outputs.append(next_scores)
            outputs.append(result)
        selected = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        if dcp_merge is not None:
            scores = score_outputs[0] if len(score_outputs) == 1 else torch.cat(score_outputs, dim=0)
            selected, selected_lengths = dcp_merge(selected, scores)
            return selected, candidates, candidate_counts, selected_lengths
        return selected, candidates, candidate_counts

    def run_mla_wo_half(self, prefix_state, metadata, *, indices, half_idx):
        """Run one half-chunk [h] through MLA and Wo after run_prefix."""
        query, window_cache, selection, geometry, layer_angles, _ = prefix_state
        selected, _, _ = selection
        h = self.half_tokens
        sl = slice(0, h) if half_idx == 0 else slice(h, 2 * h)
        positions = self.token_offsets[:h]
        angles = layer_angles[sl]
        attended = self._attend(
            query[sl], indices.window_indices[sl], indices.window_lengths[sl],
            indexed_indices=selected[sl] if self.ratio else None,
            indexed_lengths=geometry.index_lengths[sl] if self.ratio else None,
            page_table=metadata.token_page_table[sl] if self.ratio else None,
            window=window_cache,
            positions=positions,
            layer_angles=angles,
        )
        return self._project_attended(attended, positions, angles)

    def __call__(self, source, metadata, selection, *, indices=None, replay_start=None, window_cache=None,
                 shard_inputs=None, qkv_encoded_bases=None):
        output, record, selection, _ = self._run(source, metadata, selection, indices=indices,
                                               replay_start=replay_start, window_cache=window_cache,
                                               shard_inputs=shard_inputs,
                                               qkv_encoded_bases=qkv_encoded_bases, observe=False)
        return output, record, selection

    def _run(self, source, metadata, selection, *, indices=None, replay_start=None, window_cache=None,
             shard_inputs=None, qkv_encoded_bases=None, observe=True):
        # Only diagnostics retain QKV and selector intermediates across WO.
        attended, angles, live_tokens, record, selection, observations = self._run_mla(
            source, metadata, selection, indices=indices, replay_start=replay_start,
            window_cache=window_cache, shard_inputs=shard_inputs,
            qkv_encoded_bases=qkv_encoded_bases, observe=observe,
        )
        output = self._project_attended(attended, self.token_offsets, angles, live_tokens)
        if self.mode == "prefill":
            self.commit(metadata.lengths, record, metadata)
        if observe:
            observations["output"] = output
        return output, record, selection, observations

    def _run_mla(self, source, metadata, selection, *, indices, replay_start, window_cache,
                 shard_inputs, qkv_encoded_bases, observe):
        m = metadata
        indices = (self.window_metadata(m, replay_start=replay_start)
                   if self.owns_window_metadata else indices)
        rows_index = getattr(self, "shard_rows", None)
        def rank_rows(full):
            return full if rows_index is None else full.index_select(0, rows_index)
        if shard_inputs is not None:
            window_indices = shard_inputs.window_indices
            window_lengths = shard_inputs.window_lengths
            page_table = (
                shard_inputs.page_table
                if shard_inputs.page_table is not None
                else (
                    (_select_page_table_rows(m.token_page_table, rows_index) if rows_index is not None else m.token_page_table)
                    if (self.ratio or self.dfly_indexed)
                    else None
                )
            )
        else:
            window_indices = rank_rows(indices.window_indices)
            window_lengths = rank_rows(indices.window_lengths)
            page_table = (
                (_select_page_table_rows(m.token_page_table, rows_index) if rows_index is not None else m.token_page_table)
                if (self.ratio or self.dfly_indexed)
                else None
            )
        if window_cache is None:
            window_cache = self.window if self.mode == "decode" else torch.empty(
                (m.starts.numel(), self.window_page_size * 528), dtype=torch.uint8, device=source.device)
        if self.mode == "prefill":
            gather_rows(self.window, m.state_rows, window_cache[:, :128 * 528])
        live_tokens = (
            m.live_counts[:1]
            if (getattr(self, "live_tokens_gating", False) and getattr(m, "live_counts", None) is not None)
            else None
        )
        mla_live_tokens = (
            m.live_counts[:1]
            if (getattr(self, "mla_live_tokens_gating", False) and getattr(m, "live_counts", None) is not None)
            else live_tokens
        )
        live_kwargs = {"live_tokens": live_tokens} if live_tokens is not None else {}
        qkv = self.projections["qkv_a"]
        if (qkv_encoded_bases is None
                and getattr(qkv, "encoded_layout", None) is not None
                and getattr(qkv, "quantizer_plan", None) is not None):
            qkv_encoded_bases = tuple(
                torch.empty(shape, dtype=dtype, device=source.device) for shape, dtype in qkv.encoded_layout)
        projected = (qkv(source, encoded_bases=qkv_encoded_bases, **live_kwargs) if isinstance(qkv, QuantizedProjection)
                     else qkv(source, **live_kwargs))
        encoded_bases = None
        angle_key = (self.use_compressed_rope, 0)
        layer_angles = (
            shard_inputs.angles[angle_key]
            if shard_inputs is not None and angle_key in shard_inputs.angles
            else rank_rows(indices.angles[angle_key])
        )
        if self.fused_qkv_norm_rope:
            query_low, window_values = _q_kv_norm_rope(
                projected, self.q_norm_weight, self.kv_norm_weight, layer_angles, self.eps)
        elif self.norm_quant is None:
            query_low = self.query_norm(projected[:, :1280])
        elif getattr(self, "norm_quant_fused_kv_rope", False):
            norm_live_kwargs = (
                {"live_tokens": live_tokens}
                if (live_tokens is not None and getattr(self.norm_quant, "live_tokens_gating", False))
                else {}
            )
            query_low, window_values, encoded_bases = self.norm_quant(
                projected, cos=layer_angles[:, :32], sin=layer_angles[:, 32:], **norm_live_kwargs)
        else:
            norm_live_kwargs = (
                {"live_tokens": live_tokens}
                if (live_tokens is not None and getattr(self.norm_quant, "live_tokens_gating", False))
                else {}
            )
            query_low, window_values, encoded_bases = self.norm_quant(projected, **norm_live_kwargs)
        pending = None
        if self.concurrent_query is not None:
            concurrent_index_angles = (
                (
                    shard_inputs.angles[(True, 0)]
                    if shard_inputs is not None and (True, 0) in shard_inputs.angles
                    else rank_rows(indices.angles[(True, 0)])
                )
                if self.concurrent_query.has_indexer
                else None
            )
            aux_anchors = [
                projected
                if (not self.fused_qkv_norm_rope and self.norm_quant is None)
                else window_values
            ]
            if (
                encoded_bases is not None
                and not self.concurrent_query.has_indexer
                and self.selectors
                and (
                    getattr(getattr(self, "index_query", None), "encoded", None) is not None
                    or getattr(getattr(self, "index_query", None), "encoded_layout", None) is not None
                )
            ):
                aux_anchors.append(encoded_bases[0])
            pending = self.concurrent_query.start(
                query_low, source, layer_angles,
                index_angles=concurrent_index_angles,
                encoded_bases=encoded_bases,
                anchors=tuple(aux_anchors),
                **live_kwargs)
        if not self.fused_qkv_norm_rope and not getattr(self, "norm_quant_fused_kv_rope", False):
            if self.window_norm is not None:
                window_values = self.window_norm(projected[:, 1280:])
            self.angles.apply(window_values, layer_angles)
        p_win = None
        if getattr(self, "cr_window_gather", None) is not None and self.concurrent_query is None:
            win_anchors = (encoded_bases[0],) if encoded_bases is not None else (query_low,)
            p_win = self.cr_window_gather.start(window_values, anchors=win_anchors)
        if self.concurrent_query is None:
            query = self._project_q_b_with_rope(
                query_low, layer_angles, encoded_bases=encoded_bases, **live_kwargs
            )
        if p_win is not None:
            window_values = self.cr_window_gather.finish(p_win, query)
        elif getattr(self, "window_gather", None) is not None:
            window_values = self.window_gather(window_values)
        self.window_writer(window_values, indices.window_slots,
                           history_rows=m.state_rows if self.mode in ("verify", "draft") else None, cache=window_cache)
        dependency = window_cache
        if len(selection) == 4:
            selected, candidates, candidate_counts, selected_lengths = selection
        else:
            selected, candidates, candidate_counts = selection
            selected_lengths = None
        records = None
        if self.ratio:
            geometry = indices.compressed(self.ratio)
            if (shard_inputs is not None
                    and isinstance(shard_inputs.compressed_lengths, dict)
                    and self.ratio in shard_inputs.compressed_lengths):
                lengths = shard_inputs.compressed_lengths[self.ratio]
            elif shard_inputs is not None and isinstance(shard_inputs.compressed_lengths, torch.Tensor):
                lengths = shard_inputs.compressed_lengths
            else:
                lengths = rank_rows(geometry.lengths)
            if (shard_inputs is not None
                    and isinstance(shard_inputs.index_lengths, dict)
                    and self.ratio in shard_inputs.index_lengths):
                index_lengths = shard_inputs.index_lengths[self.ratio]
            elif shard_inputs is not None and isinstance(shard_inputs.index_lengths, torch.Tensor):
                index_lengths = shard_inputs.index_lengths
            else:
                index_lengths = rank_rows(geometry.index_lengths)
            global_dep = None
            if self.global_kv is not None:
                records = self.global_kv(source, self.selectors[0], m, geometry,
                    angles=indices.angles[(True, self.ratio)])
                global_dep = self.selectors[0].cache
            if self.selectors:
                quantized_list = None
                if self.concurrent_query is not None and self.concurrent_query.has_indexer:
                    iq_flat, index_weights, quantized_list = self.concurrent_query.finish_indexer(
                        pending, window_cache, global_dependency=global_dep)
                    index_query = iq_flat.view(source.shape[0], 32, 128)
                else:
                    index_layer_angles = (
                        shard_inputs.angles[(True, 0)]
                        if shard_inputs is not None and (True, 0) in shard_inputs.angles
                        else rank_rows(indices.angles[(True, 0)])
                    )
                    idx_encoded_kwargs = {"encoded_bases": encoded_bases} if encoded_bases is not None else {}
                    index_query = self._project_index_q_with_rope(
                        query_low, index_layer_angles, source.shape[0], **idx_encoded_kwargs, **live_kwargs
                    )
                    index_weight_live_kwargs = (
                        {"live_tokens": live_tokens}
                        if (live_tokens is not None and getattr(self.index_weight, "live_tokens_gating", False))
                        else {}
                    )
                    index_weights = self.index_weight(source, **index_weight_live_kwargs)
                    index_weights.mul_(128 ** -.5 * 32 ** -.5)
                selector_out = self._run_selectors(
                    index_query, index_weights, m, page_table, lengths,
                    geometry.active_width, candidates, candidate_counts,
                    shard_inputs=shard_inputs, rank_rows=(None if rows_index is None else rank_rows),
                    quantized_list=quantized_list,
                    request_ids=(
                        getattr(indices, "selector_request_ids", None)
                        if shard_inputs is None and rows_index is None else None
                    ),
                )
                if len(selector_out) == 4:
                    selected, candidates, candidate_counts, selected_lengths = selector_out
                else:
                    selected, candidates, candidate_counts = selector_out
                    selected_lengths = None
                dependency = selected
        if self.concurrent_query is not None:
            query = self.concurrent_query.finish(pending, dependency).view(self.query_shape)
        mla_live_call_kwargs = {"mla_live_tokens": mla_live_tokens} if mla_live_tokens is not None else {}
        mla_indexed_lengths = (
            candidates
            if self.dfly_indexed
            else (
                selected_lengths
                if (getattr(self, "dcp_decode", None) is not None and selected_lengths is not None)
                else (index_lengths if self.ratio else None)
            )
        )
        attended = self._attend(
            query, window_indices, window_lengths,
            indexed_indices=selected if (self.dfly_indexed or self.ratio) else None,
            indexed_lengths=mla_indexed_lengths,
            page_table=page_table if (self.dfly_indexed or self.ratio) else None,
            window=window_cache,
            positions=self.token_offsets,
            layer_angles=layer_angles,
            **live_kwargs,
            **mla_live_call_kwargs,
        )
        record = window_cache, records
        observations = None
        if observe:
            observations = dict(projected=projected, query_low=query_low, query=query,
                                window_values=window_values, qkv_encoded_bases=qkv_encoded_bases,
                                query_encoded_bases=encoded_bases, selected=selected, attended=attended)
        next_selection = (
            (selected, candidates, candidate_counts, selected_lengths)
            if getattr(self, "dcp_decode", None) is not None
            else (selected, candidates, candidate_counts)
        )
        return attended, layer_angles, live_tokens, record, next_selection, observations

    def _refresh_commit_window_alignment(self, window_cache=None) -> bool:
        """Precompute 8-byte storage-offset eligibility outside torch.compile tracing.

        ``Tensor.storage_offset()`` cannot be traced under ``torch.compile(fullgraph=True)``.
        ``self.window`` is a persistent pool buffer and runtime ``window_cache`` buffers are
        either fresh ``torch.empty(..., N * 528)`` allocations or 528B-strided layer slices
        (``528 == 66 * 8``), so checking storage offsets at construction time keeps the
        vectorized ``_commit_window_i64`` fast path active during AOT forward capture.
        """
        cache = getattr(self, "window_cache", None) if window_cache is None else window_cache
        aligned = (
            self.window.storage_offset() % 8 == 0
            and (cache is None or cache.storage_offset() % 8 == 0)
        )
        self._commit_window_i64_aligned = bool(aligned)
        return self._commit_window_i64_aligned

    def commit(self, counts, records, metadata):
        window_cache, _ = records
        requests = metadata.starts.numel()
        if requests > 0:
            staged_query_slots = window_cache.shape[1] // 528 - 128
            max_commit = min(128, staged_query_slots) if staged_query_slots > 0 else 128
            use_pdl = _supports_pdl(self.window.device)
            window_aligned = getattr(self, "_commit_window_i64_aligned", None)
            if window_aligned is None:
                window_aligned = (
                    False
                    if torch.compiler.is_compiling()
                    else (
                        self.window.storage_offset() % 8 == 0
                        and window_cache.storage_offset() % 8 == 0
                    )
                )
            elif not torch.compiler.is_compiling():
                window_aligned = (
                    window_aligned
                    and self.window.storage_offset() % 8 == 0
                    and window_cache.storage_offset() % 8 == 0
                )
            if (
                window_aligned
                and self.window.stride(1) == 1
                and window_cache.stride(1) == 1
                and self.window.stride(0) % 8 == 0
                and window_cache.stride(0) % 8 == 0
                and self.window.shape[1] % 8 == 0
                and window_cache.shape[1] % 8 == 0
            ):
                kernel = _commit_window_i64_pdl if use_pdl else _commit_window_i64
                launch_kwargs = {"num_warps": 2, "launch_pdl": True} if use_pdl else {"num_warps": 2}
                torch.library.wrap_triton(kernel)[(max_commit, requests)](
                    window_cache.view(torch.int64),
                    self.window.view(torch.int64),
                    metadata.state_rows,
                    metadata.starts,
                    counts,
                    self.window.stride(0) // 8,
                    window_cache.stride(0) // 8,
                    **launch_kwargs,
                )
            else:
                kernel = _commit_window_pdl if use_pdl else _commit_window
                launch_kwargs = {"num_warps": 4, "launch_pdl": True} if use_pdl else {"num_warps": 4}
                torch.library.wrap_triton(kernel)[(max_commit, requests)](
                    window_cache,
                    self.window,
                    metadata.state_rows,
                    metadata.starts,
                    counts,
                    self.window.stride(0),
                    window_cache.stride(0),
                    1024,
                    **launch_kwargs,
                )
        self.commit_pending(counts, records, metadata)

    def commit_pending(self, counts, records, metadata):
        if self.mode == "verify" and self.global_kv is not None:
            self.global_kv.compressor.commit(counts, records[1], metadata)

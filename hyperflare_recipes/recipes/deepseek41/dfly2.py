# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native HyperFlare DFly2-B6 drafter sharing target KV windows and sparse indices.

Key speed optimizations:
- Zero draft KV cache and zero prefill context GEMMs: `PreparedDFly2Context` saves
  only the 3x512 int32 target indexer selections (6 KiB/slot) for layers 28, 32, 36.
- Backbone layers reuse `PreparedLayer` (mHC, MXFP4 MoE, shared-expert overlap,
  compressed MLA over `pool.window(28/32/36)` + `layer20.latent_page`).
- Correction pre-splits `[h_norm; e_norm]` projections into two fused stacked matrices:
  `h_proj` runs ONCE batched across all `B * 6` block slots before the sequential loop,
  cutting weight bandwidth in the serial loop by 2x and GEMM launches by 5x.
- Slot 0 and slot 1 share the anchor's `e_proj` output (zero extra GEMM for slot 0).
- Fused Triton kernels combine SwiGLU, q_norm, kv_norm+RoPE, and gated causal
  intra-block attention + context sum; SwiGLU down_proj and attentive wo_b share
  one single fused-addend TP AllReduce per slot.
"""

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.attention_output import PreparedGroupedOutputProjection
from hyperflare_recipes.components.compressed_mla import PreparedCompressedMLA
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.rms_norm import PreparedPairedRMSNorm, PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import (
    PreparedVocabularyProjection,
    draft_head_activation_mode,
)
from hyperflare_recipes.components.collectives import PreparedAllReduce
from ignition.components.state import gather_rows, gather_rows_three, save_hidden
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

from .attention import AttentionIndices, PreparedBF16GroupedOutputProjection, Rotary, _supports_pdl
from .decoder import PreparedLayer
from .mhc_stream_init import init_mhc_streams
from .dfly2_templates import (
    declaration_role_for_template,
    pack_dfly2_prep_templates,
    plan_dfly2_prep_templates,
)


def _prep_template(templates, role, shape, device, *, examples=None):
    """Return a packed preparation template, else a shared declaration or fallback BF16 tensor."""
    if templates is not None and role in templates:
        return templates[role]
    if examples is not None:
        return _planning_template(
            examples, declaration_role_for_template(role), shape, torch.bfloat16, device
        )
    return torch.zeros(shape, dtype=torch.bfloat16, device=device)


def _planning_template(examples, role, shape, dtype, device, *, fill=None):
    """Route DFly2 planning templates through shared declarations when provided.

    ``examples is None`` keeps the historical standalone raw-tensor behavior for
    direct constructor callers in tests and ad-hoc preparation.
    """
    if examples is not None:
        tensor = declaration_tensor(examples, role, shape, dtype, device)
        return tensor if fill is None else tensor.fill_(fill)
    if fill is None:
        return torch.zeros(shape, dtype=dtype, device=device)
    return torch.full(shape, fill, dtype=dtype, device=device)


@triton.jit
def _corr_block_key0_kernel(
    H_PROJ,
    E_PROJ,
    KV_NORM_W,
    ANGLES,
    OUT_BK,
    H_ROW_STRIDE,
    E_ROW_STRIDE,
    KV_OFFSET: tl.constexpr,
    EPS: tl.constexpr,
):
    """Compute slot-0 block key: apply_rope(RMSNorm(h_kv[0] + e_kv[anchor], kv_norm), angles[0])."""
    b = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, 512)
    h_base = H_PROJ + b * H_ROW_STRIDE + KV_OFFSET
    e_base = E_PROJ + b * E_ROW_STRIDE + KV_OFFSET
    x = tl.load(h_base + c).to(tl.float32) + tl.load(e_base + c).to(tl.float32)
    w = tl.load(KV_NORM_W + c).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / 512.0 + EPS)
    normed = (x * inv * w).to(tl.bfloat16)
    tl.store(OUT_BK + b * 512 + c, normed, mask=c < 448)
    pair = tl.arange(0, 32)
    xa = (tl.load(h_base + 448 + 2 * pair).to(tl.float32) + tl.load(e_base + 448 + 2 * pair).to(tl.float32))
    xb = (tl.load(h_base + 448 + 2 * pair + 1).to(tl.float32) + tl.load(e_base + 448 + 2 * pair + 1).to(tl.float32))
    wa = tl.load(KV_NORM_W + 448 + 2 * pair).to(tl.float32)
    wb = tl.load(KV_NORM_W + 448 + 2 * pair + 1).to(tl.float32)
    a = (xa * inv * wa).to(tl.bfloat16).to(tl.float32)
    bv = (xb * inv * wb).to(tl.bfloat16).to(tl.float32)
    cos = tl.load(ANGLES + b * 64 + pair)
    sin = tl.load(ANGLES + b * 64 + 32 + pair)
    tl.store(OUT_BK + b * 512 + 448 + 2 * pair, (a * cos - bv * sin).to(tl.bfloat16))
    tl.store(OUT_BK + b * 512 + 448 + 2 * pair + 1, (a * sin + bv * cos).to(tl.bfloat16))


@triton.jit
def _corr_combine_step_kernel(
    H_PROJ,
    E_PROJ,
    Q_NORM_W,
    KV_NORM_W,
    ANGLES,
    OUT_SWIGLU,
    OUT_Q_LOW,
    OUT_BK,
    OUT_GATE_RAW,
    H_ROW_STRIDE,
    E_ROW_STRIDE,
    INTER: tl.constexpr,
    INTER_PAD: tl.constexpr,
    HEADS: tl.constexpr,
    HEADS_PAD: tl.constexpr,
    EPS: tl.constexpr,
):
    """Fuse h_proj + e_proj into SwiGLU(gate, up), RMSNorm(q_in), RoPE(RMSNorm(kv_in)), and block_gate_raw."""
    b = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    h_base = H_PROJ + b * H_ROW_STRIDE
    e_base = E_PROJ + b * E_ROW_STRIDE
    if task == 0:
        c = tl.arange(0, INTER_PAD)
        m = c < INTER
        g = (tl.load(h_base + c, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
             + tl.load(e_base + c, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32))
        u = (tl.load(h_base + INTER + c, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
             + tl.load(e_base + INTER + c, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32))
        # Match PyTorch BF16 linear sum -> silu(g_bf16) * u_bf16
        g_bf = g.to(tl.bfloat16).to(tl.float32)
        u_bf = u.to(tl.bfloat16).to(tl.float32)
        silu_g = (g_bf * tl.sigmoid(g_bf)).to(tl.bfloat16).to(tl.float32)
        tl.store(OUT_SWIGLU + b * INTER + c, (silu_g * u_bf).to(tl.bfloat16), mask=m)
    elif task == 1:
        qc = tl.arange(0, 2048)
        qm = qc < 1280
        off = 2 * INTER
        qx = (tl.load(h_base + off + qc, mask=qm, other=0.0).to(tl.float32)
              + tl.load(e_base + off + qc, mask=qm, other=0.0).to(tl.float32))
        qw = tl.load(Q_NORM_W + qc, mask=qm, other=0.0).to(tl.float32)
        qinv = tl.rsqrt(tl.sum(qx * qx, 0) / 1280.0 + EPS)
        tl.store(OUT_Q_LOW + b * 1280 + qc, (qx * qinv * qw).to(tl.bfloat16), mask=qm)
    elif task == 2:
        kc = tl.arange(0, 512)
        off = 2 * INTER + 1280
        kx = (tl.load(h_base + off + kc).to(tl.float32)
              + tl.load(e_base + off + kc).to(tl.float32))
        kw = tl.load(KV_NORM_W + kc).to(tl.float32)
        kinv = tl.rsqrt(tl.sum(kx * kx, 0) / 512.0 + EPS)
        tl.store(OUT_BK + b * 512 + kc, (kx * kinv * kw).to(tl.bfloat16), mask=kc < 448)
        pair = tl.arange(0, 32)
        xa = (tl.load(h_base + off + 448 + 2 * pair).to(tl.float32)
              + tl.load(e_base + off + 448 + 2 * pair).to(tl.float32))
        xb = (tl.load(h_base + off + 448 + 2 * pair + 1).to(tl.float32)
              + tl.load(e_base + off + 448 + 2 * pair + 1).to(tl.float32))
        wa = tl.load(KV_NORM_W + 448 + 2 * pair).to(tl.float32)
        wb = tl.load(KV_NORM_W + 448 + 2 * pair + 1).to(tl.float32)
        a = (xa * kinv * wa).to(tl.bfloat16).to(tl.float32)
        bv = (xb * kinv * wb).to(tl.bfloat16).to(tl.float32)
        cos = tl.load(ANGLES + b * 64 + pair)
        sin = tl.load(ANGLES + b * 64 + 32 + pair)
        tl.store(OUT_BK + b * 512 + 448 + 2 * pair, (a * cos - bv * sin).to(tl.bfloat16))
        tl.store(OUT_BK + b * 512 + 448 + 2 * pair + 1, (a * sin + bv * cos).to(tl.bfloat16))
    else:
        hc = tl.arange(0, HEADS_PAD)
        hm = hc < HEADS
        off = 2 * INTER + 1280 + 512
        bg = (tl.load(h_base + off + hc, mask=hm, other=0.0).to(tl.float32)
              + tl.load(e_base + off + hc, mask=hm, other=0.0).to(tl.float32))
        tl.store(OUT_GATE_RAW + b * HEADS + hc, bg, mask=hm)


@triton.jit
def _gated_block_attn_add_kernel(
    Q,
    BLOCK_KEYS,
    READ_CTX,
    REL_BIAS,
    BLOCK_SINK,
    GATE_RAW,
    GATE_BIAS,
    STARTS,
    OUT,
    HEADS: tl.constexpr,
    BIAS_STRIDE: tl.constexpr,
    STEP: tl.constexpr,
):
    """Fused FP32 gated causal intra-block attention over slots 0..STEP plus context read."""
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 512)
    q = tl.load(Q + (b * HEADS + h) * 512 + d).to(tl.float32)
    scale = 0.04419417382415922  # 512 ** -0.5

    # Online log-sum-exp over keys j = 0..STEP plus block_sink
    sink = tl.load(BLOCK_SINK + h).to(tl.float32)
    running_max = sink
    running_sum = tl.full((), 1.0, tl.float32)  # exp(sink - sink)
    acc = tl.zeros((512,), dtype=tl.float32)

    for j in tl.static_range(STEP + 1):
        key = tl.load(BLOCK_KEYS + (b * (STEP + 1) + j) * 512 + d).to(tl.float32)
        dot = tl.sum(q * key, 0) * scale
        bias = tl.load(REL_BIAS + h * BIAS_STRIDE + (STEP - j)).to(tl.float32)
        logit = dot + bias
        new_max = tl.maximum(running_max, logit)
        alpha = tl.exp(running_max - new_max)
        w = tl.exp(logit - new_max)
        running_sum = running_sum * alpha + w
        acc = acc * alpha + w * key
        running_max = new_max

    read_blk = acc / running_sum
    gate_in = tl.load(GATE_RAW + b * HEADS + h).to(tl.float32) + tl.load(GATE_BIAS + h * BIAS_STRIDE + STEP).to(tl.float32)
    # tanh(x) = 2 * sigmoid(2x) - 1
    gate = 2.0 * tl.sigmoid(2.0 * gate_in) - 1.0
    has_ctx = tl.load(STARTS + b) > 0
    ctx = tl.where(has_ctx, tl.load(READ_CTX + (b * HEADS + h) * 512 + d).to(tl.float32), 0.0)
    total = (ctx + read_blk * gate).to(tl.bfloat16)
    tl.store(OUT + (b * HEADS + h) * 512 + d, total)


@triton.jit(do_not_specialize=("aux_rows", "aux_s0", "aux_s1", "d0s", "d1s", "d2s", "dest_rows"))
def _save_dfly2_draft_indices_kernel(
    Aux,
    Counts,
    StateRows,
    QueryStartLoc,
    LastIndices,
    Dest0,
    Dest1,
    Dest2,
    aux_rows,
    aux_s0,
    aux_s1,
    d0s,
    d1s,
    d2s,
    dest_rows,
    MODE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Save 3 target draft-index layers into continuation pool rows in one launch."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    ordinal = tl.program_id(1)
    count = tl.load(Counts + row).to(tl.int64)
    dest_rows64 = tl.full((), 0, tl.int64) + dest_rows
    if count > 0:
        slot = tl.load(StateRows + row).to(tl.int64)
        if (slot > 0) & (slot < dest_rows64):
            aux_rows64 = tl.full((), 0, tl.int64) + aux_rows
            if MODE == 0:
                qsl = tl.load(QueryStartLoc + row).to(tl.int64)
                src_row = tl.minimum(tl.maximum(qsl + count - 1, 0), aux_rows64 - 1)
            elif MODE == 1:
                kept = tl.minimum(count, aux_rows64)
                src_row = tl.maximum(kept - 1, 0)
            else:
                src_row = tl.minimum(tl.maximum(tl.load(LastIndices + row).to(tl.int64), 0), aux_rows64 - 1)
            aux_s0_64 = tl.full((), 0, tl.int64) + aux_s0
            aux_s1_64 = tl.full((), 0, tl.int64) + aux_s1
            cols = tl.arange(0, BLOCK).to(tl.int64)
            src_ptr = Aux + src_row * aux_s0_64 + ordinal.to(tl.int64) * aux_s1_64 + cols
            if WIDTH == BLOCK:
                vals = tl.load(src_ptr, eviction_policy="evict_first")
                if ordinal == 0:
                    d0s64 = tl.full((), 0, tl.int64) + d0s
                    tl.store(Dest0 + slot * d0s64 + cols, vals)
                elif ordinal == 1:
                    d1s64 = tl.full((), 0, tl.int64) + d1s
                    tl.store(Dest1 + slot * d1s64 + cols, vals)
                else:
                    d2s64 = tl.full((), 0, tl.int64) + d2s
                    tl.store(Dest2 + slot * d2s64 + cols, vals)
            else:
                mask = cols < WIDTH
                vals = tl.load(src_ptr, mask=mask, eviction_policy="evict_first")
                if ordinal == 0:
                    d0s64 = tl.full((), 0, tl.int64) + d0s
                    tl.store(Dest0 + slot * d0s64 + cols, vals, mask=mask)
                elif ordinal == 1:
                    d1s64 = tl.full((), 0, tl.int64) + d1s
                    tl.store(Dest1 + slot * d1s64 + cols, vals, mask=mask)
                else:
                    d2s64 = tl.full((), 0, tl.int64) + d2s
                    tl.store(Dest2 + slot * d2s64 + cols, vals, mask=mask)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _can_fuse_save_dfly2_draft_indices(
    auxiliary,
    counts,
    state_rows,
    dests,
    *,
    query_start_loc=None,
    last_indices=None,
) -> bool:
    if len(dests) != 3:
        return False
    dest0, dest1, dest2 = dests
    if not dest0.is_cuda:
        return False
    device = dest0.device
    for tensor in (auxiliary, counts, state_rows, dest1, dest2):
        if tensor.device != device:
            return False
    if auxiliary is dest0 or auxiliary is dest1 or auxiliary is dest2:
        return False
    if auxiliary.ndim != 3:
        return False
    aux_rows, layers, width = int(auxiliary.shape[0]), int(auxiliary.shape[1]), int(auxiliary.shape[2])
    if aux_rows <= 0 or layers != 3 or not (0 < width <= 2048):
        return False
    if auxiliary.stride(2) != 1 or auxiliary.stride(1) < 1 or auxiliary.stride(0) < 1:
        return False
    if counts.ndim != 1 or state_rows.ndim != 1:
        return False
    rows = int(counts.shape[0])
    if rows <= 0 or state_rows.shape[0] != rows:
        return False
    if not (counts.is_contiguous() and counts.dtype in (torch.int32, torch.int64)):
        return False
    if not (state_rows.is_contiguous() and state_rows.dtype in (torch.int32, torch.int64)):
        return False
    dest_rows = int(dest0.shape[0])
    if dest_rows <= 0:
        return False
    for dest in dests:
        if (
            dest.ndim != 2
            or int(dest.shape[0]) != dest_rows
            or int(dest.shape[1]) != width
            or dest.dtype != auxiliary.dtype
            or dest.stride(1) != 1
            or dest.stride(0) < width
        ):
            return False
    if query_start_loc is not None:
        if not (
            query_start_loc.device == device
            and query_start_loc.ndim == 1
            and query_start_loc.shape[0] >= rows
            and query_start_loc.is_contiguous()
            and query_start_loc.dtype in (torch.int32, torch.int64)
        ):
            return False
    if last_indices is not None:
        if not (
            last_indices.device == device
            and last_indices.ndim == 1
            and last_indices.shape[0] == rows
            and last_indices.is_contiguous()
            and last_indices.dtype in (torch.int32, torch.int64)
        ):
            return False
    return True


@triton.jit(do_not_specialize=("batch", "hidden", "emb_s0", "fused_s0", "out_s0"))
def _apply_dfly2_slot0_and_idx_lengths_kernel(
    Embedding,
    Fused,
    MtpGate,
    Positions,
    Requests,
    Starts,
    OutEmbedding,
    IdxLengthsOut,
    batch,
    hidden,
    emb_s0,
    fused_s0,
    out_s0,
    GATE_PER_CHANNEL: tl.constexpr,
    BLOCK_H: tl.constexpr = 1024,
    USE_PDL: tl.constexpr = False,
):
    """Apply slot-0 MTPFusion residual gate and compute per-token draft index lengths in one launch."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    tok = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    batch64 = tl.full((), 0, tl.int64) + batch
    hidden64 = tl.full((), 0, tl.int64) + hidden
    emb_s0_64 = tl.full((), 0, tl.int64) + emb_s0
    fused_s0_64 = tl.full((), 0, tl.int64) + fused_s0
    out_s0_64 = tl.full((), 0, tl.int64) + out_s0
    cols = col_block * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    in_h = cols < hidden64
    pos = tl.load(Positions + tok).to(tl.int64)
    req = tl.load(Requests + tok).to(tl.int64)
    req_safe = tl.minimum(tl.maximum(req, 0), batch64 - 1)
    start = tl.load(Starts + req_safe).to(tl.int64)
    if col_block == 0:
        idx_len = tl.where(pos >= 0, tl.minimum(start, 512), 0).to(tl.int32)
        tl.store(IdxLengthsOut + tok, idx_len)
    emb = tl.load(Embedding + tok * emb_s0_64 + cols, mask=in_h, other=0.0)
    is_slot0 = (pos >= 0) & (pos == start) & (start > 0)
    if is_slot0:
        if GATE_PER_CHANNEL:
            gate = tl.load(MtpGate + cols, mask=in_h, other=0.0).to(Fused.dtype.element_ty)
        else:
            gate = tl.load(MtpGate).to(Fused.dtype.element_ty)
        f = tl.load(Fused + req_safe * fused_s0_64 + cols, mask=in_h, other=0.0)
        delta = (gate.to(tl.float32) * f.to(tl.float32)).to(Fused.dtype.element_ty)
        out = (emb.to(tl.float32) + delta.to(tl.float32)).to(OutEmbedding.dtype.element_ty)
        tl.store(OutEmbedding + tok * out_s0_64 + cols, out, mask=in_h)
    else:
        tl.store(OutEmbedding + tok * out_s0_64 + cols, emb, mask=in_h)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _can_fuse_dfly2_slot0_and_idx_lengths(embedding, fused, mtp_gate, metadata) -> bool:
    if not embedding.is_cuda:
        return False
    device = embedding.device
    positions = metadata.positions
    requests = metadata.requests
    starts = metadata.starts
    for tensor in (fused, mtp_gate, positions, requests, starts):
        if tensor.device != device:
            return False
    if embedding.ndim != 2 or fused.ndim != 2:
        return False
    tokens, hidden = int(embedding.shape[0]), int(embedding.shape[1])
    batch = int(fused.shape[0])
    if tokens <= 0 or batch <= 0 or hidden <= 0 or int(fused.shape[1]) != hidden:
        return False
    if embedding.stride(1) != 1 or fused.stride(1) != 1:
        return False
    if embedding.dtype != fused.dtype or embedding.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if mtp_gate.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if mtp_gate.numel() == 1:
        if not mtp_gate.is_contiguous():
            return False
    elif mtp_gate.ndim == 1 and int(mtp_gate.shape[0]) == hidden and mtp_gate.is_contiguous():
        pass
    else:
        return False
    if not (positions.ndim == 1 and positions.shape[0] == tokens and positions.is_contiguous() and positions.dtype in (torch.int32, torch.int64)):
        return False
    if not (requests.ndim == 1 and requests.shape[0] == tokens and requests.is_contiguous() and requests.dtype in (torch.int32, torch.int64)):
        return False
    if not (starts.ndim == 1 and starts.shape[0] == batch and starts.is_contiguous() and starts.dtype in (torch.int32, torch.int64)):
        return False
    return True


def _apply_dfly2_slot0_and_idx_lengths(embedding, fused, mtp_gate, metadata):
    if _can_fuse_dfly2_slot0_and_idx_lengths(embedding, fused, mtp_gate, metadata):
        device = embedding.device
        tokens, hidden = int(embedding.shape[0]), int(embedding.shape[1])
        batch = int(fused.shape[0])
        out_embedding = torch.empty_like(embedding)
        idx_lengths_tok = torch.empty((tokens,), dtype=torch.int32, device=device)
        gate_per_channel = mtp_gate.numel() > 1
        block_h = 1024
        use_pdl = _supports_pdl(device)
        launch_kwargs = (
            {"num_warps": 4, "enable_fp_fusion": False, "USE_PDL": True, "launch_pdl": True}
            if use_pdl
            else {"num_warps": 4, "enable_fp_fusion": False, "USE_PDL": False}
        )
        torch.library.wrap_triton(_apply_dfly2_slot0_and_idx_lengths_kernel)[(tokens, triton.cdiv(hidden, block_h))](
            embedding,
            fused,
            mtp_gate,
            metadata.positions,
            metadata.requests,
            metadata.starts,
            out_embedding,
            idx_lengths_tok,
            batch,
            hidden,
            embedding.stride(0),
            fused.stride(0),
            out_embedding.stride(0),
            GATE_PER_CHANNEL=gate_per_channel,
            BLOCK_H=block_h,
            **launch_kwargs,
        )
        return out_embedding, idx_lengths_tok
    delta_slot0 = mtp_gate.to(fused.dtype) * fused
    is_slot0 = (
        (metadata.positions >= 0)
        & (metadata.positions == metadata.starts[metadata.requests])
        & (metadata.starts[metadata.requests] > 0)
    )
    out_embedding = torch.where(is_slot0[:, None], embedding + delta_slot0[metadata.requests], embedding)
    live = metadata.positions >= 0
    idx_lengths_tok = torch.where(live, metadata.starts[metadata.requests].clamp(max=512), 0).to(torch.int32)
    return out_embedding, idx_lengths_tok


@triton.jit
def _build_dfly2_corr_context_kernel(
    Lengths,
    Starts,
    StateRows,
    CorrWIdx,
    CtxSwaLen,
    CorrILen,
    StartsMasked,
    USE_PDL: tl.constexpr = False,
):
    """Build AttentiveCorrection SWA ring-buffer indices and masked context lengths in one launch."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    active = tl.load(Lengths + row).to(tl.int64) > 0
    start = tl.load(Starts + row).to(tl.int64)
    state_row = tl.load(StateRows + row).to(tl.int64)
    swa_len = tl.where(active, tl.minimum(start, 128), 0).to(tl.int32)
    i_len = tl.where(active, tl.minimum(start, 512), 0).to(tl.int32)
    s_masked = tl.where(active, start, 0).to(StartsMasked.dtype.element_ty)
    tl.store(CtxSwaLen + row, swa_len)
    tl.store(CorrILen + row, i_len)
    tl.store(StartsMasked + row, s_masked)
    offs = tl.arange(0, 128).to(tl.int64)
    left = tl.maximum(start - 128, 0)
    ring_pos = (left + offs) & 127
    raw_widx = (state_row * 128 + ring_pos).to(tl.int32)
    widx = tl.where(offs < swa_len.to(tl.int64), raw_widx, tl.full((), -1, tl.int32))
    tl.store(CorrWIdx + row * 128 + offs, widx)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _can_fuse_dfly2_corr_context(metadata) -> bool:
    lengths = metadata.lengths
    starts = metadata.starts
    state_rows = metadata.state_rows
    if not lengths.is_cuda:
        return False
    device = lengths.device
    if starts.device != device or state_rows.device != device:
        return False
    if lengths.ndim != 1 or starts.ndim != 1 or state_rows.ndim != 1:
        return False
    batch = int(starts.shape[0])
    if batch <= 0 or lengths.shape[0] != batch or state_rows.shape[0] != batch:
        return False
    for tensor in (lengths, starts, state_rows):
        if not (tensor.is_contiguous() and tensor.dtype in (torch.int32, torch.int64)):
            return False
    return True


def _build_dfly2_corr_context(metadata, window_offsets):
    if _can_fuse_dfly2_corr_context(metadata):
        device = metadata.starts.device
        batch = int(metadata.starts.shape[0])
        corr_w_idx = torch.empty((batch, 128), dtype=torch.int32, device=device)
        ctx_swa_len = torch.empty((batch,), dtype=torch.int32, device=device)
        corr_i_len = torch.empty((batch,), dtype=torch.int32, device=device)
        starts_masked = torch.empty_like(metadata.starts)
        use_pdl = _supports_pdl(device)
        launch_kwargs = (
            {"num_warps": 4, "USE_PDL": True, "launch_pdl": True}
            if use_pdl
            else {"num_warps": 4, "USE_PDL": False}
        )
        torch.library.wrap_triton(_build_dfly2_corr_context_kernel)[(batch,)](
            metadata.lengths,
            metadata.starts,
            metadata.state_rows,
            corr_w_idx,
            ctx_swa_len,
            corr_i_len,
            starts_masked,
            **launch_kwargs,
        )
        return corr_w_idx, ctx_swa_len, corr_i_len, starts_masked
    active = metadata.lengths > 0
    ctx_swa_len = torch.where(active, metadata.starts.clamp(max=128), 0).to(torch.int32)
    left = (metadata.starts - 128).clamp_min(0)
    ring_pos = (left[:, None] + window_offsets[None, :]) % 128
    raw_widx = (metadata.state_rows[:, None] * 128 + ring_pos).to(torch.int32)
    corr_w_idx = torch.where(window_offsets[None, :] < ctx_swa_len[:, None], raw_widx, -1)
    corr_i_len = torch.where(active, metadata.starts.clamp(max=512), 0).to(torch.int32)
    starts_masked = torch.where(active, metadata.starts, 0)
    return corr_w_idx, ctx_swa_len, corr_i_len, starts_masked


class PreparedDFly2Context:
    """Zero-GEMM DFly2 context updater saving target layer 28/32/36 top-512 indices."""

    def __init__(self, weights, auxiliary, metadata, pool, *, session, name, workspace, compact_prefill=False):
        del session, name, workspace
        self.pool = pool
        self.layers = len(weights.config.draft.target_index_layers)
        batch = metadata.starts.numel()
        total_rows = metadata.positions.numel()
        self.compact = (
            compact_prefill
            and total_rows > 128
            and (batch == 1 or (batch > 1 and metadata.max_query_tokens > 128))
        )
        expected_tokens = 128 if batch == 1 else min(total_rows, batch * 128)
        if self.compact and auxiliary.shape[0] != expected_tokens:
            raise ValueError(
                f"compact prefill DFly2 index capture must contain the {expected_tokens}-row suffix"
            )

    def functional(self):
        return self

    def __call__(self, auxiliary, counts, metadata):
        m = metadata
        if self.layers == 3 and auxiliary.is_cuda:
            dests = (self.pool.draft_index(0), self.pool.draft_index(1), self.pool.draft_index(2))
            if not self.compact:
                if _can_fuse_save_dfly2_draft_indices(
                    auxiliary, counts, m.state_rows, dests, query_start_loc=m.query_start_loc
                ):
                    width = int(auxiliary.shape[2])
                    use_pdl = _supports_pdl(dests[0].device)
                    launch_kwargs = (
                        {"num_warps": 4, "USE_PDL": True, "launch_pdl": True}
                        if use_pdl
                        else {"num_warps": 4, "USE_PDL": False}
                    )
                    torch.library.wrap_triton(_save_dfly2_draft_indices_kernel)[(int(counts.shape[0]), 3)](
                        auxiliary, counts, m.state_rows, m.query_start_loc, counts,
                        dests[0], dests[1], dests[2],
                        int(auxiliary.shape[0]), auxiliary.stride(0), auxiliary.stride(1),
                        dests[0].stride(0), dests[1].stride(0), dests[2].stride(0),
                        int(dests[0].shape[0]),
                        MODE=0, WIDTH=width, BLOCK=max(16, triton.next_power_of_2(width)),
                        **launch_kwargs,
                    )
                    return
            elif m.starts.numel() == 1 and int(counts.shape[0]) == 1:
                if _can_fuse_save_dfly2_draft_indices(auxiliary, counts, m.state_rows, dests):
                    width = int(auxiliary.shape[2])
                    use_pdl = _supports_pdl(dests[0].device)
                    launch_kwargs = (
                        {"num_warps": 4, "USE_PDL": True, "launch_pdl": True}
                        if use_pdl
                        else {"num_warps": 4, "USE_PDL": False}
                    )
                    torch.library.wrap_triton(_save_dfly2_draft_indices_kernel)[(1, 3)](
                        auxiliary, counts, m.state_rows, counts, counts,
                        dests[0], dests[1], dests[2],
                        int(auxiliary.shape[0]), auxiliary.stride(0), auxiliary.stride(1),
                        dests[0].stride(0), dests[1].stride(0), dests[2].stride(0),
                        int(dests[0].shape[0]),
                        MODE=1, WIDTH=width, BLOCK=max(16, triton.next_power_of_2(width)),
                        **launch_kwargs,
                    )
                    return
            elif _can_fuse_save_dfly2_draft_indices(auxiliary, counts, m.state_rows, dests):
                kept = counts.long().clamp(0, 128)
                out_ends = kept.cumsum(0)
                last = torch.where(kept > 0, (out_ends - 1).clamp(0, auxiliary.shape[0] - 1), 0)
                width = int(auxiliary.shape[2])
                use_pdl = _supports_pdl(dests[0].device)
                launch_kwargs = (
                    {"num_warps": 4, "USE_PDL": True, "launch_pdl": True}
                    if use_pdl
                    else {"num_warps": 4, "USE_PDL": False}
                )
                torch.library.wrap_triton(_save_dfly2_draft_indices_kernel)[(int(counts.shape[0]), 3)](
                    auxiliary, counts, m.state_rows, counts, last,
                    dests[0], dests[1], dests[2],
                    int(auxiliary.shape[0]), auxiliary.stride(0), auxiliary.stride(1),
                    dests[0].stride(0), dests[1].stride(0), dests[2].stride(0),
                    int(dests[0].shape[0]),
                    MODE=2, WIDTH=width, BLOCK=max(16, triton.next_power_of_2(width)),
                    **launch_kwargs,
                )
                return
        if self.compact:
            if m.starts.numel() == 1:
                kept = counts[0].long().clamp(max=auxiliary.shape[0])
                last = (kept - 1).clamp_min(0).view(1)
            else:
                kept = counts.long().clamp(0, 128)
                out_ends = kept.cumsum(0)
                last = torch.where(kept > 0, (out_ends - 1).clamp(0, auxiliary.shape[0] - 1), 0)
        else:
            last = (m.query_start_loc[:-1] + counts - 1).long().clamp(0, auxiliary.shape[0] - 1)
        active = counts > 0
        for ordinal in range(self.layers):
            save_hidden(auxiliary[last, ordinal, :], self.pool.draft_index(ordinal), m.state_rows, active)


class PreparedDFly2Correction:
    """Sequential HiddenStatesCorrection + DSV41AttentiveCorrection implementing PreparedParallelDraftRound.recurrent."""

    def __init__(
        self,
        weights,
        batch,
        blocks,
        pool,
        rotary,
        *,
        runtime,
        coordinator,
        session,
        name,
        workspace,
        mla_compute_mode="bf16",
        examples=None,
        templates=None,
    ):
        c = weights.draft.correction
        text = weights.config.text
        device = weights.embedding.device
        self.batch = batch
        self.eps = text["rms_norm_eps"]
        self.local_corr_inter = c["local_corr_inter"]
        self.inter_pad = triton.next_power_of_2(self.local_corr_inter)
        self.local_heads = c["local_heads"]
        self.heads_pad = triton.next_power_of_2(self.local_heads)
        self.fused_rows = c["fused_rows"]
        self.hidden_size = text["hidden_size"]
        self.kv_offset = 2 * self.local_corr_inter + text["q_lora_rank"]

        self.embed_norm_w = c["embed_norm"]
        self.q_norm_w = c["q_norm"]
        self.kv_norm_w = c["kv_norm"]
        self.block_sink = c["block_sink"]
        self.block_rel_bias = c["block_rel_bias"]
        self.block_gate_bias = c["block_gate_bias"]
        for t in (self.embed_norm_w, self.q_norm_w, self.kv_norm_w,
                  self.block_sink, self.block_rel_bias, self.block_gate_bias):
            record_numeric_tensor(t)

        # Single-step [B, ...] planning templates: packed BF16 views alias scratch.local_logits
        # when available (falling back to shared examples declarations), while the 7 small
        # non-BF16 roles route through shared examples declarations.
        tok_tpl = _planning_template(examples, "dfly2.correction.tokens", (batch,), torch.int64, device)
        emb_tpl = _prep_template(templates, "emb_tpl", (batch, self.hidden_size), device, examples=examples)
        enorm_tpl = _prep_template(templates, "enorm_tpl", (batch, self.hidden_size), device, examples=examples)
        eproj_tpl = _prep_template(templates, "eproj_tpl", (batch, self.fused_rows), device, examples=examples)
        swiglu_tpl = _prep_template(templates, "swiglu_tpl", (batch, self.local_corr_inter), device, examples=examples)
        qlow_tpl = _prep_template(templates, "qlow_tpl", (batch, text["q_lora_rank"]), device, examples=examples)
        q_tpl = _prep_template(templates, "q_tpl", (batch, self.local_heads, text["head_dim"]), device, examples=examples)
        out_tpl = _prep_template(templates, "out_tpl", (batch, self.local_heads, text["head_dim"]), device, examples=examples)
        partial_tpl = _prep_template(templates, "partial_tpl", (batch, self.hidden_size), device, examples=examples)
        reduced_tpl = _prep_template(templates, "reduced_tpl", (batch, self.hidden_size), device, examples=examples)
        widx_tpl = _planning_template(
            examples, "dfly2.correction.window_indices", (batch, 128), torch.int32, device, fill=-1
        )
        wlen_tpl = _planning_template(examples, "dfly2.correction.window_lengths", (batch,), torch.int32, device)
        iidx_tpl = _planning_template(
            examples, "dfly2.correction.index_indices", (batch, weights.config.draft.index_topk),
            torch.int32, device, fill=-1
        )
        ilen_tpl = _planning_template(examples, "dfly2.correction.index_lengths", (batch,), torch.int32, device)
        pt_tpl = _planning_template(examples, "dfly2.correction.page_table", (batch, blocks), torch.int32, device)

        self.token_offsets = persistent_copy(torch.arange(batch, dtype=torch.int64, device=device))
        record_numeric_tensor(self.token_offsets)
        angles_tpl = _planning_template(examples, "dfly2.correction.angles", (batch, 64), torch.float32, device)

        self.embed = PreparedEmbedding(
            weights.embedding, tok_tpl, emb_tpl, session=session, name=name + ".embed"
        ).functional(session=session, dynamic_inputs=True)
        self.embed_norm = PreparedRMSNorm(
            emb_tpl, self.embed_norm_w, enorm_tpl, eps=self.eps, session=session, name=name + ".embed_norm"
        ).functional()
        self.e_proj = prepare_projection(
            enorm_tpl, c["e_proj"], eproj_tpl, session=session, name=name + ".e_proj", workspace=workspace
        ).functional(session=session)
        self.down_proj = prepare_projection(
            swiglu_tpl, c["down_proj"], partial_tpl, session=session, name=name + ".down_proj", workspace=workspace
        ).functional(session=session)
        self.wq_b = prepare_projection(
            qlow_tpl, c["wq_b"], q_tpl.view(batch, -1), session=session, name=name + ".wq_b", workspace=workspace
        ).functional(session=session)

        tgt_layer = weights.config.draft.target_kv_layers[-1]
        source_layer = weights.config.source(tgt_layer).layer
        self.corr_attn = PreparedCompressedMLA(
            q_tpl,
            pool.window(tgt_layer, draft=False),
            widx_tpl,
            wlen_tpl,
            c["attn_sink"],
            out_tpl,
            indexed=pool.pages[f"layer{source_layer}.latent_page"],
            indexed_indices=iidx_tpl,
            indexed_lengths=ilen_tpl,
            page_table=pt_tpl,
            window_page_size=128,
            indexed_page_size=128,
            mode="decode",
            decode_row_capacity=batch,
            session=session,
            name=name + ".attn",
            workspace=workspace,
            compute_mode=mla_compute_mode,
        ).functional(session=session)

        # Shared split rotary angles helper for q RoPE (and BF16 inv_rope fallback)
        from hyperflare_recipes.components.rotary import PreparedRotaryAngles
        self.rotary_helper = PreparedRotaryAngles(self.token_offsets, rotary.frequencies[True], split=True).functional()

        if isinstance(c["output"], dict):
            self.output_proj = PreparedBF16GroupedOutputProjection(
                out_tpl, c["output"], partial_tpl, session=session, name=name + ".output", angles=self.rotary_helper
            ).functional(session=session)
        else:
            self.output_proj = PreparedGroupedOutputProjection(
                out_tpl, c["output"], partial_tpl, session=session, name=name + ".output", workspace=workspace,
                inv_rope=True, heads_per_group=self.local_heads // c["output"].groups,
                nope_dim=448, rope_dim=64, positions=self.token_offsets, cos_sin_cache=angles_tpl,
            ).functional(session=session)

        self.reduce = PreparedAllReduce(
            partial_tpl, reduced_tpl, runtime=runtime, coordinator=coordinator,
            session=session, name=name + ".reduce", has_addend=True,
        ).functional(session=session)

        head = weights.head if weights.draft.draft_head is None else weights.draft.draft_head
        local_vocab = head.shape[0] if isinstance(head, torch.Tensor) else head.out_features
        local_logits_tpl = _prep_template(
            templates, "local_logits_tpl", (batch, local_vocab), device, examples=examples
        )
        self.head = PreparedVocabularyProjection(
            reduced_tpl, head, local_logits_tpl, local_logits_tpl,
            runtime=None, coordinator=coordinator, session=session,
            name=name + ".head", activation_mode=draft_head_activation_mode(head),
            workspace=workspace, gather=False,
        ).functional(session=session)

    def begin(self, context):
        del context
        return (0, ())

    def step(self, state, previous, hidden, context, base):
        del base
        step_idx, prev_keys = state
        k = step_idx + 1  # block slot 1..5
        (h_proj_all, angles_all, corr_w_idx, corr_w_len, corr_i_idx, corr_i_len, page_table, starts) = context
        b = self.batch
        dev = hidden.device

        e_norm = self.embed_norm(self.embed(token_ids=previous.contiguous()))
        e_proj = self.e_proj(e_norm)

        # Slot 0 and slot 1 share anchor's e_proj — compute block_key[0] with zero extra GEMM!
        if step_idx == 0:
            bk0 = torch.empty((b, 512), dtype=torch.bfloat16, device=dev)
            h0 = h_proj_all[:, 0, :]
            a0 = angles_all[:, 0, :].contiguous()
            torch.library.wrap_triton(_corr_block_key0_kernel)[(b,)](
                h0, e_proj, self.kv_norm_w, a0, bk0,
                h0.stride(0), e_proj.stride(0),
                KV_OFFSET=self.kv_offset, EPS=self.eps, num_warps=4,
            )
            prev_keys = (bk0,)

        hk = h_proj_all[:, k, :]
        ak = angles_all[:, k, :].contiguous()
        swiglu_inter = torch.empty((b, self.local_corr_inter), dtype=torch.bfloat16, device=dev)
        q_low = torch.empty((b, 1280), dtype=torch.bfloat16, device=dev)
        bk_k = torch.empty((b, 512), dtype=torch.bfloat16, device=dev)
        gate_raw = torch.empty((b, self.local_heads), dtype=torch.float32, device=dev)
        torch.library.wrap_triton(_corr_combine_step_kernel)[(b, 4)](
            hk, e_proj, self.q_norm_w, self.kv_norm_w, ak,
            swiglu_inter, q_low, bk_k, gate_raw,
            hk.stride(0), e_proj.stride(0),
            INTER=self.local_corr_inter, INTER_PAD=self.inter_pad,
            HEADS=self.local_heads, HEADS_PAD=self.heads_pad,
            EPS=self.eps, num_warps=4,
        )

        delta_mlp_partial = self.down_proj(swiglu_inter)

        q_k = self.wq_b(q_low).view(b, self.local_heads, 512)
        self.rotary_helper.apply(q_k, ak)
        read_ctx = self.corr_attn(
            q_k, corr_w_idx, corr_w_len,
            indexed_indices=corr_i_idx, indexed_lengths=corr_i_len, page_table=page_table,
        )

        all_keys = (*prev_keys, bk_k)
        keys_stack = torch.stack(all_keys, dim=1).contiguous()  # [B, k+1, 512]
        read_total = torch.empty_like(read_ctx)
        torch.library.wrap_triton(_gated_block_attn_add_kernel)[(b, self.local_heads)](
            q_k, keys_stack, read_ctx,
            self.block_rel_bias, self.block_sink, gate_raw, self.block_gate_bias, starts, read_total,
            HEADS=self.local_heads, BIAS_STRIDE=self.block_rel_bias.stride(0), STEP=k,
            num_warps=4,
        )

        delta_attn_partial = self.output_proj(read_total, positions=self.token_offsets, cos_sin_cache=ak)
        delta = (
            self.reduce(delta_mlp_partial, addend=delta_attn_partial)
            if getattr(self.reduce, "fused_addend", False)
            else self.reduce(delta_mlp_partial + delta_attn_partial)
        )
        h_corr = hidden + delta
        logits = self.head(h_corr)
        return (step_idx + 1, all_keys), logits


class PreparedDFly2Draft:
    """Block-parallel DFly2-B6 backbone + recurrent attentive correction."""

    recurrent_only = True

    def __init__(
        self,
        weights,
        scratch,
        metadata,
        pool,
        *,
        runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name,
        workspace,
        mla_compute_mode="bf16",
        vocabulary_parallel=False,
        examples=None,
    ):
        del vocabulary_runtime
        if not vocabulary_parallel:
            raise ValueError("DeepSeek V4.1 DFly2 draft requires vocabulary_parallel_sampling")
        self.weights, self.scratch, self.metadata, self.pool = weights, scratch, metadata, pool
        draft_cfg = weights.config.draft
        device = scratch.embedding.device
        tokens = metadata.positions.numel()
        batch = metadata.starts.numel()
        block = draft_cfg.block_size
        if tokens != batch * block:
            raise ValueError(f"DFly2 draft requires tokens == batch * {block}, got {tokens} vs {batch} * {block}")
        self.batch, self.block = batch, block
        self.eps = weights.config.text["rms_norm_eps"]
        self.hidden_size = weights.config.text["hidden_size"]
        self.target_kv_layers = draft_cfg.target_kv_layers
        correction = weights.draft.correction
        head = weights.head if weights.draft.draft_head is None else weights.draft.draft_head
        local_vocab = head.shape[0] if isinstance(head, torch.Tensor) else head.out_features
        local_logits = getattr(scratch, "local_logits", None)
        available_elements = (
            int(local_logits.numel()) if isinstance(local_logits, torch.Tensor) else 0
        )
        template_plan = plan_dfly2_prep_templates(
            batch=batch,
            tokens=tokens,
            hidden_size=self.hidden_size,
            fused_rows=correction["fused_rows"],
            local_corr_inter=correction["local_corr_inter"],
            q_lora_rank=weights.config.text["q_lora_rank"],
            local_heads=correction["local_heads"],
            head_dim=weights.config.text["head_dim"],
            local_vocab=local_vocab,
            available_elements=available_elements,
        )
        templates = pack_dfly2_prep_templates(local_logits, template_plan)

        self.embedding = PreparedEmbedding(
            weights.embedding, metadata.token_ids, scratch.embedding,
            num_rows=metadata.live_counts[:1], session=session, name=name + ".embedding",
        ).functional(session=session, dynamic_inputs=True)

        # MTPFusion on slot 0 (anchor slot)
        mf = weights.draft.mtp_fusion
        self.mtp_enorm_w = mf["enorm"]
        self.mtp_hnorm_w = mf["hnorm"]
        self.mtp_gate = mf["gate"]
        self.final_norm_w = weights.draft.norm
        self.corr_hnorm_w = weights.draft.correction["hidden_norm"]
        for t in (self.mtp_enorm_w, self.mtp_hnorm_w, self.mtp_gate, self.final_norm_w, self.corr_hnorm_w):
            record_numeric_tensor(t)
        slot0_tpl = _prep_template(templates, "slot0_tpl", (batch, self.hidden_size), device, examples=examples)
        last_hidden_tpl = _prep_template(templates, "last_hidden_tpl", (batch, self.hidden_size), device, examples=examples)
        mf_in_tpl = _prep_template(templates, "mf_in_tpl", (batch, 2 * self.hidden_size), device, examples=examples)
        mf_out_tpl = _prep_template(templates, "mf_out_tpl", (batch, self.hidden_size), device, examples=examples)
        self.mtp_norm = PreparedPairedRMSNorm(
            slot0_tpl, last_hidden_tpl, (self.mtp_enorm_w, self.mtp_hnorm_w), mf_in_tpl,
            eps=self.eps, session=session, name=name + ".mtp_norm",
        ).functional()
        self.mtp_eh_proj = prepare_projection(
            mf_in_tpl, mf["eh_proj"], mf_out_tpl,
            session=session, name=name + ".mtp_fusion", workspace=workspace,
        ).functional(session=session)

        rotary = Rotary(weights.config, device)
        page_size = 128 + metadata.max_query_tokens
        self.window_metadata = AttentionIndices(
            metadata, mode="draft", tokens=tokens, page_size=page_size, width=page_size,
        )
        self.layers = tuple(
            PreparedLayer(
                i, layer, None, scratch, metadata, pool, rotary,
                shard=weights.shard, mode="draft", runtime=runtime, coordinator=coordinator,
                session=session, name=f"{name}.layer{i}", workspace=workspace,
                carry=i > 0, defer_post=i + 1 < len(weights.draft.layers),
                mla_compute_mode=mla_compute_mode, window_metadata=self.window_metadata,
                examples=examples, dfly_target_layer=self.target_kv_layers[i],
            )
            for i, layer in enumerate(weights.draft.layers)
        )
        self.window_metadata.functional()

        # Pre-loop final norm & batched correction h_proj across all [B * 6] slots
        c = correction
        h_norm_tpl = _prep_template(templates, "h_norm_tpl", (tokens, self.hidden_size), device, examples=examples)
        h_proj_tpl = _prep_template(templates, "h_proj_tpl", (tokens, c["fused_rows"]), device, examples=examples)
        self.final_norm = PreparedRMSNorm(
            scratch.hidden, self.final_norm_w, h_norm_tpl, eps=self.eps,
            session=session, name=name + ".final_norm",
        ).functional()
        self.corr_h_norm = PreparedRMSNorm(
            scratch.hidden, self.corr_hnorm_w, h_norm_tpl, eps=self.eps,
            session=session, name=name + ".corr.hidden_norm",
        ).functional()
        self.corr_h_proj = prepare_projection(
            h_norm_tpl, c["h_proj"], h_proj_tpl,
            session=session, name=name + ".corr.h_proj", workspace=workspace,
        ).functional(session=session)

        self.recurrent = PreparedDFly2Correction(
            weights, batch, metadata.page_table.shape[1], pool, rotary,
            runtime=runtime, coordinator=coordinator, session=session,
            name=name + ".corr", workspace=workspace, mla_compute_mode=mla_compute_mode,
            examples=examples,
            templates=templates,
        )

        self.head_hidden_shape = (tokens, self.hidden_size)
        self.logit_shape, self.logit_dtype = tuple(scratch.logits.shape), scratch.logits.dtype
        self.local_logit_shape = (batch * (block - 1), scratch.local_logits.shape[-1])
        self.local_logit_dtype = torch.bfloat16
        self.window_offsets = persistent_copy(torch.arange(128, dtype=torch.int64, device=device))
        record_numeric_tensor(self.window_offsets)
        register_finalizer(session, self.release_outputs)

    def release_outputs(self):
        self.scratch = self.metadata = None

    def __call__(self, metadata):
        b, block = self.batch, self.block
        dev = metadata.token_ids.device
        embedding = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])

        # Slot-0 MTPFusion when starts > 0, safe under compacted Metadata.pack with inactive lanes
        slot0_pos = metadata.query_start_loc[:-1].long().clamp(0, b * block - 1)
        slot0 = embedding[slot0_pos]
        last_hidden = torch.empty((b, self.hidden_size), dtype=torch.bfloat16, device=dev)
        gather_rows(self.pool.last_hidden, metadata.state_rows, last_hidden)
        fused = self.mtp_eh_proj(self.mtp_norm(slot0, last_hidden))
        embedding, idx_lengths_tok = _apply_dfly2_slot0_and_idx_lengths(
            embedding, fused, self.mtp_gate, metadata
        )

        # Gather saved target top-512 indices for layers 28, 32, 36 in one fused kernel
        saved_per_layer = tuple(
            torch.empty((b, 512), dtype=torch.int32, device=dev) for _ in range(len(self.target_kv_layers))
        )
        if len(saved_per_layer) == 3:
            gather_rows_three(
                (self.pool.draft_index(0), self.pool.draft_index(1), self.pool.draft_index(2)),
                metadata.state_rows,
                saved_per_layer,
            )
        else:
            for ordinal, buf in enumerate(saved_per_layer):
                gather_rows(self.pool.draft_index(ordinal), metadata.state_rows, buf)

        residual, pre_mix = init_mhc_streams(embedding)
        incoming = (residual,)
        indices = self.window_metadata(metadata)
        for ordinal, layer in enumerate(self.layers):
            layer_sel = (saved_per_layer[ordinal][metadata.requests], idx_lengths_tok, None)
            incoming, pre_mix, _, _ = layer(incoming, pre_mix, metadata, indices, layer_sel)

        residual, = incoming
        samples = metadata.sample_indices
        collapsed = (residual[samples].float() * pre_mix[samples, :, None]).sum(1).bfloat16()
        h_backbone = self.final_norm(collapsed)

        # Precompute batched h_norm + h_proj for all 6 slots once before the sequential correction loop
        h_proj_all = self.corr_h_proj(self.corr_h_norm(h_backbone)).view(b, block, -1)
        angles_all = indices.angles[(True, 0)][samples].view(b, block, 64)

        # Context-only SWA window indices into pool.window(36) for AttentiveCorrection
        corr_w_idx, ctx_swa_len, corr_i_len, starts_masked = _build_dfly2_corr_context(
            metadata, self.window_offsets
        )

        recurrent_context = (
            h_proj_all,
            angles_all,
            corr_w_idx,
            ctx_swa_len,
            saved_per_layer[-1],
            corr_i_len,
            metadata.page_table,
            starts_masked,
        )
        features = {"hidden": h_backbone, "recurrent_context": recurrent_context}
        return None, None, features

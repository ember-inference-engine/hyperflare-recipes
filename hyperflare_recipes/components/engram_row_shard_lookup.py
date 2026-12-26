# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Direct row-sharded Engram FP8 lookup for DP-EP CP2/CP4 prefill (B6-204).

On DP4-EP4 context-parallel prefill (``cp4_prefill16384``, ``cp2_prefill8192``,
``coexec_cp2_prefill*``, ``cp4_terminal_prefill*``), ``ember``'s ``cp_shard.rs``
already uploads only each rank's 0..2 Zig-Zag spans (``row_shard_indices``) to
their exact offsets inside compact non-resident ``tables.inputs[layer]``.

Previously, ``PreparedEngram`` ran full-chunk ``PreparedEngramLookup`` into a
``(tokens, 6144)`` BF16 plane (``192.00 MiB/rank`` at ``T=16384``, reusing
``self.gathered[:tokens]`` when sized for ``tokens`` or else allocating
declaration tensor ``cp_ep.engram_lookup``) and then called
``torch.index_select(local, 0, self.row_shard_indices)`` into a concurrent
``(local_rows, 6144)`` BF16 tensor (``48.00 MiB/rank``, peaking at
``240.00 MiB/rank`` in Graph Capture Pool and dequantizing 75% unuploaded rows).

``PreparedRowShardEngramLookup`` waits on the exact same
``ignition.components.readiness.wait_for_readiness`` external event/barrier and
dequantizes only ``row_shard_indices`` directly into ``(local_rows, 6144)``
BF16 with 0-ULP bit-for-bit identical E4M3 x UE8M0 -> BF16 arithmetic to
``b12x.sequence.engram._kernels._lookup`` (compact non-resident scales mode,
``RESIDENT_SCALES=False``).
"""

from __future__ import annotations

try:
    import torch
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - pure-stdlib CPU cells
    torch = None
    triton = None
    tl = None


ENGRAM_HEADS = 24
ENGRAM_HEAD_DIM = 256
ENGRAM_WIDTH = ENGRAM_HEADS * ENGRAM_HEAD_DIM  # 6144
ENGRAM_SCALE_COLS = ENGRAM_HEAD_DIM // 32  # 8


def cp_engram_lookup_preseed_shape(
    *, has_engram: bool, max_cp_tokens: int, direct_row_shard_lookup: bool
) -> tuple[int, int] | None:
    """Return the ``cp_ep.engram_lookup`` declaration shape, or None when unused.

    DP-EP CP prefill routes every Engram layer with ``row_shard_indices`` through
    ``PreparedEngram``. When the installed ``EngramInputs`` satisfies the direct
    row-sharded lookup gate, that path dequantizes into the local scratch rows
    and never reads ``cp_ep.engram_lookup``; pre-seeding the full ``(tokens,
    6144)`` plane would reserve device memory for an unreferenced role. Keep the
    preseed when the gate does not hold so the fallback lookup still shares one
    declaration across the ascending CP catalog.
    """
    if not has_engram or max_cp_tokens <= 0 or direct_row_shard_lookup:
        return None
    return (int(max_cp_tokens), ENGRAM_WIDTH)


def row_shard_lookup_heads_per_cta(local_rows: int) -> int:
    """Match ``b12x.sequence.engram._impl._lookup_heads_per_cta``."""
    return 4 if int(local_rows) >= 128 else 1


def row_shard_lookup_vram_bytes(tokens: int, local_rows: int) -> dict[str, int]:
    """Exact BF16 Graph Capture Pool & HBM lookup byte accounting for a CP shard."""
    if type(tokens) is not int or type(local_rows) is not int or local_rows < 1 or local_rows > tokens:
        raise ValueError(f"invalid CP row-shard geometry tokens={tokens} local_rows={local_rows}")
    full_bf16 = tokens * ENGRAM_WIDTH * 2
    local_bf16 = local_rows * ENGRAM_WIDTH * 2
    old_peak = full_bf16 + local_bf16  # lookup_output live alongside index_select output
    new_peak = local_bf16
    fp8_scales_per_tok = ENGRAM_HEADS * (ENGRAM_HEAD_DIM + ENGRAM_SCALE_COLS)  # 6,336 B/tok
    hash_bytes_per_tok = ENGRAM_HEADS * 8  # 192 B/tok
    old_hbm_rw = tokens * (fp8_scales_per_tok + hash_bytes_per_tok + ENGRAM_WIDTH * 2) + 2 * local_bf16
    new_hbm_rw = local_rows * (fp8_scales_per_tok + hash_bytes_per_tok + ENGRAM_WIDTH * 2)
    return {
        "full_lookup_bytes": full_bf16,
        "local_lookup_bytes": local_bf16,
        "old_peak_bytes": old_peak,
        "new_peak_bytes": new_peak,
        "saved_peak_bytes": old_peak - new_peak,
        "saved_prep_decl_bytes": full_bf16,
        "old_hbm_rw_bytes": old_hbm_rw,
        "new_hbm_rw_bytes": new_hbm_rw,
        "saved_hbm_rw_bytes": old_hbm_rw - new_hbm_rw,
    }


def can_use_direct_row_shard_lookup(inputs, *, tokens: int, geometry, layer: int, device) -> bool:
    """Return True iff ``inputs`` is a real unsharded 24-head compact non-resident CUDA ``EngramInputs``."""
    if torch is None or triton is None or device is None or getattr(device, "type", None) != "cuda":
        return False
    if geometry is None:
        return False
    layer_ids = getattr(geometry, "layer_ids", None)
    num_embeddings = getattr(geometry, "num_embeddings", None)
    if layer_ids is None or num_embeddings is None or layer not in layer_ids:
        return False
    for attr in ("weights", "scales", "hashes", "ready", "timings", "interval"):
        if not hasattr(inputs, attr):
            return False
    weights, scales, hashes = inputs.weights, inputs.scales, inputs.hashes
    if not (
        isinstance(weights, torch.Tensor)
        and isinstance(scales, torch.Tensor)
        and isinstance(hashes, torch.Tensor)
    ):
        return False
    if (
        weights.device != device
        or scales.device != device
        or hashes.device != device
        or not weights.is_contiguous()
        or not scales.is_contiguous()
        or not hashes.is_contiguous()
    ):
        return False
    if (
        hashes.ndim != 2
        or hashes.shape[1] != ENGRAM_HEADS
        or hashes.shape[0] < tokens
        or hashes.dtype != torch.int64
    ):
        return False
    t_cap = int(hashes.shape[0])
    # Require exact compact non-resident scale/weight row counts (t_cap * 24) so resident
    # hash-indexed scale tables or compact-head (<24) layouts always fall back cleanly.
    if (
        weights.ndim != 2
        or weights.shape[1] != ENGRAM_HEAD_DIM
        or weights.shape[0] != t_cap * ENGRAM_HEADS
        or weights.dtype not in (torch.uint8, torch.float8_e4m3fn)
    ):
        return False
    scale_dtypes = (torch.uint8,) + (
        (torch.float8_e8m0fnu,) if hasattr(torch, "float8_e8m0fnu") else ()
    )
    if (
        scales.ndim != 2
        or scales.shape[1] != ENGRAM_SCALE_COLS
        or scales.shape[0] != t_cap * ENGRAM_HEADS
        or scales.dtype not in scale_dtypes
    ):
        return False
    return hasattr(inputs.ready, "cuda_event") and hasattr(inputs.timings, "timestamps") and hasattr(inputs.timings, "frame")


if triton is not None and tl is not None:

    @triton.jit(do_not_specialize=("prepared_tokens",))
    def _engram_row_shard_lookup_kernel(
        Weight,
        Scales,
        Hashes,
        RowIndices,
        NumTokens,
        Out,
        prepared_tokens,
        T_CAP: tl.constexpr,
        ROWS: tl.constexpr,
        HEADS_PER_CTA: tl.constexpr = 4,
        PDL: tl.constexpr = False,
    ):
        """Direct row-indexed FP8 E4M3 x UE8M0 -> BF16 Engram dequantization (0-ULP parity)."""
        out_row = tl.program_id(0)
        head_base = tl.program_id(1) * HEADS_PER_CTA
        col = tl.arange(0, 256)
        col64 = col.to(tl.int64)
        scale_col64 = (col >> 5).to(tl.int64)
        if PDL:
            tl.extra.cuda.gdc_wait()
        nt = tl.load(NumTokens).to(tl.int64)
        prep_t = tl.full((), 0, tl.int64) + prepared_tokens
        t64 = tl.load(RowIndices + out_row).to(tl.int64)
        live = (t64 >= 0) & (t64 < prep_t) & (t64 < nt) & (nt >= 0) & (nt <= T_CAP)
        out_token_base = Out + out_row.to(tl.int64) * 6144
        if not live:
            zeros = tl.zeros((256,), tl.bfloat16)
            for h_i in tl.static_range(HEADS_PER_CTA):
                head = head_base + h_i
                tl.store(out_token_base + head * 256 + col, zeros)
        else:
            hash_token_base = Hashes + t64 * 24
            for h_i in tl.static_range(HEADS_PER_CTA):
                head = head_base + h_i
                row = tl.load(hash_token_base + head).to(tl.int64)
                local = (row >= 0) & (row < ROWS)
                if not local:
                    tl.store(
                        out_token_base + head * 256 + col,
                        tl.zeros((256,), tl.bfloat16),
                    )
                else:
                    local_row = t64 * 24 + head
                    quant = tl.load(Weight + local_row * 256 + col64).to(tl.float32)
                    exponent = tl.load(Scales + local_row * 8 + scale_col64).to(tl.uint32)
                    # E8M0 byte zero is 2^-127, not floating point zero; 255 is NaN.
                    scale = (exponent << 23).to(tl.float32, bitcast=True)
                    scale = tl.where(exponent == 0, 2.0**-127, scale)
                    scale = tl.where(exponent == 255, float("nan"), scale)
                    result = (quant * scale).to(tl.bfloat16)
                    tl.store(out_token_base + head * 256 + col, result)
        if PDL:
            tl.extra.cuda.gdc_launch_dependents()


def launch_engram_row_shard_lookup(
    weights,
    scales,
    hashes,
    row_indices,
    count,
    out,
    *,
    prepared_tokens: int,
    table_rows: int,
) -> None:
    """Launch the row-sharded Engram dequant kernel (CUDA Triton) or exact CPU reference."""
    local_rows = int(row_indices.numel())
    t_cap = int(hashes.shape[0])
    prepared_tokens = int(prepared_tokens)
    table_rows = int(table_rows)
    if (
        not weights.is_contiguous()
        or not scales.is_contiguous()
        or not hashes.is_contiguous()
        or not row_indices.is_contiguous()
        or not out.is_contiguous()
    ):
        raise ValueError("row-sharded Engram lookup requires contiguous tensors")
    if out.shape != (local_rows, ENGRAM_WIDTH) or out.dtype != torch.bfloat16:
        raise ValueError(f"row-sharded Engram lookup output must be BF16 {(local_rows, ENGRAM_WIDTH)}")
    if hashes.ndim != 2 or hashes.shape[1] != ENGRAM_HEADS or prepared_tokens > t_cap or prepared_tokens < 0:
        raise ValueError("row-sharded Engram lookup hashes/prepared_tokens mismatch")
    if weights.shape[0] != t_cap * ENGRAM_HEADS or weights.shape[1] != ENGRAM_HEAD_DIM:
        raise ValueError("row-sharded Engram lookup weights shape mismatch")
    if scales.shape[0] != t_cap * ENGRAM_HEADS or scales.shape[1] != ENGRAM_SCALE_COLS:
        raise ValueError("row-sharded Engram lookup scales shape mismatch")
    if row_indices.ndim != 1 or row_indices.dtype != torch.int64:
        raise ValueError("row-sharded Engram lookup requires 1D int64 row_indices")

    w_fp8 = weights.view(torch.float8_e4m3fn) if weights.dtype == torch.uint8 else weights
    if w_fp8.dtype != torch.float8_e4m3fn:
        raise TypeError("row-sharded Engram lookup weights must be uint8 or float8_e4m3fn")
    s_u8 = scales.view(torch.uint8) if scales.dtype != torch.uint8 else scales

    if out.device.type == "cuda" and triton is not None:
        from .shortlist_topk import _supports_pdl

        heads_per_cta = row_shard_lookup_heads_per_cta(local_rows)
        use_pdl = _supports_pdl(out.device) and local_rows <= 64
        _engram_row_shard_lookup_kernel[(local_rows, ENGRAM_HEADS // heads_per_cta)](
            w_fp8,
            s_u8,
            hashes,
            row_indices,
            count,
            out,
            prepared_tokens,
            T_CAP=t_cap,
            ROWS=table_rows,
            HEADS_PER_CTA=heads_per_cta,
            PDL=use_pdl,
            num_warps=1,
            launch_pdl=use_pdl,
        )
        return

    # Deterministic bit-exact CPU reference matching b12x/sequence/engram/_kernels.py:_lookup.
    nt = int(count.reshape(-1)[0].item())
    if not (0 <= nt <= t_cap):
        out.zero_()
        return
    out_view = out.view(local_rows, ENGRAM_HEADS, ENGRAM_HEAD_DIM)
    out_view.zero_()
    idx_list = row_indices.tolist()
    for out_r, t in enumerate(idx_list):
        if 0 <= t < prepared_tokens and t < nt:
            h_row = hashes[t]
            w_tok = w_fp8[t * ENGRAM_HEADS : (t + 1) * ENGRAM_HEADS].float()
            s_tok = s_u8[t * ENGRAM_HEADS : (t + 1) * ENGRAM_HEADS].to(torch.int32)
            scale = (s_tok << 23).view(torch.float32)
            scale = torch.where(s_tok == 0, torch.full_like(scale, 2.0**-127), scale)
            scale = torch.where(s_tok == 255, torch.full_like(scale, float("nan")), scale)
            deq = (w_tok * scale.repeat_interleave(32, dim=-1)).to(torch.bfloat16)
            valid_h = (h_row >= 0) & (h_row < table_rows)
            out_view[out_r] = torch.where(valid_h[:, None], deq, torch.zeros_like(deq))


if torch is not None:

    @torch.library.custom_op(
        "flare::engram_row_shard_lookup",
        mutates_args=("out", "timestamps", "barrier_out"),
    )
    def _engram_row_shard_lookup_op(
        source: torch.Tensor,
        weights: torch.Tensor,
        scales: torch.Tensor,
        hashes: torch.Tensor,
        row_indices: torch.Tensor,
        count: torch.Tensor,
        out: torch.Tensor,
        timestamps: torch.Tensor,
        frame: torch.Tensor,
        barrier_in: torch.Tensor,
        barrier_out: torch.Tensor,
        interval: int,
        barrier_handle: int,
        prepared_tokens: int,
        table_rows: int,
        event: int,
    ) -> None:
        from ignition.components.readiness import wait_for_readiness

        wait_for_readiness(source, event, timestamps, frame, interval, barrier_in, barrier_out, barrier_handle)
        launch_engram_row_shard_lookup(
            weights,
            scales,
            hashes,
            row_indices,
            count,
            out,
            prepared_tokens=prepared_tokens,
            table_rows=table_rows,
        )

    @_engram_row_shard_lookup_op.register_fake
    def _engram_row_shard_lookup_op_fake(
        source,
        weights,
        scales,
        hashes,
        row_indices,
        count,
        out,
        timestamps,
        frame,
        barrier_in,
        barrier_out,
        interval,
        barrier_handle,
        prepared_tokens,
        table_rows,
        event,
    ):
        pass


class PreparedRowShardEngramLookup:
    """Direct row-sharded Engram lookup preserving ``wait_for_readiness`` & 0-ULP parity."""

    def __init__(
        self,
        inputs,
        row_indices,
        output,
        count,
        *,
        tokens: int,
        table_rows: int,
        session,
        name: str,
        barrier=None,
    ):
        from ignition.components.readiness import PreparedReadinessWait

        self.inputs = inputs
        self.row_indices = row_indices
        self.output = output
        self.count = count
        self.tokens = int(tokens)
        self.table_rows = int(table_rows)
        self.local_rows = int(row_indices.numel())
        self.handle = int(inputs.ready.cuda_event)
        self.timings = inputs.timings
        self.interval = int(inputs.interval)
        self.name = name
        self.wait = PreparedReadinessWait(inputs.timings, inputs.interval, barrier=barrier)

        # Compile Triton cubin ahead of CUDA graph capture using a zero-live dry launch into
        # the throwaway scratch output example (never waits on inputs.ready or reads inputs).
        if (
            output.device.type == "cuda"
            and triton is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            zero_count = torch.zeros((1,), dtype=count.dtype, device=output.device)
            launch_engram_row_shard_lookup(
                inputs.weights,
                inputs.scales,
                inputs.hashes,
                row_indices,
                zero_count,
                output,
                prepared_tokens=self.tokens,
                table_rows=self.table_rows,
            )

    def functional(self, *, session=None):
        self.wait = self.wait.functional(session=session)
        self.count = self.output = None
        return self

    def __call__(self, source, count=None):
        count = self.count if count is None else count
        if count is None:
            raise ValueError("functional row-sharded Engram lookup requires an explicit count tensor")
        out = (
            torch.empty((self.local_rows, ENGRAM_WIDTH), dtype=torch.bfloat16, device=self.inputs.weights.device)
            if self.output is None
            else self.output
        )
        b_in, b_out = self.wait.operands(source)
        _engram_row_shard_lookup_op(
            source,
            self.inputs.weights,
            self.inputs.scales,
            self.inputs.hashes,
            self.row_indices,
            count,
            out,
            self.timings.timestamps,
            self.timings.frame,
            b_in,
            b_out,
            self.interval,
            self.wait.handle,
            self.tokens,
            self.table_rows,
            self.handle,
        )
        return out


__all__ = [
    "ENGRAM_HEADS",
    "ENGRAM_HEAD_DIM",
    "ENGRAM_SCALE_COLS",
    "ENGRAM_WIDTH",
    "PreparedRowShardEngramLookup",
    "can_use_direct_row_shard_lookup",
    "launch_engram_row_shard_lookup",
    "row_shard_lookup_heads_per_cta",
    "row_shard_lookup_vram_bytes",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rotary embeddings with explicit output storage and prepared CUDA kernels."""

import math

import torch
import triton
import triton.language as tl


def _supports_pdl(device) -> bool:
    """Return True when ``device`` is a live Hopper/Blackwell CUDA GPU (SM90+)."""
    if getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return major >= 9


@triton.jit
def _angles(Positions, Frequencies, Angles, SPLIT: tl.constexpr = False, USE_PDL: tl.constexpr = False):
    row = tl.program_id(0).to(tl.int64)
    pair = tl.arange(0, 32)
    freq = tl.load(Frequencies + pair)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    position = tl.maximum(tl.load(Positions + row), 0).to(tl.float32)
    angle = position * freq
    cos = tl.cos(angle)
    sin = tl.sin(angle)
    if SPLIT:
        tl.store(Angles + row * 64 + pair, cos)
        tl.store(Angles + row * 64 + 32 + pair, sin)
    else:
        tl.store(
            Angles + row * 64 + tl.arange(0, 64),
            tl.reshape(tl.join(cos, sin), (64,)),
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _rotate(Values, Positions, Frequencies, ROW_STRIDE, HEAD_STRIDE, OFFSET, SIGN: tl.constexpr,
            Angles=None, SHARED_ANGLES: tl.constexpr=False, SPLIT_ANGLES: tl.constexpr=False):
    """Rotate one row's head in place: its last 64 values hold 32 interleaved pairs."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, 64)
    if SHARED_ANGLES:
        if SPLIT_ANGLES:
            pair = tl.arange(0, 32)
            cos = tl.load(Angles + row * 64 + pair)
            sin = tl.load(Angles + row * 64 + 32 + pair)
        else:
            ab = tl.load(Angles + row * 64 + cols)
            cos, sin = tl.split(tl.reshape(ab, (32, 2)))
    else:
        pair = tl.arange(0, 32)
        angle = tl.load(Positions + row).to(tl.float32) * tl.load(Frequencies + pair)
        cos = tl.cos(angle)
        sin = tl.sin(angle)
    if SIGN != 1:
        sin = -sin
    ptrs = Values + row * ROW_STRIDE + head * HEAD_STRIDE + (OFFSET + cols)
    vals = tl.load(ptrs)
    a, b = tl.split(tl.reshape(vals, (32, 2)))
    a = a.to(tl.float32)
    b = b.to(tl.float32)
    out_a = (a * cos - b * sin).to(Values.dtype.element_ty)
    out_b = (a * sin + b * cos).to(Values.dtype.element_ty)
    tl.store(ptrs, tl.reshape(tl.join(out_a, out_b), (64,)))


@triton.jit
def _rotate_grouped(Values, Angles, ROW_STRIDE, HEAD_STRIDE, OFFSET, HEADS,
                    SIGN: tl.constexpr, SPLIT_ANGLES: tl.constexpr, HEADS_PER_CTA: tl.constexpr,
                    Positions=None, Frequencies=None, SHARED_ANGLES: tl.constexpr = True,
                    EVEN_HEADS: tl.constexpr = False):
    """Rotate a 2D [HEADS_PER_CTA, 64] tile in place with coalesced loads/stores and shared (cos, sin)."""
    row = tl.program_id(0).to(tl.int64)
    h_block = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, 64)
    if SHARED_ANGLES:
        if SPLIT_ANGLES:
            pair = tl.arange(0, 32)
            cos = tl.load(Angles + row * 64 + pair)
            sin = tl.load(Angles + row * 64 + 32 + pair)
        else:
            ab = tl.load(Angles + row * 64 + cols)
            cos, sin = tl.split(tl.reshape(ab, (32, 2)))
    else:
        pair = tl.arange(0, 32)
        angle = tl.load(Positions + row).to(tl.float32) * tl.load(Frequencies + pair)
        cos = tl.cos(angle)
        sin = tl.sin(angle)
    if SIGN != 1:
        sin = -sin
    h_offs = h_block * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA)
    ptrs = Values + row * ROW_STRIDE + h_offs[:, None] * HEAD_STRIDE + (OFFSET + cols[None, :])
    if EVEN_HEADS:
        vals = tl.load(ptrs)
    else:
        mask = h_offs[:, None] < HEADS
        vals = tl.load(ptrs, mask=mask, other=0)
    a, b = tl.split(tl.reshape(vals, (HEADS_PER_CTA, 32, 2)))
    a = a.to(tl.float32)
    b = b.to(tl.float32)
    out_a = (a * cos[None, :] - b * sin[None, :]).to(Values.dtype.element_ty)
    out_b = (a * sin[None, :] + b * cos[None, :]).to(Values.dtype.element_ty)
    out = tl.reshape(tl.join(out_a, out_b), (HEADS_PER_CTA, 64))
    if EVEN_HEADS:
        tl.store(ptrs, out)
    else:
        tl.store(ptrs, out, mask=mask)


class PreparedRotaryAngles:
    """Compute FP32 sine/cosine pairs once for consumers sharing token positions and frequencies."""

    def __init__(self, positions, frequencies, *, buffers=None, split=False):
        self.positions, self.frequencies = positions, frequencies
        self.split = bool(split)
        shape = (positions.numel(), 64) if self.split else (positions.numel(), 32, 2)
        self.values = (torch.zeros(shape, dtype=torch.float32, device=positions.device)
                       if buffers is None else buffers.zeros(shape, torch.float32))

    def functional(self):
        self.rows = self.positions.numel()
        self.positions = self.values = None
        return self

    def __call__(self, positions=None):
        positions = self.positions if positions is None else positions
        values = self.values
        if values is None:
            shape = (self.rows, 64) if self.split else (self.rows, 32, 2)
            values = torch.empty(shape, dtype=torch.float32, device=positions.device)
        use_pdl = _supports_pdl(positions.device)
        torch.library.wrap_triton(_angles)[(positions.numel(),)](
            positions, self.frequencies, values, self.split, USE_PDL=use_pdl,
            num_warps=1, launch_pdl=use_pdl)
        return values

    def apply(self, tensor, values=None, *, inverse=False):
        values = self.values if values is None else values
        if (tensor.ndim not in (2, 3) or tensor.shape[0] != values.shape[0]
                or tensor.stride(-1) != 1 or tensor.shape[-1] < 64):
            raise ValueError("shared rotary angles require matching rows and unit-column-stride heads")
        rows = tensor.shape[0]
        heads = tensor.shape[1] if tensor.ndim == 3 else 1
        if heads >= 4:
            per_cta = 8 if (heads % 8 == 0 and rows * (heads // 8) >= 128) else 4
            warps = 2 if per_cta == 8 else 1
            torch.library.wrap_triton(_rotate_grouped)[(rows, triton.cdiv(heads, per_cta))](
                tensor, values, tensor.stride(0), tensor.stride(1), tensor.shape[-1] - 64, heads,
                -1 if inverse else 1, self.split, per_cta, None, None, True, heads % per_cta == 0,
                num_warps=warps)
        else:
            torch.library.wrap_triton(_rotate)[(rows, heads)](
                tensor, values, self.frequencies, tensor.stride(0),
                tensor.stride(1) if tensor.ndim == 3 else 0, tensor.shape[-1] - 64,
                -1 if inverse else 1, values, True, self.split, num_warps=1)


@torch.library.custom_op("flare::cached_rotary", mutates_args=("q_out", "k_out"))
def apply_cached_rotary(q: torch.Tensor, k: torch.Tensor, cache: torch.Tensor,
                       positions: torch.Tensor, q_out: torch.Tensor, k_out: torch.Tensor,
                       interleave: bool) -> None:
    from flashinfer.rope import get_rope_module

    get_rope_module().apply_rope_pos_ids_cos_sin_cache(q, k, q_out, k_out, cache, positions, interleave)


@apply_cached_rotary.register_fake
def _fake_cached_rotary(q, k, cache, positions, q_out, k_out, interleave):
    pass


def prepare_cached_rotary(session):
    from flashinfer.rope import get_rope_module
    from ignition.preparation.tuning import register_finalizer

    register_finalizer(session, get_rope_module)


class CompressedRotary:
    def __init__(self, config, device):
        text = config.text
        scaling = text["rope_scaling"]
        self.frequencies = {}
        dims = torch.arange(32, device=device, dtype=torch.float32)
        for compressed in (False, True):
            base = text["compress_rope_theta"] if compressed else text["rope_theta"]
            frequencies = 1 / base ** (dims / 32)
            if compressed:
                original = scaling["original_max_position_embeddings"]

                def boundary(rotations, original=original, base=base):
                    return 64 * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))

                low = max(math.floor(boundary(scaling["beta_fast"])), 0)
                high = min(math.ceil(boundary(scaling["beta_slow"])), 63)
                smooth = 1 - ((dims - low) / max(high - low, 1e-3)).clamp(0, 1)
                frequencies = frequencies / scaling["factor"] * (1 - smooth) + frequencies * smooth
            from ignition.preparation.persistent import persistent_copy
            self.frequencies[compressed] = persistent_copy(frequencies)

    def apply(self, tensor, positions, *, compressed, inverse=False):
        """Rotate the last 64 values of each row (and head) in place, in FP32."""
        if tensor.ndim not in (2, 3) or tensor.stride(-1) != 1 or tensor.shape[-1] < 64:
            raise ValueError("rotary expects contiguous (rows, [heads,] width >= 64) values")
        rows = tensor.shape[0]
        heads = tensor.shape[1] if tensor.ndim == 3 else 1
        if heads >= 4:
            per_cta = 8 if (heads % 8 == 0 and rows * (heads // 8) >= 128) else 4
            warps = 2 if per_cta == 8 else 1
            torch.library.wrap_triton(_rotate_grouped)[(rows, triton.cdiv(heads, per_cta))](
                tensor, None, tensor.stride(0), tensor.stride(1), tensor.shape[-1] - 64, heads,
                -1 if inverse else 1, False, per_cta, positions, self.frequencies[compressed],
                False, heads % per_cta == 0, num_warps=warps,
            )
        else:
            torch.library.wrap_triton(_rotate)[(rows, heads)](
                tensor, positions, self.frequencies[compressed], tensor.stride(0),
                tensor.stride(1) if tensor.ndim == 3 else 0, tensor.shape[-1] - 64, -1 if inverse else 1,
                None, False, num_warps=1,
            )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib roofline & SM-reserve planner for ``--dp-ep-verify-tbo``.

Models two-strip dual-channel DP4-EP4 Ping-Pong overlap on DeepSeek-V4.1-Flash
running on commodity PCIe Gen4 Blackwell workstations (4x RTX PRO 6000, 188
SMs/card, 1.79 TB/s GDDR7, 27 GB/s PCIe Gen4 unidirectional per card, no NVLink)
using exact DeepSeek-V4.1-Flash geometry from ``config.py``
(``hidden_size=5120``, ``num_experts_per_tok=6``, ``num_hidden_layers=40``,
MXFP8 dispatch and MXFP8 combine codecs with optional BF16/MXFP4 toggle):

- single-strip synchronous EP dispatch -> routed MoE -> EP combine,
- dual-channel two-strip Ping-Pong (``--dp-ep-verify-tbo``), overlapping
  ``dispatch(1)`` with ``shared(0) + experts(0)`` and ``combine(0)`` with
  ``experts(1)``, plus ``shared(1)`` with ``combine(1)`` when deferred combine
  addends are active,
- SM reservation trade-offs (``--dp-ep-tbo-reserve-sms`` in ``[0, 32]``), where
  reserving too few SMs allows persistent routed-MoE CTAs to starve auxiliary-
  stream PCIe pack/unpack kernels, while reserving too many trims GEMM peak.

Uses only the Python standard library so CI, export preflight, and GPU hosts
benchmark sweeps can run it without importing torch or CUDA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_TOTAL_SMS_RTX_PRO_6000 = 188
DEFAULT_GDDR7_BW_GB_S = 1790.0
DEFAULT_PCIE_GEN4_UNI_GB_S = 27.0
# Exact DeepSeek-V4.1-Flash text geometry (hyperflare_recipes/recipes/deepseek41/config.py:72-82).
DEFAULT_LAYERS = 40
DEFAULT_HIDDEN_SIZE = 5120
DEFAULT_TOPK = 6
DEFAULT_WORLD_SIZE = 4
DEFAULT_DISPATCH_CODEC = "mxfp8"
DEFAULT_COMBINE_CODEC = "mxfp8"
# Effective active MoE weights touched per rank per verify step at C512..C1024 (~75 GiB / 40 layers).
DEFAULT_MOE_WEIGHTS_PER_LAYER_MB = 1920.0
SUPPORTED_WIRE_CODECS = ("mxfp8", "mxfp4", "bf16")


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def route_payload_bytes(hidden_size: int, codec: str) -> int:
    """Exact per-route payload bytes matching ``config.py::_ep_channel_bytes``."""
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 32 or hidden_size % 32 != 0:
        raise ValueError(f"hidden_size must be a positive multiple of 32, got {hidden_size!r}")
    norm = codec.strip().lower() if isinstance(codec, str) else ""
    if norm == "mxfp8":
        return hidden_size + _align_up(hidden_size // 32, 16)
    if norm == "mxfp4":
        return (hidden_size // 2) + _align_up(hidden_size // 32, 16)
    if norm == "bf16":
        return hidden_size * 2
    raise ValueError(f"unsupported wire codec {codec!r}; expected one of {SUPPORTED_WIRE_CODECS}")


DEFAULT_DISPATCH_BYTES_PER_ROUTE = route_payload_bytes(DEFAULT_HIDDEN_SIZE, DEFAULT_DISPATCH_CODEC)
DEFAULT_COMBINE_BYTES_PER_ROUTE = route_payload_bytes(DEFAULT_HIDDEN_SIZE, DEFAULT_COMBINE_CODEC)


@dataclass(frozen=True)
class VerifyTboHardwareProfile:
    """Hardware and model roofline parameters for one DP-EP rank."""

    total_sms: int = DEFAULT_TOTAL_SMS_RTX_PRO_6000
    gddr7_bw_gb_s: float = DEFAULT_GDDR7_BW_GB_S
    pcie_uni_gb_s: float = DEFAULT_PCIE_GEN4_UNI_GB_S
    world_size: int = DEFAULT_WORLD_SIZE
    num_layers: int = DEFAULT_LAYERS
    hidden_size: int = DEFAULT_HIDDEN_SIZE
    topk: int = DEFAULT_TOPK
    dispatch_codec: str = DEFAULT_DISPATCH_CODEC
    combine_codec: str = DEFAULT_COMBINE_CODEC
    moe_weights_per_layer_mb: float = DEFAULT_MOE_WEIGHTS_PER_LAYER_MB
    # Fixed per-strip kernel launch & barrier tax (us) per layer.
    strip_fixed_overhead_us: float = 28.0
    # Shared MLP compute per strip (us) at 128..512 tokens.
    shared_mlp_base_us: float = 42.0
    # Minimum SMs needed by aux-stream EP pack/copy/unpack kernels to stay unstarved.
    aux_min_unstarved_sms: int = 8

    @property
    def dispatch_bytes_per_route(self) -> int:
        return route_payload_bytes(self.hidden_size, self.dispatch_codec)

    @property
    def combine_bytes_per_route(self) -> int:
        return route_payload_bytes(self.hidden_size, self.combine_codec)


@dataclass(frozen=True)
class VerifyTboEstimate:
    """Per-layer and 40-layer latency comparison for one verify width."""

    tokens: int
    shadow_deflection: float
    reserve_sms: int
    dispatch_bytes_per_route: int
    combine_bytes_per_route: int
    single_strip_layer_us: float
    dual_tbo_layer_us: float
    cross_layer_tbo_layer_us: float
    dual_tbo_speedup: float
    cross_layer_speedup: float
    exposed_pcie_fraction: float


def _validate_inputs(
    tokens: int,
    shadow_deflection: float,
    reserve_sms: int,
    hw: VerifyTboHardwareProfile,
) -> tuple[int, int]:
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
        raise ValueError(f"tokens must be a positive integer, got {tokens!r}")
    if (
        isinstance(shadow_deflection, bool)
        or not isinstance(shadow_deflection, (int, float))
        or not math.isfinite(float(shadow_deflection))
        or not (0.0 <= float(shadow_deflection) < 1.0)
    ):
        raise ValueError(f"shadow_deflection must be finite and in [0, 1), got {shadow_deflection!r}")
    if isinstance(reserve_sms, bool) or not isinstance(reserve_sms, int) or not (0 <= reserve_sms <= 32):
        raise ValueError(f"reserve_sms must be an int in [0, 32], got {reserve_sms!r}")
    if hw.total_sms <= reserve_sms or hw.world_size < 2 or hw.topk < 1:
        raise ValueError("invalid hardware profile for multi-rank DP-EP TBO")
    if (
        not math.isfinite(hw.gddr7_bw_gb_s)
        or hw.gddr7_bw_gb_s <= 0.0
        or not math.isfinite(hw.pcie_uni_gb_s)
        or hw.pcie_uni_gb_s <= 0.0
    ):
        raise ValueError("bandwidth parameters must be finite positive numbers")
    return hw.dispatch_bytes_per_route, hw.combine_bytes_per_route


def estimate_verify_tbo_layer(
    tokens: int,
    *,
    shadow_deflection: float = 0.20,
    reserve_sms: int = 8,
    hw: VerifyTboHardwareProfile = VerifyTboHardwareProfile(),
) -> VerifyTboEstimate:
    """Estimate single-strip vs dual-channel TBO latency (us) for one MoE layer."""
    dispatch_bpr, combine_bpr = _validate_inputs(tokens, shadow_deflection, reserve_sms, hw)

    remote_frac = ((hw.world_size - 1) / hw.world_size) * (1.0 - float(shadow_deflection))
    # Routed MoE compute per layer scales from weight-bandwidth floor + token GEMM compute.
    weight_floor_us = (hw.moe_weights_per_layer_mb * 1e6) / (hw.gddr7_bw_gb_s * 1e9) * 1e6
    single_moe_us = weight_floor_us * (0.45 + 0.55 * min(1.0, tokens / 512.0)) + 0.35 * tokens

    dispatch_bytes = tokens * hw.topk * remote_frac * dispatch_bpr
    combine_bytes = tokens * hw.topk * remote_frac * combine_bpr
    single_dispatch_us = (dispatch_bytes / (hw.pcie_uni_gb_s * 1e9)) * 1e6 + 35.0
    single_combine_us = (combine_bytes / (hw.pcie_uni_gb_s * 1e9)) * 1e6 + 35.0
    single_shared_us = hw.shared_mlp_base_us + 0.08 * tokens

    # Single-strip overlaps dispatch with shared MLP, then serializes experts and combine.
    single_layer_us = (
        max(single_dispatch_us, single_shared_us)
        + single_moe_us
        + single_combine_us
        + hw.strip_fixed_overhead_us
    )

    # Dual-channel two-strip Ping-Pong:
    sm_scale = hw.total_sms / (hw.total_sms - reserve_sms)
    aux_contention = (
        1.0
        if reserve_sms >= hw.aux_min_unstarved_sms
        else 1.0 + 0.35 * ((hw.aux_min_unstarved_sms - reserve_sms) / hw.aux_min_unstarved_sms)
    )

    strip_tokens = (tokens + 1) // 2
    half_dispatch_us = (single_dispatch_us - 35.0) * 0.5 * aux_contention + 24.0
    half_combine_us = (single_combine_us - 35.0) * 0.5 * aux_contention + 24.0
    half_shared_us = hw.shared_mlp_base_us * 0.65 + 0.08 * strip_tokens
    half_moe_us = (single_moe_us * 0.56) * sm_scale

    # Pipeline timeline inside _run_dp_ep_ffn_tbo_dual_channel:
    s1 = max(half_dispatch_us, half_shared_us)
    s2 = max(half_moe_us, half_dispatch_us)
    s3 = max(half_moe_us, half_combine_us)
    s4 = max(half_shared_us, half_combine_us)
    dual_layer_us = s1 + s2 + s3 + s4 + 2.0 * hw.strip_fixed_overhead_us

    # Cross-layer pipelining hides stage 4 combine(1) behind layer L+1 MLA attention.
    mla_attn_overlap_us = 260.0 + 0.15 * tokens
    s4_cross = max(half_shared_us, max(0.0, half_combine_us - mla_attn_overlap_us))
    cross_layer_us = s1 + s2 + s3 + s4_cross + 2.0 * hw.strip_fixed_overhead_us

    exposed_pcie = (
        max(0.0, half_dispatch_us - half_shared_us)
        + max(0.0, half_dispatch_us - half_moe_us)
        + max(0.0, half_combine_us - half_moe_us)
        + max(0.0, half_combine_us - half_shared_us)
    )
    exposed_frac = min(1.0, exposed_pcie / max(1e-6, dual_layer_us))

    return VerifyTboEstimate(
        tokens=tokens,
        shadow_deflection=float(shadow_deflection),
        reserve_sms=reserve_sms,
        dispatch_bytes_per_route=dispatch_bpr,
        combine_bytes_per_route=combine_bpr,
        single_strip_layer_us=single_layer_us,
        dual_tbo_layer_us=dual_layer_us,
        cross_layer_tbo_layer_us=cross_layer_us,
        dual_tbo_speedup=single_layer_us / dual_layer_us,
        cross_layer_speedup=single_layer_us / cross_layer_us,
        exposed_pcie_fraction=exposed_frac,
    )


def recommend_verify_tbo_params(
    candidate_widths: tuple[int, ...] = (128, 192, 256, 384, 512, 627, 768, 1024, 1536),
    *,
    shadow_deflection: float = 0.20,
    min_speedup: float = 1.03,
    hw: VerifyTboHardwareProfile = VerifyTboHardwareProfile(),
) -> dict[str, object]:
    """Recommend optimal ``--dp-ep-tbo-reserve-sms`` and ``--dp-ep-verify-tbo-min-tokens``."""
    if not candidate_widths:
        raise ValueError("candidate_widths must be non-empty")
    anchor_width = max(candidate_widths)
    best_sms = min(
        (0, 4, 6, 8, 12, 16),
        key=lambda sms: estimate_verify_tbo_layer(
            anchor_width, shadow_deflection=shadow_deflection, reserve_sms=sms, hw=hw
        ).dual_tbo_layer_us,
    )
    estimates = [
        estimate_verify_tbo_layer(
            w, shadow_deflection=shadow_deflection, reserve_sms=best_sms, hw=hw
        )
        for w in sorted(set(candidate_widths))
    ]
    breakeven = next(
        (e.tokens for e in estimates if e.dual_tbo_speedup >= min_speedup),
        None,
    )
    return {
        "recommended_reserve_sms": best_sms,
        "recommended_min_tokens": breakeven,
        "shadow_deflection": float(shadow_deflection),
        "dispatch_bytes_per_route": hw.dispatch_bytes_per_route,
        "combine_bytes_per_route": hw.combine_bytes_per_route,
        "estimates": estimates,
    }

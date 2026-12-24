# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Selective dense MXFP8 epilogue helpers (SwiGLU+quant, K=64 packing, residual, Q-RoPE).

Uses the public ``b12x.gemm.blockscaled``, ``b12x.gemm.wo_projection``, and
``b12x.quantization.mxfp8`` epilogue contracts. Each fusion is gated to the
row-count regimes where it improves latency on SM120/SM121 while preserving
bit-exact BF16 output parity.
"""

from __future__ import annotations

import inspect
import math
import weakref
from dataclasses import dataclass, replace

import torch
from b12x.gemm import blockscaled, wo_projection
from b12x.preparation import (
    CompileJob,
    MemoryRequirements,
    PreparedCall,
    attach_programs,
    custom_plan,
    get_num_sm,
    load_programs,
)
from b12x.preparation.types import plan_from_handle, require_prepared
from b12x.quantization import mxfp8
from ignition.preparation.scratch import ScratchArena, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

from hyperflare_recipes.components import fused_act_mxfp8 as fused_act
from hyperflare_recipes.components import sm103_projection
from hyperflare_recipes.components.rotary import _rotate_grouped
from hyperflare_recipes.fixtures.projection import input_factory

# Measured SM120 row-count cutoffs for DenseGemmKernel tail-64 Q-RoPE.
# Beyond these thresholds the epilogue proxy-fence and shared-memory read-modify-write
# cost more than a standalone Triton grouped rotary kernel.
DENSE_ROPE_MAX_ROWS_QB = 1024
DENSE_ROPE_MAX_ROWS_INDEX_Q = 128

# In auto activation mode, M <= 28 uses MXFP8 A16 TC-GEMV without quantizing activations.
# From M >= 29, dense MXFP8 execution quantizes activations and benefits from fused SwiGLU+quant.
SWIGLU_QUANT_MIN_AUTO_ROWS = 29

FUSED_SWIGLU_DOWN_COMPONENT = blockscaled.SWIGLU_DOWN_COMPONENT
FUSED_ACT_MXFP8_COMPONENT = "flare.fused_act_mxfp8"
FusedSwiGLUDownQuery = blockscaled.SwiGLUDownQuery
_FusedSwiGLUDownState = blockscaled.SwiGLUDownState

# Maps a fused SwiGLU-down plan to its companion activation+MXFP8 quantization
# plan. Keying weakly by the dense plan keeps the companion alive for the dense
# plan's lifetime, including after the owning prepared component is released.
_FUSED_ACT_COMPANIONS: weakref.WeakKeyDictionary[object, object] = (
    weakref.WeakKeyDictionary()
)


@dataclass(frozen=True)
class FusedActMxfp8Query:
    """Fixed declaration metadata for one prepared FusedActMxfp8Kernel specialization."""

    rows: int
    width: int
    activation: str
    limit_finite: bool
    limit: float
    swiglu_alpha: float
    swiglu_beta: float
    round_silu: bool = False
    clamp_after_silu: bool = False
    live_tokens_gating: bool = False


# Keyed by (plan_handle, head_dim, rope_dim, rope_split, rope_inverse).
_DENSE_ROPE_RUNNERS: dict[
    tuple[int, int, int, bool, bool], blockscaled.DenseRopeRunner
] = {}


def _accepts_kwarg(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
        return name in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
    except (TypeError, ValueError):
        return False


def supports_swiglu_quantize_rows() -> bool:
    """True when b12x exposes the fused SwiGLU -> BF16 round -> MXFP8 row quantizer."""
    return bool(getattr(blockscaled, "SUPPORTS_SWIGLU_QUANTIZE_ROWS", False))


def supports_swiglu_quant_mtail_127() -> bool:
    """True when b12x SwiGLU MXFP8 row quantization fills M-tail and K-tail MMA scales with UE8M0 127."""
    return bool(getattr(blockscaled, "SUPPORTS_SWIGLU_QUANT_MTAIL_127", False))


def _needs_host_mtail_127_fill(rows: int) -> bool:
    """True when host/graph setup must pre-fill padded scale_mma rows with UE8M0 1.0 (127)."""
    return rows % 128 != 0 and not supports_swiglu_quant_mtail_127()


def supports_k_alignment_64() -> bool:
    """True when b12x supports K-alignment 64 for MXFP8 weights and dense rows."""
    return bool(getattr(blockscaled, "SUPPORTS_K_ALIGNMENT_64", False))


def supports_dense_residual_epilogue() -> bool:
    """True when b12x DenseGemmKernel supports an opt-in BF16 residual addend."""
    return bool(getattr(blockscaled, "SUPPORTS_DENSE_RESIDUAL_EPILOGUE", False))


def supports_dense_rope_epilogue() -> bool:
    """True when b12x DenseGemmKernel supports opt-in tail-64 Q-RoPE."""
    return bool(getattr(blockscaled, "SUPPORTS_DENSE_ROPE_EPILOGUE", False))


def supports_dense_rope_live_tokens() -> bool:
    """True when b12x DenseRopeRunner supports device-side live_tokens M-tile gating."""
    return bool(
        getattr(blockscaled, "SUPPORTS_DENSE_ROPE_LIVE_TOKENS", False)
        and _accepts_kwarg(blockscaled.run_encoded_dense_rope, "live_tokens")
        and _accepts_kwarg(blockscaled.run_quantized_dense_rope, "live_tokens")
    )


def _fused_act_query_from_params(
    rows: int, width: int, params, *, live_tokens_gating: bool = False
) -> FusedActMxfp8Query:
    """Build declaration metadata from validated adapter SwiGLU parameters."""
    limit_finite = params.swiglu_limit is not None
    return FusedActMxfp8Query(
        rows=int(rows),
        width=int(width),
        activation=str(params.activation),
        limit_finite=limit_finite,
        limit=float(params.swiglu_limit) if limit_finite else 0.0,
        swiglu_alpha=(
            float(params.swiglu_alpha) if params.swiglu_alpha is not None else 1.0
        ),
        swiglu_beta=(
            float(params.swiglu_beta) if params.swiglu_beta is not None else 0.0
        ),
        round_silu=bool(params.round_silu),
        clamp_after_silu=bool(params.clamp_after_silu),
        live_tokens_gating=bool(live_tokens_gating),
    )


def _fused_act_query(
    rows: int,
    width: int,
    padded_k: int,
    device,
    *,
    limit: float | None,
    round_silu: bool,
    clamp_after_silu: bool,
    swiglu_alpha: float,
    swiglu_beta: float,
    live_tokens_gating: bool = False,
) -> FusedActMxfp8Query | None:
    if fused_act.public_swiglu_route_available():
        return None
    params = fused_act.resolve_fused_act_swiglu(
        rows=rows,
        width=width,
        padded_k=padded_k,
        device=device,
        limit=limit,
        round_silu=round_silu,
        clamp_after_silu=clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        live_tokens_gating=live_tokens_gating,
    )
    if params is None:
        return None
    return _fused_act_query_from_params(
        rows, width, params, live_tokens_gating=live_tokens_gating
    )


def _fused_act_shapes_match_dense(
    rows: int, width: int, dense_shapes: tuple[tuple[int, ...], ...]
) -> bool:
    """True when the adapter's 6D MMA-scale layout matches the dense-row workspace layout."""
    return tuple(dense_shapes) == tuple(
        fused_act.fused_act_storage_shapes(rows, width)
    )


_FUSED_ACT_CONTRACT = None


def _fused_act_contract():
    global _FUSED_ACT_CONTRACT
    if _FUSED_ACT_CONTRACT is None:
        from hyperflare_recipes.components.native_operator import native_contract

        _FUSED_ACT_CONTRACT = native_contract(
            component_id=FUSED_ACT_MXFP8_COMPONENT,
            query_type=FusedActMxfp8Query,
            tactics=lambda _query: ("fused_act",),
        )
    return _FUSED_ACT_CONTRACT


def _compile_fused_act_job(payload, device_ordinal):
    """Compile one FusedActMxfp8Kernel specialization from a serialized query."""
    query = FusedActMxfp8Query(**dict(payload))
    kwargs = dict(
        device_ordinal=int(device_ordinal),
        max_m=query.rows,
        intermediate_size=query.width,
        activation=query.activation,
        w13_layout="w13",
        scale_layout="swizzled_128x4",
        emit_act=False,
        emit_scale_rows=True,
        fast_math=True,
    )
    kwargs.update(
        fused_act.fused_act_pdl_compile_launch_kwargs(int(device_ordinal))
    )
    if (
        query.round_silu
        or query.clamp_after_silu
        or query.live_tokens_gating
    ):
        kwargs.update(
            round_silu=query.round_silu,
            clamp_after_silu=query.clamp_after_silu,
            sigmoid_div_rn=False,
            has_live_tokens=query.live_tokens_gating,
        )
    return fused_act.compile_fused_act_bundle(**kwargs)


def _fused_act_launch_stream(stream, device):
    if stream is None or isinstance(stream, torch.cuda.Stream):
        return stream
    if isinstance(stream, int) and getattr(device, "type", None) == "cuda":
        return torch.cuda.ExternalStream(stream, device=device)
    return stream


@dataclass(frozen=True)
class _PreparedFusedActMxfp8:
    query: FusedActMxfp8Query
    bundle: object

    def run(
        self, gate_up, values, scale_rows, scale_mma, *, stream=None, live_tokens=None
    ):
        if scale_rows is None:
            raise ValueError(
                "fused-act SwiGLU down requires scale_rows for emit_scale_rows=True"
            )
        kwargs = {}
        if self.query.limit_finite:
            kwargs = {
                "swiglu_limit": self.query.limit,
                "swiglu_alpha": self.query.swiglu_alpha,
                "swiglu_beta": self.query.swiglu_beta,
            }
        if (
            self.query.round_silu
            or self.query.clamp_after_silu
            or self.query.live_tokens_gating
        ):
            kwargs.update(
                round_silu=self.query.round_silu,
                clamp_after_silu=self.query.clamp_after_silu,
                sigmoid_div_rn=False,
                live_tokens=(
                    live_tokens if self.query.live_tokens_gating else None
                ),
            )
        launch_kwargs = dict(
            scale_rows=scale_rows,
            activation=self.query.activation,
            w13_layout="w13",
            scale_layout="swizzled_128x4",
            fast_math=True,
            max_m=self.query.rows,
            compiled=self.bundle,
            stream=_fused_act_launch_stream(stream, gate_up.device),
        )
        launch_kwargs.update(
            fused_act.fused_act_pdl_kwargs_for_device(gate_up.device)
        )
        fused_act.launch_fused_act_mxfp8(
            gate_up,
            values,
            scale_mma,
            **launch_kwargs,
            **kwargs,
        )


def _fused_act_plan(query: FusedActMxfp8Query, device):
    contract = _fused_act_contract()
    payload = contract.encode_query(query)

    def compile_jobs(_config, _detected):
        return (
            CompileJob.create(
                "hyperflare_recipes.components.dense_epilogues:_compile_fused_act_job",
                payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory_requirements(_config, _detected):
        return MemoryRequirements()

    def materialize(_selection, detected):
        # The compile phase already ran this payload through the b12x compile
        # pool; b12x's per-specialization cache makes this call return the
        # cached bundle for loading, matching blockscaled.plan_swiglu_down.
        bundle = _compile_fused_act_job(payload, int(detected.ordinal))
        load_programs(bundle)
        state = _PreparedFusedActMxfp8(query=query, bundle=bundle)
        return attach_programs(state, bundle)

    return custom_plan(
        contract=contract,
        query=query,
        compile_jobs=compile_jobs,
        memory_requirements=memory_requirements,
        materialize=materialize,
        device=device,
    )


def _fused_act_companion(plan):
    return _FUSED_ACT_COMPANIONS.get(plan)


def _noop_swiglu_quant(*_args, **_kwargs):
    return None


def _validate_fused_act_companion(dense_state, quant_state) -> None:
    """Reject a companion whose query geometry or activation differs from the dense plan."""
    dense_query = getattr(dense_state, "query", None)
    quant_query = getattr(quant_state, "query", None)
    if dense_query is None or quant_query is None:
        return
    if (
        (quant_query.rows, quant_query.width)
        != (getattr(dense_query, "rows", None), getattr(dense_query, "width", None))
        or getattr(dense_query, "padded_k", None) != quant_query.width
    ):
        raise ValueError(
            "fused-act companion query geometry differs from the dense plan"
        )
    for name in ("round_silu", "clamp_after_silu"):
        if bool(getattr(dense_query, name, False)) != bool(
            getattr(quant_query, name, False)
        ):
            raise ValueError(
                "fused-act companion activation semantics differ from the dense plan"
            )
    expected_activation = (
        "swigluoai" if getattr(dense_query, "limit_finite", False) else "silu_and_mul"
    )
    if quant_query.activation != expected_activation:
        raise ValueError(
            "fused-act companion activation differs from the dense plan"
        )


def _run_fused_act_swiglu_down(
    plan,
    quant_plan,
    gate_up,
    values,
    scale_rows,
    scale_mma,
    weight_values,
    weight_mma_base,
    output,
    *,
    residual=None,
    stream=None,
    streamk_workspace=None,
    live_tokens=None,
):
    if stream is None and getattr(gate_up.device, "type", None) == "cuda":
        stream = torch.cuda.current_stream(gate_up.device)
    prepared_device = (
        gate_up.device if getattr(gate_up.device, "type", None) == "cuda" else None
    )
    quant_state = require_prepared(
        quant_plan, FUSED_ACT_MXFP8_COMPONENT, prepared_device
    )
    dense_state = require_prepared(
        plan, FUSED_SWIGLU_DOWN_COMPONENT, prepared_device
    )
    _validate_fused_act_companion(dense_state, quant_state)
    if scale_rows is None:
        raise ValueError(
            "fused-act SwiGLU down requires scale_rows for emit_scale_rows=True"
        )
    quant_kwargs = {"stream": stream}
    if getattr(quant_state.query, "live_tokens_gating", False):
        quant_kwargs["live_tokens"] = live_tokens
    quant_state.run(gate_up, values, scale_rows, scale_mma, **quant_kwargs)
    dense_only = replace(
        dense_state,
        swiglu_quant=_noop_swiglu_quant,
        swiglu_quant_live=_noop_swiglu_quant,
    )
    dense_only.run(
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        residual=residual,
        stream=stream,
        streamk_workspace=streamk_workspace,
        live_tokens=live_tokens,
    )


def supports_wo_quantize_c_multirow() -> bool:
    """True when b12x wo_projection generalizes fused wo_a quantize_c beyond M <= 8."""
    return bool(getattr(wo_projection, "SUPPORTS_QUANTIZE_C_MULTIROW", False))


def should_fuse_dense_rope(rows: int, *, head_dim: int, rope_dim: int = 64) -> bool:
    """Gate DenseGemmKernel tail-64 Q-RoPE strictly to measured winning regimes."""
    if type(rows) is not int or rows <= 0 or int(rope_dim) != 64:
        return False
    if int(head_dim) == 512:
        return rows <= DENSE_ROPE_MAX_ROWS_QB
    if int(head_dim) == 128:
        return rows <= DENSE_ROPE_MAX_ROWS_INDEX_Q
    return False


def should_pack_unpadded_k64(in_features: int, device) -> bool:
    """True when a 64-aligned non-128-aligned MXFP8 weight should pack with k_alignment=64."""
    return (
        in_features > 0
        and in_features % 64 == 0
        and in_features % 128 != 0
        and supports_k_alignment_64()
        and supports_swiglu_quantize_rows()
        and not sm103_projection.is_sm103(device)
    )


def dense_rows_storage_shapes_aligned(
    rows: int, columns: int, *, k_alignment: int = 128
) -> tuple[tuple[int, ...], ...]:
    """Return MXFP8 dense-row physical base shapes for 64- or 128-aligned K."""
    if k_alignment == 128:
        return mxfp8.dense_rows_storage_shapes(rows, columns)
    return mxfp8.dense_rows_storage_shapes(rows, columns, k_alignment=k_alignment)


def _scale_mma_physical_base(scale_mma: torch.Tensor) -> torch.Tensor:
    """Return contiguous uint8 physical storage backing a canonical 6D MMA scale view."""
    if scale_mma.device.type == "cuda":
        return mxfp8.dense_scale_storage(scale_mma)
    row_tiles, k_tiles = int(scale_mma.shape[2]), int(scale_mma.shape[4])
    physical_shape = (1, row_tiles, k_tiles, 32, 4, 4)
    physical_stride = (row_tiles * k_tiles * 512, k_tiles * 512, 512, 16, 4, 1)
    return scale_mma.view(torch.uint8).as_strided(physical_shape, physical_stride)


def _scale_mma_view_from_physical(scale_mma_base: torch.Tensor) -> torch.Tensor:
    """Build the canonical 6D UE8M0 MMA view over physical [1, row_tiles, k_tiles, 32, 4, 4] storage."""
    return scale_mma_base.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)


def _evict_dense_rope_runner(
    key: tuple[int, int, int, bool, bool], expected_entry: object
) -> None:
    if _DENSE_ROPE_RUNNERS.get(key) is expected_entry:
        _DENSE_ROPE_RUNNERS.pop(key, None)


def _resolve_dense_rope_runner(
    plan_handle: int,
    *,
    head_dim: int,
    rope_dim: int,
    rope_split: bool,
    rope_inverse: bool = False,
) -> blockscaled.DenseRopeRunner | None:
    key = (
        int(plan_handle),
        int(head_dim),
        int(rope_dim),
        bool(rope_split),
        bool(rope_inverse),
    )
    entry = _DENSE_ROPE_RUNNERS.get(key)
    try:
        plan = plan_from_handle(plan_handle)
    except (KeyError, ValueError, RuntimeError):
        plan = None
    if plan is not None:
        current_lowering = blockscaled.dense_rope_lowering(plan)
        if current_lowering is None:
            _DENSE_ROPE_RUNNERS.pop(key, None)
            return None
        if entry is None or entry.lowering != current_lowering:
            if register_dense_gemm_rope(
                plan,
                head_dim=head_dim,
                rope_dim=rope_dim,
                rope_split=rope_split,
                rope_inverse=rope_inverse,
            ):
                entry = _DENSE_ROPE_RUNNERS.get(key)
            else:
                _DENSE_ROPE_RUNNERS.pop(key, None)
                return None
    return entry


def register_dense_gemm_rope(
    plan,
    *,
    head_dim: int,
    rope_dim: int = 64,
    rope_split: bool = True,
    rope_inverse: bool = False,
) -> bool:
    """Precompile a fused tail-64 Q-RoPE DenseGemm runner when ``plan`` is in a winning regime."""
    head_dim, rope_dim = int(head_dim), int(rope_dim)
    handle = getattr(plan, "handle", None)
    key = (
        None
        if handle is None
        else (int(handle), head_dim, rope_dim, bool(rope_split), bool(rope_inverse))
    )
    if not supports_dense_rope_epilogue():
        if key is not None:
            _DENSE_ROPE_RUNNERS.pop(key, None)
        return False
    lowering = blockscaled.dense_rope_lowering(plan)
    if lowering is None or not should_fuse_dense_rope(
        int(lowering.m), head_dim=head_dim, rope_dim=rope_dim
    ):
        if key is not None:
            _DENSE_ROPE_RUNNERS.pop(key, None)
        return False
    assert key is not None
    existing = _DENSE_ROPE_RUNNERS.get(key)
    if existing is not None and existing.lowering == lowering:
        return True
    rope_runner = blockscaled.prepare_dense_rope(
        plan,
        head_dim=head_dim,
        rope_dim=rope_dim,
        rope_split=rope_split,
        rope_inverse=rope_inverse,
    )
    if rope_runner is None:
        _DENSE_ROPE_RUNNERS.pop(key, None)
        return False
    _DENSE_ROPE_RUNNERS[key] = rope_runner
    try:
        weakref.finalize(plan, _evict_dense_rope_runner, key, rope_runner)
    except TypeError:
        pass
    return True


def has_dense_gemm_rope(
    plan_handle: int,
    *,
    head_dim: int,
    rope_dim: int = 64,
    rope_split: bool = True,
    rope_inverse: bool = False,
) -> bool:
    return (
        int(plan_handle),
        int(head_dim),
        int(rope_dim),
        bool(rope_split),
        bool(rope_inverse),
    ) in _DENSE_ROPE_RUNNERS


def run_encoded_dense_rope(
    values_base: torch.Tensor,
    mma_base: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
    angles: torch.Tensor,
    head_dim: int,
    rope_dim: int = 64,
    *,
    rope_split: bool = True,
    stream=None,
    live_tokens: torch.Tensor | None = None,
) -> bool:
    """Launch precompiled DenseGemm with fused Q-RoPE over preencoded MXFP8 bases."""
    rope_runner = _resolve_dense_rope_runner(
        plan_handle, head_dim=head_dim, rope_dim=rope_dim, rope_split=rope_split
    )
    if rope_runner is None:
        return False
    live_kwargs = {}
    if live_tokens is not None:
        if (
            getattr(rope_runner, "runner_live", None) is None
            or not _accepts_kwarg(blockscaled.run_encoded_dense_rope, "live_tokens")
        ):
            return False
        live_kwargs["live_tokens"] = live_tokens
    return blockscaled.run_encoded_dense_rope(
        rope_runner,
        values_base,
        mma_base,
        weight_values,
        weight_mma_base,
        output,
        angles,
        stream=stream,
        **live_kwargs,
    )


def run_quantized_dense_rope(
    source: torch.Tensor,
    weight_values: torch.Tensor,
    weight_scales: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    angles: torch.Tensor,
    head_dim: int,
    rope_dim: int = 64,
    *,
    rope_split: bool = True,
    stream=None,
    live_tokens: torch.Tensor | None = None,
) -> bool:
    """Quantize BF16 rows using the prepared blockscaled quantizer and launch fused Q-RoPE DenseGemm."""
    rope_runner = _resolve_dense_rope_runner(
        plan_handle, head_dim=head_dim, rope_dim=rope_dim, rope_split=rope_split
    )
    if rope_runner is None:
        return False
    live_kwargs = {}
    if live_tokens is not None:
        if (
            getattr(rope_runner, "runner_live", None) is None
            or not _accepts_kwarg(blockscaled.run_quantized_dense_rope, "live_tokens")
        ):
            return False
        live_kwargs["live_tokens"] = live_tokens
    plan = plan_from_handle(plan_handle)
    return blockscaled.run_quantized_dense_rope(
        rope_runner,
        plan,
        source,
        weight_values,
        weight_scales,
        output,
        workspace,
        angles,
        stream=stream,
        **live_kwargs,
    )


@torch.library.custom_op(
    "flare::mxfp8_encoded_projection_rope",
    mutates_args=("output", "workspace"),
)
def _mxfp8_encoded_projection_rope(
    values_base: torch.Tensor,
    mma_base: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    angles: torch.Tensor,
    head_dim: int,
    rope_dim: int,
    rope_split: bool,
) -> None:
    stream = (
        torch.cuda.current_stream(values_base.device)
        if values_base.device.type == "cuda"
        else None
    )
    if run_encoded_dense_rope(
        values_base,
        mma_base,
        weight_values,
        weight_mma_base,
        output,
        plan_handle,
        angles,
        head_dim,
        rope_dim,
        rope_split=rope_split,
        stream=stream,
    ):
        return
    from b12x import gemm

    gemm.mxfp8_mm_bases(
        values_base,
        mma_base,
        weight_values,
        weight_mma_base,
        output,
        workspace,
        plan=plan_from_handle(plan_handle),
    )
    heads = output.shape[-1] // head_dim
    view = output.view(output.shape[0], heads, head_dim)
    per_cta = 8 if heads % 8 == 0 else 4
    _rotate_grouped[(view.shape[0], (heads + per_cta - 1) // per_cta)](
        view,
        angles,
        view.stride(0),
        view.stride(1),
        head_dim - rope_dim,
        heads,
        1,
        rope_split,
        per_cta,
        num_warps=1,
    )


@_mxfp8_encoded_projection_rope.register_fake
def _fake_mxfp8_encoded_projection_rope(
    values_base,
    mma_base,
    weight_values,
    weight_mma_base,
    output,
    workspace,
    plan_handle,
    angles,
    head_dim,
    rope_dim,
    rope_split,
):
    pass


@torch.library.custom_op(
    "flare::mxfp8_encoded_projection_rope_live",
    mutates_args=("output", "workspace"),
)
def _mxfp8_encoded_projection_rope_live(
    values_base: torch.Tensor,
    mma_base: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    plan_handle: int,
    angles: torch.Tensor,
    live_tokens: torch.Tensor,
    head_dim: int,
    rope_dim: int,
    rope_split: bool,
) -> None:
    stream = (
        torch.cuda.current_stream(values_base.device)
        if values_base.device.type == "cuda"
        else None
    )
    if run_encoded_dense_rope(
        values_base,
        mma_base,
        weight_values,
        weight_mma_base,
        output,
        plan_handle,
        angles,
        head_dim,
        rope_dim,
        rope_split=rope_split,
        stream=stream,
        live_tokens=live_tokens,
    ):
        return
    from b12x import gemm

    live_kwargs = (
        {"live_tokens": live_tokens}
        if _accepts_kwarg(gemm.mxfp8_mm_bases, "live_tokens")
        else {}
    )
    gemm.mxfp8_mm_bases(
        values_base,
        mma_base,
        weight_values,
        weight_mma_base,
        output,
        workspace,
        plan=plan_from_handle(plan_handle),
        **live_kwargs,
    )
    heads = output.shape[-1] // head_dim
    view = output.view(output.shape[0], heads, head_dim)
    per_cta = 8 if heads % 8 == 0 else 4
    _rotate_grouped[(view.shape[0], (heads + per_cta - 1) // per_cta)](
        view,
        angles,
        view.stride(0),
        view.stride(1),
        head_dim - rope_dim,
        heads,
        1,
        rope_split,
        per_cta,
        num_warps=1,
    )


@_mxfp8_encoded_projection_rope_live.register_fake
def _fake_mxfp8_encoded_projection_rope_live(
    values_base,
    mma_base,
    weight_values,
    weight_mma_base,
    output,
    workspace,
    plan_handle,
    angles,
    live_tokens,
    head_dim,
    rope_dim,
    rope_split,
):
    pass


def run_encoded_projection_rope(
    projection,
    values_base: torch.Tensor,
    mma_base: torch.Tensor,
    angles: torch.Tensor,
    *,
    head_dim: int,
    rope_dim: int = 64,
    rope_split: bool = True,
    live_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a functional preencoded MXFP8 projection with fused Q-RoPE when registered."""
    shape, stride, dtype = projection.output_layout
    output = torch.empty_strided(shape, stride, dtype=dtype, device=values_base.device)
    workspace = torch.empty(
        projection.workspace_nbytes, dtype=torch.uint8, device=values_base.device
    )
    if live_tokens is not None and getattr(projection, "live_tokens_gating", False):
        _mxfp8_encoded_projection_rope_live(
            values_base,
            mma_base,
            projection.parts[0],
            projection.parts[1],
            output,
            workspace,
            projection.plan.handle,
            angles,
            live_tokens,
            int(head_dim),
            int(rope_dim),
            bool(rope_split),
        )
        return output
    _mxfp8_encoded_projection_rope(
        values_base,
        mma_base,
        projection.parts[0],
        projection.parts[1],
        output,
        workspace,
        projection.plan.handle,
        angles,
        int(head_dim),
        int(rope_dim),
        bool(rope_split),
    )
    return output


def _can_fuse_residual(residual: torch.Tensor, output: torch.Tensor) -> bool:
    return (
        residual.is_contiguous()
        and residual.dtype == output.dtype
        and residual.shape == output.shape
        and residual.device == output.device
    )


def _device_sm_count(device: torch.device, session=None) -> int:
    if device.type == "cuda":
        return int(get_num_sm(device))
    identity = getattr(session, "device_identity", None)
    if identity is not None and getattr(identity, "sm_count", None) is not None:
        return int(identity.sm_count)
    return 170


def supports_fused_swiglu_down(
    intermediate: torch.Tensor,
    down_weight,
    output: torch.Tensor,
    *,
    activation_mode: str,
    down_bias,
    session,
) -> bool:
    """True when PreparedMLP should fuse SwiGLU + MXFP8 quantization with its MXFP8 down projection."""
    if not supports_swiglu_quantize_rows():
        return False
    if down_bias is not None or not isinstance(
        down_weight, blockscaled.MXFP8LinearWeight
    ):
        return False
    if sm103_projection.is_sm103(intermediate.device):
        return False
    if (
        intermediate.ndim != 2
        or output.ndim != 2
        or intermediate.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or not intermediate.is_contiguous()
        or not output.is_contiguous()
    ):
        return False
    rows, width = int(intermediate.shape[0]), int(intermediate.shape[1])
    out_features = int(output.shape[1])
    padded_k = int(down_weight.padded_in_features)
    if (
        rows <= 0
        or width != int(down_weight.in_features)
        or out_features != int(down_weight.out_features)
        or padded_k < width
        or padded_k % 64 != 0
        or out_features % 8 != 0
    ):
        return False
    if padded_k % 128 != 0 and not supports_k_alignment_64():
        return False
    if activation_mode == "a16":
        return False
    native = activation_mode == "auto" and getattr(
        session, "native_dense_activations", False
    )
    quantized_mode = activation_mode == "quantized" or native
    if not quantized_mode and rows < SWIGLU_QUANT_MIN_AUTO_ROWS:
        return False
    return blockscaled.supports_swiglu_down_policy(
        rows,
        out_features,
        padded_k,
        sm_count=_device_sm_count(intermediate.device, session),
    )


def is_fused_swiglu_down_plan(plan_handle: int) -> bool:
    try:
        return plan_from_handle(plan_handle).component_id == FUSED_SWIGLU_DOWN_COMPONENT
    except (KeyError, ValueError, RuntimeError):
        return False


def run_fused_swiglu_down(
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
    *,
    residual: torch.Tensor | None = None,
    stream=None,
    streamk_workspace: torch.Tensor | None = None,
    live_tokens: torch.Tensor | None = None,
) -> None:
    """Execute a prepared fused SwiGLU+quant -> MXFP8 DenseGemm (+ optional residual)."""
    plan = plan_from_handle(plan_handle)
    companion = _fused_act_companion(plan)
    if companion is not None:
        _run_fused_act_swiglu_down(
            plan,
            companion,
            gate_up,
            values,
            scale_rows,
            scale_mma,
            weight_values,
            weight_mma_base,
            output,
            residual=residual,
            stream=stream,
            streamk_workspace=streamk_workspace,
            live_tokens=live_tokens,
        )
        return
    extra_kwargs = {}
    if streamk_workspace is not None and _accepts_kwarg(
        blockscaled.run_swiglu_down, "streamk_workspace"
    ):
        extra_kwargs["streamk_workspace"] = streamk_workspace
    if live_tokens is not None and _accepts_kwarg(
        blockscaled.run_swiglu_down, "live_tokens"
    ):
        extra_kwargs["live_tokens"] = live_tokens
    blockscaled.run_swiglu_down(
        plan,
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        residual=residual,
        stream=stream,
        **extra_kwargs,
    )


@torch.library.custom_op(
    "flare::swiglu_mxfp8_down",
    mutates_args=("values", "scale_rows", "scale_mma", "output"),
)
def _swiglu_mxfp8_down_op(
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
) -> None:
    run_fused_swiglu_down(
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        plan_handle,
    )


@_swiglu_mxfp8_down_op.register_fake
def _fake_swiglu_mxfp8_down_op(
    gate_up,
    values,
    scale_rows,
    scale_mma,
    weight_values,
    weight_mma_base,
    output,
    plan_handle,
):
    pass


@torch.library.custom_op(
    "flare::swiglu_mxfp8_down_residual",
    mutates_args=("values", "scale_rows", "scale_mma", "output"),
)
def _swiglu_mxfp8_down_residual_op(
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    residual: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
) -> None:
    run_fused_swiglu_down(
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        plan_handle,
        residual=residual,
    )


@_swiglu_mxfp8_down_residual_op.register_fake
def _fake_swiglu_mxfp8_down_residual_op(
    gate_up,
    values,
    scale_rows,
    scale_mma,
    weight_values,
    weight_mma_base,
    residual,
    output,
    plan_handle,
):
    pass


@torch.library.custom_op(
    "flare::swiglu_mxfp8_down_live",
    mutates_args=("values", "scale_rows", "scale_mma", "output", "streamk_workspace"),
)
def _swiglu_mxfp8_down_live_op(
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    output: torch.Tensor,
    streamk_workspace: torch.Tensor | None,
    live_tokens: torch.Tensor | None,
    plan_handle: int,
) -> None:
    run_fused_swiglu_down(
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        plan_handle,
        streamk_workspace=streamk_workspace,
        live_tokens=live_tokens,
    )


@_swiglu_mxfp8_down_live_op.register_fake
def _fake_swiglu_mxfp8_down_live_op(
    gate_up,
    values,
    scale_rows,
    scale_mma,
    weight_values,
    weight_mma_base,
    output,
    streamk_workspace,
    live_tokens,
    plan_handle,
):
    pass


@torch.library.custom_op(
    "flare::swiglu_mxfp8_down_residual_live",
    mutates_args=("values", "scale_rows", "scale_mma", "output", "streamk_workspace"),
)
def _swiglu_mxfp8_down_residual_live_op(
    gate_up: torch.Tensor,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    weight_values: torch.Tensor,
    weight_mma_base: torch.Tensor,
    residual: torch.Tensor,
    output: torch.Tensor,
    streamk_workspace: torch.Tensor | None,
    live_tokens: torch.Tensor | None,
    plan_handle: int,
) -> None:
    run_fused_swiglu_down(
        gate_up,
        values,
        scale_rows,
        scale_mma,
        weight_values,
        weight_mma_base,
        output,
        plan_handle,
        residual=residual,
        streamk_workspace=streamk_workspace,
        live_tokens=live_tokens,
    )


@_swiglu_mxfp8_down_residual_live_op.register_fake
def _fake_swiglu_mxfp8_down_residual_live_op(
    gate_up,
    values,
    scale_rows,
    scale_mma,
    weight_values,
    weight_mma_base,
    residual,
    output,
    streamk_workspace,
    live_tokens,
    plan_handle,
):
    pass


def allocate_mxfp8_activation_bases(
    encoded_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
    rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate contiguous MXFP8 activation bases; fill padded MMA scale rows unless kernel fills M-tail."""
    (val_shape, val_dtype), (row_shape, row_dtype), (mma_shape, mma_dtype) = (
        encoded_layout
    )
    values = torch.empty(val_shape, dtype=val_dtype, device=device)
    scale_rows = torch.empty(row_shape, dtype=row_dtype, device=device)
    if _needs_host_mtail_127_fill(rows):
        scale_mma = torch.full(mma_shape, 127, dtype=mma_dtype, device=device)
    else:
        scale_mma = torch.empty(mma_shape, dtype=mma_dtype, device=device)
    return values, scale_rows, scale_mma


def _mxfp8_activation_bases_nbytes(
    encoded_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
) -> int:
    """Return the 256-byte-aligned byte capacity needed for the three MXFP8 activation bases."""
    return sum(
        (math.prod(shape) * dtype.itemsize + 255) // 256 * 256
        for shape, dtype in encoded_layout
    )


def mxfp8_bases_from_byte_buffer(
    storage: torch.Tensor,
    encoded_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice 256-byte-aligned MXFP8 activation bases from a contiguous uint8 byte buffer."""
    views = []
    offset = 0
    for shape, dtype in encoded_layout:
        size = math.prod(shape) * dtype.itemsize
        views.append(storage.narrow(0, offset, size).view(dtype).reshape(shape))
        offset += (size + 255) // 256 * 256
    values, scale_rows, scale_mma = views
    if _needs_host_mtail_127_fill(rows) and storage.device.type != "meta":
        scale_mma.fill_(127)
    return values, scale_rows, scale_mma


def _mxfp8_bases_from_workspace(
    workspace,
    encoded_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...],
    rows: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice declaration or bound MXFP8 activation bases from preparation workspace when available."""
    if isinstance(workspace, ScratchArena):
        values, scale_rows, scale_mma = workspace.views(*encoded_layout)
        if _needs_host_mtail_127_fill(rows) and device.type != "meta":
            scale_mma.fill_(127)
        return values, scale_rows, scale_mma
    if (
        isinstance(workspace, torch.Tensor)
        and workspace.dtype == torch.uint8
        and workspace.ndim == 1
        and workspace.is_contiguous()
        and workspace.device == device
        and workspace.nbytes >= _mxfp8_activation_bases_nbytes(encoded_layout)
    ):
        return mxfp8_bases_from_byte_buffer(workspace, encoded_layout, rows)
    return allocate_mxfp8_activation_bases(encoded_layout, rows, device)


class PreparedFusedSwiGLUDown:
    """Fused SwiGLU -> BF16 round -> MXFP8 quantization -> DenseGemm down projection.

    Replaces separate hyperconnection.run_swiglu + activation quantization + down
    projection when the down weight is MXFP8 and the row count is in the quantized
    regime. Supports unpadded K%64==0 weights (k_alignment=64) and an optional
    BF16 residual addend fused into the GEMM epilogue.
    """

    is_fused_swiglu_down = True

    def __init__(
        self,
        gate_up: torch.Tensor,
        weight,
        output: torch.Tensor,
        *,
        session,
        name: str,
        workspace: ScratchArena | torch.Tensor | None = None,
        limit: float = float("inf"),
        round_silu: bool = True,
        clamp_after_silu: bool = False,
        swiglu_alpha: float = 1.0,
        swiglu_beta: float = 0.0,
        live_tokens_gating: bool = False,
        benchmark_live_tokens: int | None = None,
    ) -> None:
        self.weight = weight
        self.output = output
        self.bias = None
        self.workspace = workspace
        self.preparation_arena = (
            workspace if isinstance(workspace, ScratchArena) else None
        )
        self.quantizer_plan = None
        self.encoded = None
        self.rows = int(gate_up.shape[0])
        self.width = int(gate_up.shape[1]) // 2
        self.padded_k = int(weight.padded_in_features)
        self.out_features = int(weight.out_features)
        self.k_alignment = 64 if self.padded_k % 128 != 0 else 128
        self.supports_residual = supports_dense_residual_epilogue()
        packed = weight.weight
        self.parts = (packed.values, _scale_mma_physical_base(packed.scale_mma), None)
        for tensor in (packed.values, packed.scale_rows, packed.scale_mma):
            if tensor is not None:
                record_numeric_tensor(tensor)

        val_shape, row_shape, mma_shape = dense_rows_storage_shapes_aligned(
            self.rows, self.padded_k, k_alignment=self.k_alignment
        )
        self.encoded_layout = (
            (val_shape, torch.float8_e4m3fn),
            (row_shape, torch.uint8),
            (mma_shape, torch.uint8),
        )
        device = gate_up.device
        bases_nbytes = _mxfp8_activation_bases_nbytes(self.encoded_layout)
        self._bases_nbytes = bases_nbytes
        self._sk_nbytes = 0
        self._sk_workspace = None
        self.encoded_bases = _mxfp8_bases_from_workspace(
            workspace, self.encoded_layout, self.rows, device
        )
        limit_finite = limit != float("inf")
        query = FusedSwiGLUDownQuery(
            rows=self.rows,
            width=self.width,
            padded_k=self.padded_k,
            out_features=self.out_features,
            limit_finite=limit_finite,
            limit=float(limit) if limit_finite else 0.0,
            round_silu=bool(round_silu),
            clamp_after_silu=bool(clamp_after_silu),
            swiglu_alpha=float(swiglu_alpha),
            swiglu_beta=float(swiglu_beta),
            residual_capable=self.supports_residual,
        )
        plan_kwargs = (
            {"live_tokens_gating": True}
            if (
                live_tokens_gating
                and _accepts_kwarg(blockscaled.plan_swiglu_down, "live_tokens_gating")
            )
            else {}
        )
        self.live_tokens_gating = bool(plan_kwargs)
        self.plan = blockscaled.plan_swiglu_down(
            query, device=device, scratch_bytes=bases_nbytes, **plan_kwargs
        )
        self.fused_act_plan = None
        fused_act_query = _fused_act_query(
            self.rows,
            self.width,
            self.padded_k,
            device,
            limit=limit,
            round_silu=round_silu,
            clamp_after_silu=clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            live_tokens_gating=self.live_tokens_gating,
        )
        if fused_act_query is not None and not _fused_act_shapes_match_dense(
            self.rows,
            self.width,
            (val_shape, row_shape, mma_shape),
        ):
            fused_act_query = None
        if fused_act_query is not None:
            self.fused_act_plan = _fused_act_plan(fused_act_query, device)
            _FUSED_ACT_COMPANIONS[self.plan] = self.fused_act_plan
        bench_live = (
            int(benchmark_live_tokens)
            if (self.live_tokens_gating and benchmark_live_tokens is not None)
            else None
        )
        encoded_layout = self.encoded_layout
        rows = self.rows
        self._decl_refs: list[object] = [gate_up, output, workspace, self.parts, None]
        decl_refs = self._decl_refs

        def _sk_workspace_for_state(ref_workspace, state):
            if not getattr(state, "uses_128x256", False):
                return None
            sk_fn = getattr(blockscaled, "swiglu_down_streamk_bytes", None)
            if sk_fn is None:
                return None
            sm_count = _device_sm_count(device, session)
            sk_kwargs = (
                {"live_tokens_gating": self.live_tokens_gating}
                if _accepts_kwarg(sk_fn, "live_tokens_gating")
                else {}
            )
            sk_nbytes = int(
                sk_fn(rows, self.out_features, self.padded_k, sm_count, **sk_kwargs)
            )
            if sk_nbytes <= 0:
                return None
            if isinstance(ref_workspace, ScratchArena) and ref_workspace.tensor is not None:
                if ref_workspace.tensor.nbytes >= bases_nbytes + sk_nbytes:
                    return ref_workspace.tensor.narrow(0, bases_nbytes, sk_nbytes)
            return torch.empty((sk_nbytes,), dtype=torch.uint8, device=device)

        def _prepare_call(state):
            ref_gate_up, ref_output, ref_workspace, ref_parts, _ = decl_refs
            if ref_gate_up is None:
                raise RuntimeError(
                    "fused SwiGLU down declaration examples were already released"
                )
            active_bases = _mxfp8_bases_from_workspace(
                ref_workspace, encoded_layout, rows, device
            )
            sk_ws = _sk_workspace_for_state(ref_workspace, state)
            extra = (
                {"streamk_workspace": sk_ws}
                if (sk_ws is not None and _accepts_kwarg(state.run, "streamk_workspace"))
                else {}
            )
            sk_owners = (sk_ws,) if sk_ws is not None else ()
            return PreparedCall(
                run=lambda: state.run(
                    ref_gate_up,
                    active_bases[0],
                    active_bases[1],
                    active_bases[2],
                    ref_parts[0],
                    ref_parts[1],
                    ref_output,
                    **extra,
                ),
                owners=prime_owners(
                    ref_workspace,
                    ref_gate_up,
                    ref_output,
                    *active_bases,
                    *sk_owners,
                    ref_parts[0],
                    ref_parts[1],
                ),
            )

        def _benchmark_call(state):
            ref_gate_up, ref_output, ref_workspace, ref_parts, inputs = decl_refs
            if ref_gate_up is None:
                raise RuntimeError(
                    "fused SwiGLU down declaration examples were already released"
                )
            if inputs is None:
                inputs = input_factory(
                    ref_gate_up,
                    ref_output,
                    storage=getattr(session, "benchmark_storage", None),
                    session=session,
                )
                decl_refs[4] = inputs
            operands = inputs()
            active_bases = _mxfp8_bases_from_workspace(
                ref_workspace, encoded_layout, rows, device
            )
            sk_ws = _sk_workspace_for_state(ref_workspace, state)
            live = (
                torch.tensor([bench_live], dtype=torch.int32, device=device)
                if (bench_live is not None and _accepts_kwarg(state.run, "live_tokens"))
                else None
            )
            extra = {}
            if sk_ws is not None and _accepts_kwarg(state.run, "streamk_workspace"):
                extra["streamk_workspace"] = sk_ws
            if live is not None:
                extra["live_tokens"] = live
            if _needs_host_mtail_127_fill(rows) and device.type != "meta":
                scale_mma = active_bases[2]

                def produce():
                    operands.produce()
                    # Restore UE8M0 1.0 in padded rows so sentinel-primed scratch
                    # cannot introduce NaN scales when rows is not a multiple of 128.
                    scale_mma.fill_(127)
            else:
                produce = operands.produce
            extra_owners = tuple(t for t in (sk_ws, live) if t is not None)
            return PreparedCall(
                run=lambda: state.run(
                    operands.source,
                    active_bases[0],
                    active_bases[1],
                    active_bases[2],
                    ref_parts[0],
                    ref_parts[1],
                    operands.output,
                    **extra,
                ),
                produce=produce,
                output=operands.output,
                owners=(
                    operands,
                    *active_bases,
                    *extra_owners,
                    ref_parts[0],
                    ref_parts[1],
                    *prime_owners(ref_workspace),
                ),
            )

        requests = [
            self.plan.request(
                name=name,
                prepare_call=_prepare_call,
                benchmark_call=_benchmark_call,
            )
        ]
        if self.fused_act_plan is not None:

            def _prepare_quant_call(state):
                ref_gate_up, _, ref_workspace, _, _ = decl_refs
                if ref_gate_up is None:
                    raise RuntimeError(
                        "fused SwiGLU down declaration examples were already released"
                    )
                active_bases = _mxfp8_bases_from_workspace(
                    ref_workspace, encoded_layout, rows, device
                )
                return PreparedCall(
                    run=lambda: state.run(
                        ref_gate_up,
                        active_bases[0],
                        active_bases[1],
                        active_bases[2],
                    ),
                    owners=prime_owners(
                        ref_workspace,
                        ref_gate_up,
                        *active_bases,
                    ),
                )

            requests.append(
                self.fused_act_plan.request(
                    name=f"{name}.fused_act_mxfp8",
                    prepare_call=_prepare_quant_call,
                    benchmark_call=_prepare_quant_call,
                )
            )
        declare(session, tuple(requests))
        self.output_layout = None

        def _finalize_preparation() -> None:
            decl_refs[:] = [None] * len(decl_refs)
            total_scratch = self.plan.memory_requirements().scratch_nbytes
            self._sk_nbytes = max(0, int(total_scratch) - self._bases_nbytes)
            if self.output is None:
                self.encoded_bases = None
                self._sk_workspace = None
                self.workspace = None
                self.preparation_arena = None
            elif isinstance(self.workspace, ScratchArena):
                if self._sk_nbytes > 0:
                    vals, srows, smma, sk_ws = self.workspace.views(
                        *self.encoded_layout, ((self._sk_nbytes,), torch.uint8)
                    )
                    if _needs_host_mtail_127_fill(self.rows) and device.type != "meta":
                        smma.fill_(127)
                    self.encoded_bases = (vals, srows, smma)
                    self._sk_workspace = sk_ws
                else:
                    self.encoded_bases = _mxfp8_bases_from_workspace(
                        self.workspace, self.encoded_layout, self.rows, device
                    )
                    self._sk_workspace = None
            elif self._sk_nbytes > 0:
                self._sk_workspace = torch.empty(
                    (self._sk_nbytes,), dtype=torch.uint8, device=device
                )

        register_finalizer(
            session, _finalize_preparation, workspace=self.preparation_arena
        )

    def functional(self, *, session):
        if self.output is not None:
            self.output_layout = (
                tuple(self.output.shape),
                self.output.stride(),
                self.output.dtype,
            )
            self.output = None
            self.encoded_bases = None
            self._sk_workspace = None
            self.workspace = None
            register_finalizer(
                session, self._finalize_functional, workspace=self.preparation_arena
            )
        return self

    def _finalize_functional(self) -> None:
        self._decl_refs[:] = [None] * len(self._decl_refs)
        total_scratch = self.plan.memory_requirements().scratch_nbytes
        self._sk_nbytes = max(0, int(total_scratch) - self._bases_nbytes)
        self.encoded_bases = None
        self._sk_workspace = None
        self.workspace = None
        self.preparation_arena = None

    def __call__(
        self,
        gate_up: torch.Tensor,
        *,
        residual: torch.Tensor | None = None,
        live_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(
                shape, stride, dtype=dtype, device=gate_up.device
            )
            values, scale_rows, scale_mma = allocate_mxfp8_activation_bases(
                self.encoded_layout, int(gate_up.shape[0]), gate_up.device
            )
            sk_ws = (
                torch.empty((self._sk_nbytes,), dtype=torch.uint8, device=gate_up.device)
                if self._sk_nbytes > 0
                else None
            )
        else:
            values, scale_rows, scale_mma = self.encoded_bases
            sk_ws = self._sk_workspace
        active_live = (
            live_tokens
            if (live_tokens is not None and getattr(self, "live_tokens_gating", False))
            else None
        )
        use_live_op = active_live is not None or sk_ws is not None
        if (
            residual is not None
            and self.supports_residual
            and _can_fuse_residual(residual, output)
        ):
            if use_live_op:
                _swiglu_mxfp8_down_residual_live_op(
                    gate_up,
                    values,
                    scale_rows,
                    scale_mma,
                    self.parts[0],
                    self.parts[1],
                    residual,
                    output,
                    sk_ws,
                    active_live,
                    self.plan.handle,
                )
            else:
                _swiglu_mxfp8_down_residual_op(
                    gate_up,
                    values,
                    scale_rows,
                    scale_mma,
                    self.parts[0],
                    self.parts[1],
                    residual,
                    output,
                    self.plan.handle,
                )
            return output
        if use_live_op:
            _swiglu_mxfp8_down_live_op(
                gate_up,
                values,
                scale_rows,
                scale_mma,
                self.parts[0],
                self.parts[1],
                output,
                sk_ws,
                active_live,
                self.plan.handle,
            )
        else:
            _swiglu_mxfp8_down_op(
                gate_up,
                values,
                scale_rows,
                scale_mma,
                self.parts[0],
                self.parts[1],
                output,
                self.plan.handle,
            )
        if residual is not None:
            return output + residual
        return output

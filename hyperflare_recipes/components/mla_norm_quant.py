# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared BF16 MLA normalization with MXFP8 query encoding."""

import inspect
from dataclasses import fields as dataclass_fields

import torch
from b12x.preparation import PreparedCall
from b12x.quantization import mla_norm_mxfp8, mxfp8

from hyperflare_recipes.fixtures.projection import input_factory
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer


def _supports_kv_rope() -> bool:
    try:
        has_field = any(f.name == "kv_rope_dim" for f in dataclass_fields(mla_norm_mxfp8.Query))
        params = inspect.signature(mla_norm_mxfp8.run).parameters
        return has_field and "cos" in params and "sin" in params
    except (TypeError, ValueError):
        return False


def _supports_optional_outputs() -> bool:
    try:
        field_names = {f.name for f in dataclass_fields(mla_norm_mxfp8.Query)}
        return "write_qbf" in field_names and "write_scale_rows" in field_names
    except (TypeError, ValueError):
        return False


def _accepts_kwarg(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
        return name in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
    except (TypeError, ValueError):
        return False


def _supports_live_tokens() -> bool:
    return (
        _accepts_kwarg(mla_norm_mxfp8.plan, "live_tokens_gating")
        and _accepts_kwarg(mla_norm_mxfp8.run, "live_tokens")
    )


class PreparedMLANormQuant:
    """Normalize query and KV slices, then encode the rounded BF16 query."""

    @staticmethod
    def supports_kv_rope() -> bool:
        return _supports_kv_rope()

    @staticmethod
    def supports_optional_outputs() -> bool:
        return _supports_optional_outputs()

    @staticmethod
    def supports_live_tokens() -> bool:
        return _supports_live_tokens()

    def __init__(self, projected, weights, query, kv, *, eps, session, name, buffers=None,
                 release_dependents=False, examples=None, kv_rope_dim=0, angles=None,
                 write_qbf=True, write_scale_rows=True,
                 live_tokens_gating: bool = False, benchmark_live_tokens: int | None = None):
        rows = projected.shape[0]
        write_qbf = bool(write_qbf)
        write_scale_rows = bool(write_scale_rows)
        if (not write_qbf or not write_scale_rows) and not self.supports_optional_outputs():
            raise ValueError("installed b12x mla_norm_mxfp8 does not support optional write_qbf/write_scale_rows")
        if query is None and write_qbf:
            raise ValueError("MLA normalization with write_qbf=True requires a BF16 query buffer")
        if (projected.shape != (rows, 1792) or projected.dtype != torch.bfloat16
                or not projected.is_contiguous()
                or (query is not None and (query.shape != (rows, 1280) or query.dtype != torch.bfloat16
                                           or not query.is_contiguous()))
                or kv.shape != (rows, 512) or kv.dtype != torch.bfloat16
                or not kv.is_contiguous() or eps != 1e-20):
            raise ValueError("MLA normalization requires contiguous BF16 1280+512 rows and model epsilon")
        if type(kv_rope_dim) is not int or kv_rope_dim not in (0, 64):
            raise ValueError("MLA normalization kv_rope_dim must be 0 or 64")
        if kv_rope_dim > 0 and not self.supports_kv_rope():
            raise ValueError("installed b12x mla_norm_mxfp8 does not support fused KV RoPE")
        self.kv_rope_dim = kv_rope_dim
        self.write_qbf = write_qbf
        self.write_scale_rows = write_scale_rows
        self.weights, self.query, self.kv = tuple(weights), query, kv
        for weight, width in zip(self.weights, (1280, 512), strict=True):
            if (weight.shape != (width,) or weight.dtype not in (torch.bfloat16, torch.float32)
                    or weight.device != projected.device or not weight.is_contiguous()):
                raise ValueError("MLA normalization affine weights must match their output slices")
            record_numeric_tensor(weight)
        def allocate(role, shape, dtype):
            if examples is not None:
                return declaration_tensor(examples, "mla.query." + role, shape, dtype, projected.device)
            return (torch.zeros(shape, dtype=dtype, device=projected.device) if buffers is None
                    else buffers.zeros(shape, dtype))

        values_shape, rows_shape, mma_shape = mxfp8.dense_rows_storage_shapes(rows, 1280)
        values_base = allocate("values", values_shape, torch.float8_e4m3fn)
        scale_rows_base = allocate("scale_rows", rows_shape, torch.uint8) if write_scale_rows else None
        scale_mma_base = allocate("scale_mma", mma_shape, torch.uint8)
        self.encoded_bases = (values_base, scale_rows_base, scale_mma_base)
        if write_scale_rows:
            self.encoded = mxfp8.dense_rows_from_bases(*self.encoded_bases)
        elif hasattr(mxfp8, "MXFP8Rows"):
            scale_mma_view = (
                mxfp8.dense_scale_view_from_storage(scale_mma_base, rows, 1280)
                if scale_mma_base.device.type == "cuda" and hasattr(mxfp8, "dense_scale_view_from_storage")
                else scale_mma_base.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
            )
            self.encoded = mxfp8.MXFP8Rows(values_base, None, scale_mma_view)
        else:
            self.encoded = mxfp8.dense_rows_from_bases(*self.encoded_bases)
        query_kwargs = {}
        if kv_rope_dim > 0:
            query_kwargs["kv_rope_dim"] = kv_rope_dim
        if not write_qbf or not write_scale_rows:
            query_kwargs["write_qbf"] = write_qbf
            query_kwargs["write_scale_rows"] = write_scale_rows
        plan_kwargs = (
            {"live_tokens_gating": True}
            if (bool(live_tokens_gating) and self.supports_live_tokens())
            else {}
        )
        self.live_tokens_gating = bool(plan_kwargs)
        self.plan = mla_norm_mxfp8.plan(mla_norm_mxfp8.Query(
            rows=rows, query_weight_dtype=str(weights[0].dtype).removeprefix("torch."),
            kv_weight_dtype=str(weights[1].dtype).removeprefix("torch."),
            query_features=1280, kv_features=512, epsilon=eps, min_amax=1e-4,
            affine_prefetch_ready=True, release_dependents=release_dependents, **query_kwargs),
            **plan_kwargs)
        representative = input_factory(projected, projected,
            storage=getattr(session, "benchmark_storage", None), session=session)

        encoded_bases, encoded = self.encoded_bases, self.encoded
        decl_angles = None
        decl_cos = decl_sin = None
        if kv_rope_dim > 0:
            half_rope = kv_rope_dim // 2
            if angles is not None:
                if (angles.device != projected.device or angles.dtype != torch.float32
                        or tuple(angles.shape) != (rows, kv_rope_dim) or not angles.is_contiguous()):
                    raise ValueError("MLA normalization angles must be contiguous FP32 [rows, kv_rope_dim]")
                decl_angles = angles
            else:
                decl_angles = allocate("kv_rope_angles", (rows, kv_rope_dim), torch.float32)
            decl_cos, decl_sin = decl_angles[:, :half_rope], decl_angles[:, half_rope:]

        prep_query = query if write_qbf else None
        prep_bases = (
            encoded_bases[0],
            encoded_bases[1] if write_scale_rows else None,
            encoded_bases[2],
        )
        prep_outputs = tuple(t for t in (prep_query, kv, *prep_bases) if t is not None)

        bench_live = (
            int(benchmark_live_tokens)
            if (self.live_tokens_gating and benchmark_live_tokens is not None)
            else None
        )

        def prepare(state, fixture=None):
            source = projected if fixture is None else fixture.source
            live = (
                torch.tensor([bench_live], dtype=torch.int32, device=projected.device)
                if (
                    fixture is not None
                    and bench_live is not None
                    and _accepts_kwarg(state.run, "live_tokens")
                )
                else None
            )
            extra_kwargs = {"live_tokens": live} if live is not None else {}
            live_owners = (live,) if live is not None else ()
            if kv_rope_dim > 0:
                call_owners = () if fixture is None else (fixture, encoded, decl_angles, *live_owners)
                return PreparedCall(
                    run=lambda: state.run(source, *self.weights, prep_query, kv, *prep_bases,
                                          cos=decl_cos, sin=decl_sin, **extra_kwargs),
                    produce=None if fixture is None else fixture.produce,
                    output=prep_outputs,
                    # fixture/encoded/decl_angles live only for benchmark_call; prepare_call passes fixture=None.
                    owners=call_owners,  # prepared-owners-lint: allow
                )
            call_owners = () if fixture is None else (fixture, encoded, *live_owners)
            return PreparedCall(run=lambda: state.run(source, *self.weights, prep_query, kv,
                *prep_bases, **extra_kwargs), produce=None if fixture is None else fixture.produce,
                # fixture/encoded live only for benchmark_call; prepare_call passes fixture=None.
                output=prep_outputs, owners=call_owners)  # prepared-owners-lint: allow

        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: prepare(state),
            benchmark_call=lambda state: prepare(state, representative())),))

    def functional(self, *, session):
        self.layouts = (
            None if not self.write_qbf else (tuple(self.query.shape), self.query.dtype),
            (tuple(self.kv.shape), self.kv.dtype),
            (tuple(self.encoded_bases[0].shape), self.encoded_bases[0].dtype),
            None if not self.write_scale_rows else (tuple(self.encoded_bases[1].shape), self.encoded_bases[1].dtype),
            (tuple(self.encoded_bases[2].shape), self.encoded_bases[2].dtype),
        )
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.query = self.kv = self.encoded_bases = self.encoded = None

    def __call__(self, projected, *, cos=None, sin=None, live_tokens=None):
        if self.kv_rope_dim > 0:
            if cos is None or sin is None:
                raise ValueError("MLA normalization with fused KV RoPE requires cos and sin tensors")
            rope_kwargs = {"cos": cos, "sin": sin}
        else:
            if cos is not None or sin is not None:
                raise ValueError("MLA normalization cos/sin requires kv_rope_dim > 0")
            rope_kwargs = {}
        live_kwargs = (
            {"live_tokens": live_tokens}
            if (live_tokens is not None and getattr(self, "live_tokens_gating", False))
            else {}
        )
        if self.kv is None:
            q_layout, kv_layout, v_layout, r_layout, m_layout = self.layouts
            query = None if q_layout is None else torch.empty(q_layout[0], dtype=q_layout[1], device=projected.device)
            kv = torch.empty(kv_layout[0], dtype=kv_layout[1], device=projected.device)
            values_base = torch.empty(v_layout[0], dtype=v_layout[1], device=projected.device)
            scale_rows_base = (
                None if r_layout is None else torch.empty(r_layout[0], dtype=r_layout[1], device=projected.device)
            )
            scale_mma_base = torch.empty(m_layout[0], dtype=m_layout[1], device=projected.device)
            mla_norm_mxfp8.run(
                projected, *self.weights, query, kv, values_base, scale_rows_base, scale_mma_base,
                plan=self.plan, **rope_kwargs, **live_kwargs,
            )
            return query, kv, (values_base, scale_rows_base, scale_mma_base)
        run_query = self.query if self.write_qbf else None
        run_row = self.encoded_bases[1] if self.write_scale_rows else None
        mla_norm_mxfp8.run(
            projected, *self.weights, run_query, self.kv,
            self.encoded_bases[0], run_row, self.encoded_bases[2],
            plan=self.plan, **rope_kwargs, **live_kwargs,
        )
        return run_query, self.kv

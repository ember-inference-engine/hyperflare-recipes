# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared grouped low-rank attention output projection through b12x."""

import inspect

import torch
from b12x.gemm import wo_projection
from b12x.preparation import PreparedCall

from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer


class _WoBenchmarkInputs:
    """Shared deterministic benchmark tensors for grouped WO projection tuning."""

    def __init__(
        self,
        *,
        values: torch.Tensor,
        seed: torch.Tensor,
        out: torch.Tensor,
        live: torch.Tensor | None = None,
        extra_tensors: tuple[torch.Tensor, ...] = (),
        rows=None,
        positions: torch.Tensor | None = None,
        cos_sin_cache: torch.Tensor | None = None,
    ):
        self.values = values
        self.seed = seed
        self.out = out
        self.live = live
        self.extra_tensors = tuple(extra_tensors)
        self.rows = rows
        self.positions = positions
        self.cos_sin_cache = cos_sin_cache

    def reset(self) -> None:
        self.values.copy_(self.seed)

    @property
    def nbytes(self) -> int:
        tensors = (
            self.values,
            self.seed,
            self.out,
            self.live,
            self.positions,
            self.cos_sin_cache,
            *self.extra_tensors,
        )
        storage = {
            tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
            for tensor in tensors
            if tensor is not None
        }
        return sum(storage.values())


def _accepts_kwarg(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
        return name in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
    except (TypeError, ValueError):
        return False


class PreparedGroupedOutputProjection:
    def __init__(self, source, weights, output, *, session, name, workspace,
                 inv_rope=False, heads_per_group=None, nope_dim=448, rope_dim=64,
                 positions=None, cos_sin_cache=None, prequantized=False,
                 live_tokens_gating: bool = False, benchmark_live_tokens: int | None = None):
        self.weights, self.output, self.workspace = weights, output, workspace
        self.prequantized = bool(prequantized)
        self.inv_rope = bool(inv_rope)
        if self.prequantized and self.inv_rope:
            raise ValueError("prequantized grouped output projection cannot combine with inv_rope=True")
        self._fused_inv_rope = self.inv_rope and hasattr(wo_projection, "run_inv_rope_out")
        if self.prequantized:
            if not (
                hasattr(wo_projection, "run_prequantized_out")
                and hasattr(wo_projection, "input_rows_from_bases")
                and hasattr(wo_projection, "input_storage_shapes")
            ):
                raise ValueError(
                    "installed b12x wo_projection does not support prequantized grouped output projection"
                )
            if isinstance(source, tuple):
                x_q = wo_projection.input_rows_from_bases(*source, groups=weights.groups)
            else:
                x_q = source
            tokens = int(x_q.values.shape[0])
            device = x_q.values.device
            if int(x_q.values.shape[1]) != int(weights.group_width) or tokens != int(output.shape[0]):
                raise ValueError("prequantized attention output geometry does not match packed WO weights")
            invocation = {"operation": "prequantized"}
        elif self.inv_rope:
            if (heads_per_group is None or positions is None or cos_sin_cache is None
                    or source.ndim != 3
                    or source.shape[1:] != (weights.groups * heads_per_group, nope_dim + rope_dim)
                    or heads_per_group * (nope_dim + rope_dim) != weights.group_width):
                raise ValueError("inverse-RoPE attention output geometry does not match packed WO weights")
            tokens, device = source.shape[0], source.device
            self.positions = positions
            self.cos_sin_cache = cos_sin_cache
            self.heads_per_group = int(heads_per_group)
            self.nope_dim = int(nope_dim)
            self.rope_dim = int(rope_dim)
            if not self._fused_inv_rope and self.rope_dim != 64:
                raise ValueError("unfused inverse-RoPE fallback requires rope_dim == 64")
            if self._fused_inv_rope:
                invocation = {
                    "operation": "inv_rope",
                    "heads_per_group": int(heads_per_group),
                    "nope_dim": int(nope_dim),
                    "rope_dim": int(rope_dim),
                    "positions_dtype": str(positions.dtype).removeprefix("torch."),
                    "cos_sin_dtype": str(cos_sin_cache.dtype).removeprefix("torch."),
                }
            else:
                invocation = {}
        else:
            if source.shape[1:] != (weights.groups, weights.group_width):
                raise ValueError("attention output must match the packed projection groups and head width")
            tokens, device = source.shape[0], source.device
            invocation = {}
        plan_kwargs = (
            {"live_tokens_gating": True}
            if (live_tokens_gating and _accepts_kwarg(wo_projection.plan, "live_tokens_gating"))
            else {}
        )
        self.plan = wo_projection.plan(
            wo_projection.Caps(device=device, max_tokens=tokens,
                groups=weights.groups, group_width=weights.group_width, rank=weights.rank, hidden=weights.hidden),
            invocation=invocation,
            **plan_kwargs,
        )
        self.live_tokens_gating = bool(plan_kwargs)
        bench_live = (
            int(benchmark_live_tokens)
            if (self.live_tokens_gating and benchmark_live_tokens is not None)
            else None
        )
        self.operands = [tensor for packed in (weights.wo_a, weights.wo_b)
                         for tensor in (
                             packed.values,
                             *((packed.scale_rows.view(torch.uint8),) if packed.scale_rows is not None else ()),
                             packed.scale_mma.view(torch.uint8),
                         )]
        for tensor in self.operands:
            record_numeric_tensor(tensor)

        if self.prequantized:
            def call(state, rows, out, *, produce=None, owners=(), prime=(), live=None):
                scratch = planned_scratch(state.scratch_specs(), workspace)
                live_kwargs = (
                    {"live_tokens": live}
                    if (live is not None and _accepts_kwarg(state.run_prequantized, "live_tokens"))
                    else {}
                )
                return PreparedCall(
                    run=lambda: state.run_prequantized(
                        x_q=rows, weights=weights, scratch=scratch, out=out, **live_kwargs
                    ),
                    output=out, produce=produce,
                    owners=(*owners, *((live,) if live is not None else ()), weights,
                            *prime_owners(workspace, scratch, *prime)))  # prepared-owners-lint: allow (prepare_call passes owners=() and no live)

            bench_key = (
                "wo_projection",
                "prequantized",
                device,
                tokens,
                weights.groups,
                weights.group_width,
                tuple(output.shape),
                output.dtype,
                bench_live,
            )

            def make_inputs():
                generator = torch.Generator(device=device).manual_seed(4121)
                val_shape, sr_shape, sm_shape = wo_projection.input_storage_shapes(
                    tokens, weights.groups, weights.group_width)
                seed_vals = (
                    torch.randn(val_shape, dtype=torch.bfloat16, device=device, generator=generator) * 16
                ).to(torch.float8_e4m3fn)
                vals = torch.empty_like(seed_vals)
                sr = torch.full(sr_shape, 120, dtype=torch.uint8, device=device)
                sm = torch.full(sm_shape, 120, dtype=torch.uint8, device=device)
                rows = wo_projection.input_rows_from_bases(vals, sr, sm, groups=weights.groups)
                out = torch.empty_like(output)
                live = (
                    torch.tensor([bench_live], dtype=torch.int32, device=device)
                    if bench_live is not None
                    else None
                )
                return _WoBenchmarkInputs(
                    values=vals,
                    seed=seed_vals,
                    out=out,
                    live=live,
                    extra_tensors=(sr, sm),
                    rows=rows,
                )

            def benchmark(state):
                inputs = benchmark_resource(session, bench_key, make_inputs)
                return call(state, inputs.rows, inputs.out, produce=inputs.reset,
                    owners=(inputs, inputs.values, inputs.out), live=inputs.live)

            declare(session, (self.plan.request(name=name,
                prepare_call=lambda state: call(state, x_q, output, prime=(x_q,)),
                benchmark_call=benchmark),))
        elif self._fused_inv_rope:
            def call(state, values, pos, cs, out, *, produce=None, owners=(), live=None):
                scratch = planned_scratch(state.scratch_specs(), workspace)
                binding = state.bind_inv_rope(o=values, positions=pos, cos_sin_cache=cs,
                    weights=weights, heads_per_group=self.heads_per_group,
                    nope_dim=self.nope_dim, rope_dim=self.rope_dim, scratch=scratch, out=out)
                live_kwargs = (
                    {"live_tokens": live}
                    if (live is not None and _accepts_kwarg(state.run_inv_rope, "live_tokens"))
                    else {}
                )
                return PreparedCall(run=lambda: state.run_inv_rope(binding, **live_kwargs), output=out, produce=produce,
                    owners=(*owners, *((live,) if live is not None else ()), weights,
                            *prime_owners(workspace, scratch, binding)))  # prepared-owners-lint: allow (prepare_call passes owners=() and no live)

            bench_key = (
                "wo_projection",
                "inv_rope",
                source.device,
                tuple(source.shape),
                source.dtype,
                tuple(output.shape),
                output.dtype,
                tuple(positions.shape),
                positions.dtype,
                tuple(cos_sin_cache.shape),
                cos_sin_cache.dtype,
                self.rope_dim,
                bench_live,
            )

            def make_inputs():
                generator = torch.Generator(device=source.device).manual_seed(4121)
                seed = torch.randn(source.shape, dtype=source.dtype, device=source.device, generator=generator) * .125
                values, out = torch.empty_like(source), torch.empty_like(output)
                pos = torch.arange(source.shape[0], dtype=positions.dtype, device=source.device)
                cs = torch.zeros(cos_sin_cache.shape, dtype=cos_sin_cache.dtype, device=source.device)
                cs[:, :self.rope_dim // 2].fill_(1.0)
                live = (
                    torch.tensor([bench_live], dtype=torch.int32, device=source.device)
                    if bench_live is not None
                    else None
                )
                return _WoBenchmarkInputs(
                    values=values,
                    seed=seed,
                    out=out,
                    live=live,
                    positions=pos,
                    cos_sin_cache=cs,
                )

            def benchmark(state):
                inputs = benchmark_resource(session, bench_key, make_inputs)
                return call(state, inputs.values, inputs.positions, inputs.cos_sin_cache, inputs.out,
                    produce=inputs.reset, owners=(inputs, inputs.values, inputs.out), live=inputs.live)

            declare(session, (self.plan.request(name=name,
                prepare_call=lambda state: call(state, source, positions, cos_sin_cache, output),
                benchmark_call=benchmark),))
        else:
            plain_source = (source.view(source.shape[0], weights.groups, weights.group_width)
                            if self.inv_rope else source)

            def call(state, values, out, *, produce=None, owners=(), live=None):
                scratch = planned_scratch(state.scratch_specs(), workspace)
                binding = state.bind(source_tgd=values, weights=weights, scratch=scratch, out=out)
                live_kwargs = (
                    {"live_tokens": live}
                    if (live is not None and _accepts_kwarg(state.run, "live_tokens"))
                    else {}
                )
                return PreparedCall(run=lambda: state.run(binding, **live_kwargs), output=out, produce=produce,
                    owners=(*owners, *((live,) if live is not None else ()), weights,
                            *prime_owners(workspace, scratch, binding)))  # prepared-owners-lint: allow (prepare_call passes owners=() and no live)

            bench_key = (
                "wo_projection",
                "plain",
                plain_source.device,
                tuple(plain_source.shape),
                plain_source.dtype,
                tuple(output.shape),
                output.dtype,
                bench_live,
            )

            def make_inputs():
                generator = torch.Generator(device=plain_source.device).manual_seed(4121)
                seed = torch.randn(plain_source.shape, dtype=plain_source.dtype,
                                   device=plain_source.device, generator=generator) * .125
                values, out = torch.empty_like(plain_source), torch.empty_like(output)
                live = (
                    torch.tensor([bench_live], dtype=torch.int32, device=plain_source.device)
                    if bench_live is not None
                    else None
                )
                return _WoBenchmarkInputs(values=values, seed=seed, out=out, live=live)

            def benchmark(state):
                inputs = benchmark_resource(session, bench_key, make_inputs)
                return call(state, inputs.values, inputs.out, produce=inputs.reset,
                    owners=(inputs, inputs.values, inputs.out), live=inputs.live)

            declare(session, (self.plan.request(name=name,
                prepare_call=lambda state: call(state, plain_source, output), benchmark_call=benchmark),))
        register_finalizer(session, self.rebind, workspace=workspace)

    def rebind(self):
        self.scratch = planned_scratch(self.plan.scratch_specs(), self.workspace)

    def functional(self, *, session):
        self.output_layout = (tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype)
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        self.output = self.workspace = self.scratch = None
        if self.inv_rope:
            self.positions = self.cos_sin_cache = None

    def __call__(self, source, *, positions=None, cos_sin_cache=None,
                 live_tokens: torch.Tensor | None = None):
        output, scratch = self.output, self.scratch
        if output is None:
            device = (
                source.device
                if isinstance(source, torch.Tensor)
                else (source[0].device if isinstance(source, tuple) else source.values.device)
            )
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=device)
            scratch, = (torch.empty(shape, dtype=dtype, device=device) for shape, dtype in self.scratch_layout)
        use_live = live_tokens is not None and getattr(self, "live_tokens_gating", False)
        if self.prequantized:
            live_kwargs = (
                {"live_tokens": live_tokens}
                if (use_live and _accepts_kwarg(wo_projection.run_prequantized_out, "live_tokens"))
                else {}
            )
            wo_projection.run_prequantized_out(
                source, self.weights, out=output, scratch=scratch, plan=self.plan, **live_kwargs
            )
        elif self._fused_inv_rope:
            pos = self.positions if positions is None else positions
            cs = self.cos_sin_cache if cos_sin_cache is None else cos_sin_cache
            live_kwargs = (
                {"live_tokens": live_tokens}
                if (use_live and _accepts_kwarg(wo_projection.run_inv_rope_out, "live_tokens"))
                else {}
            )
            wo_projection.run_inv_rope_out(
                source, pos, cs, self.weights, out=output, scratch=scratch, plan=self.plan, **live_kwargs
            )
        elif self.inv_rope:
            from hyperflare_recipes.components.rotary import _rotate_grouped

            pos = self.positions if positions is None else positions
            cs = self.cos_sin_cache if cos_sin_cache is None else cos_sin_cache
            angles = cs if pos is None else cs.index_select(0, pos.long())
            rotated = source.clone()
            heads = rotated.shape[1]
            per_cta = 8 if heads % 8 == 0 else 4
            torch.library.wrap_triton(_rotate_grouped)[(rotated.shape[0], (heads + per_cta - 1) // per_cta)](
                rotated, angles, rotated.stride(0), rotated.stride(1), self.nope_dim, heads,
                -1, angles.ndim == 2, per_cta, num_warps=1)
            live_kwargs = (
                {"live_tokens": live_tokens}
                if (use_live and _accepts_kwarg(wo_projection.run_out, "live_tokens"))
                else {}
            )
            wo_projection.run_out(
                rotated.view(rotated.shape[0], self.weights.groups, self.weights.group_width),
                self.weights, out=output, scratch=scratch, plan=self.plan, **live_kwargs)
        else:
            live_kwargs = (
                {"live_tokens": live_tokens}
                if (use_live and _accepts_kwarg(wo_projection.run_out, "live_tokens"))
                else {}
            )
            wo_projection.run_out(
                source, self.weights, out=output, scratch=scratch, plan=self.plan, **live_kwargs
            )
        return output

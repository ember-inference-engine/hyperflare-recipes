# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contract tests for the fused-activation SwiGLU-down integration.

The child process installs minimal stand-ins for the CUDA/PyTorch packages,
imports ``hyperflare_recipes.components.dense_epilogues`` and exercises the
production query, plan, launch and dispatch functions without requiring a GPU
or an installed b12x wheel.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _contract_checks() -> None:
    from dataclasses import dataclass, fields
    import importlib
    import sys as child_sys
    import types
    from types import SimpleNamespace

    child_sys.path.insert(0, str(REPO_ROOT))

    def make_module(name: str):
        module = types.ModuleType(name)
        child_sys.modules[name] = module
        return module

    def expect(condition: bool, message: str) -> None:
        if not condition:
            raise AssertionError(message)

    # --- torch stand-ins -------------------------------------------------
    torch = make_module("torch")

    class Tensor:
        pass

    torch.Tensor = Tensor

    torch_library = make_module("torch.library")

    def custom_op(*_args, **_kwargs):
        def decorate(fn):
            def register_fake(_fake):
                return _fake

            fn.register_fake = register_fake
            return fn

        return decorate

    torch_library.custom_op = custom_op
    torch.library = torch_library

    torch_cuda = make_module("torch.cuda")

    class Stream:
        pass

    class ExternalStream(Stream):
        def __init__(self, cuda_stream, *, device=None):
            self.cuda_stream = cuda_stream
            self.device = device

    torch_cuda.Stream = Stream
    torch_cuda.ExternalStream = ExternalStream
    torch_cuda.current_stream = lambda device: ("current", device)
    torch.cuda = torch_cuda

    # --- b12x stand-ins --------------------------------------------------
    b12x = make_module("b12x")
    b12x_gemm = make_module("b12x.gemm")
    b12x.gemm = b12x_gemm
    blockscaled = make_module("b12x.gemm.blockscaled")
    b12x_gemm.blockscaled = blockscaled

    class SwiGLUDownQuery:
        pass

    class SwiGLUDownState:
        pass

    blockscaled.SWIGLU_DOWN_COMPONENT = "gemm.blockscaled_swiglu_down"
    blockscaled.SwiGLUDownQuery = SwiGLUDownQuery
    blockscaled.SwiGLUDownState = SwiGLUDownState
    blockscaled.SUPPORTS_SWIGLU_QUANTIZE_ROWS = True
    blockscaled_calls: list[tuple[tuple, dict]] = []

    def run_swiglu_down(plan, *args, residual=None, stream=None,
                        streamk_workspace=None, live_tokens=None):
        blockscaled_calls.append(
            (
                (plan, *args),
                {
                    "residual": residual,
                    "stream": stream,
                    "streamk_workspace": streamk_workspace,
                    "live_tokens": live_tokens,
                },
            )
        )

    blockscaled.run_swiglu_down = run_swiglu_down
    b12x_gemm.wo_projection = make_module("b12x.gemm.wo_projection")

    preparation = make_module("b12x.preparation")

    class PreparedCall:
        def __init__(self, run=None, owners=(), **_kwargs):
            self.run = run
            self.owners = owners

    @dataclass(frozen=True)
    class MemoryRequirements:
        scratch: tuple = ()

    class CompileJob:
        DEVICE_ORDINAL = "device_ordinal"

        def __init__(self, function, payload, selector):
            self.function = function
            self.payload = payload
            self.selector = selector

        @classmethod
        def create(cls, function, payload, selector):
            return cls(function, payload, selector)

    contract_calls: list[dict] = []

    def native_contract(*, component_id, query_type, tactics, semantic_version=1):
        contract_calls.append(
            {
                "component_id": component_id,
                "query_type": query_type,
                "tactics": tactics,
                "semantic_version": semantic_version,
            }
        )
        names = tuple(field.name for field in fields(query_type))
        return SimpleNamespace(
            component_id=component_id,
            query_type=query_type,
            encode_query=lambda query: {name: getattr(query, name) for name in names},
        )

    def custom_plan(**kwargs):
        return SimpleNamespace(**kwargs)

    loaded_programs: list[object] = []

    def load_programs(value):
        loaded_programs.append(value)
        return value

    def attach_programs(value, *dependencies):
        object.__setattr__(value, "__b12x_dependencies__", tuple(dependencies))
        return value

    preparation.PreparedCall = PreparedCall
    preparation.MemoryRequirements = MemoryRequirements
    preparation.CompileJob = CompileJob
    preparation.custom_plan = custom_plan
    preparation.load_programs = load_programs
    preparation.attach_programs = attach_programs
    preparation.get_num_sm = lambda device: 170

    preparation_types = make_module("b12x.preparation.types")
    plans_by_handle: dict[int, object] = {}

    def plan_from_handle(handle):
        try:
            return plans_by_handle[handle]
        except KeyError as exc:
            raise RuntimeError(f"unknown plan {handle}") from exc

    def require_prepared(plan, component_id, device=None):
        if plan.component_id != component_id:
            raise ValueError(f"plan belongs to {plan.component_id}, not {component_id}")
        if device is not None and getattr(device, "type", None) != "cuda":
            raise ValueError("plan and tensor device differ")
        return plan.state

    preparation_types.plan_from_handle = plan_from_handle
    preparation_types.require_prepared = require_prepared
    preparation.types = preparation_types

    quantization = make_module("b12x.quantization")
    quantization.mxfp8 = make_module("b12x.quantization.mxfp8")

    def dense_rows_storage_shapes(m, k, *, k_alignment=128):
        if k_alignment not in (64, 128):
            raise ValueError(f"unsupported k_alignment {k_alignment}")
        if (
            type(m) is not int
            or m <= 0
            or type(k) is not int
            or k <= 0
            or k % k_alignment
        ):
            raise ValueError("invalid dense MXFP8 row geometry")
        return (
            (m, k),
            (1, m, k // 32),
            (1, (m + 127) // 128, (k + 127) // 128, 32, 4, 4),
        )

    quantization.mxfp8.dense_rows_storage_shapes = dense_rows_storage_shapes

    ignition = make_module("ignition")
    ignition_preparation = make_module("ignition.preparation")
    ignition.preparation = ignition_preparation

    scratch = make_module("ignition.preparation.scratch")

    class ScratchArena:
        pass

    scratch.ScratchArena = ScratchArena
    scratch.prime_owners = lambda *owners: tuple(
        owner for owner in owners if owner is not None
    )
    ignition_preparation.scratch = scratch

    tensor_metadata = make_module("ignition.preparation.tensor_metadata")
    tensor_metadata.record_numeric_tensor = lambda tensor: tensor
    ignition_preparation.tensor_metadata = tensor_metadata

    tuning = make_module("ignition.preparation.tuning")
    tuning.declare = lambda session, requests: None
    tuning.register_finalizer = lambda session, callback, workspace=None: None
    ignition_preparation.tuning = tuning

    import hyperflare_recipes.components as components

    components.sm103_projection = make_module(
        "hyperflare_recipes.components.sm103_projection"
    )
    components.rotary = make_module("hyperflare_recipes.components.rotary")
    components.rotary._rotate_grouped = lambda *args, **kwargs: None
    fixtures = make_module("hyperflare_recipes.fixtures")
    fixtures.projection = make_module("hyperflare_recipes.fixtures.projection")
    fixtures.projection.input_factory = lambda *args, **kwargs: None
    components.native_operator = make_module(
        "hyperflare_recipes.components.native_operator"
    )
    components.native_operator.native_contract = native_contract

    dense_epilogues = importlib.import_module(
        "hyperflare_recipes.components.dense_epilogues"
    )
    fused_act = dense_epilogues.fused_act
    fused_act.public_swiglu_route_available = lambda: False

    # --- query translation ----------------------------------------------
    plain = fused_act.fused_act_swiglu_params(
        rows=32, width=2304, padded_k=2304, limit=float("inf")
    )
    limited = fused_act.fused_act_swiglu_params(
        rows=32, width=2304, padded_k=2304, limit=10.0
    )
    plain_query = dense_epilogues._fused_act_query_from_params(32, 2304, plain)
    limited_query = dense_epilogues._fused_act_query_from_params(32, 2304, limited)
    expect(
        plain_query
        == dense_epilogues.FusedActMxfp8Query(
            32, 2304, "silu_and_mul", False, 0.0, 1.0, 0.0
        ),
        "unclamped SwiGLU query must encode silu_and_mul without swiglu scalars",
    )
    expect(
        limited_query
        == dense_epilogues.FusedActMxfp8Query(
            32, 2304, "swigluoai", True, 10.0, 1.0, 0.0
        ),
        "clamped SwiGLU query must encode swigluoai with float32 scalars",
    )

    # --- capability and semantic gating ---------------------------------
    class FakeKernelModule:
        def __init__(self, *, device_supported=True, supported=True):
            self.device_supported = device_supported
            self.supported = supported

        def is_supported(self, device=None):
            return self.device_supported

        def fused_act_mxfp8_supported(self, **_kwargs):
            return self.supported

        def fused_act_mxfp8_scale_shape(
            self, m, intermediate_size, *, scale_layout="swizzled_128x4"
        ):
            return (1, (m + 127) // 128, (intermediate_size + 127) // 128, 32, 4, 4)

        def compile_fused_act_mxfp8(self, **_kwargs):
            return "bundle"

        def launch_fused_act_mxfp8(self, *_args, **_kwargs):
            return None

    real_load = fused_act.load_fused_act_module
    fused_act.load_fused_act_module = lambda module=None: FakeKernelModule()
    gating_kwargs = {
        "limit": 10.0,
        "round_silu": False,
        "clamp_after_silu": False,
        "swiglu_alpha": 1.0,
        "swiglu_beta": 0.0,
    }
    expect(
        dense_epilogues._fused_act_query(
            32, 2304, 2304, "cuda:0", **gating_kwargs
        )
        == limited_query,
        "resolved query must match the validated adapter parameters",
    )
    expect(
        dense_epilogues._fused_act_query(
            32, 2304, 2304, "cuda:0", **{**gating_kwargs, "round_silu": True}
        )
        is None,
        "round_silu has no fused-act equivalent and must keep the staged path",
    )
    expect(
        dense_epilogues._fused_act_query(
            32, 2304, 2304, "cuda:0", **{**gating_kwargs, "clamp_after_silu": True}
        )
        is None,
        "clamp_after_silu has no fused-act equivalent and must keep the staged path",
    )
    expect(
        dense_epilogues._fused_act_query(
            32,
            2304,
            2304,
            "cuda:0",
            **{**gating_kwargs, "limit": float("inf"), "swiglu_alpha": 1.5},
        )
        is None,
        "unclamped affine SwiGLU must keep the staged path",
    )
    expect(
        dense_epilogues._fused_act_query(
            32, 2304, 2368, "cuda:0", **gating_kwargs
        )
        is None,
        "padded K differing from intermediate width must keep the staged path",
    )
    expect(
        dense_epilogues._fused_act_query(
            32,
            2304,
            2304,
            "cuda:0",
            **gating_kwargs,
            live_tokens_gating=True,
        )
        is None,
        "device-side live_tokens gating has no fused-act equivalent",
    )
    fused_act.load_fused_act_module = lambda module=None: FakeKernelModule(
        device_supported=False
    )
    expect(
        dense_epilogues._fused_act_query(
            32, 2304, 2304, "cuda:0", **gating_kwargs
        )
        is None,
        "unsupported device capability must keep the staged path",
    )
    fused_act.load_fused_act_module = lambda module=None: FakeKernelModule(
        supported=False
    )
    expect(
        dense_epilogues._fused_act_query(
            32, 2304, 2304, "cuda:0", **gating_kwargs
        )
        is None,
        "unsupported kernel configuration must keep the staged path",
    )
    fused_act.load_fused_act_module = real_load

    class ExtendedKernelModule(FakeKernelModule):
        def fused_act_mxfp8_supported(
            self,
            *,
            m,
            intermediate_size,
            activation="silu_and_mul",
            w13_layout="w13",
            scale_layout="swizzled_128x4",
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            round_silu=False,
            clamp_after_silu=False,
        ):
            return self.supported

        def compile_fused_act_mxfp8(
            self,
            *,
            max_m,
            intermediate_size,
            activation="silu_and_mul",
            w13_layout="w13",
            scale_layout="swizzled_128x4",
            emit_act=False,
            emit_scale_rows=False,
            fast_math=False,
            use_pdl=True,
            round_silu=False,
            clamp_after_silu=False,
            sigmoid_div_rn=True,
            has_live_tokens=False,
            incoming_pdl=False,
            release_dependents=False,
            device_ordinal=None,
        ):
            return "bundle"

        def launch_fused_act_mxfp8(
            self,
            x,
            q_out,
            scale_out,
            *,
            act_out=None,
            scale_rows_out=None,
            activation="silu_and_mul",
            w13_layout="w13",
            scale_layout="swizzled_128x4",
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            min_amax=0.0,
            fast_math=False,
            use_pdl=True,
            round_silu=False,
            clamp_after_silu=False,
            sigmoid_div_rn=True,
            live_tokens=None,
            incoming_pdl=False,
            release_dependents=False,
            max_m=None,
            compiled=None,
        ):
            return None

    route_disabled = fused_act.public_swiglu_route_available
    fused_act.public_swiglu_route_available = lambda: True
    expect(
        dense_epilogues._fused_act_query(
            32, 2304, 2304, "cuda:0", **gating_kwargs
        )
        is None,
        "the installed transparent SwiGLU route must take precedence over a companion",
    )
    fused_act.public_swiglu_route_available = route_disabled
    fused_act.load_fused_act_module = lambda module=None: ExtendedKernelModule()
    extended_query = dense_epilogues._fused_act_query(
        32,
        2304,
        2304,
        "cuda:0",
        **{
            **gating_kwargs,
            "round_silu": True,
            "clamp_after_silu": True,
            "live_tokens_gating": True,
        },
    )
    expect(
        extended_query is not None
        and extended_query.round_silu is True
        and extended_query.clamp_after_silu is True
        and extended_query.live_tokens_gating is True,
        "extended kernels must accept round_silu, clamp_after_silu and live gating",
    )
    fused_act.load_fused_act_module = real_load

    # --- 64- and 128-aligned dense-row layout correspondence -------------
    for rows in (1, 6, 32, 129, 257):
        for width in (64, 576, 2304, 32768):
            adapter_shapes = fused_act.fused_act_storage_shapes(rows, width)
            alignments = (64, 128) if width % 128 == 0 else (64,)
            for k_alignment in alignments:
                dense_shapes = dense_epilogues.dense_rows_storage_shapes_aligned(
                    rows, width, k_alignment=k_alignment
                )
                expect(
                    dense_shapes == adapter_shapes,
                    f"adapter storage shapes must match dense layout for {rows}x{width} k={k_alignment}",
                )
            expect(
                dense_epilogues._fused_act_shapes_match_dense(
                    rows, width, adapter_shapes
                ),
                "layout guard must accept matching adapter and dense shapes",
            )
            mismatched = (
                adapter_shapes[0],
                adapter_shapes[1],
                (
                    adapter_shapes[2][0],
                    adapter_shapes[2][1],
                    adapter_shapes[2][2] + 1,
                    32,
                    4,
                    4,
                ),
            )
            expect(
                not dense_epilogues._fused_act_shapes_match_dense(
                    rows, width, mismatched
                ),
                "layout guard must reject a 6D MMA-scale tile mismatch",
            )

    # --- compile, materialize, and launch wiring ------------------------
    compiled: list[dict] = []

    def fake_compile_bundle(**kwargs):
        compiled.append(kwargs)
        return "bundle-token"

    fused_act.compile_fused_act_bundle = fake_compile_bundle
    payload = {
        "rows": 32,
        "width": 2304,
        "activation": "swigluoai",
        "limit_finite": True,
        "limit": 10.0,
        "swiglu_alpha": 1.0,
        "swiglu_beta": 0.0,
        "round_silu": False,
        "clamp_after_silu": False,
        "live_tokens_gating": False,
    }
    expect(
        dense_epilogues._compile_fused_act_job(payload, 2) == "bundle-token",
        "compile job must return the adapter bundle",
    )
    expect(
        compiled[-1]
        == {
            "device_ordinal": 2,
            "max_m": 32,
            "intermediate_size": 2304,
            "activation": "swigluoai",
            "w13_layout": "w13",
            "scale_layout": "swizzled_128x4",
            "emit_act": False,
            "emit_scale_rows": True,
            "fast_math": True,
            "use_pdl": True,
        },
        "compile job must pass the exact fused-act storage and math options",
    )
    real_pdl_compile = fused_act.fused_act_pdl_compile_launch_kwargs
    fused_act.fused_act_pdl_compile_launch_kwargs = lambda _ordinal: {
        "use_pdl": False,
        "incoming_pdl": True,
        "release_dependents": False,
    }
    expect(
        dense_epilogues._compile_fused_act_job(payload, 2) == "bundle-token",
        "compile job must forward the resolved PDL policy",
    )
    expect(
        compiled[-1]["use_pdl"] is False
        and compiled[-1]["incoming_pdl"] is True
        and compiled[-1]["release_dependents"] is False,
        "compile job must use independent PDL flags from the resolved policy",
    )
    fused_act.fused_act_pdl_compile_launch_kwargs = real_pdl_compile

    dense_epilogues._FUSED_ACT_CONTRACT = None
    plan = dense_epilogues._fused_act_plan(limited_query, "cuda:0")
    expect(
        contract_calls[-1]["component_id"] == "flare.fused_act_mxfp8",
        "companion tuning contract must use the fused-act component id",
    )
    expect(
        contract_calls[-1]["tactics"](limited_query) == ("fused_act",),
        "companion contract exposes one fused_act tactic",
    )
    jobs = plan.compile_jobs(None, None)
    expect(
        len(jobs) == 1
        and jobs[0].function
        == "hyperflare_recipes.components.dense_epilogues:_compile_fused_act_job"
        and jobs[0].selector == CompileJob.DEVICE_ORDINAL
        and jobs[0].payload == payload,
        "companion plan must declare the serialized fused-act compile job",
    )
    materialized = plan.materialize(None, SimpleNamespace(ordinal=3))
    expect(
        isinstance(materialized, dense_epilogues._PreparedFusedActMxfp8)
        and materialized.query == limited_query
        and materialized.bundle == "bundle-token"
        and loaded_programs[-1] == "bundle-token"
        and materialized.__b12x_dependencies__ == ("bundle-token",),
        "materialize must load and attach the compiled fused-act bundle",
    )

    launched: list[tuple[tuple, dict]] = []

    def fake_launch(*args, **kwargs):
        launched.append((args, kwargs))

    fused_act.launch_fused_act_mxfp8 = fake_launch
    cpu = SimpleNamespace(type="cpu")
    cuda = SimpleNamespace(type="cuda")

    class TensorStub:
        def __init__(self, device):
            self.device = device

    gate_up = TensorStub(cpu)
    values, scale_rows, scale_mma = object(), object(), object()
    materialized.run(gate_up, values, scale_rows, scale_mma)
    args, kwargs = launched[-1]
    expect(
        args == (gate_up, values, scale_mma)
        and kwargs["scale_rows"] is scale_rows
        and kwargs["activation"] == "swigluoai"
        and kwargs["swiglu_limit"] == 10.0
        and kwargs["swiglu_alpha"] == 1.0
        and kwargs["swiglu_beta"] == 0.0
        and kwargs["compiled"] == "bundle-token"
        and kwargs["max_m"] == 32
        and kwargs["stream"] is None,
        "prepared fused-act state must launch with exact argument and option mapping",
    )
    real_pdl_kwargs = fused_act.fused_act_pdl_kwargs_for_device
    fused_act.fused_act_pdl_kwargs_for_device = lambda _device: {
        "use_pdl": False,
        "incoming_pdl": True,
        "release_dependents": False,
    }
    materialized.run(gate_up, values, scale_rows, scale_mma)
    pdl_kwargs = launched[-1][1]
    expect(
        pdl_kwargs["use_pdl"] is False
        and pdl_kwargs["incoming_pdl"] is True
        and pdl_kwargs["release_dependents"] is False,
        "prepared fused-act launch must use independent PDL flags from the resolved policy",
    )
    fused_act.fused_act_pdl_kwargs_for_device = real_pdl_kwargs
    plain_state = dense_epilogues._PreparedFusedActMxfp8(plain_query, "bundle-token")
    plain_state.run(gate_up, values, scale_rows, scale_mma)
    _args, kwargs = launched[-1]
    expect(
        kwargs["activation"] == "silu_and_mul"
        and "swiglu_limit" not in kwargs
        and "swiglu_alpha" not in kwargs
        and "swiglu_beta" not in kwargs,
        "unclamped fused-act launch must omit swiglu scalars",
    )
    stream = Stream()
    plain_state.run(gate_up, values, scale_rows, scale_mma, stream=stream)
    expect(launched[-1][1]["stream"] is stream, "CUDA stream objects pass through")
    plain_state.run(
        TensorStub(cuda), values, scale_rows, scale_mma, stream=0xCAFE
    )
    expect(
        isinstance(launched[-1][1]["stream"], ExternalStream)
        and launched[-1][1]["stream"].device is cuda,
        "CUDA device integration stream handles convert with the tensor device",
    )

    # --- execution dispatch and old-quant suppression -------------------
    @dataclass(frozen=True)
    class FakeDenseState:
        swiglu_quant: object
        swiglu_quant_live: object
        query: object = None

        def run(self, *args, **kwargs):
            dense_run_calls.append((self, args, kwargs))

    class FakeQuantState:
        def __init__(self, query=None):
            self.query = query

        def run(self, *args, stream=None):
            quant_run_calls.append((args, stream))

    class FakePlan:
        def __init__(self, component_id, state):
            self.component_id = component_id
            self.state = state

    dense_run_calls: list[tuple] = []
    quant_run_calls: list[tuple] = []
    original_quant = lambda *args, **kwargs: "old"
    dense_query = SimpleNamespace(
        rows=32,
        width=2304,
        padded_k=2304,
        round_silu=False,
        clamp_after_silu=False,
        limit_finite=True,
        limit=10.0,
    )
    dense_state = FakeDenseState(
        swiglu_quant=original_quant,
        swiglu_quant_live=None,
        query=dense_query,
    )
    dense_plan = FakePlan("gemm.blockscaled_swiglu_down", dense_state)
    quant_plan = FakePlan(
        "flare.fused_act_mxfp8", FakeQuantState(query=limited_query)
    )
    values_s, sr_s, sm_s = object(), object(), object()
    wv_s, wm_s, out_s = object(), object(), object()
    dense_epilogues._run_fused_act_swiglu_down(
        dense_plan,
        quant_plan,
        gate_up,
        values_s,
        sr_s,
        sm_s,
        wv_s,
        wm_s,
        out_s,
        residual="res",
        stream=None,
        streamk_workspace="sk",
        live_tokens="lt",
    )
    quant_args, quant_stream = quant_run_calls[-1]
    ran_state, ran_args, ran_kwargs = dense_run_calls[-1]
    expect(
        quant_args[0] is gate_up
        and quant_args[1] is values_s
        and quant_args[2] is sr_s
        and quant_args[3] is sm_s
        and quant_stream is None
        and ran_args[0] is gate_up
        and ran_args[1] is values_s
        and ran_args[2] is sr_s
        and ran_args[3] is sm_s
        and ran_args[4] is wv_s
        and ran_args[5] is wm_s
        and ran_args[6] is out_s
        and ran_kwargs["residual"] == "res"
        and ran_kwargs["stream"] is None
        and ran_kwargs["streamk_workspace"] == "sk"
        and ran_kwargs["live_tokens"] == "lt"
        and dense_epilogues._validate_fused_act_companion(
            dense_state, quant_plan.state
        )
        is None
        and ran_state.swiglu_quant is dense_epilogues._noop_swiglu_quant
        and ran_state.swiglu_quant_live is dense_epilogues._noop_swiglu_quant
        and dense_state.swiglu_quant is original_quant,
        "quantizer and dense GEMM must consume identical bases with old quant suppressed",
    )
    mismatched_state = FakeDenseState(
        swiglu_quant=original_quant,
        swiglu_quant_live=None,
        query=SimpleNamespace(
            rows=32,
            width=2048,
            padded_k=2048,
            round_silu=False,
            clamp_after_silu=False,
            limit_finite=True,
            limit=10.0,
        ),
    )
    try:
        dense_epilogues._run_fused_act_swiglu_down(
            FakePlan("gemm.blockscaled_swiglu_down", mismatched_state),
            quant_plan,
            gate_up,
            values_s,
            sr_s,
            sm_s,
            wv_s,
            wm_s,
            out_s,
        )
    except ValueError as exc:
        expect(
            "geometry differs" in str(exc),
            "mismatched companion geometry must fail with a geometry error",
        )
    else:
        raise AssertionError("mismatched companion geometry must be rejected")
    try:
        dense_epilogues._run_fused_act_swiglu_down(
            dense_plan,
            quant_plan,
            gate_up,
            values_s,
            None,
            sm_s,
            wv_s,
            wm_s,
            out_s,
        )
    except ValueError as exc:
        expect(
            "scale_rows" in str(exc),
            "missing scale_rows must fail before launch",
        )
    else:
        raise AssertionError("missing scale_rows must be rejected")
    torch.cuda.current_stream = lambda device: ("normalized", device)
    cuda_gate_up = TensorStub(cuda)
    dense_epilogues._run_fused_act_swiglu_down(
        dense_plan,
        quant_plan,
        cuda_gate_up,
        values_s,
        sr_s,
        sm_s,
        wv_s,
        wm_s,
        out_s,
    )
    expect(
        quant_run_calls[-1][1] == ("normalized", cuda)
        and dense_run_calls[-1][2]["stream"] == ("normalized", cuda),
        "CUDA execution without an explicit stream must normalize to the current stream",
    )

    blockscaled_calls.clear()
    plans_by_handle[77] = dense_plan
    dense_epilogues.run_fused_swiglu_down(
        gate_up,
        values_s,
        sr_s,
        sm_s,
        wv_s,
        wm_s,
        out_s,
        77,
        residual="res",
        stream="stream",
        streamk_workspace="sk",
        live_tokens="lt",
    )
    expect(
        len(blockscaled_calls) == 1
        and blockscaled_calls[0][0][0] is dense_plan
        and blockscaled_calls[0][1]["residual"] == "res"
        and blockscaled_calls[0][1]["streamk_workspace"] == "sk"
        and blockscaled_calls[0][1]["live_tokens"] == "lt",
        "plans without a fused-act companion must execute the staged blockscaled path",
    )
    dispatched: list[tuple] = []
    original_runner = dense_epilogues._run_fused_act_swiglu_down
    dense_epilogues._run_fused_act_swiglu_down = (
        lambda *args, **kwargs: dispatched.append((args, kwargs))
    )
    class Companion:
        pass

    companion = Companion()
    dense_epilogues._FUSED_ACT_COMPANIONS[dense_plan] = companion
    dense_epilogues.run_fused_swiglu_down(
        gate_up,
        values_s,
        sr_s,
        sm_s,
        wv_s,
        wm_s,
        out_s,
        77,
    )
    expect(
        len(dispatched) == 1
        and dispatched[0][0][0] is dense_plan
        and dispatched[0][0][1] is companion,
        "registered fused-act companion must dispatch the fused quantizer path",
    )
    dense_epilogues._run_fused_act_swiglu_down = original_runner


class DenseEpiloguesFusedActContractTest(unittest.TestCase):
    def test_fused_act_integration_contract(self):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve())],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    _contract_checks()

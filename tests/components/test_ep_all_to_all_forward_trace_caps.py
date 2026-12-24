# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for PreparedEpAllToAll forward-tracing runtime isolation.

During subprocess forward compilation, Ignition replaces process-local runtime
handles (such as `b12x.comm.pcie.pcie_ep_a2a.PCIeEpAllToAll`) with an
`_Unavailable` stand-in whose `__getattr__` raises `RuntimeError` (not
`AttributeError`). Forward-traced properties and methods on
`PreparedEpAllToAll` must therefore read cached plain-Python capabilities
captured during `__init__` and never inspect `self.runtime`.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

import hyperflare_recipes.components.collectives as collectives_mod


class _Unavailable:
    """Stand-in matching `ignition.preparation.forward_metadata._Unavailable`."""

    def __init__(self, qualified_name: str) -> None:
        object.__setattr__(self, "_qualified_name", qualified_name)

    def __getattr__(self, name: str):
        qname = object.__getattribute__(self, "_qualified_name")
        raise RuntimeError(f"forward tracing accessed process-local resource {qname}.{name}")


class _FullCapRuntime:
    def __init__(
        self,
        *,
        world_size: int = 4,
        max_local_tokens: int = 8,
        hidden_size: int = 128,
        local_experts: int = 8,
        topk: int = 4,
        with_async_combine: bool = True,
        with_shadow: bool = True,
        with_prequant: bool = True,
    ) -> None:
        self.world_size = world_size
        self.max_local_tokens = max_local_tokens
        self.local_experts = local_experts
        self.total_experts = world_size * local_experts
        self.device = torch.device("cpu")
        max_ep = world_size * max_local_tokens
        self._ep_values = torch.zeros((max_ep, hidden_size), dtype=torch.float8_e4m3fn)
        self._ep_scales = torch.zeros((max_ep, hidden_size // 32), dtype=torch.uint8)
        self._ep_topk_ids = torch.full((max_ep, topk), -1, dtype=torch.int32)
        self._ep_topk_weights = torch.zeros((max_ep, topk), dtype=torch.float32)
        self._ep_valid_tokens = torch.zeros((1,), dtype=torch.int32)

        if with_shadow and with_prequant:
            self.dispatch_start = self._dispatch_shadow_prequant
        elif with_shadow:
            self.dispatch_start = self._dispatch_shadow_only
        elif with_prequant:
            self.dispatch_start = self._dispatch_prequant_only
        else:
            self.dispatch_start = self._dispatch_plain

        if with_async_combine:
            self.combine_start = self._combine_start
            self.combine_wait = self._combine_wait

    def _dispatch_shadow_prequant(
        self,
        x,
        topk_ids,
        topk_weights,
        *,
        x_q=None,
        x_sf=None,
        live_local_tokens=None,
        max_local_tokens=None,
        shadow_local_expert_id=None,
    ) -> None:
        pass

    def _dispatch_shadow_only(
        self,
        x,
        topk_ids,
        topk_weights,
        *,
        live_local_tokens=None,
        max_local_tokens=None,
        shadow_local_expert_id=None,
    ) -> None:
        pass

    def _dispatch_prequant_only(
        self,
        x,
        topk_ids,
        topk_weights,
        *,
        x_q=None,
        x_sf=None,
        live_local_tokens=None,
        max_local_tokens=None,
    ) -> None:
        pass

    def _dispatch_plain(
        self,
        x,
        topk_ids,
        topk_weights,
        *,
        live_local_tokens=None,
        max_local_tokens=None,
    ) -> None:
        pass

    def _combine_start(self, ep_out, *, live_local_tokens=None, max_local_tokens=None) -> None:
        pass

    def _combine_wait(self, ep_out, out, *, addend=None, live_local_tokens=None, max_local_tokens=None) -> None:
        pass


def _make_ep(
    runtime: _FullCapRuntime,
    *,
    with_aux_stream: bool = True,
    dispatch_codec: str = "mxfp8",
    has_prequant_mxfp8: bool = False,
) -> collectives_mod.PreparedEpAllToAll:
    ws = SimpleNamespace(
        overlap=with_aux_stream,
        auxiliary_stream=SimpleNamespace(cuda_stream=42) if with_aux_stream else None,
    )
    return collectives_mod.PreparedEpAllToAll(
        runtime,
        max_local_tokens=runtime.max_local_tokens,
        hidden_size=128,
        topk=4,
        dispatch_codec=dispatch_codec,
        has_prequant_mxfp8=has_prequant_mxfp8,
        workspace=ws,
    )


def test_prepared_ep_a2a_cached_caps_survive_unavailable_runtime_in_make_fx_and_dynamo():
    rt = _FullCapRuntime(with_async_combine=True, with_shadow=True, with_prequant=True)
    ep = _make_ep(rt, with_aux_stream=True, has_prequant_mxfp8=True)

    assert ep.supports_async_combine is True
    assert ep.supports_shadow is True
    assert ep.supports_prequant_mxfp8 is True

    # Simulate Ignition subprocess forward tracing replacing process-local runtime.
    ep.runtime = _Unavailable("b12x.comm.pcie.pcie_ep_a2a.PCIeEpAllToAll")

    # All three capability properties and shadow-table validation must succeed
    # without touching `ep.runtime`.
    assert ep.supports_async_combine is True
    assert ep.supports_shadow is True
    assert ep.supports_prequant_mxfp8 is True

    valid_shadow = torch.full((32,), -1, dtype=torch.int32)
    ep._validate_shadow_table(valid_shadow)
    with pytest.raises(ValueError, match=r"shape \(32,\)"):
        ep._validate_shadow_table(torch.full((16,), -1, dtype=torch.int32))

    # Fullgraph make_fx and torch.compile tracing across start_dispatch
    # (prequant + dynamic shadow), start_combine, and finish_combine must emit
    # async custom ops without raising or guarding on `ep.runtime`.
    def traced_step(x, x_q, x_sf, topk_ids, topk_weights, shadow, ep_out, addend):
        assert getattr(ep, "supports_async_combine", False) is True
        pending_d = ep.start_dispatch(
            x,
            topk_ids,
            topk_weights,
            prequant_values=x_q,
            prequant_scales=x_sf,
            shadow_local_expert_id=shadow,
        )
        ep.finish_dispatch(pending_d)
        pending_c = ep.start_combine(ep_out, addend=addend)
        return ep.finish_combine(pending_c)

    x = torch.zeros((8, 128), dtype=torch.bfloat16)
    x_q = torch.zeros((8, 128), dtype=torch.float8_e4m3fn)
    x_sf = torch.zeros((8, 4), dtype=torch.uint8)
    topk_ids = torch.zeros((8, 4), dtype=torch.int32)
    topk_weights = torch.ones((8, 4), dtype=torch.float32)
    ep_out = torch.zeros((32, 128), dtype=torch.bfloat16)
    addend = torch.zeros((8, 128), dtype=torch.bfloat16)

    fx_graph = make_fx(traced_step, tracing_mode="fake")(
        x, x_q, x_sf, topk_ids, topk_weights, valid_shadow, ep_out, addend
    ).graph
    ops = [str(n.target) for n in fx_graph.nodes if n.op == "call_function"]
    assert any("ep_dispatch_start_shadow_prequant" in op for op in ops), ops
    assert any("ep_combine_start" in op for op in ops), ops
    assert any("ep_combine_wait" in op for op in ops), ops

    compiled_calls: list[list[str]] = []

    def backend(gm, example_inputs):
        compiled_calls.append([str(n.target) for n in gm.graph.nodes if n.op == "call_function"])
        return lambda *_a: torch.zeros((8, 128), dtype=torch.bfloat16)

    compiled = torch.compile(traced_step, fullgraph=True, backend=backend)
    args = (x, x_q, x_sf, topk_ids, topk_weights, valid_shadow, ep_out, addend)
    compiled(*args)
    assert len(compiled_calls) == 1
    assert any("ep_dispatch_start_shadow_prequant" in op for op in compiled_calls[0]), compiled_calls[0]
    assert any("ep_combine_start" in op for op in compiled_calls[0]), compiled_calls[0]
    assert any("ep_combine_wait" in op for op in compiled_calls[0]), compiled_calls[0]

    # Mutating `ep.runtime` must not invalidate the compiled graph (no Dynamo guard on runtime).
    ep.runtime = object()
    compiled(*args)
    assert len(compiled_calls) == 1


def test_prepared_ep_a2a_negative_caps_and_uninitialized_mock_fallback():
    rt_plain = _FullCapRuntime(with_async_combine=False, with_shadow=False, with_prequant=False)
    ep_plain = _make_ep(rt_plain, with_aux_stream=True, has_prequant_mxfp8=False)
    ep_plain.runtime = _Unavailable("b12x.comm.pcie.pcie_ep_a2a.PCIeEpAllToAll")
    assert ep_plain.supports_async_combine is False
    assert ep_plain.supports_shadow is False
    assert ep_plain.supports_prequant_mxfp8 is False

    rt_no_stream = _FullCapRuntime(with_async_combine=True, with_shadow=False, with_prequant=False)
    ep_no_stream = _make_ep(rt_no_stream, with_aux_stream=False)
    ep_no_stream.runtime = _Unavailable("b12x.comm.pcie.pcie_ep_a2a.PCIeEpAllToAll")
    assert ep_no_stream.supports_async_combine is False

    # Instances constructed via `__new__` (unit test mocks) fall back to `self.runtime`.
    mock_ep = collectives_mod.PreparedEpAllToAll.__new__(collectives_mod.PreparedEpAllToAll)
    mock_ep.stream_handle = 17
    mock_ep.dispatch_codec = "mxfp8"
    mock_ep.world_size = 4
    mock_ep.runtime = SimpleNamespace(
        combine_start=lambda *a, **kw: None,
        combine_wait=lambda *a, **kw: None,
        local_experts=8,
    )
    assert mock_ep.supports_async_combine is True
    assert mock_ep.supports_shadow is False
    assert mock_ep.supports_prequant_mxfp8 is False
    mock_ep._validate_shadow_table(torch.full((32,), -1, dtype=torch.int32))

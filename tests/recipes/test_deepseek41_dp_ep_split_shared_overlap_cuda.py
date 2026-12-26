# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and graph-capture smoke test for split DP-EP shared-MLP + async EP combine."""

from __future__ import annotations

import types

import pytest


torch = pytest.importorskip("torch")


def _cuda_available() -> bool:
    return bool(torch.cuda.is_available())


class _FakeAsyncCombineRuntime:
    """Single-GPU EP combine stand-in with real CUDA stream work to verify async overlap."""

    world_size = 1

    def __init__(self, max_local_tokens: int, hidden_size: int, topk: int, device: torch.device):
        self.max_local_tokens = max_local_tokens
        self.max_ep_tokens = max_local_tokens
        self.hidden_size = hidden_size
        self.topk = topk
        self.device = device
        self._ep_values = torch.empty((max_local_tokens, hidden_size), dtype=torch.bfloat16, device=device)
        self._ep_scales = None
        self._ep_topk_ids = torch.zeros((max_local_tokens, topk), dtype=torch.int32, device=device)
        self._ep_topk_weights = torch.ones((max_local_tokens, topk), dtype=torch.float32, device=device)
        self._staged = torch.empty((max_local_tokens, hidden_size), dtype=torch.bfloat16, device=device)

    def dispatch_buffers(self, max_ep_tokens: int):
        return (
            self._ep_values[:max_ep_tokens],
            None,
            self._ep_topk_ids[:max_ep_tokens],
            self._ep_topk_weights[:max_ep_tokens],
        )

    def combine_start(self, ep_out: torch.Tensor, *, max_ep_tokens: int | None = None) -> None:
        del max_ep_tokens
        self._staged.copy_(ep_out[: self.max_local_tokens])

    def combine_wait(
        self,
        ep_out: torch.Tensor,
        *,
        out: torch.Tensor,
        addend: torch.Tensor | None = None,
        live_local_tokens: torch.Tensor | None = None,
        max_local_tokens: int | None = None,
        max_ep_tokens: int | None = None,
    ) -> None:
        del ep_out, max_local_tokens, max_ep_tokens
        if addend is None:
            out.copy_(self._staged)
        else:
            out.copy_(self._staged + addend)
        if live_local_tokens is not None:
            rows = torch.arange(self.max_local_tokens, device=out.device)
            mask = (rows < live_local_tokens[0]).unsqueeze(1)
            out.copy_(torch.where(mask, out, torch.zeros_like(out)))

    def combine(
        self,
        ep_out: torch.Tensor,
        *,
        out: torch.Tensor,
        addend: torch.Tensor | None = None,
        live_local_tokens: torch.Tensor | None = None,
        max_local_tokens: int | None = None,
        max_ep_tokens: int | None = None,
    ) -> None:
        self.combine_start(ep_out, max_ep_tokens=max_ep_tokens)
        self.combine_wait(
            ep_out,
            out=out,
            addend=addend,
            live_local_tokens=live_local_tokens,
            max_local_tokens=max_local_tokens,
            max_ep_tokens=max_ep_tokens,
        )


@pytest.mark.skipif(not _cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize("tokens", [64, 128])
def test_dp_ep_deferred_combine_addend_cuda_graph_bit_exact(tokens: int) -> None:
    """Verify deferred addend in finish_combine matches blocking combine at 0-ULP under CUDA graphs."""
    from hyperflare_recipes.components.collectives import PreparedEpAllToAll, order_barrier

    device = torch.device("cuda")
    hidden = 5120
    inter = 2304
    runtime = _FakeAsyncCombineRuntime(tokens, hidden, topk=6, device=device)
    workspace = types.SimpleNamespace(auxiliary_stream=torch.cuda.Stream(device=device), overlap=True)
    ep = PreparedEpAllToAll(
        runtime,
        max_local_tokens=tokens,
        hidden_size=hidden,
        topk=6,
        dispatch_codec="bf16",
        has_addend=True,
        workspace=workspace,
    )
    assert ep.supports_async_combine
    assert ep.supports_deferred_combine_addend

    gen = torch.Generator(device=device).manual_seed(17 + tokens)
    ep_out = torch.randn((tokens, hidden), generator=gen, device=device, dtype=torch.bfloat16)
    shared_mid = torch.randn((tokens, inter), generator=gen, device=device, dtype=torch.bfloat16)
    w_down = torch.randn((hidden, inter), generator=gen, device=device, dtype=torch.bfloat16) * 0.02
    live = torch.tensor([tokens - 13], device=device, dtype=torch.int32)

    shared_ref = shared_mid @ w_down.t()
    out_ref = ep.combine(ep_out, addend=shared_ref, live_local=live)

    out_buf = torch.empty((tokens, hidden), device=device, dtype=torch.bfloat16)

    def _run_split() -> torch.Tensor:
        comb_pending = ep.start_combine(ep_out, live_local=live)
        order_barrier(shared_mid, [comb_pending[3]])
        shared = shared_mid @ w_down.t()
        return ep.finish_combine(comb_pending, addend=shared, dependencies=(shared,))

    # Warmup before CUDA graph capture.
    out_eager = _run_split()
    torch.cuda.synchronize()
    assert torch.equal(out_eager, out_ref)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf.copy_(_run_split())
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_buf, out_ref)

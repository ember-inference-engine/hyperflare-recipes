# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA graph 0-ULP parity tests for dual-channel DP-EP TBO & CP strip-1/half-B shared-MLP combine overlap."""

from __future__ import annotations

import types
import unittest

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only stdlib environments skip GPU tests.
    torch = None


class _MockAsyncEpRuntime:
    """Single-GPU async EP All-to-All runtime modeling push/wait overlap with exact addend reduction."""

    def __init__(self, max_local: int, hidden: int, device):
        self.world_size = 1
        self.max_local_tokens = max_local
        self.max_local = max_local
        self.hidden = hidden
        self.device = device
        self._buf_vals = torch.empty((max_local, hidden), dtype=torch.bfloat16, device=device)
        self._buf_ids = torch.empty((max_local, 1), dtype=torch.int32, device=device)
        self._buf_weights = torch.empty((max_local, 1), dtype=torch.float32, device=device)
        self._ep_in_flight = torch.empty((max_local, hidden), dtype=torch.bfloat16, device=device)

    def dispatch_buffers(self, max_ep_tokens: int):
        return self._buf_vals[:max_ep_tokens], None, self._buf_ids[:max_ep_tokens], self._buf_weights[:max_ep_tokens]

    def dispatch_start(
        self,
        source,
        ids,
        weights,
        *,
        live_local_tokens,
        max_local_tokens,
    ):
        self._buf_vals[:max_local_tokens].copy_(source)
        self._buf_ids[:max_local_tokens].copy_(ids)
        self._buf_weights[:max_local_tokens].copy_(weights)

    def dispatch_wait(self, *, live_local_tokens=None, max_local_tokens, max_ep_tokens):
        return types.SimpleNamespace(
            values=self._buf_vals[:max_ep_tokens],
            scales=None,
            topk_ids=self._buf_ids[:max_ep_tokens],
            topk_weights=self._buf_weights[:max_ep_tokens],
        )

    def combine_start(self, ep_out, *, max_ep_tokens):
        self._ep_in_flight[:max_ep_tokens].copy_(ep_out[:max_ep_tokens])

    def combine_wait(
        self,
        ep_out,
        *,
        out,
        addend=None,
        live_local_tokens=None,
        max_local_tokens=None,
        max_ep_tokens=None,
    ):
        res = self._ep_in_flight[:max_local_tokens]
        if addend is not None:
            res = res + addend[:max_local_tokens]
        if live_local_tokens is not None:
            rows = torch.arange(max_local_tokens, device=out.device)
            mask = (rows < live_local_tokens[0]).unsqueeze(-1)
            res = torch.where(mask, res, torch.zeros_like(res))
        out.copy_(res)

    def combine(
        self,
        ep_out,
        *,
        out,
        addend=None,
        live_local_tokens=None,
        max_local_tokens=None,
        max_ep_tokens=None,
    ):
        self.combine_start(ep_out, max_ep_tokens=max_ep_tokens)
        self.combine_wait(
            ep_out,
            out=out,
            addend=addend,
            live_local_tokens=live_local_tokens,
            max_local_tokens=max_local_tokens,
            max_ep_tokens=max_ep_tokens,
        )


@unittest.skipIf(torch is None or not torch.cuda.is_available(), "CUDA required")
class DualChannelTboCpCombineSharedOverlapCudaTest(unittest.TestCase):
    def test_dual_channel_tbo_cuda_graph_zero_ulp_parity(self):
        from hyperflare_recipes.components.collectives import PreparedEpAllToAll
        from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer

        device = torch.device("cuda")
        torch.manual_seed(0)
        tokens, s_tok, hidden = 128, 64, 128
        w_router = torch.randn((4, hidden), dtype=torch.bfloat16, device=device) * 0.1
        w_up = torch.randn((hidden * 2, hidden), dtype=torch.bfloat16, device=device) * 0.1
        w_down = torch.randn((hidden, hidden), dtype=torch.bfloat16, device=device) * 0.1
        w_exp = torch.randn((hidden, hidden), dtype=torch.bfloat16, device=device) * 0.1

        def build_layer(*, deferred: bool):
            aux_stream = torch.cuda.Stream(device=device)
            workspace = types.SimpleNamespace(auxiliary_stream=aux_stream, overlap=True)
            ch0 = PreparedEpAllToAll(
                _MockAsyncEpRuntime(s_tok, hidden, device),
                max_local_tokens=s_tok,
                hidden_size=hidden,
                topk=1,
                dispatch_codec="bf16",
                workspace=workspace,
                session=None,
            )
            ch1 = PreparedEpAllToAll(
                _MockAsyncEpRuntime(s_tok, hidden, device),
                max_local_tokens=s_tok,
                hidden_size=hidden,
                topk=1,
                dispatch_codec="bf16",
                workspace=workspace,
                session=None,
            )
            ch0.supports_deferred_combine_addend = deferred
            ch1.supports_deferred_combine_addend = deferred

            def router_projection(x):
                return x @ w_router.T

            def router(logits, image_mask=None, num_valid_tokens=None):
                ids = logits.argmax(dim=-1, keepdim=True).to(torch.int32)
                weights = torch.sigmoid(logits.amax(dim=-1, keepdim=True).float())
                return types.SimpleNamespace(ids=ids, weights=weights)

            def shared(x, live_tokens=None):
                gu = x @ w_up.T
                g, u = gu.chunk(2, dim=-1)
                return (torch.nn.functional.silu(g) * u) @ w_down.T

            shared.accepts_live_tokens = True

            def experts(vals, ids, weights, a_scales=None, **kw):
                return ((vals @ w_exp.T).float() * weights).to(torch.bfloat16)

            layer = types.SimpleNamespace(
                ep_num_strips=2,
                ep_strip_tokens=s_tok,
                ep_tail_live=torch.tensor([s_tok], dtype=torch.int32, device=device),
                ep_a2a=ch0,
                ep_a2a_alt=ch1,
                router_projection=router_projection,
                router=router,
                shared=shared,
                experts=experts,
            )
            for name in (
                "_slice_dp_ep_tbo_strip",
                "_run_dp_ep_ffn_tbo_dual_channel",
                "_run_dp_ep_ffn_tbo",
            ):
                setattr(layer, name, types.MethodType(getattr(PreparedLayer, name), layer))
            return layer

        norm = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
        live = torch.tensor([96], dtype=torch.int32, device=device)

        ref_layer = build_layer(deferred=False)
        cand_layer = build_layer(deferred=True)

        ref_eager = ref_layer._run_dp_ep_ffn_tbo(norm, live_local=live)
        cand_eager = cand_layer._run_dp_ep_ffn_tbo(norm, live_local=live)
        torch.cuda.synchronize(device)
        self.assertTrue(torch.equal(cand_eager, ref_eager))

        # Capture candidate in a CUDA graph and verify 0-ULP replay across multiple live counts.
        static_norm = norm.clone()
        static_live = live.clone()
        # Warmup before capture.
        _ = cand_layer._run_dp_ep_ffn_tbo(static_norm, live_local=static_live)
        torch.cuda.synchronize(device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_out = cand_layer._run_dp_ep_ffn_tbo(static_norm, live_local=static_live)
        for live_val in (32, 64, 96, 128):
            static_live.fill_(live_val)
            g.replay()
            torch.cuda.synchronize(device)
            expected = ref_layer._run_dp_ep_ffn_tbo(static_norm, live_local=static_live)
            torch.cuda.synchronize(device)
            self.assertTrue(torch.equal(static_out, expected), msg=f"0-ULP mismatch at live={live_val}")


if __name__ == "__main__":
    unittest.main()

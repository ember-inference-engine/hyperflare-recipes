# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA 0-ULP bitwise parity and CUDA-graph capture tests for ``init_mhc_streams``."""

from __future__ import annotations

import os
import unittest

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only stdlib environment
    torch = None

RUN_CUDA = (
    os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"
    and torch is not None
    and torch.cuda.is_available()
)


def _eager_init_mhc_streams(embedding, *, row_indices=None):
    src = embedding if row_indices is None else torch.index_select(embedding, 0, row_indices)
    residual = src[:, None, :].expand(-1, 4, -1).contiguous()
    pre_mix = torch.zeros((residual.shape[0], 4), dtype=torch.float32, device=embedding.device)
    pre_mix[:, 0].fill_(1)
    return residual, pre_mix


@unittest.skipUnless(RUN_CUDA, "FLARE_RUN_CUDA_TESTS=1 and CUDA + torch required")
class FusedMhcStreamInitCudaTest(unittest.TestCase):
    def test_direct_and_sliced_bitwise_parity(self):
        from hyperflare_recipes.recipes.deepseek41.mhc_stream_init import init_mhc_streams

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(2026)
        for dtype, bit_view in (
            (torch.bfloat16, torch.int16),
            (torch.float16, torch.int16),
            (torch.float32, torch.int32),
        ):
            for rows, hidden in ((1, 5120), (32, 5120), (128, 5120), (1536, 5120), (17, 513)):
                emb = torch.randn((rows, hidden), generator=gen, dtype=dtype, device=device)
                actual_res, actual_pm = init_mhc_streams(emb)
                exp_res, exp_pm = _eager_init_mhc_streams(emb)
                self.assertTrue(torch.equal(actual_res.view(bit_view), exp_res.view(bit_view)))
                self.assertTrue(torch.equal(actual_pm.view(torch.int32), exp_pm.view(torch.int32)))

        # Sliced views (matching dp_ep_cp embedding[:s_tok] / embedding[s_tok:2*s_tok]) and padded stride.
        full = torch.randn((256, 5184), generator=gen, dtype=torch.bfloat16, device=device)
        for view in (full[:128, :5120], full[128:256, :5120]):
            actual_res, actual_pm = init_mhc_streams(view)
            exp_res, exp_pm = _eager_init_mhc_streams(view)
            self.assertTrue(torch.equal(actual_res.view(torch.int16), exp_res.view(torch.int16)))
            self.assertTrue(torch.equal(actual_pm.view(torch.int32), exp_pm.view(torch.int32)))

    def test_indexed_gather_bitwise_parity(self):
        from hyperflare_recipes.recipes.deepseek41.mhc_stream_init import init_mhc_streams

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(2027)
        emb = torch.randn((256, 5120), generator=gen, dtype=torch.bfloat16, device=device)
        for idx_dtype in (torch.int64, torch.int32):
            idx = torch.randint(0, 256, (96,), generator=gen, dtype=idx_dtype, device=device)
            actual_res, actual_pm = init_mhc_streams(emb, row_indices=idx)
            exp_res, exp_pm = _eager_init_mhc_streams(emb, row_indices=idx)
            self.assertTrue(torch.equal(actual_res.view(torch.int16), exp_res.view(torch.int16)))
            self.assertTrue(torch.equal(actual_pm.view(torch.int32), exp_pm.view(torch.int32)))

    def test_cuda_graph_capture_and_replay_parity(self):
        from hyperflare_recipes.recipes.deepseek41.mhc_stream_init import init_mhc_streams

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(2028)
        emb_buf = torch.randn((192, 5120), generator=gen, dtype=torch.bfloat16, device=device)
        idx_buf = torch.randint(0, 192, (64,), generator=gen, dtype=torch.int64, device=device)

        # Warmup Triton specialization before graph capture.
        _ = init_mhc_streams(emb_buf)
        _ = init_mhc_streams(emb_buf, row_indices=idx_buf)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_res, g_pm = init_mhc_streams(emb_buf)
            g_ires, g_ipm = init_mhc_streams(emb_buf, row_indices=idx_buf)

        for step in range(3):
            emb_buf.copy_(torch.randn((192, 5120), generator=gen, dtype=torch.bfloat16, device=device))
            idx_buf.copy_(torch.randint(0, 192, (64,), generator=gen, dtype=torch.int64, device=device))
            graph.replay()
            torch.cuda.synchronize()
            exp_res, exp_pm = _eager_init_mhc_streams(emb_buf)
            exp_ires, exp_ipm = _eager_init_mhc_streams(emb_buf, row_indices=idx_buf)
            self.assertTrue(torch.equal(g_res.view(torch.int16), exp_res.view(torch.int16)), f"step={step}")
            self.assertTrue(torch.equal(g_pm.view(torch.int32), exp_pm.view(torch.int32)), f"step={step}")
            self.assertTrue(torch.equal(g_ires.view(torch.int16), exp_ires.view(torch.int16)), f"step={step}")
            self.assertTrue(torch.equal(g_ipm.view(torch.int32), exp_ipm.view(torch.int32)), f"step={step}")


if __name__ == "__main__":
    unittest.main()

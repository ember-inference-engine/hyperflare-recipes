# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA bitwise parity and CUDA-graph capture tests for ``_compute_dspark_context_slots``."""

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


def _eager_slots(positions, requests, starts, counts, state_rows):
    offset = positions - starts[requests]
    count = counts[requests]
    live = (positions >= 0) & (offset < count) & (offset >= (count - 128).clamp_min(0))
    return torch.where(live, state_rows[requests] * 128 + positions % 128, -1)


@unittest.skipUnless(RUN_CUDA, "FLARE_RUN_CUDA_TESTS=1 and CUDA + torch required")
class DSparkContextSlotsCudaTest(unittest.TestCase):
    def test_bitwise_parity_across_shapes_dtypes_and_boundaries(self):
        from hyperflare_recipes.components.dspark import _compute_dspark_context_slots

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(2026)
        for idx_dtype in (torch.int32, torch.int64):
            for n_req, n_tok in ((1, 1), (1, 6), (8, 48), (32, 192), (256, 1536), (64, 513)):
                starts = torch.randint(0, 50000, (n_req,), generator=gen, dtype=idx_dtype, device=device)
                counts = torch.randint(0, 300, (n_req,), generator=gen, dtype=idx_dtype, device=device)
                counts[0] = 0
                if n_req > 1:
                    counts[1] = 128
                state_rows = torch.randint(0, 1024, (n_req,), generator=gen, dtype=torch.int64, device=device)
                requests = torch.randint(0, n_req, (n_tok,), generator=gen, dtype=idx_dtype, device=device)
                delta = torch.randint(-3, 320, (n_tok,), generator=gen, dtype=idx_dtype, device=device)
                positions = starts[requests] + delta
                pad_mask = torch.rand((n_tok,), generator=gen, device=device) < 0.25
                positions = torch.where(pad_mask, torch.full_like(positions, -1), positions)

                actual = _compute_dspark_context_slots(positions, requests, starts, counts, state_rows)
                expected = _eager_slots(positions, requests, starts, counts, state_rows)
                self.assertEqual(actual.dtype, torch.int64)
                self.assertTrue(
                    torch.equal(actual, expected),
                    msg=f"mismatch dtype={idx_dtype} n_req={n_req} n_tok={n_tok}",
                )

    def test_cuda_graph_capture_and_replay_parity(self):
        from hyperflare_recipes.components.dspark import _compute_dspark_context_slots

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(2027)
        n_req, n_tok = 64, 384
        starts = torch.randint(0, 50000, (n_req,), generator=gen, dtype=torch.int32, device=device)
        counts = torch.randint(0, 260, (n_req,), generator=gen, dtype=torch.int32, device=device)
        state_rows = torch.randint(0, 1024, (n_req,), generator=gen, dtype=torch.int64, device=device)
        requests = torch.randint(0, n_req, (n_tok,), generator=gen, dtype=torch.int32, device=device)
        positions = starts[requests] + torch.randint(-2, 270, (n_tok,), generator=gen, dtype=torch.int32, device=device)

        # Warmup before CUDA graph capture.
        _ = _compute_dspark_context_slots(positions, requests, starts, counts, state_rows)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _compute_dspark_context_slots(positions, requests, starts, counts, state_rows)

        for step in range(3):
            starts.copy_(torch.randint(0, 50000, (n_req,), generator=gen, dtype=torch.int32, device=device))
            counts.copy_(torch.randint(0, 260, (n_req,), generator=gen, dtype=torch.int32, device=device))
            state_rows.copy_(torch.randint(0, 1024, (n_req,), generator=gen, dtype=torch.int64, device=device))
            requests.copy_(torch.randint(0, n_req, (n_tok,), generator=gen, dtype=torch.int32, device=device))
            pos_new = starts[requests] + torch.randint(-2, 270, (n_tok,), generator=gen, dtype=torch.int32, device=device)
            pad_mask = torch.rand((n_tok,), generator=gen, device=device) < 0.3
            positions.copy_(torch.where(pad_mask, torch.full_like(pos_new, -1), pos_new))
            graph.replay()
            torch.cuda.synchronize()
            expected = _eager_slots(positions, requests, starts, counts, state_rows)
            self.assertTrue(torch.equal(out, expected), msg=f"CUDA graph step={step} mismatch")


if __name__ == "__main__":
    unittest.main()

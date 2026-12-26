# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA bitwise parity and CUDA-graph capture tests for ``_pack_proposal_tensors``."""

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


def _eager_pack(active_in, admitted, cand_src, draft_src, valid_src, conf_src, dst_w: int, dst_d: int):
    def _fit(t, cols):
        return t[:, :cols].contiguous() if t.shape[1] >= cols else torch.nn.functional.pad(t, (0, cols - t.shape[1]))

    return (
        active_in & admitted,
        _fit(cand_src, dst_w),
        _fit(draft_src, dst_d),
        _fit(valid_src, dst_d),
        _fit(conf_src, dst_d),
    )


@unittest.skipUnless(RUN_CUDA, "FLARE_RUN_CUDA_TESTS=1 and CUDA + torch required")
class PackedSpecProposalPackCudaTest(unittest.TestCase):
    def test_slice_pad_and_zero_copy_bitwise_parity(self):
        from hyperflare_recipes.components.packed_speculation import _pack_proposal_tensors

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(2026)
        cases = [
            # Slice wider storage (SA catalog width=16 -> non-SA verify eff_w=6)
            (1, 16, 6),
            (32, 16, 6),
            (256, 16, 6),
            (64, 6, 3),
            # Exact-width (zero-copy views + active & admitted)
            (32, 6, 6),
            # Zero-pad (narrower proposal padded to target width)
            (1, 3, 6),
            (32, 4, 6),
            (128, 2, 10),
        ]
        for batch, src_w, dst_w in cases:
            src_d, dst_d = src_w - 1, dst_w - 1
            active_in = torch.rand((batch,), generator=gen, device=device) > 0.3
            admitted = torch.rand((batch,), generator=gen, device=device) > 0.2
            cand = torch.randint(0, 129280, (batch, src_w), generator=gen, dtype=torch.int64, device=device)
            draft = torch.randint(0, 129280, (batch, src_d), generator=gen, dtype=torch.int64, device=device)
            valid = torch.rand((batch, src_d), generator=gen, device=device) > 0.25
            conf = torch.rand((batch, src_d), generator=gen, dtype=torch.float32, device=device)

            actual = _pack_proposal_tensors(
                active_in, admitted, cand, draft, valid, conf,
                dst_w=dst_w, dst_d=dst_d, allow_fuse=True, use_pdl=False,
            )
            expected = _eager_pack(active_in, admitted, cand, draft, valid, conf, dst_w, dst_d)
            for idx, (a, e) in enumerate(zip(actual, expected)):
                self.assertTrue(a.is_contiguous(), msg=f"non-contiguous out[{idx}] for {(batch, src_w, dst_w)}")
                if a.dtype == torch.float32:
                    self.assertTrue(torch.equal(a.view(torch.int32), e.view(torch.int32)), msg=f"out[{idx}]")
                else:
                    self.assertTrue(torch.equal(a, e), msg=f"out[{idx}]")

    def test_cuda_graph_capture_and_replay_parity(self):
        from hyperflare_recipes.components.packed_speculation import _pack_proposal_tensors

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(2027)
        batch = 64
        active_in = torch.rand((batch,), generator=gen, device=device) > 0.3
        admitted = torch.rand((batch,), generator=gen, device=device) > 0.2
        cand_w = torch.randint(0, 129280, (batch, 16), generator=gen, dtype=torch.int64, device=device)
        draft_w = torch.randint(0, 129280, (batch, 15), generator=gen, dtype=torch.int64, device=device)
        valid_w = torch.rand((batch, 15), generator=gen, device=device) > 0.25
        conf_w = torch.rand((batch, 15), generator=gen, dtype=torch.float32, device=device)

        cand_n = torch.randint(0, 129280, (batch, 4), generator=gen, dtype=torch.int64, device=device)
        draft_n = torch.randint(0, 129280, (batch, 3), generator=gen, dtype=torch.int64, device=device)
        valid_n = torch.rand((batch, 3), generator=gen, device=device) > 0.25
        conf_n = torch.rand((batch, 3), generator=gen, dtype=torch.float32, device=device)

        # Warmup both slice and pad specializations before capture.
        _ = _pack_proposal_tensors(active_in, admitted, cand_w, draft_w, valid_w, conf_w, dst_w=6, dst_d=5, allow_fuse=True, use_pdl=False)
        _ = _pack_proposal_tensors(active_in, admitted, cand_n, draft_n, valid_n, conf_n, dst_w=6, dst_d=5, allow_fuse=True, use_pdl=False)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_slice = _pack_proposal_tensors(active_in, admitted, cand_w, draft_w, valid_w, conf_w, dst_w=6, dst_d=5, allow_fuse=True, use_pdl=False)
            g_pad = _pack_proposal_tensors(active_in, admitted, cand_n, draft_n, valid_n, conf_n, dst_w=6, dst_d=5, allow_fuse=True, use_pdl=False)

        for step in range(3):
            active_in.copy_(torch.rand((batch,), generator=gen, device=device) > 0.4)
            admitted.copy_(torch.rand((batch,), generator=gen, device=device) > 0.3)
            cand_w.copy_(torch.randint(0, 129280, (batch, 16), generator=gen, dtype=torch.int64, device=device))
            draft_w.copy_(torch.randint(0, 129280, (batch, 15), generator=gen, dtype=torch.int64, device=device))
            valid_w.copy_(torch.rand((batch, 15), generator=gen, device=device) > 0.2)
            conf_w.copy_(torch.rand((batch, 15), generator=gen, dtype=torch.float32, device=device))
            cand_n.copy_(torch.randint(0, 129280, (batch, 4), generator=gen, dtype=torch.int64, device=device))
            draft_n.copy_(torch.randint(0, 129280, (batch, 3), generator=gen, dtype=torch.int64, device=device))
            valid_n.copy_(torch.rand((batch, 3), generator=gen, device=device) > 0.2)
            conf_n.copy_(torch.rand((batch, 3), generator=gen, dtype=torch.float32, device=device))
            graph.replay()
            torch.cuda.synchronize()
            exp_slice = _eager_pack(active_in, admitted, cand_w, draft_w, valid_w, conf_w, 6, 5)
            exp_pad = _eager_pack(active_in, admitted, cand_n, draft_n, valid_n, conf_n, 6, 5)
            for a, e in zip(g_slice, exp_slice):
                self.assertTrue(torch.equal(a, e), msg=f"slice step={step}")
            for a, e in zip(g_pad, exp_pad):
                self.assertTrue(torch.equal(a, e), msg=f"pad step={step}")


if __name__ == "__main__":
    unittest.main()

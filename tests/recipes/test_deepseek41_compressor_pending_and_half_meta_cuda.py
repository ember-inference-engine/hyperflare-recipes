# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity tests for fused PreparedCompressor half-meta and ratio-2 pending save."""

from __future__ import annotations

import os
import types
import unittest

try:
    import torch
except ImportError:  # pragma: no cover - pure-stdlib CPU test cells
    torch = None

_RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch is not None and torch.cuda.is_available()


@unittest.skipUnless(_RUN_CUDA, "requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device")
class TestCompressorPendingAndHalfMetaCUDA(unittest.TestCase):
    def test_prepare_compress_half_meta_parity_and_graph_replay(self) -> None:
        from hyperflare_recipes.recipes.deepseek41 import attention as ds_attn

        device = torch.device("cuda:0")
        for rows in (1, 8, 64):
            for half_rows in (128, 2048, 4096):
                for half_idx in (0, 1):
                    for live in (0, 1, half_rows - 1, half_rows, half_rows + 17, 2 * half_rows, 2 * half_rows + 5):
                        live_counts = torch.tensor([live, rows], dtype=torch.int32, device=device)
                        qsl_in = torch.tensor([0, live], dtype=torch.int32, device=device)
                        starts_in = torch.arange(rows, dtype=torch.int64, device=device) * 37 + 5
                        meta = types.SimpleNamespace(
                            live_counts=live_counts, query_start_loc=qsl_in, starts=starts_in
                        )
                        qsl, counts, starts = ds_attn._prepare_compress_half_meta(meta, half_rows, half_idx)
                        offset = 0 if half_idx == 0 else half_rows
                        nt_ref = (live_counts[:1] - offset).clamp(0, half_rows).to(torch.int32)
                        qsl_ref = torch.cat((qsl_in[:1], nt_ref), dim=0)
                        counts_ref = torch.cat((nt_ref, live_counts[1:2]), dim=0)
                        starts_ref = starts_in if half_idx == 0 else starts_in + half_rows
                        self.assertTrue(torch.equal(qsl, qsl_ref))
                        self.assertTrue(torch.equal(counts, counts_ref))
                        self.assertTrue(torch.equal(starts, starts_ref))
                        if half_idx == 0:
                            self.assertIs(starts, starts_in)

    def test_save_ratio2_pending_parity_with_save_hidden(self) -> None:
        from hyperflare_recipes.recipes.deepseek41 import attention as ds_attn
        from ignition.components.state import save_hidden

        device = torch.device("cuda:0")
        torch.manual_seed(7)
        for width in (384, 512):
            for gate_carry_by_pos in (False, True):
                rows, dest_rows = 8, 12
                pv = torch.randn((rows, width), dtype=torch.float32, device=device)
                pg = torch.randn((rows, width), dtype=torch.float32, device=device)
                pp = torch.tensor([0, -1, 14, -1, 22, 8, 4, 16], dtype=torch.int64, device=device)
                lengths = torch.tensor([5, 3, 0, 2, 1, 7, 4, 6], dtype=torch.int32, device=device)
                state_rows = torch.tensor([1, 2, 3, 4, 0, 12, -1, 9], dtype=torch.int64, device=device)

                dv_fused = torch.full((dest_rows, width), 42.0, dtype=torch.float32, device=device)
                dg_fused = torch.full((dest_rows, width), -13.0, dtype=torch.float32, device=device)
                dp_fused = torch.full((dest_rows, 1), 99, dtype=torch.int64, device=device)
                dv_ref = dv_fused.clone()
                dg_ref = dg_fused.clone()
                dp_ref = dp_fused.clone()

                ds_attn._save_ratio2_pending(
                    pv, pg, pp, lengths, state_rows, dv_fused, dg_fused, dp_fused,
                    gate_carry_by_pos=gate_carry_by_pos,
                )

                active = lengths > 0
                in_bounds = (state_rows > 0) & (state_rows < dest_rows)
                carry_mask = active & (pp >= 0) if gate_carry_by_pos else active
                # save_hidden checks slot > 0 without an upper-bound guard; mask the reference
                # while keeping the OOB row in the fused call above to prove upper-bound safety.
                save_hidden(pv.view(rows, -1), dv_ref, state_rows, carry_mask & in_bounds)
                save_hidden(pg.view(rows, -1), dg_ref, state_rows, carry_mask & in_bounds)
                save_hidden(pp.view(rows, -1), dp_ref, state_rows, active & in_bounds)

                self.assertTrue(torch.equal(dv_fused, dv_ref))
                self.assertTrue(torch.equal(dg_fused, dg_ref))
                self.assertTrue(torch.equal(dp_fused, dp_ref))


if __name__ == "__main__":
    unittest.main()

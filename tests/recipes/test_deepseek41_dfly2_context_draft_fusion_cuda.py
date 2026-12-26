# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity tests for fused DFly2 context save, slot-0 MTPFusion, and correction context."""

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
class TestDFly2ContextDraftFusionCUDA(unittest.TestCase):
    def test_dfly2_context_save_matches_save_hidden_across_modes(self) -> None:
        from hyperflare_recipes.recipes.deepseek41 import dfly2
        from ignition.components.state import save_hidden

        device = torch.device("cuda:0")
        torch.manual_seed(11)

        for compact, batch in ((False, 6), (True, 1), (True, 6)):
            aux_rows = 128 if (compact and batch == 1) else 256
            aux = torch.randint(0, 100000, (aux_rows, 3, 512), dtype=torch.int32, device=device)
            dest_rows = 10
            dest_fused = [torch.full((dest_rows, 512), -7, dtype=torch.int32, device=device) for _ in range(3)]
            dest_ref = [d.clone() for d in dest_fused]

            if batch == 1:
                counts = torch.tensor([17], dtype=torch.int32, device=device)
                state_rows = torch.tensor([3], dtype=torch.int64, device=device)
                qsl = torch.tensor([0, 17], dtype=torch.int32, device=device)
                starts = torch.tensor([10], dtype=torch.int64, device=device)
            else:
                counts = torch.tensor([4, 0, 6, 2, 5, 3], dtype=torch.int32, device=device)
                state_rows = torch.tensor([1, 2, 0, 10, 4, 9], dtype=torch.int64, device=device)
                qsl = torch.tensor([0, 6, 6, 12, 18, 24, 30], dtype=torch.int32, device=device)
                starts = torch.tensor([0, 10, 20, 30, 40, 50], dtype=torch.int64, device=device)

            meta = types.SimpleNamespace(starts=starts, query_start_loc=qsl, state_rows=state_rows)
            ctx = dfly2.PreparedDFly2Context.__new__(dfly2.PreparedDFly2Context)
            ctx.layers = 3
            ctx.compact = compact
            ctx.pool = types.SimpleNamespace(draft_index=lambda o: dest_fused[o])
            ctx(aux, counts, meta)

            if compact:
                if batch == 1:
                    kept = counts[0].long().clamp(max=aux.shape[0])
                    last = (kept - 1).clamp_min(0).view(1)
                else:
                    kept = counts.long().clamp(0, 128)
                    out_ends = kept.cumsum(0)
                    last = torch.where(kept > 0, (out_ends - 1).clamp(0, aux.shape[0] - 1), 0)
            else:
                last = (qsl[:-1] + counts - 1).long().clamp(0, aux.shape[0] - 1)
            active = counts > 0
            # save_hidden checks slot > 0 without an upper-bound guard; mask the reference
            # while keeping OOB state_rows[3]=10 in ctx(...) above to verify upper-bound safety.
            ref_active = active & (state_rows > 0) & (state_rows < dest_rows)
            for o in range(3):
                save_hidden(aux[last, o, :], dest_ref[o], state_rows, ref_active)
                self.assertTrue(torch.equal(dest_fused[o], dest_ref[o]))

    def test_slot0_and_idx_lengths_bitwise_parity(self) -> None:
        from hyperflare_recipes.recipes.deepseek41 import dfly2

        device = torch.device("cuda:0")
        torch.manual_seed(19)
        batch, block, hidden = 8, 6, 5120
        tokens = batch * block
        for gate_shape in ((), (1,), (hidden,)):
            emb = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
            fused = torch.randn((batch, hidden), dtype=torch.bfloat16, device=device)
            gate = torch.randn(gate_shape, dtype=torch.float32, device=device)
            starts = torch.tensor([0, 1, 5, 128, 511, 512, 600, 17], dtype=torch.int64, device=device)
            requests = torch.arange(batch, device=device, dtype=torch.int64).repeat_interleave(block)
            positions = (starts.unsqueeze(1) + torch.arange(block, device=device, dtype=torch.int64)).reshape(-1)
            positions[block : 2 * block] = -1  # inactive lane
            meta = types.SimpleNamespace(positions=positions, requests=requests, starts=starts)

            out_emb, out_ilen = dfly2._apply_dfly2_slot0_and_idx_lengths(emb, fused, gate, meta)

            delta_ref = gate.to(fused.dtype) * fused
            is_slot0 = (positions >= 0) & (positions == starts[requests]) & (starts[requests] > 0)
            emb_ref = torch.where(is_slot0[:, None], emb + delta_ref[requests], emb)
            ilen_ref = torch.where(positions >= 0, starts[requests].clamp(max=512), 0).to(torch.int32)

            self.assertTrue(torch.equal(out_emb.view(torch.uint16), emb_ref.view(torch.uint16)))
            self.assertTrue(torch.equal(out_ilen, ilen_ref))

    def test_corr_context_bitwise_parity(self) -> None:
        from hyperflare_recipes.recipes.deepseek41 import dfly2

        device = torch.device("cuda:0")
        lengths = torch.tensor([6, 0, 6, 6, 6, 0], dtype=torch.int32, device=device)
        starts = torch.tensor([0, 200, 5, 128, 133, 600], dtype=torch.int64, device=device)
        state_rows = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int64, device=device)
        meta = types.SimpleNamespace(lengths=lengths, starts=starts, state_rows=state_rows)
        window_offsets = torch.arange(128, dtype=torch.int64, device=device)

        widx, swa, ilen, sm = dfly2._build_dfly2_corr_context(meta, window_offsets)

        active = lengths > 0
        swa_ref = torch.where(active, starts.clamp(max=128), 0).to(torch.int32)
        left = (starts - 128).clamp_min(0)
        ring_pos = (left[:, None] + window_offsets[None, :]) % 128
        raw_widx = (state_rows[:, None] * 128 + ring_pos).to(torch.int32)
        widx_ref = torch.where(window_offsets[None, :] < swa_ref[:, None], raw_widx, -1)
        ilen_ref = torch.where(active, starts.clamp(max=512), 0).to(torch.int32)
        sm_ref = torch.where(active, starts, 0)

        self.assertTrue(torch.equal(widx, widx_ref))
        self.assertTrue(torch.equal(swa, swa_ref))
        self.assertTrue(torch.equal(ilen, ilen_ref))
        self.assertTrue(torch.equal(sm, sm_ref))


if __name__ == "__main__":
    unittest.main()

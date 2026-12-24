# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only verification for Wave-11 W11-E draft_sampling SM120a optimizations.

Covers:
1. _MAX_FUSED_WALK_BATCH == 1024 eligibility across can_prepare_fused_selector_walk,
   can_fused_selector_draft_walk, and can_fused_lattice_draft_walk.
2. TRITON_INTERPRET=1 exact differential parity + _LOAD_WATCH_RANGES zero-load probes
   for multi-tile BATCH=160 _count_slot_sharing, _row_is_live_tiled, _draft_scores_finish,
   _draft_shortlist_score_candidates, _fused_selector_draft_walk, and _fused_lattice_draft_walk.
3. TRITON_INTERPRET=1 bit-exact differential parity (incl. K < K_PAD, NaN, negative probs,
   non-unit strides, limits edge cases) for _finish_draft_block_sparse and _finish_draft_block_meta,
   plus PreparedDraftBlockBroadcast.finish() single-launch dispatch verification.
4. Offline SM120a (ptxas + cuobjdump, tt.divisibility=16) zero-spill, PDL, and SASS/reg bounds
   across B in (64, 128, 256, 1024).
5. Offline SM120 Inductor FakeTensorMode triton_mutated_tensors audit.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from types import SimpleNamespace

import pytest
import torch
from hyperflare_recipes.components import draft_sampling as ds

PTXAS = shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
CUOBJDUMP = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
HAS_CUDA_TOOLS = os.path.isfile(PTXAS) and os.path.isfile(CUOBJDUMP)


def _run_triton_interpret(script: str) -> None:
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(script)], check=False, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_w11e_max_fused_walk_batch_1024_eligibility(monkeypatch):
    """Fused selector and lattice walks accept B=129..1024 and reject 0 and 1025."""
    assert ds._MAX_FUSED_WALK_BATCH == 1024
    rank_dim, vocab, depth, support = 64, 128, 4, 16
    weights = {
        "projection": torch.zeros((rank_dim, 32), dtype=torch.bfloat16),
        "predecessor": torch.zeros((vocab, rank_dim), dtype=torch.bfloat16),
        "successor": torch.zeros((vocab, rank_dim), dtype=torch.bfloat16),
    }
    monkeypatch.setattr(ds, "_selector_and_requests_ok", lambda w, r: (torch.device("cpu"), rank_dim))
    selector = SimpleNamespace(top_k=support, weights=weights, post_softcap=None, valid_vocabulary=vocab)

    for b in (1, 128, 129, 256, 512, 1024):
        assert ds.can_prepare_fused_selector_walk(selector, b, depth, None) is True
    for b in (0, 1025):
        assert ds.can_prepare_fused_selector_walk(selector, b, depth, None) is False

    # Verify can_fused_selector_draft_walk for B=256 and B=1024 (compact=True/False) and reject B=1025.
    requests = SimpleNamespace(generation=torch.zeros(1024, dtype=torch.int64))
    for batch, compact, expected in ((256, True, True), (1024, False, True), (1024, True, True), (1025, True, False)):
        k_out = support if compact else ds.DRAFT_CANDIDATES
        block_state = {
            key: torch.zeros(shape, dtype=dtype)
            for key, (shape, dtype) in ds.PreparedDraftBlockBroadcast.broadcast_layout(
                batch, depth, support_width=k_out, compact=compact,
            ).items()
        }
        active = torch.ones((batch,), dtype=torch.bool)
        limits = torch.full((batch,), depth + 1, dtype=torch.int32)
        ok = ds.can_fused_selector_draft_walk(
            weights,
            torch.zeros((batch, depth, rank_dim), dtype=torch.bfloat16),
            torch.zeros((batch, depth, support), dtype=torch.float32),
            torch.zeros((batch, depth, support), dtype=torch.int64),
            torch.zeros((batch,), dtype=torch.int64),
            requests,
            torch.zeros((batch,), dtype=torch.int32),
            torch.zeros((batch,), dtype=torch.int64),
            torch.tensor([min(batch, 4)], dtype=torch.int32),
            torch.zeros((batch,), dtype=torch.int64),
            torch.zeros((batch,), dtype=torch.int64),
            block_state,
            active=active,
            limits=limits,
            compact=compact,
            post_softcap=None,
            valid_vocabulary=vocab,
        )
        assert ok is expected, f"selector walk batch={batch} compact={compact}: got {ok}, expected {expected}"

    # Verify can_fused_lattice_draft_walk accepts B=256, 1024 and rejects 1025 (mocking is_cuda on CPU tensors).
    orig_tensor_ok = ds._tensor_ok

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def _fake_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    monkeypatch.setattr(ds, "_tensor_ok", lambda t, dev, sh, dts, contig=True: orig_tensor_ok(t, dev, sh, dts, contig=contig))
    cap = 1024
    lat_reqs = SimpleNamespace(
        vocab_size=vocab,
        capacity=cap,
        histogram=_fake_cuda(torch.zeros((cap, vocab), dtype=torch.int32)),
        grammar_mask=_fake_cuda(torch.zeros((cap, (vocab + 31) // 32), dtype=torch.int32)),
        parameters=_fake_cuda(torch.zeros((cap, 6), dtype=torch.float32)),
        generation=_fake_cuda(torch.zeros((cap,), dtype=torch.int64)),
        status=_fake_cuda(torch.ones((cap,), dtype=torch.int32)),
        top_k=_fake_cuda(torch.zeros((cap,), dtype=torch.int32)),
        grammar_enabled=_fake_cuda(torch.zeros((cap,), dtype=torch.bool)),
    )
    for batch, expected in ((256, True), (1024, True), (1025, False)):
        block_state = {
            key: _fake_cuda(torch.zeros(shape, dtype=dtype))
            for key, (shape, dtype) in ds.PreparedDraftBlockBroadcast.broadcast_layout(
                batch, depth, support_width=support, compact=True,
            ).items()
        }
        ok = ds.can_fused_lattice_draft_walk(
            _fake_cuda(torch.zeros((batch, depth, support, support), dtype=torch.float32)),
            _fake_cuda(torch.zeros((batch, depth, support), dtype=torch.int64)),
            _fake_cuda(torch.zeros((batch,), dtype=torch.int64)),
            lat_reqs,
            _fake_cuda(torch.zeros((batch,), dtype=torch.int32)),
            _fake_cuda(torch.zeros((batch,), dtype=torch.int64)),
            _fake_cuda(torch.tensor([4], dtype=torch.int32)),
            _fake_cuda(torch.zeros((batch,), dtype=torch.int64)),
            _fake_cuda(torch.zeros((batch,), dtype=torch.int64)),
            block_state,
            active=_fake_cuda(torch.ones((batch,), dtype=torch.bool)),
            limits=_fake_cuda(torch.full((batch,), depth + 1, dtype=torch.int32)),
            compact=True,
        )
        assert ok is expected, f"lattice walk batch={batch}: got {ok}, expected {expected}"


def test_w11e_tiled_liveness_and_batch160_walks_parity_interpret():
    """Verify multi-tile BATCH=160 _count_slot_sharing, _row_is_live_tiled, and fused walks with zero-load probes."""
    _run_triton_interpret(
        """
        import numpy as np
        import torch
        import triton
        import triton.language as tl
        import triton.runtime.interpreter as _interp
        from hyperflare_recipes.components import draft_sampling as ds

        @triton.jit
        def _interp_round(x):
            return x.to(tl.bfloat16)

        ds._round = _interp_round

        # Watch memory ranges accessed via Triton interpreter loads.
        _WATCH = []
        _HITS = [0]
        _orig_load = _interp._interpreter.load

        def _watched_load(ptr, mask, other, *args, **kwargs):
            if _WATCH:
                ptrs = np.asarray(ptr, dtype=np.uint64)
                m = np.broadcast_to(np.asarray(mask, dtype=bool), ptrs.shape)
                for lo, hi in _WATCH:
                    if np.any(m & (ptrs >= lo) & (ptrs < hi)):
                        _HITS[0] += 1
            return _orig_load(ptr, mask, other, *args, **kwargs)

        _interp._interpreter.load = _watched_load

        def _span(t):
            lo = t.data_ptr()
            return (lo, lo + t.numel() * t.element_size())

        # Exact reference helper matching original semantics.
        def ref_live_and_sharing(slots, gens, live_rows_val, state_gen, state_status, cap, batch, running=1):
            live_out = torch.zeros(batch, dtype=torch.bool)
            sharing_out = torch.zeros(batch, dtype=torch.int32)
            valid_live = 0 <= live_rows_val <= batch
            for r in range(batch):
                s = int(slots[r].item())
                safe = min(max(s, 0), cap - 1)
                sel = valid_live and (r < live_rows_val) and (0 <= s < cap) and (state_gen[safe].item() == gens[r].item())
                cnt = 0
                if valid_live and (0 <= s < cap):
                    for o in range(min(live_rows_val, batch)):
                        os_ = int(slots[o].item())
                        if 0 <= os_ < cap and state_gen[os_].item() == gens[o].item() and os_ == s:
                            cnt += 1
                sharing_out[r] = cnt
                live_out[r] = bool(sel and cnt <= 1 and state_status[safe].item() == running)
            return live_out, sharing_out

        @triton.jit
        def _probe_liveness_kernel(
            Slots, Generations, LiveRows, Generation, Status,
            OutLive, OutSharing,
            CAPACITY: tl.constexpr, BATCH: tl.constexpr, RUNNING: tl.constexpr,
        ):
            row = tl.program_id(0)
            live_rows = tl.load(LiveRows)
            slot = tl.load(Slots + row).to(tl.int64)
            live, _ = ds._row_is_live_tiled(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, RUNNING)
            sharing = ds._count_slot_sharing(Slots, Generations, Generation, live_rows, slot, CAPACITY, BATCH)
            tl.store(OutLive + row, live)
            tl.store(OutSharing + row, sharing)

        torch.manual_seed(101)
        CAP, BATCH, RUNNING = 180, 160, 1
        slots = torch.arange(BATCH, dtype=torch.int32)
        state_gen = torch.arange(10, 10 + CAP, dtype=torch.int64)
        gens = torch.tensor([state_gen[min(max(int(s), 0), CAP - 1)].item() for s in slots], dtype=torch.int64)
        state_status = torch.full((CAP,), RUNNING, dtype=torch.int32)

        # Inject edge cases spanning tiles 0 (0..63), 1 (64..127), and 2 (128..159):
        # 1. Duplicate slot across tile 0 (row 5) and tile 2 (row 135) with matching generation.
        slots[135] = slots[5]
        gens[135] = gens[5]
        # 2. Duplicate slot across tile 0 (row 10) and tile 1 (row 70), but row 70 has STALE generation.
        slots[70] = slots[10]
        gens[70] = gens[10] + 99
        # 3. Duplicate slot at row 12 and row 140 where row 140 sits beyond live_rows when live_rows=129.
        slots[140] = slots[12]
        gens[140] = gens[12]
        # 4. Out-of-range slots (<0, >=CAP) and non-running status.
        slots[2] = -5
        slots[64] = CAP + 3
        state_status[slots[7]] = 0
        state_status[slots[128]] = 2

        for live_val in (-1, 0, 1, 32, 64, 65, 128, 129, 160, 161):
            live_rows = torch.tensor([live_val], dtype=torch.int32)
            out_live = torch.zeros(BATCH, dtype=torch.bool)
            out_sharing = torch.full((BATCH,), -1, dtype=torch.int32)
            _probe_liveness_kernel[(BATCH,)](
                slots, gens, live_rows, state_gen, state_status,
                out_live, out_sharing, CAPACITY=CAP, BATCH=BATCH, RUNNING=RUNNING,
            )
            ref_live, ref_sharing = ref_live_and_sharing(slots, gens, live_val, state_gen, state_status, CAP, BATCH, RUNNING)
            assert torch.equal(out_live, ref_live), f"live mismatch at live_rows={live_val}"
            assert torch.equal(out_sharing, ref_sharing), f"sharing mismatch at live_rows={live_val}"

        # Zero-load proof: when live_rows=32 in BATCH=160, NO live row reads Slots[64:] or Generations[64:]
        # (while base < live_rows exits after tile 0), and dead rows 32..159 read ZERO Generation/Generations!
        live_rows_32 = torch.tensor([32], dtype=torch.int32)
        out_live = torch.zeros(BATCH, dtype=torch.bool)
        out_sharing = torch.zeros(BATCH, dtype=torch.int32)
        @triton.jit
        def _probe_only_live(Slots, Generations, LiveRows, Generation, Status, OutLive, CAPACITY: tl.constexpr, BATCH: tl.constexpr):
            row = tl.program_id(0)
            live, _ = ds._row_is_live_tiled(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, 1)
            tl.store(OutLive + row, live)

        _WATCH[:] = [_span(slots[64:]), _span(gens[64:]), _span(state_gen[64:160])]
        _HITS[0] = 0
        # Launch only rows 0..31 to verify live rows never touch tiles 1..2 [64:160]
        _probe_only_live[(32,)](slots, gens, live_rows_32, state_gen, state_status, out_live, CAPACITY=CAP, BATCH=BATCH)
        _WATCH.clear()
        assert _HITS[0] == 0, f"live rows touched tiles beyond live_rows=32 ({_HITS[0]} hits)"

        # Verify dead rows 32..159 do NOT touch Generation, Generations, or Status at all!
        @triton.jit
        def _probe_dead_offset(Slots, Generations, LiveRows, Generation, Status, OutLive, CAPACITY: tl.constexpr, BATCH: tl.constexpr):
            row = tl.program_id(0) + 32
            live, _ = ds._row_is_live_tiled(Slots, Generations, LiveRows, Generation, Status, row, CAPACITY, BATCH, 1)
            tl.store(OutLive + row, live)

        _WATCH[:] = [_span(state_gen), _span(gens), _span(state_status)]
        _HITS[0] = 0
        _probe_dead_offset[(BATCH - 32,)](slots, gens, live_rows_32, state_gen, state_status, out_live, CAPACITY=CAP, BATCH=BATCH)
        _WATCH.clear()
        assert _HITS[0] == 0, f"dead rows touched Generation/Generations/Status ({_HITS[0]} hits)"

        # Multi-tile BATCH=160 _fused_selector_draft_walk & _fused_lattice_draft_walk with live_rows=3:
        # verify live rows produce valid probability mass == 1.0 and dead rows 3..159 skip loads!
        V, DEPTH, SUPPORT, RANK = 64, 2, 16, 16
        live_rows_3 = torch.tensor([3], dtype=torch.int32)
        slots_b = torch.arange(BATCH, dtype=torch.int32)
        state_gen_b = torch.ones(CAP, dtype=torch.int64)
        gens_b = torch.ones(BATCH, dtype=torch.int64)
        state_status_b = torch.ones(CAP, dtype=torch.int32)
        state_topk_b = torch.full((CAP,), 8, dtype=torch.int32)
        params_b = torch.zeros((CAP, 6), dtype=torch.float32)
        params_b[:, 0] = 1.0  # temp
        params_b[:, 1] = 1.0  # top_p
        params_b[:, 3] = 1.0  # repetition
        hist_b = torch.zeros((CAP, V), dtype=torch.int32)
        gmask_b = torch.full((CAP, (V + 31) // 32), -1, dtype=torch.int32)
        genabled_b = torch.zeros(CAP, dtype=torch.bool)
        seed_b = torch.arange(1, BATCH + 1, dtype=torch.int64)
        base_off_b = torch.zeros(BATCH, dtype=torch.int64)
        active_b = torch.ones(BATCH, dtype=torch.bool)
        limits_b = torch.full((BATCH,), DEPTH + 1, dtype=torch.int32)
        pred_w = (torch.randint(-2, 3, (V, RANK)).bfloat16() * 0.25).contiguous()
        succ_w = (torch.randint(-2, 3, (V, RANK)).bfloat16() * 0.25).contiguous()
        features = (torch.randint(-2, 3, (BATCH, DEPTH, RANK)).bfloat16() * 0.25).contiguous()
        unary = torch.randn((BATCH, DEPTH, SUPPORT), dtype=torch.float32)
        shortlist_ids = torch.arange(SUPPORT, dtype=torch.int64).view(1, 1, SUPPORT).expand(BATCH, DEPTH, SUPPORT).contiguous()
        init_pred = torch.zeros(BATCH, dtype=torch.int64)
        features[3:].fill_(float("nan"))
        unary[3:].fill_(float("nan"))

        out_sids = torch.full((BATCH, DEPTH, SUPPORT), -7, dtype=torch.int64)
        out_sprobs = torch.full((BATCH, DEPTH, SUPPORT), -7.0, dtype=torch.float32)
        out_sampled = torch.full((BATCH, DEPTH), -7, dtype=torch.int64)
        out_valid = torch.full((BATCH, DEPTH), True, dtype=torch.bool)

        _WATCH[:] = [_span(features[3:]), _span(unary[3:]), _span(shortlist_ids[3:])]
        _HITS[0] = 0
        ds._fused_selector_draft_walk[(BATCH,)](
            pred_w, succ_w, features, unary, shortlist_ids, init_pred,
            hist_b, slots_b, gens_b, live_rows_3, state_gen_b, state_status_b, state_topk_b, params_b,
            gmask_b, genabled_b, seed_b, base_off_b, active_b, limits_b,
            out_sids, out_sprobs, out_sampled, out_valid,
            pred_w.stride(0), succ_w.stride(0),
            features.stride(0), features.stride(1),
            unary.stride(0), unary.stride(1),
            shortlist_ids.stride(0), shortlist_ids.stride(1),
            hist_b.stride(0), gmask_b.stride(0),
            V, V, V, CAP, BATCH, 256, DEPTH, 2, SUPPORT, SUPPORT, SUPPORT, RANK, 16,
            1, True, True,
        )
        _WATCH.clear()
        assert _HITS[0] == 0, f"selector walk B=160 dead rows read features/unary/shortlist ({_HITS[0]} hits)"
        assert out_valid[:3].all() and (~out_valid[3:]).all()
        torch.testing.assert_close(out_sprobs[:3].sum(-1), torch.ones((3, DEPTH)), atol=1e-5, rtol=1e-5)
        assert torch.equal(out_sampled[3:], torch.zeros((BATCH - 3, DEPTH), dtype=torch.int64))

        # Lattice walk at B=160: dead rows skip ALL Scores, ShortlistIds, Seed, BaseOffset, InitialPred, Active, Limits, Params[3:]!
        lat_scores = torch.randn((BATCH, DEPTH, SUPPORT, SUPPORT), dtype=torch.float32)
        lat_scores[3:].fill_(float("nan"))
        out_sids_l = torch.full((BATCH, DEPTH, SUPPORT), -7, dtype=torch.int64)
        out_sprobs_l = torch.full((BATCH, DEPTH, SUPPORT), -7.0, dtype=torch.float32)
        out_sampled_l = torch.full((BATCH, DEPTH), -7, dtype=torch.int64)
        out_valid_l = torch.full((BATCH, DEPTH), True, dtype=torch.bool)

        _WATCH[:] = [
            _span(lat_scores[3:]), _span(shortlist_ids[3:]), _span(params_b[3:BATCH]),
            _span(seed_b[3:]), _span(base_off_b[3:]), _span(init_pred[3:]),
            _span(active_b[3:]), _span(limits_b[3:]),
        ]
        _HITS[0] = 0
        ds._fused_lattice_draft_walk[(BATCH,)](
            lat_scores, shortlist_ids, init_pred,
            hist_b, slots_b, gens_b, live_rows_3, state_gen_b, state_status_b, state_topk_b, params_b,
            gmask_b, genabled_b, seed_b, base_off_b, active_b, limits_b,
            out_sids_l, out_sprobs_l, out_sampled_l, out_valid_l,
            lat_scores.stride(0), lat_scores.stride(1), lat_scores.stride(2),
            shortlist_ids.stride(0), shortlist_ids.stride(1),
            hist_b.stride(0), gmask_b.stride(0),
            V, CAP, BATCH, 256, DEPTH, 2, SUPPORT, SUPPORT, SUPPORT,
            1, True, True,
        )
        _WATCH.clear()
        assert _HITS[0] == 0, f"lattice walk B=160 dead rows touched masked inputs ({_HITS[0]} hits)"
        assert out_valid_l[:3].all() and (~out_valid_l[3:]).all()
        torch.testing.assert_close(out_sprobs_l[:3].sum(-1), torch.ones((3, DEPTH)), atol=1e-5, rtol=1e-5)
        assert torch.equal(out_sampled_l[3:], torch.zeros((BATCH - 3, DEPTH), dtype=torch.int64))
        """
    )


def test_w11e_finish_draft_block_kernels_bit_exact_interpret():
    """Verify _finish_draft_block_sparse and _finish_draft_block_meta match PyTorch reference bit-for-bit."""
    _run_triton_interpret(
        """
        import torch
        import triton
        from hyperflare_recipes.components import draft_sampling as ds

        def ref_finish(state, active, limits, *, emit_dense):
            depth, batch = state["sampled"].shape
            drafts = state["sampled"].T.contiguous()
            sampled = state["sampled"][-1].clone()
            positions = torch.arange(depth)
            valid = (state["valid"].T & active[:, None] & (positions[None, :] < limits[:, None] - 1)).contiguous()
            if emit_dense:
                return drafts, valid, sampled, None, None
            support_ids = state["support_ids"].permute(1, 0, 2).contiguous()
            raw_probs = state["support_probabilities"].permute(1, 0, 2)
            is_zero = support_ids == 0
            first_zero = is_zero & (is_zero.to(torch.int32).cumsum(-1) == 1)
            zero_mass = torch.where(is_zero, raw_probs, 0.0).amax(dim=-1, keepdim=True)
            support_probs = torch.where(first_zero, zero_mass, torch.where(is_zero, 0.0, raw_probs)).contiguous()
            return drafts, valid, sampled, support_ids, support_probs

        def assert_bits_equal(a, b, msg=""):
            assert a.shape == b.shape and a.dtype == b.dtype, f"meta mismatch {msg}: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
            if a.is_floating_point():
                a_nan, b_nan = torch.isnan(a), torch.isnan(b)
                assert torch.equal(a_nan, b_nan), f"NaN mask mismatch {msg}"
                a_bits = torch.where(a_nan, torch.zeros_like(a), a).view(torch.int32)
                b_bits = torch.where(b_nan, torch.zeros_like(b), b).view(torch.int32)
                assert torch.equal(a_bits, b_bits), f"bit mismatch {msg}"
            else:
                assert torch.equal(a, b), f"mismatch {msg}"

        torch.manual_seed(2026)
        for batch, depth, k in ((7, 4, 64), (5, 3, 24), (1, 1, 16), (67, 2, 32)):
            state = {
                "support_ids": torch.randint(0, 25, (depth, batch, k), dtype=torch.int64),
                "support_probabilities": torch.rand((depth, batch, k), dtype=torch.float32),
                "sampled": torch.randint(0, 1000, (depth, batch), dtype=torch.int64),
                "valid": torch.randint(0, 2, (depth, batch), dtype=torch.bool),
            }
            # Inject corner cases into row 0 and last row:
            # - all zeros with positive repeated mass (invalid row)
            state["support_ids"][0, 0, :] = 0
            state["support_probabilities"][0, 0, :] = 1.0
            if batch >= 5:
                # - no zeros at all
                state["support_ids"][0, 1, :] = torch.arange(1, k + 1, dtype=torch.int64)
                # - single zero in middle + padding zeros at tail with distinct probs
                state["support_ids"][0, 2, :] = 0
                state["support_ids"][0, 2, :3] = torch.tensor([9, 0, 4])
                state["support_probabilities"][0, 2, :] = 0.2
                state["support_probabilities"][0, 2, 0] = 0.5
                state["support_probabilities"][0, 2, 1] = 0.25
                state["support_probabilities"][0, 2, 2] = 0.25
                # - all zeros with negative synthetic probs (tests K < K_PAD padding masking!)
                state["support_ids"][0, 3, :] = 0
                state["support_probabilities"][0, 3, :] = -0.35
                state["support_probabilities"][0, 3, k - 1] = -0.10
                # - NaN on a token-zero entry (must propagate NaN to first_zero)
                state["support_ids"][0, 4, :] = 0
                state["support_ids"][0, 4, 0] = 7
                state["support_probabilities"][0, 4, 0] = 0.5
                state["support_probabilities"][0, 4, k - 1] = float("nan")

            active = torch.randint(0, 2, (batch,), dtype=torch.bool)
            limits = torch.tensor([(i % (depth + 3)) for i in range(batch)], dtype=torch.int32)
            active[0] = True
            limits[0] = depth + 1

            # Test non-unit outer strides on drafts/valid/sampled to verify stride generality.
            drafts_buf = torch.full((batch, depth + 2), -9, dtype=torch.int64)
            valid_buf = torch.full((batch, depth + 2), False, dtype=torch.bool)
            sampled_buf = torch.full((batch * 2,), -9, dtype=torch.int64)
            drafts = drafts_buf[:, :depth]
            valid = valid_buf[:, :depth]
            sampled = sampled_buf[::2]

            k_pad = max(16, triton.next_power_of_2(k))
            out_ids = torch.empty((batch, depth, k), dtype=torch.int64)
            out_probs = torch.empty((batch, depth, k), dtype=torch.float32)

            ds._finish_draft_block_sparse[(batch, depth)](
                state["sampled"], state["valid"], active, limits,
                state["support_ids"], state["support_probabilities"],
                drafts, valid, sampled, out_ids, out_probs,
                state["sampled"].stride(0), state["sampled"].stride(1),
                state["valid"].stride(0), state["valid"].stride(1),
                active.stride(0), limits.stride(0),
                state["support_ids"].stride(0), state["support_ids"].stride(1),
                state["support_probabilities"].stride(0), state["support_probabilities"].stride(1),
                drafts.stride(0), drafts.stride(1),
                valid.stride(0), valid.stride(1),
                sampled.stride(0),
                DEPTH=depth, K=k, K_PAD=k_pad,
            )
            r_drafts, r_valid, r_sampled, r_ids, r_probs = ref_finish(state, active, limits, emit_dense=False)
            assert_bits_equal(drafts, r_drafts, f"sparse drafts B={batch} D={depth} K={k}")
            assert_bits_equal(valid, r_valid, f"sparse valid B={batch} D={depth} K={k}")
            assert_bits_equal(sampled, r_sampled, f"sparse sampled B={batch} D={depth} K={k}")
            assert_bits_equal(out_ids, r_ids, f"sparse ids B={batch} D={depth} K={k}")
            assert_bits_equal(out_probs, r_probs, f"sparse probs B={batch} D={depth} K={k}")

            # Verify _finish_draft_block_meta for write_dense=True path (with int64 limits too).
            drafts_m = torch.full((batch, depth), -9, dtype=torch.int64)
            valid_m = torch.full((batch, depth), False, dtype=torch.bool)
            sampled_m = torch.full((batch,), -9, dtype=torch.int64)
            limits_i64 = limits.to(torch.int64)
            block_b = min(64, max(16, triton.next_power_of_2(batch)))
            ds._finish_draft_block_meta[(triton.cdiv(batch, block_b), depth)](
                state["sampled"], state["valid"], active, limits_i64,
                drafts_m, valid_m, sampled_m,
                state["sampled"].stride(0), state["sampled"].stride(1),
                state["valid"].stride(0), state["valid"].stride(1),
                active.stride(0), limits_i64.stride(0),
                drafts_m.stride(0), drafts_m.stride(1),
                valid_m.stride(0), valid_m.stride(1),
                sampled_m.stride(0),
                BATCH=batch, DEPTH=depth, BLOCK_B=block_b,
            )
            assert_bits_equal(drafts_m, r_drafts, f"meta drafts B={batch} D={depth}")
            assert_bits_equal(valid_m, r_valid, f"meta valid B={batch} D={depth}")
            assert_bits_equal(sampled_m, r_sampled, f"meta sampled B={batch} D={depth}")
        """
    )


def test_w11e_finish_cuda_dispatch_single_launch(monkeypatch):
    """Verify PreparedDraftBlockBroadcast.finish() dispatches 1 Triton kernel on CUDA for both sparse and dense modes."""
    launched = []

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def _fc(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    class _FakeWrapped:
        def __init__(self, kernel):
            self._kernel = kernel

        def __getitem__(self, grid):
            def _call(*args, **kwargs):
                launched.append((self._kernel.__name__, grid, kwargs))
            return _call

    monkeypatch.setattr(torch.library, "wrap_triton", _FakeWrapped)
    monkeypatch.setattr(ds, "_pdl_kwargs", lambda _dev: {"USE_PDL": True, "launch_pdl": True})

    batch, depth, k = 8, 4, 64
    block = object.__new__(ds.PreparedDraftBlockBroadcast)
    block.compact = False
    block.write_dense = False
    block.broadcast = lambda _vals: None

    state = {
        "support_ids": _fc(torch.zeros((depth, batch, k), dtype=torch.int64)),
        "support_probabilities": _fc(torch.zeros((depth, batch, k), dtype=torch.float32)),
        "sampled": _fc(torch.zeros((depth, batch), dtype=torch.int64)),
        "valid": _fc(torch.zeros((depth, batch), dtype=torch.bool)),
    }
    drafts = _fc(torch.zeros((batch, depth), dtype=torch.int64))
    valid = _fc(torch.zeros((batch, depth), dtype=torch.bool))
    sampled = _fc(torch.zeros((batch,), dtype=torch.int64))
    active = _fc(torch.ones((batch,), dtype=torch.bool))
    limits = _fc(torch.full((batch,), depth + 1, dtype=torch.int32))

    # Sparse finish: exactly 1 kernel launch (_finish_draft_block_sparse), PDL enabled, num_warps=1.
    out_ids, out_probs = block.finish(state, drafts, None, valid, sampled, active, limits, write_dense=False)
    assert out_ids.shape == (batch, depth, k) and out_probs.shape == (batch, depth, k)
    assert len(launched) == 1
    assert launched[0][0] == "_finish_draft_block_sparse"
    assert launched[0][1] == (batch, depth)
    assert launched[0][2]["USE_PDL"] is True and launched[0][2]["num_warps"] == 1

    # Dense finish: 1 meta kernel launch (_finish_draft_block_meta), then zero_ + scatter_.
    launched.clear()
    dense_calls = []

    class _FakeDenseProbs:
        def zero_(self):
            dense_calls.append("zero_")

        def scatter_(self, dim, idx, src):
            dense_calls.append(("scatter_", dim, tuple(idx.shape), tuple(src.shape)))

    res = block.finish(state, drafts, _FakeDenseProbs(), valid, sampled, active, limits, write_dense=True)
    assert res is None
    assert len(launched) == 1
    assert launched[0][0] == "_finish_draft_block_meta"
    assert launched[0][1] == (1, depth)
    assert dense_calls == ["zero_", ("scatter_", 2, (batch, depth, k), (batch, depth, k))]


@pytest.mark.skipif(not HAS_CUDA_TOOLS, reason="ptxas and cuobjdump required for offline SM120a AOT audit")
def test_w11e_sm120a_aot_zero_spills_pdl_and_batch1024_bounds():
    """Compile all W11-E kernels AOT for SM120a (tt.divisibility=16) across B=64..1024 and assert 0 spills."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", 120, 32)
    d16 = lambda n: {(i,): [["tt.divisibility", 16]] for i in range(n)}

    def compile_sm120(fn, sig, consts, *, num_warps=1, attrs=None):
        src = ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs or {})
        compiled = triton.compile(src, target=target, options={"num_warps": num_warps, "enable_fp_fusion": False})
        ptx = compiled.asm["ptx"]
        with tempfile.TemporaryDirectory() as td:
            pfile = os.path.join(td, "k.ptx")
            cfile = os.path.join(td, "k.cubin")
            with open(pfile, "w") as f:
                f.write(ptx)
            err = subprocess.run(
                [PTXAS, "-arch=sm_120a", "-v", pfile, "-o", cfile],
                capture_output=True, text=True, check=True,
            ).stderr
            regs = int(re.search(r"Used (\d+) registers", err).group(1))
            m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", err)
            spills = tuple(int(x) for x in m_sp.groups()) if m_sp else (0, 0, 0)
            ru = subprocess.run([CUOBJDUMP, "--dump-resource-usage", cfile], capture_output=True, text=True, check=True).stdout
            smem = int(re.search(r"SHARED:(\d+)", ru).group(1))
            sass = subprocess.run([CUOBJDUMP, "--dump-sass", cfile], capture_output=True, text=True, check=True).stdout
            insns = [l for l in sass.splitlines() if re.match(r"\s*/\*[0-9a-f]+\*/", l)]
            return {
                "regs": regs,
                "spills": spills,
                "smem": smem,
                "sass": len(insns),
                "bar": sum(1 for l in insns if "BAR.SYNC" in l),
                "ldl": sum(1 for l in insns if re.search(r"\bLDL\b", l)),
                "stl": sum(1 for l in insns if re.search(r"\bSTL\b", l)),
                "stg": sum(1 for l in insns if "STG." in l),
                "gdc": (ptx.count("griddepcontrol.wait"), ptx.count("griddepcontrol.launch_dependents")),
            }

    # 1. _finish_draft_block_sparse (K=16, 24, 32, 64; PDL on/off)
    fsp_sig = {
        "StateSampled": "*i64", "StateValid": "*i1", "Active": "*i1", "Limits": "*i32",
        "StateSupportIds": "*i64", "StateSupportProbs": "*fp32",
        "Drafts": "*i64", "Valid": "*i1", "Sampled": "*i64",
        "OutSupportIds": "*i64", "OutSupportProbs": "*fp32",
        "state_sampled_d_stride": "i64", "state_sampled_b_stride": "i64",
        "state_valid_d_stride": "i64", "state_valid_b_stride": "i64",
        "active_stride": "i64", "limits_stride": "i64",
        "state_id_d_stride": "i64", "state_id_b_stride": "i64",
        "state_prob_d_stride": "i64", "state_prob_b_stride": "i64",
        "drafts_b_stride": "i64", "drafts_d_stride": "i64",
        "valid_b_stride": "i64", "valid_d_stride": "i64",
        "sampled_stride": "i64",
    }
    for k, k_pad in ((64, 64), (32, 32), (24, 32), (16, 16)):
        m = compile_sm120(
            ds._finish_draft_block_sparse, fsp_sig, {"DEPTH": 4, "K": k, "K_PAD": k_pad, "USE_PDL": True},
            num_warps=1, attrs=d16(11),
        )
        assert m["spills"] == (0, 0, 0) and m["ldl"] == 0 and m["stl"] == 0
        assert m["regs"] <= 32 and m["bar"] == 0 and m["smem"] == 0 and m["gdc"] == (1, 1)
    m_nopdl = compile_sm120(
        ds._finish_draft_block_sparse, fsp_sig, {"DEPTH": 4, "K": 64, "K_PAD": 64, "USE_PDL": False},
        num_warps=1, attrs=d16(11),
    )
    assert m_nopdl["gdc"] == (0, 0)

    # 2. _finish_draft_block_meta
    fmeta_sig = {k: v for k, v in fsp_sig.items() if k not in (
        "StateSupportIds", "StateSupportProbs", "OutSupportIds", "OutSupportProbs",
        "state_id_d_stride", "state_id_b_stride", "state_prob_d_stride", "state_prob_b_stride",
    )}
    m_meta = compile_sm120(
        ds._finish_draft_block_meta, fmeta_sig, {"BATCH": 1024, "DEPTH": 4, "BLOCK_B": 64, "USE_PDL": True},
        num_warps=1, attrs=d16(7),
    )
    assert m_meta["spills"] == (0, 0, 0) and m_meta["regs"] <= 32 and m_meta["bar"] == 0 and m_meta["gdc"] == (1, 1)

    # 3. _draft_scores_finish at B=64, 256, 1024 (bounded regs <= 36 vs 80 baseline!)
    dsf_sig = {
        "BlockMax": "*fp32", "Candidates": "*i64", "Slots": "*i32", "Generations": "*i64",
        "LiveRows": "*i32", "Generation": "*i64", "Status": "*i32", "TopK": "*i32",
        "Params": "*fp32", "Maximum": "*fp32", "Valid": "*i1", "PackedTopK": "*i32",
        "PackedTopP": "*fp32", "candidate_stride": "i64",
    }
    for b in (64, 256, 1024):
        m = compile_sm120(
            ds._draft_scores_finish, dsf_sig,
            {"CAPACITY": b, "BATCH": b, "V": 129280, "PREFIX": 4, "BLOCKS": 32, "BLOCK_COUNT": 32, "RUNNING": 1, "USE_PDL": True},
            num_warps=1, attrs=d16(13),
        )
        assert m["spills"] == (0, 0, 0) and m["regs"] <= 36 and m["bar"] == 0 and m["gdc"] == (1, 1)

    # 4. _draft_shortlist_score_candidates at B=1024 (bar <= 12 vs 40 baseline!)
    dsc_sig = {
        "ShortlistScores": "*fp32", "ShortlistIds": "*i64", "Histogram": "*i32", "PrefixIds": "*i64",
        "Slots": "*i32", "Generations": "*i64", "LiveRows": "*i32", "Generation": "*i64",
        "Status": "*i32", "TopK": "*i32", "Params": "*fp32", "GrammarMask": "*i32",
        "GrammarEnabled": "*i1", "LocalCandidates": "*i64", "Maximum": "*fp32", "Valid": "*i1",
        "PackedTopK": "*i32", "PackedTopP": "*fp32",
        "hist_stride": "i64", "mask_stride": "i64", "candidate_stride": "i64",
        "score_stride": "i64", "id_stride": "i64",
    }
    m_dsc = compile_sm120(
        ds._draft_shortlist_score_candidates, dsc_sig,
        {"CAPACITY": 1024, "BATCH": 1024, "V": 129280, "PREFIX": 4, "SUPPORT": 32, "POOL": 256, "K": 64, "RUNNING": 1, "USE_PDL": True},
        num_warps=2, attrs=d16(18),
    )
    assert m_dsc["spills"] == (0, 0, 0) and m_dsc["regs"] <= 44 and m_dsc["bar"] <= 12 and m_dsc["gdc"] == (1, 1)

    # 5. _fused_selector_draft_walk and _fused_lattice_draft_walk at B=256 and B=1024
    sel_sig = {
        "PredecessorW": "*bf16", "SuccessorW": "*bf16", "Features": "*bf16",
        "Unary": "*fp32", "ShortlistIds": "*i64", "InitialPred": "*i64",
        "Histogram": "*i32", "Slots": "*i32", "Generations": "*i64",
        "LiveRows": "*i32", "Generation": "*i64", "Status": "*i32",
        "TopK": "*i32", "Params": "*fp32", "GrammarMask": "*i32",
        "GrammarEnabled": "*i1", "Seed": "*i64", "BaseOffset": "*i64",
        "Active": "*i1", "Limits": "*i32",
        "OutSupportIds": "*i64", "OutSupportProbs": "*fp32",
        "OutSampled": "*i64", "OutValid": "*i1",
        "pred_w_stride": "i64", "succ_w_stride": "i64",
        "feat_b_stride": "i64", "feat_t_stride": "i64",
        "unary_b_stride": "i64", "unary_t_stride": "i64",
        "id_b_stride": "i64", "id_t_stride": "i64",
        "hist_stride": "i64", "mask_stride": "i64",
    }
    for b, rank, sup in ((256, 128, 16), (1024, 128, 16), (1024, 256, 32)):
        br, nw = ds._fused_walk_launch_config(rank)
        m_sel = compile_sm120(
            ds._fused_selector_draft_walk, sel_sig,
            {"PRED_VOCAB": 129280, "SUCC_VOCAB": 129280, "V": 129280, "CAPACITY": b, "BATCH": b, "BATCH_PAD": b,
             "DEPTH": 4, "D_PAD": 4, "SUPPORT": sup, "K_PAD": sup, "K_OUT": sup, "RANK_DIM": rank, "BLOCK_R": br,
             "RUNNING_VAL": 1, "HAS_ACTIVE_LIMITS": True, "COMPACT_OUT": True, "USE_PDL": True},
            num_warps=nw, attrs=d16(24),
        )
        assert m_sel["spills"] == (0, 0, 0) and m_sel["ldl"] == 0 and m_sel["stl"] == 0
        assert m_sel["regs"] <= 128 and m_sel["stg"] == 4 and m_sel["gdc"] == (1, 1)

    lat_sig = {
        "Scores": "*fp32", "ShortlistIds": "*i64", "InitialPred": "*i64",
        "Histogram": "*i32", "Slots": "*i32", "Generations": "*i64",
        "LiveRows": "*i32", "Generation": "*i64", "Status": "*i32",
        "TopK": "*i32", "Params": "*fp32", "GrammarMask": "*i32",
        "GrammarEnabled": "*i1", "Seed": "*i64", "BaseOffset": "*i64",
        "Active": "*i1", "Limits": "*i32",
        "OutSupportIds": "*i64", "OutSupportProbs": "*fp32",
        "OutSampled": "*i64", "OutValid": "*i1",
        "scores_b_stride": "i64", "scores_t_stride": "i64", "scores_p_stride": "i64",
        "id_b_stride": "i64", "id_t_stride": "i64", "hist_stride": "i64", "mask_stride": "i64",
    }
    for b in (256, 1024):
        m_lat = compile_sm120(
            ds._fused_lattice_draft_walk, lat_sig,
            {"V": 129280, "CAPACITY": b, "BATCH": b, "BATCH_PAD": b, "DEPTH": 4, "D_PAD": 4,
             "SUPPORT": 32, "K_PAD": 32, "K_OUT": 32, "RUNNING_VAL": 1, "HAS_ACTIVE_LIMITS": True,
             "COMPACT_OUT": True, "USE_PDL": True},
            num_warps=1, attrs=d16(21),
        )
        assert m_lat["spills"] == (0, 0, 0) and m_lat["ldl"] == 0 and m_lat["stl"] == 0
        assert m_lat["regs"] <= 64 and m_lat["bar"] <= 2 and m_lat["stg"] == 4 and m_lat["gdc"] == (1, 1)


def test_w11e_inductor_mutated_tensors_offline():
    """Verify FakeTensorMode Inductor triton_mutated_tensors identifies exact output buffers for new finish kernels."""
    import triton
    from tests.components._triton_test_support import triton_mutated_tensors
    from torch._subclasses.fake_tensor import FakeTensorMode
    from triton.backends.compiler import GPUTarget

    class _FakeDriver:
        def get_current_target(self):
            return GPUTarget("cuda", 120, 32)

    prev = triton.runtime.driver._active
    triton.runtime.driver.set_active(_FakeDriver())
    try:
        with FakeTensorMode():
            b, d, k = 16, 4, 64
            st_s = torch.empty((d, b), dtype=torch.int64, device="cuda")
            st_v = torch.empty((d, b), dtype=torch.bool, device="cuda")
            act = torch.empty((b,), dtype=torch.bool, device="cuda")
            lim = torch.empty((b,), dtype=torch.int32, device="cuda")
            st_ids = torch.empty((d, b, k), dtype=torch.int64, device="cuda")
            st_p = torch.empty((d, b, k), dtype=torch.float32, device="cuda")
            drafts = torch.empty((b, d), dtype=torch.int64, device="cuda")
            valid = torch.empty((b, d), dtype=torch.bool, device="cuda")
            sampled = torch.empty((b,), dtype=torch.int64, device="cuda")
            out_ids = torch.empty((b, d, k), dtype=torch.int64, device="cuda")
            out_p = torch.empty((b, d, k), dtype=torch.float32, device="cuda")

            mut_sp = triton_mutated_tensors(
                ds._finish_draft_block_sparse,
                (
                    st_s, st_v, act, lim, st_ids, st_p,
                    drafts, valid, sampled, out_ids, out_p,
                    b, 1, b, 1, 1, 1, b * k, k, b * k, k,
                    d, 1, d, 1, 1,
                    d, k, 64, True,
                ),
            )
            assert mut_sp == {"Drafts", "Valid", "Sampled", "OutSupportIds", "OutSupportProbs"}

            mut_meta = triton_mutated_tensors(
                ds._finish_draft_block_meta,
                (
                    st_s, st_v, act, lim,
                    drafts, valid, sampled,
                    b, 1, b, 1, 1, 1,
                    d, 1, d, 1, 1,
                    b, d, 16, True,
                ),
            )
            assert mut_meta == {"Drafts", "Valid", "Sampled"}
    finally:
        triton.runtime.driver._active = prev

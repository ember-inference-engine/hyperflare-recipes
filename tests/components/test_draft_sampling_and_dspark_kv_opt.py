# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU interpreter parity, contract, and offline SM120a AOT audits for draft_sampling and dspark KV norm+RoPE."""

from __future__ import annotations

import inspect
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap

import pytest
import torch

from hyperflare_recipes.components import draft_sampling as ds
from hyperflare_recipes.components import dspark

PTXAS = shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
CUOBJDUMP = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
HAS_CUDA_TOOLS = os.path.isfile(PTXAS) and os.path.isfile(CUOBJDUMP)


def _run_triton_interpret(script: str) -> None:
    prelude = textwrap.dedent(
        """
        import numpy as _np
        import triton as _triton
        import triton.language as _tl
        import triton.runtime.interpreter as _interp
        from hyperflare_recipes.components import draft_sampling as _ds

        # Triton 3.9 CPU interpreter quirk: int1 vector & int1 scalar promotes underlying
        # numpy mask buffer to int32; normalize masks to bool_ inside the interpreter harness.
        _orig_load = _interp._interpreter.load
        _orig_store = _interp._interpreter.store
        _LOAD_WATCH_RANGES = []
        _WATCH_HITS = [0]

        def _bool_mask_load(ptrs, mask, other, dtype):
            m_bool = _np.asarray(mask, dtype=_np.bool_)
            if _LOAD_WATCH_RANGES:
                active_ptrs = _np.asarray(ptrs, dtype=_np.uint64)[m_bool]
                if active_ptrs.size:
                    for lo, hi in _LOAD_WATCH_RANGES:
                        if _np.any((active_ptrs >= lo) & (active_ptrs < hi)):
                            _WATCH_HITS[0] += 1
            return _orig_load(ptrs, m_bool, other, dtype)

        def _bool_mask_store(ptrs, value, mask):
            return _orig_store(ptrs, value, _np.asarray(mask, dtype=_np.bool_))

        _interp._interpreter.load = _bool_mask_load
        _interp._interpreter.store = _bool_mask_store

        # Triton CPU interpreter does not implement inline PTX asm (`cvt.rn.bf16.f32`).
        @_triton.jit
        def _round_interp(x):
            return x.to(_tl.bfloat16)

        _ds._round = _round_interp
        """
    )
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", prelude + "\n" + textwrap.dedent(script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"TRITON_INTERPRET=1 subprocess failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def test_contracts_signatures_do_not_specialize_and_launch_config():
    """Preserve positional kernel signatures, do_not_specialize set, PDL defaults, and launch configs."""
    assert set(ds._draft_shortlist_score_candidates.do_not_specialize) == {
        "candidate_stride",
        "score_stride",
        "id_stride",
    }
    assert ds._pdl_kwargs(torch.device("cpu")) == {}
    assert dspark._pdl_kwargs(torch.device("cpu")) == {}

    assert ds._fused_walk_launch_config(12) == (16, 4)
    assert ds._fused_walk_launch_config(16) == (16, 4)
    assert ds._fused_walk_launch_config(64) == (64, 4)
    assert ds._fused_walk_launch_config(128) == (64, 4)
    assert ds._fused_walk_launch_config(192) == (64, 4)
    assert ds._fused_walk_launch_config(256) == (64, 8)

    for kernel in (
        ds._block_candidates,
        ds._shortlist_candidates,
        ds._select_and_sample,
        ds._restore_draft_support,
        ds._draft_scores,
        ds._draft_score_candidates,
        ds._draft_scores_finish,
        ds._draft_shortlist_score_candidates,
        ds._fused_selector_draft_walk,
        ds._fused_lattice_draft_walk,
        dspark._context_kv_norm_rope_kernel,
    ):
        sig = inspect.signature(kernel.fn)
        params = list(sig.parameters.values())
        assert params[-1].name == "USE_PDL"
        assert params[-1].default is False


def test_block_and_shortlist_candidates_parity_interpret():
    """Verify _kth_largest_u32 (k==1, uniform, -inf, NaN, +/-0.0) and 128-bit shortlist bitmask dedup."""
    _run_triton_interpret(
        """
        import torch
        from hyperflare_recipes.components import draft_sampling as ds

        torch.manual_seed(17)
        V, K, SUPPORT, POOL = 256, 64, 32, 256

        # 1. _block_candidates across greedy k=1, ties, -inf, NaN/+inf, signed zeros, normal scores.
        B = 6
        scores = torch.randn((B, V), dtype=torch.float32)
        scores[1].fill_(2.25)
        scores[2].fill_(-float("inf"))
        scores[3, 17] = float("nan")
        scores[3, 19] = float("inf")
        scores[4, :30] = -0.0
        scores[4, 30:60] = 0.0
        scores[4, 60:] = -5.0
        topk = torch.tensor([1, 64, 8, 5, 16, 1], dtype=torch.int32)
        probs = torch.ones((B, V), dtype=torch.float32)
        cand = torch.empty((B, 1, K), dtype=torch.int64)
        ds._block_candidates[(B, 1)](scores, probs, topk, cand, V, 1, V, K)
        assert torch.equal(probs, torch.zeros_like(probs))

        def orderable_ref(x: torch.Tensor) -> torch.Tensor:
            bits = x.view(torch.int32).clone()
            bits = torch.where(x == 0.0, torch.zeros_like(bits), bits)
            ordered = torch.where(bits < 0, bits ^ 2147483647, bits)
            return torch.where(torch.isnan(x), torch.full_like(ordered, 2147483647), ordered)

        for r in range(B):
            ord_r = orderable_ref(scores[r])
            k_eff = max(1, min(int(topk[r].item()), K))
            sorted_vals, _ = torch.sort(ord_r, descending=True)
            pivot = int(sorted_vals[k_eff - 1].item())
            above = ord_r > pivot
            tied = ord_r == pivot
            kept_idx = torch.cat([above.nonzero().flatten(), tied.nonzero().flatten()])[:K]
            ref_keys = torch.full((K,), -9223372036854775808, dtype=torch.int64)
            ref_keys[: kept_idx.numel()] = (ord_r[kept_idx].to(torch.int64) << 32) | (2147483647 - kept_idx).to(torch.int64)
            assert torch.equal(cand[r, 0], ref_keys), f"block_candidates mismatch on row {r}"

        # 2. _shortlist_candidates 128-bit bitmask dedup across boundary IDs (0, 63, 64, 95, 127, 128, <0, >=V, dups).
        for support in (1, 16, 32, 64):
            ids = torch.full((4, support), -1, dtype=torch.int64)
            ids[0] = torch.randperm(V)[:support]
            boundary = [0, 63, 64, 65, 95, 127, 128, -1, V, 5, 5]
            for j in range(support):
                ids[1, j] = boundary[j] if j < len(boundary) else (10 + j)
            ids[2] = torch.arange(support, dtype=torch.int64) % max(1, min(7, support))
            ids[3] = torch.arange(support, dtype=torch.int64)
            sc = torch.randn((4, V), dtype=torch.float32)
            out = torch.empty((4, POOL), dtype=torch.int64)
            ds._shortlist_candidates[(4,)](sc, ids, out, ids.stride(0), V, support, POOL, K)
            for r in range(4):
                s_set = set(ids[r].tolist())
                ref = torch.full((POOL,), -9223372036854775808, dtype=torch.int64)
                for idx in range(POOL):
                    if idx < support:
                        tok = int(ids[r, idx].item())
                        present = 0 <= tok < V
                    else:
                        tok = idx - support
                        present = (0 <= tok < K + support) and (tok < V) and (tok not in s_set)
                    if present:
                        o = int(orderable_ref(sc[r, tok : tok + 1]).item())
                        ref[idx] = (o << 32) | (2147483647 - tok)
                assert torch.equal(out[r], ref), f"shortlist_candidates mismatch support={support} row={r}"

        # 3. _draft_score_candidates matches _draft_scores + _block_candidates bit-for-bit (with & without bias).
        cap, prefix = 4, 2
        hist = torch.randint(0, 4, (cap, V), dtype=torch.int32)
        prefix_ids = torch.tensor([[3, 7], [0, 0], [5, 9], [1, 2]], dtype=torch.int64)
        slots = torch.arange(4, dtype=torch.int32)
        params = torch.tensor([
            [1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            [0.7, 0.9, 0.0, 1.2, 0.1, 0.05],
            [1.0, 1.0, 0.0, 1.0, -0.0, -0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        ], dtype=torch.float32)
        gmask = torch.full((cap, V // 32), -1, dtype=torch.int32)
        gmask[1, 0] = 0x55555555
        genabled = torch.tensor([False, True, False, False], dtype=torch.bool)
        req_topk = torch.tensor([1, 12, 0, 64], dtype=torch.int32)
        logits_bf16 = torch.randn((4, V), dtype=torch.bfloat16)
        bias_bf16 = torch.randn((4, V), dtype=torch.bfloat16)
        logits_fp32 = logits_bf16.float() + bias_bf16.float()
        sc_ref = torch.empty((4, V), dtype=torch.float32)
        bmax_ref = torch.empty((4, 1), dtype=torch.float32)
        ds._draft_scores[(4, 1)](logits_fp32, hist, prefix_ids, slots, params, gmask, genabled, sc_ref, bmax_ref,
                                 hist.stride(0), gmask.stride(0), prefix_ids.stride(0), cap, V, prefix, V, 1)
        eff_topk = torch.where(req_topk > 0, req_topk, V)
        p_ref = torch.ones((4, V), dtype=torch.float32)
        c_ref = torch.empty((4, 1, K), dtype=torch.int64)
        ds._block_candidates[(4, 1)](sc_ref, p_ref, eff_topk, c_ref, V, 1, V, K)

        p_fused = torch.ones((4, V), dtype=torch.float32)
        c_fused = torch.empty((4, 1, K), dtype=torch.int64)
        bmax_fused = torch.empty((4, 1), dtype=torch.float32)
        ds._draft_score_candidates[(4, 1)](
            logits_bf16, bias_bf16, hist, prefix_ids, slots, params, gmask, genabled,
            req_topk, p_fused, c_fused, bmax_fused,
            hist.stride(0), gmask.stride(0), prefix_ids.stride(0), logits_bf16.stride(0), bias_bf16.stride(0),
            True, cap, V, prefix, V, 1, K,
        )
        assert torch.equal(c_fused, c_ref)
        assert torch.equal(p_fused, p_ref)
        torch.testing.assert_close(bmax_fused, bmax_ref, atol=0.0, rtol=0.0, equal_nan=True)

        # 4. Non-canonical NaN payload at temperature=1.0 must match draft_scores_reference bit-for-bit.
        from tests.components.draft_score_reference import draft_scores_reference

        nan_logits = torch.randn((2, V), dtype=torch.float32)
        nan_logits[0, 2] = torch.tensor([-0x003FFFFF], dtype=torch.int32).view(torch.float32).item()  # negative payload NaN
        nan_logits[1, 3] = torch.tensor([0x7FC01234], dtype=torch.int32).view(torch.float32).item()
        nan_params = torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
        nan_slots = torch.tensor([0, 1], dtype=torch.int32)
        nan_ge = torch.tensor([False, False], dtype=torch.bool)
        sc_got = torch.empty_like(nan_logits)
        sc_exp = torch.empty_like(nan_logits)
        bm_got = torch.empty((2, 1), dtype=torch.float32)
        bm_exp = torch.empty((2, 1), dtype=torch.float32)
        ds._draft_scores[(2, 1)](
            nan_logits, hist, prefix_ids[:2], nan_slots, nan_params, gmask, nan_ge, sc_got, bm_got,
            hist.stride(0), gmask.stride(0), prefix_ids.stride(0), cap, V, prefix, V, 1,
        )
        draft_scores_reference[(2, 1)](
            nan_logits, hist, prefix_ids[:2], nan_slots, nan_params, gmask, nan_ge, sc_exp, bm_exp,
            hist.stride(0), gmask.stride(0), prefix_ids.stride(0), cap, V, prefix, V, 1,
        )
        assert torch.equal(sc_got.view(torch.int32), sc_exp.view(torch.int32))
        """
    )


def test_select_sample_restore_and_shortlist_score_parity_interpret():
    """Verify tl.topk _select_and_sample, register-resident support, _restore_draft_support, and shortlist scoring."""
    _run_triton_interpret(
        """
        import torch
        from hyperflare_recipes.components import draft_sampling as ds

        torch.manual_seed(91)
        V, K, SUPPORT, POOL = 256, 64, 32, 256
        B = 6
        scores = torch.randn((B, V), dtype=torch.float32)
        scores[2, 0] = 5.0
        scores[3, 5] = float("nan")
        scores[4, :] = -float("inf")
        scores[5, :10] = 1.5
        ids = torch.stack([
            torch.randperm(V)[:SUPPORT],
            torch.cat([torch.tensor([0, 0, 7, 63, 64, 127]), torch.arange(10, 10 + SUPPORT - 6)]),
            torch.cat([torch.tensor([0, 4, 7]), torch.arange(20, 20 + SUPPORT - 3)]),
            torch.arange(SUPPORT),
            torch.arange(SUPPORT),
            torch.arange(SUPPORT),
        ])
        cand = torch.empty((B, POOL), dtype=torch.int64)
        ds._shortlist_candidates[(B,)](scores, ids, cand, ids.stride(0), V, SUPPORT, POOL, K)

        params = torch.tensor([
            [1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.7, 0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.05, 1.0, 0.0, 0.0],
            [1.0, 0.8, 0.05, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.5, 0.1, 1.0, 0.0, 0.0],
        ], dtype=torch.float32)
        topk = torch.tensor([1, 12, 3, 64, 5, 8], dtype=torch.int32)
        topp = params[:, 1].clone()
        slots = torch.arange(B, dtype=torch.int32)
        seed = torch.arange(B, dtype=torch.int64) + 101
        offset = torch.arange(B, dtype=torch.int64) * 4

        for write_dense in (True, False):
            sel = torch.empty((B, K), dtype=torch.int64)
            probs = torch.zeros((B, V), dtype=torch.float32)
            valid = torch.ones((B,), dtype=torch.bool)
            sampled = torch.empty((B,), dtype=torch.int64)
            sids = torch.empty((B, K), dtype=torch.int64)
            sprobs = torch.empty((B, K), dtype=torch.float32)
            ds._select_and_sample[(B,)](
                cand, sel, probs, valid, topk, topp, params, slots, seed, offset, sampled,
                V, 4, POOL, K, B, sids, sprobs, True, write_dense,
            )
            assert valid.tolist() == [True, True, True, False, False, True]
            assert sampled[3].item() == 0 and sampled[4].item() == 0
            if write_dense:
                # Exact test_draft_support_cuda.py:71-77 invariant: 0-ULP bit-exact vs gather from dense probs.
                expected_ids = torch.where(sel != -9223372036854775808, 2147483647 - (sel & 2147483647), 0)
                expected_probs = probs.gather(1, expected_ids)
                expected_probs = torch.where(valid[:, None], expected_probs, 1.0)
                expected_ids = expected_ids.masked_fill(~valid[:, None], 0)
                assert torch.equal(sids, expected_ids)
                assert torch.equal(sprobs.view(torch.int32), expected_probs.view(torch.int32))
                for r in range(B):
                    torch.testing.assert_close(probs[r].sum(), torch.tensor(1.0), atol=1e-5, rtol=1e-5)

                # Verify _restore_draft_support clears local support and restores divergent root payload bit-exact.
                root_ids = torch.zeros((B, K), dtype=torch.int64)
                root_ids[:, :4] = torch.tensor([0, 4, 7, 11], dtype=torch.int64)
                root_probs = torch.zeros((B, K), dtype=torch.float32)
                root_probs[:, :4] = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)
                root_probs[1, 0] = -0.0
                root_probs[2, 0] = torch.tensor([1], dtype=torch.int32).view(torch.float32).item()
                root_probs[:, 4:] = root_probs[:, :1]
                root_ids[3].zero_()
                root_probs[3].fill_(1.0)
                expected = torch.zeros_like(probs)
                expected.scatter_(1, root_ids, root_probs)
                ds._restore_draft_support[(B,)](sel, root_ids, root_probs, probs, V, K)
                assert torch.equal(probs.view(torch.int32), expected.view(torch.int32))
            else:
                assert torch.equal(probs, torch.zeros_like(probs))
                assert torch.equal(sids[3], torch.zeros(K, dtype=torch.int64))
                assert torch.equal(sprobs[3], torch.ones(K, dtype=torch.float32))

        # Verify NaN top_p and NaN min_p invalidate rows identically to baseline.
        nan_pol_params = torch.tensor([
            [1.0, float("nan"), 0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, float("nan"), 1.0, 0.0, 0.0],
        ], dtype=torch.float32)
        nan_pol_topp = nan_pol_params[:, 1].clone()
        nan_pol_valid = torch.ones((2,), dtype=torch.bool)
        nan_pol_sel = torch.empty((2, K), dtype=torch.int64)
        nan_pol_probs = torch.zeros((2, V), dtype=torch.float32)
        nan_pol_sampled = torch.empty((2,), dtype=torch.int64)
        nan_pol_sids = torch.empty((2, K), dtype=torch.int64)
        nan_pol_sprobs = torch.empty((2, K), dtype=torch.float32)
        ds._select_and_sample[(2,)](
            cand[:2], nan_pol_sel, nan_pol_probs, nan_pol_valid, topk[:2], nan_pol_topp, nan_pol_params,
            slots[:2], seed[:2], offset[:2], nan_pol_sampled,
            V, 4, POOL, K, 2, nan_pol_sids, nan_pol_sprobs, True, True,
        )
        assert nan_pol_valid.tolist() == [False, False]
        assert nan_pol_sampled.tolist() == [0, 0]
        assert torch.equal(nan_pol_sids, torch.zeros((2, K), dtype=torch.int64))
        assert torch.equal(nan_pol_sprobs, torch.ones((2, K), dtype=torch.float32))
        """
    )


def test_fused_walks_dead_row_early_exit_and_active_mask_parity_interpret():
    """Verify fused selector & lattice draft walks: dead-row NaN-skip early exit, active=False scatter preservation, and live parity."""
    _run_triton_interpret(
        """
        import torch
        from hyperflare_recipes.components import draft_sampling as ds

        torch.manual_seed(303)
        B, DEPTH, V, SUPPORT, RANK = 4, 3, 64, 16, 16
        CAP = 8
        RUNNING = 1

        # Row 0: live + active (neutral, temp=1.0, top_p=1.0, min_p=0.0)
        # Row 1: live + active=False (penalties + temp=0.7 + top_p=0.8 + min_p=0.05)
        # Row 2: DEAD via non-RUNNING status (poisoned with NaN inputs to prove early exit skips loads!)
        # Row 3: DEAD via row >= live_rows (poisoned with NaN inputs to prove early exit skips loads!)
        slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        gens = torch.full((B,), 7, dtype=torch.int64)
        live_rows = torch.tensor([3], dtype=torch.int32)
        state_gen = torch.full((CAP,), 7, dtype=torch.int64)
        state_status = torch.full((CAP,), RUNNING, dtype=torch.int32)
        state_status[2] = 0
        state_topk = torch.tensor([8, 4, 8, 8, 8, 8, 8, 8], dtype=torch.int32)
        params = torch.tensor([
            [1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            [0.7, 0.8, 0.05, 1.25, 0.1, 0.05],
            [1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        ] + [[1.0, 1.0, 0.0, 1.0, 0.0, 0.0]] * 4, dtype=torch.float32)
        hist = torch.randint(0, 3, (CAP, V), dtype=torch.int32)
        gmask = torch.full((CAP, V // 32), -1, dtype=torch.int32)
        genabled = torch.zeros((CAP,), dtype=torch.bool)
        seed = torch.tensor([11, 22, 33, 44], dtype=torch.int64)
        base_offset = torch.tensor([0, 8, 16, 24], dtype=torch.int64)
        active = torch.tensor([True, False, True, True], dtype=torch.bool)
        limits = torch.tensor([DEPTH + 1, DEPTH + 1, DEPTH + 1, DEPTH + 1], dtype=torch.int32)

        pred_w = (torch.randint(-2, 3, (V, RANK)).bfloat16() * 0.25).contiguous()
        succ_w = (torch.randint(-2, 3, (V, RANK)).bfloat16() * 0.25).contiguous()
        features = (torch.randint(-2, 3, (B, DEPTH, RANK)).bfloat16() * 0.25).contiguous()
        unary = torch.randn((B, DEPTH, SUPPORT), dtype=torch.float32)
        shortlist_ids = torch.stack([
            torch.stack([torch.randperm(V)[:SUPPORT] for _ in range(DEPTH)]) for _ in range(B)
        ])
        initial_pred = torch.tensor([3, 5, 999999, -999], dtype=torch.int64)
        # Poison dead rows 2 and 3 to verify dead-row early exit never computes scores from them.
        features[2:].fill_(float("nan"))
        unary[2:].fill_(float("nan"))

        # Watch dead-row [2:] slices directly via the interpreter load probe to prove 0 dead-row GMEM loads.
        def _span(t):
            lo = t.data_ptr()
            return (lo, lo + t.numel() * t.element_size())

        dead_sel_ranges = [_span(features[2:]), _span(unary[2:]), _span(shortlist_ids[2:])]
        for compact in (False, True):
            k_out = SUPPORT if compact else ds.DRAFT_CANDIDATES
            lead = (B, DEPTH) if compact else (DEPTH, B)
            out_sids = torch.full((*lead, k_out), -7, dtype=torch.int64)
            out_sprobs = torch.full((*lead, k_out), -7.0, dtype=torch.float32)
            out_sampled = torch.full(lead, -7, dtype=torch.int64)
            out_valid = torch.full(lead, True, dtype=torch.bool)

            _LOAD_WATCH_RANGES[:] = dead_sel_ranges
            _WATCH_HITS[0] = 0
            ds._fused_selector_draft_walk[(B,)](
                pred_w, succ_w, features, unary, shortlist_ids, initial_pred,
                hist, slots, gens, live_rows, state_gen, state_status, state_topk, params,
                gmask, genabled, seed, base_offset, active, limits,
                out_sids, out_sprobs, out_sampled, out_valid,
                pred_w.stride(0), succ_w.stride(0),
                features.stride(0), features.stride(1),
                unary.stride(0), unary.stride(1),
                shortlist_ids.stride(0), shortlist_ids.stride(1),
                hist.stride(0), gmask.stride(0),
                V, V, V, CAP, B, 4, DEPTH, 4, SUPPORT, 16, k_out, RANK, 16,
                RUNNING, True, compact,
            )
            _LOAD_WATCH_RANGES.clear()
            assert _WATCH_HITS[0] == 0, f"dead rows read features/unary/shortlist_ids ({_WATCH_HITS[0]} hits)"

            # Live row 0 is valid and sums to 1.0; live active=False row 1 has valid=False but valid sampled/support!
            for t in range(DEPTH):
                idx0 = (0, t) if compact else (t, 0)
                idx1 = (1, t) if compact else (t, 1)
                assert out_valid[idx0].item() is True
                assert out_valid[idx1].item() is False
                # Row 1 (active=False, live=True) must still populate non-degenerate support probabilities!
                assert out_sids[idx1][0].item() in shortlist_ids[1, t].tolist()
                if compact:
                    torch.testing.assert_close(out_sprobs[idx0].sum(), torch.tensor(1.0), atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(out_sprobs[idx1].sum(), torch.tensor(1.0), atol=1e-5, rtol=1e-5)
                # Dead rows 2 & 3 must be deterministically zeroed/invalid.
                for dead_r in (2, 3):
                    idx_d = (dead_r, t) if compact else (t, dead_r)
                    assert out_valid[idx_d].item() is False
                    assert out_sampled[idx_d].item() == 0
                    assert torch.equal(out_sids[idx_d], torch.zeros(k_out, dtype=torch.int64))
                    exp_p = torch.zeros(k_out, dtype=torch.float32)
                    if compact:
                        exp_p[0] = 1.0
                    else:
                        exp_p.fill_(1.0)
                    assert torch.equal(out_sprobs[idx_d], exp_p)

        # All-dead launch must perform 0 loads from PredecessorW and SuccessorW as well.
        zero_live = torch.tensor([0], dtype=torch.int32)
        _LOAD_WATCH_RANGES[:] = [_span(pred_w), _span(succ_w), _span(features), _span(unary)]
        _WATCH_HITS[0] = 0
        ds._fused_selector_draft_walk[(B,)](
            pred_w, succ_w, features, unary, shortlist_ids, initial_pred,
            hist, slots, gens, zero_live, state_gen, state_status, state_topk, params,
            gmask, genabled, seed, base_offset, active, limits,
            out_sids, out_sprobs, out_sampled, out_valid,
            pred_w.stride(0), succ_w.stride(0),
            features.stride(0), features.stride(1),
            unary.stride(0), unary.stride(1),
            shortlist_ids.stride(0), shortlist_ids.stride(1),
            hist.stride(0), gmask.stride(0),
            V, V, V, CAP, B, 4, DEPTH, 4, SUPPORT, 16, SUPPORT, RANK, 16,
            RUNNING, True, True,
        )
        _LOAD_WATCH_RANGES.clear()
        assert _WATCH_HITS[0] == 0, f"all-dead launch read weights/features ({_WATCH_HITS[0]} hits)"

        # Build equivalent [B, DEPTH, SUPPORT, SUPPORT] transition lattice for live rows 0 & 1 and verify 0 dead-row loads.
        lat_scores = torch.randn((B, DEPTH, SUPPORT, SUPPORT), dtype=torch.float32)
        lat_scores[2:].fill_(float("nan"))
        dead_lat_ranges = [_span(lat_scores[2:]), _span(shortlist_ids[2:])]
        for compact in (False, True):
            k_out = SUPPORT if compact else ds.DRAFT_CANDIDATES
            lead = (B, DEPTH) if compact else (DEPTH, B)
            out_sids = torch.full((*lead, k_out), -7, dtype=torch.int64)
            out_sprobs = torch.full((*lead, k_out), -7.0, dtype=torch.float32)
            out_sampled = torch.full(lead, -7, dtype=torch.int64)
            out_valid = torch.full(lead, True, dtype=torch.bool)

            _LOAD_WATCH_RANGES[:] = dead_lat_ranges
            _WATCH_HITS[0] = 0
            ds._fused_lattice_draft_walk[(B,)](
                lat_scores, shortlist_ids, initial_pred,
                hist, slots, gens, live_rows, state_gen, state_status, state_topk, params,
                gmask, genabled, seed, base_offset, active, limits,
                out_sids, out_sprobs, out_sampled, out_valid,
                lat_scores.stride(0), lat_scores.stride(1), lat_scores.stride(2),
                shortlist_ids.stride(0), shortlist_ids.stride(1),
                hist.stride(0), gmask.stride(0),
                V, CAP, B, 4, DEPTH, 4, SUPPORT, 16, k_out,
                RUNNING, True, compact,
            )
            _LOAD_WATCH_RANGES.clear()
            assert _WATCH_HITS[0] == 0, f"dead lattice rows read scores/shortlist_ids ({_WATCH_HITS[0]} hits)"
            for t in range(DEPTH):
                idx0 = (0, t) if compact else (t, 0)
                idx1 = (1, t) if compact else (t, 1)
                assert out_valid[idx0].item() is True
                assert out_valid[idx1].item() is False
                assert out_sids[idx1][0].item() in shortlist_ids[1, t].tolist()
                for dead_r in (2, 3):
                    idx_d = (dead_r, t) if compact else (t, dead_r)
                    assert out_valid[idx_d].item() is False
                    assert out_sampled[idx_d].item() == 0
                    assert torch.equal(out_sids[idx_d], torch.zeros(k_out, dtype=torch.int64))
                    exp_p = torch.zeros(k_out, dtype=torch.float32)
                    if compact:
                        exp_p[0] = 1.0
                    else:
                        exp_p.fill_(1.0)
                    assert torch.equal(out_sprobs[idx_d], exp_p)
        """
    )


def test_dspark_context_kv_norm_rope_parity_interpret():
    """Verify _context_kv_norm_rope_kernel preserves pos<0 early exit and RoPE/NoPE BF16 seam parity."""
    _run_triton_interpret(
        """
        import torch
        import triton
        import triton.language as tl
        from hyperflare_recipes.components import dspark

        @triton.jit
        def _ref_kv_norm_rope(KV, Weights, Positions, Frequencies, Out,
                              kv_row_stride, out_stage_stride, out_row_stride, EPS: tl.constexpr):
            row = tl.program_id(0).to(tl.int64)
            raw_pos = tl.load(Positions + row)
            if raw_pos < 0:
                return
            stage = tl.program_id(1).to(tl.int64)
            src = KV + row * kv_row_stride + stage * 512
            w_base = Weights + stage * 512
            dst = Out + stage * out_stage_stride + row * out_row_stride
            col = tl.arange(0, 512)
            x = tl.load(src + col).to(tl.float32)
            w = tl.load(w_base + col).to(tl.float32)
            inv = tl.rsqrt(tl.sum(x * x, 0) / 512.0 + EPS)
            tl.store(dst + col, (x * inv * w).to(tl.bfloat16), mask=col < 448)
            pair = tl.arange(0, 32)
            even = 448 + pair * 2
            odd = even + 1
            a = (tl.load(src + even).to(tl.float32) * inv * tl.load(w_base + even).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            b = (tl.load(src + odd).to(tl.float32) * inv * tl.load(w_base + odd).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            angle = raw_pos.to(tl.float32) * tl.load(Frequencies + pair)
            cos, sin = tl.cos(angle), tl.sin(angle)
            tl.store(dst + even, (a * cos - b * sin).to(tl.bfloat16))
            tl.store(dst + odd, (a * sin + b * cos).to(tl.bfloat16))

        torch.manual_seed(55)
        B, S = 5, 3
        kv = torch.randn((B, S * 512), dtype=torch.bfloat16)
        w = torch.randn((S, 512), dtype=torch.bfloat16)
        pos = torch.tensor([0, 7, -1, 137, -5], dtype=torch.int32)
        freqs = 1.0 / (10000.0 ** (2.0 * torch.arange(32, dtype=torch.float32) / 64.0))
        out_new = torch.full((S, B, 512), -9.0, dtype=torch.bfloat16)
        out_ref = torch.full((S, B, 512), -9.0, dtype=torch.bfloat16)
        dspark._context_kv_norm_rope_kernel[(B, S)](
            kv, w, pos, freqs, out_new, kv.stride(0), out_new.stride(0), out_new.stride(1), 1e-6,
        )
        _ref_kv_norm_rope[(B, S)](
            kv, w, pos, freqs, out_ref, kv.stride(0), out_ref.stride(0), out_ref.stride(1), 1e-6,
        )
        assert torch.equal(out_new, out_ref)
        # Sentinel rows (pos < 0) must stay untouched.
        assert torch.equal(out_new[:, 2], torch.full((S, 512), -9.0, dtype=torch.bfloat16))
        assert torch.equal(out_new[:, 4], torch.full((S, 512), -9.0, dtype=torch.bfloat16))
        """
    )


@pytest.mark.skipif(not HAS_CUDA_TOOLS, reason="ptxas and cuobjdump required for offline SM120a AOT audit")
def test_sm120a_aot_zero_spills_pdl_and_sass_bounds():
    """Compile all modified kernels AOT for SM120a and assert zero spills, PDL emission, and SASS/register bounds."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", 120, 32)
    d16 = lambda n: {(i,): [["tt.divisibility", 16]] for i in range(n)}

    def compile_and_inspect(kernel, sig, consts, *, attrs=None, num_warps=4, enable_fp_fusion=True):
        src = ASTSource(fn=kernel, signature=sig, constexprs=consts, attrs=attrs or {})
        compiled = triton.compile(
            src,
            target=target,
            options={"num_warps": num_warps, "num_stages": 3, "enable_fp_fusion": enable_fp_fusion},
        )
        ptx = compiled.asm["ptx"]
        with tempfile.TemporaryDirectory() as td:
            pfile = os.path.join(td, "k.ptx")
            cfile = os.path.join(td, "k.cubin")
            with open(pfile, "w") as f:
                f.write(ptx)
            err = subprocess.run(
                [PTXAS, "-arch=sm_120a", "-v", pfile, "-o", cfile],
                capture_output=True,
                text=True,
                check=True,
            ).stderr
            regs = int(re.search(r"Used (\d+) registers", err).group(1))
            m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", err)
            spills = tuple(int(x) for x in m_sp.groups()) if m_sp else (0, 0, 0)
            sass = subprocess.run([CUOBJDUMP, "-sass", cfile], capture_output=True, text=True, check=True).stdout
            insns = [l for l in sass.splitlines() if re.match(r"\s*/\*[0-9a-f]+\*/", l)]
            return {
                "regs": regs,
                "spills": spills,
                "sass": len(insns),
                "bar": sum(1 for l in insns if "BAR.SYNC" in l),
                "ldg": sum(1 for l in insns if "LDG." in l),
                "stg": sum(1 for l in insns if "STG." in l),
                "gdc": (ptx.count("griddepcontrol.wait"), ptx.count("griddepcontrol.launch_dependents")),
            }

    # 1. _shortlist_candidates (128-bit bitmask, num_warps=1, BAR=0, PDL on/off)
    sc_sig = {"Scores": "*fp32", "Ids": "*i64", "Candidates": "*i64", "id_stride": "i32"}
    m_sc_pdl = compile_and_inspect(
        ds._shortlist_candidates, sc_sig, {"V": 129280, "SUPPORT": 64, "POOL": 256, "K": 64, "USE_PDL": True},
        attrs=d16(4), num_warps=1,
    )
    m_sc_nopdl = compile_and_inspect(
        ds._shortlist_candidates, sc_sig, {"V": 129280, "SUPPORT": 64, "POOL": 256, "K": 64, "USE_PDL": False},
        attrs=d16(4), num_warps=1,
    )
    assert m_sc_pdl["spills"] == (0, 0, 0) and m_sc_pdl["gdc"] == (1, 1) and m_sc_nopdl["gdc"] == (0, 0)
    assert m_sc_pdl["regs"] <= 32 and m_sc_pdl["bar"] == 0 and m_sc_pdl["ldg"] <= 10

    # 2. _draft_shortlist_score_candidates
    dsc_sig = {
        "ShortlistScores": "*fp32", "ShortlistIds": "*i64", "Histogram": "*i32", "PrefixIds": "*i64",
        "Slots": "*i32", "Generations": "*i64", "LiveRows": "*i32", "Generation": "*i64", "Status": "*i32",
        "TopK": "*i32", "Params": "*fp32", "GrammarMask": "*i32", "GrammarEnabled": "*i1",
        "LocalCandidates": "*i64", "Maximum": "*fp32", "Valid": "*i1", "PackedTopK": "*i32", "PackedTopP": "*fp32",
        "hist_stride": "i32", "mask_stride": "i32", "candidate_stride": "i32", "score_stride": "i32", "id_stride": "i32",
    }
    m_dsc = compile_and_inspect(
        ds._draft_shortlist_score_candidates, dsc_sig,
        {"CAPACITY": 64, "BATCH": 64, "V": 129280, "PREFIX": 4, "SUPPORT": 32, "POOL": 256, "K": 64, "RUNNING": 1, "USE_PDL": True},
        num_warps=4, enable_fp_fusion=False,
    )
    assert m_dsc["spills"] == (0, 0, 0) and m_dsc["gdc"] == (1, 1) and m_dsc["regs"] <= 48

    # 3. _select_and_sample (POOL=256 BAR=0 w=1; POOL=2048 regs<=64 w=4)
    ss_sig = {
        "Candidates": "*i64", "Selected": "*i64", "Probabilities": "*fp32", "Valid": "*i1",
        "TopK": "*i32", "TopP": "*fp32", "Params": "*fp32", "Slots": "*i32", "Seed": "*i64",
        "Offset": "*i64", "Sampled": "*i64", "SupportIds": "*i64", "SupportProbabilities": "*fp32",
    }
    m_ss256 = compile_and_inspect(
        ds._select_and_sample, ss_sig,
        {"V": 129280, "BLOCKS": 4, "POOL": 256, "K": 64, "SLOTS": 64, "WRITE_SUPPORT": True, "WRITE_DENSE": False, "USE_PDL": True},
        attrs=d16(13), num_warps=1,
    )
    m_ss2048 = compile_and_inspect(
        ds._select_and_sample, ss_sig,
        {"V": 129280, "BLOCKS": 32, "POOL": 2048, "K": 64, "SLOTS": 64, "WRITE_SUPPORT": True, "WRITE_DENSE": True, "USE_PDL": True},
        attrs=d16(13), num_warps=4,
    )
    assert m_ss256["spills"] == (0, 0, 0) and m_ss256["gdc"] == (1, 1) and m_ss256["bar"] == 0
    assert m_ss2048["spills"] == (0, 0, 0) and m_ss2048["gdc"] == (1, 1) and m_ss2048["regs"] <= 64 and m_ss2048["stg"] <= 10

    # 4. _restore_draft_support (w=2, regs<=20, 48/48 occ)
    rs_sig = {"Selected": "*i64", "SupportIds": "*i64", "SupportProbabilities": "*fp32", "Probabilities": "*fp32"}
    m_rs = compile_and_inspect(
        ds._restore_draft_support, rs_sig, {"V": 129280, "K": 64, "USE_PDL": True}, attrs=d16(4), num_warps=2,
    )
    assert m_rs["spills"] == (0, 0, 0) and m_rs["gdc"] == (1, 1) and m_rs["regs"] <= 24

    # 5. _block_candidates (w=8)
    bc_sig = {"Scores": "*fp32", "Probabilities": "*fp32", "TopK": "*i32", "Candidates": "*i64"}
    m_bc = compile_and_inspect(
        ds._block_candidates, bc_sig, {"V": 129280, "BLOCKS": 32, "BLOCK": 4096, "K": 64, "USE_PDL": True},
        attrs=d16(4), num_warps=8,
    )
    assert m_bc["spills"] == (0, 0, 0) and m_bc["gdc"] == (1, 1)

    # 6. _fused_selector_draft_walk across R in (64, 128, 192, 256)
    sel_sig = {
        "PredecessorW": "*bf16", "SuccessorW": "*bf16", "Features": "*bf16", "Unary": "*fp32", "ShortlistIds": "*i64",
        "InitialPred": "*i64", "Histogram": "*i32", "Slots": "*i32", "Generations": "*i64", "LiveRows": "*i32",
        "Generation": "*i64", "Status": "*i32", "TopK": "*i32", "Params": "*fp32", "GrammarMask": "*i32",
        "GrammarEnabled": "*i1", "Seed": "*i64", "BaseOffset": "*i64", "Active": "*i1", "Limits": "*i32",
        "OutSupportIds": "*i64", "OutSupportProbs": "*fp32", "OutSampled": "*i64", "OutValid": "*i1",
        "pred_w_stride": "i32", "succ_w_stride": "i32", "feat_b_stride": "i32", "feat_t_stride": "i32",
        "unary_b_stride": "i32", "unary_t_stride": "i32", "id_b_stride": "i32", "id_t_stride": "i32",
        "hist_stride": "i32", "mask_stride": "i32",
    }
    sel_base = {
        "PRED_VOCAB": 129280, "SUCC_VOCAB": 129280, "V": 129280, "CAPACITY": 64, "BATCH": 64, "BATCH_PAD": 64,
        "DEPTH": 4, "D_PAD": 4, "RUNNING_VAL": 1, "HAS_ACTIVE_LIMITS": True, "COMPACT_OUT": True, "USE_PDL": True,
    }
    for sup, rank, max_regs in ((16, 256, 80), (32, 256, 128), (16, 192, 104), (16, 128, 104), (32, 64, 160)):
        br, nw = ds._fused_walk_launch_config(rank)
        m_sel = compile_and_inspect(
            ds._fused_selector_draft_walk, sel_sig,
            {**sel_base, "SUPPORT": sup, "K_PAD": sup, "K_OUT": sup, "RANK_DIM": rank, "BLOCK_R": br},
            num_warps=nw, enable_fp_fusion=False,
        )
        assert m_sel["spills"] == (0, 0, 0), f"spill on S={sup} R={rank}: {m_sel}"
        assert m_sel["gdc"] == (1, 1) and m_sel["regs"] <= max_regs and m_sel["stg"] == 4

    # 7. _fused_lattice_draft_walk (w=1)
    lat_sig = {
        "Scores": "*fp32", "ShortlistIds": "*i64", "InitialPred": "*i64",
        "Histogram": "*i32", "Slots": "*i32", "Generations": "*i64", "LiveRows": "*i32",
        "Generation": "*i64", "Status": "*i32", "TopK": "*i32", "Params": "*fp32",
        "GrammarMask": "*i32", "GrammarEnabled": "*i1", "Seed": "*i64", "BaseOffset": "*i64",
        "Active": "*i1", "Limits": "*i32",
        "OutSupportIds": "*i64", "OutSupportProbs": "*fp32", "OutSampled": "*i64", "OutValid": "*i1",
        "scores_b_stride": "i32", "scores_t_stride": "i32", "scores_p_stride": "i32",
        "id_b_stride": "i32", "id_t_stride": "i32", "hist_stride": "i32", "mask_stride": "i32",
    }
    m_lat = compile_and_inspect(
        ds._fused_lattice_draft_walk, lat_sig,
        {"V": 129280, "CAPACITY": 64, "BATCH": 64, "BATCH_PAD": 64, "DEPTH": 4, "D_PAD": 4,
         "SUPPORT": 32, "K_PAD": 32, "K_OUT": 32, "RUNNING_VAL": 1, "HAS_ACTIVE_LIMITS": True,
         "COMPACT_OUT": True, "USE_PDL": True},
        num_warps=1, enable_fp_fusion=False,
    )
    assert m_lat["spills"] == (0, 0, 0) and m_lat["gdc"] == (1, 1) and m_lat["bar"] <= 2 and m_lat["stg"] == 4

    # 8. dspark._context_kv_norm_rope_kernel (w=4, BAR=1, STG<=2, regs<=32)
    kv_sig = {
        "KV": "*bf16", "Weights": "*bf16", "Positions": "*i32", "Frequencies": "*fp32", "Out": "*bf16",
        "kv_row_stride": "i32", "out_stage_stride": "i32", "out_row_stride": "i32",
    }
    m_kv = compile_and_inspect(
        dspark._context_kv_norm_rope_kernel, kv_sig, {"EPS": 1e-6, "USE_PDL": True}, attrs=d16(8), num_warps=4,
    )
    m_kv_nopdl = compile_and_inspect(
        dspark._context_kv_norm_rope_kernel, kv_sig, {"EPS": 1e-6, "USE_PDL": False}, attrs=d16(8), num_warps=4,
    )
    assert m_kv["spills"] == (0, 0, 0) and m_kv["gdc"][0] == 1 and m_kv["gdc"][1] >= 1 and m_kv_nopdl["gdc"] == (0, 0)
    assert m_kv["regs"] <= 32 and m_kv["bar"] == 1 and m_kv["stg"] <= 2

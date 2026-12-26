"""CPU contract, binary-search bit-exactness, and dispatch tests for
vocabulary_sampling and large-batch paged_batch fused decode prologues.
"""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import paged_batch as pb
from hyperflare_recipes.components import vocabulary_sampling as vs


def _cpu_qsl_binary_search(qsl: torch.Tensor, tokens: int, rows: int) -> torch.Tensor:
    """Exact CPU mirror of paged_batch._qsl_binary_search."""
    block_r = max(16, 1 << (rows - 1).bit_length())
    log2_r = block_r.bit_length() - 1
    t = torch.arange(tokens, dtype=torch.int32)
    lo = torch.zeros_like(t)
    for step in range(log2_r):
        mid = lo + (block_r >> (step + 1))
        in_m = mid < rows
        safe_mid = mid.clamp(max=rows - 1)
        q_mid = torch.where(in_m, qsl[safe_mid], torch.zeros_like(t))
        lo = torch.where(in_m & (q_mid <= t), mid, lo)
    return lo


@pytest.mark.parametrize(
    ("rows", "tokens"),
    [
        (1, 16),
        (2, 32),
        (5, 16),
        (16, 128),
        (64, 96),
        (65, 128),
        (128, 1536),
        (256, 2048),
        (256, 4096),
        (1024, 1536),
        (1024, 4096),
    ],
)
def test_qsl_binary_search_bit_exact_against_pytorch_reference(rows: int, tokens: int):
    gen = torch.Generator().manual_seed(rows * 1009 + tokens)
    patterns = [
        torch.zeros((rows,), dtype=torch.int32),
        torch.ones((rows,), dtype=torch.int32),
        torch.randint(0, 17, (rows,), dtype=torch.int32, generator=gen),
    ]
    # Single active row at start, middle, and end (all others zero).
    for idx in sorted({0, rows // 2, rows - 1}):
        p = torch.zeros((rows,), dtype=torch.int32)
        p[idx] = 7
        patterns.append(p)
    # Alternating zero / non-zero ragged rows.
    alt = torch.zeros((rows,), dtype=torch.int32)
    alt[::2] = (torch.arange((rows + 1) // 2, dtype=torch.int32) % 16) + 1
    patterns.append(alt)

    offsets = torch.arange(tokens, dtype=torch.int64)
    for lengths in patterns:
        ends = lengths.cumsum(0, dtype=torch.int32)
        begins = ends - lengths
        qsl = torch.cat((torch.zeros(1, dtype=torch.int32), ends))

        want_req = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=rows - 1)
        got_req = _cpu_qsl_binary_search(qsl, tokens, rows).to(torch.int64)
        assert torch.equal(got_req, want_req), f"req mismatch rows={rows} tokens={tokens}"

        live = offsets < ends[-1]
        want_col = offsets - begins[want_req]
        got_col = offsets - qsl[got_req].to(torch.int64)
        assert torch.equal(got_col[live], want_col[live]), f"col mismatch rows={rows} tokens={tokens}"


def test_paged_batch_large_prologue_dispatch_and_parity(monkeypatch):
    """Verify pack_engram_metadata and Metadata.pack route large W=16 batches
    (rows <= 1024, tokens <= 4096) to the 2-stage binary-search kernels and
    match the PyTorch fallback bit-for-bit.
    """
    launches = []

    def _fake_wrap_triton(kernel):
        class _GridWrapper:
            def __getitem__(self, grid):
                return _grid_fn(grid)

        def _grid_fn(grid):
            def _launch(*args, **kwargs):
                launches.append((kernel.__name__, grid, kwargs))
                name = kernel.__name__
                if name == "_pack_engram_rows_kernel":
                    (
                        row_slot_ids, proposal_active, admitted, query_lengths,
                        req_state_rows, starts, live_rows,
                        qsl_out, state_rows_out, starts_out, lengths_out, live_counts_out,
                        _stride,
                    ) = args
                    rows = kwargs["ROWS"]
                    cap = kwargs["CAPACITY"]
                    safe = row_slot_ids[:rows].long().clamp(0, cap - 1)
                    lens = torch.where(proposal_active[:rows] & admitted[:rows], query_lengths[:rows], 0).to(torch.int32)
                    ends = lens.cumsum(0, dtype=torch.int32)
                    starts_out.copy_(starts[:rows].to(torch.int64))
                    lengths_out.copy_(lens)
                    state_rows_out.copy_(torch.where(lens > 0, req_state_rows[safe, 0], 0).to(torch.int64))
                    qsl_out[0] = 0
                    qsl_out[1:].copy_(ends)
                    live_counts_out[0] = ends[-1]
                    live_counts_out[1] = live_rows.clamp(0, rows).to(torch.int32).reshape(())
                elif name == "_pack_engram_tokens_kernel":
                    qsl, live_counts, candidates, token_ids_out = args
                    rows, cand_w, toks = kwargs["ROWS"], kwargs["CAND_WIDTH"], kwargs["TOKENS"]
                    req = _cpu_qsl_binary_search(qsl, toks, rows).to(torch.int64)
                    beg = qsl[req].to(torch.int64)
                    t = torch.arange(toks, dtype=torch.int64)
                    live = t < live_counts[0].to(torch.int64)
                    col = t - beg
                    c_in = live & (col < cand_w)
                    idx = (req * cand_w + col).clamp(0, rows * cand_w - 1)
                    token_ids_out.copy_(torch.where(c_in, candidates.reshape(-1)[idx], 0).to(torch.int64))
                elif name == "_metadata_pack_rows_kernel":
                    (
                        starts, lengths, state_rows, live_rows,
                        sample_indices_out, qsl_out, state_rows_out,
                        starts_out, lengths_out, live_counts_out,
                    ) = args
                    rows, toks, sc = kwargs["ROWS"], kwargs["TOKENS"], kwargs["SAMPLE_COLS"]
                    lens = lengths[:rows].to(torch.int32)
                    ends = lens.cumsum(0, dtype=torch.int32)
                    begs = ends - lens
                    starts_out.copy_(starts[:rows].to(torch.int64))
                    lengths_out.copy_(lens)
                    state_rows_out.copy_(torch.where(lens > 0, state_rows[:rows], 0).to(torch.int64))
                    qsl_out[0] = 0
                    qsl_out[1:].copy_(ends)
                    live_counts_out[0] = ends[-1]
                    live_counts_out[1] = live_rows.clamp(0, rows).to(torch.int32).reshape(())
                    cols = torch.arange(sc, dtype=torch.int64)
                    sample_indices_out.copy_((begs[:, None].to(torch.int64) + cols).clamp(0, toks - 1).reshape(-1))
                elif name == "_metadata_pack_tokens_kernel":
                    (
                        qsl, live_counts, starts, tokens, rotary_offset, steering_scales,
                        token_ids_out, req_out, pos_out, rotary_out, steering_out,
                    ) = args
                    rows, width, toks = kwargs["ROWS"], kwargs["WIDTH"], kwargs["TOKENS"]
                    req = _cpu_qsl_binary_search(qsl, toks, rows).to(torch.int64)
                    beg = qsl[req].to(torch.int64)
                    t = torch.arange(toks, dtype=torch.int64)
                    live = t < live_counts[0].to(torch.int64)
                    col = t - beg
                    pos = torch.where(live, starts[req].to(torch.int64) + col, -1)
                    idx = (req * width + col).clamp(0, rows * width - 1)
                    tok = torch.where(live, tokens.reshape(-1)[idx].to(torch.int64), 0)
                    req_out.copy_(req)
                    pos_out.copy_(pos)
                    token_ids_out.copy_(tok)
                    if kwargs["HAS_ROTARY"]:
                        rotary_out[:, 0].copy_(torch.where(pos >= 0, pos + rotary_offset[req], -1))
                    if kwargs["HAS_STEERING"]:
                        steering_out[:, 0].copy_(torch.where(pos >= 0, steering_scales[req], 0.0))
                elif name == "_metadata_pack_pages_kernel":
                    src_pages, _row_idx, _act, req, packed_out, tok_pages_out, _stride = args
                    packed_out.copy_(src_pages.to(torch.int32))
                    if kwargs["WRITE_TOKEN_PAGES"]:
                        tok_pages_out.copy_(packed_out[req])
            return _launch
        return _GridWrapper()

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap_triton)

    # Test large W=16 batch (rows=128, token_capacity=1536, sample_cols=16) via a CUDA-typed proxy.
    rows, width, tokens, blocks, cap = 128, 16, 1536, 8, 256
    gen = torch.Generator().manual_seed(42)
    row_slot_ids = torch.randint(0, cap, (rows,), dtype=torch.int64, generator=gen)
    proposal_active = torch.randint(0, 2, (rows,), dtype=torch.bool, generator=gen)
    admitted = torch.randint(0, 2, (rows,), dtype=torch.bool, generator=gen)
    query_lengths = torch.randint(0, width + 1, (rows,), dtype=torch.int32, generator=gen)
    req_state_rows = torch.randint(0, 500, (cap, 2), dtype=torch.int64, generator=gen)
    starts = torch.randint(0, 1000, (rows,), dtype=torch.int64, generator=gen)
    candidates = torch.randint(0, 129280, (rows, width), dtype=torch.int64, generator=gen)
    live_rows = torch.tensor(97, dtype=torch.int64)

    # Reference CPU fallback (fuse_decode_prologue=False).
    ref_eng = pb.pack_engram_metadata(
        row_slot_ids, proposal_active, admitted, query_lengths, req_state_rows,
        starts, candidates, live_rows, token_capacity=tokens, capacity=cap, fuse_decode_prologue=False,
    )

    orig_empty = torch.empty

    def _cpu_empty(shape, *, dtype=None, device=None, **kw):
        return orig_empty(shape, dtype=dtype, device="cpu", **kw)

    monkeypatch.setattr(torch, "empty", _cpu_empty)

    class _CudaView:
        def __init__(self, t):
            self._t = t
            self.device = SimpleNamespace(type="cuda")

        def __getattr__(self, name):
            return getattr(self._t, name)

        def __getitem__(self, item):
            return self._t[item]

    fake_cands = _CudaView(candidates)
    # In _fake_wrap_triton we call candidates.reshape(-1)[idx], which works via __getattr__.
    got_eng = pb.pack_engram_metadata(
        row_slot_ids, proposal_active, admitted, query_lengths, req_state_rows,
        starts, fake_cands, live_rows, token_capacity=tokens, capacity=cap, fuse_decode_prologue=True,
    )
    assert [entry[0] for entry in launches] == ["_pack_engram_rows_kernel", "_pack_engram_tokens_kernel"]
    assert launches[1][1] == (tokens // 256,)
    assert torch.equal(got_eng.token_ids, ref_eng.token_ids)
    assert torch.equal(got_eng.query_start_loc, ref_eng.query_start_loc)
    assert torch.equal(got_eng.state_rows, ref_eng.state_rows)
    assert torch.equal(got_eng.starts, ref_eng.starts)
    assert torch.equal(got_eng.lengths, ref_eng.lengths)
    assert torch.equal(got_eng.live_counts, ref_eng.live_counts)

    # Now test Metadata.pack for rows=128, token_capacity=1536, sample_cols=16 with rotary + steering.
    launches.clear()
    pages = torch.randint(0, 1024, (rows, blocks), dtype=torch.int32, generator=gen)
    state_rows = torch.randint(0, 500, (rows,), dtype=torch.int64, generator=gen)
    rotary_offset = torch.randint(0, 64, (rows,), dtype=torch.int64, generator=gen)
    steering_scales = torch.randn((rows,), dtype=torch.float32, generator=gen)
    ref_meta = pb.Metadata.pack(
        starts, query_lengths, state_rows, pages, candidates, live_rows,
        token_capacity=tokens, sample_count=rows * width, max_query_tokens=width,
        rotary_offset=rotary_offset, steering_scales=steering_scales,
        fuse_decode_prologue=False,
    )
    got_meta = pb.Metadata.pack(
        starts, query_lengths, state_rows, pages, fake_cands, live_rows,
        token_capacity=tokens, sample_count=rows * width, max_query_tokens=width,
        rotary_offset=rotary_offset, steering_scales=steering_scales,
        fuse_decode_prologue=True,
    )
    assert [entry[0] for entry in launches] == [
        "_metadata_pack_rows_kernel",
        "_metadata_pack_tokens_kernel",
        "_metadata_pack_pages_kernel",
    ]
    assert torch.equal(got_meta.token_ids, ref_meta.token_ids)
    assert torch.equal(got_meta.sample_indices, ref_meta.sample_indices)
    assert torch.equal(got_meta.query_start_loc, ref_meta.query_start_loc)
    assert torch.equal(got_meta.state_rows, ref_meta.state_rows)
    assert torch.equal(got_meta.starts, ref_meta.starts)
    assert torch.equal(got_meta.lengths, ref_meta.lengths)
    assert torch.equal(got_meta.requests, ref_meta.requests)
    assert torch.equal(got_meta.positions, ref_meta.positions)
    assert torch.equal(got_meta.page_table, ref_meta.page_table)
    assert torch.equal(got_meta.token_page_table, ref_meta.token_page_table)
    assert torch.equal(got_meta.live_counts, ref_meta.live_counts)
    assert torch.equal(got_meta.rotary_positions, ref_meta.rotary_positions)
    assert torch.equal(got_meta.steering_scale, ref_meta.steering_scale)


def test_vocabulary_sampling_kernel_invariants():
    # _finish_distribution must not call _row_live in its AST.
    fd_tree = ast.parse(textwrap.dedent(inspect.getsource(vs._finish_distribution.fn)))
    fd_calls = [
        node.func.id
        for node in ast.walk(fd_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert "_row_live" not in fd_calls

    # _score_tiles_markov_batched must early-exit dead r_base >= live_rows with sentinel Partials
    # and use coalesced Embedding loads.
    mb_src = textwrap.dedent(inspect.getsource(vs._score_tiles_markov_batched.fn))
    assert "if r_base >= live_rows:" in mb_src
    assert "Embedding + preds[:, None] * RANK + col_k[None, :]" in mb_src
    assert "tl.trans(e_rows)" in mb_src

    # All 6 fused max+argmax kernels use single-pass tl.max(..., return_indices=True, ...).
    for kernel in (
        vs._score_tiles,
        vs._score_tiles_markov_batched,
        vs._softmax_records,
        vs._correction_tiles,
        vs._correction_records,
        vs._complete_block,
    ):
        src = textwrap.dedent(inspect.getsource(kernel.fn))
        assert "tl.argmax(" not in src, kernel.__name__
        assert "return_indices=True" in src and "return_indices_tie_break_left=True" in src, kernel.__name__


def test_triton_interpreter_end_to_end_paged_batch_and_vocab_sampling():
    """Execute the actual Triton kernels under TRITON_INTERPRET=1 and assert
    bit-exact parity against PyTorch reference implementations.
    """
    script = textwrap.dedent(
        """
        import torch, triton
        from hyperflare_recipes.components import paged_batch as pb
        from hyperflare_recipes.components import vocabulary_sampling as vs

        # 1. Execute actual large-batch paged_batch 2-stage Triton kernels (rows=80, tokens=512, sample_cols=16).
        rows, width, tokens, cap = 80, 16, 512, 128
        gen = torch.Generator().manual_seed(777)
        starts = torch.randint(0, 500, (rows,), dtype=torch.int64, generator=gen)
        lengths = torch.randint(0, width + 1, (rows,), dtype=torch.int32, generator=gen)
        lengths[0] = 0
        lengths[17] = 0
        lengths[-1] = 0
        state_rows = torch.randint(0, 300, (rows,), dtype=torch.int64, generator=gen)
        toks_in = torch.randint(0, 129280, (rows, width), dtype=torch.int64, generator=gen)
        pages = torch.randint(0, 64, (rows, 4), dtype=torch.int32, generator=gen)
        live_rows = torch.tensor(63, dtype=torch.int64)
        rot_off = torch.randint(0, 32, (rows,), dtype=torch.int64, generator=gen)
        steer = torch.randn((rows,), dtype=torch.float32, generator=gen)

        ref = pb.Metadata.pack(
            starts, lengths, state_rows, pages, toks_in, live_rows,
            token_capacity=tokens, sample_count=rows * width, max_query_tokens=width,
            rotary_offset=rot_off, steering_scales=steer, fuse_decode_prologue=False,
        )

        token_ids = torch.empty((tokens,), dtype=torch.int64)
        sample_indices = torch.empty((rows * width,), dtype=torch.int64)
        qsl = torch.empty((rows + 1,), dtype=torch.int32)
        sr_out = torch.empty((rows,), dtype=torch.int64)
        st_out = torch.empty((rows,), dtype=torch.int64)
        ln_out = torch.empty((rows,), dtype=torch.int32)
        req_out = torch.empty((tokens,), dtype=torch.int64)
        pos_out = torch.empty((tokens,), dtype=torch.int64)
        lc_out = torch.empty((2,), dtype=torch.int32)
        rot_out = torch.empty((tokens, 1), dtype=torch.int64)
        steer_out = torch.empty((tokens, 1), dtype=torch.float32)

        block_r = max(16, triton.next_power_of_2(rows))
        pb._metadata_pack_rows_kernel[(1,)](
            starts, lengths, state_rows, live_rows,
            sample_indices, qsl, sr_out, st_out, ln_out, lc_out,
            ROWS=rows, TOKENS=tokens, SAMPLE_COLS=width, BLOCK_R=block_r,
        )
        pb._metadata_pack_tokens_kernel[(triton.cdiv(tokens, 256),)](
            qsl, lc_out, starts, toks_in, rot_off, steer,
            token_ids, req_out, pos_out, rot_out, steer_out,
            ROWS=rows, WIDTH=width, TOKENS=tokens,
            BLOCK_R=block_r, LOG2_R=block_r.bit_length() - 1, BLOCK_T=256,
            HAS_ROTARY=True, HAS_STEERING=True,
        )
        assert torch.equal(token_ids, ref.token_ids)
        assert torch.equal(sample_indices, ref.sample_indices)
        assert torch.equal(qsl, ref.query_start_loc)
        assert torch.equal(sr_out, ref.state_rows)
        assert torch.equal(st_out, ref.starts)
        assert torch.equal(ln_out, ref.lengths)
        assert torch.equal(req_out, ref.requests)
        assert torch.equal(pos_out, ref.positions)
        assert torch.equal(lc_out, ref.live_counts)
        assert torch.equal(rot_out, ref.rotary_positions)
        assert torch.equal(steer_out, ref.steering_scale)

        # 2. Execute _paged_batch_update_status_kernel at capacity=256.
        totals = torch.zeros((1, 512), dtype=torch.float32)
        totals[0, 3] = 1.0  # local validation failure
        totals[0, 256 + 3] = 4.0
        totals[0, 256 + 7] = 2.0  # partial participants < world=4
        totals[0, 9] = 1.0  # both validation failure and partial participation
        totals[0, 256 + 9] = 2.0
        present = torch.zeros((256,), dtype=torch.bool)
        present[[3, 7, 9, 11]] = True
        status = torch.ones((256,), dtype=torch.int32)
        err = torch.zeros((256,), dtype=torch.int32)
        pb._paged_batch_update_status_kernel[(1,)](
            totals, present, status, err, CAP=256, BLOCK_CAP=256, WORLD_SIZE=4, ERROR_CODE=9,
        )
        assert int(status[3]) == 9 and int(err[3]) == ((pb.PAGED_BATCH_ERR_VALIDATION << 8) | pb.PAGED_BATCH_ERR_BASE)
        assert int(status[7]) == 9 and int(err[7]) == ((pb.PAGED_BATCH_ERR_PARTICIPATION << 8) | pb.PAGED_BATCH_ERR_BASE)
        assert int(status[9]) == 9 and int(err[9]) == (
            ((pb.PAGED_BATCH_ERR_VALIDATION | pb.PAGED_BATCH_ERR_PARTICIPATION) << 8) | pb.PAGED_BATCH_ERR_BASE
        )
        assert int(status[11]) == 1 and int(err[11]) == 0

        # 2b. Execute _pack_engram_rows_kernel + _pack_engram_tokens_kernel (rows=80, tokens=512).
        row_slot_ids = torch.randint(0, cap, (rows,), dtype=torch.int64, generator=gen)
        prop_act = torch.randint(0, 2, (rows,), dtype=torch.bool, generator=gen)
        adm = torch.randint(0, 2, (rows,), dtype=torch.bool, generator=gen)
        req_sr = torch.randint(0, 300, (cap, 2), dtype=torch.int64, generator=gen)
        ref_eng = pb.pack_engram_metadata(
            row_slot_ids, prop_act, adm, lengths, req_sr, starts, toks_in, live_rows,
            token_capacity=tokens, capacity=cap, fuse_decode_prologue=False,
        )
        e_tids = torch.empty((tokens,), dtype=torch.int64)
        e_qsl = torch.empty((rows + 1,), dtype=torch.int32)
        e_sr = torch.empty((rows,), dtype=torch.int64)
        e_st = torch.empty((rows,), dtype=torch.int64)
        e_ln = torch.empty((rows,), dtype=torch.int32)
        e_lc = torch.empty((2,), dtype=torch.int32)
        pb._pack_engram_rows_kernel[(1,)](
            row_slot_ids, prop_act, adm, lengths, req_sr, starts, live_rows,
            e_qsl, e_sr, e_st, e_ln, e_lc, req_sr.stride(0),
            ROWS=rows, CAPACITY=cap, BLOCK_R=block_r,
        )
        pb._pack_engram_tokens_kernel[(triton.cdiv(tokens, 256),)](
            e_qsl, e_lc, toks_in, e_tids,
            ROWS=rows, CAND_WIDTH=width, TOKENS=tokens,
            BLOCK_R=block_r, LOG2_R=block_r.bit_length() - 1, BLOCK_T=256,
        )
        assert torch.equal(e_tids, ref_eng.token_ids)
        assert torch.equal(e_qsl, ref_eng.query_start_loc)
        assert torch.equal(e_sr, ref_eng.state_rows)
        assert torch.equal(e_st, ref_eng.starts)
        assert torch.equal(e_ln, ref_eng.lengths)
        assert torch.equal(e_lc, ref_eng.live_counts)

        # 2c. Execute _paged_batch_begin_decode_rows_kernel + _tokens_kernel (rows=80, tokens=128).
        d_toks = 128
        d_act = torch.randint(0, 2, (rows,), dtype=torch.bool, generator=gen)
        d_act[0] = False
        d_act[-1] = True
        d_pend = torch.randint(0, 129280, (rows,), dtype=torch.int64, generator=gen)
        d_tids = torch.empty((d_toks,), dtype=torch.int64)
        d_sidx = torch.empty((rows,), dtype=torch.int64)
        d_qsl = torch.empty((rows + 1,), dtype=torch.int32)
        d_sr = torch.empty((rows,), dtype=torch.int64)
        d_ln = torch.empty((rows,), dtype=torch.int32)
        d_req = torch.empty((d_toks,), dtype=torch.int64)
        d_pos = torch.empty((d_toks,), dtype=torch.int64)
        d_lc = torch.empty((2,), dtype=torch.int32)
        d_steer = torch.empty((d_toks, 1), dtype=torch.float32)
        d_safe = torch.empty((rows,), dtype=torch.int64)
        pb._paged_batch_begin_decode_rows_kernel[(1,)](
            d_act, row_slot_ids, req_sr, live_rows,
            d_sidx, d_qsl, d_sr, d_ln, d_lc, d_safe, req_sr.stride(0),
            ROWS=rows, CAP=cap, BLOCK_R=block_r,
        )
        pb._paged_batch_begin_decode_tokens_kernel[(triton.cdiv(d_toks, 256),)](
            d_qsl, d_lc, d_pend, starts, steer,
            d_tids, d_req, d_pos, d_steer,
            ROWS=rows, TOKENS=d_toks, BLOCK_R=block_r, LOG2_R=block_r.bit_length() - 1,
            BLOCK_T=256, HAS_STEERING=True,
        )
        d_ends = d_act.to(torch.int32).cumsum(0, dtype=torch.int32)
        d_offs = torch.arange(d_toks, dtype=torch.int64)
        d_ref_req = (d_offs[:, None] >= d_ends[None, :]).sum(1).clamp(max=rows - 1)
        d_live = d_offs < d_ends[-1]
        assert torch.equal(d_req, d_ref_req)
        assert torch.equal(d_tids, torch.where(d_live, d_pend[d_ref_req], 0))
        assert torch.equal(d_pos, torch.where(d_live, starts[d_ref_req], -1))
        assert torch.equal(d_steer[:, 0], torch.where(d_live, steer[d_ref_req], 0.0))

        # 3. Execute _score_tiles -> _softmax_records -> _finish_distribution with 1 live + 1 dead row.
        B, W, V, L, BLK = 4, 2, 64, 32, 32
        WORLD = 2
        slots = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        gens = torch.ones((B,), dtype=torch.int64)
        live = torch.tensor(2, dtype=torch.int64)  # rows 2, 3 are dead!
        req_gen = torch.ones((B,), dtype=torch.int64)
        req_status = torch.tensor([1, 1, 1, 1], dtype=torch.int32)
        params = torch.zeros((B, 6), dtype=torch.float32)
        params[:, 0] = 1.0  # temperature=1
        params[:, 1] = 1.0  # top_p=1
        params[:, 3] = 1.0  # repeat=1
        top_k = torch.zeros((B,), dtype=torch.int32)
        hist = torch.zeros((B, V), dtype=torch.int32)
        gram = torch.zeros((B, V // 32), dtype=torch.int32)
        gram_en = torch.zeros((B,), dtype=torch.bool)
        seeds = torch.arange(B, dtype=torch.int64) + 10
        offsets = torch.zeros((B,), dtype=torch.int64)
        pending = torch.zeros((B,), dtype=torch.int64)
        drafts = torch.zeros((B, W), dtype=torch.int64)
        dummy = torch.zeros((1,), dtype=torch.float32)
        logits = torch.randn((B, W, V), dtype=torch.bfloat16, generator=gen)

        summaries, prob_shards = [], []
        for rank in range(WORLD):
            v_off = torch.tensor([rank * L], dtype=torch.int32)
            sl = logits[:, :, rank * L : (rank + 1) * L].contiguous()
            sp = torch.zeros((B * W, L), dtype=torch.float32)
            partials = torch.zeros((B * W, 6, 1), dtype=torch.float32)
            summary = torch.zeros((B * W, 8), dtype=torch.float32)
            vs._score_tiles[(1, B * W)](
                v_off, sl, sp, partials,
                dummy, dummy, dummy, pending, drafts,
                hist, slots, gens, live, req_gen, req_status,
                params, top_k, gram, gram_en, seeds, offsets,
                dummy, dummy, dummy, dummy, dummy,
                sl.stride(0), sl.stride(1), hist.stride(0), gram.stride(0),
                LOCAL=L, VOCAB=V, WIDTH=W, DRAFTS=W, PREFIX=W, BLOCKS=1,
                CAPACITY=B, BATCH=B, RUNNING=1, MARKOV=False, RANK=1, FP8=False,
                SAMPLE=False, STEP=0, BLOCK=BLK, HAS_LIMITS=False, HAS_INDICES=False,
                HAS_GATE=False, GRAMMAR_WIDTH=0,
            )
            vs._softmax_records[(B * W,)](partials, summary, dummy, BLOCKS=1, PAD=1, HAS_GATE=False, WORDS=8)
            summaries.append(summary)
            prob_shards.append(sp)

        gathered = torch.stack(summaries, dim=1).contiguous()
        valid_out = torch.zeros((B, W), dtype=torch.bool)
        v_off0 = torch.tensor([0], dtype=torch.int32)
        vs._finish_distribution[(1, B * W)](
            v_off0, prob_shards[0], gathered, valid_out, dummy, dummy, dummy,
            dummy, slots, gens, live, req_gen, req_status, params, dummy, dummy, dummy,
            LOCAL=L, VOCAB=V, WIDTH=W, STEP=0, WORLD=WORLD, CAPACITY=B, BATCH=B,
            RUNNING=1, SAMPLE=False, BLOCK=BLK, BLOCKS=1, RANK_PAD=WORLD,
            HAS_MASSES=False, HAS_LIMITS=False, HAS_CONFIDENCE=False, HAS_INDICES=False, HAS_GATE=False, WORDS=8,
        )
        # Rows 0, 1 are live -> valid=True; rows 2, 3 are dead -> valid=False strictly via invalid word!
        assert torch.equal(valid_out, torch.tensor([[True, True], [True, True], [False, False], [False, False]]))
        # Verify probabilities match exact softmax on live rows!
        ref_p0 = torch.softmax(logits[0, 0].float(), dim=-1)[:L]
        torch.testing.assert_close(prob_shards[0][0], ref_p0, atol=1e-5, rtol=1e-5)

        # 4. Execute _score_tiles_markov_batched with dead CTA early exit (B=32, live=16, ROWS_PER_CTA=16).
        B2, R2 = 32, 64
        logits2 = torch.randn((B2, 2, L), dtype=torch.bfloat16, generator=gen)
        probs2 = torch.zeros((B2 * 2, L), dtype=torch.float32)
        partials2 = torch.full((B2, 6, 1), 99.0, dtype=torch.float32)
        embed2 = torch.randn((V, R2), dtype=torch.bfloat16, generator=gen)
        head2 = torch.randn((L, R2), dtype=torch.bfloat16, generator=gen)
        slots2 = torch.arange(B2, dtype=torch.int64)
        gens2 = torch.ones((B2,), dtype=torch.int64)
        live2 = torch.tensor(16, dtype=torch.int64)
        req_gen2 = torch.ones((B2,), dtype=torch.int64)
        req_status2 = torch.ones((B2,), dtype=torch.int32)
        params2 = torch.zeros((B2, 6), dtype=torch.float32)
        params2[:, 0] = 0.0  # greedy avoids libdevice.log1p under CPU Triton interpreter
        params2[:, 3] = 1.0
        vs._score_tiles_markov_batched[(1, B2 // 16)](
            v_off0, logits2, probs2, partials2,
            embed2, head2, dummy, torch.zeros((B2,), dtype=torch.int64), torch.zeros((B2, 2), dtype=torch.int64),
            torch.zeros((B2, V), dtype=torch.int32), slots2, gens2, live2, req_gen2, req_status2,
            params2, torch.zeros((B2,), dtype=torch.int32), torch.zeros((B2, V // 32), dtype=torch.int32),
            torch.zeros((B2,), dtype=torch.bool), torch.arange(B2, dtype=torch.int64),
            torch.zeros((B2,), dtype=torch.int64), dummy, dummy,
            logits2.stride(0), logits2.stride(1), V, V // 32,
            LOCAL=L, VOCAB=V, WIDTH=2, DRAFTS=2, PREFIX=2, BLOCKS=1,
            CAPACITY=B2, BATCH=B2, RUNNING=1, MARKOV=True, RANK=R2, FP8=False,
            SAMPLE=True, STEP=0, BLOCK=BLK, ROWS_PER_CTA=16, HAS_LIMITS=False, HAS_GATE=False,
        )
        # Rows 0..15 active -> invalid==0; rows 16..31 skipped via r_base >= live_rows -> sentinel invalid==1.0!
        assert torch.all(partials2[:16, 4, 0] == 0.0)
        assert torch.all(partials2[16:, 4, 0] == 1.0)
        assert torch.all(torch.isneginf(partials2[16:, 0, 0]))
        print("TRITON_INTERPRET_OK")
        """
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "TRITON_INTERPRET_OK" in res.stdout

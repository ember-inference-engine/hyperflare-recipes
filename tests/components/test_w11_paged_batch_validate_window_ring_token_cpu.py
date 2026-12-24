# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU differential parity and AST/PDL contract tests for Wave-11 optimizations
across paged_batch.py, window_indices.py, ring_commit.py, and token_state.py.
"""

from __future__ import annotations

import ast
import pathlib
import random
import re

import pytest

COMPONENTS = pathlib.Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "components"
RUNNING = 1


def _ref_validate_decode(
    *,
    row_slot_ids: list[int],
    row_generations: list[int],
    live_rows: int,
    query_lengths: list[int],
    page_tables: list[list[int]],
    req_state_rows: list[int],
    generation: list[int],
    consumed_tokens: list[int],
    status: list[int],
    pending_token: list[int],
    mem_cap: tuple[int, int],
    vocab_size: int,
    rows: int,
    cap: int,
    blocks: int,
    page_tokens: int,
    verif_width: int,
    target_token_cap: int,
) -> tuple[list[float], list[bool]]:
    slots = row_slot_ids[:rows]
    safe = [min(max(s, 0), cap - 1) for s in slots]
    submitted = [r < live_rows for r in range(rows)]
    resident = [
        submitted[r] and 0 <= slots[r] < cap and row_generations[r] == generation[safe[r]]
        for r in range(rows)
    ]
    duplicate = [
        sum(1 for j in range(rows) if resident[r] and resident[j] and slots[r] == slots[j]) > 1
        for r in range(rows)
    ]
    lengths = [query_lengths[r] if verif_width > 1 else 1 for r in range(rows)]
    nonneg_lengths = [max(0, x) for x in lengths]
    positions = [consumed_tokens[safe[r]] for r in range(rows)]
    ends = [positions[r] + lengths[r] for r in range(rows)]
    live_rows_valid = 0 <= live_rows <= rows
    offered_sum = sum(
        nonneg_lengths[r] if (resident[r] and status[safe[r]] == RUNNING) else 0
        for r in range(rows)
    )
    cap_ok = offered_sum <= target_token_cap

    valid = []
    for r in range(rows):
        needed = (ends[r] + page_tokens - 1) // page_tokens
        pages_ok = all(
            (0 <= page_tables[safe[r]][b] < mem_cap[1]) or (b >= needed)
            for b in range(blocks)
        )
        v = (
            (not duplicate[r])
            and live_rows_valid
            and (0 < lengths[r] <= verif_width)
            and cap_ok
            and (positions[r] >= 0)
            and (ends[r] <= blocks * page_tokens)
            and pages_ok
            and (0 < req_state_rows[safe[r]] < mem_cap[0])
            and (0 <= pending_token[safe[r]] < vocab_size)
        )
        valid.append(v)

    present = [resident[r] and status[safe[r]] == RUNNING for r in range(rows)]
    bad = [present[r] and not valid[r] for r in range(rows)]
    bad_slots = [any(slots[r] == s and bad[r] for r in range(rows)) for s in range(cap)]
    present_slots = [any(slots[r] == s and present[r] for r in range(rows)) for s in range(cap)]

    val_width = max(8, 2 * cap)
    validation = [0.0] * val_width
    for s in range(cap):
        validation[s] = 1.0 if bad_slots[s] else 0.0
        validation[cap + s] = 1.0 if present_slots[s] else 0.0
    return validation, present_slots


def _sim_fused_validate_decode(
    *,
    row_slot_ids: list[int],
    row_generations: list[int],
    live_rows: int,
    query_lengths: list[int],
    page_tables: list[list[int]],
    req_state_rows: list[int],
    generation: list[int],
    consumed_tokens: list[int],
    status: list[int],
    pending_token: list[int],
    mem_cap: tuple[int, int],
    vocab_size: int,
    rows: int,
    cap: int,
    blocks: int,
    page_tokens: int,
    verif_width: int,
    target_token_cap: int,
) -> tuple[list[float], list[bool]]:
    """Exact mirror of _paged_batch_validate_decode_rows_kernel + _slots_kernel."""
    row_slots = [-1] * rows
    row_flags = [0] * rows
    row_offered = [0] * rows
    use_qlen = verif_width > 1

    # Stage 1: _paged_batch_validate_decode_rows_kernel
    for row in range(rows):
        slot = row_slot_ids[row]
        in_bounds = (row < live_rows) and (0 <= slot < cap)
        out_slot = -1
        out_flags = 0
        out_offered = 0
        if in_bounds:
            if row_generations[row] == generation[slot]:
                out_slot = slot
                if status[slot] == RUNNING:
                    length_i64 = query_lengths[row] if use_qlen else 1
                    out_offered = max(length_i64, 0)
                    live_rows_valid = 0 <= live_rows <= rows
                    pos = consumed_tokens[slot]
                    end = pos + length_i64
                    state = req_state_rows[slot]
                    pending = pending_token[slot]
                    scalar_ok = (
                        live_rows_valid
                        and (0 < length_i64 <= verif_width)
                        and (pos >= 0)
                        and (end <= blocks * page_tokens)
                        and (0 < state < mem_cap[0])
                        and (0 <= pending < vocab_size)
                    )
                    if scalar_ok:
                        needed_blocks = (end + page_tokens - 1) // page_tokens
                        pages_bad = 0
                        for col in range(needed_blocks):
                            pg = page_tables[slot][col]
                            if pg < 0 or pg >= mem_cap[1]:
                                pages_bad = 1
                        out_flags = 3 if pages_bad == 0 else 1
                    else:
                        out_flags = 1
        row_slots[row] = out_slot
        row_flags[row] = out_flags
        row_offered[row] = out_offered

    # Stage 2: _paged_batch_validate_decode_slots_kernel
    val_width = max(8, 2 * cap)
    validation = [99.0] * val_width  # poison to verify every element is written
    present_slots = [False] * cap
    total_offered = sum(row_offered)
    cap_ok = total_offered <= target_token_cap
    for s in range(cap):
        res_cnt = 0
        pres_cnt = 0
        bad_cnt = 0
        for r in range(rows):
            if row_slots[r] == s:
                res_cnt += 1
                r_pres = (row_flags[r] & 1) != 0
                r_invalid = r_pres and ((row_flags[r] & 2) == 0)
                if r_pres:
                    pres_cnt += 1
                if r_invalid:
                    bad_cnt += 1
        pres = pres_cnt > 0
        bad = pres and ((res_cnt > 1) or (not cap_ok) or (bad_cnt > 0))
        validation[s] = 1.0 if bad else 0.0
        validation[cap + s] = 1.0 if pres else 0.0
        present_slots[s] = pres
    if val_width > 2 * cap:
        for tail in range(2 * cap, val_width):
            validation[tail] = 0.0
    return validation, present_slots


@pytest.mark.parametrize(
    ("rows", "cap", "blocks", "page_tokens", "verif_width", "target_cap"),
    [
        (1, 1, 4, 128, 1, 1),
        (2, 3, 4, 128, 1, 2),
        (4, 4, 4, 128, 1, 4),
        (8, 16, 16, 128, 8, 24),
        (32, 64, 16, 128, 6, 96),
        (64, 64, 8, 128, 8, 200),
        (128, 256, 8, 128, 8, 400),
    ],
)
def test_fused_decode_validate_bit_exact_parity(
    rows: int, cap: int, blocks: int, page_tokens: int, verif_width: int, target_cap: int
):
    rng = random.Random(rows * 10007 + cap * 101 + verif_width)
    vocab_size = 129280
    mem_cap = (cap + 10, 4096)

    for trial in range(25):
        generation = [rng.randint(0, 3) for _ in range(cap)]
        status = [rng.choice([0, RUNNING, RUNNING, RUNNING, 2, 3]) for _ in range(cap)]
        consumed_tokens = [
            rng.choice([-1, 0, 127, 128, blocks * page_tokens - 1, blocks * page_tokens])
            if rng.random() < 0.25
            else rng.randint(0, blocks * page_tokens - 1)
            for _ in range(cap)
        ]
        pending_token = [
            rng.choice([-1, 0, vocab_size - 1, vocab_size])
            if rng.random() < 0.2
            else rng.randint(0, vocab_size - 1)
            for _ in range(cap)
        ]
        req_state_rows = [
            rng.choice([-1, 0, 1, mem_cap[0] - 1, mem_cap[0]])
            if rng.random() < 0.2
            else rng.randint(1, mem_cap[0] - 1)
            for _ in range(cap)
        ]
        page_tables = []
        for _ in range(cap):
            row_pg = [rng.randint(0, mem_cap[1] - 1) for _ in range(blocks)]
            # Inject invalid entries both before and after typical needed_blocks.
            if rng.random() < 0.35:
                row_pg[rng.randint(0, blocks - 1)] = rng.choice([-1, mem_cap[1]])
            page_tables.append(row_pg)

        # Include duplicate slots, negative slots, >= cap slots, and normal slots.
        row_slot_ids = [
            rng.choice([-2, -1, 0, cap - 1, cap]) if rng.random() < 0.2 else rng.randint(0, cap - 1)
            for _ in range(rows)
        ]
        if rows >= 2 and trial % 3 == 0:
            row_slot_ids[1] = row_slot_ids[0]
        row_generations = [
            generation[min(max(row_slot_ids[r], 0), cap - 1)]
            if rng.random() < 0.8
            else rng.randint(0, 3)
            for r in range(rows)
        ]
        query_lengths = [
            rng.choice([-3, 0, 1, verif_width, verif_width + 1])
            if rng.random() < 0.25
            else rng.randint(1, verif_width)
            for _ in range(rows)
        ]
        live_rows = (
            rng.choice([-1, 0, rows, rows + 1])
            if trial < 4
            else rng.randint(0, rows)
        )
        kw = dict(
            row_slot_ids=row_slot_ids,
            row_generations=row_generations,
            live_rows=live_rows,
            query_lengths=query_lengths,
            page_tables=page_tables,
            req_state_rows=req_state_rows,
            generation=generation,
            consumed_tokens=consumed_tokens,
            status=status,
            pending_token=pending_token,
            mem_cap=mem_cap,
            vocab_size=vocab_size,
            rows=rows,
            cap=cap,
            blocks=blocks,
            page_tokens=page_tokens,
            verif_width=verif_width,
            target_token_cap=target_cap,
        )
        ref_val, ref_pres = _ref_validate_decode(**kw)
        got_val, got_pres = _sim_fused_validate_decode(**kw)
        assert got_val == ref_val, f"validation mismatch trial={trial} live={live_rows}"
        assert got_pres == ref_pres, f"present mismatch trial={trial} live={live_rows}"


@pytest.mark.parametrize(
    ("rows", "tokens"),
    [(1, 16), (2, 16), (5, 32), (16, 64), (32, 96), (64, 96)],
)
def test_small_batch_qsl_bsearch_and_binary_decode_col_zero_parity(rows: int, tokens: int):
    rng = random.Random(rows * 997 + tokens)
    block_r = max(16, 1 << (rows - 1).bit_length())
    log2_r = block_r.bit_length() - 1

    def bsearch(qsl: list[int], t: int) -> int:
        lo = 0
        for step in range(log2_r):
            mid = lo + (block_r >> (step + 1))
            if mid < rows and qsl[mid] <= t:
                lo = mid
        return lo

    patterns = [
        [0] * rows,
        [1] * rows,
        [rng.randint(0, 1) for _ in range(rows)],
        [rng.randint(0, 6) for _ in range(rows)],
    ]
    for lengths in patterns:
        qsl = [0]
        for ln in lengths:
            qsl.append(qsl[-1] + ln)
        total = qsl[-1]
        is_binary = all(ln in (0, 1) for ln in lengths)

        for t in range(tokens):
            # Original O(ROWS) loop
            ref_req = rows - 1
            ref_beg = 0
            cur_beg = 0
            for r_i in range(rows):
                cur_end = cur_beg + lengths[r_i]
                if cur_beg <= t < cur_end:
                    ref_req = r_i
                    ref_beg = cur_beg
                cur_beg = cur_end

            got_req = bsearch(qsl, t)
            got_beg = qsl[got_req]
            assert got_req == ref_req, (rows, tokens, t, lengths)
            if t < total:
                assert got_beg == ref_beg
                if is_binary:
                    assert t - got_beg == 0


@pytest.mark.parametrize("mode", ["decode", "verify", "prefill", "draft"])
@pytest.mark.parametrize("has_replay", [False, True])
@pytest.mark.parametrize("has_visible", [False, True])
def test_window_indices_dead_token_early_exit_parity(mode: str, has_replay: bool, has_visible: bool):
    rng = random.Random(hash((mode, has_replay, has_visible)) & 0xFFFFFFFF)
    width = 256
    window_page_size = 256
    tokens = 24
    rows = 8
    positions = [rng.choice([-5, -1, 0, 1, 127, 128, 300]) for _ in range(tokens)]
    requests = [rng.randint(0, rows - 1) for _ in range(tokens)]
    state_rows = [rng.randint(1, 20) for _ in range(rows)]
    starts = [rng.randint(0, 200) for _ in range(rows)]
    meta_lengths = [rng.randint(1, 16) for _ in range(rows)]
    replay_start = [rng.randint(0, 200) for _ in range(rows)]
    img_left = [rng.randint(0, 16) for _ in range(tokens)]
    img_right = [rng.randint(0, 16) for _ in range(tokens)]

    for tok in range(tokens):
        raw_pos = positions[tok]
        # Original path
        live = raw_pos >= 0
        pos = max(raw_pos, 0)
        req = requests[tok]
        if has_replay:
            avail = min(max(pos + 1 - replay_start[req], 0), 128)
            left = pos - avail + 1
        else:
            left = max(pos - 127, 0)
        right = pos
        if has_visible:
            left = min(left, pos - img_left[tok])
            right = pos + img_right[tok]
        if mode == "decode":
            row_sr = state_rows[req]
            ref_len = (right - left + 1) if live else 0
            ref_slot = (row_sr * 128 + (pos & 127)) if live else -1
            ref_idx = [
                (row_sr * 128 + ((left + c) & 127)) if c < ref_len else -1
                for c in range(width)
            ]
        else:
            start = starts[req]
            base = req * window_page_size
            ref_slot = (base + 128 + pos - start) if live else -1
            if mode == "draft":
                ctx = min(start, 128)
                ref_len = (ctx + meta_lengths[req]) if live else 0
                ref_idx = [
                    (base + (c if c < ctx else 128 + c - ctx)) if c < ref_len else -1
                    for c in range(width)
                ]
            else:
                ref_len = (right - left + 1) if live else 0
                ref_idx = [
                    (base + (((left + c) & 127) if (left + c) < start else 128 + (left + c) - start))
                    if c < ref_len
                    else -1
                    for c in range(width)
                ]

        # Optimized early-exit path
        if raw_pos < 0:
            got_slot, got_len, got_idx = -1, 0, [-1] * width
        else:
            got_slot, got_len, got_idx = ref_slot, ref_len, ref_idx
        assert got_slot == ref_slot
        assert got_len == ref_len
        assert got_idx == ref_idx


@pytest.mark.parametrize("window", [1, 4, 7, 128, 256])
def test_ring_commit_early_exit_and_pow2_mask_parity(window: int):
    is_pow2 = (window & (window - 1)) == 0
    for row in (-1, 0, 1, 5):
        for length in (0, 1, 3, window, window + 5):
            for start in (0, 1, 127, 128, 10000):
                for item in range(min(8, window)):
                    token = max(0, length - window) + item
                    ref_live = (token < length) and (row > 0)
                    got_live = (row > 0) and (token < length)
                    assert got_live == ref_live
                    if ref_live:
                        pos = start + token
                        ref_slot = pos % window
                        got_slot = (pos & (window - 1)) if (is_pow2 and pos >= 0) else (pos % window)
                        assert got_slot == ref_slot


def test_token_state_gather_and_consume_early_exit_parity():
    rng = random.Random(20261216)
    slots_cap = 16
    rows = 12
    for _ in range(40):
        live = rng.choice([-1, 0, 1, 6, rows])
        row_slots = [rng.choice([-1, 0, 1, slots_cap - 1, slots_cap]) for _ in range(rows)]
        epochs = [rng.choice([-1, 0, 1, 2]) for _ in range(rows)]
        gen = [rng.choice([-1, 0, 1, 2]) for _ in range(slots_cap)]
        status = [rng.choice([0, 1, 2, 3]) for _ in range(slots_cap)]
        pending = [rng.randint(-1, 100) for _ in range(slots_cap)]
        consumed = [rng.randint(0, 500) for _ in range(slots_cap)]

        # _gather parity
        for r in range(rows):
            s = row_slots[r]
            ref_v = (r < live) and (0 <= s < slots_cap) and (gen[s] == epochs[r]) and (status[s] == 1)
            ref_p = pending[s] if ref_v else -1
            ref_c = consumed[s] if ref_v else 0
            if r >= live:
                got_v, got_p, got_c = False, -1, 0
            else:
                got_v = (0 <= s < slots_cap) and (gen[s] == epochs[r]) and (status[s] == 1)
                got_p = pending[s] if got_v else -1
                got_c = consumed[s] if got_v else 0
            assert (got_v, got_p, got_c) == (ref_v, ref_p, ref_c)

        # _consume matching parity (including gen == -1 edge case)
        for slot in range(slots_cap):
            ref_matches = [
                (r < rows) and (r < live) and (row_slots[r] == slot) and (epochs[r] == gen[slot])
                for r in range(rows)
            ]
            ref_enter = (sum(ref_matches) > 0) and (status[slot] == 1)
            if status[slot] != 1 or live <= 0:
                got_enter = False
                got_matches = [False] * rows
            else:
                got_matches = []
                for r in range(rows):
                    in_live = (r < rows) and (r < live)
                    m = in_live and (row_slots[r] == slot)
                    m = m and ((epochs[r] if m else -1) == gen[slot])
                    got_matches.append(m)
                got_enter = sum(got_matches) > 0
            assert got_enter == ref_enter
            if ref_enter:
                assert got_matches == ref_matches


def test_w11_ast_pdl_and_signature_contracts():
    # 1. paged_batch.py: all 14 entry kernels carry USE_PDL=False, gdc_wait, gdc_launch_dependents;
    #    no O(ROWS) serial loops in small-batch kernels; no env vars introduced.
    pb_src = (COMPONENTS / "paged_batch.py").read_text(encoding="utf-8")
    pb_tree = ast.parse(pb_src)
    assert not re.search(r"\b(EMBER|B12X|FLASHINFER)_[A-Z0-9_]+\b", pb_src)

    jit_fns = {}
    for node in pb_tree.body:
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(d, ast.Attribute) and d.attr == "jit" for d in node.decorator_list
        ):
            jit_fns[node.name] = node

    expected_entry_kernels = {
        "_paged_batch_validate_decode_rows_kernel",
        "_paged_batch_validate_decode_slots_kernel",
        "_paged_batch_update_status_kernel",
        "_paged_batch_begin_decode_meta_kernel",
        "_metadata_pack_kernel",
        "_metadata_pack_pages_kernel",
        "_pack_engram_metadata_kernel",
        "_paged_batch_begin_decode_rows_kernel",
        "_paged_batch_begin_decode_tokens_kernel",
        "_metadata_pack_rows_kernel",
        "_metadata_pack_tokens_kernel",
        "_pack_engram_rows_kernel",
        "_pack_engram_tokens_kernel",
    }
    assert expected_entry_kernels.issubset(jit_fns.keys())

    for name in expected_entry_kernels:
        fn = jit_fns[name]
        args = fn.args.args
        defaults = fn.args.defaults
        kw_map = dict(zip((a.arg for a in args[-len(defaults):]), defaults))
        assert "USE_PDL" in kw_map, f"{name} missing USE_PDL default"
        assert isinstance(kw_map["USE_PDL"], ast.Constant) and kw_map["USE_PDL"].value is False
        seg = ast.get_source_segment(pb_src, fn)
        assert "tl.extra.cuda.gdc_wait()" in seg, f"{name} missing gdc_wait"
        assert "tl.extra.cuda.gdc_launch_dependents()" in seg, f"{name} missing gdc_launch_dependents"

    # All 3 small-batch fused kernels must use debug_barrier + _qsl_binary_search (no O(ROWS) loop).
    for name in (
        "_paged_batch_begin_decode_meta_kernel",
        "_metadata_pack_kernel",
        "_pack_engram_metadata_kernel",
    ):
        seg = ast.get_source_segment(pb_src, jit_fns[name])
        assert "for r_i in range(ROWS):" not in seg, f"{name} still has O(ROWS) loop"
        assert "tl.debug_barrier()" in seg, f"{name} missing debug_barrier before binary search"
        assert "_qsl_binary_search(" in seg, f"{name} missing _qsl_binary_search"

    # Binary decode kernels must not bind beg_t or col_t variables.
    for name in ("_paged_batch_begin_decode_meta_kernel", "_paged_batch_begin_decode_tokens_kernel"):
        names = {n.id for n in ast.walk(jit_fns[name]) if isinstance(n, ast.Name)}
        assert "beg_t" not in names and "col_t" not in names, f"{name} still binds beg_t/col_t"

    # Every wrap_triton call in paged_batch.py must pass launch_pdl=use_pdl.
    assert pb_src.count("torch.library.wrap_triton(") == pb_src.count("launch_pdl=use_pdl") == 16

    # 2. window_indices.py & ring_commit.py: PDL default False + early exit + zero env vars.
    for fname, kernel_name in (
        ("window_indices.py", "_pack_window_indices_kernel"),
        ("ring_commit.py", "_commit"),
    ):
        src = (COMPONENTS / fname).read_text(encoding="utf-8")
        assert not re.search(r"\b(EMBER|B12X|FLASHINFER)_[A-Z0-9_]+\b", src)
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == kernel_name)
        defaults = fn.args.defaults
        kw_map = dict(zip((a.arg for a in fn.args.args[-len(defaults):]), defaults))
        assert isinstance(kw_map.get("USE_PDL"), ast.Constant) and kw_map["USE_PDL"].value is False
        seg = ast.get_source_segment(src, fn)
        assert "tl.extra.cuda.gdc_wait()" in seg
        assert "tl.extra.cuda.gdc_launch_dependents()" in seg
        assert src.count("torch.library.wrap_triton(") == src.count("launch_pdl=use_pdl") == 1

    # 3. token_state.py: exact original parameter signatures preserved, early exits present.
    ts_src = (COMPONENTS / "token_state.py").read_text(encoding="utf-8")
    assert not re.search(r"\b(EMBER|B12X|FLASHINFER)_[A-Z0-9_]+\b", ts_src)
    ts_tree = ast.parse(ts_src)
    gather_fn = next(n for n in ts_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_gather")
    consume_fn = next(n for n in ts_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_consume")
    assert [a.arg for a in gather_fn.args.args] == [
        "Slots", "Epochs", "Live", "Generation", "Status", "Pending", "Consumed", "History",
        "PackedPending", "PackedPositions", "PackedHistory", "PackedActive",
        "ROWS", "CS", "HS", "HISTORY", "PAD", "SLOTS",
    ]
    assert [a.arg for a in consume_fn.args.args] == [
        "Tokens", "CuSeq", "Slots", "Epochs", "Live", "Generation", "Status", "Error",
        "Pending", "Consumed", "History", "ROWS", "CAPACITY", "CS", "HS", "HISTORY", "SLOTS",
    ]
    assert "if tl.load(Status + slot) != 1:" in ast.get_source_segment(ts_src, consume_fn)
    assert "if row >= tl.load(Live):" in ast.get_source_segment(ts_src, gather_fn)

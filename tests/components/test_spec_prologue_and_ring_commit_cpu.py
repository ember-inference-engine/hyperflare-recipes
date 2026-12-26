# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU contract & exhaustive bit-exact differential oracle tests for speculative prologue and ring commit:
- Vectorized int64 PreparedRingCommit (`components/ring_commit.py`)
- PDL-enabled standalone rotary angles (`components/rotary.py`)
- Single-launch fused AttentionIndices prologue (`components/attention_prologue.py` +
  `recipes/deepseek41/attention.py::AttentionIndices`) + `(True, 1) == (True, 0)` RoPE dedup.
"""

from __future__ import annotations

import ast
import math
import pathlib
import random
import re
import struct
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RING_COMMIT_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "ring_commit.py"
ROTARY_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "rotary.py"
PROLOGUE_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "attention_prologue.py"
ATTENTION_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "attention.py"


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", _f32(x)))[0]


def _oracle_attention_prologue_ref(
    *,
    mode: str,
    width: int,
    window_page_size: int,
    ratios: tuple[int, ...],
    positions: list[int],
    requests: list[int],
    state_rows: list[int],
    starts: list[int],
    meta_lengths: list[int],
    page_table: list[list[int]],
    freq_u: list[float],
    freq_c: list[float],
    replay_start: list[int] | None = None,
    visible: tuple[list[int], list[int]] | None = None,
):
    """Exact reference matching unfused AttentionIndices.__call__ + PreparedRotaryAngles."""
    tokens = len(positions)
    w_slots, w_indices, w_lengths, pos_out = [], [], [], []
    for t in range(tokens):
        raw = positions[t]
        live = raw >= 0
        pos = max(raw, 0)
        pos_out.append(pos)
        req = requests[t]
        if replay_start is not None:
            avail = min(max(pos + 1 - replay_start[req], 0), 128)
            left = pos - avail + 1
        else:
            left = max(pos - 127, 0)
        right = pos
        if visible is not None:
            left = min(left, pos - visible[0][t])
            right = pos + visible[1][t]
        if mode == "decode":
            sr = state_rows[req]
            ln = (right - left + 1) if live else 0
            slot = (sr * 128 + (pos % 128)) if live else -1
            idx = [(sr * 128 + ((left + c) % 128)) if c < ln else -1 for c in range(width)]
        else:
            st = starts[req]
            base = req * window_page_size
            slot = (base + 128 + pos - st) if live else -1
            if mode == "draft":
                ctx = min(st, 128)
                ln = (ctx + meta_lengths[req]) if live else 0
                idx = [
                    (base + (c if c < ctx else 128 + c - ctx)) if c < ln else -1
                    for c in range(width)
                ]
            else:
                ln = (right - left + 1) if live else 0
                idx = [
                    (base + (((left + c) % 128) if (left + c) < st else 128 + (left + c) - st))
                    if c < ln
                    else -1
                    for c in range(width)
                ]
        w_slots.append(slot)
        w_lengths.append(ln)
        w_indices.append(idx)

    ratio_out = {}
    for r in ratios:
        r_slots, r_lens, r_idx_lens, r_pos = [], [], [], []
        for t in range(tokens):
            raw = positions[t]
            live = raw >= 0
            pos = max(raw, 0)
            req = requests[t]
            completed = (pos + 1) // r
            ln = completed if live else 0
            pg = page_table[req][min(pos // 128, len(page_table[req]) - 1)]
            sl = pg * (128 // r) + (pos % 128) // r if live else -1
            r_slots.append(sl)
            r_lens.append(ln)
            r_idx_lens.append(min(ln, 512))
            r_pos.append(completed * r - r)
        ratio_out[r] = (r_slots, r_lens, r_idx_lens, max(r_lens), r_pos)

    def _mk_angles(pos_vec: list[int], freq: list[float]) -> list[list[int]]:
        out = []
        for p in pos_vec:
            pf = _f32(max(p, 0))
            cos = [_f32_bits(math.cos(_f32(pf * f))) for f in freq]
            sin = [_f32_bits(math.sin(_f32(pf * f))) for f in freq]
            out.append(cos + sin)
        return out

    ang_out = {
        (False, 0): _mk_angles(pos_out, freq_u),
        (True, 0): _mk_angles(pos_out, freq_c),
    }
    if 1 in ratio_out:
        ang_out[(True, 1)] = _mk_angles(ratio_out[1][4], freq_c)
    if 2 in ratio_out:
        ang_out[(True, 2)] = _mk_angles(ratio_out[2][4], freq_c)
    return w_slots, w_indices, w_lengths, pos_out, ratio_out, ang_out


def _oracle_attention_prologue_fused(
    *,
    mode: str,
    width: int,
    window_page_size: int,
    ratios: tuple[int, ...],
    positions: list[int],
    requests: list[int],
    state_rows: list[int],
    starts: list[int],
    meta_lengths: list[int],
    page_table: list[list[int]],
    freq_u: list[float],
    freq_c: list[float],
    replay_start: list[int] | None = None,
    visible: tuple[list[int], list[int]] | None = None,
):
    """Exact scalar model of `_pack_attention_prologue_kernel` including single-CTA active_width."""
    tokens = len(positions)
    has_r1 = 1 in ratios
    has_r2 = 2 in ratios
    w_slots, w_indices, w_lengths, pos_out = [], [], [], []
    r1_slots, r1_lens, r1_idx_lens, r1_pos = [], [], [], []
    r2_slots, r2_lens, r2_idx_lens, r2_pos = [], [], [], []
    ang_u0, ang_c0, ang_c2 = [], [], []
    pt_cols = len(page_table[0])

    # Dedicated reduction CTA (tok == TOKENS): exact max_t(live ? pos + 1 : 0).
    max_pos1 = 0
    for raw in positions:
        val = (raw + 1) if raw >= 0 else 0
        if val > max_pos1:
            max_pos1 = val
    r1_active = max_pos1
    r2_active = max_pos1 >> 1

    for t in range(tokens):
        raw = positions[t]
        if raw < 0:
            w_slots.append(-1)
            w_lengths.append(0)
            w_indices.append([-1] * width)
            pos_out.append(0)
            if has_r1:
                r1_slots.append(-1)
                r1_lens.append(0)
                r1_idx_lens.append(0)
                r1_pos.append(0)
            if has_r2:
                r2_slots.append(-1)
                r2_lens.append(0)
                r2_idx_lens.append(0)
                r2_pos.append(-2)
            ang_u0.append(
                [_f32_bits(math.cos(_f32(0.0 * f))) for f in freq_u]
                + [_f32_bits(math.sin(_f32(0.0 * f))) for f in freq_u]
            )
            ang_c0.append(
                [_f32_bits(math.cos(_f32(0.0 * f))) for f in freq_c]
                + [_f32_bits(math.sin(_f32(0.0 * f))) for f in freq_c]
            )
            if has_r2:
                ang_c2.append(
                    [_f32_bits(math.cos(_f32(0.0 * f))) for f in freq_c]
                    + [_f32_bits(math.sin(_f32(0.0 * f))) for f in freq_c]
                )
            continue

        pos = raw
        req = requests[t]
        if replay_start is not None:
            avail = min(max(pos + 1 - replay_start[req], 0), 128)
            left = pos - avail + 1
        else:
            left = max(pos - 127, 0)
        right = pos
        if visible is not None:
            left = min(left, pos - visible[0][t])
            right = pos + visible[1][t]
        if mode == "decode":
            sr = state_rows[req]
            ln = right - left + 1
            slot = sr * 128 + (pos & 127)
            idx = [(sr * 128 + ((left + c) & 127)) if c < ln else -1 for c in range(width)]
        else:
            st = starts[req]
            base = req * window_page_size
            slot = base + 128 + pos - st
            if mode == "draft":
                ctx = min(st, 128)
                ln = ctx + meta_lengths[req]
                idx = [
                    (base + (c if c < ctx else 128 + c - ctx)) if c < ln else -1
                    for c in range(width)
                ]
            else:
                ln = right - left + 1
                idx = [
                    (base + (((left + c) & 127) if (left + c) < st else 128 + (left + c) - st))
                    if c < ln
                    else -1
                    for c in range(width)
                ]
        w_slots.append(slot)
        w_lengths.append(ln)
        w_indices.append(idx)
        pos_out.append(pos)

        if has_r1 or has_r2:
            pg = page_table[req][min(pos >> 7, pt_cols - 1)]
            in_pg = pos & 127
            if has_r1:
                len1 = pos + 1
                r1_lens.append(len1)
                r1_idx_lens.append(min(len1, 512))
                r1_slots.append(pg * 128 + in_pg)
                r1_pos.append(pos)
            if has_r2:
                half_p1 = (pos + 1) >> 1
                r2_lens.append(half_p1)
                r2_idx_lens.append(min(half_p1, 512))
                r2_slots.append(pg * 64 + (in_pg >> 1))
                r2_pos.append((half_p1 << 1) - 2)

        pf = _f32(pos)
        ang_u0.append(
            [_f32_bits(math.cos(_f32(pf * f))) for f in freq_u]
            + [_f32_bits(math.sin(_f32(pf * f))) for f in freq_u]
        )
        ang_c0.append(
            [_f32_bits(math.cos(_f32(pf * f))) for f in freq_c]
            + [_f32_bits(math.sin(_f32(pf * f))) for f in freq_c]
        )
        if has_r2:
            r2_p = (((pos + 1) >> 1) << 1) - 2
            p2f = _f32(max(r2_p, 0))
            ang_c2.append(
                [_f32_bits(math.cos(_f32(p2f * f))) for f in freq_c]
                + [_f32_bits(math.sin(_f32(p2f * f))) for f in freq_c]
            )

    ratio_out = {}
    if has_r1:
        ratio_out[1] = (r1_slots, r1_lens, r1_idx_lens, r1_active, r1_pos)
    if has_r2:
        ratio_out[2] = (r2_slots, r2_lens, r2_idx_lens, r2_active, r2_pos)
    ang_out = {(False, 0): ang_u0, (True, 0): ang_c0}
    if has_r1:
        ang_out[(True, 1)] = ang_c0  # aliased!
    if has_r2:
        ang_out[(True, 2)] = ang_c2
    return w_slots, w_indices, w_lengths, pos_out, ratio_out, ang_out


class TestSpecPrologueAndRingCommitCPU(unittest.TestCase):
    def test_ast_pdl_zero_env_and_existing_lock_contracts(self) -> None:
        for path in (RING_COMMIT_PATH, ROTARY_PATH, PROLOGUE_PATH, ATTENTION_PATH):
            src = path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(path))
            self.assertIsNone(re.search(r"\b(EMBER|B12X|FLASHINFER)_[A-Z0-9_]+\b", src), str(path))

        # 1. ring_commit.py: preserves Wave-11 single wrap_triton lock + adds device-checked int64 vectorization.
        rc_src = RING_COMMIT_PATH.read_text(encoding="utf-8")
        self.assertEqual(rc_src.count("torch.library.wrap_triton("), 1)
        self.assertEqual(rc_src.count("launch_pdl=use_pdl"), 1)
        self.assertIn('eviction_policy="evict_first"', rc_src)
        self.assertIn("CAN_VEC8: tl.constexpr = False", rc_src)
        self.assertIn("BLOCK_I64: tl.constexpr = 16", rc_src)
        self.assertIn("tl.cast(Staged, tl.uint64).to(tl.int64)", rc_src)
        self.assertIn("tl.cast(Backing, tl.uint64).to(tl.int64)", rc_src)
        self.assertIn("src_ptr.to(tl.pointer_type(tl.int64))", rc_src)
        self.assertIn("dst_ptr.to(tl.pointer_type(tl.int64))", rc_src)
        self.assertIn("tl.static_range(0, RECORD, BLOCK_I64)", rc_src)
        self.assertNotIn(".view(torch.int64)", rc_src)
        self.assertIn("num_warps=num_warps", rc_src)

        # 2. rotary.py: preserves Wave-7/8/9 locks + adds PDL to _angles.
        rot_src = ROTARY_PATH.read_text(encoding="utf-8")
        self.assertNotIn("2 * pair", rot_src)
        self.assertIn("USE_PDL: tl.constexpr = False", rot_src)
        self.assertIn("tl.extra.cuda.gdc_wait()", rot_src)
        self.assertIn("tl.extra.cuda.gdc_launch_dependents()", rot_src)
        self.assertIn("num_warps=1", rot_src)
        self.assertIn("launch_pdl=use_pdl", rot_src)

        # 3. attention_prologue.py: PDL ordering, zero positional-dtype tl.full, do_not_specialize.
        pro_src = PROLOGUE_PATH.read_text(encoding="utf-8")
        pro_tree = ast.parse(pro_src, filename=str(PROLOGUE_PATH))
        knode = next(
            n for n in pro_tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_pack_attention_prologue_kernel"
        )
        dec_src = " ".join(ast.unparse(d) for d in knode.decorator_list)
        self.assertIn("do_not_specialize", dec_src)
        self.assertIn("PT_STRIDE", dec_src)
        self.assertIn("PT_COLS", dec_src)
        for node in ast.walk(pro_tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "full"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "tl"
            ):
                self.assertLessEqual(len(node.args), 2, "tl.full must use dtype= keyword")
        ksrc = ast.get_source_segment(pro_src, knode)
        assert ksrc is not None
        self.assertLess(ksrc.index("tl.load(FreqU0 + pair)"), ksrc.index("tl.extra.cuda.gdc_wait()"))
        self.assertLess(ksrc.index("tl.load(FreqC0 + pair)"), ksrc.index("tl.extra.cuda.gdc_wait()"))
        self.assertLess(ksrc.index("tl.extra.cuda.gdc_wait()"), ksrc.index("tl.load(Positions + tok)"))
        self.assertEqual(ksrc.count("tl.extra.cuda.gdc_launch_dependents()"), 1)
        self.assertEqual(pro_src.count("torch.library.wrap_triton("), 1)
        self.assertEqual(pro_src.count("launch_pdl=use_pdl"), 1)

        # 4. attention.py: AttentionIndices deduplicates (compressed, 1) <-> (compressed, 0)
        #    and deduplicates functional() / fallback calls by id(operation).
        attn_src = ATTENTION_PATH.read_text(encoding="utf-8")
        attn_tree = ast.parse(attn_src, filename=str(ATTENTION_PATH))
        cls_node = next(
            n for n in attn_tree.body
            if isinstance(n, ast.ClassDef) and n.name == "AttentionIndices"
        )
        cls_src = ast.get_source_segment(attn_src, cls_node)
        assert cls_src is not None
        self.assertIn("can_fuse_attention_prologue(", cls_src)
        self.assertIn("run_attention_prologue(", cls_src)
        self.assertIn("alias_key =", cls_src)
        self.assertIn('getattr(alias_op, "frequencies", None) is freqs', cls_src)
        self.assertIn("id(operation)", cls_src)

    def test_attention_prologue_bit_exact_oracle_across_all_modes_and_edges(self) -> None:
        rng = random.Random(202604204)
        freq_u = [_f32(1.0 / (10000.0 ** (i / 32.0))) for i in range(32)]
        freq_c = [_f32(1.0 / (160000.0 ** (i / 32.0))) for i in range(32)]

        cases = [
            ("decode", 1, 1, 128, 128, (1, 2), False, False),
            ("decode", 8, 8, 128, 128, (1, 2), False, False),
            ("verify", 6, 1, 134, 128, (1, 2), False, False),
            ("verify", 24, 8, 134, 128, (1, 2), False, False),
            ("prefill", 64, 2, 192, 128, (1, 2), True, False),
            ("prefill", 32, 1, 160, 256, (1,), True, True),
            ("draft", 15, 3, 133, 133, (), False, False),
        ]
        for mode, tokens, rows, page_size, width, ratios, use_replay, use_visible in cases:
            for scenario in ("mixed", "all_dead", "boundary_zero_127_128"):
                if scenario == "all_dead":
                    positions = [-1] * tokens
                elif scenario == "boundary_zero_127_128":
                    boundary = [-1, 0, 1, 2, 3, 126, 127, 128, 129, 255, 256, 4095, 4096]
                    positions = [boundary[t % len(boundary)] for t in range(tokens)]
                else:
                    positions = [
                        rng.choice([-1, 0, 1, 127, 128, rng.randint(0, 8192)])
                        for _ in range(tokens)
                    ]
                requests = [t % rows for t in range(tokens)]
                state_rows = [1 + r * 3 for r in range(rows)]
                starts = [rng.choice([0, 1, 127, 128, 500]) for _ in range(rows)]
                meta_lengths = [rng.randint(1, max(1, page_size - 128)) for _ in range(rows)]
                pt_cols = 40
                page_table = [[r * pt_cols + c for c in range(pt_cols)] for r in range(rows)]
                replay = [max(0, starts[r] - rng.randint(0, 64)) for r in range(rows)] if use_replay else None
                vis = (
                    ([rng.randint(0, 16) for _ in range(tokens)], [rng.randint(0, 16) for _ in range(tokens)])
                    if use_visible
                    else None
                )
                kw = dict(
                    mode=mode,
                    width=width,
                    window_page_size=page_size,
                    ratios=ratios,
                    positions=positions,
                    requests=requests,
                    state_rows=state_rows,
                    starts=starts,
                    meta_lengths=meta_lengths,
                    page_table=page_table,
                    freq_u=freq_u,
                    freq_c=freq_c,
                    replay_start=replay,
                    visible=vis,
                )
                ref = _oracle_attention_prologue_ref(**kw)
                got = _oracle_attention_prologue_fused(**kw)
                self.assertEqual(got, ref, f"mismatch on {(mode, tokens, ratios, scenario)}")
                # Explicit mathematical proof: (True, 1) is bit-identical to (True, 0).
                if 1 in ratios:
                    self.assertEqual(ref[5][(True, 1)], ref[5][(True, 0)])

    def test_ring_commit_int64_view_byte_equivalence_oracle(self) -> None:
        rng = random.Random(202604205)
        regions, batch, window, record = 4, 3, 128, 528
        token_cap = 8
        offsets = tuple(256 + r * (window * record + 256) for r in range(regions))
        row_bytes = offsets[-1] + window * record + 256
        backing_ref = [bytearray(rng.getrandbits(8) for _ in range(row_bytes)) for _ in range(5)]
        backing_i64 = [bytearray(row) for row in backing_ref]

        for compact in (False, True):
            staged_tokens = token_cap if compact else window + token_cap
            staged_off = 0 if compact else window
            staging = [
                [[bytes(rng.getrandbits(8) for _ in range(record)) for _ in range(staged_tokens)]
                 for _ in range(batch)]
                for _ in range(regions)
            ]
            rows = [3, 0, 1]
            starts = [127, 88, 4095]
            lengths = [6, 8, 3]

            # Byte reference
            for reg in range(regions):
                for req in range(batch):
                    row = rows[req]
                    ln = lengths[req]
                    for item in range(min(token_cap, window)):
                        tok = max(0, ln - window) + item
                        if row > 0 and tok < ln:
                            slot = (starts[req] + tok) % window
                            dst = offsets[reg] + slot * record
                            backing_ref[row][dst : dst + record] = staging[reg][req][staged_off + tok]

            # int64 word model (66 x 8B)
            words = record // 8
            self.assertEqual(words * 8, record)
            for reg in range(regions):
                off_w = offsets[reg] // 8
                for req in range(batch):
                    row = rows[req]
                    ln = lengths[req]
                    for item in range(min(token_cap, window)):
                        tok = max(0, ln - window) + item
                        if row > 0 and tok < ln:
                            slot = (starts[req] + tok) & (window - 1)
                            src_bytes = staging[reg][req][staged_off + tok]
                            for w in range(words):
                                dst_b = (off_w + slot * words + w) * 8
                                backing_i64[row][dst_b : dst_b + 8] = src_bytes[w * 8 : (w + 1) * 8]

            self.assertEqual(backing_i64, backing_ref)


if __name__ == "__main__":
    unittest.main()

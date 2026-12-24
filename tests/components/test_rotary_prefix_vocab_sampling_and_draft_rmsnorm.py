# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, bit-exact algorithmic, and AST tests for Wave-7/8/9 recipes optimizations:
rotary.py, causal_prefix.py, vocabulary.py, vocabulary_sampling.py, sparse_mla.py,
selected_attention.py, deepseek41/dspark.py, and deepseek41/dfly2.py.
"""

from __future__ import annotations

import ast
import math
import random
import struct
from pathlib import Path

from tests.components.causal_prefix_oracle import allocate as oracle_allocate

REPO = Path(__file__).resolve().parents[2]
ROTARY_PY = REPO / "hyperflare_recipes/components/rotary.py"
CAUSAL_PREFIX_PY = REPO / "hyperflare_recipes/components/causal_prefix.py"
VOCAB_PY = REPO / "hyperflare_recipes/components/vocabulary.py"
VOCAB_SAMPLING_PY = REPO / "hyperflare_recipes/components/vocabulary_sampling.py"
SPARSE_MLA_PY = REPO / "hyperflare_recipes/components/sparse_mla.py"
SELECTED_ATTN_PY = REPO / "hyperflare_recipes/components/selected_attention.py"
DSPARK_PY = REPO / "hyperflare_recipes/recipes/deepseek41/dspark.py"
DFLY2_PY = REPO / "hyperflare_recipes/recipes/deepseek41/dfly2.py"


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_to_bf16(x: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return float("nan")
    rounding = 0x7FFF + ((bits >> 16) & 1)
    bf_bits = (bits + rounding) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bf_bits & 0xFFFFFFFF))[0]


def _f64_ordered_bits(val: float) -> int:
    bits = struct.unpack("<q", struct.pack("<d", val))[0]
    return bits ^ 0x7FFFFFFFFFFFFFFF if bits < 0 else bits


def _sim_element_snapped_allocate(
    conf_rows: list[list[float]],
    slots: list[int],
    submitted: list[bool],
    source_valid: list[bool],
    limits: list[int],
    budget: int,
    capacity: int,
) -> tuple[list[int], list[bool], int]:
    """Exact pure-Python simulation of the element-snapped early-exit fast path in causal_prefix._allocate."""
    b = len(conf_rows)
    d = len(conf_rows[0])
    # Validate cohort identically to _allocate.
    sub_slots = [slots[i] for i in range(b) if submitted[i]]
    bad = False
    for i in range(b):
        if not submitted[i]:
            continue
        if (
            not source_valid[i]
            or slots[i] < 0
            or slots[i] >= capacity
            or limits[i] < 1
            or limits[i] > d + 1
            or sub_slots.count(slots[i]) != 1
        ):
            bad = True
        for v in conf_rows[i]:
            fv = _f32(v)
            if not (0.0 <= fv <= 1.0):
                bad = True
    count = sum(1 for s in submitted if s)
    if bad or count > budget:
        return [0] * b, [False] * b, 0

    # Check -0.0 presence -> fallback to oracle frontier loop.
    has_neg_zero = any(
        submitted[i] and struct.unpack("<i", struct.pack("<f", v))[0] < 0
        for i in range(b)
        for v in conf_rows[i]
    )
    if has_neg_zero or d > 8:
        lengths, valid = oracle_allocate(
            conf_rows, slots, submitted, source_valid, limits, budget, capacity
        )
        return lengths, valid, 0

    surv_ord = [[0] * d for _ in range(b)]
    elig = [[False] * d for _ in range(b)]
    for i in range(b):
        running = 1.0
        for k in range(d):
            val = float(_f32(conf_rows[i][k])) if submitted[i] else 0.0
            running *= val
            surv_ord[i][k] = _f64_ordered_bits(running)
            elig[i][k] = submitted[i] and (k < limits[i] - 1)

    lengths = [1 if submitted[i] else 0 for i in range(b)]
    extra_budget = max(budget - count, 0)
    elig_vals = [surv_ord[i][k] for i in range(b) for k in range(d) if elig[i][k]]
    if extra_budget >= len(elig_vals):
        lengths = [limits[i] if submitted[i] else 0 for i in range(b)]
        return lengths, list(submitted), 0
    if extra_budget == 0:
        return lengths, list(submitted), 0

    lo = min(elig_vals)
    hi = max(elig_vals)
    iters = 0
    while lo < hi:
        iters += 1
        assert iters <= 62, "exceeded 62 iterations!"
        mid = lo + ((hi - lo + 1) >> 1)
        ge = [v for v in elig_vals if v >= mid]
        cnt = len(ge)
        if cnt == extra_budget:
            lo = mid - 1
            hi = mid - 1
        elif cnt > extra_budget:
            lo = min(ge)
        else:
            hi = max(v for v in elig_vals if v < mid)

    admitted = [
        sum(1 for k in range(d) if elig[i][k] and surv_ord[i][k] > lo)
        for i in range(b)
    ]
    rem = extra_budget - sum(admitted)
    if rem > 0:
        for k in range(d):
            if rem <= 0:
                break
            eq_rows = [i for i in range(b) if elig[i][k] and surv_ord[i][k] == lo]
            if len(eq_rows) <= rem:
                for i in eq_rows:
                    admitted[i] += 1
                rem -= len(eq_rows)
            else:
                eq_slots = [slots[i] for i in eq_rows]
                s_lo, s_hi = min(eq_slots), max(eq_slots)
                s_iters = 0
                while s_lo < s_hi:
                    s_iters += 1
                    assert s_iters <= 32
                    s_mid = s_lo + ((s_hi - s_lo) >> 1)
                    le = [s for s in eq_slots if s <= s_mid]
                    if len(le) == rem:
                        s_lo = s_mid
                        s_hi = s_mid
                    elif len(le) > rem:
                        s_hi = max(le)
                    else:
                        s_lo = min(s for s in eq_slots if s > s_mid)
                for i in eq_rows:
                    if slots[i] <= s_lo:
                        admitted[i] += 1
                rem = 0

    return [lengths[i] + admitted[i] for i in range(b)], list(submitted), iters


def test_causal_prefix_element_snapped_bit_exact_and_fast_convergence():
    rng = random.Random(20261216)
    iter_counts: list[int] = []

    # 1. Realistic distributions (uniform [0.5, 1.0], mixed, sparse, subnormals, power-of-2 skewed)
    for trial in range(400):
        b = rng.choice([1, 2, 8, 16, 32, 64, 128])
        d = rng.choice([1, 2, 4, 5, 7, 8])
        cap = max(b, rng.choice([b, 64, 128, 256]))
        mode = trial % 5
        if mode == 0:
            conf = [[_f32(0.5 + 0.5 * rng.random()) for _ in range(d)] for _ in range(b)]
        elif mode == 1:
            conf = [
                [_f32(rng.choice([0.0, 2.0**-149, 2.0**-126, 0.25, 0.5, 0.75, 1.0, rng.random()])) for _ in range(d)]
                for _ in range(b)
            ]
        elif mode == 2:
            # Heavy equal-value ties
            conf = [[_f32(rng.choice([0.0, 0.5, 1.0])) for _ in range(d)] for _ in range(b)]
        elif mode == 3:
            # Exponentially skewed scales
            conf = [[_f32(2.0 ** -rng.randint(0, 60)) for _ in range(d)] for _ in range(b)]
        else:
            # Including -0.0 fallback trigger
            conf = [[_f32(rng.choice([-0.0, 0.0, 0.5, 1.0])) for _ in range(d)] for _ in range(b)]
        slots = rng.sample(range(cap), b)
        submitted = [True] * b if b == 1 else [rng.random() > 0.15 for _ in range(b)]
        limits = [rng.randint(1, d + 1) for _ in range(b)]
        sub_cnt = sum(submitted)
        max_tok = sum(limits[i] for i in range(b) if submitted[i])
        budget = rng.randint(sub_cnt, max(sub_cnt, max_tok))
        got_len, got_val, iters = _sim_element_snapped_allocate(
            conf, slots, submitted, [True] * b, limits, budget, cap
        )
        exp_len, exp_val = oracle_allocate(conf, slots, submitted, [True] * b, limits, budget, cap)
        assert (got_len, got_val) == (exp_len, exp_val), f"mismatch on trial={trial} mode={mode}"
        if mode == 0 and 0 < budget - sub_cnt < max_tok - sub_cnt:
            iter_counts.append(iters)

    # 2. All-tied equal survival across 256 rows -> 0 bisection iterations!
    got_len, got_val, iters = _sim_element_snapped_allocate(
        [[1.0] * 5 for _ in range(256)],
        list(reversed(range(256))),
        [True] * 256,
        [True] * 256,
        [6] * 256,
        640,
        256,
    )
    exp_len, exp_val = oracle_allocate(
        [[1.0] * 5 for _ in range(256)],
        list(reversed(range(256))),
        [True] * 256,
        [True] * 256,
        [6] * 256,
        640,
        256,
    )
    assert (got_len, got_val) == (exp_len, exp_val)
    assert iters == 0

    # Verify realistic continuous distributions converge well below 62 iterations (typically ~8-12).
    assert iter_counts and (sum(iter_counts) / len(iter_counts)) < 16.0


def test_rotary_2d_coalesced_split_join_matches_stride2_bit_exact():
    rng = random.Random(4919)
    for inverse in (False, True):
        sign = -1 if inverse else 1
        for heads in (1, 4, 6, 8, 32):
            cos = [_f32(math.cos(rng.uniform(-100.0, 100.0))) for _ in range(32)]
            sin = [_f32(math.sin(rng.uniform(-100.0, 100.0))) for _ in range(32)]
            row_vals = [[_f32_to_bf16(rng.gauss(0.0, 2.0)) for _ in range(64)] for _ in range(heads)]

            # Original stride-2 scalar semantics
            ref = []
            for h in range(heads):
                out_h = [0.0] * 64
                for p in range(32):
                    a = row_vals[h][2 * p]
                    b = row_vals[h][2 * p + 1]
                    s = _f32(sin[p] * sign)
                    out_h[2 * p] = _f32_to_bf16(_f32(_f32(a * cos[p]) - _f32(b * s)))
                    out_h[2 * p + 1] = _f32_to_bf16(_f32(_f32(a * s) + _f32(b * cos[p])))
                ref.append(out_h)

            # New coalesced split/join semantics
            sin_eff = [_f32(-s) if sign != 1 else s for s in sin]
            got = []
            for h in range(heads):
                a_vec = [row_vals[h][2 * p] for p in range(32)]
                b_vec = [row_vals[h][2 * p + 1] for p in range(32)]
                out_a = [_f32_to_bf16(_f32(_f32(a_vec[p] * cos[p]) - _f32(b_vec[p] * sin_eff[p]))) for p in range(32)]
                out_b = [_f32_to_bf16(_f32(_f32(a_vec[p] * sin_eff[p]) + _f32(b_vec[p] * cos[p]))) for p in range(32)]
                joined = [v for pair in zip(out_a, out_b, strict=True) for v in pair]
                got.append(joined)

            assert got == ref


def test_vocab_gather_negative_indices_semantics():
    for src_rows in (1, 4, 7):
        src = [[r * 100 + c for c in range(16)] for r in range(src_rows)]
        indices = [((i * 3) % src_rows) - (src_rows if i % 3 == 0 else 0) for i in range(12)]
        ref = [src[idx] for idx in indices]
        got = [src[idx + src_rows if idx < 0 else idx] for idx in indices]
        assert got == ref


def test_source_and_ast_contracts_across_all_eight_files():
    # Zero new env vars across all modified files.
    for path in (
        ROTARY_PY,
        CAUSAL_PREFIX_PY,
        VOCAB_PY,
        VOCAB_SAMPLING_PY,
        SPARSE_MLA_PY,
        SELECTED_ATTN_PY,
        DSPARK_PY,
        DFLY2_PY,
    ):
        txt = path.read_text(encoding="utf-8")
        assert "EMBER_" not in txt, path
        assert "B12X_" not in txt, path
        assert "os.getenv" not in txt, path
        assert "os.environ" not in txt, path
        ast.parse(txt)

    # 1. rotary.py: coalesced split/join, 2D tile, int64 indexing, EVEN_HEADS, num_warps=1/2.
    rot_src = ROTARY_PY.read_text(encoding="utf-8")
    assert "2 * pair" not in rot_src
    assert "tl.split(tl.reshape(" in rot_src
    assert "tl.reshape(tl.join(" in rot_src
    assert "EVEN_HEADS: tl.constexpr" in rot_src
    assert "tl.program_id(0).to(tl.int64)" in rot_src
    assert "for hi in tl.static_range" not in rot_src
    assert "num_warps=1" in rot_src
    assert "num_warps=warps" in rot_src

    # 2. causal_prefix.py: element-snapped while loop, no unconditional range(62).
    cp_src = CAUSAL_PREFIX_PY.read_text(encoding="utf-8")
    assert "for _ in range(62):" not in cp_src
    assert "while lo < hi:" in cp_src
    assert "while s_lo < s_hi:" in cp_src
    assert "if rem > 0:" in cp_src
    # Preserve exact 14-arg _allocate signature for test_causal_prefix_cuda.py:107.
    cp_tree = ast.parse(cp_src)
    alloc_fn = next(n for n in cp_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_allocate")
    assert len(alloc_fn.args.args) == 14

    # 3. vocabulary.py: opaque Triton gather preventing Inductor double-gather & local copy.
    v_src = VOCAB_PY.read_text(encoding="utf-8")
    assert "def _gather_vocab_rows_kernel(" in v_src
    assert "torch.library.wrap_triton(_gather_vocab_rows_kernel)" in v_src
    assert "tl.where(src_row < 0, src_row + SRC_ROWS, src_row)" in v_src
    assert "_gather_vocab_rows_into(projected, row_indices, output)" in v_src
    assert "_gather_vocab_rows_into(projected, row_indices, self.output)" in v_src
    # Overlapping gather=True path still uses safe materialization before write.
    assert "self.output.copy_(gathered[row_indices, :self.output.shape[1]])" in v_src

    # 4. vocabulary_sampling.py: score_block=128 for batched Markov, finish/tile_masses stays 256.
    vs_src = VOCAB_SAMPLING_PY.read_text(encoding="utf-8")
    assert "self.score_block = 128 if self.use_batched_markov else 256" in vs_src
    assert "partials=((summary_rows, 6, score_blocks), torch.float32)" in vs_src
    assert "BLOCK=score_block," in vs_src
    assert "BLOCKS=score_blocks," in vs_src
    assert "BLOCK=256," in vs_src
    assert "blocks = triton.cdiv(local, 256)" in vs_src

    # 5. sparse_mla.py & selected_attention.py: no dead .zero_() in functional __call__.
    smla_src = SPARSE_MLA_PY.read_text(encoding="utf-8")
    assert ".zero_()" not in smla_src
    sel_src = SELECTED_ATTN_PY.read_text(encoding="utf-8")
    sel_call = sel_src.split("def __call__(", maxsplit=1)[1]
    assert ".zero_()" not in sel_call

    # 6. deepseek41/dspark.py & dfly2.py: PreparedRMSNorm / PreparedPairedRMSNorm wired.
    ds_src = DSPARK_PY.read_text(encoding="utf-8")
    assert "from hyperflare_recipes.components.rms_norm import PreparedRMSNorm" in ds_src
    assert "self.final_norm = (" in ds_src
    assert "hidden = self.final_norm(head_input)" in ds_src
    df_src = DFLY2_PY.read_text(encoding="utf-8")
    assert "from hyperflare_recipes.components.rms_norm import PreparedPairedRMSNorm, PreparedRMSNorm" in df_src
    assert "normalize(" not in df_src
    assert "self.mtp_norm = PreparedPairedRMSNorm(" in df_src
    assert "self.final_norm = PreparedRMSNorm(" in df_src
    assert "self.mtp_eh_proj(self.mtp_norm(slot0, last_hidden))" in df_src
    assert "h_backbone = self.final_norm(collapsed)" in df_src

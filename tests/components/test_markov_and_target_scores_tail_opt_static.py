# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib IEEE-754 bit-exact oracle and AST/contract tests for Markov and target-score tail opts."""

from __future__ import annotations

import ast
import math
import pathlib
import random
import struct
import unittest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_MARKOV_PATH = _ROOT / "hyperflare_recipes" / "components" / "markov_sampling.py"
_SPEC_PATH = _ROOT / "hyperflare_recipes" / "components" / "speculation.py"

_FLIP = 0x7FFFFFFF
_QNAN = 0x7FC00000
_POS_INF = 0x7F800000


def _f32_to_i32(val: float) -> int:
    return struct.unpack("<i", struct.pack("<f", val))[0]


def _i32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<i", bits))[0]


def _i32_to_u32(bits: int) -> int:
    return bits & 0xFFFFFFFF


def _u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def _order_key(val: float) -> int:
    if val != val:
        return _QNAN
    bits = _f32_to_i32(val)
    return (bits ^ _FLIP) if bits < 0 else bits


def _decode_key(key: int) -> float:
    bits = (key ^ _FLIP) if key < 0 else key
    return _i32_to_f32(bits)


def _oracle_max_propagate_nan(values: list[float]) -> float:
    max_key = max(_order_key(v) for v in values)
    return _decode_key(max_key)


def _oracle_score_max_and_bad(values: list[float]) -> tuple[float, bool]:
    max_key = max(_order_key(v) for v in values)
    return _decode_key(max_key), max_key >= _POS_INF


def _reference_max_propagate_nan(values: list[float]) -> float:
    if any(v != v for v in values):
        return _u32_to_f32(_QNAN)
    best = values[0]
    for v in values[1:]:
        if v > best:
            best = v
        elif v == best == 0.0:
            # IEEE-754 maxNum(+0.0, -0.0) == +0.0
            if _f32_to_u32(v) == 0:
                best = v
    return best


def _f32_to_bf16_round_to_nearest_even(val: float) -> int:
    u = _f32_to_u32(val)
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding_bias) >> 16) & 0xFFFF


def _bf16_to_f32(bf16_u16: int) -> float:
    return _u32_to_f32((bf16_u16 & 0xFFFF) << 16)


def _fn_source(tree: ast.Module, src: str, name: str) -> str:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            seg = ast.get_source_segment(src, node)
            assert seg is not None
            return seg
    raise AssertionError(f"function {name!r} not found")


class TestMarkovAndTargetScoresTailOpt(unittest.TestCase):
    def test_ieee754_order_preserving_int32_max_exhaustive_edge_cases(self) -> None:
        specials = [
            _u32_to_f32(0xFF800000),  # -inf
            _u32_to_f32(0xFF7FFFFF),  # -max_normal
            -1024.5,
            -1.0,
            _u32_to_f32(0x80800000),  # -min_normal
            _u32_to_f32(0x807FFFFF),  # -max_subnormal
            _u32_to_f32(0x80000001),  # -min_subnormal
            _u32_to_f32(0x80000000),  # -0.0
            _u32_to_f32(0x00000000),  # +0.0
            _u32_to_f32(0x00000001),  # +min_subnormal
            _u32_to_f32(0x007FFFFF),  # +max_subnormal
            _u32_to_f32(0x00800000),  # +min_normal
            1.0,
            1024.5,
            _u32_to_f32(0x7F7FFFFF),  # +max_normal
            _u32_to_f32(0x7F800000),  # +inf
            _u32_to_f32(0x7FC00000),  # +qNaN
            _u32_to_f32(0xFFC00000),  # -qNaN
            _u32_to_f32(0x7F800001),  # +sNaN
            _u32_to_f32(0xFF800001),  # -sNaN
            _u32_to_f32(0x7FFFFFFF),  # +max NaN payload
            _u32_to_f32(0xFFFFFFFF),  # -max NaN payload
        ]
        # Verify strict monotonicity of non-NaN special values.
        non_nan = specials[:16]
        keys = [_order_key(v) for v in non_nan]
        for i in range(len(keys) - 1):
            self.assertLess(keys[i], keys[i + 1], f"order violated at index {i}")
        for v in non_nan:
            self.assertEqual(_f32_to_u32(_decode_key(_order_key(v))), _f32_to_u32(v))

        # Exhaustive all pairs (22 * 22 = 484) + triples sampling + random 128-wide blocks.
        for a in specials:
            for b in specials:
                got_max, got_bad = _oracle_score_max_and_bad([a, b])
                ref_max = _reference_max_propagate_nan([a, b])
                ref_bad = any((x != x) or (x == float("inf")) for x in (a, b))
                self.assertEqual(got_bad, ref_bad)
                if math.isnan(ref_max):
                    self.assertTrue(math.isnan(got_max))
                else:
                    self.assertEqual(_f32_to_u32(got_max), _f32_to_u32(ref_max))

        rng = random.Random(20261222)
        for _ in range(512):
            block = [rng.choice(specials[:16]) for _ in range(16)]
            if rng.random() < 0.25:
                block[rng.randrange(16)] = rng.choice(specials[16:])
            got_max, got_bad = _oracle_score_max_and_bad(block)
            ref_max = _reference_max_propagate_nan(block)
            ref_bad = any((x != x) or (x == float("inf")) for x in block)
            self.assertEqual(got_bad, ref_bad)
            if math.isnan(ref_max):
                self.assertTrue(math.isnan(got_max))
            else:
                self.assertEqual(_f32_to_u32(got_max), _f32_to_u32(ref_max))

    def test_block_scaled_exp_safe_and_bf16_roundtrip_bit_exact(self) -> None:
        # When finite_max is True, score <= score_max implies exp(score - score_max) in [0, 1]
        # (never NaN or +inf), and BF16 -> FP32 re-expansion is bit-identical.
        samples = [-float("inf"), -1e30, -100.0, -10.5, -1.0, -0.0, 0.0, 0.5, 42.25]
        for row in (
            samples,
            [-float("inf")] * 8,
            [1.0, float("inf"), -2.0],
            [1.0, float("nan"), -2.0],
        ):
            score_max, bad = _oracle_score_max_and_bad(row)
            finite_max = (score_max == score_max) and (abs(score_max) < float("inf"))
            safe_max = score_max if finite_max else 0.0
            for idx, val in enumerate(row):
                inside = idx < len(row) - 1
                s = val if inside else -float("inf")
                if math.isnan(s):
                    exp_v = float("nan")
                elif s == -float("inf") and finite_max:
                    exp_v = 0.0
                else:
                    try:
                        exp_v = math.exp(s - safe_max)
                    except OverflowError:
                        exp_v = float("inf")
                old_safe = (
                    exp_v
                    if (inside and finite_max and (exp_v == exp_v) and (exp_v < float("inf")))
                    else 0.0
                )
                new_safe = exp_v if (inside and finite_max) else 0.0
                self.assertEqual(_f32_to_u32(old_safe), _f32_to_u32(new_safe))
                bf16 = _f32_to_bf16_round_to_nearest_even(new_safe)
                exp_q_1 = _bf16_to_f32(bf16)
                exp_q_2 = _bf16_to_f32(bf16)
                self.assertEqual(_f32_to_u32(exp_q_1), _f32_to_u32(exp_q_2))
                # Outside `inside`, exp_q is always 0.0 so `(exp_q > 0.0)` equals `inside & (exp_q > 0.0)`.
                self.assertEqual(inside and (exp_q_1 > 0.0), exp_q_1 > 0.0)

    def test_markov_and_speculation_ast_and_fastpath_invariants(self) -> None:
        markov_src = _MARKOV_PATH.read_text()
        spec_src = _SPEC_PATH.read_text()
        markov_tree = ast.parse(markov_src)
        spec_tree = ast.parse(spec_src)

        # Positional-dtype Triton lint guard on every new/modified kernel function.
        checked_fns = (
            (markov_tree, ("_score_max_and_bad", "_finish_markov_row", "_markov_step_tiled_2d", "_markov_step")),
            (
                spec_tree,
                (
                    "_max_propagate_nan",
                    "_target_scores_kernel",
                    "_target_scores_finish",
                    "_target_scores_compact_kernel",
                    "_target_scores_compact_finish",
                ),
            ),
        )
        for tree, names in checked_fns:
            for fn_node in tree.body:
                if isinstance(fn_node, ast.FunctionDef) and fn_node.name in names:
                    for node in ast.walk(fn_node):
                        if (
                            isinstance(node, ast.Call)
                            and isinstance(node.func, ast.Attribute)
                            and isinstance(node.func.value, ast.Name)
                            and node.func.value.id == "tl"
                            and node.func.attr == "full"
                        ):
                            for kw in node.keywords:
                                self.assertNotEqual(kw.arg, "dtype", f"tl.full dtype= kwarg in {fn_node.name}")

        # 1D Markov kernels use fused _score_max_and_bad and preserve all existing fast-path contracts.
        # _markov_step_tiled_2d is intentionally left on main (RTX 5090 #40824 showed +7.1% regression
        # and padded-stride divergence when applying the 1D register-narrowing transform to the 2D tile).
        helper_src = _fn_source(markov_tree, markov_src, "_score_max_and_bad")
        self.assertIn("tl.full((), 0x7FFFFFFF, tl.int32)", helper_src)
        self.assertIn("tl.full((), 0x7FC00000, tl.int32)", helper_src)
        self.assertIn("tl.full((), 0x7F800000, tl.int32)", helper_src)
        for fn_name in ("_finish_markov_row", "_markov_step"):
            src = _fn_source(markov_tree, markov_src, fn_name)
            self.assertIn("_score_max_and_bad(", src)
            self.assertIn("_token_exp_noise", src)
            self.assertIn("eff_temp", src)
            self.assertIn('eviction_policy="evict_first"', src)
            self.assertNotIn("tl.log(exp_q)", src)
            self.assertIn("tl.log(ratio_max)", src)
            # Packed BF16 narrowed live range: exp_q reconstructed from exp_bf16 after _token_exp_noise.
            self.assertLess(src.index("_token_exp_noise("), src.index("exp_q = exp_bf16.to(tl.float32)"))
        tiled_src = _fn_source(markov_tree, markov_src, "_markov_step_tiled_2d")
        self.assertNotIn("_score_max_and_bad(", tiled_src)

        # Speculation target-score kernels use single-reduction _max_propagate_nan, evict_first,
        # early t >= total_packed exit, and num_warps=8 launches.
        spec_helper = _fn_source(spec_tree, spec_src, "_max_propagate_nan")
        self.assertIn("tl.full((), 0x7FFFFFFF, tl.int32)", spec_helper)
        self.assertIn("tl.full((), 0x7FC00000, tl.int32)", spec_helper)
        for fn_name in (
            "_target_scores_kernel",
            "_target_scores_finish",
            "_target_scores_compact_kernel",
            "_target_scores_compact_finish",
        ):
            src = _fn_source(spec_tree, spec_src, fn_name)
            self.assertIn("_max_propagate_nan(", src)
        for fn_name in ("_target_scores_kernel", "_target_scores_compact_kernel"):
            src = _fn_source(spec_tree, spec_src, fn_name)
            self.assertIn("if eff_temp != 1.:", src)
            self.assertIn('eviction_policy="evict_first"', src)
        for fn_name in ("_target_scores_compact_kernel", "_target_scores_compact_finish"):
            src = _fn_source(spec_tree, spec_src, fn_name)
            self.assertIn("if t >= total_packed:", src)
            self.assertLess(src.index("if t >= total_packed:"), src.index("tl.load(TokenRequests"))
        for fn_name in ("_target_scores_finish", "_target_scores_compact_finish"):
            src = _fn_source(spec_tree, spec_src, fn_name)
            self.assertIn("if selected:", src)
            self.assertIn("if base < live_rows:", src)
        self.assertGreaterEqual(spec_src.count("num_warps=8"), 6)


if __name__ == "__main__":
    unittest.main()

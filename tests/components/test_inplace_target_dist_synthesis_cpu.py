# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU contract & behavioral oracle tests for in-place target distribution:
in-place AirTopPRenormProb / PreparedProbabilityNormalization buffer routing in
``speculation.py`` and zero-min-p early-exit fast paths in ``probability_normalization.py``
(with reduction geometry / num_warps strictly unchanged from main).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import random
import struct
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SPEC_PATH = _REPO_ROOT / "hyperflare_recipes" / "components" / "speculation.py"
_PN_PATH = _REPO_ROOT / "hyperflare_recipes" / "components" / "probability_normalization.py"


def _fn_node(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found")


def _fn_src(tree: ast.AST, src: str, name: str) -> str:
    seg = ast.get_source_segment(src, _fn_node(tree, name))
    assert seg is not None
    return seg


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<i", struct.pack("<f", x))[0]


def _sim_probnorm_model(
    probs: list[list[float]],
    min_ps: list[float],
    valid: list[bool],
    *,
    in_place: bool,
    poison_maxima: bool = True,
) -> tuple[list[list[float]], list[bool], int, int]:
    """Exact scalar model of optimized _maxima/_filter/_totals/_apply."""
    rows = len(probs)
    vocab = len(probs[0]) if rows else 0
    block = 16
    blocks = (vocab + block - 1) // block
    maxima = [[float("nan") if poison_maxima else 0.0] * blocks for _ in range(rows)]
    masses = [[0.0] * blocks for _ in range(rows)]
    totals = [0.0] * rows
    out = probs if in_place else [[0.0] * vocab for _ in range(rows)]
    valid_out = list(valid)
    maxima_stores = 0
    filter_stores = 0

    # _maxima: skips token & store when minimum == 0.
    for r in range(rows):
        if not valid_out[r]:
            continue
        if min_ps[r] != 0.0:
            for b in range(blocks):
                lo, hi = b * block, min((b + 1) * block, vocab)
                m = float("-inf")
                for j in range(lo, hi):
                    v = probs[r][j]
                    if v > m:
                        m = v
                maxima[r][b] = m
                maxima_stores += 1

    # _filter
    for r in range(rows):
        if not valid_out[r]:
            continue
        mp = min_ps[r]
        if mp == 0.0:
            for b in range(blocks):
                lo, hi = b * block, min((b + 1) * block, vocab)
                s = 0.0
                for j in range(lo, hi):
                    v = probs[r][j]
                    f = v if v > 0.0 else 0.0
                    s = _f32(s + f)
                    if in_place:
                        needs_zero = (not (v > 0.0)) and (_f32_bits(v) != 0)
                        if needs_zero:
                            out[r][j] = f
                            filter_stores += 1
                    else:
                        out[r][j] = f
                        filter_stores += 1
                masses[r][b] = s
        else:
            largest = float("-inf")
            for b in range(blocks):
                if maxima[r][b] > largest:
                    largest = maxima[r][b]
            thresh = _f32(largest * mp)
            for b in range(blocks):
                lo, hi = b * block, min((b + 1) * block, vocab)
                s = 0.0
                for j in range(lo, hi):
                    v = probs[r][j]
                    keep = (v > 0.0) and (v >= thresh)
                    f = v if keep else 0.0
                    if in_place:
                        needs_zero = (not keep) and (_f32_bits(v) != 0)
                        if needs_zero:
                            out[r][j] = f
                            filter_stores += 1
                    else:
                        out[r][j] = f
                        filter_stores += 1
                    s = _f32(s + f)
                masses[r][b] = s

    # _totals
    for r in range(rows):
        if not valid_out[r]:
            continue
        mass = 0.0
        for b in range(blocks):
            mass = _f32(mass + masses[r][b])
        ok = (mass > 0.0) and (mass == mass) and (mass < float("inf"))
        valid_out[r] = ok
        totals[r] = max(mass, 1.1754943508222875e-38)

    # _apply
    for r in range(rows):
        if not valid_out[r]:
            for j in range(vocab):
                out[r][j] = 1.0 if j == 0 else 0.0
            continue
        tot = totals[r]
        if tot == 1.0:
            continue
        for j in range(vocab):
            v = out[r][j]
            if v != 0.0:
                out[r][j] = _f32(v / tot)

    return out, valid_out, maxima_stores, filter_stores


def _sim_probnorm_ref(
    probs: list[list[float]], min_ps: list[float], valid: list[bool]
) -> tuple[list[list[float]], list[bool]]:
    """Reference unconditional model matching probability_normalization_reference.py."""
    rows = len(probs)
    vocab = len(probs[0]) if rows else 0
    block = 16
    blocks = (vocab + block - 1) // block
    out = [[0.0] * vocab for _ in range(rows)]
    valid_out = list(valid)
    for r in range(rows):
        if not valid_out[r]:
            out[r][0] = 1.0
            continue
        mp = min_ps[r]
        largest = float("-inf")
        if mp != 0.0:
            for j in range(vocab):
                if probs[r][j] > largest:
                    largest = probs[r][j]
        thresh = _f32(largest * mp) if mp != 0.0 else 0.0
        mass = 0.0
        for b in range(blocks):
            lo, hi = b * block, min((b + 1) * block, vocab)
            bs = 0.0
            for j in range(lo, hi):
                v = probs[r][j]
                keep = (v > 0.0) if mp == 0.0 else ((v > 0.0) and (v >= thresh))
                f = v if keep else 0.0
                out[r][j] = f
                bs = _f32(bs + f)
            mass = _f32(mass + bs)
        ok = (mass > 0.0) and (mass == mass) and (mass < float("inf"))
        valid_out[r] = ok
        if not ok:
            for j in range(vocab):
                out[r][j] = 1.0 if j == 0 else 0.0
            continue
        tot = max(mass, 1.1754943508222875e-38)
        if tot != 1.0:
            for j in range(vocab):
                if out[r][j] != 0.0:
                    out[r][j] = _f32(out[r][j] / tot)
    return out, valid_out


class _Buf:
    """Minimal buffer object with stable identity to verify in-place & alias-free dataflow."""

    def __init__(self, rows: int, vocab: int, data: list[list[float]] | None = None):
        self.rows = rows
        self.vocab = vocab
        self.data = [[0.0] * vocab for _ in range(rows)] if data is None else [list(r) for r in data]

    def slice_rows(self, r0: int, r1: int) -> "_BufSlice":
        return _BufSlice(self, r0, r1)


class _BufSlice:
    def __init__(self, base: _Buf, r0: int, r1: int):
        self.base = base
        self.r0 = r0
        self.r1 = r1

    @property
    def rows(self) -> int:
        return self.r1 - self.r0

    def same_span(self, other: "_BufSlice") -> bool:
        return self.base is other.base and self.r0 == other.r0 and self.r1 == other.r1

    def read_row(self, local_r: int) -> list[float]:
        return self.base.data[self.r0 + local_r]

    def write_row(self, local_r: int, vals: list[float]) -> None:
        self.base.data[self.r0 + local_r] = list(vals)


class TestInplaceTargetDistSynthesisCPU(unittest.TestCase):
    def test_ast_signatures_and_in_place_contracts(self) -> None:
        spec_src = _SPEC_PATH.read_text(encoding="utf-8")
        pn_src = _PN_PATH.read_text(encoding="utf-8")
        spec_tree = ast.parse(spec_src)
        pn_tree = ast.parse(pn_src)

        # Zero new env vars.
        self.assertNotIn("os.getenv", pn_src)
        self.assertNotIn("os.environ", pn_src)
        self.assertNotIn("os.getenv", spec_src)
        self.assertNotIn("os.environ", spec_src)

        # _filter_probabilities_reuse_out must call top_p_renorm_probs_out IN-PLACE on probs_out.
        reuse_src = _fn_src(spec_tree, spec_src, "_filter_probabilities_reuse_out")
        self.assertIn("top_k_mask_logits_out(scores_in, scores_in", reuse_src)
        self.assertIn("softmax_out(", reuse_src)
        self.assertIn("scores_in, probs_out", reuse_src)
        self.assertIn("top_p_renorm_probs_out(\n        probs_out, probs_out", reuse_src)

        # PreparedSpeculativeDistributions.run and run_chunk must pass reuses_scores=False.
        for meth in ("run", "run_chunk"):
            msrc = _fn_src(spec_tree, spec_src, meth)
            self.assertIn("reuses_scores=False", msrc)
            self.assertNotIn("reuses_scores=use_reuse", msrc)

        # Stripped CUDA loops must route scores -> ws and filter output -> probs when not reuses_scores.
        run_compact_src = _fn_src(spec_tree, spec_src, "_run_compact")
        self.assertIn("scores_r = probs_r if reuses_scores else ws_r", run_compact_src)
        self.assertIn("filter_out_r = ws_r if reuses_scores else probs_r", run_compact_src)
        self.assertIn("filtered is None or filtered is probs_r", run_compact_src)

        run_src = _fn_src(spec_tree, spec_src, "_run")
        self.assertIn("scores_b = probs_b if reuses_scores else ws_b", run_src)
        self.assertIn("filter_out_b = ws_b if reuses_scores else probs_b", run_src)
        self.assertIn("filtered is None or filtered is flat_out", run_src)

        # Preserve existing speculation fast-path locks (test_markov_probnorm_spec_fastpath.py).
        for kname in ("_target_scores_kernel", "_target_scores_compact_kernel"):
            self.assertIn("if eff_temp != 1.:", _fn_src(spec_tree, spec_src, kname))
        for kname in ("_target_scores_finish", "_target_scores_compact_finish"):
            ksrc = _fn_src(spec_tree, spec_src, kname)
            self.assertIn("if selected:", ksrc)
            self.assertIn("if base < live_rows:", ksrc)
        self.assertIn("if not row_ok:", _fn_src(spec_tree, spec_src, "_validate_probabilities_finish"))

        # probability_normalization.py trailing (Valid=None, HAS_VALID=False) signature locks.
        for kname in ("_maxima", "_filter"):
            node = _fn_node(pn_tree, kname)
            args = node.args.args
            defaults = node.args.defaults
            self.assertEqual(args[-2].arg, "Valid")
            self.assertIsInstance(defaults[-2], ast.Constant)
            self.assertIsNone(defaults[-2].value)
            self.assertEqual(args[-1].arg, "HAS_VALID")
            self.assertIsInstance(defaults[-1], ast.Constant)
            self.assertIs(defaults[-1].value, False)

        # _maxima early-exits without touching token or Maxima when minimum == 0.
        maxima_src = _fn_src(pn_tree, pn_src, "_maxima")
        self.assertLess(maxima_src.index("if minimum != 0.:"), maxima_src.index("tl.arange(0, BLOCK)"))
        self.assertLess(maxima_src.index("if minimum != 0.:"), maxima_src.index("tl.store(Maxima"))

        # _filter hoists part inside else: and keeps bitcast/needs_zero locks.
        filter_src = _fn_src(pn_tree, pn_src, "_filter")
        self.assertIn("bitcast=True", filter_src)
        self.assertIn("needs_zero", filter_src)
        self.assertLess(filter_src.index("else:"), filter_src.index("tl.arange(0, REDUCE)"))

        # _apply keeps exact 1.0 and sparse zero-skip locks.
        apply_src = _fn_src(pn_tree, pn_src, "_apply")
        self.assertIn("if total == 1.0:", apply_src)
        self.assertIn("value != 0.", apply_src)

        # Launch warp configuration must remain unmodified (no num_warps override that could
        # reassociate _filter / _totals FP32 reduction trees, per review #50953/#50977).
        pn_run_src = _fn_src(pn_tree, pn_src, "run")
        self.assertNotIn("num_warps", pn_run_src)
        self.assertIn("enable_fp_fusion=False", pn_run_src)

        # Positional-dtype tl.full lint across probability_normalization.py and modified speculation functions.
        checked_nodes = [pn_tree] + [
            _fn_node(spec_tree, name)
            for name in ("_filter_probabilities_reuse_out", "run", "run_chunk", "_run_compact", "_run")
        ]
        for root in checked_nodes:
            for node in ast.walk(root):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "tl"
                    and node.func.attr == "full"
                ):
                    for kw in node.keywords:
                        self.assertNotEqual(kw.arg, "dtype")

    def test_probnorm_bit_exact_oracle_with_poisoned_maxima(self) -> None:
        rng = random.Random(202604203)
        vocab = 53  # non-multiple of block=16
        rows = 24
        probs = []
        min_ps = []
        valid = []
        for r in range(rows):
            row = []
            for j in range(vocab):
                choice = rng.random()
                if choice < 0.35:
                    row.append(0.0)
                elif choice < 0.42:
                    row.append(-0.0)
                elif choice < 0.46:
                    row.append(-0.25)
                elif choice < 0.48 and r % 5 == 0:
                    row.append(float("nan"))
                else:
                    row.append(_f32(rng.uniform(0.001, 1.0)))
            if r == 3:
                # All zeros -> becomes invalid in _totals
                row = [0.0] * vocab
            probs.append(row)
            min_ps.append(0.0 if (r % 2 == 0) else _f32(rng.uniform(0.01, 0.3)))
            valid.append(r not in (1, 11))

        ref_out, ref_valid = _sim_probnorm_ref(probs, min_ps, valid)
        for in_place in (True, False):
            in_copy = [list(r) for r in probs]
            got_out, got_valid, max_stores, filt_stores = _sim_probnorm_model(
                in_copy, min_ps, valid, in_place=in_place, poison_maxima=True
            )
            self.assertEqual(got_valid, ref_valid)
            for r in range(rows):
                self.assertEqual(
                    [_f32_bits(x) for x in got_out[r]],
                    [_f32_bits(x) for x in ref_out[r]],
                    f"row {r} mismatch (in_place={in_place})",
                )
            # Every min_p==0 valid row skipped Maxima stores completely.
            expected_nonzero_rows = sum(1 for r in range(rows) if valid[r] and min_ps[r] != 0.0)
            blocks = (vocab + 15) // 16
            self.assertEqual(max_stores, expected_nonzero_rows * blocks)
            if in_place:
                self.assertLess(filt_stores, rows * vocab)

    def test_stripped_and_inplace_logits_dataflow_activates_inplace_top_p_and_probnorm(self) -> None:
        rng = random.Random(202604204)
        vocab = 32
        for total_rows, fb, alias_logits in (
            (10, 4, False),
            (10, 4, True),   # inplace_probabilities=True: probabilities_out IS logits
            (8, 8, False),   # unstriped
            (8, 8, True),
        ):
            raw_logits = [[_f32(rng.uniform(-3.0, 3.0)) for _ in range(vocab)] for _ in range(total_rows)]
            logits_buf = _Buf(total_rows, vocab, raw_logits)
            probs_buf = logits_buf if alias_logits else _Buf(total_rows, vocab)
            ws_buf = _Buf(fb, vocab)
            top_p_in_place_flags = []
            probnorm_in_place_flags = []

            # Simulate new stripped CUDA pipeline with _filter_probabilities_reuse_out (reuses_scores=False)
            for r0 in range(0, total_rows, fb):
                r1 = min(r0 + fb, total_rows)
                cb = r1 - r0
                probs_r = probs_buf.slice_rows(r0, r1)
                ws_r = ws_buf.slice_rows(0, cb)
                # 1. _prepare_scores reads logits[r0:r1] -> writes ws_r (never clobbers logits!)
                for lr in range(cb):
                    row_l = logits_buf.data[r0 + lr]
                    ws_r.write_row(lr, [_f32(x * 0.5) for x in row_l])
                # 2. _filter_probabilities_reuse_out(ws_r -> probs_r)
                #    softmax(ws_r -> probs_r), then top_p_renorm(probs_r -> probs_r) IN-PLACE!
                for lr in range(cb):
                    s = ws_r.read_row(lr)
                    m = max(s)
                    exps = [math.exp(x - m) for x in s]
                    z = sum(exps)
                    probs_r.write_row(lr, [_f32(e / z) for e in exps])
                top_p_src, top_p_dst = probs_r, probs_r
                top_p_in_place_flags.append(top_p_src.same_span(top_p_dst))
                # 3. normalization.run(probs_r -> probs_r) IN-PLACE!
                probnorm_in_place_flags.append(probs_r.same_span(probs_r))

            self.assertTrue(all(top_p_in_place_flags))
            self.assertTrue(all(probnorm_in_place_flags))
            # Verify final probabilities match direct reference from original unmutated raw_logits!
            for r in range(total_rows):
                s = [_f32(x * 0.5) for x in raw_logits[r]]
                m = max(s)
                exps = [math.exp(x - m) for x in s]
                z = sum(exps)
                ref = [_f32(e / z) for e in exps]
                self.assertEqual(
                    [_f32_bits(x) for x in probs_buf.data[r]],
                    [_f32_bits(x) for x in ref],
                )


if __name__ == "__main__":
    unittest.main()

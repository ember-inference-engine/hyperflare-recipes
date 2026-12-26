# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs and static contracts for speculative validation valid-row skip.

``_validate_probabilities_blocks`` now receives the pre-existing row-validity
tensor and returns immediately when ``Valid[row] == 0``.  ``_validate_probabilities_finish``
already returns before reading any block output for an invalid row, so the
shortcut is bit-identical and removes full-vocabulary block loads for dead,
padded, generation-mismatched, or previously-invalidated rows.
"""

from __future__ import annotations

import ast
import math
import random
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = REPO_ROOT / "hyperflare_recipes/components/speculation.py"


def _method(tree: ast.Module, name: str, *, owner: str | None = None) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            if owner is None:
                return node
            for parent in ast.walk(tree):
                if isinstance(parent, ast.ClassDef) and parent.name == owner and node in parent.body:
                    return node
    raise AssertionError(f"missing function {owner}.{name}" if owner else f"missing function {name}")


def _validate_block_calls(tree: ast.Module) -> list[ast.Call]:
    calls: list[ast.Call] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Subscript):
            continue
        wrapped = node.func.value
        if not (
            isinstance(wrapped, ast.Call)
            and isinstance(wrapped.func, ast.Attribute)
            and wrapped.func.attr == "wrap_triton"
            and wrapped.args
            and isinstance(wrapped.args[0], ast.Name)
            and wrapped.args[0].id == "_validate_probabilities_blocks"
        ):
            continue
        calls.append(node)
    return calls


def _finish_skips_before_block_loads(fn: ast.FunctionDef) -> bool:
    source = ast.unparse(fn)
    early = source.find("if not row_ok:")
    if early < 0:
        return False
    return source.find("if not row_ok:") < source.find(
        "bvalid = tl.load(BlockValid"
    ) or "tl.load(BlockValid" in source[early:].split("if not row_ok:", 1)[1]


def _finish_reference(block_valid, block_mass, valid, columns, blocks):
    """Pure-Python exact shape of ``_validate_probabilities_finish``."""
    out = list(valid)
    for row in range(len(valid)):
        row_ok = bool(valid[row])
        if not row_ok:
            continue
        for col in range(columns):
            base = (row * columns + col) * blocks
            entries_ok = min(block_valid[base + p] for p in range(blocks)) != 0
            mass = math.fsum(block_mass[base + p] for p in range(blocks))
            mass_ok = (
                mass == mass
                and math.isfinite(mass)
                and abs(mass - 1.0) <= 1e-4
            )
            row_ok = row_ok and entries_ok and mass_ok
        out[row] = row_ok
    return out


def _blocks_reference(probs, valid, rows, columns, blocks, block_size, *, skip_invalid):
    """Reference of the validated block scan, with optional Valid[row] early-out.

    Returns ``(block_valid, block_mass, token_blocks_loaded)``.  ``probs`` is
    indexed as ``[row][col][token]`` and may contain NaN/Inf/negative entries
    for rows whose ``valid`` flag is already false.
    """
    block_valid = [0] * (rows * columns * blocks)
    block_mass = [0.0] * (rows * columns * blocks)
    loads = 0
    for row in range(rows):
        row_live = bool(valid[row])
        if skip_invalid and not row_live:
            for col in range(columns):
                for block in range(blocks):
                    pid = row * columns + col
                    base = pid * blocks + block
                    block_valid[base] = 1
                    block_mass[base] = 1.0 if block == 0 else 0.0
            continue
        for col in range(columns):
            for block in range(blocks):
                pid = row * columns + col
                base_idx = pid * blocks + block
                start = block * block_size
                end = min(start + block_size, len(probs[row][col]))
                vals = probs[row][col][start:end]
                loads += len(vals)
                entries_ok = all(
                    (v == v) and (v < float("inf")) and (v >= 0.0) for v in vals
                )
                mass = math.fsum(v for v in vals if v == v and abs(v) != float("inf"))
                block_valid[base_idx] = 1 if entries_ok else 0
                block_mass[base_idx] = mass
    return block_valid, block_mass, loads


class SpeculationValidationValidRowSkipStaticTest(unittest.TestCase):
    def test_kernel_signature_and_valid_guard_precede_token_loads(self) -> None:
        tree = ast.parse(SPEC_PATH.read_text())
        fn = _method(tree, "_validate_probabilities_blocks")
        args = [a.arg for a in fn.args.args]
        self.assertIn("Valid", args)
        self.assertEqual(args.index("Valid"), 5)
        source = ast.unparse(fn)
        guard = source.find("tl.load(Valid + row) == 0")
        self.assertGreater(guard, 0)
        # Guard must run before any per-token probability/scale load.
        for marker in ("tl.load(Probs", "tl.load(BlockScales", "tl.load(Limits"):
            pos = source.find(marker)
            if pos >= 0:
                self.assertLess(guard, pos, marker)
        # Invalid rows write the same neutral block defaults as the LIMIT branch.
        guard_src = source.split("tl.load(Valid + row) == 0", 1)[1].split("if LIMITED:", 1)[0]
        self.assertNotIn("tl.load(Probs", guard_src)
        self.assertNotIn("tl.load(BlockScales", guard_src)
        self.assertIn("tl.store(BlockValid + pid0 * BLOCKS + block, 1)", guard_src)
        self.assertIn("tl.full((), 1.0, tl.float32) if block == 0 else", guard_src)
        self.assertIn("return", guard_src)
        self.assertIn("evict_first", source)

    def test_both_dense_call_sites_pass_row_valid_tensor(self) -> None:
        tree = ast.parse(SPEC_PATH.read_text())
        calls = _validate_block_calls(tree)
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertGreaterEqual(len(call.args), 6)
            self.assertIsInstance(call.args[5], ast.Name)
            self.assertEqual(call.args[5].id, "valid")
        for name in ("run", "run_chunk"):
            fn = _method(tree, name, owner="PreparedStochasticVerification")
            src = ast.unparse(fn)
            self.assertIn("valid = valid.clone()", src, name)
            self.assertLess(src.index("valid = valid.clone()"), src.index("_validate_probabilities_blocks"), name)
            # Finish remains in the same operand loop immediately after blocks.
            self.assertIn("_validate_probabilities_finish", src, name)

    def test_finish_returns_before_any_block_load(self) -> None:
        tree = ast.parse(SPEC_PATH.read_text())
        fn = _method(tree, "_validate_probabilities_finish")
        source = ast.unparse(fn)
        early = source.index("if not row_ok:")
        self.assertIn("return", source[early:].split("for col in", 1)[0])
        self.assertLess(early, source.index("bvalid = tl.load(BlockValid"))
        self.assertLess(early, source.index("bmass = tl.load(BlockMass"))

    def test_skip_matches_baseline_for_random_validity_and_poisoned_dead_rows(self) -> None:
        rng = random.Random(20261224)
        for trial in range(40):
            rows = rng.randint(1, 7)
            columns = rng.randint(1, 4)
            blocks = rng.randint(2, 5)
            block_size = 8
            size = block_size * blocks
            valid = [rng.random() < 0.65 for _ in range(rows)]
            if trial % 4 == 0:
                valid = [False] * rows
            probs = []
            for row in range(rows):
                row_cols = []
                for _col in range(columns):
                    if rng.random() < 0.3:
                        # Deliberately invalid garbage on dead rows / occasionally live rows.
                        vals = [rng.choice([float("nan"), float("inf"), -1.0, 2.0])] * size
                    else:
                        vals = [1.0 / size] * size
                        scale = 1.0 + 0.2 * (rng.random() - 0.5)
                        vals = [v * scale for v in vals]
                    row_cols.append(vals)
                probs.append(row_cols)
            base_bv, base_bm, base_loads = _blocks_reference(
                probs, valid, rows, columns, blocks, block_size, skip_invalid=False
            )
            skip_bv, skip_bm, skip_loads = _blocks_reference(
                probs, valid, rows, columns, blocks, block_size, skip_invalid=True
            )
            base_out = _finish_reference(base_bv, base_bm, valid, columns, blocks)
            skip_out = _finish_reference(skip_bv, skip_bm, valid, columns, blocks)
            self.assertEqual(base_out, skip_out)
            dead = valid.count(False)
            self.assertEqual(base_loads - skip_loads, dead * columns * size)
            # Block output for live rows is byte-identical; dead rows are never consumed.
            for row in range(rows):
                if valid[row]:
                    start = row * columns * blocks
                    end = (row + 1) * columns * blocks
                    self.assertEqual(base_bv[start:end], skip_bv[start:end])
                    self.assertEqual(base_bm[start:end], skip_bm[start:end])

    def test_sequential_operand_finish_invalidation_is_short_circuited_losslessly(self) -> None:
        # First operand invalidates row 1 via bad mass; second operand blocks must be
        # skipped for row 1 while final row validity matches the baseline path.
        rows, columns, blocks, size = 4, 2, 2, 8
        valid = [True, True, False, True]
        first = [[[float("nan")] * size for _ in range(columns)] for _ in range(rows)]
        for row in (0, 1, 3):
            first[row] = [[1.0 / size] * size for _ in range(columns)]
        first[1][1][0] = 3.0  # mass invalid -> finish clears row 1
        second = [[[1.0 / size] * size for _ in range(columns)] for _ in range(rows)]
        bv1, bm1, _ = _blocks_reference(first, valid, rows, columns, blocks, size, skip_invalid=False)
        mid_base = _finish_reference(bv1, bm1, valid, columns, blocks)
        self.assertEqual(mid_base, [True, False, False, True])
        bv2, bm2, loads2 = _blocks_reference(
            second, mid_base, rows, columns, blocks, size, skip_invalid=True
        )
        out_skip = _finish_reference(bv2, bm2, mid_base, columns, blocks)
        self.assertEqual(out_skip, [True, False, False, True])
        # Rows 1 and 2 (invalid) load no second-operand prob tokens.
        self.assertEqual(loads2, 2 * columns * size)

    def test_guard_is_pure_and_adds_no_env_or_buffer_changes(self) -> None:
        tree = ast.parse(SPEC_PATH.read_text())
        fn = _method(tree, "_validate_probabilities_blocks")
        src = ast.unparse(fn)
        self.assertNotIn("os.environ", src)
        self.assertNotIn("getenv", src)
        self.assertNotIn("dtype=torch", src)
        self.assertNotIn("torch.empty", src)
        self.assertNotIn("torch.zeros", src)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contracts for the single-rank fused packed-round validation fast path."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKED_SPEC = REPO / "hyperflare_recipes/components/packed_speculation.py"


def _old_single_rank(admitted: list[bool], submitted: list[bool], qlen: list[int]):
    """Reference of the previous WORLD=1 fused implementation."""

    validation = [1.0 if value else 0.0 for value in admitted]
    # PreparedAllReduce(single) copies the rank's own validation buffer.
    agreement = list(validation)
    bad = [sub and (agr != 1.0) for sub, agr in zip(submitted, agreement)]
    all_ok = not any(bad)
    new_admitted = [adm and all_ok for adm in admitted]
    new_qlen = [length if keep else 0 for length, keep in zip(qlen, new_admitted)]
    return new_admitted, new_qlen


def _new_single_rank(admitted: list[bool], submitted: list[bool], qlen: list[int]):
    """Reference of ``_apply_single_rank_validation_kernel``."""

    bad = [sub and not adm for adm, sub in zip(admitted, submitted)]
    all_ok = not any(bad)
    new_admitted = [adm and all_ok for adm in admitted]
    new_qlen = [length if keep else 0 for length, keep in zip(qlen, new_admitted)]
    return new_admitted, new_qlen


def _call_names(node: ast.AST) -> list[str]:
    names: list[str] = []
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        func = sub.func
        if isinstance(func, ast.Name):
            names.append(func.id)
        elif isinstance(func, ast.Attribute):
            names.append(func.attr)
    return names


class SingleRankPackedValidationContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = PACKED_SPEC.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.text, filename=str(PACKED_SPEC))
        cls.functions = {
            node.name: node for node in cls.tree.body if isinstance(node, ast.FunctionDef)
        }

    def test_old_and_new_boolean_qlen_semantics_are_identical(self) -> None:
        for mask in range(16):
            admitted = [bool(mask & (1 << i)) for i in range(4)]
            for sub_mask in range(16):
                submitted = [bool(sub_mask & (1 << i)) for i in range(4)]
                qlen = [8, 8, 8, 8]
                self.assertEqual(
                    _old_single_rank(admitted, submitted, qlen),
                    _new_single_rank(admitted, submitted, qlen),
                    (admitted, submitted),
                )
        # A single submitted non-admitted lane rejects the whole round, zeroing
        # both the admitted mask and every query length.
        self.assertEqual(_new_single_rank([True, True], [True, True], [8, 8]), ([True, True], [8, 8]))
        self.assertEqual(_new_single_rank([True, True], [True, False], [8, 8]), ([True, True], [8, 8]))
        self.assertEqual(_new_single_rank([True, False], [True, True], [8, 8]), ([False, False], [0, 0]))
        self.assertEqual(_new_single_rank([False, False], [False, False], [0, 0]), ([False, False], [0, 0]))

    def test_new_kernel_is_pdl_safe_and_trailing_use_pdl_default(self) -> None:
        node = self.functions["_apply_single_rank_validation_kernel"]
        decorators = " ".join(ast.unparse(dec) for dec in node.decorator_list)
        self.assertIn("triton.jit", decorators)
        self.assertEqual(node.args.args[-1].arg, "USE_PDL")
        self.assertIsInstance(node.args.defaults[-1], ast.Constant)
        self.assertIs(node.args.defaults[-1].value, False)
        source = ast.get_source_segment(self.text, node)
        assert source is not None
        wait = source.index("tl.extra.cuda.gdc_wait()")
        first_load = source.index("tl.load(")
        launch = source.index("tl.extra.cuda.gdc_launch_dependents()")
        last_store = source.rindex("tl.store(")
        self.assertLess(wait, first_load)
        self.assertGreater(launch, last_store)
        self.assertEqual(source.count("tl.extra.cuda.gdc_wait()"), 1)
        self.assertEqual(source.count("tl.extra.cuda.gdc_launch_dependents()"), 1)

    def test_call_site_guards_single_rank_and_preserves_multi_rank_fallback(self) -> None:
        cls = next(
            item for item in self.tree.body
            if isinstance(item, ast.ClassDef) and item.name == "PreparedPackedSpeculativeRound"
        )
        call = next(
            item for item in cls.body
            if isinstance(item, ast.FunctionDef) and item.name == "__call__"
        )
        source = ast.get_source_segment(self.text, call)
        assert source is not None
        # The fast path must require fused prologue, world == 1 and contiguous masks.
        guard = source[source.index("single_rank_validation = bool("):source.index("if single_rank_validation:")]
        for token in (
            "can_fuse_prologue",
            "self.world == 1",
            'getattr(self.validation, "single", False)',
            "admitted.is_contiguous()",
            "submitted.is_contiguous()",
            "q_lengths.is_contiguous()",
        ):
            self.assertIn(token, guard)
        # Fast path calls the new kernel and skips validation buffer/allreduce.
        fast = source[source.index("if single_rank_validation:"):source.index("        else:\n            if can_fuse_prologue")]
        fast_tree = ast.parse(fast.strip() + "\n", mode="exec")
        fast_calls = _call_names(fast_tree)
        self.assertIn("wrap_triton", fast_calls)
        fast_names = {
            sub.id
            for sub in ast.walk(fast_tree)
            if isinstance(sub, ast.Name)
        }
        self.assertIn("_apply_single_rank_validation_kernel", fast_names)
        self.assertNotIn("_build_validation_buf_kernel", fast_names)
        self.assertNotIn("_apply_validation_agreement_kernel", fast_names)
        self.assertNotIn("validation", fast_names)
        self.assertNotIn("self.validation", fast)
        # Multi-rank/non-fused fallback keeps all existing stages.
        self.assertGreaterEqual(source.count("_build_validation_buf_kernel"), 1)
        self.assertGreaterEqual(source.count("_apply_validation_agreement_kernel"), 1)
        self.assertIn("agreement = self.validation(validation)", source)
        self.assertIn("WORLD=self.world", source)


if __name__ == "__main__":
    unittest.main()

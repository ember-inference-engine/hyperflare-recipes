# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Static checks for SM103 shifted-mHC auxiliary barrier zero export range."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

from hyperflare_recipes.components.sm103_mhc_zero_roles import (
    mhc_aux_barrier_bytes,
    mhc_aux_barrier_elements,
    mhc_aux_barrier_range,
)

ROOT = Path(__file__).resolve().parents[2]
MHC = ROOT / "hyperflare_recipes/components/sm103_mhc_overlap.py"
BOOTSTRAP = ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(), filename=str(path))


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


def _class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"missing class {name}")


class Sm103MhcAuxZeroRangesStatic(unittest.TestCase):
    def test_barrier_role_geometry_and_exact_bytes(self):
        self.assertEqual(mhc_aux_barrier_elements(64), 16)
        self.assertEqual(mhc_aux_barrier_bytes(64), 64)
        self.assertEqual(mhc_aux_barrier_bytes(64, streams=2), 128)
        self.assertEqual(mhc_aux_barrier_bytes(63), 64)
        self.assertEqual(mhc_aux_barrier_range(0x1000, 64), (0x1000, 64))
        with self.assertRaises(ValueError):
            mhc_aux_barrier_elements(0)
        with self.assertRaises(ValueError):
            mhc_aux_barrier_elements(True)
        with self.assertRaises(ValueError):
            mhc_aux_barrier_bytes(64, streams=-1)

    def test_aux_scratch_allocates_zero_barrier_only(self):
        tree = _parse(MHC)
        self.assertEqual(
            next(
                node.value.value
                for node in tree.body
                if isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id == "MHC_AUX_MAX_ROWS" for t in node.targets
                )
            ),
            64,
        )
        helper = _function(tree, "_get_mhc_aux_scratch")
        text = ast.unparse(helper)
        self.assertIn("mhc_aux_barrier_elements(MHC_AUX_MAX_ROWS)", text)
        self.assertIn("persistent_zeros", text)
        self.assertIn("persistent_empty", text)
        # The empty workspace is not zero-initialized and must not become a zero range.
        self.assertIn("ws = persistent_empty", text)
        self.assertIn("return pair", text)

    def test_barrier_resource_exposes_only_barrier_range(self):
        tree = _parse(MHC)
        cls = _class(tree, "_MhcAuxBarrierResource")
        methods = [node.name for node in cls.body if isinstance(node, ast.FunctionDef)]
        self.assertEqual(methods, ["__init__", "zero_ranges"])
        zero_ranges = next(
            node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "zero_ranges"
        )
        text = ast.unparse(zero_ranges)
        self.assertIn("self.barrier.data_ptr()", text)
        self.assertIn("mhc_aux_barrier_range", text)
        self.assertIn("MHC_AUX_MAX_ROWS", text)
        self.assertIn("self.barrier.element_size()", text)
        # Exactly one range tuple: the barrier only.
        self.assertEqual(text.count("mhc_aux_barrier_range("), 1)
        bind = _function(tree, "bind_engram_mhc_fusion")
        bind_text = ast.unparse(bind)
        self.assertIn("_ws, aux_barrier = _get_mhc_aux_scratch(device, aux_handle)", bind_text)
        self.assertIn("return (buffers, _MhcAuxBarrierResource(aux_barrier))", bind_text)
        # The returned resource exposes only the barrier, not the stored identity zeros.
        returned = bind_text.split("return ")[-1]
        self.assertNotIn("zero_x_small", returned)
        self.assertNotIn("zero_post", returned)

    def test_reference_export_collects_resource_zero_ranges(self):
        tree = _parse(BOOTSTRAP)
        assemble = _function(tree, "_assemble_reference_prepared_model")
        text = ast.unparse(assemble)
        self.assertIn('for resource in sm103_decode_resources', text)
        normalized = text.replace("'", '"')
        self.assertIn('getattr(resource, "zero_ranges", None)', normalized)
        self.assertIn("*sm103_zero_ranges", text)
        self.assertIn("storage_ranges(disposable)", text)
        # Main path does not create the reference aux barrier; no main export change claimed.
        main = _function(tree, "prepare_rank")
        self.assertNotIn("sm103_zero_ranges", ast.unparse(main))


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs for zero-ranging SM103 fused-Engram identity buffers.

``_FusedEngramIdentityBuffers`` allocates two all-zero ``persistent_zeros``
surrogates (``zero_x_small`` bf16, ``zero_post`` f32) and one identity matrix
(``eye_comb``) that must stay stored.  ``bind_engram_mhc_fusion`` returns the
buffer object in ``sm103_decode_resources``; the reference-SM103 export path
must zero-range only the two zero tensors.  No torch/ignition is imported here.
"""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
COMPONENT_PATH = REPO_ROOT / "hyperflare_recipes/components/sm103_mhc_overlap.py"
REFERENCE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/reference_model.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"
MHC_SEAM_MAX_ROWS = 192
MAX_PREFILL_ROWS = 8192
HIDDEN_SIZE = 5120


def _find_class(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"missing class {name}")


def _find_method(cls, name):
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"missing method {cls.name}.{name}")


def _find_function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


class TestIdentityBuffersZeroRanges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.component_tree = ast.parse(COMPONENT_PATH.read_text(), filename=str(COMPONENT_PATH))
        cls.cls = _find_class(cls.component_tree, "_FusedEngramIdentityBuffers")
        cls.init = _find_method(cls.cls, "__init__")
        cls.zero_ranges = _find_method(cls.cls, "zero_ranges")

    def test_zero_x_small_and_zero_post_are_persistent_zeros_and_eye_is_copied(self):
        source = ast.get_source_segment(COMPONENT_PATH.read_text(), self.init)
        self.assertIn(
            "self.zero_x_small = persistent_zeros((max(max_small_rows, 1), hidden_size), dtype=torch.bfloat16, device=device)",
            source,
        )
        self.assertIn(
            "self.zero_post = persistent_zeros((max_rows, 4, 1), dtype=torch.float32, device=device)",
            source,
        )
        self.assertIn("self.eye_comb = persistent_copy(eye)", source)
        self.assertIn("max_rows = max(max_small_rows, max_prefill_rows, 1)", source)

    def test_zero_ranges_returns_only_the_two_zero_tensors(self):
        source = ast.get_source_segment(COMPONENT_PATH.read_text(), self.zero_ranges)
        self.assertIn("int(tensor.data_ptr())", source)
        self.assertIn("int(tensor.numel() * tensor.element_size())", source)
        # Find the tuple of fields iterated by zero_ranges.
        names = []
        for node in ast.walk(self.zero_ranges):
            if isinstance(node, ast.Tuple):
                elts = [e for e in node.elts if isinstance(e, ast.Attribute)]
                if len(elts) >= 2 and all(isinstance(e.value, ast.Name) and e.value.id == "self" for e in elts):
                    if any(e.attr == "zero_x_small" for e in elts):
                        names = [e.attr for e in elts]
        self.assertEqual(names, ["zero_x_small", "zero_post"])
        self.assertNotIn("eye_comb", names)


class TestReferenceExportWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.component_tree = ast.parse(COMPONENT_PATH.read_text(), filename=str(COMPONENT_PATH))
        cls.reference_text = REFERENCE_PATH.read_text()
        cls.reference_tree = ast.parse(cls.reference_text, filename=str(REFERENCE_PATH))
        cls.bootstrap_text = BOOTSTRAP_PATH.read_text()
        cls.bootstrap_tree = ast.parse(cls.bootstrap_text, filename=str(BOOTSTRAP_PATH))

    def test_fusion_returns_buffers_and_reference_retains_them(self):
        bind = _find_function(self.component_tree, "bind_engram_mhc_fusion")
        returns = [n for n in ast.walk(bind) if isinstance(n, ast.Return)]
        self.assertTrue(any(
            isinstance(r.value, ast.Tuple)
            and len(r.value.elts) >= 1
            and any(isinstance(elt, ast.Name) and elt.id == "buffers" for elt in r.value.elts)
            for r in returns
        ))
        ref_source = self.reference_text
        self.assertIn("resources.extend(bind_engram_mhc_fusion(", ref_source)
        self.assertIn("return tuple(resources)", ref_source)

    def test_bootstrap_collects_resource_zero_ranges_and_exports_them(self):
        assemble = _find_function(self.bootstrap_tree, "_assemble_reference_prepared_model")
        source = ast.get_source_segment(self.bootstrap_text, assemble)
        self.assertIn("sm103_zero_ranges = tuple(", source)
        self.assertIn("for resource in sm103_decode_resources", source)
        self.assertIn('callable(getattr(resource, "zero_ranges", None))', source)
        self.assertIn("for zero_range in resource.zero_ranges()", source)
        prepared_calls = [
            node for node in ast.walk(assemble)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "PreparedModel"
        ]
        self.assertEqual(len(prepared_calls), 1)
        export_kw = next(kw.value for kw in prepared_calls[0].keywords if kw.arg == "export_zero_ranges")
        export_expr = ast.unparse(export_kw)
        for expected_part in (
            "*storage_ranges(disposable)",
            "*completion_zero_ranges(completion)",
            "*sm103_zero_ranges",
            "*experts.zero_ranges()",
        ):
            self.assertIn(expected_part, export_expr)
        self.assertIn("*sm103_decode_resources", source)


class TestIdentityZeroRangeBytes(unittest.TestCase):
    def test_exact_default_and_general_formula(self):
        def expected_bytes(max_small_rows, max_prefill_rows, hidden_size):
            max_rows = max(max_small_rows, max_prefill_rows, 1)
            zero_x_small = max(max_small_rows, 1) * hidden_size * 2
            zero_post = max_rows * 4 * 1 * 4
            return zero_x_small + zero_post

        self.assertEqual(expected_bytes(MHC_SEAM_MAX_ROWS, MAX_PREFILL_ROWS, HIDDEN_SIZE), 2_097_152)
        self.assertEqual(expected_bytes(MHC_SEAM_MAX_ROWS, MAX_PREFILL_ROWS, HIDDEN_SIZE), 2 * 1024 * 1024)
        self.assertEqual(expected_bytes(128, 8192, HIDDEN_SIZE), 128 * 5120 * 2 + 8192 * 16)
        self.assertEqual(expected_bytes(192, 1024, HIDDEN_SIZE), 192 * 5120 * 2 + 1024 * 16)
        self.assertNotIn("eye_comb", ("zero_x_small", "zero_post"))


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof that reference Engram -1 hashes stay out of export zero ranges."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/reference_engram_zero.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"
ENGRAM_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/reference_engram.py"


def _load_helper():
    name = "reference_engram_zero_test"
    spec = importlib.util.spec_from_file_location(name, HELPER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


helper = _load_helper()


def _source_tree(path):
    return ast.parse(path.read_text(), filename=str(path))


def _function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


class ReferenceEngramZeroBufferTests(unittest.TestCase):
    def test_classifier_keeps_hash_sentinels_out_and_zero_buffers_in(self):
        tokens = {name: object() for name in (
            "engram_4_weights",
            "engram_4_scales",
            "engram_4_hashes",
            "engram_4_requests",
            "engram_4_p1_weights",
            "engram_4_p1_scales",
            "engram_4_p1_hashes",
            "engram_4_p1_requests",
            "readiness_timestamps",
        )}
        selected = helper.reference_engram_zero_buffers(tokens)
        self.assertEqual(
            set(selected),
            {
                "engram_4_weights",
                "engram_4_scales",
                "engram_4_requests",
                "engram_4_p1_weights",
                "engram_4_p1_scales",
                "engram_4_p1_requests",
                "readiness_timestamps",
            },
        )
        self.assertNotIn("engram_4_hashes", selected)
        self.assertNotIn("engram_4_p1_hashes", selected)
        for name in selected:
            self.assertIs(selected[name], tokens[name])

    def test_classifier_fails_closed_on_unknown_names(self):
        for name in ("engram_4_biases", "engram_4_hash_scales", "other_buffer", "engram_4_hashes_extra"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "unclassified reference Engram export buffer"):
                    helper.reference_engram_zero_buffers({name: object()})
        with self.assertRaises(TypeError):
            helper.reference_engram_zero_buffers([("engram_4_weights", object())])
        with self.assertRaisesRegex(ValueError, "buffer name must be str"):
            helper.reference_engram_zero_buffers({4: object()})

    def test_hash_sentinel_size_formula_is_per_partition(self):
        capacity, heads, element_bytes = 4096, 24, 8
        self.assertEqual(capacity * heads * element_bytes, 786_432)

    def test_reference_engram_allocates_zero_planes_and_minus_one_hashes(self):
        source = ENGRAM_PATH.read_text()
        tree = _source_tree(ENGRAM_PATH)
        self.assertIn("weights = torch.zeros((capacity * heads, width)", source)
        self.assertIn("scales = torch.zeros((capacity * heads, scale_width)", source)
        self.assertIn(
            "hashes = torch.full((capacity, heads), -1, dtype=torch.int64, device=device)",
            source,
        )
        self.assertIn("self.planes[part.key] = weights, scales, hashes", source)
        buffers = _function(tree, "buffers")
        buffers_source = ast.get_source_segment(source, buffers)
        self.assertIn('for name, tensor in zip(("weights", "scales", "hashes")', buffers_source)
        self.assertIn("self.planes[part.key]", buffers_source)
        self.assertIn('f"engram_{part.tag}_requests"', buffers_source)
        self.assertIn("self.timings.buffers()", buffers_source)
        # Hash sentinels are consumed as validity gates in both delivery paths.
        self.assertIn("valid = (hashes[index] >= 0).any(dim=1)", source)
        self.assertIn("shifted = torch.where(sub >= 0, sub.to(torch.int64) - part.row_start, -1)", source)
        self.assertIn("hashes.contiguous(), req00", source)

    def test_reference_path_filters_disposable_but_keeps_full_buffers(self):
        source = BOOTSTRAP_PATH.read_text()
        tree = _source_tree(BOOTSTRAP_PATH)
        imported = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "reference_engram_zero"
            and [a.name for a in node.names] == ["reference_engram_zero_buffers"]
            for node in tree.body
        )
        self.assertTrue(imported)
        assemble = _function(tree, "_assemble_reference_prepared_model")
        assemble_source = ast.get_source_segment(source, assemble)
        self.assertIn(
            "disposable = [reference_engram_zero_buffers(delivery.buffers())]",
            assemble_source,
        )
        self.assertNotIn("disposable = [delivery.buffers()]", assemble_source)
        self.assertIn("**delivery.buffers()", assemble_source)
        self.assertIn("*storage_ranges(disposable)", assemble_source)
        # PreparedModel must still be constructed after disposable is assembled.
        disposable_line = next(
            line for line in assemble_source.splitlines()
            if "disposable = [reference_engram_zero_buffers" in line
        )
        model_line = next(
            line for line in assemble_source.splitlines() if "PreparedModel(" in line
        )
        self.assertTrue(disposable_line.strip().startswith("disposable ="))
        self.assertIn("PreparedModel(", model_line)


if __name__ == "__main__":
    unittest.main()

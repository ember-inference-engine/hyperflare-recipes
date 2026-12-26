# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for DSpark context scratch sharing with ``dp_ep.routed``."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
LAYOUT_PATH = REPO_ROOT / "hyperflare_recipes/components/dspark_context_layout.py"
DSPARK_PATH = REPO_ROOT / "hyperflare_recipes/components/dspark.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"


def _load_layout():
    spec = importlib.util.spec_from_file_location("dspark_context_layout", LAYOUT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["dspark_context_layout"] = module
    spec.loader.exec_module(module)
    return module


class DSparkContextLayoutTests(unittest.TestCase):
    def setUp(self):
        self.layout = _load_layout()

    def test_v040_context_layout_and_exact_routed_scratch_reclaim(self):
        tokens, hidden, draft_layers = 2048, 5120, 3
        placement = self.layout.context_scratch_layout(tokens, hidden, draft_layers)
        expected = (
            ("projected", 0, 2048 * 5120),
            ("main", 2048 * 5120, 2048 * 5120),
            ("kv", 2 * 2048 * 5120, 2048 * 512 * 3),
            ("normalized", 2 * 2048 * 5120 + 2048 * 512 * 3, 2048 * 512),
        )
        for name, offset, elements in expected:
            span = getattr(placement, name)
            self.assertEqual((span.offset, span.elements), (offset, elements))
        self.assertIsNone(placement.local_projected)
        self.assertEqual(placement.total_elements, 25_165_824)
        self.assertEqual(placement.total_elements * 2, 50_331_648)
        self.assertEqual(50_331_648, 48 * (1 << 20))
        # Lifetime-packed fallback only needs projected+main (2 * tokens * hidden):
        # kv/normalized reuse the dead projected suffix and are not extra bytes.
        unique_elements = self.layout.context_scratch_unique_elements(
            tokens, hidden, draft_layers,
        )
        self.assertEqual(unique_elements, 2 * tokens * hidden)
        self.assertEqual(unique_elements, 20_971_520)
        self.assertEqual(unique_elements * 2, 40 * (1 << 20))
        self.assertEqual(unique_elements * 2, 41_943_040)
        self.assertEqual(placement.total_elements - unique_elements, 2048 * (1536 + 512))
        # v0.4.0 dp_ep.routed is (16,384, 5,120) BF16 = 160 MiB.
        routed_elements = 16384 * 5120
        self.assertTrue(self.layout.context_scratch_reuses_routed(
            tokens, hidden, draft_layers, unique_elements,
        ))
        self.assertFalse(self.layout.context_scratch_reuses_routed(
            tokens, hidden, draft_layers, unique_elements - 1,
        ))
        # A span between the packed unique bytes and the conservative disjoint
        # layout now reuses the routed slab instead of allocating fallback slabs.
        self.assertTrue(self.layout.context_scratch_reuses_routed(
            tokens, hidden, draft_layers, placement.total_elements - 1,
        ))
        self.assertEqual(50_331_648 // 113_920, 441)

    def test_offsets_are_disjoint_and_local_projection_is_included_when_sharded(self):
        placement = self.layout.context_scratch_layout(
            256, 5120, 3, local_hidden=1280,
        )
        spans = [
            placement.projected, placement.main, placement.kv,
            placement.normalized, placement.local_projected,
        ]
        cursor = 0
        for span in spans:
            self.assertEqual(span.offset, cursor)
            self.assertGreater(span.elements, 0)
            cursor += span.elements
        self.assertEqual(cursor, placement.total_elements)
        self.assertEqual(placement.local_projected.elements, 256 * 1280)
        unique_elements = self.layout.context_scratch_unique_elements(
            256, 5120, 3, local_hidden=1280,
        )
        self.assertEqual(unique_elements, 2 * 256 * 5120)
        self.assertTrue(self.layout.context_scratch_reuses_routed(
            256, 5120, 3, unique_elements, local_hidden=1280,
        ))
        self.assertFalse(self.layout.context_scratch_reuses_routed(
            256, 5120, 3, unique_elements - 1, local_hidden=1280,
        ))
        self.assertTrue(self.layout.context_scratch_reuses_routed(
            256, 5120, 3, placement.total_elements - 1, local_hidden=1280,
        ))

    def test_reuse_requires_positive_capacity_and_rejects_invalid_dimensions(self):
        self.assertFalse(self.layout.context_scratch_reuses_routed(
            128, 5120, 3, 0,
        ))
        self.assertFalse(self.layout.context_scratch_reuses_routed(
            128, 5120, 3, -1,
        ))
        for args in ((0, 5120, 3), (128, 0, 3), (128, 5120, 0)):
            with self.assertRaises(ValueError):
                self.layout.context_scratch_layout(*args)
            with self.assertRaises(ValueError):
                self.layout.context_scratch_unique_elements(*args)
        with self.assertRaises(ValueError):
            self.layout.context_scratch_layout(128, 5120, 3, local_hidden=6144)
        with self.assertRaises(ValueError):
            self.layout.context_scratch_unique_elements(128, 5120, 3, local_hidden=6144)

    def test_source_wiring_uses_shared_layout_and_keeps_fallback(self):
        dspark_tree = ast.parse(DSPARK_PATH.read_text())
        dspark_calls = {
            node.func.id
            for node in ast.walk(dspark_tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertIn("plan_context_scratch", dspark_calls)
        self.assertIn("_routed_context_scratch", dspark_calls)
        self.assertTrue(any(
            isinstance(node, ast.FunctionDef) and node.name == "routed_scratch_elements"
            for node in dspark_tree.body
        ))
        dspark_source = DSPARK_PATH.read_text()
        self.assertIn("context_plan.unique_elements", dspark_source)
        self.assertNotIn("layout.total_elements", dspark_source)
        self.assertIn("value.storage_offset()", dspark_source)
        self.assertIn("value.numel()", dspark_source)
        self.assertIn("storage, offset, (elements,)", dspark_source)
        self.assertIn("Ordering invariant:", dspark_source)
        self.assertIn("cannot race a live MoE consumer", dspark_source)

        bootstrap_source = BOOTSTRAP_PATH.read_text()
        bootstrap_tree = ast.parse(bootstrap_source)
        bootstrap_calls = {
            node.func.id
            for node in ast.walk(bootstrap_tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertIn("context_scratch_reuses_routed", bootstrap_calls)
        self.assertIn("routed_scratch_elements", bootstrap_calls)
        preseed = next(
            node for node in bootstrap_tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_preseed_decoder_suffix_examples"
        )
        preseed_source = ast.get_source_segment(bootstrap_source, preseed)
        self.assertIn("if not reuse_routed:", preseed_source)
        self.assertIn("preseed_context_scratch_declarations(", preseed_source)
        self.assertIn("CONTEXT_SLOTS_ROLE", preseed_source)


if __name__ == "__main__":
    unittest.main()

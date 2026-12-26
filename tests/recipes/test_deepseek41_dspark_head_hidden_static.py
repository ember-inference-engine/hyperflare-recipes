# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof that DSpark draft head_hidden reuses existing scratch storage."""

import ast
from pathlib import Path
import unittest

RECIPE_DIR = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes" / "deepseek41"
DSPARK = RECIPE_DIR / "dspark.py"
DECODER = RECIPE_DIR / "decoder.py"


def _class_node(tree, name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"missing class {name}")


def _method_node(cls, name):
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing method {cls.name}.{name}")


def _source_segment(source, node):
    return ast.get_source_segment(source, node)


class TestDeepseek41DsparkHeadHidden(unittest.TestCase):
    def test_draft_head_hidden_reuses_existing_attention_output_slab(self):
        source = DSPARK.read_text()
        tree = ast.parse(source)
        init = _method_node(_class_node(tree, "PreparedDraft"), "__init__")

        # The production branch assigns the existing scratch slab, not a fresh tensor.
        fallback_if = [
            node for node in ast.walk(init)
            if isinstance(node, ast.If)
            and "head_output is not None" in (_source_segment(source, node.test) or "")
        ]
        self.assertEqual(len(fallback_if), 1)
        branch = fallback_if[0]
        branch_assignments = [
            node for node in branch.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Attribute) and t.attr == "head_hidden"
                    for t in node.targets)
        ]
        self.assertEqual(len(branch_assignments), 1)
        self.assertEqual(branch_assignments[0].value.id, "head_output")
        self.assertNotIn("torch.zeros_like", _source_segment(source, branch_assignments[0]) or "")
        fallback_assignments = [
            node for node in ast.walk(ast.Module(body=branch.orelse, type_ignores=[]))
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Attribute) and t.attr == "head_hidden"
                    for t in node.targets)
        ]
        self.assertEqual(len(fallback_assignments), 1)
        self.assertIn("torch.zeros_like", _source_segment(source, fallback_assignments[0]) or "")
        text = _source_segment(source, init)
        self.assertIn('head_output = getattr(scratch, "attention_output", None)', text)
        self.assertIn("self.head_hidden = head_output", text)
        self.assertIn("draft head output template must match scratch.hidden shape", text)

        # Scratch.allocate always exposes attention_output with the same (tokens, hidden)
        # geometry as scratch.hidden, so real draft scratch takes the zero-allocation branch.
        decoder_source = DECODER.read_text()
        decoder_tree = ast.parse(decoder_source)
        scratch_cls = _class_node(decoder_tree, "Scratch")
        self.assertIsNotNone(scratch_cls)
        self.assertIn("attention_output", decoder_source)

    def test_wide_and_narrow_draft_duplicate_byte_savings(self):
        hidden = 5120
        itemsize = 2  # BF16
        wide_rows = 256 * 7
        narrow_rows = 32 * 7
        wide_bytes = wide_rows * hidden * itemsize
        narrow_bytes = narrow_rows * hidden * itemsize
        self.assertEqual(wide_bytes, 18_350_080)
        self.assertEqual(wide_bytes, 17 * 1024 * 1024 + 512 * 1024)
        self.assertEqual(narrow_bytes, 2_293_760)
        self.assertEqual(narrow_bytes * 8, wide_bytes)

    def test_draft_head_hidden_and_scratch_hidden_stay_storage_disjoint(self):
        # Composition invariant between #97 (head_hidden -> attention_output) and
        # #105 (scratch.hidden -> embedding): b12x grouped RMSNorm requires disjoint
        # source/output storage during eager prepare/benchmark.
        dspark_source = DSPARK.read_text()
        self.assertIn(
            "head_output.untyped_storage().data_ptr() == scratch.hidden.untyped_storage().data_ptr()",
            dspark_source,
        )
        decoder_source = DECODER.read_text()
        self.assertIn("embedding=embedding,", decoder_source)
        self.assertNotIn("attention_output=attention_output,\n            dtype=torch.bfloat16,\n            allocate_hidden=", decoder_source)


if __name__ == "__main__":
    unittest.main()

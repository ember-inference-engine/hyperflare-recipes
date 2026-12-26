# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for the DSpark Markov projected declaration alias."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hyperflare_recipes.components.dspark_markov_scratch import (  # noqa: E402
    MARKOV_PROJECTED_BACKING_ROLES,
    MARKOV_PROJECTED_ROLE,
    alias_markov_projected_declaration,
    markov_projected_bytes,
    markov_projected_elements,
    plan_markov_projected_alias,
)


class _FakeTensor:
    """Duck-typed contiguous declaration tensor with zero-offset views."""

    def __init__(self, base, shape, dtype="bf16", device="cpu", contiguous=True):
        self._base = base
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._contiguous = contiguous

    def numel(self):
        value = 1
        for dim in self.shape:
            value *= dim
        return value

    def is_contiguous(self):
        return self._contiguous

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        if len(shape) == 1 and shape[0] == -1:
            shape = (self.numel(),)
        return _FakeTensor(self._base, shape, self.dtype, self.device, self._contiguous)

    def __getitem__(self, item):
        if not isinstance(item, slice):
            raise TypeError("fake tensor only supports contiguous slicing")
        count = len(range(*item.indices(self.numel())))
        return _FakeTensor(self._base, (count,), self.dtype, self.device, self._contiguous)

    def data_ptr(self):
        return self._base


class MarkovProjectedPlanTests(unittest.TestCase):
    def test_exact_nvfp4_projection_bytes(self):
        self.assertEqual(markov_projected_elements(32, 129280), 4_136_960)
        self.assertEqual(markov_projected_bytes(32, 129280), 8_273_920)  # 7.890625 MiB
        self.assertEqual(markov_projected_bytes(128, 129280), 33_095_680)  # 31.5625 MiB
        self.assertEqual(markov_projected_bytes(256, 129280), 66_191_360)

    def test_invalid_geometry_fails_closed(self):
        for bad in (0, -1, True, 1.5, "32"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    markov_projected_bytes(bad, 129280)
                with self.assertRaises(ValueError):
                    markov_projected_bytes(32, bad)
        with self.assertRaises(ValueError):
            markov_projected_bytes(32, 129280, dtype_itemsize=0)

    def test_backing_fit_boundary_at_default_prefill_capacity(self):
        backing = 4096 * 5120
        self.assertEqual(backing, 20_971_520)
        fit = plan_markov_projected_alias(
            162, 129280, backing_role="scratch.attention_output", backing_elements=backing
        )
        self.assertIsNotNone(fit)
        assert fit is not None
        self.assertEqual(fit.elements, 20_943_360)
        self.assertEqual(fit.nbytes, 41_886_720)
        self.assertIsNone(plan_markov_projected_alias(
            163, 129280, backing_role="scratch.attention_output", backing_elements=backing
        ))
        self.assertIsNone(plan_markov_projected_alias(
            1, 129280, backing_role="scratch.attention_output", backing_elements=0
        ))
        with self.assertRaises(ValueError):
            plan_markov_projected_alias(
                1, 129280, backing_role="", backing_elements=backing
            )
        with self.assertRaises(ValueError):
            plan_markov_projected_alias(
                1, 129280, backing_role="scratch.attention_output", backing_elements=-1
            )


class MarkovProjectedAliasTests(unittest.TestCase):
    dtype = "bf16"
    device = "cpu"
    role_key = (MARKOV_PROJECTED_ROLE, dtype, device)

    def test_reuses_attention_output_view_at_offset_zero(self):
        backing = _FakeTensor(4096, (4096, 5120))
        source = _FakeTensor(7, (32, 256))
        examples = {("scratch.attention_output", self.dtype, self.device): backing}
        view = alias_markov_projected_declaration(
            examples, shape=(32, 129280), dtype=self.dtype, device=self.device,
            disjoint_from=(source,)
        )
        self.assertIsNotNone(view)
        assert view is not None
        self.assertEqual(view.shape, (32, 129280))
        self.assertEqual(view._base, 4096)
        self.assertIs(examples[self.role_key], view)
        # A later smaller graph reuses the same backing and updates the key/shape.
        again = alias_markov_projected_declaration(
            examples, shape=(16, 129280), dtype=self.dtype, device=self.device,
            disjoint_from=(source,)
        )
        assert again is not None
        self.assertEqual(again.shape, (16, 129280))
        self.assertEqual(again._base, 4096)
        self.assertIs(examples[self.role_key], again)

    def test_oversized_request_pops_stale_alias_and_declines(self):
        backing = _FakeTensor(4096, (4096, 5120))
        examples = {
            ("scratch.attention_output", self.dtype, self.device): backing,
            self.role_key: _FakeTensor(4096, (32, 129280)),
        }
        self.assertIsNone(alias_markov_projected_declaration(
            examples, shape=(256, 129280), dtype=self.dtype, device=self.device
        ))
        self.assertNotIn(self.role_key, examples)
        self.assertIs(examples[("scratch.attention_output", self.dtype, self.device)], backing)

    def test_skips_incompatible_backing_and_uses_second_candidate(self):
        examples = {
            ("scratch.attention_output", self.dtype, self.device):
                _FakeTensor(1, (4096, 5120), contiguous=False),
            ("scratch.embedding", self.dtype, self.device):
                _FakeTensor(2, (4096, 5120)),
        }
        view = alias_markov_projected_declaration(
            examples, shape=(32, 129280), dtype=self.dtype, device=self.device
        )
        assert view is not None
        self.assertEqual(view._base, 2)
        self.assertEqual(view.shape, (32, 129280))

    def test_rejects_backing_sharing_storage_with_embedding_source(self):
        source = _FakeTensor(4096, (32, 256))
        overlapped = _FakeTensor(4096, (4096, 5120))
        examples = {
            ("scratch.attention_output", self.dtype, self.device): overlapped,
            ("scratch.embedding", self.dtype, self.device): overlapped,
        }
        self.assertIsNone(alias_markov_projected_declaration(
            examples, shape=(32, 129280), dtype=self.dtype, device=self.device,
            disjoint_from=(source,),
        ))
        self.assertNotIn(self.role_key, examples)
        # A disjoint second candidate is still eligible.
        examples[("scratch.embedding", self.dtype, self.device)] = _FakeTensor(2, (4096, 5120))
        view = alias_markov_projected_declaration(
            examples, shape=(32, 129280), dtype=self.dtype, device=self.device,
            disjoint_from=(source,),
        )
        assert view is not None
        self.assertEqual(view._base, 2)

        wrong_dtype = {
            ("scratch.attention_output", "fp32", self.device):
                _FakeTensor(3, (4096, 5120), dtype="fp32"),
        }
        self.assertIsNone(alias_markov_projected_declaration(
            wrong_dtype, shape=(32, 129280), dtype=self.dtype, device=self.device
        ))
        wrong_device = {
            ("scratch.attention_output", self.dtype, "cuda:0"):
                _FakeTensor(4, (4096, 5120), device="cuda:0"),
        }
        self.assertIsNone(alias_markov_projected_declaration(
            wrong_device, shape=(32, 129280), dtype=self.dtype, device=self.device
        ))

    def test_rejects_embedding_backing_shared_with_hidden_alias(self):
        source = _FakeTensor(7, (32, 256))
        hidden_view = _FakeTensor(2, (32, 256))
        examples = {
            ("scratch.embedding", self.dtype, self.device): _FakeTensor(2, (4096, 5120)),
            ("scratch.hidden", self.dtype, self.device): hidden_view,
        }
        self.assertIsNone(alias_markov_projected_declaration(
            examples, shape=(32, 129280), dtype=self.dtype, device=self.device,
            disjoint_from=(source, hidden_view),
        ))
        self.assertNotIn(self.role_key, examples)
        # The attention_output candidate stays eligible when it is disjoint.
        examples[("scratch.attention_output", self.dtype, self.device)] = _FakeTensor(1, (4096, 5120))
        view = alias_markov_projected_declaration(
            examples, shape=(32, 129280), dtype=self.dtype, device=self.device,
            disjoint_from=(source, hidden_view),
        )
        assert view is not None
        self.assertEqual(view._base, 1)

    def test_missing_backing_does_not_alias_markov_embedding(self):
        examples = {
            ("dspark.markov.embedding", self.dtype, self.device):
                _FakeTensor(5, (32, 256)),
            self.role_key: _FakeTensor(9, (16, 129280)),
        }
        self.assertIsNone(alias_markov_projected_declaration(
            examples, shape=(32, 129280), dtype=self.dtype, device=self.device
        ))
        self.assertNotIn(self.role_key, examples)

    def test_invalid_shape_or_examples_fails_closed(self):
        with self.assertRaises(ValueError):
            alias_markov_projected_declaration(
                {}, shape=(32,), dtype=self.dtype, device=self.device
            )
        with self.assertRaises(TypeError):
            alias_markov_projected_declaration(
                None, shape=(32, 129280), dtype=self.dtype, device=self.device
            )


class MarkovProjectedWiringAstTests(unittest.TestCase):
    def _methods(self, relative_path):
        source = (REPO_ROOT / relative_path).read_text()
        tree = ast.parse(source)
        return source, tree

    def test_prepared_markov_aliases_only_projected_and_keeps_fallback(self):
        source, tree = self._methods("hyperflare_recipes/components/dspark.py")
        markov = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == "PreparedMarkov")
        init = next(node for node in markov.body
                    if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        segment = ast.get_source_segment(source, init)
        self.assertIsNotNone(segment)
        assert segment is not None
        self.assertIn("from .dspark_markov_scratch import alias_markov_projected_declaration", segment)
        self.assertIn("projected = alias_markov_projected_declaration(", segment)
        self.assertIn('examples.get(("scratch.hidden", torch.bfloat16, device))', segment)
        self.assertRegex(
            segment,
            r"projected = alias_markov_projected_declaration\(\s*"
            r"examples, shape=\(rows, columns\), dtype=torch\.bfloat16, device=device,\s*"
            r"disjoint_from=\(embedding, hidden_template\),\s*\)",
        )
        # The ordinary declaration allocation remains the fallback path.
        self.assertRegex(
            segment,
            r"if projected is None:\s*"
            r"projected = alloc\(\"dspark\.markov\.projected\", \(rows, columns\), torch\.bfloat16\)",
        )
        # Embedding stays a separate declaration; only projected is rehomed.
        self.assertEqual(segment.count('"dspark.markov.embedding"'), 1)
        self.assertEqual(segment.count('"dspark.markov.projected"'), 1)
        self.assertIn('self.projection = QuantizedProjection(', segment)
        self.assertGreaterEqual(segment.count(".functional(session=session)"), 3)

    def test_projection_functional_is_declaration_only(self):
        source, tree = self._methods("hyperflare_recipes/components/linear.py")
        linear = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == "QuantizedProjection")
        methods = {node.name: node for node in linear.body if isinstance(node, ast.FunctionDef)}
        functional = methods["functional"]
        call = methods["__call__"]
        functional_segment = ast.get_source_segment(source, functional)
        call_segment = ast.get_source_segment(source, call)
        assert functional_segment is not None and call_segment is not None
        self.assertIn("self.output = None", functional_segment)
        self.assertIn("_resolve_projection_output(", call_segment)

    def test_backing_candidates_are_non_residual_target_roles(self):
        self.assertEqual(MARKOV_PROJECTED_ROLE, "dspark.markov.projected")
        self.assertEqual(
            MARKOV_PROJECTED_BACKING_ROLES,
            ("scratch.attention_output", "scratch.embedding"),
        )
        self.assertNotIn("scratch.residual", MARKOV_PROJECTED_BACKING_ROLES)
        self.assertNotIn("scratch.mlp_partial", MARKOV_PROJECTED_BACKING_ROLES)


if __name__ == "__main__":
    unittest.main()

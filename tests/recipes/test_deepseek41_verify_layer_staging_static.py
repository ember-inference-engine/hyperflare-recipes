# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static proofs for compact verify window layer staging pre-seeding."""

import ast
import importlib.util
from pathlib import Path
import sys
import unittest

RECIPE_DIR = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes" / "deepseek41"
BOOTSTRAP = RECIPE_DIR / "bootstrap.py"
DECODER = RECIPE_DIR / "decoder.py"


def _load_verify_staging():
    spec = importlib.util.spec_from_file_location(
        "deepseek41_verify_staging_test_module", RECIPE_DIR / "verify_staging.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_verify_staging = _load_verify_staging()
plan_verify_layer_staging = _verify_staging.plan_verify_layer_staging
verify_layer_staging_shape = _verify_staging.verify_layer_staging_shape


class TestVerifyLayerStagingGeometry(unittest.TestCase):
    def test_fused_packed_width_uses_exact_proposal_depth(self):
        # draft_tokens=5, non-DFly2 -> min(5, tokens - 1) + 1 for each fused rung.
        self.assertEqual(
            plan_verify_layer_staging(
                ((4, 12), (16, 64), (8, 24)),
                draft_tokens=5,
                split_drafts=5,
            ),
            (16, 6, 1_132_032),
        )
        # Small packed capacities target only their available depth, not max(draft_tokens)+1.
        self.assertEqual(
            plan_verify_layer_staging(
                ((2, 3),),
                draft_tokens=5,
                split_drafts=5,
            ),
            (2, 3, 138_336),
        )
        # DFly2 verification always uses the fixed full draft width.
        self.assertEqual(
            plan_verify_layer_staging(
                ((4, 6), (8, 16)),
                draft_tokens=5,
                is_dfly2=True,
                split_drafts=5,
            ),
            (8, 6, 566_016),
        )

    def test_split_geometry_applies_sa_cap_and_batched_unextended_width(self):
        # logical=split_drafts+1=3; shape (4,16) allows min(4, 16-3)=4 SA tokens -> width 7.
        self.assertEqual(
            plan_verify_layer_staging(
                (),
                ((4, 16), (4, 6)),
                draft_tokens=5,
                split_drafts=2,
                sa_extension_depth=4,
                schedule="split",
            ),
            (4, 7, 285_120),
        )
        # A packed shape with no capacity past logical width gets no SA tail; batched targets
        # keep logical width (4, 6) -> 6.
        self.assertEqual(
            plan_verify_layer_staging(
                (),
                ((4, 6),),
                draft_tokens=5,
                split_drafts=5,
                sa_extension_depth=4,
                schedule="split",
            ),
            (4, 6, 283_008),
        )
        # Split schedule ignores fused rungs and batch>1 unextended targets keep logical width.
        self.assertEqual(
            plan_verify_layer_staging(
                ((32, 64),),
                ((4, 32), (8, 64)),
                draft_tokens=5,
                split_drafts=3,
                schedule="split",
            ),
            (8, 4, 557_568),
        )
        # Batch-one unextended target narrows to packed capacity (tokens-1)+1.
        self.assertEqual(
            plan_verify_layer_staging(
                (),
                ((1, 2),),
                draft_tokens=5,
                split_drafts=3,
                schedule="split",
            ),
            (1, 2, 68_640),
        )
        # With schedule both, no SA, same split/fused depth and no grammar mask, split targets
        # reuse fused target geometry.
        self.assertEqual(
            plan_verify_layer_staging(
                ((4, 20), (8, 32)),
                ((4, 12), (8, 64)),
                draft_tokens=5,
                split_drafts=5,
                schedule="both",
            ),
            (8, 6, 566_016),
        )

    def test_exact_bytes_do_not_overallocate_max_batch_x_max_width(self):
        # Max batch (16, width 17) and max width (4, width 19) occur in different split graphs.
        # The exact max slab is 16 * (128 + 17) * 528, not 16 * (128 + 19) * 528.
        self.assertEqual(
            plan_verify_layer_staging(
                (),
                ((16, 17), (4, 100)),
                draft_tokens=20,
                split_drafts=14,
                sa_extension_depth=4,
                schedule="split",
            ),
            (16, 19, 1_224_960),
        )
        self.assertNotEqual(16 * (128 + 19) * 528, 1_224_960)

    def test_empty_catalog_and_non_compact_width_skip_preseed(self):
        self.assertIsNone(plan_verify_layer_staging((), (), draft_tokens=5))
        self.assertIsNone(
            plan_verify_layer_staging((), ((4, 12),), draft_tokens=5, schedule="fused",
                                      split_drafts=5)
        )
        # Widths beyond the compact verify limit (>128) do not declare the layer staging role.
        self.assertIsNone(
            plan_verify_layer_staging(((4, 200),), draft_tokens=200, split_drafts=200)
        )
        with self.assertRaises(ValueError):
            plan_verify_layer_staging(((4, 4),), draft_tokens=5)
        with self.assertRaises(ValueError):
            plan_verify_layer_staging((), ((4, 4),), draft_tokens=5, split_drafts=0,
                                      schedule="split")
        with self.assertRaises(ValueError):
            plan_verify_layer_staging((), (), schedule="invalid")

    def test_exact_declaration_shape_and_byte_accounting(self):
        self.assertEqual(verify_layer_staging_shape(256, 6), (256, 134 * 528))
        self.assertEqual(256 * 134 * 528, 18_112_512)
        self.assertEqual(18_112_512 / (1024 * 1024), 17.2734375)
        self.assertEqual(verify_layer_staging_shape(64, 8), (64, 136 * 528))
        self.assertEqual(64 * 136 * 528, 4_595_712)
        self.assertEqual(4_595_712 / (1024 * 1024), 4.3828125)
        with self.assertRaises(ValueError):
            verify_layer_staging_shape(0, 1)
        with self.assertRaises(ValueError):
            verify_layer_staging_shape(1, 129)

    def test_shared_examples_mapping_uses_exact_union_maximum(self):
        # Wide and narrow catalogs share one examples mapping and one role key, so the
        # single declaration slab is the exact maximum across their union.  A narrow
        # catalog with no verify shapes contributes nothing; differing wide/narrow
        # maxima still yield one slab at the larger size, never two declarations.
        wide = ((256, 384),)
        narrow = ((64, 70),)
        self.assertEqual(
            plan_verify_layer_staging(wide, (), draft_tokens=5, split_drafts=5),
            (256, 6, 18_112_512),
        )
        self.assertEqual(
            plan_verify_layer_staging(narrow, (), draft_tokens=5, split_drafts=5),
            (64, 6, 4_528_128),
        )
        self.assertEqual(
            plan_verify_layer_staging((*wide, *narrow), (), draft_tokens=5, split_drafts=5),
            (256, 6, 18_112_512),
        )

    def test_non_monotone_catalog_growth_retains_superseded_slabs_without_preseed(self):
        # Verify shapes encountered as (batch, width) grow in multiple places; without a
        # pre-seeded max slab declaration_tensor replaces the examples key with a larger slab
        # while earlier PreparedAttention.window_cache references pin the old one through
        # preparation/tuning.
        sizes = [
            verify_layer_staging_shape(4, 3),
            verify_layer_staging_shape(8, 4),
            verify_layer_staging_shape(16, 5),
        ]
        bytes_by_slab = [batch * row_bytes for batch, row_bytes in sizes]
        max_bytes = max(bytes_by_slab)
        # Simulated retained-slab accounting until finalizers: every growth leaves an old slab.
        unseeded_retained = [value for value in bytes_by_slab if value < max_bytes] + [max_bytes]
        preseeded_retained = [max_bytes]
        self.assertEqual(sum(unseeded_retained) - sum(preseeded_retained), 834_240)
        self.assertEqual(bytes_by_slab, [276_672, 557_568, 1_123_584])


class TestVerifyLayerStagingBootstrapWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = BOOTSTRAP.read_text()
        cls.tree = ast.parse(cls.source)
        cls.decoder_tree = ast.parse(DECODER.read_text())

    def test_bootstrap_imports_pure_planner(self):
        imports = [
            node for node in self.tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "verify_staging"
        ]
        self.assertEqual(len(imports), 1)
        self.assertIn("plan_verify_layer_staging", [alias.name for alias in imports[0].names])

    def test_preseed_declares_exact_verify_window_layer_staging_role(self):
        fn = next(
            node for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_preseed_decoder_suffix_examples"
        )
        args = {arg.arg for arg in fn.args.args} | {arg.arg for arg in fn.args.kwonlyargs}
        self.assertIn("verify_layer_width", args)
        self.assertIn("verify_layer_bytes", args)
        calls = []
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and node.func.id == "declaration_tensor" and len(node.args) >= 5:
                role = node.args[1]
                if isinstance(role, ast.Constant) and role.value == "verify.window_layer_staging":
                    calls.append(node)
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(ast.unparse(call.args[0]), "examples")
        self.assertEqual(ast.unparse(call.args[2]), "(1, verify_layer_bytes)")
        self.assertEqual(ast.unparse(call.args[3]), "torch.uint8")
        self.assertEqual(ast.unparse(call.args[4]), "device")
        # Declaration must be inside the positive-batch compact-width guard.
        guard = next(
            node for node in ast.walk(fn)
            if isinstance(node, ast.If)
            and ast.unparse(node.test) == "verify_layer_bytes > 0 and 0 < verify_layer_width <= 128"
        )
        self.assertIn(call, [node for node in ast.walk(guard)])

    def test_prepare_rank_seeds_shared_catalog_max_once_before_any_graphs(self):
        fn = next(
            node for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare_rank"
        )
        planner_calls = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "plan_verify_layer_staging"
        ]
        self.assertEqual(len(planner_calls), 1)
        kwargs = {kw.arg: ast.unparse(kw.value) for kw in planner_calls[0].keywords}
        for expected in (
            "draft_tokens", "is_dfly2", "split_drafts", "sa_extension_depth",
            "schedule", "packed_grammar_mask",
        ):
            self.assertIn(expected, kwargs)
        source_segment = ast.get_source_segment(self.source, planner_calls[0]) or ""
        self.assertIn("config.packed_speculative_shapes", self.source)
        self.assertIn("config.narrow_packed_speculative_shapes", self.source)
        self.assertIn("config.cp_sharded_kv_decode_packed_speculative_shapes", self.source)
        self.assertIn("config.wide_split_packed_speculative_shapes", self.source)
        self.assertIn("config.narrow_split_packed_speculative_shapes", self.source)
        self.assertIn("config.cp_sharded_kv_decode_split_packed_speculative_shapes", self.source)
        self.assertTrue(source_segment)
        # Narrow and DCP factories use the same mapping, with exactly one alias
        # assignment in prepare_rank.
        narrow_assigns = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "narrow_examples"
        ]
        self.assertEqual(len(narrow_assigns), 1)
        self.assertEqual(ast.unparse(narrow_assigns[0].value), "examples")
        factory_calls = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "_forward_factories"
        ]
        narrow_dcp_examples = []
        for call in factory_calls:
            kwargs = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
            if kwargs.get("examples") == "narrow_examples":
                narrow_dcp_examples.append(kwargs)
        self.assertEqual(len(narrow_dcp_examples), 2)
        preseed_calls = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "_preseed_decoder_suffix_examples"
            and any(kw.arg == "verify_layer_width" for kw in node.keywords)
            and any(kw.arg == "verify_layer_bytes" for kw in node.keywords)
        ]
        # Only the wide preseed seeds the shared slab; narrow/dcp graphs share `examples`.
        self.assertEqual(len(preseed_calls), 1)
        preseed_line = preseed_calls[0].lineno
        planner_line = planner_calls[0].lineno
        self.assertLess(planner_line, preseed_line)
        # The wide preseed must run before the wide graph loop and narrow preseed.
        self.assertIn("narrow_examples = examples", self.source)
        self.assertIn("verify_layer_width=verify_layer_width", self.source)
        first_narrow_preseed = next(
            node for node in ast.walk(fn)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "_preseed_decoder_suffix_examples"
            and len(node.args) >= 1 and ast.unparse(node.args[0]) == "narrow_examples"
        )
        self.assertTrue(first_narrow_preseed.lineno > preseed_line)

    def test_decoder_declaration_geometry_matches_preseed(self):
        calls = [
            node for node in ast.walk(self.decoder_tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "declaration_tensor" and len(node.args) >= 5
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "verify.window_layer_staging"
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            ast.unparse(calls[0].args[2]),
            "(metadata.state_rows.numel(), (128 + metadata.max_query_tokens) * 528)",
        )
        self.assertEqual(ast.unparse(calls[0].args[3]), "torch.uint8")
        decoder_source = DECODER.read_text().replace(" ", "")
        self.assertIn("self._compact_verify_staging=_should_use_compact_verify_staging(", decoder_source)


if __name__ == "__main__":
    unittest.main()

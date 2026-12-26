# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for exact-max pre-seeding of shared verify window staging."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "bootstrap.py"
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"
PLANNER_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "verify_window_staging.py"
)


def _load_planner():
    spec = importlib.util.spec_from_file_location("verify_window_staging_test_target", PLANNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_target_pair_helper():
    tree = ast.parse(BOOTSTRAP_PATH.read_text(encoding="utf-8"), filename=str(BOOTSTRAP_PATH))
    names = {
        "_packed_proposal_depth",
        "_split_verify_target_geometry",
        "_speculative_verify_target_pairs",
    }
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected} == names
    module = ast.Module(body=selected, type_ignores=[])
    namespace: dict[str, object] = {}
    exec(compile(module, str(BOOTSTRAP_PATH), "exec"), namespace)
    return namespace


class TestVerifyWindowStagingPlanner(unittest.TestCase):
    def test_compact_and_noncompact_staged_tokens(self):
        planner = _load_planner()
        for width in (1, 2, 7, 8, 16, 127, 128):
            self.assertEqual(planner.staged_window_tokens(width), width)
        for width in (129, 130, 160):
            self.assertEqual(planner.staged_window_tokens(width), 128 + width)

    def test_exact_max_bytes_never_cross_product(self):
        planner = _load_planner()
        # Max batch=8 at width=4 and max width=8 at batch=4 never occur together.
        self.assertEqual(
            planner.plan_verify_window_staging(((8, 4), (4, 8)), layers=61),
            (1, 61 * 32 * 528),
        )
        self.assertEqual(
            planner.plan_verify_window_staging(((4, 8), (8, 4)), layers=61),
            (1, 61 * 32 * 528),
        )

    def test_fused_and_sa_extension_split_catalog_max(self):
        planner = _load_planner()
        # Default-style targets stay compact; split/SA targets may reach width 16.
        pairs = ((32, 8), (128, 16), (256, 16), (1, 2))
        self.assertEqual(
            planner.plan_verify_window_staging(pairs, layers=61),
            (1, 61 * 256 * 16 * 528),
        )
        # Non-compact width>128 uses 128 + width and batch*staged wins over width cross product.
        self.assertEqual(
            planner.plan_verify_window_staging(((2, 129), (8, 4)), layers=10),
            (1, 10 * 2 * 257 * 528),
        )

    def test_no_targets_returns_none_and_rejects_invalid(self):
        planner = _load_planner()
        self.assertIsNone(planner.plan_verify_window_staging((), layers=61))
        with self.assertRaises(ValueError):
            planner.plan_verify_window_staging(((1, 2),), layers=0)
        with self.assertRaises(ValueError):
            planner.plan_verify_window_staging(((0, 2),), layers=61)
        with self.assertRaises(ValueError):
            planner.plan_verify_window_staging(((1, 0),), layers=61)
        with self.assertRaises(ValueError):
            planner.plan_verify_window_staging(([1, 2],), layers=61)
        with self.assertRaises(ValueError):
            planner.staged_window_tokens(0)


class TestVerifyTargetPairGeometry(unittest.TestCase):
    def test_fused_and_split_pairs_match_build_geometry(self):
        namespace = _load_target_pair_helper()
        config = SimpleNamespace(
            draft_tokens=5,
            is_dfly2=False,
            resolved_split_drafts=5,
            packed_grammar_mask=False,
        )
        plan = SimpleNamespace(
            sorted_packed=((2, 12), (1, 6)),
            split_packed=((4, 12), (2, 7)),
            emit_fused=True,
            emit_split=True,
        )
        namespace["_resolve_speculative_packed_plan"] = (
            lambda cfg, spec, packed, split: (plan, 0)
        )
        pairs = namespace["_speculative_verify_target_pairs"](
            config, object(), ((2, 12), (1, 6))
        )
        self.assertEqual(pairs, ((2, 6), (1, 6), (4, 6), (2, 6)))

    def test_sa_extension_split_pairs_use_trimmed_widths(self):
        namespace = _load_target_pair_helper()
        config = SimpleNamespace(
            draft_tokens=5,
            is_dfly2=False,
            resolved_split_drafts=5,
            packed_grammar_mask=False,
        )
        plan = SimpleNamespace(
            sorted_packed=((2, 12),),
            split_packed=((2, 8), (4, 12), (8, 12), (2, 7)),
            emit_fused=False,
            emit_split=True,
        )
        namespace["_resolve_speculative_packed_plan"] = (
            lambda cfg, spec, packed, split: (plan, 10)
        )
        pairs = namespace["_speculative_verify_target_pairs"](
            config, object(), ((2, 12),)
        )
        self.assertEqual(pairs, ((2, 8), (4, 12), (8, 12), (2, 7)))

    def test_zero_draft_tokens_returns_empty_without_planning(self):
        namespace = _load_target_pair_helper()
        config = SimpleNamespace(draft_tokens=0, is_dfly2=False)
        def fail(*args, **kwargs):
            raise AssertionError("planner must not run when draft_tokens == 0")
        namespace["_resolve_speculative_packed_plan"] = fail
        self.assertEqual(
            namespace["_speculative_verify_target_pairs"](config, object(), ((2, 12),)),
            (),
        )


class TestVerifyWindowStagingWiring(unittest.TestCase):
    def test_bootstrap_presees_shared_role_with_exact_shape_and_union_shapes(self):
        source = BOOTSTRAP_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(BOOTSTRAP_PATH))
        preseed_defs = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_preseed_verify_window_staging"
        ]
        self.assertEqual(len(preseed_defs), 1)
        body = ast.get_source_segment(source, preseed_defs[0])
        self.assertIsNotNone(body)
        self.assertIn('"verify.window_staging"', body)
        self.assertIn("plan_verify_window_staging(", body)
        self.assertIn("config.packed_speculative_shapes", body)
        self.assertIn("config.narrow_packed_speculative_shapes", body)
        self.assertIn("config.cp_sharded_kv_decode_packed_speculative_shapes", body)
        self.assertIn("(1, max_bytes)", body)
        self.assertIn("if shape is not None and shape[1] > max_bytes:", body)
        self.assertIn("if max_bytes > 0:", body)

        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_preseed_verify_window_staging"
        ]
        self.assertEqual(len(calls), 1)
        call_keywords = {kw.arg for kw in calls[0].keywords}
        self.assertTrue({"wide_layers", "narrow_layers", "device"} <= call_keywords)

    def test_decoder_declares_same_shared_role_with_compact_switch(self):
        decoder_source = DECODER_PATH.read_text(encoding="utf-8")
        self.assertIn('"verify.window_staging"', decoder_source)
        self.assertIn('"verify.window_layer_staging"', decoder_source)
        self.assertIn("self._compact_verify_staging = _should_use_compact_verify_staging(", decoder_source)
        self.assertIn("(len(weights.layers), metadata.state_rows.numel(), staged_tokens * 528)", decoder_source)

    def test_role_is_not_preseeded_elsewhere_in_bootstrap(self):
        source = BOOTSTRAP_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(BOOTSTRAP_PATH))
        owners = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                segment = ast.get_source_segment(source, node) or ""
                if '"verify.window_staging"' in segment:
                    owners.append(node.name)
        self.assertEqual(owners, ["_preseed_verify_window_staging"])


if __name__ == "__main__":
    unittest.main()

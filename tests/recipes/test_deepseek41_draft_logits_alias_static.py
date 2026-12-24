# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for aliasing DSpark BF16 draft logits into target logits storage."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hyperflare_recipes.components.dspark_scratch_alias import (  # noqa: E402
    DRAFT_LOGITS_DRAFT_ELEMENT_BYTES,
    DRAFT_LOGITS_ROLE,
    alias_byte_ranges_disjoint,
    draft_logits_alias_matches,
    draft_logits_geometry,
    find_role_key,
    markov_logits_reserved_bytes,
    plan_draft_logits_alias,
    plan_existing_draft_logits_reuse,
)


class DraftLogitsAliasGeometryTests(unittest.TestCase):
    def test_v040_catalog_draft_logits_geometry_exact(self):
        wide_rows, wide_cols = draft_logits_geometry(1280, 1)
        narrow_rows, narrow_cols = draft_logits_geometry(160, 4)
        dcp_rows, dcp_cols = draft_logits_geometry(20, 4)
        self.assertEqual((wide_rows, wide_cols), (1280, 129280))
        self.assertEqual((narrow_rows, narrow_cols), (160, 32320))
        self.assertEqual((dcp_rows, dcp_cols), (20, 32320))
        self.assertEqual(wide_rows * wide_cols * 2, 330_956_800)
        self.assertEqual(narrow_rows * narrow_cols * 2, 10_342_400)
        self.assertEqual(dcp_rows * dcp_cols * 2, 1_292_800)
        self.assertEqual(330_956_800 + 10_342_400 + 1_292_800, 342_592_000)
        self.assertEqual(342_592_000 // 113_920, 3007)
        self.assertEqual(330_956_800 // 113_920, 2905)

    def test_invalid_geometry_fails_closed(self):
        with self.assertRaises(ValueError):
            draft_logits_geometry(0, 1)
        with self.assertRaises(ValueError):
            draft_logits_geometry(1, 0)
        with self.assertRaises(TypeError):
            markov_logits_reserved_bytes(256, enabled=1, markov_columns=129280)

    def test_wide_alias_starts_after_markov_prefix_and_fits_target(self):
        target_bytes = 1536 * 129280 * 4
        self.assertEqual(target_bytes, 794_296_320)
        reserve = markov_logits_reserved_bytes(256, enabled=True, markov_columns=129280)
        self.assertEqual(reserve, 132_382_720)
        plan = plan_draft_logits_alias(
            target_storage_bytes=target_bytes,
            target_storage_offset_bytes=0,
            target_usable_bytes=target_bytes,
            reserved_prefix_bytes=reserve,
            rows=1280,
            columns=129280,
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.start_bytes, 132_382_720)
        self.assertEqual(plan.nbytes, 330_956_800)
        self.assertEqual(plan.end_bytes, 463_339_520)
        self.assertLessEqual(plan.end_bytes, target_bytes)
        self.assertTrue(alias_byte_ranges_disjoint(plan, markov_start_bytes=0))
        self.assertGreaterEqual(plan.start_bytes, plan.reserved_prefix_bytes)

    def test_narrow_and_dcp_alias_without_markov_prefix(self):
        storage_bytes = 1536 * 129280 * 4
        for rows, columns in ((160, 32320), (20, 32320)):
            plan = plan_draft_logits_alias(
                target_storage_bytes=storage_bytes,
                target_storage_offset_bytes=0,
                target_usable_bytes=storage_bytes,
                reserved_prefix_bytes=markov_logits_reserved_bytes(
                    0, enabled=False, markov_columns=129280,
                ),
                rows=rows,
                columns=columns,
            )
            self.assertIsNotNone(plan)
            assert plan is not None
            self.assertEqual(plan.start_bytes, 0)
            self.assertEqual(plan.nbytes, rows * columns * 2)
            self.assertLessEqual(plan.end_bytes, storage_bytes)
            self.assertTrue(alias_byte_ranges_disjoint(plan))

    def test_insufficient_storage_or_unaligned_start_declines_alias(self):
        self.assertIsNone(plan_draft_logits_alias(
            target_storage_bytes=330_956_800,
            target_storage_offset_bytes=0,
            target_usable_bytes=330_956_800,
            reserved_prefix_bytes=4,
            rows=1280,
            columns=129280,
        ))
        self.assertIsNone(plan_draft_logits_alias(
            target_storage_bytes=1 << 30,
            target_storage_offset_bytes=0,
            target_usable_bytes=1 << 30,
            reserved_prefix_bytes=1,
            rows=1,
            columns=1,
        ))
        # A large parent slab must not let the alias escape the target role's own span.
        self.assertIsNone(plan_draft_logits_alias(
            target_storage_bytes=1 << 30,
            target_storage_offset_bytes=0,
            target_usable_bytes=132_382_720 + 330_956_799,
            reserved_prefix_bytes=132_382_720,
            rows=1280,
            columns=129280,
        ))
        plan = plan_draft_logits_alias(
            target_storage_bytes=1 << 30,
            target_storage_offset_bytes=4,
            target_usable_bytes=132_382_720 + 330_956_800,
            reserved_prefix_bytes=132_382_720,
            rows=1280,
            columns=129280,
            draft_element_bytes=DRAFT_LOGITS_DRAFT_ELEMENT_BYTES,
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.start_bytes, 132_382_724)
        self.assertTrue(alias_byte_ranges_disjoint(plan, markov_start_bytes=0))

    def test_live_alias_consumption_check_matches_storage_offset_and_shape(self):
        plan = plan_draft_logits_alias(
            target_storage_bytes=794_296_320,
            target_storage_offset_bytes=0,
            target_usable_bytes=794_296_320,
            reserved_prefix_bytes=132_382_720,
            rows=1280,
            columns=129280,
        )
        assert plan is not None
        kwargs = dict(
            actual_storage_ptr=0x1000,
            actual_storage_offset_elements=132_382_720 // 2,
            actual_shape=(1280, 129280),
            target_storage_ptr=0x1000,
            plan=plan,
        )
        self.assertTrue(draft_logits_alias_matches(**kwargs))
        for broken in (
            {"actual_storage_ptr": 0x2000},
            {"actual_storage_offset_elements": 0},
            {"actual_shape": (160, 32320)},
        ):
            self.assertFalse(draft_logits_alias_matches(**{**kwargs, **broken}))

    def test_role_key_lookup_matches_only_requested_dtype(self):
        class DType:
            def __init__(self, name):
                self.name = name

        fp32, bf16 = DType("fp32"), DType("bf16")
        device, other_device = object(), object()
        examples = {
            (DRAFT_LOGITS_ROLE, fp32, device): object(),
            (DRAFT_LOGITS_ROLE, bf16, other_device): object(),
            ("other", bf16, device): object(),
        }
        self.assertEqual(find_role_key(examples, DRAFT_LOGITS_ROLE, fp32, device),
                         (DRAFT_LOGITS_ROLE, fp32, device))
        self.assertIsNone(find_role_key(examples, DRAFT_LOGITS_ROLE, bf16, device))
        self.assertEqual(find_role_key(examples, DRAFT_LOGITS_ROLE, bf16, other_device),
                         (DRAFT_LOGITS_ROLE, bf16, other_device))
        self.assertIsNone(find_role_key(examples, "missing", fp32, device))

    def test_existing_alias_reuse_is_order_independent_across_wide_narrow_dcp(self):
        storage_bytes = 1536 * 129280 * 4
        wide_plan = plan_draft_logits_alias(
            target_storage_bytes=storage_bytes,
            target_storage_offset_bytes=0,
            target_usable_bytes=storage_bytes,
            reserved_prefix_bytes=markov_logits_reserved_bytes(
                256, enabled=True, markov_columns=129280,
            ),
            rows=1280,
            columns=129280,
        )
        assert wide_plan is not None
        wide_reuse = plan_existing_draft_logits_reuse(
            existing_storage_ptr=0x1000,
            existing_storage_bytes=storage_bytes,
            existing_storage_offset_bytes=wide_plan.start_bytes,
            existing_nbytes=wide_plan.nbytes,
            target_storage_ptr=0x1000,
            target_storage_bytes=storage_bytes,
            target_storage_offset_bytes=0,
            target_usable_bytes=storage_bytes,
            reserved_prefix_bytes=markov_logits_reserved_bytes(
                256, enabled=True, markov_columns=129280,
            ),
            rows=1280,
            columns=129280,
        )
        self.assertIsNotNone(wide_reuse)
        assert wide_reuse is not None
        self.assertEqual(wide_reuse.start_bytes, wide_plan.start_bytes)

        narrow_usable = 512 * 32320 * 4
        narrow_prefix = markov_logits_reserved_bytes(32, enabled=True, markov_columns=129280)
        narrow_reuse = plan_existing_draft_logits_reuse(
            existing_storage_ptr=0x1000,
            existing_storage_bytes=storage_bytes,
            existing_storage_offset_bytes=wide_plan.start_bytes,
            existing_nbytes=wide_plan.nbytes,
            target_storage_ptr=0x1000,
            target_storage_bytes=storage_bytes,
            target_storage_offset_bytes=0,
            target_usable_bytes=narrow_usable,
            reserved_prefix_bytes=narrow_prefix,
            rows=160,
            columns=32320,
        )
        self.assertIsNotNone(narrow_reuse)
        assert narrow_reuse is not None
        self.assertEqual(narrow_reuse.start_bytes, wide_plan.start_bytes)
        self.assertEqual(narrow_reuse.nbytes, 10_342_400)
        self.assertEqual(narrow_reuse.end_bytes, wide_plan.start_bytes + 10_342_400)
        self.assertGreaterEqual(narrow_reuse.start_bytes, narrow_usable)
        self.assertTrue(alias_byte_ranges_disjoint(narrow_reuse, markov_start_bytes=0))

        dcp_usable = 80 * 32320 * 4
        dcp_prefix = markov_logits_reserved_bytes(8, enabled=True, markov_columns=129280)
        dcp_reuse = plan_existing_draft_logits_reuse(
            existing_storage_ptr=0x1000,
            existing_storage_bytes=storage_bytes,
            existing_storage_offset_bytes=wide_plan.start_bytes,
            existing_nbytes=wide_plan.nbytes,
            target_storage_ptr=0x1000,
            target_storage_bytes=storage_bytes,
            target_storage_offset_bytes=0,
            target_usable_bytes=dcp_usable,
            reserved_prefix_bytes=dcp_prefix,
            rows=20,
            columns=32320,
        )
        self.assertIsNotNone(dcp_reuse)
        assert dcp_reuse is not None
        self.assertEqual(dcp_reuse.start_bytes, wide_plan.start_bytes)
        self.assertEqual(dcp_reuse.nbytes, 1_292_800)
        self.assertGreaterEqual(dcp_reuse.start_bytes, dcp_usable)

        narrow_first = plan_draft_logits_alias(
            target_storage_bytes=storage_bytes,
            target_storage_offset_bytes=0,
            target_usable_bytes=narrow_usable,
            reserved_prefix_bytes=narrow_prefix,
            rows=160,
            columns=32320,
        )
        assert narrow_first is not None
        self.assertIsNone(plan_existing_draft_logits_reuse(
            existing_storage_ptr=0x1000,
            existing_storage_bytes=storage_bytes,
            existing_storage_offset_bytes=narrow_first.start_bytes,
            existing_nbytes=narrow_first.nbytes,
            target_storage_ptr=0x1000,
            target_storage_bytes=storage_bytes,
            target_storage_offset_bytes=0,
            target_usable_bytes=storage_bytes,
            reserved_prefix_bytes=markov_logits_reserved_bytes(
                256, enabled=True, markov_columns=129280,
            ),
            rows=1280,
            columns=129280,
        ))

    def test_existing_alias_reuse_rejects_foreign_or_overlapping_views(self):
        storage_bytes = 1536 * 129280 * 4
        base = dict(
            existing_storage_ptr=0x1000,
            existing_storage_bytes=storage_bytes,
            existing_storage_offset_bytes=132_382_720,
            existing_nbytes=330_956_800,
            target_storage_ptr=0x1000,
            target_storage_bytes=storage_bytes,
            target_storage_offset_bytes=0,
            target_usable_bytes=storage_bytes,
            reserved_prefix_bytes=132_382_720,
            rows=1280,
            columns=129280,
        )
        self.assertIsNotNone(plan_existing_draft_logits_reuse(**base))
        self.assertIsNone(plan_existing_draft_logits_reuse(**{**base, "existing_storage_ptr": 0x2000}))
        self.assertIsNone(plan_existing_draft_logits_reuse(**{**base, "existing_storage_offset_bytes": 0}))
        self.assertIsNone(plan_existing_draft_logits_reuse(**{**base, "existing_storage_offset_bytes": 4}))
        self.assertIsNone(plan_existing_draft_logits_reuse(**{**base, "existing_nbytes": 330_956_799}))
        self.assertIsNone(plan_existing_draft_logits_reuse(**{**base, "existing_storage_bytes": 463_339_519}))
        self.assertIsNone(plan_existing_draft_logits_reuse(**{
            **base,
            "target_usable_bytes": 200_000_000,
            "reserved_prefix_bytes": 132_382_720,
        }))
        self.assertIsNone(plan_existing_draft_logits_reuse(**{
            **base,
            "existing_nbytes": 132_382_720,
        }))


class DraftLogitsAliasWiringTests(unittest.TestCase):
    def _tree(self, relative):
        return ast.parse((REPO_ROOT / relative).read_text(encoding="utf-8"))

    def test_speculative_preparation_aliases_only_when_requested(self):
        tree = self._tree("hyperflare_recipes/components/dspark.py")
        spec = next(node for node in tree.body
                    if isinstance(node, ast.ClassDef) and node.name == "SpeculativePreparation")
        init = next(node for node in spec.body
                    if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        arg_names = [arg.arg for arg in (*init.args.posonlyargs, *init.args.args, *init.args.kwonlyargs)]
        self.assertIn("alias_draft_logits", arg_names)
        default = init.args.kw_defaults[[arg.arg for arg in init.args.kwonlyargs].index("alias_draft_logits")]
        self.assertIsInstance(default, ast.Constant)
        self.assertIs(default.value, False)
        source = ast.get_source_segment((REPO_ROOT / "hyperflare_recipes/components/dspark.py").read_text(), init)
        assert source is not None
        self.assertIn("if alias_draft_logits:", source)
        self.assertIn("_alias_draft_logits_examples(", source)
        self.assertIn('scratch_kwargs["examples"] = aliased', source)
        self.assertIn("did not consume the seeded BF16 scratch.local_logits", source)
        self.assertIn("draft_logits_alias_matches(", source)
        helper = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_alias_draft_logits_examples"
        )
        helper_source = ast.get_source_segment((REPO_ROOT / "hyperflare_recipes/components/dspark.py").read_text(), helper)
        assert helper_source is not None
        for required in (
            "plan_draft_logits_alias(",
            "plan_existing_draft_logits_reuse(",
            "markov_logits_reserved_bytes(",
            "draft_logits_geometry(",
            "find_role_key(",
            "cleaned.pop(bf16_key, None)",
            "return examples, (existing_storage, reuse_plan), None",
            "torch.empty(0, dtype=torch.bfloat16, device=device).set_(",
            "plan.start_bytes // DRAFT_LOGITS_DRAFT_ELEMENT_BYTES",
            "(DRAFT_LOGITS_ROLE, torch.bfloat16, target.device)",
        ):
            self.assertIn(required, helper_source)

    def test_bootstrap_gates_alias_to_dspark_split_packed_verification(self):
        path = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assignments = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "alias_draft_logits"
        ]
        self.assertEqual(len(assignments), 1)
        gate = ast.get_source_segment(path.read_text(encoding="utf-8"), assignments[0].value)
        assert gate is not None
        self.assertIn("not config.is_dfly2", gate)
        self.assertIn('config.speculative_schedule == "split"', gate)
        self.assertIn("config.packed_verification", gate)
        calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "SpeculativePreparation":
                calls.append({kw.arg: ast.get_source_segment(path.read_text(encoding="utf-8"), kw.value)
                              for kw in node.keywords if kw.arg is not None})
        self.assertEqual(len(calls), 3)
        for call in calls:
            self.assertEqual(call.get("alias_draft_logits"), "alias_draft_logits")


if __name__ == "__main__":
    unittest.main()

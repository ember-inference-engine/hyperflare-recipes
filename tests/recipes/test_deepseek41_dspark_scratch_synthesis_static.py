# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib synthesis proofs for consolidated DSpark scratch reuse (#67+#68+#69).

Verifies:
1. Strict zero-retention of declaration scratch on PreparedContext across
   bootstrap examples.clear() / session.tune() (never pinning dp_ep.routed or
   a #64 192 MiB parent slab, and never repopulating a cleared examples dict in
   _finalize_overlap).
2. Storage-disjoint graph-local allocations in PreparedContext.start_prepare /
   start_prepare_main so @torch.library.custom_op(..., mutates_args=...) never
   receives aliased #67/#68 declaration views.
3. Shared-examples Markov-prefix conflict guard in dspark_scratch_alias and
   _alias_draft_logits_examples (preventing an earlier offset-0 BF16 alias from
   overlapping live FP32 Markov logits when a shared examples dict is reused).
4. Unified reclaim accounting across routed context (#67), fallback packing
   (#68), and split draft logits aliasing (#69).
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hyperflare_recipes.components.dspark_context_layout import (  # noqa: E402
    context_scratch_layout,
    context_scratch_reuses_routed,
    context_scratch_unique_elements,
)
from hyperflare_recipes.components.dspark_scratch_alias import (  # noqa: E402
    DRAFT_LOGITS_DRAFT_ELEMENT_BYTES,
    DRAFT_LOGITS_ROLE,
    draft_logits_geometry,
    existing_draft_logits_overlaps_markov,
    markov_logits_reserved_bytes,
    plan_draft_logits_alias,
    sync_non_logits_examples,
)
from hyperflare_recipes.components.dspark_scratch_layout import (  # noqa: E402
    plan_context_scratch,
)

DSPARK_PATH = REPO_ROOT / "hyperflare_recipes/components/dspark.py"


class DSparkScratchSynthesisContractsTests(unittest.TestCase):
    def _dspark_ast(self) -> tuple[str, ast.Module]:
        src = DSPARK_PATH.read_text(encoding="utf-8")
        return src, ast.parse(src, filename=str(DSPARK_PATH))

    def test_prepared_context_retains_zero_declaration_tensors_across_clear_and_tune(
        self,
    ) -> None:
        src, tree = self._dspark_ast()
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "PreparedContext"
        )
        cls_src = ast.get_source_segment(src, cls)
        assert cls_src is not None

        # Never pin declaration tensors or the examples dict on PreparedContext:
        # doing so pins dp_ep.routed (up to 192 MiB with #64) past
        # bootstrap.py examples.clear() and into session.tune().
        self_attrs = {
            node.attr
            for node in ast.walk(cls)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        }
        for forbidden_attr in (
            "_examples",
            "_overlap_buffers",
            "_local_projected",
            "_normalized_all",
            "_main_workspace",
            "_overlap_workspace",
        ):
            self.assertNotIn(forbidden_attr, self_attrs)

        # _finalize_overlap computes byte sizes only; it must never allocate
        # tensors or repopulate a cleared examples dict during session.tune().
        finalize_fn = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "_finalize_overlap"
        )
        finalize_src = ast.get_source_segment(src, finalize_fn)
        assert finalize_src is not None
        self.assertNotIn("declaration_tensor", finalize_src)
        self.assertNotIn("torch.empty", finalize_src)

    def test_overlap_custom_ops_receive_fresh_storage_disjoint_graph_buffers(
        self,
    ) -> None:
        src, tree = self._dspark_ast()
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "PreparedContext"
        )
        start_fn = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "start_prepare"
        )
        start_main_fn = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "start_prepare_main"
        )
        start_src = ast.get_source_segment(src, start_fn)
        start_main_src = ast.get_source_segment(src, start_main_fn)
        assert start_src is not None and start_main_src is not None

        # Passing #67/#68 aliased declaration views into custom_op(..., mutates_args=("buffers", ...))
        # violates FunctionalTensor / custom_op non-aliasing. Fresh torch.empty()
        # inside graph capture stays storage-disjoint and graph-pool-managed.
        self.assertIn(
            "buffers = [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in self._overlap_buffer_layouts]",
            start_src,
        )
        self.assertIn(
            "workspace_buf = torch.empty((self._overlap_workspace_nbytes,), dtype=torch.uint8, device=device)",
            start_src,
        )
        self.assertIn("normalized_all = torch.empty(", start_src)
        self.assertIn(
            "local_projected = torch.empty(shape, dtype=dtype, device=device)",
            start_main_src,
        )
        self.assertIn(
            "workspace_buf = torch.empty((self._main_workspace_nbytes,), dtype=torch.uint8, device=device)",
            start_main_src,
        )

    def test_shared_examples_markov_prefix_overlap_detection_and_offset_safety(
        self,
    ) -> None:
        reserve = markov_logits_reserved_bytes(
            256, enabled=True, markov_columns=129280
        )
        self.assertEqual(reserve, 132_382_720)
        draft_nbytes = 1280 * 129280 * DRAFT_LOGITS_DRAFT_ELEMENT_BYTES

        # 1. Pre-seeded BF16 alias at offset 0 of same target storage conflicts with Markov prefix.
        self.assertTrue(
            existing_draft_logits_overlaps_markov(
                existing_storage_ptr=0xABCD,
                existing_storage_offset_bytes=0,
                existing_nbytes=draft_nbytes,
                target_storage_ptr=0xABCD,
                target_storage_offset_bytes=0,
                reserved_prefix_bytes=reserve,
            )
        )

        # 2. Pre-seeded BF16 alias starting strictly at or after reserved_prefix_bytes is safe.
        self.assertFalse(
            existing_draft_logits_overlaps_markov(
                existing_storage_ptr=0xABCD,
                existing_storage_offset_bytes=reserve,
                existing_nbytes=draft_nbytes,
                target_storage_ptr=0xABCD,
                target_storage_offset_bytes=0,
                reserved_prefix_bytes=reserve,
            )
        )

        # 3. Non-zero target_storage_offset_bytes (e.g., composed with an overlay slab).
        target_off = 64 * 1024 * 1024
        # Ends at target_off -> strictly before Markov prefix [target_off, target_off + reserve).
        self.assertFalse(
            existing_draft_logits_overlaps_markov(
                existing_storage_ptr=0xABCD,
                existing_storage_offset_bytes=0,
                existing_nbytes=target_off,
                target_storage_ptr=0xABCD,
                target_storage_offset_bytes=target_off,
                reserved_prefix_bytes=reserve,
            )
        )
        # Crosses into [target_off, target_off + reserve) by 2 bytes -> conflict!
        self.assertTrue(
            existing_draft_logits_overlaps_markov(
                existing_storage_ptr=0xABCD,
                existing_storage_offset_bytes=target_off + reserve - 2,
                existing_nbytes=draft_nbytes,
                target_storage_ptr=0xABCD,
                target_storage_offset_bytes=target_off,
                reserved_prefix_bytes=reserve,
            )
        )

        # 4. Different storage pointer or disabled Markov never conflicts.
        self.assertFalse(
            existing_draft_logits_overlaps_markov(
                existing_storage_ptr=0x1111,
                existing_storage_offset_bytes=0,
                existing_nbytes=draft_nbytes,
                target_storage_ptr=0x2222,
                target_storage_offset_bytes=0,
                reserved_prefix_bytes=reserve,
            )
        )
        self.assertFalse(
            existing_draft_logits_overlaps_markov(
                existing_storage_ptr=0xABCD,
                existing_storage_offset_bytes=0,
                existing_nbytes=draft_nbytes,
                target_storage_ptr=0xABCD,
                target_storage_offset_bytes=0,
                reserved_prefix_bytes=0,
            )
        )

        # 5. Verify _alias_draft_logits_examples wires plan_existing_draft_logits_reuse,
        # checks live consumption on reused aliases, and avoids mutating caller dict.
        src, tree = self._dspark_ast()
        helper = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_alias_draft_logits_examples"
        )
        helper_src = ast.get_source_segment(src, helper)
        assert helper_src is not None
        self.assertIn("plan_existing_draft_logits_reuse(", helper_src)
        self.assertIn("return examples, (existing_storage, reuse_plan), None", helper_src)
        self.assertIn("cleaned.pop(bf16_key, None)", helper_src)
        self.assertIn("out_examples = {} if examples is None else dict(examples)", helper_src)

    def test_shared_examples_syncs_non_logits_roles_across_owners_without_leaking_bf16_alias(
        self,
    ) -> None:
        # Composition with #59: two owners (e.g. wide + narrow/DCP) share one
        # caller_examples dict. Owner 1 aliases draft logits in a private copy
        # and allocates a previously absent non-logits role + grows an existing
        # non-logits role; Owner 2 must see both non-logits roles in the shared
        # dict while the BF16 draft-logits alias stays isolated.
        residual_key = ("scratch.residual", "bf16", "cuda:0")
        router_key = ("scratch.router_logits.128", "fp32", "cuda:0")
        bf16_logits_key = (DRAFT_LOGITS_ROLE, "bf16", "cuda:0")
        fp32_logits_key = (DRAFT_LOGITS_ROLE, "fp32", "cuda:0")

        old_residual = object()
        grown_residual = object()
        new_router = object()
        target_fp32 = object()
        owner1_alias = object()
        owner2_fallback_logits = object()

        shared_examples = {
            residual_key: old_residual,
            fp32_logits_key: target_fp32,
        }

        # Owner 1 (alias path): private copy gets isolated bf16 alias, grows
        # residual, and allocates previously absent router_logits.
        pre1 = dict(shared_examples)
        aliased1 = dict(shared_examples)
        aliased1[bf16_logits_key] = owner1_alias
        aliased1[residual_key] = grown_residual
        aliased1[router_key] = new_router
        sync_non_logits_examples(
            shared_examples,
            aliased1,
            pre_snapshot=pre1,
            isolated_key=bf16_logits_key,
        )
        self.assertIs(shared_examples[residual_key], grown_residual)
        self.assertIs(shared_examples[router_key], new_router)
        self.assertIs(shared_examples[fp32_logits_key], target_fp32)
        self.assertNotIn(bf16_logits_key, shared_examples)

        # Owner 2 (conflicting-prefix fallback path): pre-seeded bf16 key is
        # popped from private copy so Owner 2 allocates fresh bf16 logits AND a
        # second absent non-logits role; shared dict keeps the original bf16
        # entry untouched while accumulating the new non-logits role.
        prior_bf16 = object()
        extra_key = ("scratch.attention.out", "bf16", "cuda:0")
        extra_buf = object()
        shared_examples[bf16_logits_key] = prior_bf16
        pre2 = dict(shared_examples)
        cleaned2 = dict(shared_examples)
        cleaned2.pop(bf16_logits_key)
        cleaned2[bf16_logits_key] = owner2_fallback_logits
        cleaned2[extra_key] = extra_buf
        sync_non_logits_examples(
            shared_examples,
            cleaned2,
            pre_snapshot=pre2,
            isolated_key=bf16_logits_key,
        )
        self.assertIs(shared_examples[bf16_logits_key], prior_bf16)
        self.assertIs(shared_examples[extra_key], extra_buf)
        self.assertIs(shared_examples[router_key], new_router)

        # Verify dspark.py wires sync_non_logits_examples right after Scratch.allocate.
        src, tree = self._dspark_ast()
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "SpeculativePreparation"
        )
        init_fn = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        init_src = ast.get_source_segment(src, init_fn)
        assert init_src is not None
        self.assertIn("sync_non_logits_examples(", init_src)
        self.assertIn("isolated_key=isolated_logits_key", init_src)

    def test_combined_v040_declaration_reclaim_budget_exact(self) -> None:
        # #67 wide context routed reuse: packed unique span is 40 MiB
        # (projected+main; kv/normalized alias the projected suffix), not the
        # conservative disjoint 48 MiB. The routed reuse threshold must match
        # the actual fallback plan's unique_elements exactly.
        ctx_layout = context_scratch_layout(2048, 5120, 3)
        fallback_wide = plan_context_scratch(2048, 5120, 512 * 3)
        fallback_narrow = plan_context_scratch(1024, 5120, 512 * 3, local_hidden=1280)
        self.assertEqual(
            context_scratch_unique_elements(2048, 5120, 3),
            fallback_wide.unique_elements,
        )
        self.assertEqual(
            context_scratch_unique_elements(1024, 5120, 3, local_hidden=1280),
            fallback_narrow.unique_elements,
        )
        self.assertEqual(fallback_wide.unique_elements, 2 * 2048 * 5120)
        self.assertTrue(context_scratch_reuses_routed(
            2048, 5120, 3, fallback_wide.unique_elements,
        ))
        self.assertFalse(context_scratch_reuses_routed(
            2048, 5120, 3, fallback_wide.unique_elements - 1,
        ))
        self.assertTrue(context_scratch_reuses_routed(2048, 5120, 3, 16384 * 5120))
        routed_reclaim = fallback_wide.unique_elements * 2
        self.assertEqual(routed_reclaim, 40 * (1 << 20))
        self.assertEqual(routed_reclaim, 41_943_040)
        self.assertEqual(ctx_layout.total_elements * 2, 50_331_648)

        # #68 fallback packing when routed slab absent: 8 MiB wide, 6.5 MiB narrow sharded.
        self.assertEqual(fallback_wide.saved_bytes, 8_388_608)
        self.assertEqual(fallback_narrow.saved_bytes, (1536 + 512 + 1280) * 1024 * 2)

        # #69 split draft logits alias — check BOTH:
        # (a) depth-5 conditional (block_size=5 / split_speculative_drafts=5, e.g. with #48):
        #     wide C256 (1280) + narrow C32 (160) + DCP C4 (20) = 326.7 MiB (3,007 KV pages).
        # (b) depth-7 standalone on main (draft_tokens=7, block_size=None):
        #     wide C256 (1792) + narrow C32 (224) + DCP C4 (28) = 457.4 MiB (4,210 KV pages).
        # Use each catalog's exact FP32 target local_logits storage size.
        def catalog_reclaim(depth: int) -> int:
            total = 0
            for batch_cap, world, markov in ((256, 1, True), (32, 4, False), (4, 4, False)):
                rows, cols = draft_logits_geometry(batch_cap * depth, world)
                target_rows = batch_cap * (depth + 1)
                target_bytes = target_rows * cols * 4
                plan = plan_draft_logits_alias(
                    target_storage_bytes=target_bytes,
                    target_storage_offset_bytes=0,
                    target_usable_bytes=target_bytes,
                    reserved_prefix_bytes=markov_logits_reserved_bytes(
                        batch_cap if markov else 0, enabled=markov, markov_columns=cols
                    ),
                    rows=rows,
                    columns=cols,
                )
                assert plan is not None
                total += plan.nbytes
            return total

        depth5_logits = catalog_reclaim(5)
        self.assertEqual(depth5_logits, 342_592_000)
        self.assertEqual(routed_reclaim + depth5_logits, 384_535_040)
        self.assertEqual((routed_reclaim + depth5_logits) // 113_920, 3375)

        depth7_logits = catalog_reclaim(7)
        self.assertEqual(depth7_logits, 479_628_800)
        self.assertEqual(routed_reclaim + depth7_logits, 521_571_840)
        self.assertEqual((routed_reclaim + depth7_logits) // 113_920, 4578)

        # Mixed case (depth-7 draft with depth-5 target 1536 rows on wide C256) also fits:
        rows7, cols1 = draft_logits_geometry(256 * 7, 1)
        mixed_plan = plan_draft_logits_alias(
            target_storage_bytes=1536 * cols1 * 4,
            target_storage_offset_bytes=0,
            target_usable_bytes=1536 * cols1 * 4,
            reserved_prefix_bytes=markov_logits_reserved_bytes(
                256, enabled=True, markov_columns=cols1
            ),
            rows=rows7,
            columns=cols1,
        )
        assert mixed_plan is not None
        self.assertEqual(mixed_plan.nbytes, 463_339_520)


if __name__ == "__main__":
    unittest.main()

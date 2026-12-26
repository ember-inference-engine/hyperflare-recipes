# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs that draft scratch omits unused attention selector/indexer roles."""

from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path
import sys
import unittest


RECIPE_DIR = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes" / "deepseek41"
OVERLAY_TEST = Path(__file__).with_name("test_deepseek41_attention_logits_overlay_static.py")

_SKIPPED_ROLES = frozenset(
    {
        "attn.selected",
        "attn.candidates",
        "attn.candidate_counts",
        "attn.index_query",
        "attn.index_weights",
        "attn.index_keys",
        "attn.normalized_keys",
    }
)


def _load_overlay_test():
    spec = importlib.util.spec_from_file_location(
        "deepseek41_overlay_static_test_for_draft_indexer", OVERLAY_TEST
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_overlay_test = _load_overlay_test()


def _prod_scratch_env():
    return _overlay_test._build_production_scratch_env()


class TestDraftAttentionIndexerScratch(unittest.TestCase):
    def test_indexer_role_set_and_draft_class_flags(self):
        _, AttentionScratch, Scratch, DraftScratch, _ = _prod_scratch_env()
        self.assertEqual(AttentionScratch.ATTENTION_INDEXER_ROLES, _SKIPPED_ROLES)
        self.assertIs(Scratch._include_attention_indexer, True)
        self.assertIs(DraftScratch._include_attention_indexer, False)
        # declaration_specs remains the literal 13-role contract consumed by the
        # overlay AST parity test; the draft gate is applied in allocate().
        specs = AttentionScratch.declaration_specs(1792, 1, "cpu", candidate_tokens=1)
        self.assertEqual(len(specs), 13)
        self.assertEqual(
            {role for role, _, _, _ in specs},
            _SKIPPED_ROLES
            | {
                "attn.projected",
                "attn.query_low",
                "attn.query",
                "attn.window_values",
                "attn.attended",
                "attn.output",
            },
        )

    def test_draft_indexer_bytes_at_1792_rows(self):
        _, AttentionScratch, _, _, _ = _prod_scratch_env()
        specs = AttentionScratch.declaration_specs(1792, 1, "cpu", candidate_tokens=1)
        skipped = {
            role: math.prod(shape) * dtype.itemsize * 1
            for role, shape, dtype, _ in specs
            if role in _SKIPPED_ROLES
        }
        self.assertEqual(skipped["attn.index_query"], 14_680_064)  # 14.00 MiB
        self.assertEqual(skipped["attn.selected"], 3_670_016)  # 3.50 MiB
        self.assertEqual(skipped["attn.index_weights"], 114_688)
        self.assertEqual(skipped["attn.index_keys"], 458_752)
        self.assertEqual(skipped["attn.normalized_keys"], 458_752)
        self.assertEqual(skipped["attn.candidates"], 65_536)
        self.assertEqual(skipped["attn.candidate_counts"], 4)
        self.assertEqual(sum(skipped.values()), 19_447_812)
        self.assertAlmostEqual(sum(skipped.values()) / (1024 * 1024), 18.546878814697266)
        full_bytes = sum(
            math.prod(shape) * dtype.itemsize
            for _, shape, dtype, _ in specs
        )
        kept_bytes = full_bytes - sum(skipped.values())
        self.assertGreater(kept_bytes, 0)
        self.assertEqual(kept_bytes + 19_447_812, full_bytes)

    def test_draft_allocation_returns_zero_extent_indexer_placeholders(self):
        fake_torch, AttentionScratch, Scratch, DraftScratch, _ = _prod_scratch_env()
        draft = DraftScratch.allocate(
            16, 16, 1, "cpu", candidate_tokens=1, full_logits_rows=0
        )
        expected_zero_shapes = {
            "selected": (0, 512),
            "candidates": (0, 16384),
            "candidate_counts": (0,),
            "index_query": (0, 32, 128),
            "index_weights": (0, 32),
            "index_keys": (0, 128),
            "normalized_keys": (0, 128),
        }
        for field, shape in expected_zero_shapes.items():
            tensor = getattr(draft.attention, field)
            self.assertEqual(tuple(tensor.shape), shape, field)
            self.assertEqual(tensor.nbytes, 0, field)
        self.assertEqual(tuple(draft.attention.projected.shape), (16, 1792))
        self.assertEqual(tuple(draft.attention.query.shape), (16, 64, 512))

        # Rows slicing keeps the zero-extent fields usable through the dataclass contract.
        sliced = draft.rows(8, 8)
        self.assertIsInstance(sliced, DraftScratch)
        self.assertEqual(tuple(sliced.attention.index_query.shape), (0, 32, 128))
        self.assertEqual(tuple(sliced.attention.selected.shape), (0, 512))
        self.assertEqual(tuple(sliced.attention.projected.shape), (8, 1792))

        # Target scratch keeps the full 13-role allocation by default.
        target = Scratch.allocate(
            16, 16, 1, "cpu", candidate_tokens=1, full_logits_rows=0
        )
        self.assertEqual(tuple(target.attention.index_query.shape), (16, 32, 128))
        self.assertEqual(tuple(target.attention.selected.shape), (16, 512))
        self.assertEqual(tuple(target.attention.candidates.shape), (1, 16384))
        self.assertNotEqual(draft.attention.index_query.nbytes, target.attention.index_query.nbytes)

        # Direct AttentionScratch.allocate keeps legacy default behavior and can
        # explicitly opt out without changing declaration_specs.
        legacy = AttentionScratch.allocate(16, 1, "cpu", candidate_tokens=1)
        self.assertEqual(tuple(legacy.index_query.shape), (16, 32, 128))
        omitted = AttentionScratch.allocate(
            16, 1, "cpu", candidate_tokens=1, include_indexer=False
        )
        self.assertEqual(tuple(omitted.index_query.shape), (0, 32, 128))
        self.assertEqual(omitted.index_query.nbytes, 0)
        self.assertEqual(omitted.selected.raw_bytes(), b"")
        self.assertEqual(tuple(legacy.projected.shape), tuple(omitted.projected.shape))

    def test_draft_fresh_examples_catalog_has_no_indexer_declarations(self):
        fake_torch, _, Scratch, DraftScratch, _ = _prod_scratch_env()
        dev = fake_torch.device("cpu")
        examples: dict = {}
        draft = DraftScratch.allocate(
            16, 16, 1, "cpu", candidate_tokens=1, full_logits_rows=0, examples=examples
        )
        roles_registered = {
            key[0] for key in examples if isinstance(key, tuple) and len(key) == 3
        }
        self.assertTrue(roles_registered)
        self.assertEqual(roles_registered & _SKIPPED_ROLES, set())
        self.assertIn("attn.projected", roles_registered)
        self.assertIn("attn.query", roles_registered)
        slab_key = ("scratch.attention_logits_overlay.bfloat16", fake_torch.uint8, dev)
        self.assertIn(slab_key, examples)
        slab_ptr = examples[slab_key].untyped_storage().data_ptr()
        self.assertEqual(draft.attention.query.untyped_storage().data_ptr(), slab_ptr)
        self.assertEqual(draft.attention.index_query.nbytes, 0)
        self.assertEqual(draft.attention.selected.nbytes, 0)
        # An existing target catalog allocation is not mutated by draft
        # allocation: the draft fields become zero-extent placeholders and the
        # target's registered view stays intact.
        target_examples: dict = {}
        target = Scratch.allocate(
            16, 16, 1, "cpu", candidate_tokens=1, full_logits_rows=0, examples=target_examples
        )
        target_ptr = target.attention.index_query.untyped_storage().data_ptr()
        draft_alias = DraftScratch.allocate(
            16, 16, 1, "cpu", candidate_tokens=1, full_logits_rows=0,
            examples=target_examples,
        )
        self.assertEqual(draft_alias.attention.index_query.nbytes, 0)
        self.assertEqual(
            target_examples[("attn.index_query", fake_torch.bfloat16, dev)]
            .untyped_storage()
            .data_ptr(),
            target_ptr,
        )

    def test_actual_overlay_slab_savings_bound_by_logits_phase(self):
        """Distinguish omitted role bytes from realized peak slab reduction."""
        _, AttentionScratch, _, _, _ = _prod_scratch_env()
        overlay_mod = _overlay_test.overlay_mod
        shard_cls = _overlay_test._FakeShard
        tokens = 1792
        hashed_roles = {
            "attn.index_query",
            "attn.index_weights",
            "attn.index_keys",
            "attn.normalized_keys",
        }
        dedicated_roles = {
            "attn.selected",
            "attn.candidates",
            "attn.candidate_counts",
        }
        specs = AttentionScratch.declaration_specs(
            tokens, 1, "cpu", candidate_tokens=1
        )
        dedicated_bytes = sum(
            math.prod(shape) * dtype.itemsize
            for role, shape, dtype, _ in specs
            if role in dedicated_roles
        )
        self.assertEqual(dedicated_bytes, 3_735_556)  # 3.5625 MiB, always separate
        overlaid_bytes = sum(
            math.prod(shape) * dtype.itemsize
            for role, shape, dtype, _ in specs
            if role in hashed_roles
        )
        self.assertEqual(overlaid_bytes, 15_712_256)  # 14.984375 MiB inside slab
        self.assertEqual(dedicated_bytes + overlaid_bytes, 19_447_812)

        for world in (1, 2, 4, 8, 16):
            shard = shard_cls(0, world)
            first, last = shard.padded_partition(129280, alignment=64)
            vocabulary = last - first
            head_first, head_last = shard.padded_partition(8)
            heads = (head_last - head_first) * 8
            world_specs = AttentionScratch.declaration_specs(
                tokens, world, "cpu", candidate_tokens=1
            )
            full_entries = tuple(
                (role, math.prod(shape) * dtype.itemsize)
                for role, shape, dtype, _ in world_specs
                if role not in dedicated_roles
            )
            retained_entries = tuple(
                (role, size) for role, size in full_entries if role not in hashed_roles
            )
            self.assertEqual(
                sum(size for _, size in full_entries),
                sum(
                    size
                    for role, size in overlay_mod.deepseek41_attention_working_entries(
                        tokens, heads
                    )
                ),
            )
            for full_rows in (0, tokens):
                logits = overlay_mod.deepseek41_logits_entries(
                    tokens,
                    vocabulary,
                    full_logits_rows=full_rows,
                    full_vocabulary=129280,
                    logits_dtype="bfloat16",
                )
                old_slab = overlay_mod.plan_overlay(full_entries, logits).slab_bytes
                new_slab = overlay_mod.plan_overlay(retained_entries, logits).slab_bytes
                expected_slab_delta = (
                    overlaid_bytes
                    if full_rows == 0 and world >= 8
                    else 0
                )
                self.assertEqual(old_slab - new_slab, expected_slab_delta, (world, full_rows))
                self.assertEqual(
                    dedicated_bytes + (old_slab - new_slab),
                    19_447_812 if expected_slab_delta else 3_735_556,
                )

    def test_external_alias_no_overlay_path_realizes_full_role_savings(self):
        """A no-overlay external local-logits alias saves all omitted role bytes."""
        fake_torch, AttentionScratch, _, DraftScratch, _ = _prod_scratch_env()
        dev = fake_torch.device("cpu")
        shard = _overlay_test._FakeShard(0, 4)
        first, last = shard.padded_partition(129280, alignment=64)
        vocabulary = last - first
        external = fake_torch.zeros(
            (16, vocabulary), dtype=fake_torch.bfloat16, device="cpu"
        )
        external_ptr = external.untyped_storage().data_ptr()
        examples = {("scratch.local_logits", fake_torch.bfloat16, dev): external}
        draft = DraftScratch.allocate(
            16, 16, 4, "cpu", candidate_tokens=1, full_logits_rows=0, examples=examples
        )
        self.assertNotIn(
            ("scratch.attention_logits_overlay.bfloat16", fake_torch.uint8, dev),
            examples,
        )
        self.assertEqual(draft.local_logits.untyped_storage().data_ptr(), external_ptr)
        registered = {
            key[0] for key in examples if isinstance(key, tuple) and len(key) == 3
        }
        self.assertEqual(registered & _SKIPPED_ROLES, set())

        specs = AttentionScratch.declaration_specs(
            16, 4, "cpu", candidate_tokens=1
        )
        baseline_bytes = sum(
            math.prod(shape) * dtype.itemsize
            for _, shape, dtype, _ in specs
        )
        retained_bytes = sum(
            math.prod(shape) * dtype.itemsize
            for role, shape, dtype, _ in specs
            if role not in _SKIPPED_ROLES
        )
        fields = (
            "projected",
            "query_low",
            "query",
            "window_values",
            "attended",
            "output",
            "selected",
            "candidates",
            "candidate_counts",
            "index_query",
            "index_weights",
            "index_keys",
            "normalized_keys",
        )
        head_attention_bytes = sum(
            getattr(draft.attention, field).nbytes for field in fields
        )
        self.assertEqual(head_attention_bytes, retained_bytes)
        self.assertEqual(baseline_bytes - head_attention_bytes, 238_596)

    def test_existing_declaration_does_not_alias_across_device_indices(self):
        fake_torch, AttentionScratch, _, _, _ = _prod_scratch_env()
        existing = fake_torch.zeros(
            (16, 32, 128),
            dtype=fake_torch.bfloat16,
            device=fake_torch.device("cuda", 1),
        )
        examples = {
            (
                "attn.index_query",
                fake_torch.bfloat16,
                fake_torch.device("cuda", 1),
            ): existing
        }
        omitted = AttentionScratch.allocate(
            16,
            1,
            fake_torch.device("cuda", 0),
            candidate_tokens=1,
            examples=examples,
            include_indexer=False,
        )
        self.assertEqual(omitted.index_query.nbytes, 0)
        self.assertGreater(existing.nbytes, 0)

    def _load_resolve_mla_indexed_indices(self, fake_torch):
        source = (RECIPE_DIR / "attention.py").read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(RECIPE_DIR / "attention.py"))
        fn_node = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_resolve_mla_indexed_indices"
        )
        fake_torch.full = lambda shape, fill_value, *, dtype, device: fake_torch.zeros(
            shape, dtype=dtype, device=device
        ).fill_(fill_value)
        ns = {
            "torch": fake_torch,
            "declaration_tensor": _overlay_test._fake_declaration_tensor,
        }
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, str(RECIPE_DIR / "attention.py"), "exec"), ns)
        return tree, ns["_resolve_mla_indexed_indices"]

    def test_dfly_indexed_draft_reuses_shared_selected_declaration_template(self):
        fake_torch, _, Scratch, DraftScratch, _ = _prod_scratch_env()
        _, resolve_indexed = self._load_resolve_mla_indexed_indices(fake_torch)
        dev = fake_torch.device("cuda", 0)
        examples = {}

        # Target decoder registers attn.selected in shared examples; DFly2 draft
        # uses DraftScratch whose selected is a 0-row placeholder.
        target = Scratch.allocate(
            64, 64, 1, dev, candidate_tokens=1, full_logits_rows=0, examples=examples
        )
        draft = DraftScratch.allocate(
            24, 24, 1, dev, candidate_tokens=1, full_logits_rows=0, examples=examples
        )
        self.assertEqual(tuple(draft.attention.selected.shape), (0, 512))
        target_selected_ptr = target.attention.selected.untyped_storage().data_ptr()

        resolved = resolve_indexed(
            draft.attention.selected,
            24,
            dfly_indexed=True,
            examples=examples,
            device=dev,
        )
        self.assertEqual(tuple(resolved.shape), (24, 512))
        self.assertEqual(resolved.dtype, fake_torch.int32)
        self.assertEqual(resolved.untyped_storage().data_ptr(), target_selected_ptr)
        self.assertEqual(tuple(draft.attention.selected.shape), (0, 512))

        # Standalone DFly2 draft with empty examples allocates a prepare-only
        # declaration entry; examples=None falls back to a standalone tensor.
        fresh_examples = {}
        resolved_fresh = resolve_indexed(
            draft.attention.selected,
            12,
            dfly_indexed=True,
            examples=fresh_examples,
            device=dev,
        )
        self.assertEqual(tuple(resolved_fresh.shape), (12, 512))
        self.assertIn(("attn.selected", fake_torch.int32, dev), fresh_examples)

        resolved_no_examples = resolve_indexed(
            draft.attention.selected,
            12,
            dfly_indexed=True,
            examples=None,
            device=dev,
        )
        self.assertEqual(tuple(resolved_no_examples.shape), (12, 512))
        self.assertEqual(resolved_no_examples.dtype, fake_torch.int32)

    def test_non_dfly_indexed_preserves_direct_slice_and_ast_wiring(self):
        fake_torch, _, Scratch, DraftScratch, _ = _prod_scratch_env()
        tree, resolve_indexed = self._load_resolve_mla_indexed_indices(fake_torch)
        dev = fake_torch.device("cpu")
        examples = {}
        draft = DraftScratch.allocate(
            16, 16, 1, dev, candidate_tokens=1, full_logits_rows=0
        )
        # Non-DFly2 callers keep the direct slice (never silently mask a broken
        # target scratch or register attn.selected in examples).
        direct = resolve_indexed(
            draft.attention.selected,
            16,
            dfly_indexed=False,
            examples=examples,
            device=dev,
        )
        self.assertEqual(tuple(direct.shape), (0, 512))
        self.assertEqual(examples, {})

        # Non-zero scratch.selected is sliced directly even when dfly_indexed=True.
        full = Scratch.allocate(16, 16, 1, dev, candidate_tokens=1, full_logits_rows=0)
        sliced = resolve_indexed(
            full.attention.selected,
            8,
            dfly_indexed=True,
            examples=examples,
            device=dev,
        )
        self.assertEqual(tuple(sliced.shape), (8, 512))
        self.assertEqual(
            sliced.untyped_storage().data_ptr(),
            full.attention.selected.untyped_storage().data_ptr(),
        )
        self.assertEqual(examples, {})

        # Verify PreparedAttention.__init__ wires _resolve_mla_indexed_indices
        # into the indexed dict passed to PreparedCompressedMLA.
        pa_cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "PreparedAttention"
        )
        init_fn = next(
            node
            for node in pa_cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        calls = [
            node
            for node in ast.walk(init_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_resolve_mla_indexed_indices"
        ]
        self.assertEqual(len(calls), 1)
        kw_names = {kw.arg for kw in calls[0].keywords}
        self.assertEqual(kw_names, {"dfly_indexed", "examples", "device"})


if __name__ == "__main__":
    unittest.main()

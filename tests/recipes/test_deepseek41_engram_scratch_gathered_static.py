# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA Corporation
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs for the Engram gathered scratch declaration decision."""

import ast
from dataclasses import dataclass, field
import importlib.util
import math
from pathlib import Path
import sys
import unittest

RECIPE_DIR = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes" / "deepseek41"
DECODER = RECIPE_DIR / "decoder.py"
ENGRAM = RECIPE_DIR / "engram.py"
BOOTSTRAP = RECIPE_DIR / "bootstrap.py"


def _load_planner():
    spec = importlib.util.spec_from_file_location(
        "deepseek41_engram_scratch_plan_test_module", RECIPE_DIR / "engram_scratch_plan.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_planner = _load_planner()
tables_compact_lookup = _planner.tables_compact_lookup
engram_scratch_needs_gathered = _planner.engram_scratch_needs_gathered
engram_scratch_needs_gathered_for = _planner.engram_scratch_needs_gathered_for


class _Hashes:
    def __init__(self, width):
        self.shape = (8, width)


class _Inputs:
    def __init__(self, width):
        self.hashes = _Hashes(width)


class _Shard:
    def __init__(self, world_size):
        self.world_size = world_size


class _Tables:
    def __init__(self, world_size, widths):
        self.shard = _Shard(world_size)
        self.inputs = {index: _Inputs(width) for index, width in enumerate(widths)}


class _EngramLayer:
    def __init__(self, engram):
        self.engram = engram


class _Weights:
    def __init__(self, *engram_layers):
        self.layers = [_EngramLayer(layer) for layer in engram_layers]


class _FakeTensor:
    def __init__(self, shape, dtype):
        self.shape = tuple(shape)
        self.dtype = dtype


class _FakeBuffers:
    def __init__(self):
        self.calls = []

    def zeros(self, shape, dtype):
        self.calls.append((tuple(shape), dtype))
        return _FakeTensor(shape, dtype)


class _KeyedTensor:
    _next_storage_id = 0

    def __init__(self, shape, dtype, role, *, storage_id=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.role = role
        self.numel = math.prod(self.shape)
        if storage_id is None:
            storage_id = _KeyedTensor._next_storage_id
            _KeyedTensor._next_storage_id += 1
        self.storage_id = storage_id


class _KeyedBuffers:
    """Mimic `_DeclarationBuffers.zeros` positional roles over shared examples."""

    def __init__(self, examples, device="cpu"):
        self.examples = examples
        self.device = device
        self.index = 0
        self.calls = []

    def zeros(self, shape, dtype):
        role = f"scratch.engram.{self.index}"
        self.index += 1
        key = (role, dtype, self.device)
        needed = math.prod(tuple(shape))
        existing = self.examples.get(key)
        if existing is None or existing.numel < needed:
            existing = _KeyedTensor(shape, dtype, role)
            self.examples[key] = existing
        if tuple(existing.shape) == tuple(shape):
            tensor = existing
        else:
            tensor = _KeyedTensor(shape, dtype, role, storage_id=existing.storage_id)
        self.calls.append((role, tuple(shape), tensor))
        return tensor


class _FakeTorch:
    Tensor = object
    bool = "bool"
    bfloat16 = "bfloat16"
    float32 = "float32"

    def __init__(self):
        self.raw_zeros = []

    def zeros(self, shape, dtype=None, device=None):
        self.raw_zeros.append((tuple(shape), dtype, device))
        return _FakeTensor(shape, dtype)


def _load_engram_scratch_class():
    tree = ast.parse(ENGRAM.read_text(), filename=str(ENGRAM))
    node = next(
        item for item in tree.body
        if isinstance(item, ast.ClassDef) and item.name == "EngramScratch"
    )
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    fake_torch = _FakeTorch()
    namespace = {"__name__": "engram_scratch_test", "dataclass": dataclass,
                 "field": field, "torch": fake_torch}
    exec(compile(module, str(ENGRAM), "exec"), namespace)
    return namespace["EngramScratch"], fake_torch


class TestEngramScratchAllocate(unittest.TestCase):
    def test_false_needs_gathered_keeps_zero_width_role_for_key_alignment(self):
        scratch_cls, fake_torch = _load_engram_scratch_class()
        buffers = _FakeBuffers()
        scratch = scratch_cls.allocate(16, "cpu", world=4, needs_gathered=False, buffers=buffers)
        self.assertEqual(buffers.calls, [
            ((16,), "bool"),
            ((16, 0), "bfloat16"),
            ((16, 1536), "bfloat16"),
            ((16, 25600), "bfloat16"),
            ((16, 25600), "bfloat16"),
        ])
        self.assertEqual(fake_torch.raw_zeros, [])
        self.assertEqual(scratch.gathered.shape, (16, 0))
        self.assertEqual(scratch.local.shape, (16, 1536))
        self.assertIsNot(scratch.gathered, scratch.local)

    def test_true_needs_gathered_declares_full_width_buffer(self):
        scratch_cls, fake_torch = _load_engram_scratch_class()
        buffers = _FakeBuffers()
        scratch = scratch_cls.allocate(16, "cpu", world=4, needs_gathered=True, buffers=buffers)
        self.assertEqual(buffers.calls, [
            ((16,), "bool"),
            ((16, 6144), "bfloat16"),
            ((16, 1536), "bfloat16"),
            ((16, 25600), "bfloat16"),
            ((16, 25600), "bfloat16"),
        ])
        self.assertEqual(fake_torch.raw_zeros, [])
        self.assertEqual(scratch.gathered.shape, (16, 6144))
        self.assertEqual(scratch.local.shape, (16, 1536))

    def test_world_one_keeps_shared_local_and_gathered_buffer(self):
        scratch_cls, fake_torch = _load_engram_scratch_class()
        buffers = _FakeBuffers()
        scratch = scratch_cls.allocate(16, "cpu", world=1, needs_gathered=False, buffers=buffers)
        self.assertEqual(buffers.calls, [
            ((16,), "bool"),
            ((16, 6144), "bfloat16"),
            ((16, 25600), "bfloat16"),
        ])
        self.assertEqual(fake_torch.raw_zeros, [])
        self.assertIs(scratch.gathered, scratch.local)

    def test_mixed_needs_gathered_allocations_keep_each_role_distinct(self):
        scratch_cls, _ = _load_engram_scratch_class()
        # False -> True on shared declaration examples: the true allocation must
        # reuse the false allocation's local/partial/projected roles (.2/.3/.4)
        # and allocate its full gathered role at .1, never aliasing local to a
        # prior partial storage due to a positional key shift.
        examples = {}
        false_buffers = _KeyedBuffers(examples)
        false_scratch = scratch_cls.allocate(
            16, "cpu", world=2, needs_gathered=False, buffers=false_buffers
        )
        self.assertEqual(
            [(role, shape) for role, shape, _ in false_buffers.calls],
            [
                ("scratch.engram.0", (16,)),
                ("scratch.engram.1", (16, 0)),
                ("scratch.engram.2", (16, 3072)),
                ("scratch.engram.3", (16, 25600)),
                ("scratch.engram.4", (16, 25600)),
            ],
        )
        true_buffers = _KeyedBuffers(examples)
        true_scratch = scratch_cls.allocate(
            16, "cpu", world=2, needs_gathered=True, buffers=true_buffers
        )
        self.assertEqual(
            [(role, shape) for role, shape, _ in true_buffers.calls],
            [
                ("scratch.engram.0", (16,)),
                ("scratch.engram.1", (16, 6144)),
                ("scratch.engram.2", (16, 3072)),
                ("scratch.engram.3", (16, 25600)),
                ("scratch.engram.4", (16, 25600)),
            ],
        )
        self.assertEqual(
            sorted(role for role, _, _ in examples),
            ["scratch.engram.0", "scratch.engram.1", "scratch.engram.2",
             "scratch.engram.3", "scratch.engram.4"],
        )
        self.assertEqual(true_scratch.local.storage_id, false_scratch.local.storage_id)
        self.assertEqual(true_scratch.partial.storage_id, false_scratch.partial.storage_id)
        self.assertEqual(true_scratch.projected.storage_id, false_scratch.projected.storage_id)
        self.assertNotEqual(true_scratch.gathered.storage_id, false_scratch.local.storage_id)
        self.assertNotEqual(true_scratch.local.storage_id, true_scratch.gathered.storage_id)
        self.assertNotEqual(true_scratch.local.storage_id, true_scratch.partial.storage_id)
        self.assertNotEqual(true_scratch.partial.storage_id, true_scratch.projected.storage_id)

        # True -> False on fresh shared examples: the zero-width gathered view
        # stays on role .1 while local/partial/projected keep their own .2/.3/.4.
        reverse_examples = {}
        first_true_buffers = _KeyedBuffers(reverse_examples)
        first_true_scratch = scratch_cls.allocate(
            16, "cpu", world=2, needs_gathered=True, buffers=first_true_buffers
        )
        later_false_buffers = _KeyedBuffers(reverse_examples)
        later_false_scratch = scratch_cls.allocate(
            16, "cpu", world=2, needs_gathered=False, buffers=later_false_buffers
        )
        self.assertEqual(
            sorted(role for role, _, _ in reverse_examples),
            ["scratch.engram.0", "scratch.engram.1", "scratch.engram.2",
             "scratch.engram.3", "scratch.engram.4"],
        )
        self.assertEqual(later_false_scratch.gathered.shape, (16, 0))
        self.assertEqual(
            later_false_scratch.gathered.storage_id,
            first_true_scratch.gathered.storage_id,
        )
        self.assertEqual(
            later_false_scratch.local.storage_id,
            first_true_scratch.local.storage_id,
        )
        self.assertNotEqual(
            later_false_scratch.local.storage_id,
            later_false_scratch.gathered.storage_id,
        )
        self.assertNotEqual(
            later_false_scratch.local.storage_id,
            later_false_scratch.partial.storage_id,
        )


class TestTablesCompactLookup(unittest.TestCase):
    def test_matches_rank_local_staged_hash_width(self):
        self.assertTrue(tables_compact_lookup(_Tables(4, (6, 6)), 4))
        self.assertTrue(tables_compact_lookup(_Tables(8, (3,)), 8))

    def test_rejects_world_one_non_compact_or_mismatched_widths(self):
        self.assertFalse(tables_compact_lookup(_Tables(4, (6,)), 1))
        self.assertFalse(tables_compact_lookup(_Tables(4, (24,)), 4))
        self.assertFalse(tables_compact_lookup(_Tables(4, (6, 24)), 4))
        self.assertFalse(tables_compact_lookup(_Tables(4, (6,)), 8))
        self.assertFalse(tables_compact_lookup(_Tables(1, (24,)), 4))
        self.assertFalse(tables_compact_lookup(_Tables(4, ()), 4))
        self.assertFalse(tables_compact_lookup(None, 4))
        self.assertFalse(tables_compact_lookup(_Tables(4, (6,)), 5))


class TestEngramScratchNeedsGathered(unittest.TestCase):
    def test_compact_sharded_without_full_projection_skips_gathered(self):
        self.assertFalse(engram_scratch_needs_gathered(
            world=4, compact_lookup=True, has_projection_full=False,
            max_tokens=4096, runtime_is_dma=True, row_shard_prefill=True,
            row_shard_surfaces=True,
        ))

    def test_positive_cases_keep_gathered(self):
        common = dict(world=4, compact_lookup=True, has_projection_full=True, max_tokens=4096)
        cases = (
            dict(runtime_is_dma=True, row_shard_prefill=False, row_shard_surfaces=False),
            dict(runtime_is_dma=False, row_shard_prefill=True, row_shard_surfaces=True),
        )
        for extra in cases:
            with self.subTest(extra=extra):
                self.assertTrue(engram_scratch_needs_gathered(**common, **extra))
        # Non-compact lookup always requires the full 6144-column gathered buffer.
        self.assertTrue(engram_scratch_needs_gathered(
            world=4, compact_lookup=False, has_projection_full=False,
            max_tokens=4096, runtime_is_dma=False, row_shard_prefill=False,
            row_shard_surfaces=False,
        ))
        # World=1 aliases local and gathered on one buffer.
        self.assertTrue(engram_scratch_needs_gathered(
            world=1, compact_lookup=False, has_projection_full=False,
            max_tokens=4096, runtime_is_dma=True, row_shard_prefill=True,
            row_shard_surfaces=True,
        ))

    def test_roce_without_row_shard_or_sub_512_tokens_skips_gathered(self):
        self.assertFalse(engram_scratch_needs_gathered(
            world=4, compact_lookup=True, has_projection_full=True,
            max_tokens=4096, runtime_is_dma=False, row_shard_prefill=False,
            row_shard_surfaces=True,
        ))
        self.assertFalse(engram_scratch_needs_gathered(
            world=4, compact_lookup=True, has_projection_full=True,
            max_tokens=511, runtime_is_dma=True, row_shard_prefill=True,
            row_shard_surfaces=True,
        ))

    def test_invalid_max_tokens_rejected_only_when_compact(self):
        with self.assertRaises(ValueError):
            engram_scratch_needs_gathered(
                world=4, compact_lookup=True, has_projection_full=False,
                max_tokens=0, runtime_is_dma=False, row_shard_prefill=False,
                row_shard_surfaces=False,
            )
        self.assertTrue(engram_scratch_needs_gathered(
            world=4, compact_lookup=False, has_projection_full=False,
            max_tokens=0, runtime_is_dma=False, row_shard_prefill=False,
            row_shard_surfaces=False,
        ))

    def test_dead_declaration_bytes_at_catalog_sizes(self):
        # EngramScratch.allocate(needs_gathered=False) saves all 6144 BF16 columns
        # (the gathered declaration remains as a zero-width key-aligned role).
        self.assertEqual(4096 * 6144 * 2, 48 * 1024 * 1024)
        self.assertEqual(8192 * 6144 * 2, 96 * 1024 * 1024)
        self.assertEqual(2272 * 6144 * 2, 27_264 * 1024)


def _consumer_needs_gathered(
    *,
    compact_lookup,
    sharded,
    has_projection_full,
    has_projection_full_local,
    tokens,
    is_dma,
    row_shard_active,
    row_shard_surfaces,
):
    """Pure oracle copied from ``PreparedEngram.__init__``."""
    local_full_projection = (
        sharded
        and not compact_lookup
        and has_projection_full_local
        and tokens >= 24
    )
    use_roce_gather = (
        not local_full_projection
        and sharded
        and not is_dma
        and row_shard_active
        and row_shard_surfaces
        and has_projection_full
        and tokens >= 512
    )
    use_all_gather = (
        not local_full_projection
        and sharded
        and has_projection_full
        and tokens >= 512
        and (is_dma or use_roce_gather)
    )
    return (not compact_lookup) or use_all_gather


class TestEngramScratchPlanComposition(unittest.TestCase):
    def test_narrow_and_dcp_geometry_always_need_full_gathered(self):
        # Narrow/DCP weights have projection_full_local and non-compact 24-head
        # tables (never projection_full), so their consumer always needs full
        # gathered even with DMA or RoCE surfaces.
        weights = _Weights({"projection": object(), "projection_full_local": object()})
        tables = _Tables(4, (24,))
        for runtime_is_dma in (False, True):
            for row_shard_surfaces in (False, True):
                with self.subTest(dma=runtime_is_dma, surfaces=row_shard_surfaces):
                    self.assertTrue(engram_scratch_needs_gathered_for(
                        weights=weights,
                        tables=tables,
                        world=4,
                        max_tokens=4096,
                        runtime_is_dma=runtime_is_dma,
                        row_shard_prefill=False,
                        row_shard_surfaces=row_shard_surfaces,
                    ))

    def test_mixed_layers_keep_gathered_when_any_layer_has_projection_full(self):
        weights = _Weights({"projection": object()}, {"projection_full": object()})
        tables = _Tables(4, (6,))
        self.assertTrue(engram_scratch_needs_gathered_for(
            weights=weights,
            tables=tables,
            world=4,
            max_tokens=4096,
            runtime_is_dma=True,
            row_shard_prefill=False,
            row_shard_surfaces=False,
        ))
        self.assertFalse(engram_scratch_needs_gathered_for(
            weights=weights,
            tables=tables,
            world=4,
            max_tokens=511,
            runtime_is_dma=True,
            row_shard_prefill=False,
            row_shard_surfaces=False,
        ))

    def test_planner_false_never_underallocates_consumer_in_mixed_grid(self):
        engram_variants = (
            {"projection": object()},
            {"projection_full": object()},
            {"projection_full_local": object()},
            {"projection_full": object(), "projection_full_local": object()},
        )
        for world in (4, 8):
            for compact_lookup in (False, True):
                tables = _Tables(
                    world,
                    (24 // world,) if compact_lookup else (24,),
                )
                for engram in engram_variants:
                    weights = _Weights(engram)
                    has_projection_full = "projection_full" in engram
                    has_projection_full_local = "projection_full_local" in engram
                    for tokens in (24, 511, 512, 4096):
                        for is_dma in (False, True):
                            for row_shard_prefill in (False, True):
                                for row_shard_surfaces in (False, True):
                                    planner = engram_scratch_needs_gathered_for(
                                        weights=weights,
                                        tables=tables,
                                        world=world,
                                        max_tokens=tokens,
                                        runtime_is_dma=is_dma,
                                        row_shard_prefill=row_shard_prefill,
                                        row_shard_surfaces=row_shard_surfaces,
                                    )
                                    # The consumer only receives a row_shard tuple when
                                    # row-shard prefill is active on a RoCE surface.
                                    row_shard_active = row_shard_prefill and row_shard_surfaces
                                    consumer = _consumer_needs_gathered(
                                        compact_lookup=compact_lookup,
                                        sharded=world > 1,
                                        has_projection_full=has_projection_full,
                                        has_projection_full_local=has_projection_full_local,
                                        tokens=tokens,
                                        is_dma=is_dma,
                                        row_shard_active=row_shard_active,
                                        row_shard_surfaces=row_shard_surfaces,
                                    )
                                    self.assertFalse(
                                        not planner and consumer,
                                        msg=(
                                            f"planner=False underallocates consumer=True: "
                                            f"world={world} compact={compact_lookup} "
                                            f"engram={tuple(engram)} tokens={tokens} "
                                            f"dma={is_dma} row_shard={row_shard_prefill} "
                                            f"surfaces={row_shard_surfaces}"
                                        ),
                                    )

    def test_row_shard_active_consumer_path_keeps_gathered(self):
        weights = _Weights({"projection_full": object()})
        tables = _Tables(4, (6,))
        # RoCE row_shard active on compact lookup keeps full gathered. Without
        # row_shard_prefill (narrow/DCP factories force False) the consumer has
        # no row_shard tuple, so a non-DMA graph can use zero-width gathered.
        self.assertTrue(engram_scratch_needs_gathered_for(
            weights=weights,
            tables=tables,
            world=4,
            max_tokens=4096,
            runtime_is_dma=False,
            row_shard_prefill=True,
            row_shard_surfaces=True,
        ))
        self.assertFalse(engram_scratch_needs_gathered_for(
            weights=weights,
            tables=tables,
            world=4,
            max_tokens=4096,
            runtime_is_dma=False,
            row_shard_prefill=False,
            row_shard_surfaces=True,
        ))
        self.assertTrue(engram_scratch_needs_gathered_for(
            weights=weights,
            tables=tables,
            world=4,
            max_tokens=4096,
            runtime_is_dma=True,
            row_shard_prefill=False,
            row_shard_surfaces=False,
        ))


class TestEngramGatheredWiring(unittest.TestCase):
    @staticmethod
    def _tree(path):
        return ast.parse(path.read_text(), filename=str(path))

    def test_decoder_scratch_forwards_needs_gathered(self):
        tree = self._tree(DECODER)
        allocate = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "allocate"
            and any(isinstance(arg, ast.arg) and arg.arg == "engram_needs_gathered"
                    for arg in node.args.kwonlyargs)
        )
        defaults = dict(zip(
            [arg.arg for arg in allocate.args.kwonlyargs][-len(allocate.args.kw_defaults):],
            allocate.args.kw_defaults,
        ))
        self.assertIsInstance(defaults["engram_needs_gathered"], ast.Constant)
        self.assertIs(defaults["engram_needs_gathered"].value, True)
        calls = [
            node for node in ast.walk(allocate)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "allocate"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "EngramScratch"
        ]
        self.assertEqual(len(calls), 1)
        keywords = {kw.arg: kw.value for kw in calls[0].keywords}
        self.assertIn(None, keywords)
        self.assertEqual(
            ast.unparse(keywords[None]),
            "engram_kwargs",
        )
        assignments = [
            node for node in ast.walk(allocate)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "engram_kwargs"
        ]
        self.assertEqual(len(assignments), 1)
        assignment_source = ast.unparse(assignments[0].value)
        self.assertIn("engram_needs_gathered", assignment_source)
        self.assertIn("'needs_gathered': False", assignment_source)

    def test_engram_keeps_zero_width_role_through_buffers(self):
        tree = self._tree(ENGRAM)
        allocate = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name == "EngramScratch"
            for node in node.body
            if isinstance(node, ast.FunctionDef) and node.name == "allocate"
        )
        if_nodes = [
            node for node in ast.walk(allocate)
            if isinstance(node, ast.If)
            and "needs_gathered" in ast.unparse(node.test)
            and "world" in ast.unparse(node.test)
        ]
        self.assertEqual(len(if_nodes), 1)
        else_body = if_nodes[0].orelse
        zero_width = [
            node for node in ast.walk(ast.Module(body=else_body, type_ignores=[]))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "zeros"
        ]
        self.assertEqual(len(zero_width), 2)
        self.assertEqual(
            ast.unparse(zero_width[0]),
            "zeros((tokens, 0), torch.bfloat16)",
        )
        self.assertEqual(
            ast.unparse(zero_width[1]),
            "zeros((tokens, 6144 // world), torch.bfloat16)",
        )
        raw_zeros = [
            node for node in ast.walk(ast.Module(body=else_body, type_ignores=[]))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "torch"
            and node.func.attr == "zeros"
        ]
        self.assertEqual(raw_zeros, [])

    def test_bootstrap_computes_and_passes_conservative_flag(self):
        tree = self._tree(BOOTSTRAP)
        source = BOOTSTRAP.read_text()
        self.assertIn(
            "from .engram_scratch_plan import engram_scratch_needs_gathered_for",
            source,
        )
        allocate_calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "allocate"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "Scratch"
        ]
        forwarded = []
        for call in allocate_calls:
            keywords = {kw.arg: kw.value for kw in call.keywords}
            if "engram_needs_gathered" in keywords:
                forwarded.append(ast.unparse(keywords["engram_needs_gathered"]))
        self.assertEqual(len(forwarded), 6)
        self.assertEqual(forwarded.count("prefill_engram_needs_gathered"), 2)
        self.assertEqual(forwarded.count("decoder_engram_needs_gathered"), 1)
        self.assertEqual(forwarded.count("narrow_prefill_engram_needs_gathered"), 1)
        self.assertEqual(forwarded.count("narrow_decoder_engram_needs_gathered"), 1)
        self.assertEqual(forwarded.count("dcp_engram_needs_gathered"), 1)
        self.assertIn("max_tokens=int(config.prefill_chunk_size)", source)
        self.assertIn("max_tokens=int(config.decode_tokens)", source)
        self.assertIn("max_tokens=int(config.narrow_decode_tokens)", source)
        self.assertIn("max_tokens=int(dcp_max_cap)", source)
        self.assertIn("_is_dma_runtime(narrow_collectives.prefill)", source)
        self.assertIn("_is_dma_runtime(narrow_collectives.collective)", source)
        self.assertIn(
            "narrow_prefill_engram_needs_gathered = engram_scratch_needs_gathered_for(",
            source,
        )
        self.assertIn(
            "narrow_decoder_engram_needs_gathered = engram_scratch_needs_gathered_for(",
            source,
        )
        self.assertIn(
            "dcp_engram_needs_gathered = (",
            source,
        )
        self.assertIn("row_shard_prefill=False", source)


if __name__ == "__main__":
    unittest.main()

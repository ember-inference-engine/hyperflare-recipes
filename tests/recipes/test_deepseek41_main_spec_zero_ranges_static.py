# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for main prepare_rank speculative zero-range export wiring."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"
HELPER_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/speculation_zero_roles.py"
COMPONENT_PATH = REPO_ROOT / "hyperflare_recipes/components/speculation.py"


class _FakeTensor:
    def __init__(self, shape, dtype, device):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device

    def nbytes(self):
        result = 1
        for dim in self.shape:
            result *= dim
        return result * {"int64": 8, "int32": 4, "float32": 4}[self.dtype]


class _FakeTorch:
    int64 = "int64"
    int32 = "int32"

    @staticmethod
    def zeros(shape, *, dtype, device):
        return _FakeTensor(shape if isinstance(shape, tuple) else (shape,), dtype, device)


def _rng_state_allocate(device, *, capacity):
    source = COMPONENT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "SpeculativeRngState"
    )
    namespace = {"torch": _FakeTorch, "dataclass": dataclass}
    module = ast.Module(body=[cls], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(COMPONENT_PATH), "exec"), namespace)
    return namespace["SpeculativeRngState"].allocate(device, capacity=capacity)


def _helper_namespace():
    source = HELPER_PATH.read_text(encoding="utf-8")
    namespace = {}
    exec(compile(source, str(HELPER_PATH), "exec"), namespace)
    return namespace


def _main_prepare_function():
    source = BOOTSTRAP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    fn = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "prepare_rank"
    )
    return source, fn


class TestMainSpeculativeZeroRanges(unittest.TestCase):
    def test_rng_state_and_proposal_state_are_four_zero_int64_slot_buffers(self):
        rng = _rng_state_allocate("cpu", capacity=32)
        generation = _FakeTensor((32,), "int64", "cpu")
        offset = _FakeTensor((32,), "int64", "cpu")
        tensors = _helper_namespace()["main_speculation_zero_initialized_tensors"](
            rng, generation, offset
        )
        self.assertEqual(len(tensors), 4)
        self.assertIs(tensors[0], rng.generation)
        self.assertIs(tensors[1], rng.target_offset)
        self.assertIs(tensors[2], generation)
        self.assertIs(tensors[3], offset)
        self.assertEqual(sum(tensor.nbytes() for tensor in tensors), 1_024)
        self.assertEqual(
            _helper_namespace()["main_speculation_zero_bytes"](32), sum(t.nbytes() for t in tensors)
        )

    def test_exact_stored_zero_bytes_across_capacities(self):
        helper = _helper_namespace()
        for capacity in (1, 4, 32, 64, 256, 1024):
            rng = _rng_state_allocate("cpu", capacity=capacity)
            generation = _FakeTensor((capacity,), "int64", "cpu")
            offset = _FakeTensor((capacity,), "int64", "cpu")
            self.assertEqual(
                helper["main_speculation_zero_bytes"](capacity), 4 * capacity * 8
            )
            self.assertEqual(
                sum(t.nbytes() for t in helper["main_speculation_zero_initialized_tensors"](
                    rng, generation, offset)),
                4 * capacity * 8,
            )
        with self.assertRaises(ValueError):
            helper["main_speculation_zero_bytes"](0)
        with self.assertRaises(ValueError):
            helper["main_speculation_zero_bytes"](True)

    def test_helper_is_all_or_nothing_and_conservative(self):
        helper = _helper_namespace()
        alloc = helper["main_speculation_zero_initialized_tensors"]
        self.assertEqual(alloc(None, None, None), ())
        rng = _rng_state_allocate("cpu", capacity=8)
        with self.assertRaises(ValueError):
            alloc(rng, None, None)
        with self.assertRaises(ValueError):
            alloc(None, _FakeTensor((8,), "int64", "cpu"), None)
        with self.assertRaises(ValueError):
            alloc(object(), _FakeTensor((8,), "int64", "cpu"), _FakeTensor((8,), "int64", "cpu"))

    def test_prepare_rank_allocates_passes_and_disposes_only_the_four_buffers(self):
        source, fn = _main_prepare_function()
        fn_source = ast.get_source_segment(source, fn)
        self.assertIn("speculation_rng = speculation_generation = speculation_offset = None", fn_source)
        self.assertIn(
            "speculation_rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)",
            fn_source,
        )
        self.assertIn(
            "speculation_generation = torch.zeros(\n                requests.capacity, dtype=torch.int64, device=device\n            )",
            fn_source,
        )
        self.assertIn(
            "speculation_offset = torch.zeros(\n                requests.capacity, dtype=torch.int64, device=device\n            )",
            fn_source,
        )
        # Wide speculation receives the same explicit zero buffers; narrow/DCP reuse them.
        spec_calls = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "SpeculativePreparation"
        ]
        self.assertEqual(len(spec_calls), 3)
        wide = next(call for call in spec_calls if call.lineno < min(
            c.lineno for c in spec_calls if c is not call))
        narrow = next(call for call in spec_calls if call.lineno > wide.lineno)
        dcp = max(spec_calls, key=lambda c: c.lineno)
        self.assertIsNot(narrow, dcp)
        wide_kw = {kw.arg: ast.unparse(kw.value) for kw in wide.keywords if kw.arg}
        self.assertEqual(wide_kw["rng"], "speculation_rng")
        self.assertEqual(wide_kw["generation"], "speculation_generation")
        self.assertEqual(wide_kw["offset"], "speculation_offset")
        for reused in (narrow, dcp):
            kw = {k.arg: ast.unparse(k.value) for k in reused.keywords if k.arg}
            self.assertEqual(kw["rng"], "speculation.rng")
            self.assertEqual(kw["generation"], "speculation.generation")
            self.assertEqual(kw["offset"], "speculation.offset")
        self.assertEqual(fn_source.count("speculation.rng"), 2)
        self.assertEqual(fn_source.count("speculation.generation"), 2)
        self.assertEqual(fn_source.count("speculation.offset"), 2)
        # Guarded disposable extension uses the helper with exactly the three locals.
        guards = [
            node for node in fn.body
            if isinstance(node, ast.If) and ast.unparse(node.test) == "speculation is not None"
            and any(
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == "disposable"
                for sub in ast.walk(node)
            )
        ]
        self.assertEqual(len(guards), 1)
        guard_src = ast.get_source_segment(source, guards[0])
        self.assertIn(
            "disposable.extend(main_speculation_zero_initialized_tensors(\n"
            "            speculation_rng, speculation_generation, speculation_offset))",
            guard_src,
        )
        for excluded in ("requests", "inputs", "confidence", "proposal_confidence", "completion", "scratch"):
            self.assertNotIn(excluded, guard_src)
        # Helper call precedes PreparedModel and flows into storage_ranges(disposable).
        prepared = next(
            node for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "PreparedModel"
        )
        self.assertLess(guards[0].lineno, prepared.lineno)
        export_kw = next(k for k in prepared.keywords if k.arg == "export_zero_ranges")
        self.assertIn("storage_ranges(disposable)", ast.unparse(export_kw.value))
        # The import is present and no reference-rank path is touched by this hunk.
        tree = ast.parse(source)
        imports = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module == "speculation_zero_roles"
            and node.level == 1
        ]
        self.assertEqual(len(imports), 1)
        self.assertIn("main_speculation_zero_initialized_tensors", [a.name for a in imports[0].names])
        ref_fn = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_prepare_reference_rank"
        )
        self.assertNotIn("main_speculation_zero_initialized_tensors", ast.unparse(ref_fn))
        helper_source = HELPER_PATH.read_text(encoding="utf-8")
        # Helper returns only the four named fields; no sentinel/initialized buffers are mentioned.
        for name in ("rng.generation", "rng.target_offset", "generation", "offset"):
            self.assertIn(name, helper_source)
        for excluded in ("proposal_confidence", "grammar", "request", "pool"):
            self.assertNotIn(excluded, helper_source)


if __name__ == "__main__":
    unittest.main()

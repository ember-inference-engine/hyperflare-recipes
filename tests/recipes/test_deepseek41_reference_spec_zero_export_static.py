# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for reference-rank speculative zero-range export wiring."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"
SPECULATION_PATH = REPO_ROOT / "hyperflare_recipes/components/speculation.py"


class _FakeTensor:
    def __init__(self, shape, dtype, device):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device

    def numel(self):
        result = 1
        for dim in self.shape:
            result *= dim
        return result

    def nbytes(self):
        return self.numel() * {"int64": 8, "int32": 4, "float32": 4}[self.dtype]


class _FakeTorch:
    int64 = "int64"
    int32 = "int32"

    @staticmethod
    def zeros(shape, *, dtype, device):
        return _FakeTensor(shape if isinstance(shape, tuple) else (shape,), dtype, device)


def _reference_speculation_state_allocate(device, *, capacity):
    source = SPECULATION_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "SpeculativeRngState"
    )
    namespace = {"torch": _FakeTorch, "dataclass": dataclass}
    module = ast.Module(body=[cls], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(SPECULATION_PATH), "exec"), namespace)
    return namespace["SpeculativeRngState"].allocate(device, capacity=capacity)


def _reference_assemble_function():
    source = BOOTSTRAP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    fn = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_assemble_reference_prepared_model"
    )
    return source, fn


class TestReferenceSpeculativeZeroExport(unittest.TestCase):
    def test_rng_state_allocation_is_two_zero_int64_slot_buffers(self):
        state = _reference_speculation_state_allocate("cpu", capacity=32)
        self.assertEqual(state.generation.shape, (32,))
        self.assertEqual(state.generation.dtype, "int64")
        self.assertEqual(state.target_offset.shape, (32,))
        self.assertEqual(state.target_offset.dtype, "int64")
        self.assertEqual(state.generation.nbytes() + state.target_offset.nbytes(), 512)

    def test_exact_stored_zero_bytes_at_default_reference_capacities(self):
        def stored_zero_bytes(slots, *, draft_tokens):
            rng = _reference_speculation_state_allocate("cpu", capacity=slots)
            proposal_generation = _FakeTensor((slots,), "int64", "cpu")
            proposal_offset = _FakeTensor((slots,), "int64", "cpu")
            tensors = [rng.generation, rng.target_offset, proposal_generation, proposal_offset]
            if draft_tokens:
                tensors.append(_FakeTensor((slots,), "int32", "cpu"))
            return sum(tensor.nbytes() for tensor in tensors)

        self.assertEqual(stored_zero_bytes(32, draft_tokens=False), 1_024)
        self.assertEqual(stored_zero_bytes(32, draft_tokens=True), 1_152)
        self.assertEqual(stored_zero_bytes(256, draft_tokens=False), 8_192)
        self.assertEqual(stored_zero_bytes(256, draft_tokens=True), 9_216)
        for slots in (4, 32, 64, 256):
            self.assertEqual(
                stored_zero_bytes(slots, draft_tokens=True),
                4 * slots * 8 + slots * 4,
            )

    def test_disposable_includes_only_speculative_zero_buffers_behind_guards(self):
        source, fn = _reference_assemble_function()
        disposable = next(
            node.value
            for node in fn.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "disposable" for target in node.targets)
        )
        self.assertEqual(
            ast.unparse(disposable),
            "[reference_engram_zero_buffers(delivery.buffers())]",
        )

        disposable_line = next(
            node.lineno for node in fn.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "disposable" for target in node.targets)
        )
        guards = []
        for node in fn.body:
            if isinstance(node, ast.If) and node.lineno > disposable_line:
                test = ast.unparse(node.test)
                if test in ("rng is not None", "confidence is not None"):
                    guards.append(node)
        rng_guards = [node for node in guards if ast.unparse(node.test) == "rng is not None"]
        confidence_guards = [node for node in guards if ast.unparse(node.test) == "confidence is not None"]
        rng_guard = next(
            node for node in rng_guards
            if any(
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == "disposable"
                for sub in ast.walk(node)
            )
        )
        self.assertGreater(rng_guard.lineno, disposable_line)
        extend_calls = [
            node for node in ast.walk(rng_guard)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "disposable"
            and node.func.attr == "extend"
        ]
        self.assertEqual(len(extend_calls), 1)
        self.assertEqual(
            ast.unparse(extend_calls[0]),
            "disposable.extend((rng.generation, rng.target_offset, proposal_generation, proposal_offset))",
        )

        confidence_guard = next(
            node for node in confidence_guards
            if any(
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == "disposable"
                for sub in ast.walk(node)
            )
        )
        append_calls = [
            node for node in ast.walk(confidence_guard)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "disposable"
            and node.func.attr == "append"
        ]
        self.assertEqual(len(append_calls), 1)
        self.assertEqual(
            ast.unparse(append_calls[0]),
            "disposable.append(buffers['speculative_prefix_limits'])",
        )

        # The guards run before the PreparedModel export and reach storage_ranges(disposable).
        prepared_calls = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "PreparedModel"
        ]
        self.assertEqual(len(prepared_calls), 1)
        self.assertLess(rng_guard.lineno, prepared_calls[0].lineno)
        self.assertLess(confidence_guard.lineno, prepared_calls[0].lineno)
        export_kw = next(
            keyword for keyword in prepared_calls[0].keywords
            if keyword.arg == "export_zero_ranges"
        )
        export_src = ast.unparse(export_kw.value)
        self.assertIn("storage_ranges(disposable)", export_src)
        self.assertIn("completion_zero_ranges(completion)", export_src)

    def test_allocation_sources_are_zero_initialized_and_scope_guarded(self):
        source = BOOTSTRAP_PATH.read_text(encoding="utf-8")
        fn_source = ast.get_source_segment(source, _reference_assemble_function()[1])
        self.assertIn("confidence = rng = proposal_generation = proposal_offset = None", fn_source)
        self.assertIn("rng = SpeculativeRngState.allocate(device, capacity=slots)", fn_source)
        self.assertIn("proposal_generation = torch.zeros(slots, dtype=torch.int64, device=device)", fn_source)
        self.assertIn("proposal_offset = torch.zeros(slots, dtype=torch.int64, device=device)", fn_source)
        self.assertIn("prefix_limits = torch.zeros(slots, dtype=torch.int32, device=device)", fn_source)
        self.assertIn('buffers["speculative_prefix_limits"] = prefix_limits', fn_source)

        spec_source = SPECULATION_PATH.read_text(encoding="utf-8")
        spec_tree = ast.parse(spec_source)
        rng_cls = next(
            node for node in spec_tree.body
            if isinstance(node, ast.ClassDef) and node.name == "SpeculativeRngState"
        )
        cls_source = ast.get_source_segment(spec_source, rng_cls)
        self.assertEqual(cls_source.count("torch.zeros(capacity, dtype=torch.int64, device=device)"), 2)

        # Initialized/sentinel fields outside these five allocations stay excluded.
        fn = _reference_assemble_function()[1]
        disposable_line = next(
            node.lineno for node in fn.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "disposable" for target in node.targets)
        )
        guarded = [
            node for node in fn.body
            if isinstance(node, ast.If) and node.lineno > disposable_line
            and any(
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == "disposable"
                for sub in ast.walk(node)
            )
        ]
        rng_guard_src = ast.get_source_segment(
            source,
            next(node for node in guarded if ast.unparse(node.test) == "rng is not None"),
        )
        for excluded in ("confidence", "proposal_confidence", "requests", "inputs", "completion"):
            self.assertNotIn(excluded, rng_guard_src)
        confidence_guard_src = ast.get_source_segment(
            source,
            next(node for node in guarded if ast.unparse(node.test) == "confidence is not None"),
        )
        self.assertNotIn("proposal_confidence", confidence_guard_src)
        self.assertNotIn("confidence.host", confidence_guard_src)


if __name__ == "__main__":
    unittest.main()

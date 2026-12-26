# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks for zero-initialized persistent export zero-range coverage.

These tests execute the real allocation/accessor class definitions extracted from
the vision and Engram modules with a recording tensor stub, and statically verify
that both DeepSeek V4.1 rank-preparation paths feed the results into
``storage_ranges(disposable)`` for ``export_zero_ranges``.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import types
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
VISION_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "deepseek_vision.py"
ENGRAM_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "engram.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "bootstrap.py"


class _DType:
    def __init__(self, name: str, itemsize: int):
        self.name = name
        self.itemsize = itemsize

    def __repr__(self) -> str:
        return f"torch.{self.name}"


class _Tensor:
    def __init__(self, shape, dtype, init: str):
        if isinstance(shape, int):
            shape = (shape,)
        self.shape = tuple(shape)
        self.dtype = dtype
        self.init = init

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize

    def __sub__(self, value):
        if value == 1 and self.init == "zeros":
            return _Tensor(self.shape, self.dtype, "sentinel:-1")
        raise AssertionError(f"unexpected tensor initializer operation: {self.init} - {value!r}")


class _FakeTorch:
    Tensor = _Tensor
    int32 = _DType("int32", 4)
    int64 = _DType("int64", 8)
    float32 = _DType("float32", 4)
    bfloat16 = _DType("bfloat16", 2)

    @staticmethod
    def zeros(shape, dtype=None, device=None):
        del device
        return _Tensor(shape, _DType("float32", 4) if dtype is None else dtype, "zeros")

    @staticmethod
    def full(shape, value, dtype=None, device=None):
        del device
        if value != -1:
            raise AssertionError("only -1 sentinel fills are expected in these constructors")
        return _Tensor(shape, _DType("float32", 4) if dtype is None else dtype, "sentinel:-1")


def _module_ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text(), filename=str(path))


def _class_node(path: Path, name: str) -> ast.ClassDef:
    tree = _module_ast(path)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"missing class {name} in {path}")


def _function_node(path: Path, name: str) -> ast.FunctionDef:
    tree = _module_ast(path)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name} in {path}")


def _exec_class(node: ast.ClassDef, globals_: dict, *, as_dataclass: bool = False):
    class_node = ast.ClassDef(
        name=node.name,
        bases=node.bases,
        keywords=node.keywords,
        body=node.body,
        decorator_list=node.decorator_list,
        type_params=getattr(node, "type_params", []),
    )
    module = ast.fix_missing_locations(ast.Module(body=[class_node], type_ignores=[]))
    module_name = f"_test_{node.name}"
    module_globals = types.ModuleType(module_name)
    sys.modules[module_name] = module_globals
    module_globals.__dict__.update({
        "__name__": module_name,
        "__builtins__": __builtins__,
        "torch": _FakeTorch,
        "dataclass": dataclass,
        "field": field,
        "sys": sys,
        "types": types,
        **globals_,
    })
    exec(compile(module, f"<{node.name}>", "exec"), module_globals.__dict__)
    return module_globals.__dict__[node.name]


def _returned_fields(class_node: ast.ClassDef, method: str) -> tuple[str, ...]:
    for node in class_node.body:
        if isinstance(node, ast.FunctionDef) and node.name == method:
            for child in ast.walk(node):
                if isinstance(child, ast.Return) and isinstance(child.value, ast.Tuple):
                    result = []
                    for element in child.value.elts:
                        if not isinstance(element, ast.Attribute) or not isinstance(element.value, ast.Name):
                            raise AssertionError("zero_initialized_tensors must return self.<field> attributes")
                        result.append(element.attr)
                    return tuple(result)
    raise AssertionError(f"missing {method} on {class_node.name}")


class ZeroInitializedExportRangesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vision_inputs_cls = _exec_class(
            _class_node(VISION_PATH, "VisionInputs"), {}, as_dataclass=True
        )
        cls.vision_prefill_cls = _exec_class(
            _class_node(VISION_PATH, "PrefillVisionInputs"), {}, as_dataclass=True
        )
        cls.vision_state_cls = _exec_class(_class_node(VISION_PATH, "VisionState"), {})
        cls.lookahead_cls = _exec_class(
            _class_node(ENGRAM_PATH, "LookaheadInputs"), {}, as_dataclass=True
        )

    def test_vision_inputs_zero_initialized_set_excludes_pixel_and_slot_sentinel(self):
        inputs = self.vision_inputs_cls.allocate("cpu", patches=9216)
        zero = inputs.zero_initialized_tensors()
        returned = _returned_fields(_class_node(VISION_PATH, "VisionInputs"), "zero_initialized_tensors")
        self.assertEqual(
            returned,
            (
                "vision_position_ids",
                "vision_merge_indices",
                "vision_cu_seqlens",
                "vision_num_patches",
                "vision_num_features",
                "vision_generation",
                "vision_feature_offset",
            ),
        )
        self.assertEqual(tuple(zero), tuple(getattr(inputs, name) for name in returned))
        self.assertTrue(all(tensor.init == "zeros" for tensor in zero))
        self.assertEqual(inputs.vision_pixel_values.init, "zeros")
        self.assertEqual(inputs.disposable_tensors(), (inputs.vision_pixel_values,))
        self.assertNotIn(inputs.vision_pixel_values, zero)
        self.assertEqual(inputs.vision_slot.init, "sentinel:-1")
        self.assertNotIn(inputs.vision_slot, zero)
        self.assertEqual(sum(tensor.nbytes for tensor in zero), 184_348)

    def test_prefill_vision_inputs_zero_initialized_set_excludes_minus_one_sentinels(self):
        inputs = self.vision_prefill_cls.allocate(4096, "cpu")
        zero = inputs.zero_initialized_tensors()
        returned = _returned_fields(_class_node(VISION_PATH, "PrefillVisionInputs"), "zero_initialized_tensors")
        self.assertEqual(returned, ("vision_left", "vision_right"))
        self.assertTrue(all(tensor.init == "zeros" for tensor in zero))
        self.assertEqual(inputs.vision_token_indices.init, "sentinel:-1")
        self.assertEqual(inputs.vision_feature_slot.init, "sentinel:-1")
        self.assertNotIn(inputs.vision_token_indices, zero)
        self.assertNotIn(inputs.vision_feature_slot, zero)
        self.assertEqual(sum(tensor.nbytes for tensor in zero), 32_768)

    def test_vision_state_zero_initialized_set_excludes_initialized_sentinels(self):
        state = object.__new__(self.vision_state_cls)
        state.generation = _Tensor((32,), _FakeTorch.int64, "zeros")
        state.count = _Tensor((32,), _FakeTorch.int32, "zeros")
        state.sentinels = _Tensor((4, 5120), _FakeTorch.bfloat16, "loaded")
        zero = state.zero_initialized_tensors()
        returned = _returned_fields(_class_node(VISION_PATH, "VisionState"), "zero_initialized_tensors")
        self.assertEqual(returned, ("generation", "count"))
        self.assertEqual((zero[0], zero[1]), (state.generation, state.count))
        self.assertNotIn(state.sentinels, zero)
        self.assertEqual(state.sentinels.init, "loaded")
        self.assertEqual(sum(tensor.nbytes for tensor in zero), 32 * 8 + 32 * 4)

    def test_lookahead_inputs_both_buffers_are_zero_initialized(self):
        inputs = self.lookahead_cls.allocate(4096, 32, "cpu")
        zero = inputs.zero_initialized_tensors()
        returned = _returned_fields(_class_node(ENGRAM_PATH, "LookaheadInputs"), "zero_initialized_tensors")
        self.assertEqual(returned, ("lookahead_token_ids", "lookahead_query_lengths"))
        self.assertEqual(tuple(zero), (inputs.lookahead_token_ids, inputs.lookahead_query_lengths))
        self.assertTrue(all(tensor.init == "zeros" for tensor in zero))
        self.assertEqual(sum(tensor.nbytes for tensor in zero), 32_896)

    def test_shared_split_buffers_exposes_prefix_limits_to_zero_ranges(self):
        split_cls = _exec_class(_class_node(BOOTSTRAP_PATH, "_SharedSplitBuffers"), {}, as_dataclass=True)
        tokens = [
            _Tensor((4,), _FakeTorch.int32, "zeros"),
            _Tensor((4, 2, 8), _FakeTorch.int32, "zeros"),
            _Tensor((4, 2), _FakeTorch.int32, "sentinel:-1"),
            _Tensor((4,), _FakeTorch.int32, "zeros"),
        ]
        state = split_cls(
            prefix_limits=tokens[3],
            grammar_mask=tokens[1],
            sa_extension_drafts=tokens[2],
            sa_extension_lengths=tokens[0],
            storages=[tokens[0]],
        )
        resources = state.device_resources
        self.assertIs(resources[-1], state.prefix_limits)
        for tensor in (state.prefix_limits, state.grammar_mask,
                       state.sa_extension_drafts, state.sa_extension_lengths):
            self.assertIn(tensor, resources)

    def test_both_preparation_paths_feed_zero_initialized_tensors_into_disposable(self):
        def zero_init_receivers(function_name: str) -> set[str]:
            fn = _function_node(BOOTSTRAP_PATH, function_name)
            receivers = set()
            for node in ast.walk(fn):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                    continue
                if node.func.attr != "extend" or not node.args:
                    continue
                arg = node.args[0]
                if (isinstance(arg, ast.Call)
                        and isinstance(arg.func, ast.Attribute)
                        and arg.func.attr == "zero_initialized_tensors"
                        and isinstance(arg.func.value, ast.Name)):
                    receivers.add(arg.func.value.id)
            return receivers

        self.assertEqual(
            zero_init_receivers("prepare_rank"),
            {"inputs", "vision_inputs", "vision_prefill", "vision_state", "lookahead_inputs"},
        )
        self.assertEqual(
            zero_init_receivers("_assemble_reference_prepared_model"),
            {"inputs", "vision_inputs", "vision_prefill", "vision_state"},
        )
        for function_name in ("prepare_rank", "_assemble_reference_prepared_model"):
            fn = _function_node(BOOTSTRAP_PATH, function_name)
            sources = []
            exported = False
            for node in ast.walk(fn):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id == "PreparedModel"):
                    for keyword in node.keywords:
                        if keyword.arg == "export_zero_ranges":
                            exported = True
                            for child in ast.walk(keyword.value):
                                if isinstance(child, ast.Name):
                                    sources.append(child.id)
            self.assertTrue(exported, function_name)
            self.assertIn("disposable", sources, function_name)
            self.assertIn("storage_ranges", ast.unparse(fn), function_name)


if __name__ == "__main__":
    unittest.main()

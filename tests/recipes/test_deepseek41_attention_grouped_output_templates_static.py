# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for shared BF16 grouped-output construction templates."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
ATTENTION_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/attention.py"

_BF16 = object()


class _Storage:
    def __init__(self, elements: int):
        self.elements = elements


class _FakeTensor:
    def __init__(self, shape, *, storage=None, strides=None, contiguous=True,
                 dtype=_BF16, device="cuda:0"):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._storage = storage if storage is not None else _Storage(_product(self.shape))
        self._strides = strides if strides is not None else _contiguous_strides(self.shape)
        self._contiguous = contiguous

    @property
    def ndim(self):
        return len(self.shape)

    def numel(self):
        return _product(self.shape)

    def is_contiguous(self):
        return self._contiguous

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        else:
            shape = tuple(shape)
        if self.numel() != _product(shape):
            raise ValueError("shape numel mismatch")
        if not self._contiguous:
            raise RuntimeError("view requires contiguous source")
        return _FakeTensor(
            shape, storage=self._storage, strides=_contiguous_strides(shape),
            contiguous=True, dtype=self.dtype, device=self.device,
        )

    def transpose(self, first, second):
        shape = list(self.shape)
        strides = list(self._strides)
        shape[first], shape[second] = shape[second], shape[first]
        strides[first], strides[second] = strides[second], strides[first]
        return _FakeTensor(
            shape, storage=self._storage, strides=tuple(strides), contiguous=False,
            dtype=self.dtype, device=self.device,
        )

    def contiguous(self):
        return _FakeTensor(
            self.shape, strides=_contiguous_strides(self.shape), contiguous=True,
            dtype=self.dtype, device=self.device,
        )


def _product(values):
    out = 1
    for value in values:
        out *= int(value)
    return out


def _contiguous_strides(shape):
    strides = [1] * len(shape)
    for index in range(len(shape) - 2, -1, -1):
        strides[index] = strides[index + 1] * int(shape[index + 1])
    return tuple(strides)


class _FakeTorch:
    bfloat16 = _BF16

    def __init__(self):
        self.zeros_calls = []

    def zeros(self, shape, *, dtype, device):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        shape = tuple(shape)
        tensor = _FakeTensor(shape, dtype=dtype, device=device)
        self.zeros_calls.append((shape, dtype, device, tensor._storage))
        return tensor


class _FakeBatchedUnquantizedProjection:
    calls = []

    def __init__(self, source, weight, output, *, major, session, name):
        assert major in ("n", "k")
        assert source.ndim == 3
        assert output.shape[:2] == source.shape[:2]
        assert weight.shape == (source.shape[0], source.shape[2], output.shape[2])
        assert all(
            value.dtype == _BF16 and value.device == source.device
            for value in (source, weight, output)
        )
        self.source = source
        self.weight = weight
        self.output = output
        self.major = major
        self.name = name
        _FakeBatchedUnquantizedProjection.calls.append(self)


class _FakeUnquantizedProjection:
    calls = []

    def __init__(self, source, weight, output, *, session, name):
        self.source = source
        self.weight = weight
        self.output = output
        self.plan = object()
        self.name = name
        _FakeUnquantizedProjection.calls.append(self)


def _load_init_method():
    tree = ast.parse(ATTENTION_PATH.read_text())
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PreparedBF16GroupedOutputProjection"
    )
    init = next(
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    module = ast.Module(body=[init], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {}
    exec(compile(module, str(ATTENTION_PATH), "exec"), namespace)
    return namespace["__init__"], ast.get_source_segment(ATTENTION_PATH.read_text(), cls)


class GroupedOutputTemplateTests(unittest.TestCase):
    def setUp(self):
        _FakeBatchedUnquantizedProjection.calls = []
        _FakeUnquantizedProjection.calls = []
        self.init, self.class_source = _load_init_method()

    def _run(self, *, contiguous):
        groups, tokens, rank, group_width = 8, 256, 1024, 4096
        local_heads = groups * group_width // 512
        source = _FakeTensor((tokens, local_heads, 512), contiguous=contiguous)
        weights = {
            "groups": groups,
            "wo_a": _FakeTensor((groups * rank, group_width)),
            "wo_b": _FakeTensor((5120, groups * rank)),
        }
        output = _FakeTensor((tokens, 5120))
        fake_torch = _FakeTorch()
        namespace = {
            "torch": fake_torch,
            "BatchedUnquantizedProjection": _FakeBatchedUnquantizedProjection,
            "UnquantizedProjection": _FakeUnquantizedProjection,
        }
        # Compile again so the method resolves the fake constructors from this namespace.
        tree = ast.parse(ATTENTION_PATH.read_text())
        cls = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "PreparedBF16GroupedOutputProjection"
        )
        init = next(
            node for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        module = ast.Module(body=[init], type_ignores=[])
        ast.fix_missing_locations(module)
        exec(compile(module, str(ATTENTION_PATH), "exec"), namespace)
        obj = SimpleNamespace()
        namespace["__init__"](obj, source, weights, output, session="session", name="test.output")
        return obj, fake_torch, source, output

    def test_contiguous_source_shares_one_layout_template_without_dummy_source(self):
        obj, fake_torch, source, output = self._run(contiguous=True)
        # Only the 4.00 MiB shared wo_a/wo_b template is allocated; the old code allocated
        # a 16.00 MiB dummy source plus separate 4.00 MiB mid/flat templates (24.00 MiB).
        self.assertEqual(len(fake_torch.zeros_calls), 1)
        shape, dtype, device, storage = fake_torch.zeros_calls[0]
        self.assertEqual(shape, (8 * 256 * 1024,))
        self.assertIs(dtype, _BF16)
        self.assertEqual(device, source.device)
        self.assertEqual(_product(shape) * 2, 4 * (1 << 20))

        wo_a = _FakeBatchedUnquantizedProjection.calls[-1]
        wo_b = _FakeUnquantizedProjection.calls[-1]
        self.assertEqual(obj.mid_shape, (8, 256, 1024))
        self.assertEqual(wo_a.source.shape, (8, 256, 4096))
        self.assertEqual(wo_a.source._strides, (4096, 32768, 1))
        self.assertIs(wo_a.source._storage, source._storage)
        self.assertEqual(wo_a.output.shape, (8, 256, 1024))
        self.assertEqual(wo_a.output._strides, (256 * 1024, 1024, 1))
        self.assertEqual(wo_b.source.shape, (256, 8192))
        self.assertEqual(wo_b.source._strides, (8192, 1))
        self.assertIs(wo_a.output._storage, storage)
        self.assertIs(wo_b.source._storage, storage)
        self.assertIs(wo_b.output, output)
        self.assertIs(obj.plan, wo_b.plan)

    def test_noncontiguous_source_fallback_keeps_old_validation_without_flat_duplicate(self):
        obj, fake_torch, source, _ = self._run(contiguous=False)
        # Fallback still materializes the grouped zero template for validation, but shares
        # the single wo_a/wo_b layout template (16 + 4 = 20 MiB instead of 24 MiB).
        self.assertEqual(len(fake_torch.zeros_calls), 2)
        shapes = [call[0] for call in fake_torch.zeros_calls]
        self.assertEqual(shapes, [(8 * 256 * 1024,), (8, 256, 4096)])
        self.assertEqual(sum(_product(shape) * 2 for shape in shapes), 20 * (1 << 20))
        wo_a = _FakeBatchedUnquantizedProjection.calls[-1]
        wo_b = _FakeUnquantizedProjection.calls[-1]
        self.assertIsNot(wo_a.source._storage, source._storage)
        self.assertEqual(wo_a.source.shape, (8, 256, 4096))
        self.assertIs(wo_a.output._storage, wo_b.source._storage)

    def test_source_has_no_independent_mid_flat_or_dummy_templates(self):
        source = ATTENTION_PATH.read_text()
        cls = next(
            node for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef) and node.name == "PreparedBF16GroupedOutputProjection"
        )
        cls_source = ast.get_source_segment(source, cls)
        self.assertIn("template = torch.zeros((self.groups * tokens * rank,)", cls_source)
        self.assertIn("mid = template.view(self.groups, tokens, rank)", cls_source)
        self.assertIn("flat = template.view(tokens, self.groups * rank)", cls_source)
        self.assertIn("source.view(tokens, self.groups, group_width).transpose(0, 1)", cls_source)
        self.assertNotIn("torch.zeros(self.mid_shape", cls_source)
        self.assertNotIn("torch.zeros((tokens, self.groups * rank)", cls_source)
        # Runtime still uses the dynamic grouped source and fresh wo_b input.
        self.assertIn("self.wo_a(grouped)", cls_source)
        self.assertIn("self.wo_b(mid)", cls_source)


if __name__ == "__main__":
    unittest.main()

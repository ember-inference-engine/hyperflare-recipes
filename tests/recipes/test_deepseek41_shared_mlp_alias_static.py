# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for zero-allocation DeepSeek V4.1 shared-MLP declaration aliasing."""

from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
LIFETIME_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "scratch_lifetime.py"
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"


def _load_lifetime():
    spec = importlib.util.spec_from_file_location("deepseek41_shared_mlp_alias_test", LIFETIME_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


lifetime = _load_lifetime()


class _Dtype:
    def __init__(self, name: str, itemsize: int):
        self.name = name
        self.itemsize = itemsize

    def __str__(self) -> str:
        return f"torch.{self.name}"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Dtype) and (self.name, self.itemsize) == (other.name, other.itemsize)

    def __hash__(self) -> int:
        return hash((self.name, self.itemsize))


class _Device:
    def __init__(self, name: str):
        self.name = name

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Device) and self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)


BF16 = _Dtype("bfloat16", 2)
FP32 = _Dtype("float32", 4)
CPU = _Device("cpu")
CUDA = _Device("cuda")


class _Storage:
    next_ptr = 1 << 20

    def __init__(self, nbytes: int):
        self.nbytes = nbytes
        self._ptr = _Storage.next_ptr
        _Storage.next_ptr += max(256, ((nbytes + 255) // 256) * 256)

    def data_ptr(self) -> int:
        return self._ptr

    def _cdata(self) -> int:
        return self._ptr


class _Tensor:
    def __init__(
        self,
        shape,
        dtype=BF16,
        device=CPU,
        *,
        storage=None,
        byte_offset=0,
        contiguous=True,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._storage = storage or _Storage(math.prod(self.shape) * dtype.itemsize)
        self._byte_offset = byte_offset
        self._contiguous = contiguous

    def numel(self) -> int:
        return math.prod(self.shape) if self.shape else 1

    @property
    def nbytes(self) -> int:
        return self.numel() * self.dtype.itemsize

    def untyped_storage(self):
        return self._storage

    def data_ptr(self) -> int:
        return self._storage.data_ptr() + self._byte_offset

    def is_contiguous(self) -> bool:
        return self._contiguous

    def view(self, *args):
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            shape = tuple(args[0])
        else:
            shape = tuple(args)
        if -1 in shape:
            assert shape.count(-1) == 1
            known = math.prod(dim for dim in shape if dim != -1)
            inferred = self.numel() // known
            shape = tuple(inferred if dim == -1 else dim for dim in shape)
        assert math.prod(shape) == self.numel()
        return _Tensor(
            shape,
            self.dtype,
            self.device,
            storage=self._storage,
            byte_offset=self._byte_offset,
            contiguous=self._contiguous,
        )

    def __getitem__(self, key):
        assert isinstance(key, slice) and key.step in (None, 1)
        assert len(self.shape) == 1
        start = 0 if key.start is None else key.start
        stop = self.shape[0] if key.stop is None else min(key.stop, self.shape[0])
        assert 0 <= start <= stop <= self.shape[0]
        return _Tensor(
            (stop - start,),
            self.dtype,
            self.device,
            storage=self._storage,
            byte_offset=self._byte_offset + start * self.dtype.itemsize,
            contiguous=self._contiguous,
        )


def _roles(tokens=128, world=4, *, query_heads=None, hidden=5120, dtype=BF16, device=CPU):
    heads = query_heads if query_heads is not None else max(1, 64 // world)
    intermediate = 2304 // world
    query = _Tensor((tokens, heads, 512), dtype, device)
    attended = _Tensor((tokens, heads, 512), dtype, device)
    output = _Tensor((tokens, hidden), dtype, device)
    return query, attended, output, intermediate


class TestSharedMLPAlias(unittest.TestCase):
    def test_views_reuse_attention_storage_without_allocation(self):
        tokens, world = 128, 4
        query, attended, output, intermediate = _roles(tokens, world)
        stale = object()
        keep = object()
        examples = {
            ("scratch.shared.gate_up", BF16, CPU): stale,
            ("scratch.shared.intermediate", "bf16", "cpu"): stale,
            "scratch.shared.output": stale,
            ("scratch.shared.0", BF16, CPU): stale,
            ("scratch.shared.1", BF16, CPU): stale,
            ("scratch.shared.2", BF16, CPU): stale,
            ("scratch.keep", BF16, CPU): keep,
        }
        result = lifetime.alias_shared_mlp_declaration(
            tokens=tokens,
            hidden_size=5120,
            intermediate_size=intermediate,
            query=query,
            attended=attended,
            output=output,
            examples=examples,
        )
        self.assertIsNotNone(result)
        gate_up, mid, out = result
        self.assertEqual(gate_up.shape, (tokens, 2 * intermediate))
        self.assertEqual(mid.shape, (tokens, intermediate))
        self.assertEqual(out.shape, (tokens, 5120))
        self.assertEqual(gate_up.dtype, BF16)
        self.assertEqual(mid.dtype, BF16)
        self.assertEqual(out.dtype, BF16)
        self.assertTrue(gate_up.is_contiguous())
        self.assertTrue(mid.is_contiguous())
        self.assertTrue(out.is_contiguous())
        self.assertEqual(gate_up.data_ptr(), query.data_ptr())
        self.assertEqual(mid.data_ptr(), attended.data_ptr())
        self.assertIs(out, output)
        self.assertIs(gate_up.untyped_storage(), query.untyped_storage())
        self.assertIs(mid.untyped_storage(), attended.untyped_storage())
        self.assertIs(out.untyped_storage(), output.untyped_storage())
        self.assertEqual(examples, {("scratch.keep", BF16, CPU): keep})
        # The three aliased view regions remain pairwise disjoint.
        ranges = [
            (t.data_ptr(), t.data_ptr() + t.nbytes)
            for t in (gate_up, mid, out)
        ]
        for index, (left_start, left_end) in enumerate(ranges):
            for right_start, right_end in ranges[index + 1:]:
                self.assertFalse(max(left_start, right_start) < min(left_end, right_end))

    def test_fallback_then_success_removes_production_indexed_keys(self):
        tokens, world = 128, 4
        query, attended, output, intermediate = _roles(tokens, world)
        old = object()
        examples = {
            ("scratch.shared.0", BF16, CPU): old,
            ("scratch.shared.1", BF16, CPU): old,
            ("scratch.shared.2", BF16, CPU): old,
        }
        before = dict(examples)
        # First call fails closed on a non-tensor placeholder, mimicking a fallback
        # allocation that registers `_DeclarationBuffers` numeric role keys.
        self.assertIsNone(
            lifetime.alias_shared_mlp_declaration(
                tokens=tokens,
                hidden_size=5120,
                intermediate_size=intermediate,
                query=object(),
                attended=attended,
                output=output,
                examples=examples,
            )
        )
        self.assertEqual(examples, before)
        result = lifetime.alias_shared_mlp_declaration(
            tokens=tokens,
            hidden_size=5120,
            intermediate_size=intermediate,
            query=query,
            attended=attended,
            output=output,
            examples=examples,
        )
        self.assertIsNotNone(result)
        self.assertEqual(examples, {})

    def test_supported_world_capacities_and_byte_arithmetic(self):
        for world in (1, 2, 4, 8, 16):
            tokens = 32
            query, attended, output, intermediate = _roles(tokens, world)
            result = lifetime.alias_shared_mlp_declaration(
                tokens=tokens,
                hidden_size=5120,
                intermediate_size=intermediate,
                query=query,
                attended=attended,
                output=output,
            )
            self.assertIsNotNone(result, f"world={world}")
            self.assertEqual(result[0].shape, (tokens, 2 * intermediate))
            self.assertEqual(result[1].shape, (tokens, intermediate))

        per_token_bytes = (2 * 2304 + 2304 + 5120) * 2
        self.assertEqual(per_token_bytes, 24_064)
        self.assertEqual(4096 * per_token_bytes, 98_566_144)
        self.assertEqual(4096 * per_token_bytes, 94 * 1024 * 1024)
        self.assertEqual(2048 * per_token_bytes, 49_283_072)
        self.assertEqual(1792 * per_token_bytes, 43_122_688)
        narrow_rows, narrow_world = 224, 4
        narrow_intermediate = 2304 // narrow_world
        narrow_per_token = (2 * narrow_intermediate + narrow_intermediate + 5120) * 2
        self.assertEqual(narrow_rows * narrow_per_token, 3_067_904)

    def test_fail_closed_fallbacks_leave_examples_untouched(self):
        tokens, world = 128, 4
        query, attended, output, intermediate = _roles(tokens, world)
        examples = {("scratch.shared.gate_up", BF16, CPU): object()}
        before = dict(examples)

        def attempt(q=query, a=attended, o=output, inter=intermediate):
            return lifetime.alias_shared_mlp_declaration(
                tokens=tokens,
                hidden_size=5120,
                intermediate_size=inter,
                query=q,
                attended=a,
                output=o,
                examples=examples,
            )

        # Non-tensor placeholders and objects without view support.
        self.assertIsNone(attempt(q=object()))
        self.assertIsNone(attempt(q=[query]))

        # Insufficient attention capacity (32 elements/token < 1152 gate-up width).
        tight_q, tight_a, tight_o, _ = _roles(tokens, world, query_heads=1)
        # 1 head * 512 = 512 < 2 * 576; make attended large enough to isolate query.
        self.assertIsNone(attempt(q=tight_q, a=attended, o=output))

        # Dtype, device, shape, and contiguity mismatches fail closed.
        self.assertIsNone(attempt(q=_Tensor(query.shape, FP32, CPU)))
        self.assertIsNone(attempt(o=_Tensor(output.shape, BF16, CUDA)))
        self.assertIsNone(attempt(o=_Tensor((tokens, 4096), BF16, CPU)))
        self.assertIsNone(attempt(q=_Tensor(query.shape, BF16, CPU, contiguous=False)))
        self.assertEqual(examples, before)

        # Invalid dimensions are programming errors, not silent fallbacks.
        with self.assertRaises(ValueError):
            lifetime.alias_shared_mlp_declaration(
                tokens=0,
                hidden_size=5120,
                intermediate_size=intermediate,
                query=query,
                attended=attended,
                output=output,
            )
        with self.assertRaises(TypeError):
            lifetime.alias_shared_mlp_declaration(
                tokens=tokens,
                hidden_size=5120,
                intermediate_size=intermediate,
                query=query,
                attended=attended,
                output=output,
                examples=[],
            )


class TestSharedMLPAliasWiring(unittest.TestCase):
    def test_decoder_allocate_uses_alias_before_fallback_and_keeps_lifetime_call(self):
        tree = ast.parse(DECODER_PATH.read_text(encoding="utf-8"), filename=str(DECODER_PATH))
        scratch_cls = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Scratch"
        )
        allocate = next(
            node
            for node in scratch_cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "allocate"
        )
        names = [node.id for node in ast.walk(allocate) if isinstance(node, ast.Name)]
        self.assertIn("alias_shared_mlp_declaration", names)
        self.assertIn("alias_scratch_lifetime_slabs", names)
        self.assertIn("shared_views", names)

        if_nodes = [node for node in ast.walk(allocate) if isinstance(node, ast.If)]
        alias_if = next(
            node
            for node in if_nodes
            if any(isinstance(name, ast.Name) and name.id == "shared_views" for name in ast.walk(node.test))
        )
        self.assertTrue(
            any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "MLPScratch"
                and len(call.args) == 1
                and isinstance(call.args[0], ast.Starred)
                and isinstance(call.args[0].value, ast.Name)
                and call.args[0].value.id == "shared_views"
                for statement in alias_if.body
                for call in ast.walk(statement)
            )
        )
        self.assertTrue(
            any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "allocate"
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "MLPScratch"
                for statement in alias_if.orelse
                for call in ast.walk(statement)
            )
        )
        lifetime_calls = [
            node
            for node in ast.walk(allocate)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "alias_scratch_lifetime_slabs"
        ]
        self.assertEqual(len(lifetime_calls), 1)
        alias_calls = [
            node
            for node in ast.walk(allocate)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "alias_shared_mlp_declaration"
        ]
        self.assertEqual(len(alias_calls), 1)
        self.assertLess(alias_calls[0].lineno, lifetime_calls[0].lineno)
        fallback_allocates = [
            node
            for node in ast.walk(allocate)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "allocate"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "MLPScratch"
        ]
        self.assertEqual(len(fallback_allocates), 1)
        buffers_kw = next(
            kw for kw in fallback_allocates[0].keywords if kw.arg == "buffers"
        )
        self.assertIsInstance(buffers_kw.value, ast.Call)
        self.assertIsInstance(buffers_kw.value.func, ast.Name)
        self.assertEqual(buffers_kw.value.func.id, "sub_buffers")
        self.assertEqual(
            [arg.value for arg in buffers_kw.value.args if isinstance(arg, ast.Constant)],
            ["scratch.shared"],
        )


if __name__ == "__main__":
    unittest.main()

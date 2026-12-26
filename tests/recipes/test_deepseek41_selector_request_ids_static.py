# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks for the shared per-forward selector request-id vector."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
ATTENTION_PATH = (
    REPO_ROOT
    / "hyperflare_recipes"
    / "recipes"
    / "deepseek41"
    / "attention.py"
)


class _TraceTensor:
    def __init__(self, rows, *, value=None, ops=None):
        self.shape = (rows,)
        self.value = value
        self.ops = [] if ops is None else ops

    def clamp(self, lo, hi):
        self.ops.append(("clamp", lo, hi))
        return _TraceTensor(self.shape[0], value=("clamped", self, lo, hi), ops=self.ops)

    def to(self, dtype):
        self.ops.append(("to", dtype))
        return _TraceTensor(self.shape[0], value=("cast", self.value, dtype), ops=self.ops)

    def contiguous(self):
        self.ops.append(("contiguous",))
        return self

    def __getitem__(self, item):
        assert isinstance(item, slice) and item.start is None
        stop = self.shape[0] if item.stop is None else item.stop
        return _TraceTensor(stop, value=("slice", self.value, stop), ops=self.ops)


class _FakeTorch:
    int32 = "int32"

    def __init__(self):
        self.ops = []


def _load_helpers():
    tree = ast.parse(ATTENTION_PATH.read_text())
    wanted = {"_selector_request_ids", "_resolve_selector_request_ids"}
    selected = [node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {node.name for node in selected} == wanted
    module = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(module)
    fake_torch = _FakeTorch()
    namespace = {"torch": fake_torch}
    exec(compile(module, str(ATTENTION_PATH), "exec"), namespace)
    return namespace, tree, fake_torch


class SelectorRequestIdsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helpers, cls.tree, cls.fake_torch = _load_helpers()

    def test_shared_vector_clamps_and_casts_once(self) -> None:
        torch = _FakeTorch()
        self.helpers["torch"] = torch
        metadata = type("Metadata", (), {})()
        metadata.page_table = _TraceTensor(8)
        metadata.requests = _TraceTensor(128)
        result = self.helpers["_selector_request_ids"](metadata)
        self.assertEqual(metadata.requests.ops, [("clamp", 0, 7), ("to", "int32"), ("contiguous",)])
        self.assertEqual(result.shape, (128,))
        self.assertEqual(torch.ops, [])

    def test_missing_or_empty_request_table_returns_none(self) -> None:
        metadata = type("Metadata", (), {})()
        metadata.page_table = None
        metadata.requests = _TraceTensor(4)
        self.assertIsNone(self.helpers["_selector_request_ids"](metadata))
        metadata.page_table = _TraceTensor(0)
        self.assertIsNone(self.helpers["_selector_request_ids"](metadata))

    def test_resolution_prefers_shared_vector_without_ops(self) -> None:
        torch = _FakeTorch()
        self.helpers["torch"] = torch
        shared = _TraceTensor(64, value="shared")
        metadata = type("Metadata", (), {})()
        metadata.page_table = _TraceTensor(8)
        metadata.requests = _TraceTensor(64, value="raw")
        resolved = self.helpers["_resolve_selector_request_ids"](metadata, shared, None, None, 25)
        self.assertEqual(resolved.shape, (25,))
        self.assertEqual(shared.ops, [])
        self.assertEqual(metadata.requests.ops, [])
        self.assertEqual(torch.ops, [])

    def test_resolution_falls_back_for_remapped_or_short_request_ids(self) -> None:
        torch = _FakeTorch()
        self.helpers["torch"] = torch
        metadata = type("Metadata", (), {})()
        metadata.page_table = _TraceTensor(8)
        metadata.requests = _TraceTensor(64, value="raw")
        shared = _TraceTensor(4, value="short")
        resolved = self.helpers["_resolve_selector_request_ids"](metadata, shared, None, None, 25)
        self.assertEqual(resolved.shape, (25,))
        self.assertEqual(shared.ops, [])
        # page-table clamp happened on a slice of metadata.requests, not on shared.
        self.assertIn(("clamp", 0, 7), metadata.requests.ops)
        self.assertIn(("to", "int32"), metadata.requests.ops)

        metadata.requests = _TraceTensor(64, value="raw2")
        shard = type("Shard", (), {"requests": _TraceTensor(40, value="shard")})()
        resolved = self.helpers["_resolve_selector_request_ids"](metadata, shared, shard, None, 25)
        self.assertEqual(resolved.shape, (25,))
        self.assertIn(("clamp", 0, 7), shard.requests.ops)

        full_shared = _TraceTensor(64, value="shared_full")
        remapped = _TraceTensor(64, value="ranked")
        resolved = self.helpers["_resolve_selector_request_ids"](
            metadata, full_shared, None, lambda full: remapped, 25)
        self.assertEqual(resolved.shape, (25,))
        self.assertEqual(full_shared.ops, [])
        self.assertIn(("clamp", 0, 7), remapped.ops)
        self.assertIn(("to", "int32"), remapped.ops)

    def test_geometry_and_call_sites_wire_shared_vector_once_per_forward(self) -> None:
        source = ATTENTION_PATH.read_text()
        # Geometry carries the optional shared field.
        geom = next(node for node in self.tree.body
                    if isinstance(node, ast.ClassDef) and node.name == "AttentionGeometry")
        fields = {node.target.id: node for node in geom.body
                  if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)}
        self.assertIn("selector_request_ids", fields)
        self.assertIsInstance(fields["selector_request_ids"].value, ast.Constant)
        self.assertIsNone(fields["selector_request_ids"].value.value)

        # AttentionIndices owns the opt-in flag (default off) and __call__ computes
        # the vector at both geometry return sites only when requested.
        indices_cls = next(node for node in self.tree.body
                           if isinstance(node, ast.ClassDef) and node.name == "AttentionIndices")
        init = next(node for node in indices_cls.body
                    if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        init_text = ast.unparse(init)
        self.assertIn("self.need_selector_request_ids = False", init_text)
        call = next(node for node in indices_cls.body
                    if isinstance(node, ast.FunctionDef) and node.name == "__call__")
        returns = [node for node in ast.walk(call)
                   if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Name)
                   and node.func.id == "AttentionGeometry"]
        self.assertEqual(len(returns), 2)
        for node in returns:
            kw = {keyword.arg: keyword.value for keyword in node.keywords}
            self.assertIn("selector_request_ids", kw)
            value = kw["selector_request_ids"]
            self.assertIsInstance(value, ast.IfExp)
            self.assertIn("need_selector_request_ids", ast.unparse(value.test))
            names = [n.func.id for n in ast.walk(value.body)
                     if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
            self.assertIn("_selector_request_ids", names)
            self.assertIsInstance(value.orelse, ast.Constant)
            self.assertIsNone(value.orelse.value)

        # _run_selectors delegates to the resolver, and both selector call sites pass
        # the geometry vector when the full request mapping applies.
        attention_cls = next(node for node in self.tree.body
                             if isinstance(node, ast.ClassDef) and node.name == "PreparedAttention")
        prepared_init = next(node for node in attention_cls.body
                             if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        init_text = ast.unparse(prepared_init)
        self.assertIn("self.window_metadata.need_selector_request_ids = True", init_text)
        self.assertIn("self.use_request_page_table", init_text)
        self.assertIn("uses_multiquery", init_text)
        self.assertIn("self.row_shard_attention", init_text)
        run_selectors = next(node for node in attention_cls.body
                             if isinstance(node, ast.FunctionDef) and node.name == "_run_selectors")
        resolver_calls = [node for node in ast.walk(run_selectors)
                          if isinstance(node, ast.Call)
                          and isinstance(node.func, ast.Name)
                          and node.func.id == "_resolve_selector_request_ids"]
        self.assertEqual(len(resolver_calls), 1)
        selector_calls = [node for node in ast.walk(attention_cls)
                          if isinstance(node, ast.Call)
                          and isinstance(node.func, ast.Attribute)
                          and node.func.attr == "_run_selectors"]
        self.assertEqual(len(selector_calls), 2)
        for node in selector_calls:
            kw = {keyword.arg: keyword.value for keyword in node.keywords}
            self.assertIn("request_ids", kw)
            self.assertIn("selector_request_ids", ast.unparse(kw["request_ids"]))
        # No per-layer clamp/cast remains directly in _run_selectors.
        self.assertNotIn(".clamp(", ast.unparse(run_selectors))


if __name__ == "__main__":
    unittest.main()

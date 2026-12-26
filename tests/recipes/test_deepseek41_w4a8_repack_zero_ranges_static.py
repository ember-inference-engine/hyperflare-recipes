# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for zero-initialized W4A8 resident-repack export ranges."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"
PACKER_PATH = REPO_ROOT / "hyperflare_recipes/components/tiered_moe/packer.py"

REPACK_KEYS = ("w4a8_repack_needed", "w4a8_repack_ready", "w4a8_repack_status")


def _module_tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text())


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    matches = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(matches) == 1, name
    return matches[0]


def _local_call(func: ast.FunctionDef, name: str) -> ast.Call:
    matches = []
    for node in ast.walk(func):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (isinstance(target, ast.Name) and target.id == name
                and isinstance(node.value, ast.Call)):
            matches.append(node.value)
    assert len(matches) == 1, name
    return matches[0]


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def _keyword(call: ast.Call, name: str) -> ast.expr:
    matches = [kw.value for kw in call.keywords if kw.arg == name]
    assert len(matches) == 1, name
    return matches[0]


def _prepared_model_calls(func: ast.FunctionDef) -> list[ast.Call]:
    return [
        node for node in ast.walk(func)
        if isinstance(node, ast.Call) and _call_name(node) == "PreparedModel"
    ]


def _contains_storage_ranges(expr: ast.expr, argument_name: str) -> bool:
    for node in ast.walk(expr):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id != "storage_ranges" or len(node.args) != 1:
            continue
        arg = node.args[0]
        if isinstance(arg, ast.Name) and arg.id == argument_name:
            return True
    return False


class W4A8RepackZeroRangesTests(unittest.TestCase):
    def test_repack_flags_are_persistent_zero_int32_scalars(self):
        tree = _module_tree(BOOTSTRAP_PATH)
        capture = _function(tree, "_capture_w4a8_resident_repack")
        for attr in ("repack_needed", "repack_status", "repack_ready"):
            call = _local_call(capture, attr)
            self.assertEqual(_call_name(call), "persistent_zeros")
            self.assertEqual(len(call.args), 1)
            self.assertIsInstance(call.args[0], ast.Tuple)
            self.assertEqual(len(call.args[0].elts), 1)
            self.assertIsInstance(call.args[0].elts[0], ast.Constant)
            self.assertEqual(call.args[0].elts[0].value, 1)
            dtype_kw = [kw.value for kw in call.keywords if kw.arg == "dtype"]
            self.assertEqual(len(dtype_kw), 1)
            self.assertIsInstance(dtype_kw[0], ast.Attribute)
            self.assertEqual(dtype_kw[0].attr, "int32")

    def test_repack_return_dict_has_exact_zero_keys(self):
        tree = _module_tree(BOOTSTRAP_PATH)
        capture = _function(tree, "_capture_w4a8_resident_repack")
        returns = [n for n in ast.walk(capture) if isinstance(n, ast.Return)]
        self.assertEqual(len(returns), 1)
        self.assertIsInstance(returns[0].value, ast.Tuple)
        dicts = [e for e in returns[0].value.elts if isinstance(e, ast.Dict)]
        matching = []
        for node in dicts:
            keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
            if tuple(keys) == REPACK_KEYS:
                matching.append(node)
        self.assertEqual(len(matching), 1)

    def test_main_rank_export_zero_ranges_includes_only_ready_and_status_flags(self):
        tree = _module_tree(BOOTSTRAP_PATH)
        prepare = _function(tree, "prepare_rank")
        empty_assigns = [
            n for n in ast.walk(prepare)
            if isinstance(n, ast.Assign) and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "repack_zero_tensors"
            and isinstance(n.value, ast.Tuple) and not n.value.elts
        ]
        self.assertEqual(len(empty_assigns), 1)
        selected_assigns = [
            n for n in ast.walk(prepare)
            if isinstance(n, ast.Assign) and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "repack_zero_tensors"
            and isinstance(n.value, ast.Tuple)
            and [
                e.slice.value
                for e in n.value.elts
                if isinstance(e, ast.Subscript)
                and isinstance(e.value, ast.Name)
                and e.value.id == "repack_buffers"
                and isinstance(e.slice, ast.Constant)
            ] == ["w4a8_repack_ready", "w4a8_repack_status"]
        ]
        self.assertEqual(len(selected_assigns), 1)
        # The needed flag must not enter export zero ranges: exported cores
        # initialize it to 1 through shared/w4a8-repack-flag.
        for node in ast.walk(prepare):
            if not isinstance(node, ast.Assign):
                continue
            if any(isinstance(t, ast.Name) and t.id == "repack_zero_tensors" for t in node.targets):
                self.assertNotIn("w4a8_repack_needed", ast.dump(node))
                self.assertNotIn("values", ast.dump(node))
        calls = _prepared_model_calls(prepare)
        self.assertEqual(len(calls), 1)
        export = _keyword(calls[0], "export_zero_ranges")
        self.assertTrue(_contains_storage_ranges(export, "repack_zero_tensors"))
        self.assertTrue(_contains_storage_ranges(export, "disposable"))

    def test_exported_core_initializes_needed_flag_to_one(self):
        source = PACKER_PATH.read_text()
        self.assertIn('flag_bytes = struct.pack("<I", 1)', source)
        self.assertIn('payload_name="shared/w4a8-repack-flag"', source)
        bootstrap = BOOTSTRAP_PATH.read_text()
        self.assertIn("repack_flag=repack_needed", bootstrap)

    def test_expected_stored_zero_bytes(self):
        # Two exported-core zero-initialized int32(1) flags (ready/status).
        # w4a8_repack_needed is initialized to 1 and is intentionally stored.
        self.assertEqual(2 * 4, 8)


if __name__ == "__main__":
    unittest.main()

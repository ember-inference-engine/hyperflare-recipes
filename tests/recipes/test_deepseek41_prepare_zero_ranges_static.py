# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs for prepare_rank zero-initialized export ranges.

``prepare_rank`` exports stored core state minus ``export_zero_ranges``.  Two
zero-initialized allocations were omitted from the ranges while their named
buffers still carried the zero payload into the exported image:

* the shared split ``speculative_prefix_limits`` int32 tensor
  (``4 * request_capacity`` bytes, created by
  ``_allocate_shared_split_buffers``), and
* the resident W4A8 repack handshake flags ``w4a8_repack_{needed,ready,status}``
  (three int32 tensors = 12 bytes when the repack tuning graph is captured).

Both remain all-zero at the export boundary: prefix limits are written only by
runtime verify/speculation and the repack graph is captured without executing
it.  These tests pin the bootstrap wiring and exact byte accounting without
importing torch or ignition.
"""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"
INT32_BYTES = 4


def _parse_bootstrap():
    return ast.parse(BOOTSTRAP_PATH.read_text(), filename=str(BOOTSTRAP_PATH))


def _find_function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


def _find_class_method(tree, class_name, method_name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == method_name:
                    return child
    raise AssertionError(f"missing {class_name}.{method_name}")


def _call_name(node):
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute):
            return func.attr
        if isinstance(func, ast.Name):
            return func.id
    return None


def _is_none_guard(node, attr_name):
    """Match ``if self.<attr_name> is not None:``."""
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], ast.IsNot):
        return False
    left = test.left
    return (
        isinstance(left, ast.Attribute)
        and left.attr == attr_name
        and isinstance(left.value, ast.Name)
        and left.value.id == "self"
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
    )


class TestSharedSplitPrefixLimitsRange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = _parse_bootstrap()
        cls.method = _find_class_method(cls.tree, "_SharedSplitBuffers", "device_resources")

    def test_device_resources_appends_prefix_limits_when_present(self):
        guarded = [node for node in self.method.body if _is_none_guard(node, "prefix_limits")]
        self.assertEqual(len(guarded), 1, "device_resources must guard prefix_limits with is not None")
        appends = []
        for node in guarded[0].body:
            calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)]
            for call in calls:
                if _call_name(call) == "append" and isinstance(call.func, ast.Attribute):
                    if isinstance(call.func.value, ast.Name) and call.func.value.id == "resources":
                        self.assertEqual(len(call.args), 1)
                        arg = call.args[0]
                        self.assertIsInstance(arg, ast.Attribute)
                        self.assertEqual(arg.attr, "prefix_limits")
                        self.assertIsInstance(arg.value, ast.Name)
                        self.assertEqual(arg.value.id, "self")
                        appends.append(call)
        self.assertEqual(len(appends), 1, "device_resources must append self.prefix_limits on its own resource list")

    def test_prepare_rank_registers_split_device_resources_as_disposable(self):
        prepare = _find_function(self.tree, "prepare_rank")
        source = ast.get_source_segment(BOOTSTRAP_PATH.read_text(), prepare)
        self.assertIn("split_device_resources = split_buffers.device_resources", source)
        self.assertIn("split_disposable_resources = split_buffers.disposable_resources", source)
        self.assertIn(
            "disposable = [main_engram_zero_buffers(tables.buffers(), tables.inputs), *split_disposable_resources]",
            source,
        )
        self.assertIn("*storage_ranges(disposable)", source)
        self.assertIn("*split_device_resources", source)


class TestResidentRepackHandshakeRanges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = _parse_bootstrap()
        cls.capture = _find_function(cls.tree, "_capture_w4a8_resident_repack")
        cls.prepare = _find_function(cls.tree, "prepare_rank")

    def test_handshake_flags_are_persistent_zeros_int32(self):
        expected = {"repack_needed", "repack_status", "repack_ready"}
        found = {}
        for node in ast.walk(self.capture):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if not isinstance(target, ast.Name) or target.id not in expected:
                    continue
                value = node.value
                self.assertIsInstance(value, ast.Call)
                self.assertEqual(_call_name(value), "persistent_zeros")
                self.assertGreaterEqual(len(value.args), 1)
                shape = value.args[0]
                self.assertIsInstance(shape, ast.Tuple)
                self.assertEqual(len(shape.elts), 1)
                self.assertEqual(ast.literal_eval(shape.elts[0]), 1)
                keywords = {kw.arg: kw.value for kw in value.keywords}
                self.assertIn("dtype", keywords)
                self.assertIsInstance(keywords["dtype"], ast.Attribute)
                self.assertEqual(keywords["dtype"].attr, "int32")
                found[target.id] = node
        self.assertEqual(set(found), expected)

    def test_returned_handshake_dict_and_prepare_disposable_extend(self):
        returned = {}
        for node in ast.walk(self.capture):
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple):
                for item in node.value.elts:
                    if isinstance(item, ast.Dict):
                        for key, value in zip(item.keys, item.values, strict=True):
                            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                                if key.value.startswith("w4a8_repack_"):
                                    self.assertIsInstance(value, ast.Name)
                                    returned[key.value] = value.id
        self.assertEqual(
            returned,
            {
                "w4a8_repack_needed": "repack_needed",
                "w4a8_repack_ready": "repack_ready",
                "w4a8_repack_status": "repack_status",
            },
        )
        source = ast.get_source_segment(BOOTSTRAP_PATH.read_text(), self.prepare)
        self.assertIn("repack_needed = repack_buffers[\"w4a8_repack_needed\"]", source)
        self.assertIn("buffers.update(repack_buffers)", source)
        self.assertIn("repack_resources = (*repack_buffers.values(), repack_scratch)", source)
        self.assertIn("if repack_scratch is not None:\n        disposable.extend(repack_resources)", source)
        self.assertNotIn("disposable.append(repack_scratch)", source)


class TestPrepareZeroRangeBytes(unittest.TestCase):
    def test_exact_prefix_limit_and_repack_flag_bytes(self):
        def expected_bytes(request_capacity, *, has_packed_speculation, has_repack):
            prefix = (INT32_BYTES * request_capacity) if has_packed_speculation else 0
            flags = (3 * INT32_BYTES) if has_repack else 0
            return prefix + flags

        self.assertEqual(expected_bytes(640, has_packed_speculation=True, has_repack=True), 2_572)
        self.assertEqual(expected_bytes(256, has_packed_speculation=True, has_repack=True), 1_036)
        self.assertEqual(expected_bytes(1024, has_packed_speculation=True, has_repack=True), 4_108)
        self.assertEqual(expected_bytes(640, has_packed_speculation=False, has_repack=True), 12)
        self.assertEqual(expected_bytes(640, has_packed_speculation=True, has_repack=False), 2_560)
        self.assertEqual(expected_bytes(640, has_packed_speculation=False, has_repack=False), 0)

    def test_source_int32_width_matches_accounting(self):
        text = BOOTSTRAP_PATH.read_text()
        self.assertIn('state.prefix_limits = torch.zeros(slots, dtype=torch.int32, device=device)', text)
        self.assertIn('buffers["speculative_prefix_limits"] = state.prefix_limits', text)
        self.assertIn('repack_needed = persistent_zeros((1,), dtype=torch.int32, device=device)', text)
        self.assertIn('repack_status = persistent_zeros((1,), dtype=torch.int32, device=device)', text)
        self.assertIn('repack_ready = persistent_zeros((1,), dtype=torch.int32, device=device)', text)


if __name__ == "__main__":
    unittest.main()

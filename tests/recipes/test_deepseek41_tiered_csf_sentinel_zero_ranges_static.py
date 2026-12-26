# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks that the persistent -1 CSF active-ID sentinel stays stored."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_PATH = REPO_ROOT / "hyperflare_recipes/components/tiered_moe/runtime.py"
HELPER_PATH = REPO_ROOT / "hyperflare_recipes/components/tiered_moe/csf_sentinel_zero.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location("_csf_sentinel_zero", HELPER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _FakeTensor:
    def __init__(self, pointer: int, numel: int, element_size: int):
        self._pointer = pointer
        self._numel = numel
        self._element_size = element_size

    def data_ptr(self) -> int:
        return self._pointer

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._element_size


def _class_method(source: str, class_name: str, method_name: str) -> ast.FunctionDef:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"{class_name}.{method_name} not found")


class TieredCsfSentinelZeroRangesStaticTest(unittest.TestCase):
    def test_helper_excludes_only_sentinel_identity(self) -> None:
        helper = _load_helper()
        sentinel = _FakeTensor(100, 128, 4)
        other = _FakeTensor(200, 16, 2)
        self.assertEqual(
            helper.exclude_csf_active_ids([sentinel, other], sentinel),
            (other,),
        )
        self.assertEqual(helper.exclude_csf_active_ids([other], None), (other,))
        self.assertEqual(helper.CSF_ACTIVE_IDS_SENTINEL_ROLE, "stg_csf_active_ids")

    def test_sentinel_is_initialized_with_minus_one(self) -> None:
        source = RUNTIME_PATH.read_text()
        tree = ast.parse(source)
        assignments = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Attribute) and t.attr == "stg_csf_active_ids"
                    for t in node.targets)
        ]
        self.assertEqual(len(assignments), 1)
        call = assignments[0].value
        self.assertIsInstance(call, ast.Call)
        self.assertIsInstance(call.func, ast.Name)
        self.assertEqual(call.func.id, "persistent_copy")
        full = call.args[0]
        self.assertIsInstance(full, ast.Call)
        self.assertIsInstance(full.func, ast.Attribute)
        self.assertEqual(full.func.attr, "full")
        self.assertEqual(ast.literal_eval(full.args[1]), -1)
        keywords = {kw.arg: kw.value for kw in full.keywords}
        self.assertIsInstance(keywords["dtype"], ast.Attribute)
        self.assertEqual(keywords["dtype"].attr, "int32")
        self.assertIsInstance(keywords["device"], ast.Attribute)
        self.assertEqual(keywords["device"].attr, "device")
        self.assertIn("record_numeric_tensor(self.stg_csf_active_ids)", source)

    def test_zero_ranges_filters_sentinel_but_keeps_existing_tensors(self) -> None:
        source = RUNTIME_PATH.read_text()
        method = _class_method(source, "TieredMoeRuntime", "zero_ranges")
        method_source = ast.get_source_segment(source, method)
        assert method_source is not None
        tree = ast.parse(method_source)
        filter_calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "exclude_csf_active_ids"
        ]
        self.assertEqual(len(filter_calls), 1)
        self.assertEqual(len(filter_calls[0].args), 2)
        second = filter_calls[0].args[1]
        self.assertIsInstance(second, ast.Attribute)
        self.assertEqual(second.attr, "stg_csf_active_ids")
        for kept in (
            "self.stg_csf_exp_w1s", "self.stg_csf_exp_w2s", "self.prefill_wave_tensors",
            "self.vram_owner", "self.ram_owner", "self.vram_slot_n_cmds",
        ):
            self.assertIn(kept, method_source)
        for sibling_sentinel in ("self.active_expert_ids", "self.wait_comp_slots"):
            self.assertNotIn(sibling_sentinel, method_source)

    def test_helper_has_no_runtime_or_cuda_dependencies(self) -> None:
        tree = ast.parse(HELPER_PATH.read_text())
        imports = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        for node in imports:
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                self.assertNotIn("torch", name)
                self.assertNotIn("ignition", name)


if __name__ == "__main__":
    unittest.main()

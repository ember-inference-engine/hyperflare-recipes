# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU tests for TieredMoE zero-initialized state export zero ranges."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RUNTIME_PATH = REPO_ROOT / "hyperflare_recipes/components/tiered_moe/runtime.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"
ZERO_ROLES_PATH = REPO_ROOT / "hyperflare_recipes/components/tiered_moe/zero_roles.py"

SENTINEL_ATTRS = {
    "vram_slot",
    "ram_slot",
    "inflight_slot",
    "inflight_comp",
    "ram_inflight_slot",
    "ram_inflight_comp",
    "vram_owner",
    "vram_slot_comp",
    "ram_owner",
    "ram_slot_comp",
    "prefill_slot_map",
    "prefill_wave_slots",
    "prefill_wave_comp",
    "prefill_wave_rslots",
    "control_tensor",
    "expert_rate_all",
    "rate_bytes",
}


def _load_zero_roles():
    spec = importlib.util.spec_from_file_location("tiered_moe_zero_roles_test", ZERO_ROLES_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _runtime_ast():
    tree = ast.parse(RUNTIME_PATH.read_text())
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TieredMoeRuntime"]
    assert len(classes) == 1
    cls = classes[0]
    methods = {n.name: n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    return tree, methods


def _self_attr_calls(func: ast.FunctionDef) -> dict[str, str]:
    calls: dict[str, str] = {}
    for node in ast.walk(func):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (not isinstance(target, ast.Attribute) or not isinstance(target.value, ast.Name)
                or target.value.id != "self" or not isinstance(node.value, ast.Call)):
            continue
        func_name = node.value.func
        if isinstance(func_name, ast.Name):
            calls[target.attr] = func_name.id
    return calls


class TieredStateZeroRangesTests(unittest.TestCase):
    def test_zero_roles_list_is_exact_and_stdlib_only(self):
        mod = _load_zero_roles()
        self.assertEqual(
            mod.ZERO_STATE_ATTRS,
            (
                "device_completions",
                "comp_slot_expected",
                "dir_meta",
                "init_status",
                "inflight_is_bypass",
                "inflight_cookie",
                "ram_inflight_cookie",
                "admit_score",
                "active_count",
                "gather_src_slots",
                "wait_cookies",
            ),
        )
        self.assertTrue(mod.ZERO_STATE_ATTRS)
        self.assertFalse(set(mod.ZERO_STATE_ATTRS) & SENTINEL_ATTRS)

    def test_zero_state_tensors_preserves_source_order_and_identity(self):
        mod = _load_zero_roles()

        class FakeTensor:
            def __init__(self, numel: int, element_size: int, tag: str):
                self._numel = numel
                self._element_size = element_size
                self.tag = tag

            def data_ptr(self) -> int:
                return 0x10000 + self.tag

            def numel(self) -> int:
                return self._numel

            def element_size(self) -> int:
                return self._element_size

        class FakeRuntime:
            pass

        rt = FakeRuntime()
        expected = []
        for index, name in enumerate(mod.ZERO_STATE_ATTRS):
            tensor = FakeTensor(1, 1, index)
            setattr(rt, name, tensor)
            expected.append(tensor)
        for name in SENTINEL_ATTRS:
            setattr(rt, name, FakeTensor(1, 1, 1000))
        self.assertEqual(mod.zero_state_tensors(rt), tuple(expected))

    def test_expected_stored_zero_bytes_at_defaults_and_witness(self):
        mod = _load_zero_roles()
        completion_slots = 8192
        layers, experts, s_active = 61, 256, 128
        total_experts = layers * experts
        shapes = {
            "device_completions": (completion_slots * 8, 1),
            "comp_slot_expected": (completion_slots * 8, 1),
            "dir_meta": ((16 + 4 * layers) * 8, 1),
            "init_status": (4, 1),
            "inflight_is_bypass": (total_experts * 4, 1),
            "inflight_cookie": (total_experts * 8, 1),
            "ram_inflight_cookie": (total_experts * 8, 1),
            "admit_score": (total_experts * 4, 1),
            "active_count": (4, 1),
            "gather_src_slots": (s_active * 4, 1),
            "wait_cookies": (s_active * 8, 1),
        }
        self.assertEqual(set(shapes), set(mod.ZERO_STATE_ATTRS))
        self.assertEqual(shapes["device_completions"][0] + shapes["comp_slot_expected"][0], 131072)
        self.assertEqual(sum(numel * size for numel, size in shapes.values()), 509480)

    def test_runtime_source_allocates_every_zero_role_with_persistent_zeros(self):
        mod = _load_zero_roles()
        _, methods = _runtime_ast()
        calls = _self_attr_calls(methods["__init__"])
        for name in mod.ZERO_STATE_ATTRS:
            self.assertEqual(calls.get(name), "persistent_zeros", name)
            self.assertNotEqual(calls.get(name), "persistent_copy", name)
        for name in SENTINEL_ATTRS:
            self.assertNotEqual(calls.get(name), "persistent_zeros", name)

    def test_runtime_zero_ranges_and_bootstrap_wiring(self):
        tree, methods = _runtime_ast()
        zero_ranges = methods["zero_ranges"]
        helper_calls = [
            node for node in ast.walk(zero_ranges)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "zero_state_tensors"
        ]
        self.assertEqual(len(helper_calls), 1)
        self.assertTrue(helper_calls[0].args)
        self.assertIsInstance(helper_calls[0].args[0], ast.Name)
        self.assertEqual(helper_calls[0].args[0].id, "self")

        imports = [
            node for node in tree.body
            if isinstance(node, ast.ImportFrom)
            and node.module == "hyperflare_recipes.components.tiered_moe.zero_roles"
            and any(alias.name == "zero_state_tensors" for alias in node.names)
        ]
        self.assertEqual(len(imports), 1)

        bootstrap = ast.parse(BOOTSTRAP_PATH.read_text())
        prepare = [
            node for node in bootstrap.body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare_rank"
        ]
        self.assertEqual(len(prepare), 1)
        zero_wiring = []
        for node in ast.walk(prepare[0]):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if kw.arg != "export_zero_ranges":
                    continue
                for inner in ast.walk(kw.value):
                    if (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute)
                            and inner.func.attr == "zero_ranges"
                            and isinstance(inner.func.value, ast.Name)
                            and inner.func.value.id == "tiered"):
                        zero_wiring.append(inner)
        self.assertEqual(len(zero_wiring), 1)


if __name__ == "__main__":
    unittest.main()

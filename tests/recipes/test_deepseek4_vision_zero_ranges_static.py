# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof that DeepSeek V4 vision zero metadata/state is zero-ranged."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek4/vision_zero.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek4/bootstrap.py"


def _helper_namespace() -> dict[str, object]:
    source = HELPER_PATH.read_text()
    tree = ast.parse(source, filename=str(HELPER_PATH))
    module = ast.Module(body=[
        node for node in tree.body
        if isinstance(node, (ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.FunctionDef))
    ], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, object] = {}
    exec(compile(module, str(HELPER_PATH), "exec"), namespace)
    return namespace


class _FakeTensor:
    def __init__(self, ptr: int):
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr


class _FakeOwner:
    def __init__(self, fields: tuple[str, ...], base: int):
        for index, role in enumerate(fields):
            setattr(self, role, _FakeTensor(base + index * 0x10))


class DeepSeek4VisionZeroRangesTests(unittest.TestCase):
    def _owners(self, namespace):
        vision_inputs = _FakeOwner(
            namespace["VISION_INPUT_ZERO_FIELDS"] + namespace["VISION_INPUT_EXCLUDED_FIELDS"],
            0x1000,
        )
        vision_prefill = _FakeOwner(
            namespace["PREFILL_VISION_ZERO_FIELDS"] + namespace["PREFILL_VISION_SENTINEL_FIELDS"],
            0x3000,
        )
        vision_state = _FakeOwner(
            namespace["VISION_STATE_ZERO_FIELDS"] + namespace["VISION_STATE_EXCLUDED_FIELDS"],
            0x5000,
        )
        return vision_inputs, vision_prefill, vision_state

    def test_helper_returns_exact_zero_fields_and_excludes_already_disposable_and_sentinels(self):
        namespace = _helper_namespace()
        helper = namespace["vision_zero_initialized_tensors"]
        vision_inputs, vision_prefill, vision_state = self._owners(namespace)
        tensors = helper(vision_inputs, vision_prefill, vision_state)
        self.assertEqual(len(tensors), 11)
        expected = (
            tuple(getattr(vision_inputs, role) for role in namespace["VISION_INPUT_ZERO_FIELDS"])
            + tuple(getattr(vision_prefill, role) for role in namespace["PREFILL_VISION_ZERO_FIELDS"])
            + tuple(getattr(vision_state, role) for role in namespace["VISION_STATE_ZERO_FIELDS"])
        )
        self.assertEqual(tensors, expected)
        excluded_ids = {
            id(getattr(owner, role))
            for owner, fields in (
                (vision_inputs, namespace["VISION_INPUT_EXCLUDED_FIELDS"]),
                (vision_prefill, namespace["PREFILL_VISION_SENTINEL_FIELDS"]),
                (vision_state, namespace["VISION_STATE_EXCLUDED_FIELDS"]),
            )
            for role in fields
        }
        self.assertTrue(all(id(tensor) not in excluded_ids for tensor in tensors))

    def test_exact_default_stored_zero_byte_arithmetic(self):
        patches = 3456
        tokens = 4096
        capacity = 32
        vision_inputs = (
            patches * 2 * 8
            + (patches // 9) * 9 * 4
            + 2 * 4
            + 4
            + 4
            + 8
            + 4
        )
        vision_prefill = 2 * tokens * 4
        vision_state = capacity * 8 + capacity * 4
        self.assertEqual(vision_inputs, 69_148)
        self.assertEqual(vision_prefill, 32_768)
        self.assertEqual(vision_state, 384)
        self.assertEqual(vision_inputs + vision_prefill + vision_state, 102_300)
        self.assertAlmostEqual(102_300 / 1024, 99.90234375)

    def test_helper_fails_closed_on_missing_or_aliased_fields(self):
        namespace = _helper_namespace()
        helper = namespace["vision_zero_initialized_tensors"]
        vision_inputs, vision_prefill, vision_state = self._owners(namespace)
        del vision_prefill.vision_right
        with self.assertRaisesRegex(ValueError, "prefill vision inputs is missing"):
            helper(vision_inputs, vision_prefill, vision_state)
        vision_prefill.vision_right = _FakeTensor(0x7000)
        vision_inputs.vision_slot = vision_inputs.vision_position_ids
        with self.assertRaisesRegex(ValueError, "aliases an excluded/sentinel"):
            helper(vision_inputs, vision_prefill, vision_state)
        vision_state.generation = vision_inputs.vision_position_ids
        vision_inputs.vision_slot = _FakeTensor(0x6000)
        vision_state.count = vision_state.generation
        with self.assertRaisesRegex(ValueError, "vision state zero fields alias"):
            helper(vision_inputs, vision_prefill, vision_state)

    def test_bootstrap_wires_state_zero_roles_into_disposable(self):
        tree = ast.parse(BOOTSTRAP_PATH.read_text(), filename=str(BOOTSTRAP_PATH))
        prepare_rank = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare_rank"
        )
        disposable_assignments = [
            node for node in ast.walk(prepare_rank)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "disposable" for target in node.targets)
        ]
        self.assertEqual(len(disposable_assignments), 1)
        value = disposable_assignments[0].value
        self.assertIsInstance(value, ast.List)
        helper_calls = [
            element.value
            for element in value.elts
            if isinstance(element, ast.Starred)
            and isinstance(element.value, ast.Call)
            and isinstance(element.value.func, ast.Name)
            and element.value.func.id == "vision_zero_initialized_tensors"
        ]
        self.assertEqual(len(helper_calls), 1)
        self.assertEqual(
            [ast.unparse(arg) for arg in helper_calls[0].args],
            ["vision_inputs", "vision_prefill", "vision_state"],
        )
        self.assertTrue(any(
            ast.unparse(element) == "vision_state.arena"
            for element in value.elts
        ))
        self.assertTrue(any(
            isinstance(element, ast.Starred)
            and ast.unparse(element.value) == "vision_inputs.disposable_tensors()"
            for element in value.elts
        ))
        source = BOOTSTRAP_PATH.read_text()
        self.assertIn("from .vision_zero import vision_zero_initialized_tensors", source)
        self.assertIn("storage_ranges(disposable)", source)
        self.assertIn("export_zero_ranges", source)


if __name__ == "__main__":
    unittest.main()

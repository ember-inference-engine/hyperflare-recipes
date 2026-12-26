# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static checks for Kimi K3 vision stored-zero export slices."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = ROOT / "hyperflare_recipes" / "recipes" / "kimi3" / "vision_zero.py"
BOOTSTRAP_PATH = ROOT / "hyperflare_recipes" / "recipes" / "kimi3" / "bootstrap.py"
VISION_PATH = ROOT / "hyperflare_recipes" / "recipes" / "kimi3" / "vision.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location("kimi3_vision_zero_static", HELPER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helper = _load_helper()


class _Tensor:
    def __init__(self, data_ptr: int, nbytes: int):
        self._data_ptr = data_ptr
        self.nbytes = nbytes

    def data_ptr(self) -> int:
        return self._data_ptr


class _Owner:
    def __init__(self, sizes: dict[str, int], *, base: int, extra: dict | None = None):
        ptr = base
        for role, nbytes in sizes.items():
            setattr(self, role, _Tensor(ptr, nbytes))
            ptr += 0x1000
        for role, value in (extra or {}).items():
            setattr(self, role, value)


def _owners(*, patches: int = 65536, slots: int = 4):
    vision_inputs = _Owner(
        {
            "vision_pixel_values": patches * 588 * 4,
            "vision_position_ids": patches * 2 * 8,
            "vision_interpolation_indices": patches * 4 * 8,
            "vision_interpolation_weights": patches * 4 * 4,
            "vision_merge_indices": (patches // 4) * 4 * 4,
            "vision_cu_seqlens": 2 * 4,
            "vision_num_patches": 4,
            "vision_num_features": 4,
            "vision_generation": 8,
            "vision_feature_offset": 4,
        },
        base=0x100000,
        extra={"vision_slot": _Tensor(0xE00000, 4)},
    )
    vision_state = _Owner(
        {"generation": slots * 8, "count": slots * 4},
        base=0x200000,
        extra={
            "arena": _Tensor(0xF00000, 4 * 16384 * 448 * 2),
            "feature_slot": _Tensor(0xE01000, 4),
            "inputs": object(),
            "prefill": object(),
            "requests": object(),
        },
    )
    return vision_inputs, vision_state


class Kimi3VisionZeroRangeTests(unittest.TestCase):
    def test_role_tuples_match_audited_zero_and_sentinel_sets(self):
        self.assertEqual(
            helper.VISION_INPUT_ZERO_ROLES,
            (
                "vision_pixel_values",
                "vision_position_ids",
                "vision_interpolation_indices",
                "vision_interpolation_weights",
                "vision_merge_indices",
                "vision_cu_seqlens",
                "vision_num_patches",
                "vision_num_features",
                "vision_generation",
                "vision_feature_offset",
            ),
        )
        self.assertEqual(helper.VISION_INPUT_SENTINEL_ROLES, ("vision_slot",))
        self.assertEqual(helper.VISION_STATE_ZERO_ROLES, ("generation", "count"))
        self.assertEqual(
            helper.VISION_STATE_EXCLUDED_ROLES,
            ("arena", "feature_slot", "inputs", "prefill", "requests"),
        )
        self.assertNotIn("vision_slot", helper.VISION_INPUT_ZERO_ROLES)
        self.assertNotIn("arena", helper.VISION_STATE_ZERO_ROLES)
        self.assertNotIn("feature_slot", helper.VISION_STATE_ZERO_ROLES)

    def test_fake_tensor_ranges_exclude_sentinels_and_sum_to_formula(self):
        vision_inputs, vision_state = _owners()
        ranges = helper.vision_zero_ranges(vision_inputs, vision_state)
        expected = []
        for role in helper.VISION_INPUT_ZERO_ROLES:
            tensor = getattr(vision_inputs, role)
            expected.append((tensor.data_ptr(), tensor.nbytes))
        for role in helper.VISION_STATE_ZERO_ROLES:
            tensor = getattr(vision_state, role)
            expected.append((tensor.data_ptr(), tensor.nbytes))
        self.assertEqual(ranges, tuple(expected))
        pointers = {ptr for ptr, _ in ranges}
        self.assertNotIn(vision_inputs.vision_slot.data_ptr(), pointers)
        self.assertNotIn(vision_state.arena.data_ptr(), pointers)
        self.assertNotIn(vision_state.feature_slot.data_ptr(), pointers)
        self.assertEqual(sum(nbytes for _, nbytes in ranges), helper.vision_zero_bytes(65536, 4))
        self.assertEqual(sum(nbytes for _, nbytes in ranges), 158_597_196)
        self.assertEqual(len(ranges), 12)

    def test_exact_default_bytes_and_existing_arena_total(self):
        self.assertEqual(helper.vision_zero_bytes(65536, 4), 158_597_196)
        self.assertEqual(helper.vision_zero_bytes(65536, 4) - 158_597_148, 48)
        self.assertEqual(helper.vision_zero_bytes(65536, 32), 158_597_148 + 32 * 12)
        self.assertEqual(helper.vision_zero_bytes(256, 1), 256 * 2420 + 28 + 12)
        arena = 4 * 16384 * (7168 // 16) * 2
        self.assertEqual(arena, 58_720_256)
        self.assertEqual(helper.vision_zero_bytes(65536, 4) + arena, 217_317_452)

    def test_byte_formula_rejects_invalid_geometry(self):
        for patches in (0, -4, 1, 2, True, False, 4.0, None):
            with self.assertRaises(ValueError):
                helper.vision_zero_bytes(patches, 4)
        for slots in (0, -1, True, False, 4.0, None):
            with self.assertRaises(ValueError):
                helper.vision_zero_bytes(65536, slots)

    def test_missing_owner_or_field_fails_closed(self):
        vision_inputs, vision_state = _owners()
        with self.assertRaisesRegex(ValueError, "vision_inputs is required"):
            helper.vision_zero_ranges(None, vision_state)
        with self.assertRaisesRegex(ValueError, "vision_state is required"):
            helper.vision_zero_ranges(vision_inputs, None)
        for role in helper.VISION_INPUT_ZERO_ROLES:
            owner, state = _owners()
            delattr(owner, role)
            with self.assertRaisesRegex(ValueError, role):
                helper.vision_zero_ranges(owner, state)
            owner, state = _owners()
            setattr(owner, role, None)
            with self.assertRaisesRegex(ValueError, role):
                helper.vision_zero_ranges(owner, state)
        for role in helper.VISION_STATE_ZERO_ROLES:
            owner, state = _owners()
            delattr(state, role)
            with self.assertRaisesRegex(ValueError, role):
                helper.vision_zero_ranges(owner, state)
            owner, state = _owners()
            setattr(state, role, None)
            with self.assertRaisesRegex(ValueError, role):
                helper.vision_zero_ranges(owner, state)

    def test_invalid_tensor_interface_fails_closed(self):
        vision_inputs, vision_state = _owners()
        vision_inputs.vision_feature_offset = _Tensor(-1, 4)
        with self.assertRaisesRegex(ValueError, "non-negative data_ptr"):
            helper.vision_zero_ranges(vision_inputs, vision_state)
        vision_inputs, vision_state = _owners()
        vision_inputs.vision_feature_offset = _Tensor(0x100000, 0)
        with self.assertRaisesRegex(ValueError, "positive nbytes"):
            helper.vision_zero_ranges(vision_inputs, vision_state)
        vision_inputs, vision_state = _owners()
        vision_inputs.vision_feature_offset = object()
        with self.assertRaisesRegex(ValueError, "data_ptr"):
            helper.vision_zero_ranges(vision_inputs, vision_state)

    def test_vision_inputs_allocate_ast_matches_zero_and_sentinel_roles(self):
        tree = ast.parse(VISION_PATH.read_text(), filename=str(VISION_PATH))
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "VisionInputs"
        )
        fields = [
            node.target.id
            for node in cls.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        ]
        allocate = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "allocate"
        )
        returns = [
            node.value
            for node in ast.walk(allocate)
            if isinstance(node, ast.Return)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "cls"
        ]
        self.assertEqual(len(returns), 1)
        result = returns[0]
        self.assertIsInstance(result, ast.Call)
        values = [ast.unparse(argument) for argument in result.args]
        self.assertEqual(len(values), len(fields))
        by_field = dict(zip(fields, values, strict=True))
        self.assertEqual(
            set(fields),
            set(helper.VISION_INPUT_ZERO_ROLES) | set(helper.VISION_INPUT_SENTINEL_ROLES),
        )
        for role in helper.VISION_INPUT_ZERO_ROLES:
            self.assertTrue(by_field[role].startswith("zeros("), by_field[role])
            self.assertNotIn("- 1", by_field[role])
        for role in helper.VISION_INPUT_SENTINEL_ROLES:
            self.assertEqual(by_field[role], "zeros(1) - 1")
        buffers = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "buffers"
        )
        self.assertIn(
            "{name: getattr(self, name) for name in self.__dataclass_fields__}",
            ast.unparse(buffers),
        )

    def test_helper_is_pure_stdlib(self):
        tree = ast.parse(HELPER_PATH.read_text(), filename=str(HELPER_PATH))
        imports = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        self.assertEqual(len(imports), 1)
        self.assertIsInstance(imports[0], ast.ImportFrom)
        self.assertEqual(imports[0].module, "__future__")

    def test_bootstrap_wires_vision_zero_ranges_additively(self):
        source = BOOTSTRAP_PATH.read_text()
        tree = ast.parse(source, filename=str(BOOTSTRAP_PATH))
        prepare = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare_rank"
        )
        imports = [
            node
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "vision_zero"
        ]
        self.assertEqual(len(imports), 1)
        self.assertEqual([alias.name for alias in imports[0].names], ["vision_zero_ranges"])
        model_call = next(
            node
            for node in ast.walk(prepare)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "PreparedModel"
        )
        export = next(
            keyword.value
            for keyword in model_call.keywords
            if keyword.arg == "export_zero_ranges"
        )
        export_source = ast.unparse(export)
        self.assertIn("vision_zero_ranges(vision_inputs, vision_state)", export_source)
        self.assertIn("vision_inputs is None", export_source)
        self.assertIn("scoring.zero_ranges()", export_source)
        self.assertIn("storage_ranges", export_source)
        self.assertIn("completion.zero_ranges()", export_source)
        self.assertIn("tiered.zero_ranges()", export_source)
        self.assertEqual(export_source.count("vision_state.arena"), 1)
        self.assertIn("vision_state.arena", export_source)
        self.assertIn(
            "vision_buffers = {} if not patches else {**vision_inputs.buffers(), "
            "**vision_prefill.buffers()}",
            source,
        )
        self.assertIn("vision_inputs, vision_prefill, vision_state, deferred_pool,", source)


if __name__ == "__main__":
    unittest.main()

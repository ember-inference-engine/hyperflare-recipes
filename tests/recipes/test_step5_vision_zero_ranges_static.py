# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static proofs for Step-5 stored-zero vision export ranges."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = ROOT / "hyperflare_recipes" / "recipes" / "step5" / "vision_zero.py"
VISION_PATH = ROOT / "hyperflare_recipes" / "recipes" / "step5" / "vision.py"
BOOTSTRAP_PATH = ROOT / "hyperflare_recipes" / "recipes" / "step5" / "bootstrap.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location("step5_vision_zero_static", HELPER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helper = _load_helper()


class _FakeTensor:
    def __init__(self, name, data_ptr=1024, nbytes=64):
        self.name = name
        self._data_ptr = data_ptr
        self._nbytes = nbytes

    def data_ptr(self):
        return self._data_ptr

    @property
    def nbytes(self):
        return self._nbytes


def _inputs():
    return SimpleNamespace(
        **{
            role: _FakeTensor(role)
            for role in (
                *helper.VISION_INPUT_ZERO_ROLES,
                *helper.VISION_INPUT_SENTINEL_ROLES,
            )
        },
    )


def _state():
    return SimpleNamespace(
        **{
            role: _FakeTensor(role)
            for role in (
                *helper.VISION_STATE_ZERO_ROLES,
                *helper.VISION_STATE_EXCLUDED_TENSOR_ROLES,
            )
        },
        inputs=object(),
        prefill=object(),
        requests=object(),
    )


class FieldRoleTests(unittest.TestCase):
    def test_role_sets_are_disjoint_and_exact(self):
        zero_roles = (*helper.VISION_INPUT_ZERO_ROLES, *helper.VISION_STATE_ZERO_ROLES)
        self.assertEqual(len(zero_roles), len(set(zero_roles)))
        excluded = {
            *helper.VISION_INPUT_SENTINEL_ROLES,
            *helper.VISION_STATE_EXCLUDED_TENSOR_ROLES,
        }
        self.assertTrue(set(zero_roles).isdisjoint(excluded))
        self.assertEqual(helper.VISION_INPUT_SENTINEL_ROLES, ("vision_slot",))
        self.assertEqual(helper.VISION_STATE_ZERO_ROLES, ("generation", "count"))
        self.assertEqual(
            helper.VISION_STATE_EXCLUDED_TENSOR_ROLES,
            ("arena", "feature_slot"),
        )
        self.assertEqual(
            set(helper.EXCLUDED_SENTINEL_ROLES["vision_prefill"]),
            {"vision_token_indices", "vision_feature_slot"},
        )
        self.assertIn(
            "arena", helper.EXCLUDED_SENTINEL_ROLES["vision_state"]
        )
        self.assertIn(
            "feature_slot", helper.EXCLUDED_SENTINEL_ROLES["vision_state"]
        )

    def test_selected_tensors_exclude_sentinels_and_arena(self):
        selected = helper.vision_zero_initialized_tensors(_inputs(), _state())
        names = tuple(t.name for t in selected)
        self.assertEqual(
            names,
            (*helper.VISION_INPUT_ZERO_ROLES, *helper.VISION_STATE_ZERO_ROLES),
        )
        self.assertNotIn("vision_slot", names)
        self.assertNotIn("feature_slot", names)
        self.assertNotIn("arena", names)

    def test_missing_required_field_fails_closed(self):
        for owner_kind, role in (
            ("inputs", "vision_pixel_values"),
            ("inputs", "vision_cu_seqlens"),
            ("inputs", "vision_feature_offset"),
            ("inputs", "vision_slot"),
            ("state", "generation"),
            ("state", "count"),
            ("state", "arena"),
            ("state", "feature_slot"),
        ):
            inputs, state = _inputs(), _state()
            target = inputs if owner_kind == "inputs" else state
            delattr(target, role)
            with self.assertRaises(ValueError, msg=f"{owner_kind}.{role}"):
                helper.vision_zero_initialized_tensors(inputs, state)

    def test_missing_owner_fails_closed(self):
        with self.assertRaises(ValueError):
            helper.vision_zero_initialized_tensors(None, _state())
        with self.assertRaises(ValueError):
            helper.vision_zero_initialized_tensors(_inputs(), None)

    def test_aliased_zero_field_fails_closed(self):
        inputs, state = _inputs(), _state()
        inputs.vision_generation = inputs.vision_slot
        with self.assertRaises(ValueError):
            helper.vision_zero_initialized_tensors(inputs, state)

        inputs, state = _inputs(), _state()
        state.generation = state.feature_slot
        with self.assertRaises(ValueError):
            helper.vision_zero_initialized_tensors(inputs, state)

        inputs, state = _inputs(), _state()
        state.count = state.generation
        with self.assertRaises(ValueError):
            helper.vision_zero_initialized_tensors(inputs, state)

    def test_ranges_require_valid_storage(self):
        inputs, state = _inputs(), _state()
        ranges = helper.vision_zero_ranges(inputs, state)
        self.assertEqual(len(ranges), 13)
        self.assertTrue(all(isinstance(pair, tuple) and len(pair) == 2 for pair in ranges))

        inputs, state = _inputs(), _state()
        del inputs.vision_pixel_values._data_ptr
        with self.assertRaises(ValueError):
            helper.vision_zero_ranges(inputs, state)

        inputs, state = _inputs(), _state()
        state.generation._data_ptr = -1
        with self.assertRaises(ValueError):
            helper.vision_zero_ranges(inputs, state)

        inputs, state = _inputs(), _state()
        state.count._nbytes = 0
        with self.assertRaises(ValueError):
            helper.vision_zero_ranges(inputs, state)


class ByteWitnessTests(unittest.TestCase):
    def test_step5_vision_zero_bytes_witness(self):
        n = 65536
        self.assertEqual((4096, 8192, 16384, 32768, 65536)[-1], n)
        self.assertEqual(n // 16, 4096)
        max_views = (n - 2704) // 1296 + 1
        self.assertEqual(max_views, 49)
        input_bytes = (
            n * 588 * 4
            + n * 2 * 8
            + n * 4 * 8
            + n * 4 * 4
            + (n // 4) * 9 * 4
            + (n // 16) * 9 * 4
            + (max_views + 1) * 4
            + 4
            + 4
            + 8
            + 4
        )
        self.assertEqual(input_bytes, 159_072_476)
        self.assertEqual(154_140_672 + 1_048_576 + 2_097_152 + 1_048_576, 158_334_976)
        self.assertEqual(589_824 + 147_456 + 200 + 4 + 4 + 8 + 4, 737_500)

        capacity = 32
        self.assertEqual(capacity * 8, 256)
        self.assertEqual(capacity * 4, 128)
        state_bytes = capacity * 8 + capacity * 4
        self.assertEqual(state_bytes, 384)

        total = input_bytes + state_bytes
        self.assertEqual(total, 159_072_860)
        self.assertEqual(round(total / 1_048_576, 3), 151.704)
        self.assertEqual(total, 151 * 1_048_576 + 737_884)


class SourceParityTests(unittest.TestCase):
    def test_helper_is_pure_stdlib(self):
        tree = ast.parse(HELPER_PATH.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertEqual([alias.name for alias in node.names], ["__future__"])
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.module, "__future__")

    def test_source_vision_inputs_roles_match_helper(self):
        tree = ast.parse(VISION_PATH.read_text())
        vision_cls = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "VisionInputs"
        )
        annotations = tuple(
            node.target.id
            for node in vision_cls.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        )
        self.assertEqual(
            annotations,
            (
                "vision_pixel_values",
                "vision_position_ids",
                "vision_interpolation_indices",
                "vision_interpolation_weights",
                "vision_downsample1_indices",
                "vision_downsample2_indices",
                "vision_cu_seqlens",
                "vision_num_patches",
                "vision_num_features",
                "vision_slot",
                "vision_generation",
                "vision_feature_offset",
            ),
        )
        self.assertEqual(
            set(annotations),
            {
                *helper.VISION_INPUT_ZERO_ROLES,
                *helper.VISION_INPUT_SENTINEL_ROLES,
            },
        )
        source = VISION_PATH.read_text()
        self.assertIn("PATCH_CAPACITIES = (4096, 8192, 16384, 32768, 65536)", source)
        self.assertIn("FEATURES = PATCH_CAPACITIES[-1] // 16", source)
        self.assertIn("MAX_VIEWS = (PATCH_CAPACITIES[-1] - 2704) // 1296 + 1", source)
        self.assertIn(
            "zeros((n, 588), torch.float32), zeros((n, 2), torch.int64),",
            source,
        )
        self.assertIn(
            "zeros((n, 4), torch.int64), zeros((n, 4), torch.float32), "
            "zeros((n // 4, 9)), zeros((n // 16, 9)),",
            source,
        )
        self.assertIn(
            "zeros(MAX_VIEWS + 1), zeros(1), zeros(1), zeros(1) - 1, "
            "zeros(1, torch.int64), zeros(1))",
            source,
        )

    def test_bootstrap_wires_vision_zero_into_disposable(self):
        tree = ast.parse(BOOTSTRAP_PATH.read_text())
        prepare_rank = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare_rank"
        )
        module_imports = [
            node for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "vision_zero"
        ]
        self.assertEqual(len(module_imports), 1)
        self.assertEqual(
            [alias.name for alias in module_imports[0].names],
            ["vision_zero_initialized_tensors"],
        )

        disposable_node = None
        extend_calls = []
        for node in ast.walk(prepare_rank):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "disposable":
                        disposable_node = node
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                if (
                    isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == "disposable"
                    and call.func.attr == "extend"
                ):
                    extend_calls.append(node)
        self.assertIsNotNone(disposable_node)
        extend_call = next(
            node for node in extend_calls
            if isinstance(node.value.args[0], ast.Call)
            and isinstance(node.value.args[0].func, ast.Name)
            and node.value.args[0].func.id == "vision_zero_initialized_tensors"
        )
        self.assertLess(disposable_node.lineno, extend_call.lineno)
        self.assertIsInstance(extend_call.value.args[0], ast.Call)
        helper_call = extend_call.value.args[0]
        self.assertIsInstance(helper_call.func, ast.Name)
        self.assertEqual(helper_call.func.id, "vision_zero_initialized_tensors")
        self.assertEqual(
            [arg.id for arg in helper_call.args],
            ["vision_inputs", "vision_state"],
        )
        list_names = {ast.unparse(elem) for elem in disposable_node.value.elts}
        self.assertIn("vision_state.arena", list_names)

        export_node = None
        for node in ast.walk(prepare_rank):
            if isinstance(node, ast.keyword) and node.arg == "export_zero_ranges":
                export_node = node.value
        self.assertIsNotNone(export_node)
        export_source = ast.unparse(export_node)
        self.assertNotIn("vision_zero_initialized_tensors", export_source)

        source = BOOTSTRAP_PATH.read_text()
        self.assertIn("vision_inputs = VisionInputs.allocate(device)", source)
        self.assertIn(
            "vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)",
            source,
        )
        self.assertIn(
            "image_slots=config.image_concurrency, image_token=128001,",
            source,
        )
        self.assertIn("vision_state.arena,", source)

        return_node = next(
            node for node in prepare_rank.body if isinstance(node, ast.Return)
        )
        self.assertLess(extend_call.lineno, return_node.lineno)


if __name__ == "__main__":
    unittest.main()

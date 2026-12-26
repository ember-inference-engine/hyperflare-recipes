# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for MiMo V2 zero-initialized export zero ranges."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = REPO_ROOT / "hyperflare_recipes/recipes/mimo_v2/state_zero.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/mimo_v2/bootstrap.py"
VISION_PATH = REPO_ROOT / "hyperflare_recipes/recipes/mimo_v2/vision.py"
VISION_STATE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/mimo_v2/vision_state.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location(
        "_mimo_v2_state_zero", HELPER_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_helper = _load_helper()


class _Tensor:
    def __init__(self, address: int, nbytes: int):
        self._address = address
        self.nbytes = nbytes

    def data_ptr(self) -> int:
        return self._address


def _owner(fields, sentinels, *, base: int):
    owner = SimpleNamespace()
    for index, role in enumerate(fields):
        setattr(owner, role, _Tensor(base + index * 0x10, 16))
    for index, role in enumerate(sentinels):
        setattr(owner, role, _Tensor(base + 0x800 + index * 0x10, 16))
    return owner


def _objects():
    requests = _owner(
        _helper.REQUEST_ZERO_FIELDS, _helper.REQUEST_SENTINEL_FIELDS, base=0x1000
    )
    inputs = _owner(
        _helper.BATCH_INPUT_ZERO_FIELDS,
        _helper.BATCH_INPUT_SENTINEL_FIELDS,
        base=0x2000,
    )
    inputs.prefill_row = _Tensor(0x2F00, 4)
    inputs.steering_scales = _Tensor(0x2F10, 64)
    admission = _owner(
        _helper.ADMISSION_ZERO_FIELDS, _helper.ADMISSION_SENTINEL_FIELDS, base=0x3000
    )
    commands = _owner(
        _helper.COMMAND_ZERO_FIELDS, _helper.COMMAND_SENTINEL_FIELDS, base=0x4000
    )
    frame = _Tensor(0x5000, 4)
    sequence = _Tensor(0x5010, 8)
    vision_inputs = _owner(
        _helper.VISION_INPUT_ZERO_FIELDS,
        _helper.VISION_INPUT_SENTINEL_FIELDS,
        base=0x6000,
    )
    # Pinned Ignition PrefillVisionInputs has only its two -1 sentinel fields.
    vision_prefill = _owner((), _helper.VISION_PREFILL_SENTINEL_FIELDS, base=0x7000)
    vision_state = _owner(
        _helper.VISION_STATE_ZERO_FIELDS,
        _helper.VISION_STATE_SENTINEL_FIELDS,
        base=0x8000,
    )
    vision_state.arena = _Tensor(0x8F00, 64)
    vision_state.inputs = inputs
    vision_state.prefill = vision_prefill
    vision_state.requests = requests
    return (
        requests,
        inputs,
        admission,
        commands,
        frame,
        sequence,
        vision_inputs,
        vision_prefill,
        vision_state,
    )


class MiMoV2StateZeroRangeTests(unittest.TestCase):
    def test_role_tables_match_audited_zero_and_sentinel_sets(self):
        self.assertEqual(
            _helper.REQUEST_ZERO_FIELDS,
            (
                "generation",
                "consumed_tokens",
                "generated_tokens",
                "status",
                "error_code",
                "seed",
                "rng_counter",
                "histogram",
                "parameters",
                "top_k",
                "max_new_tokens",
                "eos_count",
                "grammar_enabled",
            ),
        )
        self.assertEqual(
            _helper.REQUEST_SENTINEL_FIELDS,
            ("pending_token", "eos_token_ids", "grammar_mask"),
        )
        self.assertEqual(
            _helper.ADMISSION_ZERO_FIELDS,
            (
                "admission_count",
                "admission_generations",
                "admission_seed_bits",
                "admission_parameters",
                "admission_top_k",
                "admission_max_new_tokens",
                "admission_eos_count",
                "admission_histogram",
                "admission_grammar_enabled",
            ),
        )
        self.assertEqual(
            _helper.ADMISSION_SENTINEL_FIELDS,
            ("admission_slots", "admission_eos_token_ids", "admission_grammar_mask"),
        )
        self.assertEqual(_helper.COMMAND_ZERO_FIELDS, ("operation", "num_ops"))
        self.assertEqual(
            _helper.COMMAND_SENTINEL_FIELDS,
            (
                "request_slots",
                "source_slots",
                "destination_slots",
                "expected_consumed",
                "errors",
            ),
        )
        self.assertEqual(
            _helper.BATCH_INPUT_ZERO_FIELDS,
            (
                "request_state_rows",
                "row_generations",
                "live_rows",
                "query_lengths",
                "token_ids",
                "sample_enabled",
            ),
        )
        self.assertEqual(
            _helper.BATCH_INPUT_SENTINEL_FIELDS, ("row_slot_ids", "page_tables")
        )
        self.assertEqual(
            _helper.BATCH_INPUT_OPTIONAL_FIELDS, ("prefill_row", "steering_scales")
        )
        self.assertEqual(
            _helper.VISION_INPUT_ZERO_FIELDS,
            (
                "vision_pixel_values",
                "vision_position_ids",
                "vision_column_indices",
                "vision_row_indices",
                "vision_cu_seqlens",
                "vision_num_patches",
                "vision_num_features",
                "vision_generation",
                "vision_feature_offset",
            ),
        )
        self.assertEqual(_helper.VISION_INPUT_SENTINEL_FIELDS, ("vision_slot",))
        self.assertEqual(_helper.VISION_PREFILL_ZERO_FIELDS, ())
        self.assertEqual(
            _helper.VISION_PREFILL_SENTINEL_FIELDS,
            ("vision_token_indices", "vision_feature_slot"),
        )
        self.assertEqual(
            _helper.VISION_STATE_ZERO_FIELDS, ("generation", "count")
        )
        self.assertEqual(_helper.VISION_STATE_SENTINEL_FIELDS, ("feature_slot",))
        groups = {
            "requests": (
                _helper.REQUEST_ZERO_FIELDS,
                _helper.REQUEST_SENTINEL_FIELDS,
            ),
            "admission": (
                _helper.ADMISSION_ZERO_FIELDS,
                _helper.ADMISSION_SENTINEL_FIELDS,
            ),
            "commands": (
                _helper.COMMAND_ZERO_FIELDS,
                _helper.COMMAND_SENTINEL_FIELDS,
            ),
            "inputs": (
                _helper.BATCH_INPUT_ZERO_FIELDS,
                _helper.BATCH_INPUT_SENTINEL_FIELDS + _helper.BATCH_INPUT_OPTIONAL_FIELDS,
            ),
            "vision_inputs": (
                _helper.VISION_INPUT_ZERO_FIELDS,
                _helper.VISION_INPUT_SENTINEL_FIELDS,
            ),
            "vision_prefill": (
                _helper.VISION_PREFILL_ZERO_FIELDS,
                _helper.VISION_PREFILL_SENTINEL_FIELDS,
            ),
            "vision_state": (
                _helper.VISION_STATE_ZERO_FIELDS,
                _helper.VISION_STATE_EXCLUDED_FIELDS,
            ),
        }
        for name, (zero, excluded) in groups.items():
            self.assertFalse(set(zero) & set(excluded), name)
            self.assertEqual(len(zero), len(set(zero)), name)

    def test_selection_follows_role_order_and_excludes_sentinels(self):
        objects = _objects()
        tensors = _helper.zero_initialized_tensors(*objects)
        (
            requests,
            inputs,
            admission,
            commands,
            frame,
            sequence,
            vision_inputs,
            vision_prefill,
            vision_state,
        ) = objects
        expected = (
            tuple(getattr(requests, role) for role in _helper.REQUEST_ZERO_FIELDS)
            + tuple(getattr(inputs, role) for role in _helper.BATCH_INPUT_ZERO_FIELDS)
            + tuple(getattr(admission, role) for role in _helper.ADMISSION_ZERO_FIELDS)
            + tuple(getattr(commands, role) for role in _helper.COMMAND_ZERO_FIELDS)
            + (frame, sequence)
            + tuple(
                getattr(vision_inputs, role) for role in _helper.VISION_INPUT_ZERO_FIELDS
            )
            + tuple(
                getattr(vision_prefill, role)
                for role in _helper.VISION_PREFILL_ZERO_FIELDS
            )
            + tuple(
                getattr(vision_state, role) for role in _helper.VISION_STATE_ZERO_FIELDS
            )
        )
        self.assertEqual(len(tensors), 43)
        self.assertEqual(_helper.VISION_PREFILL_ZERO_FIELDS, ())
        self.assertEqual(len(tensors), len(expected))
        self.assertEqual(tensors, expected)
        excluded_ids = {
            id(getattr(owner, role))
            for owner, roles in (
                (requests, _helper.REQUEST_SENTINEL_FIELDS),
                (admission, _helper.ADMISSION_SENTINEL_FIELDS),
                (commands, _helper.COMMAND_SENTINEL_FIELDS),
                (inputs, _helper.BATCH_INPUT_SENTINEL_FIELDS + _helper.BATCH_INPUT_OPTIONAL_FIELDS),
                (vision_inputs, _helper.VISION_INPUT_SENTINEL_FIELDS),
                (vision_prefill, _helper.VISION_PREFILL_SENTINEL_FIELDS),
                (vision_state, _helper.VISION_STATE_EXCLUDED_FIELDS),
            )
            for role in roles
        }
        for tensor in tensors:
            self.assertNotIn(id(tensor), excluded_ids)

    def test_helper_fails_closed_on_missing_bad_or_aliased_fields(self):
        helper = _helper.zero_initialized_tensors
        objects = _objects()
        del objects[3].num_ops
        with self.assertRaisesRegex(
            ValueError, "command state is missing zero-initialized field num_ops"
        ):
            helper(*objects)

        objects = _objects()
        del objects[0].grammar_mask
        with self.assertRaisesRegex(
            ValueError, "request state is missing sentinel field grammar_mask"
        ):
            helper(*objects)

        objects = _objects()
        self.assertEqual(
            set(vars(objects[7])), set(_helper.VISION_PREFILL_SENTINEL_FIELDS)
        )

        objects = _objects()
        del objects[7].vision_feature_slot
        with self.assertRaisesRegex(
            ValueError, "vision prefill is missing sentinel field vision_feature_slot"
        ):
            helper(*objects)

        objects = _objects()
        objects[0].pending_token = objects[0].histogram
        with self.assertRaisesRegex(
            ValueError, "request state zero field histogram aliases a sentinel buffer"
        ):
            helper(*objects)

        objects = _objects()
        objects[2].admission_top_k = objects[2].admission_generations
        with self.assertRaisesRegex(
            ValueError, "admission state zero fields alias each other"
        ):
            helper(*objects)

        objects = _objects()
        objects[8].feature_slot = objects[8].count
        with self.assertRaisesRegex(
            ValueError, "vision state zero field count aliases a sentinel buffer"
        ):
            helper(*objects)

        objects = list(_objects())
        objects[6].vision_feature_offset = objects[0].generation
        with self.assertRaisesRegex(
            ValueError, "zero range tensors alias each other across owners"
        ):
            helper(*objects)

        objects = list(_objects())
        objects[4] = None
        with self.assertRaisesRegex(ValueError, "frame is missing"):
            helper(*objects)

        objects = list(_objects())
        objects[5] = object()
        with self.assertRaisesRegex(ValueError, "sequence is not a non-empty tensor"):
            helper(*objects)

    def test_vision_inputs_allocate_fields_match_helper_roles(self):
        tree = ast.parse(VISION_PATH.read_text(), filename=str(VISION_PATH))
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "VisionInputs"
        )
        fields = tuple(
            node.target.id
            for node in cls.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        )
        zero = _helper.VISION_INPUT_ZERO_FIELDS
        self.assertEqual(
            fields,
            zero[:7] + _helper.VISION_INPUT_SENTINEL_FIELDS + zero[7:],
        )
        allocate = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "allocate"
        )
        self.assertIn("zeros(1) - 1", ast.unparse(allocate))

    def test_local_vision_generation_uses_selected_and_excluded_fields(self):
        source = VISION_STATE_PATH.read_text()
        for attribute in ("s.generation", "s.count", "s.feature_slot", "s.arena"):
            self.assertIn(attribute, source)

    def test_pinned_ignition_prefill_import_is_sentinel_only(self):
        self.assertEqual(_helper.VISION_PREFILL_ZERO_FIELDS, ())
        self.assertEqual(
            _helper.VISION_PREFILL_SENTINEL_FIELDS,
            ("vision_token_indices", "vision_feature_slot"),
        )
        tree = ast.parse(BOOTSTRAP_PATH.read_text(), filename=str(BOOTSTRAP_PATH))
        imports = [
            node
            for node in tree.body
            if isinstance(node, ast.ImportFrom)
            and node.module == "ignition.components.vision_state"
        ]
        self.assertEqual(len(imports), 1)
        self.assertEqual(
            {alias.name for alias in imports[0].names},
            {"PrefillVisionInputs", "VisionState"},
        )

    def test_exact_default_stored_zero_byte_arithmetic(self):
        capacity = 32
        vocab = 152576
        tokens = 4096
        requests = {
            "generation": capacity * 8,
            "consumed_tokens": capacity * 8,
            "generated_tokens": capacity * 8,
            "status": capacity * 4,
            "error_code": capacity * 4,
            "seed": capacity * 8,
            "rng_counter": capacity * 8,
            "histogram": capacity * vocab * 4,
            "parameters": capacity * 6 * 4,
            "top_k": capacity * 4,
            "max_new_tokens": capacity * 8,
            "eos_count": capacity * 4,
            "grammar_enabled": capacity * 4,
        }
        admission = {
            "admission_count": 4,
            "admission_generations": capacity * 8,
            "admission_seed_bits": capacity * 8,
            "admission_parameters": capacity * 6 * 4,
            "admission_top_k": capacity * 4,
            "admission_max_new_tokens": capacity * 8,
            "admission_eos_count": capacity * 4,
            "admission_histogram": capacity * vocab * 4,
            "admission_grammar_enabled": capacity * 4,
        }
        commands = {"operation": capacity * 4, "num_ops": 4}
        inputs = {
            "request_state_rows": capacity * 8 * 8,
            "row_generations": capacity * 8,
            "live_rows": 4,
            "query_lengths": capacity * 4,
            "token_ids": tokens * 8,
            "sample_enabled": capacity * 4,
        }
        vision_inputs = {
            "vision_pixel_values": 16384 * 1536 * 4,
            "vision_position_ids": 16384 * 2 * 8,
            "vision_column_indices": 4096 * 4,
            "vision_row_indices": 4096 * 4,
            "vision_cu_seqlens": 2 * 4,
            "vision_num_patches": 4,
            "vision_num_features": 4,
            "vision_generation": 8,
            "vision_feature_offset": 4,
        }
        vision_state = {
            "generation": capacity * 8,
            "count": capacity * 4,
        }
        counters = {"frame": 4, "sequence": 8}
        self.assertEqual(sum(requests.values()), capacity * (4 * vocab + 92))
        self.assertEqual(sum(admission.values()), capacity * (4 * vocab + 60) + 4)
        self.assertEqual(sum(commands.values()), capacity * 4 + 4)
        self.assertEqual(sum(inputs.values()), 8 * tokens + 80 * capacity + 4)
        self.assertEqual(sum(vision_inputs.values()), 100_958_236)
        self.assertEqual(sum(vision_state.values()), 12 * capacity)
        self.assertEqual(sum(counters.values()), 12)
        self.assertEqual(sum(requests.values()), 19_532_672)
        self.assertEqual(sum(admission.values()), 19_531_652)
        self.assertEqual(sum(commands.values()), 132)
        self.assertEqual(sum(inputs.values()), 35_332)
        total = (
            sum(requests.values())
            + sum(admission.values())
            + sum(commands.values())
            + sum(inputs.values())
            + sum(counters.values())
            + sum(vision_inputs.values())
            + sum(vision_state.values())
        )
        self.assertEqual(total, 140_058_420)
        self.assertEqual(round(total / (1 << 20), 2), 133.57)

    def test_helper_is_pure_stdlib(self):
        tree = ast.parse(HELPER_PATH.read_text(), filename=str(HELPER_PATH))
        imports = [
            node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        self.assertEqual(len(imports), 1)
        self.assertEqual(imports[0].module, "__future__")

    def test_bootstrap_wires_zero_tensors_into_disposable_before_storage_ranges(self):
        source = BOOTSTRAP_PATH.read_text()
        tree = ast.parse(source, filename=str(BOOTSTRAP_PATH))
        imports = {
            alias.name
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "state_zero"
            for alias in node.names
        }
        self.assertIn("zero_initialized_tensors", imports)
        prepare_rank = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare_rank"
        )
        disposable_assign = next(
            node
            for node in ast.walk(prepare_rank)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "disposable"
            and isinstance(node.value, ast.List)
        )
        initial = [ast.unparse(item) for item in disposable_assign.value.elts]
        self.assertIn("vision_state.arena", initial)
        extend = next(
            node
            for node in ast.walk(prepare_rank)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "disposable"
            and node.func.attr == "extend"
        )
        self.assertEqual(len(extend.args), 1)
        call = extend.args[0]
        self.assertIsInstance(call, ast.Call)
        self.assertIsInstance(call.func, ast.Name)
        self.assertEqual(call.func.id, "zero_initialized_tensors")
        self.assertEqual(
            [ast.unparse(arg) for arg in call.args],
            [
                "requests",
                "inputs",
                "admission",
                "commands",
                "frame",
                "sequence",
                "vision_inputs",
                "vision_prefill",
                "vision_state",
            ],
        )
        storage_line = next(
            node.lineno
            for node in ast.walk(prepare_rank)
            if isinstance(node, ast.Call)
            and ast.unparse(node) == "storage_ranges(disposable)"
        )
        self.assertLess(disposable_assign.lineno, extend.lineno)
        self.assertLess(extend.lineno, storage_line)
        self.assertIn("*storage_ranges(disposable)", ast.unparse(prepare_rank))


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs for Inkling-2 Parallax state/vision zero-range export."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER = REPO_ROOT / "hyperflare_recipes/recipes/inkling2_parallax/state_zero.py"
BOOTSTRAP = REPO_ROOT / "hyperflare_recipes/recipes/inkling2_parallax/bootstrap.py"
VISION = REPO_ROOT / "hyperflare_recipes/recipes/inkling2_parallax/vision.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location(
        "_inkling2_parallax_state_zero", HELPER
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


class _Owner:
    def __init__(self, sizes: dict[str, int], *, base: int, extra: dict | None = None):
        self._values = {}
        for index, (name, nbytes) in enumerate(sizes.items()):
            setattr(self, name, _Tensor(base + index * 0x100, nbytes))
            self._values[name] = nbytes
        for name, value in (extra or {}).items():
            setattr(self, name, value)


def _field_sizes():
    capacity = 16
    vocab = 200058
    tokens = 24576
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
    inputs = {
        "request_state_rows": capacity * 8 * 8,
        "row_generations": capacity * 8,
        "live_rows": 4,
        "query_lengths": capacity * 4,
        "token_ids": tokens * 8,
        "sample_enabled": capacity * 4,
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
    vision_inputs = {
        "vision_pixel_values": 65536 * 1200 * 4,
        "vision_position_ids": 65537 * 2 * 8,
        "vision_interpolation_indices": 65536 * 4 * 8,
        "vision_interpolation_weights": 65536 * 4 * 4,
        "vision_cu_seqlens": 8,
        "vision_num_patches": 4,
        "vision_num_features": 4,
        "vision_generation": 8,
        "vision_feature_offset": 4,
    }
    vision_state = {
        "arena": 4 * 16384 * 4608 * 2,
        "generation": capacity * 8,
        "count": capacity * 4,
    }
    return requests, inputs, admission, commands, vision_inputs, vision_state


def _find_class(tree: ast.Module, name: str) -> ast.ClassDef:
    return next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == name
    )


def _find_method(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
    return next(
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


class ParallaxStateZeroRangeTests(unittest.TestCase):
    def test_role_tuples_match_audited_zero_and_sentinel_sets(self):
        self.assertEqual(
            _helper.REQUEST_ZERO_ROLES,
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
            _helper.ADMISSION_ZERO_ROLES,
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
        self.assertEqual(_helper.STATE_COMMAND_ZERO_ROLES, ("operation", "num_ops"))
        self.assertEqual(
            _helper.BATCH_INPUT_ZERO_ROLES,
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
            _helper.VISION_INPUT_ZERO_ROLES,
            (
                "vision_pixel_values",
                "vision_position_ids",
                "vision_interpolation_indices",
                "vision_interpolation_weights",
                "vision_cu_seqlens",
                "vision_num_patches",
                "vision_num_features",
                "vision_generation",
                "vision_feature_offset",
            ),
        )
        self.assertEqual(
            _helper.VISION_STATE_ZERO_ROLES, ("arena", "generation", "count")
        )
        groups = {
            "requests": _helper.REQUEST_ZERO_ROLES,
            "inputs": _helper.BATCH_INPUT_ZERO_ROLES,
            "admission": _helper.ADMISSION_ZERO_ROLES,
            "commands": _helper.STATE_COMMAND_ZERO_ROLES,
            "vision_inputs": _helper.VISION_INPUT_ZERO_ROLES,
            "vision_state": _helper.VISION_STATE_ZERO_ROLES,
        }
        for name, zero_roles in groups.items():
            excluded = _helper.EXCLUDED_SENTINEL_ROLES[name]
            self.assertFalse(set(zero_roles) & set(excluded), name)
            self.assertEqual(len(zero_roles), len(set(zero_roles)), name)
        self.assertIn("pending_token", _helper.EXCLUDED_SENTINEL_ROLES["requests"])
        self.assertIn("grammar_mask", _helper.EXCLUDED_SENTINEL_ROLES["requests"])
        self.assertIn("admission_slots", _helper.EXCLUDED_SENTINEL_ROLES["admission"])
        self.assertIn("row_slot_ids", _helper.EXCLUDED_SENTINEL_ROLES["inputs"])
        self.assertIn("page_tables", _helper.EXCLUDED_SENTINEL_ROLES["inputs"])
        self.assertIn("vision_slot", _helper.EXCLUDED_SENTINEL_ROLES["vision_inputs"])

    def test_state_ranges_follow_role_order_and_exclude_sentinels(self):
        request_sizes = {role: 4 for role in _helper.REQUEST_ZERO_ROLES}
        input_sizes = {role: 4 for role in _helper.BATCH_INPUT_ZERO_ROLES}
        admission_sizes = {role: 4 for role in _helper.ADMISSION_ZERO_ROLES}
        command_sizes = {role: 4 for role in _helper.STATE_COMMAND_ZERO_ROLES}
        sentinel_a = _Tensor(0xDEAD, 64)
        sentinel_b = _Tensor(0xBEEF, 64)
        requests = _Owner(
            request_sizes,
            base=0x1000,
            extra={"pending_token": sentinel_a, "grammar_mask": sentinel_b},
        )
        inputs = _Owner(
            input_sizes,
            base=0x2000,
            extra={"row_slot_ids": sentinel_a, "page_tables": sentinel_b},
        )
        admission = _Owner(
            admission_sizes,
            base=0x3000,
            extra={"admission_slots": sentinel_a, "admission_grammar_mask": sentinel_b},
        )
        commands = _Owner(
            command_sizes,
            base=0x4000,
            extra={"request_slots": sentinel_a, "errors": sentinel_b},
        )
        frame, sequence = _Tensor(0x5000, 4), _Tensor(0x5004, 8)
        tensors = _helper.state_zero_tensors(
            requests, inputs, admission, commands, frame, sequence
        )
        self.assertEqual(
            tensors,
            tuple(getattr(requests, r) for r in _helper.REQUEST_ZERO_ROLES)
            + tuple(getattr(inputs, r) for r in _helper.BATCH_INPUT_ZERO_ROLES)
            + tuple(getattr(admission, r) for r in _helper.ADMISSION_ZERO_ROLES)
            + tuple(getattr(commands, r) for r in _helper.STATE_COMMAND_ZERO_ROLES)
            + (frame, sequence),
        )
        self.assertNotIn(sentinel_a, tensors)
        self.assertNotIn(sentinel_b, tensors)
        ranges = _helper.state_zero_ranges(
            requests, inputs, admission, commands, frame, sequence
        )
        self.assertEqual(
            ranges,
            tuple((int(t.data_ptr()), int(t.nbytes)) for t in tensors),
        )

    def test_state_helpers_fail_closed_on_missing_or_invalid_tensors(self):
        sizes = {role: 4 for role in _helper.REQUEST_ZERO_ROLES}
        requests = _Owner(sizes, base=0x100)
        empty = _Owner(
            {
                role: 4
                for role in (
                    *_helper.BATCH_INPUT_ZERO_ROLES,
                    *_helper.ADMISSION_ZERO_ROLES,
                    *_helper.STATE_COMMAND_ZERO_ROLES,
                )
            },
            base=0x200,
        )
        frame, sequence = _Tensor(0x300, 4), _Tensor(0x304, 8)
        with self.assertRaisesRegex(ValueError, "requests is missing .*grammar_enabled"):
            del requests.grammar_enabled
            _helper.state_zero_ranges(
                requests, empty, empty, empty, frame, sequence
            )
        requests = _Owner(sizes, base=0x100)
        requests.pending_token = None
        with self.assertRaisesRegex(ValueError, "requests is missing .*eos_count"):
            requests.eos_count = None
            _helper.state_zero_ranges(
                requests, empty, empty, empty, frame, sequence
            )
        with self.assertRaisesRegex(ValueError, "frame is required"):
            _helper.state_zero_ranges(
                _Owner(sizes, base=0x100), empty, empty, empty, None, sequence
            )
        bad = _Owner({role: 4 for role in _helper.REQUEST_ZERO_ROLES}, base=0x100)
        bad.generation = _Tensor(0x100, 0)
        with self.assertRaisesRegex(ValueError, "positive nbytes"):
            _helper.state_zero_ranges(
                bad, empty, empty, empty, frame, sequence
            )

    def test_vision_ranges_are_optional_and_exclude_sentinels(self):
        input_sizes = {role: 4 for role in _helper.VISION_INPUT_ZERO_ROLES}
        state_sizes = {role: 4 for role in _helper.VISION_STATE_ZERO_ROLES}
        sentinel = _Tensor(0xBAD, 4)
        vision_inputs = _Owner(
            input_sizes, base=0x6000, extra={"vision_slot": sentinel}
        )
        vision_state = _Owner(
            state_sizes, base=0x7000, extra={"feature_slot": sentinel}
        )
        inputs_only = _helper.vision_zero_ranges(vision_inputs)
        self.assertEqual(
            inputs_only,
            tuple(
                (int(getattr(vision_inputs, role).data_ptr()), 4)
                for role in _helper.VISION_INPUT_ZERO_ROLES
            ),
        )
        self.assertNotIn((sentinel.data_ptr(), 4), inputs_only)
        with_state = _helper.vision_zero_ranges(vision_inputs, vision_state)
        self.assertEqual(
            with_state,
            inputs_only
            + tuple(
                (int(getattr(vision_state, role).data_ptr()), 4)
                for role in _helper.VISION_STATE_ZERO_ROLES
            ),
        )
        self.assertNotIn((sentinel.data_ptr(), 4), with_state)
        with self.assertRaisesRegex(ValueError, "vision_inputs is required"):
            _helper.vision_zero_ranges(None)
        with self.assertRaisesRegex(ValueError, "vision_state is missing .*arena"):
            del vision_state.arena
            _helper.vision_zero_ranges(vision_inputs, vision_state)
        incomplete = _Owner(input_sizes, base=0x6000)
        del incomplete.vision_feature_offset
        with self.assertRaisesRegex(
            ValueError, "vision_inputs is missing .*vision_feature_offset"
        ):
            _helper.vision_zero_ranges(incomplete)

    def test_default_byte_totals_match_claim_arithmetic(self):
        requests, inputs, admission, commands, vision_inputs, vision_state = (
            _field_sizes()
        )
        request_obj = _Owner(requests, base=0x10000)
        input_obj = _Owner(inputs, base=0x20000)
        admission_obj = _Owner(admission, base=0x30000)
        command_obj = _Owner(commands, base=0x40000)
        frame, sequence = _Tensor(0x50000, 4), _Tensor(0x50004, 8)
        state_ranges = _helper.state_zero_ranges(
            request_obj, input_obj, admission_obj, command_obj, frame, sequence
        )
        self.assertEqual(sum(nbytes for _, nbytes in state_ranges), 25_807_832)
        self.assertEqual(
            sum(requests.values()) + sum(inputs.values())
            + sum(admission.values()) + sum(commands.values()) + 12,
            25_807_832,
        )
        vision_input_obj = _Owner(vision_inputs, base=0x60000)
        vision_state_obj = _Owner(vision_state, base=0x70000)
        input_ranges = _helper.vision_zero_ranges(vision_input_obj)
        state_vision_ranges = _helper.vision_zero_ranges(
            vision_input_obj, vision_state_obj
        )
        self.assertEqual(sum(n for _, n in input_ranges), 318_767_148)
        self.assertEqual(
            sum(n for _, n in state_vision_ranges) - sum(n for _, n in input_ranges),
            603_979_968,
        )
        self.assertEqual(
            sum(n for _, n in state_ranges) + sum(n for _, n in state_vision_ranges),
            948_554_948,
        )

    def test_vision_inputs_source_matches_zero_and_sentinel_roles(self):
        tree = ast.parse(VISION.read_text())
        cls = _find_class(tree, "VisionInputs")
        annotations = [
            node.target.id
            for node in cls.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        ]
        self.assertEqual(
            annotations,
            [
                *_helper.VISION_INPUT_ZERO_ROLES[:7],
                "vision_slot",
                *_helper.VISION_INPUT_ZERO_ROLES[7:],
            ],
        )
        allocate = _find_method(cls, "allocate")
        call = next(
            node for node in ast.walk(allocate)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "cls"
        )
        for argument, role in zip(call.args, annotations, strict=True):
            if role == "vision_slot":
                self.assertEqual(ast.unparse(argument.func), "torch.full")
                self.assertEqual(ast.unparse(argument.args[1]), "-1")
            else:
                self.assertEqual(ast.unparse(argument.func), "torch.zeros")

    def test_bootstrap_wires_state_and_vision_zero_ranges_conditionally(self):
        tree = ast.parse(BOOTSTRAP.read_text())
        imported = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "state_zero"
            and [alias.name for alias in node.names]
            == ["state_zero_ranges", "vision_zero_ranges"]
            for node in tree.body
        )
        self.assertTrue(imported)
        prepare = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare_single_gpu"
        )
        prepared_model = next(
            node for node in ast.walk(prepare)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "PreparedModel"
        )
        keyword = next(
            kw for kw in prepared_model.keywords if kw.arg == "export_zero_ranges"
        )
        exported = ast.unparse(keyword.value)
        self.assertIn("completion_zero_ranges(completion)", exported)
        self.assertIn(
            "state_zero_ranges(requests, inputs, admission, commands, frame, sequence)",
            exported,
        )
        self.assertIn("vision_zero_ranges(vision_inputs, vision_state)", exported)
        self.assertIn("vision_inputs is None", exported)

        buffers = next(
            node for node in ast.walk(prepare)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "buffers"
                for target in node.targets
            )
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "dict"
        )
        keywords = {kw.arg for kw in buffers.value.keywords if kw.arg}
        self.assertTrue(
            {
                "request_pending_token",
                "sampling_grammar_mask",
                "frame_index",
                "submission_sequence",
            }.issubset(keywords)
        )
        self.assertTrue(
            any(
                isinstance(node, ast.Call)
                and ast.unparse(node.func) in ("sequence.zero_", "frame.zero_")
                for node in ast.walk(prepare)
            )
        )


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs for Inkling 2 state and vision zero-range export."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER = REPO_ROOT / "hyperflare_recipes/recipes/inkling2/state_zero.py"
BOOTSTRAP = REPO_ROOT / "hyperflare_recipes/recipes/inkling2/bootstrap.py"
VISION_STATE = REPO_ROOT / "hyperflare_recipes/recipes/inkling2/vision_state.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location(
        "_inkling2_state_zero", HELPER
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
        for index, (name, nbytes) in enumerate(sizes.items()):
            setattr(self, name, _Tensor(base + index * 0x100, nbytes))
        for name, value in (extra or {}).items():
            setattr(self, name, value)


def _field_sizes():
    capacity = 8
    vocab = 200058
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


def _sentinel_extra(roles: tuple[str, ...]) -> dict[str, _Tensor]:
    return {
        role: _Tensor(0xDEAD0000 + index * 0x10, 64)
        for index, role in enumerate(roles)
    }


class Inkling2StateZeroRangeTests(unittest.TestCase):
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
        self.assertEqual(
            _helper.EXCLUDED_SENTINEL_ROLES["vision_prefill"],
            ("vision_token_indices", "vision_feature_slot"),
        )
        self.assertIn("pending_token", _helper.EXCLUDED_SENTINEL_ROLES["requests"])
        self.assertIn("grammar_mask", _helper.EXCLUDED_SENTINEL_ROLES["requests"])
        self.assertIn("admission_slots", _helper.EXCLUDED_SENTINEL_ROLES["admission"])
        self.assertIn("row_slot_ids", _helper.EXCLUDED_SENTINEL_ROLES["inputs"])
        self.assertIn("page_tables", _helper.EXCLUDED_SENTINEL_ROLES["inputs"])
        self.assertIn("vision_slot", _helper.EXCLUDED_SENTINEL_ROLES["vision_inputs"])
        self.assertIn("feature_slot", _helper.EXCLUDED_SENTINEL_ROLES["vision_state"])
        self.assertNotIn(
            "vision_prefill", _helper._TENSOR_SENTINEL_ROLES
        )

    def test_state_ranges_follow_role_order_and_exclude_sentinels(self):
        request_sizes = {role: 4 for role in _helper.REQUEST_ZERO_ROLES}
        input_sizes = {role: 4 for role in _helper.BATCH_INPUT_ZERO_ROLES}
        admission_sizes = {role: 4 for role in _helper.ADMISSION_ZERO_ROLES}
        command_sizes = {role: 4 for role in _helper.STATE_COMMAND_ZERO_ROLES}
        shared_sentinel = _Tensor(0xBAD, 64)
        requests = _Owner(
            request_sizes,
            base=0x1000,
            extra={
                **_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["requests"]),
                "pending_token": shared_sentinel,
            },
        )
        inputs = _Owner(
            input_sizes,
            base=0x2000,
            extra={
                **_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["inputs"]),
                "row_slot_ids": shared_sentinel,
            },
        )
        admission = _Owner(
            admission_sizes,
            base=0x3000,
            extra=_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["admission"]),
        )
        commands = _Owner(
            command_sizes,
            base=0x4000,
            extra=_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["commands"]),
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
        self.assertNotIn(shared_sentinel, tensors)
        ranges = _helper.state_zero_ranges(
            requests, inputs, admission, commands, frame, sequence
        )
        self.assertEqual(
            ranges,
            tuple((int(t.data_ptr()), int(t.nbytes)) for t in tensors),
        )

    def test_state_helpers_fail_closed_on_missing_aliased_or_invalid_tensors(self):
        sizes = {role: 4 for role in _helper.REQUEST_ZERO_ROLES}
        requests = _Owner(
            sizes,
            base=0x100,
            extra=_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["requests"]),
        )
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
            extra={
                **_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["inputs"]),
                **_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["admission"]),
                **_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["commands"]),
            },
        )
        frame, sequence = _Tensor(0x300, 4), _Tensor(0x304, 8)
        with self.assertRaisesRegex(ValueError, "requests is missing .*grammar_enabled"):
            del requests.grammar_enabled
            _helper.state_zero_ranges(requests, empty, empty, empty, frame, sequence)
        requests = _Owner(
            sizes,
            base=0x100,
            extra=_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["requests"]),
        )
        del requests.pending_token
        with self.assertRaisesRegex(ValueError, "requests is missing sentinel tensor pending_token"):
            _helper.state_zero_ranges(requests, empty, empty, empty, frame, sequence)
        requests = _Owner(
            sizes,
            base=0x100,
            extra=_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["requests"]),
        )
        requests.pending_token = requests.histogram
        with self.assertRaisesRegex(ValueError, "requests zero field aliases a sentinel"):
            _helper.state_zero_ranges(requests, empty, empty, empty, frame, sequence)
        requests = _Owner(
            sizes,
            base=0x100,
            extra=_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["requests"]),
        )
        requests.status = requests.generation
        with self.assertRaisesRegex(ValueError, "requests zero fields alias each other"):
            _helper.state_zero_ranges(requests, empty, empty, empty, frame, sequence)
        with self.assertRaisesRegex(ValueError, "frame is required"):
            _helper.state_zero_ranges(
                _Owner(
                    sizes,
                    base=0x100,
                    extra=_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["requests"]),
                ),
                empty,
                empty,
                empty,
                None,
                sequence,
            )
        bad = _Owner(
            {role: 4 for role in _helper.REQUEST_ZERO_ROLES},
            base=0x100,
            extra=_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["requests"]),
        )
        bad.generation = _Tensor(0x100, 0)
        with self.assertRaisesRegex(ValueError, "positive nbytes"):
            _helper.state_zero_ranges(bad, empty, empty, empty, frame, sequence)
        bad = _Owner(
            {role: 4 for role in _helper.REQUEST_ZERO_ROLES},
            base=0x100,
            extra=_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["requests"]),
        )
        bad.generation = _Tensor(-1, 4)
        with self.assertRaisesRegex(ValueError, "non-negative data_ptr"):
            _helper.state_zero_ranges(bad, empty, empty, empty, frame, sequence)
        with self.assertRaisesRegex(ValueError, "requests is required"):
            _helper.state_zero_ranges(None, empty, empty, empty, frame, sequence)

    def test_vision_ranges_follow_role_order_and_exclude_sentinels(self):
        input_sizes = {role: 4 for role in _helper.VISION_INPUT_ZERO_ROLES}
        state_sizes = {role: 4 for role in _helper.VISION_STATE_ZERO_ROLES}
        sentinel = _Tensor(0xBEEF, 4)
        vision_inputs = _Owner(
            input_sizes, base=0x6000, extra={"vision_slot": sentinel}
        )
        vision_state = _Owner(
            state_sizes,
            base=0x7000,
            extra={
                "feature_slot": sentinel,
                "inputs": object(),
                "prefill": object(),
                "requests": object(),
            },
        )
        tensors = _helper.vision_zero_tensors(vision_inputs, vision_state)
        self.assertEqual(
            tensors,
            tuple(getattr(vision_inputs, r) for r in _helper.VISION_INPUT_ZERO_ROLES)
            + tuple(getattr(vision_state, r) for r in _helper.VISION_STATE_ZERO_ROLES),
        )
        self.assertNotIn(sentinel, tensors)
        ranges = _helper.vision_zero_ranges(vision_inputs, vision_state)
        self.assertEqual(
            ranges,
            tuple((int(t.data_ptr()), int(t.nbytes)) for t in tensors),
        )
        with self.assertRaisesRegex(ValueError, "vision_inputs is required"):
            _helper.vision_zero_ranges(None, vision_state)
        with self.assertRaisesRegex(ValueError, "vision_state is required"):
            _helper.vision_zero_ranges(vision_inputs, None)
        del vision_state.arena
        with self.assertRaisesRegex(ValueError, "vision_state is missing .*arena"):
            _helper.vision_zero_ranges(vision_inputs, vision_state)
        vision_state = _Owner(
            state_sizes,
            base=0x7000,
            extra={"feature_slot": sentinel},
        )
        vision_state.arena = vision_state.feature_slot
        with self.assertRaisesRegex(ValueError, "vision_state zero field aliases a sentinel"):
            _helper.vision_zero_ranges(vision_inputs, vision_state)
        incomplete = _Owner(input_sizes, base=0x6000, extra={"vision_slot": sentinel})
        del incomplete.vision_feature_offset
        with self.assertRaisesRegex(
            ValueError, "vision_inputs is missing .*vision_feature_offset"
        ):
            _helper.vision_zero_ranges(incomplete, vision_state)

    def test_default_byte_totals_match_claim_arithmetic(self):
        requests, inputs, admission, commands, vision_inputs, vision_state = (
            _field_sizes()
        )
        request_obj = _Owner(
            requests,
            base=0x10000,
            extra=_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["requests"]),
        )
        input_obj = _Owner(
            inputs,
            base=0x20000,
            extra=_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["inputs"]),
        )
        admission_obj = _Owner(
            admission,
            base=0x30000,
            extra=_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["admission"]),
        )
        command_obj = _Owner(
            commands,
            base=0x40000,
            extra=_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["commands"]),
        )
        frame, sequence = _Tensor(0x50000, 4), _Tensor(0x50004, 8)
        state_ranges = _helper.state_zero_ranges(
            request_obj, input_obj, admission_obj, command_obj, frame, sequence
        )
        self.assertEqual(sum(nbytes for _, nbytes in state_ranges), 12_838_392)
        self.assertEqual(sum(requests.values()), 6_402_592)
        self.assertEqual(sum(admission.values()), 6_402_340)
        self.assertEqual(sum(commands.values()), 36)
        self.assertEqual(sum(inputs.values()), 33_412)
        self.assertEqual(
            sum(requests.values())
            + sum(inputs.values())
            + sum(admission.values())
            + sum(commands.values())
            + 12,
            12_838_392,
        )
        self.assertEqual(8 * (8 * 200058 + 156) + 8, 12_804_968)
        self.assertEqual(8 * 4096 + 80 * 8 + 4, 33_412)
        vision_input_obj = _Owner(
            vision_inputs,
            base=0x60000,
            extra=_sentinel_extra(_helper.EXCLUDED_SENTINEL_ROLES["vision_inputs"]),
        )
        vision_state_obj = _Owner(
            vision_state,
            base=0x70000,
            extra={"feature_slot": _Tensor(0xBEEF, 4)},
        )
        vision_ranges = _helper.vision_zero_ranges(
            vision_input_obj, vision_state_obj
        )
        self.assertEqual(
            sum(vision_inputs.values()),
            318_767_148,
        )
        self.assertEqual(
            sum(vision_state.values()),
            603_979_872,
        )
        self.assertEqual(
            sum(nbytes for _, nbytes in vision_ranges), 922_747_020
        )
        self.assertEqual(
            sum(nbytes for _, nbytes in state_ranges)
            + sum(nbytes for _, nbytes in vision_ranges),
            935_585_412,
        )
        self.assertEqual(
            round((12_838_392 + 922_747_020) / 1_048_576, 3), 892.244
        )

    def test_vision_inputs_source_matches_zero_and_sentinel_roles(self):
        tree = ast.parse(VISION_STATE.read_text(), filename=str(VISION_STATE))
        constants = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in (
                    "FEATURES",
                    "PATCH_CAPACITIES",
                ):
                    constants[target.id] = ast.literal_eval(node.value)
        self.assertEqual(constants["FEATURES"], 16384)
        self.assertEqual(max(constants["PATCH_CAPACITIES"]), 65536)
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "VisionInputs"
        )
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
        allocate = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "allocate"
        )
        call = next(
            node
            for node in ast.walk(allocate)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "cls"
        )
        for argument, role in zip(call.args, annotations, strict=True):
            if role == "vision_slot":
                self.assertEqual(ast.unparse(argument.func), "torch.full")
                self.assertIn("-1", ast.unparse(argument))
            else:
                self.assertEqual(ast.unparse(argument.func), "torch.zeros", role)

    def test_bootstrap_wires_state_and_conditional_vision_zero_ranges(self):
        source = BOOTSTRAP.read_text()
        self.assertIn(
            "from .state_zero import state_zero_ranges, vision_zero_ranges", source
        )
        self.assertIn("inputs.buffers()", source)
        self.assertIn("commands.buffers()", source)
        self.assertIn("vision_inputs.buffers()", source)
        tree = ast.parse(source, filename=str(BOOTSTRAP))
        prepare_rank = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare_rank"
        )
        exports = [
            node.value
            for node in ast.walk(prepare_rank)
            if isinstance(node, ast.keyword) and node.arg == "export_zero_ranges"
        ]
        self.assertEqual(len(exports), 1)
        value = exports[0]
        self.assertIsInstance(value, ast.Tuple)
        starred = value.elts
        self.assertEqual(len(starred), 4)
        self.assertTrue(all(isinstance(element, ast.Starred) for element in starred))
        storage_call = starred[0].value
        self.assertEqual(ast.unparse(storage_call.func), "storage_ranges")
        self.assertEqual(
            [ast.unparse(arg) for arg in storage_call.args],
            ["weights.scale_scratch"],
        )
        state_call = starred[1].value
        self.assertEqual(ast.unparse(state_call.func), "state_zero_ranges")
        self.assertEqual(
            [ast.unparse(arg) for arg in state_call.args],
            ["requests", "inputs", "admission", "commands", "frame", "sequence"],
        )
        conditional = starred[2].value
        self.assertIsInstance(conditional, ast.IfExp)
        self.assertEqual(ast.unparse(conditional.test), "vision_inputs is None")
        self.assertEqual(ast.unparse(conditional.body), "()")
        vision_call = conditional.orelse
        self.assertIsInstance(vision_call, ast.Call)
        self.assertEqual(ast.unparse(vision_call.func), "vision_zero_ranges")
        self.assertEqual(
            [ast.unparse(arg) for arg in vision_call.args],
            ["vision_inputs", "vision_state"],
        )
        completion_call = starred[3].value
        self.assertEqual(
            ast.unparse(completion_call.func), "completion.zero_ranges"
        )


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static proofs for Step-5 stored-zero export ranges."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = ROOT / "hyperflare_recipes" / "recipes" / "step5" / "state_zero.py"
BOOTSTRAP_PATH = ROOT / "hyperflare_recipes" / "recipes" / "step5" / "bootstrap.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location("step5_state_zero_static", HELPER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helper = _load_helper()


class _FakeTensor:
    def __init__(self, name):
        self.name = name


def _state(module, fields):
    return SimpleNamespace(**{name: _FakeTensor(name) for name in fields})


def _inputs_state(module, *, steering=False):
    names = (
        *module.BATCH_INPUT_ZERO_INITIALIZED_FIELDS,
        *module.BATCH_INPUT_SENTINEL_INITIALIZED_FIELDS,
    )
    state = _state(module, names)
    state.steering_scales = _FakeTensor("steering_scales") if steering else None
    return state


def _states(module, *, steering=False):
    requests = _state(module, (*module.REQUEST_ZERO_INITIALIZED_FIELDS,
                               *module.REQUEST_SENTINEL_INITIALIZED_FIELDS))
    admission = _state(module, (*module.ADMISSION_ZERO_INITIALIZED_FIELDS,
                                 *module.ADMISSION_SENTINEL_INITIALIZED_FIELDS))
    commands = _state(module, (*module.STATE_COMMAND_ZERO_INITIALIZED_FIELDS,
                                *module.STATE_COMMAND_SENTINEL_INITIALIZED_FIELDS,
                                *module.STATE_COMMAND_NON_ABI_FIELDS))
    commands.errors = _FakeTensor("errors")
    inputs = _inputs_state(module, steering=steering)
    return requests, admission, commands, inputs, _FakeTensor("frame"), _FakeTensor("sequence")


class FieldRoleTests(unittest.TestCase):
    def test_role_sets_are_disjoint_and_exact(self):
        self.assertEqual(len(helper.REQUEST_ZERO_INITIALIZED_FIELDS), 13)
        self.assertEqual(len(helper.ADMISSION_ZERO_INITIALIZED_FIELDS), 9)
        self.assertEqual(len(helper.STATE_COMMAND_ZERO_INITIALIZED_FIELDS), 2)
        self.assertEqual(len(helper.BATCH_INPUT_ZERO_INITIALIZED_FIELDS), 6)
        self.assertEqual(helper.REQUEST_SENTINEL_INITIALIZED_FIELDS,
                         ("pending_token", "eos_token_ids", "grammar_mask"))
        self.assertEqual(helper.ADMISSION_SENTINEL_INITIALIZED_FIELDS,
                         ("admission_slots", "admission_eos_token_ids", "admission_grammar_mask"))
        self.assertEqual(helper.STATE_COMMAND_SENTINEL_INITIALIZED_FIELDS,
                         ("request_slots", "source_slots", "destination_slots", "expected_consumed"))
        self.assertEqual(helper.STATE_COMMAND_NON_ABI_FIELDS, ("errors",))
        self.assertEqual(helper.BATCH_INPUT_SENTINEL_INITIALIZED_FIELDS,
                         ("row_slot_ids", "page_tables", "prefill_row"))
        self.assertEqual(helper.BATCH_INPUT_OPTIONAL_ZERO_INITIALIZED_FIELDS, ("steering_scales",))
        for zero, sentinel in (
            (helper.REQUEST_ZERO_INITIALIZED_FIELDS, helper.REQUEST_SENTINEL_INITIALIZED_FIELDS),
            (helper.ADMISSION_ZERO_INITIALIZED_FIELDS, helper.ADMISSION_SENTINEL_INITIALIZED_FIELDS),
            (helper.STATE_COMMAND_ZERO_INITIALIZED_FIELDS,
             (*helper.STATE_COMMAND_SENTINEL_INITIALIZED_FIELDS, *helper.STATE_COMMAND_NON_ABI_FIELDS)),
            (helper.BATCH_INPUT_ZERO_INITIALIZED_FIELDS,
             (*helper.BATCH_INPUT_SENTINEL_INITIALIZED_FIELDS,
              *helper.BATCH_INPUT_OPTIONAL_ZERO_INITIALIZED_FIELDS)),
        ):
            self.assertTrue(set(zero).isdisjoint(sentinel))

    def test_selected_tensors_exclude_sentinels_and_errors(self):
        requests, admission, commands, inputs, frame, sequence = _states(helper)
        selected = helper.state_zero_initialized_tensors(
            requests, admission, commands, inputs, frame, sequence)
        names = tuple(tensor.name for tensor in selected)
        expected = (
            *helper.REQUEST_ZERO_INITIALIZED_FIELDS,
            *helper.ADMISSION_ZERO_INITIALIZED_FIELDS,
            *helper.STATE_COMMAND_ZERO_INITIALIZED_FIELDS,
            *helper.BATCH_INPUT_ZERO_INITIALIZED_FIELDS,
            "frame",
            "sequence",
        )
        self.assertEqual(names, expected)
        excluded = {
            *helper.REQUEST_SENTINEL_INITIALIZED_FIELDS,
            *helper.ADMISSION_SENTINEL_INITIALIZED_FIELDS,
            *helper.STATE_COMMAND_SENTINEL_INITIALIZED_FIELDS,
            *helper.STATE_COMMAND_NON_ABI_FIELDS,
            *helper.BATCH_INPUT_SENTINEL_INITIALIZED_FIELDS,
        }
        self.assertTrue(set(names).isdisjoint(excluded))
        self.assertEqual(len(names), len(set(names)))

    def test_optional_steering_selected_only_when_present(self):
        plain = helper.state_zero_initialized_tensors(*_states(helper))
        self.assertNotIn("steering_scales", tuple(t.name for t in plain))
        steered = helper.state_zero_initialized_tensors(*_states(helper, steering=True))
        names = tuple(t.name for t in steered)
        self.assertEqual(names.count("steering_scales"), 1)
        self.assertEqual(len(steered), len(plain) + 1)
        self.assertEqual(names[-3:], ("steering_scales", "frame", "sequence"))

    def test_missing_required_field_fails_closed(self):
        for state_index, field in (
            (0, "generation"),
            (0, "grammar_enabled"),
            (1, "admission_histogram"),
            (2, "operation"),
            (3, "token_ids"),
        ):
            states = list(_states(helper))
            delattr(states[state_index], field)
            with self.assertRaises(AttributeError, msg=field):
                helper.state_zero_initialized_tensors(*states)


class ByteWitnessTests(unittest.TestCase):
    def test_exact_step5_witnesses(self):
        # recipe PreparationConfig: max_concurrency=32, vocab=128000, prefill=4096.
        self.assertEqual(
            helper.state_zero_bytes(32, 128000, 4096),
            32_808_344,
        )
        self.assertEqual(
            helper.state_zero_bytes(32, 128000, 4096),
            8 + 32 * (8 * 128000 + 156) + 8 * 4096 + 80 * 32 + 4 + 12,
        )
        # max_concurrency=4 witness for the same formula.
        self.assertEqual(
            helper.state_zero_bytes(4, 128000, 4096),
            4_129_736,
        )
        self.assertEqual(
            helper.state_zero_bytes(32, 128000, 4096) - helper.state_zero_bytes(4, 128000, 4096),
            28 * (8 * 128000 + 156) + 28 * 80,
        )
        # 32,773,000 B state + 35,332 B upload + 12 B counters at slots=32.
        self.assertEqual(8 + 32 * (8 * 128000 + 156), 32_773_000)
        self.assertEqual(8 * 4096 + 80 * 32 + 4, 35_332)
        self.assertEqual(4_129_736 - 32_808_344, -28_678_608)

    def test_steering_adds_four_bytes_per_slot(self):
        for capacity in (1, 4, 32):
            base = helper.state_zero_bytes(capacity, 128000, 4096)
            self.assertEqual(
                helper.state_zero_bytes(capacity, 128000, 4096, steering=True) - base,
                4 * capacity,
            )

    def test_bad_arguments_raise(self):
        for args in ((-1, 128000, 4096), (4, -1, 4096), (4, 128000, -1),
                     (True, 128000, 4096), (4, 128000, 4096.0)):
            with self.assertRaises(ValueError):
                helper.state_zero_bytes(*args)


class SourceWiringTests(unittest.TestCase):
    def test_helper_is_pure_stdlib(self):
        tree = ast.parse(HELPER_PATH.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertEqual([alias.name for alias in node.names], ["__future__"])
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.module, "__future__")
        self.assertFalse(any(isinstance(node, ast.Name) and node.id == "torch"
                             for node in ast.walk(tree)))

    def test_step5_bootstrap_wires_state_zero_ranges(self):
        source = BOOTSTRAP_PATH.read_text()
        tree = ast.parse(source)
        relative_imports = [
            node for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "state_zero"
        ]
        self.assertEqual(len(relative_imports), 1)
        self.assertEqual(relative_imports[0].level, 1)
        self.assertEqual([a.name for a in relative_imports[0].names],
                         ["state_zero_initialized_tensors"])

        prepare = next(node for node in tree.body
                       if isinstance(node, ast.FunctionDef) and node.name == "prepare_rank")
        body_source = ast.get_source_segment(source, prepare)
        for required in (
            "requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)",
            "inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)",
            "admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)",
            "commands = StateCommands.allocate(device, capacity=slots)",
            "frame = torch.zeros(1, dtype=torch.int32, device=device)",
            "sequence = torch.zeros(1, dtype=torch.int64, device=device)",
            "buffers = dict(inputs.buffers(), **vision_inputs.buffers(), **vision_prefill.buffers(), **commands.buffers(),",
            "**{name: getattr(admission, name) for name in admission.__dataclass_fields__},",
            "request_pending_token=requests.pending_token,",
            "sampling_grammar_mask=requests.grammar_mask, frame_index=frame, submission_sequence=sequence, **completion.buffers())",
            "resources=(scoring, weights, pool, requests, inputs, admission, commands, arena, forwards, prefill_storage,",
        ):
            self.assertIn(required, body_source)
        call = "storage_ranges(state_zero_initialized_tensors(\n                               requests, admission, commands, inputs, frame, sequence))"
        self.assertIn(call, body_source)
        self.assertIn("export_zero_ranges=(", body_source)
        self.assertNotIn("pending_token)", call)
        self.assertNotIn("page_tables", call)
        self.assertNotIn("errors", call)
        # The call must be part of export_zero_ranges in prepare_rank.
        export = next(
            kw for node in ast.walk(prepare)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "PreparedModel"
            for kw in node.keywords if kw.arg == "export_zero_ranges"
        )
        export_source = ast.get_source_segment(source, export.value)
        self.assertIn("storage_ranges(state_zero_initialized_tensors(", export_source)
        self.assertIn("state_zero_initialized_tensors(\n                               requests, admission, commands, inputs, frame, sequence)",
                      export_source)
        self.assertIn("storage_ranges(disposable)", export_source)


if __name__ == "__main__":
    unittest.main()

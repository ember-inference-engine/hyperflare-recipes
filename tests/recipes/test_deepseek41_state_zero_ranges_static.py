# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs for request/admission/command state export zero ranges."""

from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = (
    REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/state_zero_roles.py"
)
BOOTSTRAP_PATH = (
    REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"
)
DTYPE_BYTES = {
    "int32": 4,
    "int64": 8,
    "uint64": 8,
    "float32": 4,
}


def _load_helper():
    name = "state_zero_roles_test"
    spec = importlib.util.spec_from_file_location(name, HELPER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


helper = _load_helper()


class _FakeTensor:
    def __init__(self, name, shape, dtype):
        self.name = name
        self.shape = tuple(shape)
        self.dtype = dtype
        self.nbytes = math.prod(self.shape) * DTYPE_BYTES[dtype]

    def __repr__(self):
        return f"_FakeTensor({self.name!r}, {self.shape}, {self.dtype!r})"


def _state(fields):
    return SimpleNamespace(**fields)


def _allocate_state(capacity, vocab_size):
    mask_words = (vocab_size + 31) // 32

    def tensor(name, shape, dtype):
        return _FakeTensor(name, shape, dtype)

    requests = _state({
        "generation": tensor("generation", (capacity,), "int64"),
        "consumed_tokens": tensor("consumed_tokens", (capacity,), "int64"),
        "generated_tokens": tensor("generated_tokens", (capacity,), "int64"),
        "pending_token": tensor("pending_token", (capacity,), "int64"),
        "status": tensor("status", (capacity,), "int32"),
        "error_code": tensor("error_code", (capacity,), "int32"),
        "seed": tensor("seed", (capacity,), "uint64"),
        "rng_counter": tensor("rng_counter", (capacity,), "uint64"),
        "histogram": tensor("histogram", (capacity, vocab_size), "int32"),
        "parameters": tensor("parameters", (capacity, 6), "float32"),
        "top_k": tensor("top_k", (capacity,), "int32"),
        "max_new_tokens": tensor("max_new_tokens", (capacity,), "int64"),
        "eos_token_ids": tensor("eos_token_ids", (capacity, 8), "int64"),
        "eos_count": tensor("eos_count", (capacity,), "int32"),
        "grammar_mask": tensor(
            "grammar_mask", (capacity, mask_words), "int32"
        ),
        "grammar_enabled": tensor("grammar_enabled", (capacity,), "int32"),
    })
    admission = _state({
        "admission_count": tensor("admission_count", (1,), "int32"),
        "admission_slots": tensor("admission_slots", (capacity,), "int32"),
        "admission_generations": tensor(
            "admission_generations", (capacity,), "int64"
        ),
        "admission_seed_bits": tensor(
            "admission_seed_bits", (capacity,), "int64"
        ),
        "admission_parameters": tensor(
            "admission_parameters", (capacity, 6), "float32"
        ),
        "admission_top_k": tensor("admission_top_k", (capacity,), "int32"),
        "admission_max_new_tokens": tensor(
            "admission_max_new_tokens", (capacity,), "int64"
        ),
        "admission_eos_token_ids": tensor(
            "admission_eos_token_ids", (capacity, 8), "int64"
        ),
        "admission_eos_count": tensor(
            "admission_eos_count", (capacity,), "int32"
        ),
        "admission_histogram": tensor(
            "admission_histogram", (capacity, vocab_size), "int32"
        ),
        "admission_grammar_mask": tensor(
            "admission_grammar_mask", (capacity, mask_words), "int32"
        ),
        "admission_grammar_enabled": tensor(
            "admission_grammar_enabled", (capacity,), "int32"
        ),
    })
    commands = _state({
        "request_slots": tensor("request_slots", (capacity,), "int64"),
        "source_slots": tensor("source_slots", (capacity,), "int64"),
        "destination_slots": tensor(
            "destination_slots", (capacity,), "int64"
        ),
        "operation": tensor("operation", (capacity,), "int32"),
        "expected_consumed": tensor(
            "expected_consumed", (capacity,), "int64"
        ),
        "num_ops": tensor("num_ops", (1,), "int32"),
        "errors": tensor("errors", (capacity,), "int32"),
    })
    return requests, admission, commands


class TestStateZeroRoles(unittest.TestCase):
    def test_field_sets_are_disjoint_and_cover_source_dataclasses(self):
        request_fields = (
            helper.REQUEST_ZERO_INITIALIZED_FIELDS
            + helper.REQUEST_SENTINEL_INITIALIZED_FIELDS
        )
        admission_fields = (
            helper.ADMISSION_ZERO_INITIALIZED_FIELDS
            + helper.ADMISSION_SENTINEL_INITIALIZED_FIELDS
        )
        command_fields = (
            helper.STATE_COMMAND_ZERO_INITIALIZED_FIELDS
            + helper.STATE_COMMAND_SENTINEL_INITIALIZED_FIELDS
            + helper.STATE_COMMAND_NON_ABI_FIELDS
        )
        self.assertEqual(len(request_fields), 16)
        self.assertEqual(len(admission_fields), 12)
        self.assertEqual(len(command_fields), 7)
        for fields in (request_fields, admission_fields, command_fields):
            self.assertEqual(len(fields), len(set(fields)))
        zero_fields = (
            set(helper.REQUEST_ZERO_INITIALIZED_FIELDS)
            | set(helper.ADMISSION_ZERO_INITIALIZED_FIELDS)
            | set(helper.STATE_COMMAND_ZERO_INITIALIZED_FIELDS)
        )
        sentinel_fields = (
            set(helper.REQUEST_SENTINEL_INITIALIZED_FIELDS)
            | set(helper.ADMISSION_SENTINEL_INITIALIZED_FIELDS)
            | set(helper.STATE_COMMAND_SENTINEL_INITIALIZED_FIELDS)
        )
        self.assertFalse(zero_fields & sentinel_fields)
        self.assertNotIn("errors", zero_fields)
        self.assertIn("errors", helper.STATE_COMMAND_NON_ABI_FIELDS)
        self.assertNotIn("grammar_mask", helper.REQUEST_ZERO_INITIALIZED_FIELDS)
        self.assertNotIn(
            "admission_grammar_mask",
            helper.ADMISSION_ZERO_INITIALIZED_FIELDS,
        )
        self.assertNotIn(
            "pending_token", helper.REQUEST_ZERO_INITIALIZED_FIELDS
        )
        self.assertNotIn(
            "admission_slots", helper.ADMISSION_ZERO_INITIALIZED_FIELDS
        )
        self.assertNotIn(
            "expected_consumed",
            helper.STATE_COMMAND_ZERO_INITIALIZED_FIELDS,
        )

    def test_selection_returns_only_zero_initialized_tensors(self):
        capacity, vocab_size = 32, 129280
        requests, admission, commands = _allocate_state(
            capacity, vocab_size
        )
        selected = helper.state_zero_initialized_tensors(
            requests, admission, commands
        )
        expected = tuple(
            getattr(requests, name)
            for name in helper.REQUEST_ZERO_INITIALIZED_FIELDS
        ) + tuple(
            getattr(admission, name)
            for name in helper.ADMISSION_ZERO_INITIALIZED_FIELDS
        ) + tuple(
            getattr(commands, name)
            for name in helper.STATE_COMMAND_ZERO_INITIALIZED_FIELDS
        )
        self.assertEqual(selected, expected)
        self.assertNotIn(requests.grammar_mask, selected)
        self.assertNotIn(requests.pending_token, selected)
        self.assertNotIn(requests.eos_token_ids, selected)
        self.assertNotIn(admission.admission_slots, selected)
        self.assertNotIn(admission.admission_grammar_mask, selected)
        self.assertNotIn(admission.admission_eos_token_ids, selected)
        self.assertNotIn(commands.source_slots, selected)
        self.assertNotIn(commands.expected_consumed, selected)
        self.assertNotIn(commands.errors, selected)
        self.assertEqual(
            sum(tensor.nbytes for tensor in selected), 33_100_680
        )
        by_name = {tensor.name: tensor for tensor in selected}
        self.assertEqual(
            by_name["histogram"].nbytes
            + by_name["admission_histogram"].nbytes,
            2 * capacity * vocab_size * 4,
        )

    def test_selected_bytes_at_default_and_other_capacities(self):
        for capacity in (1, 4, 32, 64):
            with self.subTest(capacity=capacity):
                requests, admission, commands = _allocate_state(
                    capacity, 129280
                )
                selected = helper.state_zero_initialized_tensors(
                    requests, admission, commands
                )
                self.assertEqual(
                    sum(tensor.nbytes for tensor in selected),
                    8 + capacity * (8 * 129280 + 156),
                )

    def test_missing_field_fails_closed(self):
        requests, admission, commands = _allocate_state(32, 129280)
        del requests.histogram
        with self.assertRaises(AttributeError):
            helper.state_zero_initialized_tensors(
                requests, admission, commands
            )

    def test_both_rank_paths_extend_disposable_before_prepared_model(self):
        tree = ast.parse(BOOTSTRAP_PATH.read_text())
        imported = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "state_zero_roles"
            and [
                alias.name
                for alias in node.names
                if alias.name == "state_zero_initialized_tensors"
            ]
            for node in tree.body
        )
        self.assertTrue(imported)
        functions = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        for name in ("_assemble_reference_prepared_model", "prepare_rank"):
            function = functions[name]
            state_calls = []
            model_calls = []
            for node in ast.walk(function):
                if not isinstance(node, ast.Call):
                    continue
                if (
                    isinstance(node.func, ast.Name)
                    and node.func.id == "PreparedModel"
                ):
                    model_calls.append(node.lineno)
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "extend"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "disposable"
                    and len(node.args) == 1
                    and isinstance(node.args[0], ast.Call)
                    and isinstance(node.args[0].func, ast.Name)
                    and node.args[0].func.id
                    == "state_zero_initialized_tensors"
                ):
                    arguments = [
                        arg.id
                        for arg in node.args[0].args
                        if isinstance(arg, ast.Name)
                    ]
                    if arguments == [
                        "requests",
                        "admission",
                        "commands",
                    ]:
                        state_calls.append(node.lineno)
            self.assertEqual(len(state_calls), 1, name)
            self.assertEqual(len(model_calls), 1, name)
            self.assertLess(state_calls[0], model_calls[0], name)


if __name__ == "__main__":
    unittest.main()

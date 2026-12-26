# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof that DeepSeek V4 request/admission/command zero state is zero-ranged."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek4/state_zero.py"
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
    def __init__(self, ptr: int, nbytes: int):
        self._ptr = ptr
        self.nbytes = nbytes

    def data_ptr(self) -> int:
        return self._ptr


class _FakeOwner:
    def __init__(self, fields: tuple[str, ...], sentinels: tuple[str, ...], base: int):
        for index, role in enumerate(fields):
            setattr(self, role, _FakeTensor(base + index * 0x10, 16))
        for index, role in enumerate(sentinels):
            setattr(self, role, _FakeTensor(base + 0x800 + index * 0x10, 16))


class DeepSeek4StateZeroRangesTests(unittest.TestCase):
    def test_helper_returns_exact_zero_fields_and_excludes_sentinels(self):
        namespace = _helper_namespace()
        helper = namespace["state_zero_initialized_tensors"]
        requests = _FakeOwner(namespace["REQUEST_ZERO_FIELDS"], namespace["REQUEST_SENTINEL_FIELDS"], 0x1000)
        admission = _FakeOwner(namespace["ADMISSION_ZERO_FIELDS"], namespace["ADMISSION_SENTINEL_FIELDS"], 0x3000)
        commands = _FakeOwner(namespace["COMMAND_ZERO_FIELDS"], namespace["COMMAND_SENTINEL_FIELDS"], 0x5000)
        tensors = helper(requests, admission, commands)
        self.assertEqual(len(tensors), 24)
        expected = (
            tuple(getattr(requests, role) for role in namespace["REQUEST_ZERO_FIELDS"])
            + tuple(getattr(admission, role) for role in namespace["ADMISSION_ZERO_FIELDS"])
            + tuple(getattr(commands, role) for role in namespace["COMMAND_ZERO_FIELDS"])
        )
        self.assertEqual(tensors, expected)
        sentinel_ids = {
            id(getattr(owner, role))
            for owner, fields in (
                (requests, namespace["REQUEST_SENTINEL_FIELDS"]),
                (admission, namespace["ADMISSION_SENTINEL_FIELDS"]),
                (commands, namespace["COMMAND_SENTINEL_FIELDS"]),
            )
            for role in fields
        }
        self.assertTrue(all(id(tensor) not in sentinel_ids for tensor in tensors))

    def test_exact_default_stored_zero_byte_arithmetic(self):
        capacity = 32
        vocab_size = 129280
        request_histogram = capacity * vocab_size * 4
        request_scalars = 6 * capacity * 8 + 5 * capacity * 4 + capacity * 6 * 4
        admission_histogram = capacity * vocab_size * 4
        admission_scalars = 4 + 3 * capacity * 8 + 3 * capacity * 4 + capacity * 6 * 4
        commands = capacity * 4 + 4
        self.assertEqual(request_histogram + request_scalars, 16_550_784)
        self.assertEqual(admission_histogram + admission_scalars, 16_549_764)
        self.assertEqual(commands, 132)
        self.assertEqual(
            request_histogram + request_scalars + admission_histogram + admission_scalars + commands,
            33_100_680,
        )
        self.assertEqual(capacity * (8 * vocab_size + 156) + 8, 33_100_680)

    def test_helper_fails_closed_on_missing_or_aliased_fields(self):
        namespace = _helper_namespace()
        helper = namespace["state_zero_initialized_tensors"]
        requests = _FakeOwner(namespace["REQUEST_ZERO_FIELDS"], namespace["REQUEST_SENTINEL_FIELDS"], 0x1000)
        admission = _FakeOwner(namespace["ADMISSION_ZERO_FIELDS"], namespace["ADMISSION_SENTINEL_FIELDS"], 0x3000)
        commands = _FakeOwner(namespace["COMMAND_ZERO_FIELDS"], namespace["COMMAND_SENTINEL_FIELDS"], 0x5000)
        del commands.num_ops
        with self.assertRaisesRegex(ValueError, "command state is missing"):
            helper(requests, admission, commands)
        commands.num_ops = _FakeTensor(0x6000, 4)
        requests.pending_token = requests.histogram
        with self.assertRaisesRegex(ValueError, "aliases a sentinel"):
            helper(requests, admission, commands)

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
        calls = [
            element.value
            for element in value.elts
            if isinstance(element, ast.Starred)
            and isinstance(element.value, ast.Call)
            and isinstance(element.value.func, ast.Name)
            and element.value.func.id == "state_zero_initialized_tensors"
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual([ast.unparse(arg) for arg in calls[0].args], ["requests", "admission", "commands"])
        source = BOOTSTRAP_PATH.read_text()
        self.assertIn("from .state_zero import state_zero_initialized_tensors", source)
        self.assertIn("storage_ranges(disposable)", source)
        self.assertIn("export_zero_ranges", source)


if __name__ == "__main__":
    unittest.main()

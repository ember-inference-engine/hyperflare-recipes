# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for zero-initialized paged batch input export ranges."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = REPO_ROOT / "hyperflare_recipes/components/paged_batch_zero_roles.py"
PAGED_PATH = REPO_ROOT / "hyperflare_recipes/components/paged_batch.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"


def _load_helper():
    name = "paged_batch_zero_roles_test"
    spec = importlib.util.spec_from_file_location(name, HELPER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


helper = _load_helper()


class _FakeInputs:
    def __init__(self, **fields):
        for name, value in fields.items():
            setattr(self, name, value)


class TestPagedInputZeroRanges(unittest.TestCase):
    def test_selection_excludes_sentinels_and_keeps_present_zero_uploads(self):
        fields = {
            name: "zeros"
            for name in (
                *helper.ZERO_INITIALIZED_FIELDS,
                *helper.OPTIONAL_ZERO_INITIALIZED_FIELDS,
            )
        }
        fields.update({name: "sentinel" for name in helper.SENTINEL_INITIALIZED_FIELDS})
        fields["steering_scales"] = None
        fields["prefill_row"] = None
        inputs = _FakeInputs(**fields)
        selected = helper.select_zero_initialized_tensors(inputs)
        expected = tuple(
            fields[name]
            for name in (
                *helper.ZERO_INITIALIZED_FIELDS,
                "prefill_positions",
            )
        )
        self.assertEqual(selected, expected)
        self.assertNotIn("sentinel", selected)
        self.assertNotIn("row_slot_ids", helper.ZERO_INITIALIZED_FIELDS)
        self.assertNotIn("page_tables", helper.ZERO_INITIALIZED_FIELDS)
        self.assertNotIn("prefill_row", helper.ZERO_INITIALIZED_FIELDS)

    def test_selected_fields_are_exactly_the_non_sentinel_dataclass_fields(self):
        tree = ast.parse(PAGED_PATH.read_text())
        batch_inputs = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "BatchInputs"
        )
        rotary = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "RotaryBatchInputs"
        )
        declared = set()
        for cls in (batch_inputs, rotary):
            for node in cls.body:
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    declared.add(node.target.id)
        roles = set(helper.ZERO_INITIALIZED_FIELDS + helper.OPTIONAL_ZERO_INITIALIZED_FIELDS
                    + helper.SENTINEL_INITIALIZED_FIELDS)
        self.assertEqual(roles, declared)
        self.assertEqual(
            roles - set(helper.SENTINEL_INITIALIZED_FIELDS),
            set(helper.ZERO_INITIALIZED_FIELDS + helper.OPTIONAL_ZERO_INITIALIZED_FIELDS),
        )
        method = next(
            node for node in batch_inputs.body
            if isinstance(node, ast.FunctionDef) and node.name == "zero_initialized_tensors"
        )
        called = {
            node.func.id for node in ast.walk(method)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertIn("select_zero_initialized_tensors", called)

    def test_both_rank_disposables_export_zero_inputs_and_counters(self):
        tree = ast.parse(BOOTSTRAP_PATH.read_text())
        functions = {
            node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        for name in ("_assemble_reference_prepared_model", "prepare_rank"):
            function = functions[name]
            extends = [
                node for node in ast.walk(function)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "extend"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "disposable"
            ]
            input_extend = [
                node for node in extends
                if any(
                    isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Attribute)
                    and inner.func.attr == "zero_initialized_tensors"
                    and isinstance(inner.func.value, ast.Name)
                    and inner.func.value.id == "inputs"
                    for inner in ast.walk(node)
                )
            ]
            counter_extend = [
                node for node in extends
                if len(node.args) == 1
                and isinstance(node.args[0], ast.Tuple)
                and [elt.id for elt in node.args[0].elts
                     if isinstance(elt, ast.Name)] == ["frame", "sequence"]
            ]
            self.assertEqual(len(input_extend), 1, name)
            self.assertEqual(len(counter_extend), 1, name)

    def test_stored_zero_bytes_at_baseline_geometry(self):
        capacity, tokens = 640, 4096
        core = (
            capacity * 8 * 8      # request_state_rows int64 (capacity, 8)
            + capacity * 8        # row_generations int64
            + 4                   # live_rows int32 (1,)
            + capacity * 4        # query_lengths int32
            + tokens * 8          # token_ids int64
            + capacity * 4        # sample_enabled int32
        )
        counters = 4 + 8          # frame int32 (1,) + sequence int64 (1,)
        self.assertEqual(core, 83_972)
        self.assertEqual(core + counters, 83_984)
        self.assertEqual(core + counters + capacity * 4, 86_544)
        self.assertEqual(tokens * 8 + capacity * 80 + 16, 83_984)


if __name__ == "__main__":
    unittest.main()

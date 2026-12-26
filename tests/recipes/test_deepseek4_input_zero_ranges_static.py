# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs for DeepSeek V4 upload/counter zero-range export."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER = REPO_ROOT / "hyperflare_recipes/recipes/deepseek4/input_zero.py"
BOOTSTRAP = REPO_ROOT / "hyperflare_recipes/recipes/deepseek4/bootstrap.py"
PAGED_BATCH = REPO_ROOT / "hyperflare_recipes/components/paged_batch.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location("_deepseek4_input_zero", HELPER)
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


def _owner(*, base: int = 0x10000, optional: dict | None = None):
    capacity = 32
    sizes = {
        "request_state_rows": capacity * 8 * 8,
        "row_generations": capacity * 8,
        "live_rows": 4,
        "query_lengths": capacity * 4,
        "token_ids": 4096 * 8,
        "sample_enabled": capacity * 4,
    }
    extra = {
        "row_slot_ids": _Tensor(base + 0x800, capacity * 4),
        "page_tables": _Tensor(base + 0x900, capacity * 4096 * 4),
        "prefill_row": None,
        "steering_scales": None,
    }
    if optional:
        extra.update(optional)
    return _Owner(sizes, base=base, extra=extra)


def _sentinels(owner):
    return (owner.row_slot_ids, owner.page_tables)


class DeepSeek4InputZeroRangeTests(unittest.TestCase):
    def test_role_tuples_match_audited_zero_and_sentinel_sets(self):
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
            _helper.BATCH_INPUT_REQUIRED_SENTINEL_ROLES,
            ("row_slot_ids", "page_tables"),
        )
        self.assertEqual(
            _helper.BATCH_INPUT_OPTIONAL_EXCLUDED_ROLES,
            ("prefill_row", "steering_scales"),
        )
        excluded = _helper.EXCLUDED_SENTINEL_ROLES["inputs"]
        self.assertFalse(set(_helper.BATCH_INPUT_ZERO_ROLES) & set(excluded))
        self.assertEqual(
            excluded,
            (
                "row_slot_ids",
                "page_tables",
                "prefill_row",
                "steering_scales",
            ),
        )
        self.assertEqual(
            len(_helper.BATCH_INPUT_ZERO_ROLES),
            len(set(_helper.BATCH_INPUT_ZERO_ROLES)),
        )

    def test_ranges_follow_role_order_and_exclude_sentinels(self):
        inputs = _owner()
        frame, sequence = _Tensor(0x5000, 4), _Tensor(0x5004, 8)
        tensors = _helper.input_zero_initialized_tensors(inputs, frame, sequence)
        self.assertEqual(
            tensors,
            tuple(getattr(inputs, role) for role in _helper.BATCH_INPUT_ZERO_ROLES)
            + (frame, sequence),
        )
        self.assertNotIn(_sentinels(inputs)[0], tensors)
        self.assertNotIn(_sentinels(inputs)[1], tensors)
        ranges = _helper.input_zero_ranges(inputs, frame, sequence)
        self.assertEqual(
            ranges,
            tuple((int(t.data_ptr()), int(t.nbytes)) for t in tensors),
        )
        self.assertEqual(ranges[-2:], ((0x5000, 4), (0x5004, 8)))

    def test_optional_fields_are_excluded_and_alias_checked(self):
        steering = _Tensor(0x8800, 32 * 4)
        prefill_row = _Tensor(0x8900, 4)
        inputs = _owner(
            optional={
                "steering_scales": steering,
                "prefill_row": prefill_row,
            }
        )
        frame, sequence = _Tensor(0x5000, 4), _Tensor(0x5004, 8)
        tensors = _helper.input_zero_initialized_tensors(inputs, frame, sequence)
        self.assertNotIn(steering, tensors)
        self.assertNotIn(prefill_row, tensors)
        inputs = _owner(optional={"steering_scales": _Tensor(0x8A00, 128)})
        inputs.steering_scales = inputs.token_ids
        with self.assertRaisesRegex(ValueError, "aliases a sentinel"):
            _helper.input_zero_ranges(inputs, frame, sequence)
        inputs = _owner(optional={"prefill_row": _Tensor(0x8B00, 4)})
        inputs.prefill_row = inputs.sample_enabled
        with self.assertRaisesRegex(ValueError, "aliases a sentinel"):
            _helper.input_zero_ranges(inputs, frame, sequence)

    def test_helper_fails_closed_on_missing_aliased_or_invalid_tensors(self):
        frame, sequence = _Tensor(0x5000, 4), _Tensor(0x5004, 8)
        inputs = _owner()
        del inputs.token_ids
        with self.assertRaisesRegex(ValueError, "inputs is missing .*token_ids"):
            _helper.input_zero_ranges(inputs, frame, sequence)
        inputs = _owner()
        del inputs.row_slot_ids
        with self.assertRaisesRegex(
            ValueError, "inputs is missing sentinel tensor row_slot_ids"
        ):
            _helper.input_zero_ranges(inputs, frame, sequence)
        inputs = _owner()
        inputs.page_tables = inputs.token_ids
        with self.assertRaisesRegex(ValueError, "inputs zero field aliases a sentinel"):
            _helper.input_zero_ranges(inputs, frame, sequence)
        inputs = _owner()
        inputs.sample_enabled = inputs.live_rows
        with self.assertRaisesRegex(ValueError, "inputs zero fields alias each other"):
            _helper.input_zero_ranges(inputs, frame, sequence)
        with self.assertRaisesRegex(ValueError, "frame is required"):
            _helper.input_zero_ranges(_owner(), None, sequence)
        with self.assertRaisesRegex(ValueError, "sequence is required"):
            _helper.input_zero_ranges(_owner(), frame, None)
        inputs = _owner()
        inputs.token_ids = _Tensor(0x100, 0)
        with self.assertRaisesRegex(ValueError, "positive nbytes"):
            _helper.input_zero_ranges(inputs, frame, sequence)
        inputs = _owner()
        inputs.token_ids = _Tensor(-1, 8)
        with self.assertRaisesRegex(ValueError, "non-negative data_ptr"):
            _helper.input_zero_ranges(inputs, frame, sequence)
        with self.assertRaisesRegex(ValueError, "inputs is required"):
            _helper.input_zero_ranges(None, frame, sequence)

    def test_exact_default_stored_zero_byte_arithmetic(self):
        capacity = 32
        tokens = 4096
        self.assertEqual(capacity * 8 * 8, 2048)
        self.assertEqual(capacity * 8, 256)
        self.assertEqual(capacity * 4, 128)
        self.assertEqual(tokens * 8, 32768)
        upload = 2048 + 256 + 4 + 128 + 32768 + 128
        self.assertEqual(upload, 35_332)
        self.assertEqual(8 * tokens + 80 * capacity + 4, 35_332)
        self.assertEqual(upload + 4 + 8, 35_344)
        self.assertEqual(round(35_344 / 1024, 3), 34.516)
        self.assertEqual(capacity * 4 + capacity * 4096 * 4, 524_416)

    def test_paged_batch_source_matches_zero_and_sentinel_roles(self):
        tree = ast.parse(PAGED_BATCH.read_text(), filename=str(PAGED_BATCH))
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "BatchInputs"
        )
        annotations = [
            node.target.id
            for node in cls.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        ]
        self.assertEqual(
            annotations,
            [
                "request_state_rows",
                "row_slot_ids",
                "row_generations",
                "live_rows",
                "query_lengths",
                "token_ids",
                "page_tables",
                "sample_enabled",
                "prefill_row",
                "steering_scales",
            ],
        )
        allocate = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "allocate"
        )
        self.assertIn("zeros(capacity) - 1", ast.get_source_segment(
            PAGED_BATCH.read_text(), allocate
        ))
        self.assertIn("zeros((capacity, blocks)) - 1", ast.get_source_segment(
            PAGED_BATCH.read_text(), allocate
        ))
        self.assertEqual(
            set(annotations)
            - set(_helper.BATCH_INPUT_ZERO_ROLES)
            - set(_helper.BATCH_INPUT_REQUIRED_SENTINEL_ROLES)
            - set(_helper.BATCH_INPUT_OPTIONAL_EXCLUDED_ROLES),
            set(),
        )

    def test_bootstrap_wires_upload_and_counters_into_disposable(self):
        source = BOOTSTRAP.read_text()
        self.assertIn(
            "from .input_zero import input_zero_initialized_tensors", source
        )
        self.assertIn("inputs.buffers()", source)
        self.assertIn("frame_index=frame", source)
        self.assertIn("submission_sequence=sequence", source)
        tree = ast.parse(source, filename=str(BOOTSTRAP))
        prepare_rank = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare_rank"
        )
        extend_calls = [
            node
            for node in ast.walk(prepare_rank)
            if isinstance(node, ast.Call)
            and ast.unparse(node.func) == "disposable.extend"
        ]
        self.assertEqual(len(extend_calls), 1)
        call = extend_calls[0].args[0]
        self.assertIsInstance(call, ast.Call)
        self.assertEqual(
            ast.unparse(call.func), "input_zero_initialized_tensors"
        )
        self.assertEqual(
            [ast.unparse(arg) for arg in call.args],
            ["inputs", "frame", "sequence"],
        )
        returns = [
            node
            for node in ast.walk(prepare_rank)
            if isinstance(node, ast.Return)
        ]
        self.assertTrue(returns)
        self.assertLess(extend_calls[0].lineno, returns[-1].lineno)


if __name__ == "__main__":
    unittest.main()

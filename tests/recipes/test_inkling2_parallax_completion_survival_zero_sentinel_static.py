# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks for Inkling2 Parallax completion survival sentinel exclusion."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "inkling2_parallax" / "completion_zero.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "inkling2_parallax" / "bootstrap.py"


def _load_module():
    name = "inkling2_parallax_completion_zero_test"
    spec = importlib.util.spec_from_file_location(name, MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


completion_zero = _load_module()


class _Storage:
    def __init__(self, ptr: int, nbytes: int):
        self._ptr = ptr
        self._nbytes = nbytes

    def data_ptr(self) -> int:
        return self._ptr

    def nbytes(self) -> int:
        return self._nbytes


class _Tensor:
    def __init__(self, ptr: int, nbytes: int):
        self._storage = _Storage(ptr, nbytes)

    def untyped_storage(self):
        return self._storage


class _FakeCompletion:
    def __init__(
        self,
        *,
        records=None,
        survival=None,
        requested=None,
        token_ids=None,
        token_id_counts=None,
        logprobs=None,
        private=(),
        omit_survival: bool = False,
    ):
        self.records = records if records is not None else _Tensor(0x1000, 512)
        self.logprobs = logprobs if logprobs is not None else _Tensor(0x2000, 1024)
        self.requested = requested if requested is not None else _Tensor(0x3000, 32)
        self.token_ids = token_ids if token_ids is not None else _Tensor(0x4000, 64)
        self.token_id_counts = token_id_counts if token_id_counts is not None else _Tensor(0x5000, 32)
        self.speculative_survival = survival
        self._private = list(private)
        self._omit_survival = omit_survival

    def buffers(self):
        result = {
            "completion_records": self.records,
            "completion_logprobs": self.logprobs,
            "logprob_requested": self.requested,
            "logprob_token_ids": self.token_ids,
            "logprob_token_id_counts": self.token_id_counts,
        }
        if self.speculative_survival is not None and not self._omit_survival:
            result["completion_speculative_survival"] = self.speculative_survival
        return result


class CompletionSurvivalSentinelTests(unittest.TestCase):
    def test_survival_sentinel_is_excluded_from_zero_buffers(self):
        survival = _Tensor(0x6000, 896)
        completion = _FakeCompletion(survival=survival)
        selected = completion_zero.completion_zero_buffers(completion)
        self.assertEqual(len(selected), 1)
        self.assertEqual(
            tuple(selected[0]),
            completion_zero.COMPLETION_ZERO_FIELDS,
        )
        self.assertNotIn("completion_speculative_survival", selected[0])
        self.assertIs(completion.speculative_survival, survival)

    def test_private_children_are_walked_and_only_zero_fields_selected(self):
        extent = 1792
        root_survival = _Tensor(0x7000, extent)
        child_survival = _Tensor(0x7100, extent)
        shared_requested = _Tensor(0x7200, 32)
        child = _FakeCompletion(
            records=_Tensor(0x7300, 512),
            logprobs=_Tensor(0x7400, 1024),
            requested=shared_requested,
            token_ids=_Tensor(0x7500, 64),
            token_id_counts=_Tensor(0x7600, 32),
            survival=child_survival,
        )
        root = _FakeCompletion(
            requested=shared_requested,
            survival=root_survival,
            private=(child,),
        )
        selected = completion_zero.completion_zero_buffers(root)
        self.assertEqual(len(selected), 2)
        for mapping in selected:
            self.assertEqual(tuple(mapping), completion_zero.COMPLETION_ZERO_FIELDS)
            self.assertNotIn("completion_speculative_survival", mapping)
        self.assertIs(selected[0]["logprob_requested"], shared_requested)
        self.assertIs(selected[1]["logprob_requested"], shared_requested)

    def test_width_one_without_survival_keeps_all_zero_fields(self):
        completion = _FakeCompletion(survival=None)
        selected = completion_zero.completion_zero_buffers(completion)
        expected = {
            name: completion.buffers()[name]
            for name in completion_zero.COMPLETION_ZERO_FIELDS
        }
        self.assertEqual(selected, (expected,))

    def test_empty_fake_completion_yields_no_ranges(self):
        completion = _FakeCompletion(survival=None)
        completion.buffers = dict
        self.assertEqual(completion_zero.completion_zero_buffers(completion), ())
        self.assertEqual(
            completion_zero.completion_zero_ranges(completion, storage_ranges=lambda values: ()),
            (),
        )

    def test_storage_ranges_receives_only_zero_mappings(self):
        seen = []
        completion = _FakeCompletion(survival=_Tensor(0x8000, 896))

        def fake_storage_ranges(values):
            seen.append(values)
            return ((0x1000, 512), (0x2000, 1024))

        ranges = completion_zero.completion_zero_ranges(completion, storage_ranges=fake_storage_ranges)
        self.assertEqual(ranges, ((0x1000, 512), (0x2000, 1024)))
        self.assertEqual(len(seen), 1)
        self.assertEqual(len(seen[0]), 1)
        self.assertNotIn("completion_speculative_survival", seen[0][0])

    def test_missing_or_mismatched_survival_declaration_fails_closed(self):
        survival = _Tensor(0x6400, 896)
        with self.assertRaisesRegex(ValueError, "missing from completion buffers"):
            completion_zero.completion_zero_buffers(
                _FakeCompletion(survival=survival, omit_survival=True)
            )
        bad = _FakeCompletion(survival=survival)
        bad.buffers = lambda: {
            "completion_records": bad.records,
            "completion_logprobs": bad.logprobs,
            "logprob_requested": bad.requested,
            "logprob_token_ids": bad.token_ids,
            "logprob_token_id_counts": bad.token_id_counts,
            "completion_speculative_survival": survival,
        }
        bad.speculative_survival = _Tensor(0x6500, 896)
        with self.assertRaisesRegex(ValueError, "does not match"):
            completion_zero.completion_zero_buffers(bad)
        bad.speculative_survival = None
        with self.assertRaisesRegex(ValueError, "while speculative_survival is None"):
            completion_zero.completion_zero_buffers(bad)

    def test_alias_between_sentinel_and_zero_buffer_fails_closed(self):
        shared = _Tensor(0x6600, 512)
        completion = _FakeCompletion(records=shared, survival=shared)
        with self.assertRaisesRegex(ValueError, "aliases zero-initialized buffer storage"):
            completion_zero.completion_zero_buffers(completion)

    def test_root_sentinel_alias_with_child_zero_buffer_fails_closed(self):
        shared = _Tensor(0x6800, 512)
        child = _FakeCompletion(records=shared, survival=_Tensor(0x6900, 896))
        root = _FakeCompletion(survival=shared, private=(child,))
        with self.assertRaisesRegex(ValueError, "aliases zero-initialized buffer storage"):
            completion_zero.completion_zero_buffers(root)

    def test_malformed_buffer_mappings_fail_closed(self):
        completion = _FakeCompletion(survival=_Tensor(0x6700, 896))
        completion.buffers = lambda: {"completion_records": completion.records}
        with self.assertRaisesRegex(ValueError, "missing required fields"):
            completion_zero.completion_zero_buffers(completion)
        completion.buffers = lambda: {
            **{
                "completion_records": completion.records,
                "completion_logprobs": completion.logprobs,
                "logprob_requested": completion.requested,
                "logprob_token_ids": completion.token_ids,
                "logprob_token_id_counts": completion.token_id_counts,
            },
            "unexpected": completion.logprobs,
        }
        with self.assertRaisesRegex(ValueError, "unexpected fields"):
            completion_zero.completion_zero_buffers(completion)
        completion.buffers = lambda: ["not", "a", "mapping"]
        with self.assertRaisesRegex(TypeError, "must return a mapping"):
            completion_zero.completion_zero_buffers(completion)
        completion.buffers = None
        with self.assertRaisesRegex(TypeError, "callable buffers"):
            completion_zero.completion_zero_buffers(completion)
        completion = _FakeCompletion(survival=_Tensor(0x6700, 896))
        completion._private = object()
        with self.assertRaisesRegex(TypeError, "must be a list or tuple"):
            completion_zero.completion_zero_buffers(completion)

    def test_bootstrap_uses_completion_zero_ranges_once(self):
        source = BOOTSTRAP_PATH.read_text(encoding="utf-8")
        self.assertIn("from .completion_zero import completion_zero_ranges", source)
        self.assertNotIn("completion.zero_ranges()", source)
        tree = ast.parse(source)
        imports = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.level == 1
            and node.module == "completion_zero"
        ]
        self.assertEqual(len(imports), 1)
        self.assertEqual([alias.name for alias in imports[0].names], ["completion_zero_ranges"])
        functions = {
            node.name: node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        function = functions["prepare_single_gpu"]
        keywords = [
            node for node in ast.walk(function)
            if isinstance(node, ast.keyword) and node.arg == "export_zero_ranges"
        ]
        self.assertEqual(len(keywords), 1)
        exported = ast.unparse(keywords[0].value)
        self.assertIn("completion_zero_ranges(completion)", exported)
        self.assertNotIn("completion.zero_ranges()", exported)
        # Default max_active=16 -> slots=16; drafting widths (1,2,4,8) -> width=8.
        self.assertEqual(2 * 16 * (8 - 1) * 4, 896)
        self.assertEqual(2 * 1 * (8 - 1) * 4, 56)


if __name__ == "__main__":
    unittest.main()

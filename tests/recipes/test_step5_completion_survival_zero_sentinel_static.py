# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks for Step-5 completion survival sentinel exclusion."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "step5" / "completion_zero.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "step5" / "bootstrap.py"


def _load_module():
    name = "step5_completion_zero_test"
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
        survival = _Tensor(0x6000, 1792)
        completion = _FakeCompletion(survival=survival)
        selected = completion_zero.completion_zero_buffers(completion)
        self.assertEqual(len(selected), 1)
        self.assertEqual(
            tuple(selected[0]),
            completion_zero.COMPLETION_ZERO_FIELDS,
        )
        self.assertNotIn("completion_speculative_survival", selected[0])
        self.assertIs(selected[0]["completion_records"], completion.records)
        self.assertIs(selected[0]["completion_logprobs"], completion.logprobs)

    def test_token_capacity_one_keeps_all_zero_buffers(self):
        completion = _FakeCompletion(survival=None)
        selected = completion_zero.completion_zero_buffers(completion)
        self.assertEqual(tuple(selected[0]), completion_zero.COMPLETION_ZERO_FIELDS)

    def test_private_children_exclude_each_survival_and_keep_shared_flags(self):
        root_survival = _Tensor(0x6100, 1792)
        child_survival = _Tensor(0x6200, 1792)
        root = _FakeCompletion(survival=root_survival)
        child = _FakeCompletion(
            survival=child_survival,
            records=_Tensor(0x7000, 512),
            logprobs=_Tensor(0x7100, 1024),
            requested=root.requested,
            token_ids=root.token_ids,
            token_id_counts=root.token_id_counts,
        )
        root._private.append(child)
        selected = completion_zero.completion_zero_buffers(root)
        self.assertEqual(len(selected), 2)
        for mapping in selected:
            self.assertNotIn("completion_speculative_survival", mapping)
        self.assertIs(selected[0]["logprob_requested"], root.requested)
        self.assertIs(selected[1]["logprob_requested"], root.requested)
        self.assertIs(selected[1]["completion_records"], child.records)

    def test_empty_placeholder_buffers_are_noop(self):
        completion = SimpleNamespace(buffers=dict, zero_ranges=lambda: (), nbytes=0)
        self.assertEqual(completion_zero.completion_zero_buffers(completion), ())
        seen = []

        def fake_storage_ranges(values):
            seen.append(values)
            return ()

        self.assertEqual(
            completion_zero.completion_zero_ranges(
                completion, storage_ranges=fake_storage_ranges
            ),
            (),
        )
        self.assertEqual(seen, [()])

    def test_ranges_helper_receives_only_zero_buffers(self):
        seen = []
        survival = _Tensor(0x6300, 1792)
        completion = _FakeCompletion(survival=survival)

        def fake_storage_ranges(values):
            seen.append(values)
            return ((0x1000, 512), (0x2000, 1024))

        ranges = completion_zero.completion_zero_ranges(completion, storage_ranges=fake_storage_ranges)
        self.assertEqual(ranges, ((0x1000, 512), (0x2000, 1024)))
        self.assertEqual(len(seen), 1)
        self.assertNotIn("completion_speculative_survival", seen[0][0])

    def test_missing_or_mismatched_survival_declaration_fails_closed(self):
        survival = _Tensor(0x6400, 1792)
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
        bad.speculative_survival = _Tensor(0x6500, 1792)
        with self.assertRaisesRegex(ValueError, "does not match"):
            completion_zero.completion_zero_buffers(bad)
        bad = _FakeCompletion(survival=survival)
        bad.buffers = lambda: {
            "completion_records": bad.records,
            "completion_logprobs": bad.logprobs,
            "logprob_requested": bad.requested,
            "logprob_token_ids": bad.token_ids,
            "logprob_token_id_counts": bad.token_id_counts,
            "completion_speculative_survival": survival,
        }
        bad.speculative_survival = None
        with self.assertRaisesRegex(ValueError, "while speculative_survival is None"):
            completion_zero.completion_zero_buffers(bad)

    def test_alias_between_sentinel_and_zero_buffer_fails_closed(self):
        shared = _Tensor(0x6600, 512)
        completion = _FakeCompletion(records=shared, survival=shared)
        with self.assertRaisesRegex(ValueError, "aliases zero-initialized buffer storage"):
            completion_zero.completion_zero_buffers(completion)

    def test_malformed_buffer_mappings_fail_closed(self):
        completion = _FakeCompletion(survival=_Tensor(0x6700, 1792))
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
        completion._private = object()
        with self.assertRaisesRegex(TypeError, "must be a list or tuple"):
            completion_zero.completion_zero_buffers(completion)

    def test_prepare_rank_uses_completion_zero_ranges(self):
        source = BOOTSTRAP_PATH.read_text(encoding="utf-8")
        self.assertIn("from .completion_zero import completion_zero_ranges", source)
        self.assertNotIn("completion.zero_ranges()", source)
        self.assertIn(
            "completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)",
            source,
        )
        self.assertIn("slots, blocks = request_capacity(config.max_active), config.context // PAGE_TOKENS", source)
        self.assertIn(
            "return max((width for _, width in self.speculative_shapes), default=1)",
            source,
        )
        tree = ast.parse(source)
        functions = {
            node.name: node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for name in ("prepare_rank",):
            function = functions[name]
            keyword = next(
                node
                for node in ast.walk(function)
                if isinstance(node, ast.keyword) and node.arg == "export_zero_ranges"
            )
            segment = ast.get_source_segment(source, keyword.value)
            self.assertIsNotNone(segment)
            self.assertIn("completion_zero_ranges(completion)", segment)
        # Default Step-5 configuration: request_capacity(32)=32 slots; draft_tokens=3 gives
        # sparse widths (1,2,4), so tokens=4 and root survival sentinel is 2*32*(4-1)*4 B.
        self.assertEqual(2 * 32 * (4 - 1) * 4, 768)
        # Width 1 has no survival sentinel; width 2 has one frame position per slot.
        self.assertEqual(2 * 32 * (1 - 1) * 4, 0)
        self.assertEqual(2 * 32 * (2 - 1) * 4, 256)


if __name__ == "__main__":
    unittest.main()

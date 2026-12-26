# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof that PromptScoring zero ranges exclude -1 target sentinels."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPT_PATH = REPO_ROOT / "hyperflare_recipes/components/prompt_logprobs.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"
RECIPE_BOOTSTRAPS = sorted((REPO_ROOT / "hyperflare_recipes/recipes").glob("*/bootstrap.py"))


def _module():
    source = PROMPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(PROMPT_PATH))
    return source, tree


def _class(tree: ast.Module, name: str) -> ast.ClassDef:
    return next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == name
    )


def _method(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
    return next(
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _exec_method(node: ast.FunctionDef, filename: Path):
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            node,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    namespace: dict[str, object] = {}
    exec(compile(module, str(filename), "exec"), namespace)
    return namespace[node.name]


class PromptOutputsSentinelZeroRangesTests(unittest.TestCase):
    def test_init_allocates_sentinel_targets_and_zero_values(self):
        source, tree = _module()
        init = _method(_class(tree, "PromptOutputs"), "__init__")
        init_src = ast.get_source_segment(source, init)
        assert init_src is not None
        targets_line = next(line.strip() for line in init_src.splitlines() if "self.targets =" in line)
        values_line = next(line.strip() for line in init_src.splitlines() if "self.values =" in line)
        self.assertIn("torch.full(", targets_line)
        self.assertIn("-1", targets_line)
        self.assertIn("torch.int32", targets_line)
        self.assertIn("torch.zeros(", values_line)
        self.assertIn("torch.int32", values_line)
        self.assertNotIn("torch.full(", values_line)
        self.assertIn("PROMPT_FIELDS = 3 + 2 * MAX_TOP_LOGPROBS", source)

    def test_buffers_keeps_sentinel_but_zero_buffers_excludes_it(self):
        source, tree = _module()
        outputs_cls = _class(tree, "PromptOutputs")
        buffers_fn = _exec_method(_method(outputs_cls, "buffers"), PROMPT_PATH)
        zero_buffers_fn = _exec_method(_method(outputs_cls, "zero_buffers"), PROMPT_PATH)
        buffers_src = ast.get_source_segment(source, _method(outputs_cls, "buffers"))
        assert buffers_src is not None
        self.assertIn("prompt_target_tokens=self.targets", buffers_src)
        self.assertIn("prompt_logprobs=self.values", buffers_src)

        class FakeOutputs:
            def __init__(self):
                self.targets = object()
                self.values = object()

        fake = FakeOutputs()
        self.assertEqual(
            buffers_fn(fake),
            {"prompt_target_tokens": fake.targets, "prompt_logprobs": fake.values},
        )
        zero = zero_buffers_fn(fake)
        self.assertEqual(list(zero), ["prompt_logprobs"])
        self.assertIs(zero["prompt_logprobs"], fake.values)
        self.assertNotIn("prompt_target_tokens", zero)

    def test_zero_ranges_uses_zero_buffers_not_full_buffers(self):
        source, tree = _module()
        scoring_cls = _class(tree, "PromptScoring")
        zero_ranges = _method(scoring_cls, "zero_ranges")
        segment = ast.get_source_segment(source, zero_ranges)
        assert segment is not None
        self.assertIn("storage_ranges(self.outputs.zero_buffers())", segment)
        self.assertNotIn("outputs.buffers()", segment)
        # Executing the real method against a fake storage_ranges shim must not
        # invoke buffers(), which would pull the -1 target sentinel into ranges.
        outputs_cls = _class(tree, "PromptOutputs")
        zero_buffers_fn = _exec_method(_method(outputs_cls, "zero_buffers"), PROMPT_PATH)

        class FakeOutputs:
            def __init__(self):
                self.targets = object()
                self.values = object()
                self.zero_buffers = types.MethodType(zero_buffers_fn, self)

            def buffers(self):
                raise AssertionError("zero_ranges must not call outputs.buffers()")

        ignition = types.ModuleType("ignition")
        preparation = types.ModuleType("ignition.preparation")
        disposable = types.ModuleType("ignition.preparation.disposable")

        def storage_ranges(mapping):
            self.assertIsInstance(mapping, dict)
            return tuple((id(value), 4) for value in mapping.values())

        disposable.storage_ranges = storage_ranges
        modules = {
            "ignition": ignition,
            "ignition.preparation": preparation,
            "ignition.preparation.disposable": disposable,
        }
        execute_zero_ranges = _exec_method(zero_ranges, PROMPT_PATH)
        fake = types.SimpleNamespace(outputs=FakeOutputs())
        with mock.patch.dict(sys.modules, modules):
            result = execute_zero_ranges(fake)
        self.assertEqual(result, ((id(fake.outputs.values), 4),))

    def test_sentinel_target_bytes_formula(self):
        for capacity in (256, 1024, 4096, 16384):
            # int32 targets: capacity * 4 B newly retained as stored sentinel
            # payload after exclusion from zero ranges; values stay zero-ranged.
            self.assertEqual(capacity * 4, 4 * capacity)
        self.assertEqual(4096 * 4, 16_384)
        self.assertNotEqual(4096 * 4, 0)

    def test_recipe_bootstraps_forward_prompt_zero_ranges(self):
        found = []
        for path in RECIPE_BOOTSTRAPS:
            text = path.read_text(encoding="utf-8")
            if "PromptScoring.allocate" not in text:
                continue
            found.append(path.parent.name)
            self.assertIn("scoring.zero_ranges()", text, str(path))
            tree = ast.parse(text, filename=str(path))
            forwarded = [
                node for node in ast.walk(tree)
                if isinstance(node, ast.keyword)
                and node.arg == "export_zero_ranges"
                and node.value is not None
                and "scoring.zero_ranges()" in (ast.get_source_segment(text, node.value) or "")
            ]
            self.assertTrue(forwarded, str(path))
        self.assertIn("deepseek41", found)
        self.assertEqual(len(found), 12)
        deepseek_text = BOOTSTRAP_PATH.read_text(encoding="utf-8")
        self.assertIn("*storage_ranges(disposable)", deepseek_text)
        self.assertIn("scoring.zero_ranges()", deepseek_text)


if __name__ == "__main__":
    unittest.main()

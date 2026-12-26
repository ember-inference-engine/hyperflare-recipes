# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof that the shared split -1 sentinel stays out of export zero ranges."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"


def _tree():
    return ast.parse(BOOTSTRAP_PATH.read_text(), filename=str(BOOTSTRAP_PATH))


def _class(tree, name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"missing class {name}")


def _method(cls, name):
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"missing method {name}")


def _function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


class SharedSplitDisposableResourcesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = BOOTSTRAP_PATH.read_text()
        cls.tree = _tree()
        cls.split_cls = _class(cls.tree, "_SharedSplitBuffers")

    def test_disposable_resources_is_executable_identity_filter(self):
        prop = _method(self.split_cls, "disposable_resources")
        self.assertIsInstance(prop, ast.FunctionDef)
        self.assertIn("property", [ast.unparse(d) for d in prop.decorator_list])
        segment = ast.get_source_segment(self.source, prop)
        self.assertIsNotNone(segment)
        namespace = {}
        exec(
            "class _Holder:\n    @property\n"
            + "\n".join("    " + line for line in segment.splitlines()),
            namespace,
        )
        holder = namespace["_Holder"]
        zeros = object()
        sentinel = object()
        lengths = object()
        fake = type("Fake", (), {})()
        fake.device_resources = [zeros, sentinel, lengths]
        fake.sa_extension_drafts = sentinel
        result = holder.disposable_resources.fget(fake)
        self.assertEqual(result, [zeros, lengths])
        self.assertIsNot(result[0], sentinel)
        self.assertNotIn(sentinel, result)

        fake.sa_extension_drafts = None
        self.assertEqual(holder.disposable_resources.fget(fake), [zeros, sentinel, lengths])

    def test_sentinel_is_still_a_device_resource_and_buffer(self):
        method = _method(self.split_cls, "device_resources")
        source = ast.get_source_segment(self.source, method)
        self.assertIn("resources.append(self.sa_extension_drafts)", source)
        allocate = _function(self.tree, "_allocate_shared_split_buffers")
        allocate_source = ast.get_source_segment(self.source, allocate)
        self.assertIn("state.sa_extension_drafts = torch.full(", allocate_source)
        self.assertIn("-1, dtype=torch.int32", allocate_source)
        self.assertIn("sa_extension_drafts=state.sa_extension_drafts", allocate_source)

    def test_zero_initialized_split_fields_remain_in_disposable_path(self):
        allocate = _function(self.tree, "_allocate_shared_split_buffers")
        source = ast.get_source_segment(self.source, allocate)
        for snippet in (
            "state.grammar_mask = torch.zeros(",
            "state.sa_extension_lengths = torch.zeros(",
            "buffers.update(",
            "packed_grammar_mask=state.grammar_mask",
            "sa_extension_lengths=state.sa_extension_lengths",
        ):
            self.assertIn(snippet, source)
        self.assertIn("torch.full(", source)
        # Every non-sentinel field still flows through device_resources -> disposable_resources.
        prop_source = ast.get_source_segment(self.source, _method(self.split_cls, "disposable_resources"))
        self.assertIn("self.device_resources", prop_source)
        self.assertIn("resource is not self.sa_extension_drafts", prop_source)

    def test_prepare_rank_uses_filtered_disposable_but_full_resources(self):
        prepare = _function(self.tree, "prepare_rank")
        source = ast.get_source_segment(self.source, prepare)
        self.assertIn("split_device_resources = split_buffers.device_resources", source)
        self.assertIn("split_disposable_resources = split_buffers.disposable_resources", source)
        self.assertIn(
            "disposable = [main_engram_zero_buffers(tables.buffers(), tables.inputs), *split_disposable_resources]",
            source,
        )
        self.assertIn("*storage_ranges(disposable)", source)
        self.assertIn("*split_device_resources, *split_buffers.host_resources", source)
        # Confirm disposable is built from the filtered property, not the sentinel-bearing full list.
        self.assertNotIn("disposable = [tables.buffers(), *split_device_resources]", source)
        # The sentinel's resource ownership is preserved in PreparedModel.resources.
        resources = None
        for node in ast.walk(prepare):
            if isinstance(node, ast.keyword) and node.arg == "resources":
                resources = node.value
        self.assertIsNotNone(resources)
        starred = [n for n in ast.walk(resources) if isinstance(n, ast.Starred)]
        names = {n.value.id for n in starred if isinstance(n.value, ast.Name)}
        self.assertIn("split_device_resources", names)


if __name__ == "__main__":
    unittest.main()

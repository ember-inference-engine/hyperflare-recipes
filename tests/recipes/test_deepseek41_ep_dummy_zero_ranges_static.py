# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Static checks for zero-initialized per-runtime EP placeholder export ranges."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

from hyperflare_recipes.components.ep_zero_roles import (
    EP_ZERO_PLACEHOLDER_ROLES,
    ep_zero_placeholder_tensors,
)

ROOT = Path(__file__).resolve().parents[2]
COLLECTIVES = ROOT / "hyperflare_recipes/components/collectives.py"
BOOTSTRAP = ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(), filename=str(path))


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


def _method(tree: ast.Module, class_name: str, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for child in node.body:
                if isinstance(child, ast.FunctionDef) and child.name == name:
                    return child
    raise AssertionError(f"missing method {class_name}.{name}")


class EpDummyZeroRangesStatic(unittest.TestCase):
    def test_placeholder_roles_and_exact_baseline_bytes(self):
        self.assertEqual(
            EP_ZERO_PLACEHOLDER_ROLES,
            ("dummy_scale", "dummy_valid_tokens", "channel_token"),
        )
        # Fake tensors carrying only the attributes the export helper reads:
        # 1 uint8 + 1 int32 + 1 uint8 = 6 bytes per runtime state.
        scale = SimpleNamespace(nbytes=1, name="dummy_scale")
        valid = SimpleNamespace(nbytes=4, name="dummy_valid_tokens")
        token = SimpleNamespace(nbytes=1, name="channel_token")
        live = SimpleNamespace(nbytes=4, name="live_counts")
        state = SimpleNamespace(
            dummy_scale=scale,
            dummy_valid_tokens=valid,
            channel_token=token,
            live_counts={128: live},
        )
        self.assertEqual(
            ep_zero_placeholder_tensors(state),
            (scale, valid, token),
        )
        self.assertEqual(sum(t.nbytes for t in ep_zero_placeholder_tensors(state)), 6)
        empty = SimpleNamespace(dummy_scale=None, dummy_valid_tokens=None, channel_token=None)
        self.assertEqual(ep_zero_placeholder_tensors(empty), ())

    def test_collectives_state_initializes_only_expected_zero_placeholders(self):
        tree = _parse(COLLECTIVES)
        init = _method(tree, "PreparedEpAllToAll", "__init__")
        zeros_roles: list[str] = []
        for node in ast.walk(init):
            if not isinstance(node, ast.Assign):
                continue
            call = node.value
            if not (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "persistent_zeros"
            ):
                continue
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Attribute)
                    and target.value.attr == "_state"
                ):
                    zeros_roles.append(target.attr)
        self.assertEqual(
            sorted(zeros_roles),
            sorted(EP_ZERO_PLACEHOLDER_ROLES),
        )
        # Every exported placeholder is created as a one-element zero tensor.
        for node in ast.walk(init):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "persistent_zeros"
            ):
                shape = node.args[0]
                self.assertIsInstance(shape, ast.Tuple)
                self.assertEqual(len(shape.elts), 1)
                self.assertEqual(
                    getattr(shape.elts[0], "value", None),
                    1,
                )

    def test_collectives_helper_is_filtered_by_finalized_runtimes(self):
        tree = _parse(COLLECTIVES)
        helper = _function(tree, "ep_runtime_zero_tensors")
        names = {node.id for node in ast.walk(helper) if isinstance(node, ast.Name)}
        self.assertIn("_EP_RUNTIME_STATE", names)
        self.assertIn("_EP_SESSION_RUNTIME_STATE", names)
        self.assertIn("ep_zero_placeholder_tensors", names)
        attrs = {node.attr for node in ast.walk(helper) if isinstance(node, ast.Attribute)}
        self.assertIn("items", attrs)
        text = ast.unparse(helper)
        self.assertIn("accepted_ids", text)
        self.assertIn("id(runtime) in accepted_ids", text)
        self.assertIn("seen_tensors", text)

    def test_prepare_rank_exports_helper_ranges(self):
        tree = _parse(BOOTSTRAP)
        # Imported from components.collectives alongside the existing EP helpers.
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module == "hyperflare_recipes.components.collectives"
            for alias in node.names
        }
        self.assertIn("ep_runtime_zero_tensors", imported)
        prepare = _function(tree, "prepare_rank")
        calls = [
            node
            for node in ast.walk(prepare)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "storage_ranges"
        ]
        matched = False
        for call in calls:
            source = ast.unparse(call)
            if "ep_runtime_zero_tensors(ep_runtimes)" in source:
                matched = True
        self.assertTrue(matched)
        # The helper is scoped to the model's finalized EP runtime tuple.
        text = ast.unparse(_function(tree, "_finalize_ep_runtimes"))
        self.assertIn("ep_runtimes = tuple", text)
        self.assertIn("ep_zero_ranges", text)


if __name__ == "__main__":
    unittest.main()

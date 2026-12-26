# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs for the SM103 MegaMoe workspace export zero range."""

import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
MEGAMOE = REPO_ROOT / "hyperflare_recipes" / "components" / "megamoe.py"
MEGAMOE_TIERS = REPO_ROOT / "hyperflare_recipes" / "components" / "megamoe_tiers.py"
REFERENCE_MODEL = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "reference_model.py"
BOOTSTRAP = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "bootstrap.py"


def _class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name!r} not found")


def _method(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"method {name!r} not found")


def _executable_method(method: ast.FunctionDef, filename: Path):
    module = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {}
    exec(compile(module, str(filename), "exec"), namespace)
    return namespace[method.name]


class _FakeMemory:
    def __init__(self, nbytes: int, address: int) -> None:
        self.nbytes = nbytes
        self.address = address


class TestMegaMoeWorkspaceZeroRanges(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = MEGAMOE.read_text()
        cls.tree = ast.parse(cls.source)
        cls.workspace = _class(cls.tree, "MegaMoeWorkspace")
        cls.zero_ranges = _method(cls.workspace, "zero_ranges")
        cls.initializer = _method(cls.workspace, "__init__")

    def test_zero_ranges_executes_and_passes_only_the_buffer_backing(self):
        method = _executable_method(self.zero_ranges, MEGAMOE)
        buffer = _FakeMemory(4_096, 0x1000)
        views = (SimpleNamespace(backing=buffer),)
        workspace = SimpleNamespace(buffer=buffer, views=views, geometry=object(), kernel_cache=Path("cache"))
        calls = []

        def storage_ranges(value):
            calls.append(value)
            return ((buffer.address, buffer.nbytes),)

        ignition = ModuleType("ignition")
        preparation = ModuleType("ignition.preparation")
        disposable = ModuleType("ignition.preparation.disposable")
        disposable.storage_ranges = storage_ranges
        ignition.preparation = preparation
        preparation.disposable = disposable
        with mock.patch.dict(sys.modules, {
            "ignition": ignition,
            "ignition.preparation": preparation,
            "ignition.preparation.disposable": disposable,
        }):
            result = method(workspace)

        self.assertEqual(result, ((0x1000, 4_096),))
        self.assertEqual(calls, [(buffer,)])
        self.assertEqual(workspace.buffer, buffer)
        self.assertEqual(workspace.views, views)

    def test_zero_ranges_imports_storage_ranges_lazily_and_names_only_buffer(self):
        imports = [
            node for node in self.zero_ranges.body
            if isinstance(node, ast.ImportFrom)
            and node.module == "ignition.preparation.disposable"
        ]
        self.assertEqual(len(imports), 1)
        self.assertEqual([(alias.name, alias.asname) for alias in imports[0].names],
                         [("storage_ranges", None)])

        returns = [node for node in ast.walk(self.zero_ranges) if isinstance(node, ast.Return)]
        self.assertEqual(len(returns), 1)
        expression = returns[0].value
        self.assertIsInstance(expression, ast.Call)
        self.assertEqual(ast.unparse(expression.func), "storage_ranges")
        self.assertEqual(len(expression.args), 1)
        self.assertIsInstance(expression.args[0], ast.Tuple)
        self.assertEqual(len(expression.args[0].elts), 1)
        self.assertEqual(ast.unparse(expression.args[0].elts[0]), "self.buffer")

        self.assertFalse(
            any(isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign))
                for node in ast.walk(self.zero_ranges))
        )

    def test_workspace_initializer_allocates_zero_buffer_and_views_only(self):
        buffer_assignments = [
            node for node in ast.walk(self.initializer)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and ast.unparse(node.targets[0]) == "self.buffer"
        ]
        self.assertEqual(len(buffer_assignments), 1)
        value = buffer_assignments[0].value
        self.assertIsInstance(value, ast.Call)
        self.assertEqual(ast.unparse(value.func), "persistent_zeros")
        self.assertEqual(ast.unparse(value.args[0]), "(nbytes,)")
        keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in value.keywords}
        self.assertEqual(keywords, {"dtype": "torch.int8", "device": "device"})
        self.assertIn("self.slice_inputs(self.buffer)", ast.unparse(self.initializer))

        calls = [
            ast.unparse(node.func)
            for node in ast.walk(self.initializer)
            if isinstance(node, ast.Call)
        ]
        for forbidden in ("torch.full", "torch.ones", "torch.zeros", "torch.empty", "persistent_empty", "persistent_copy"):
            self.assertNotIn(forbidden, calls)

    def test_reference_loader_retains_unique_workspaces_and_reports_buffer_bytes(self):
        layer_weights = _class(ast.parse(MEGAMOE_TIERS.read_text()), "MegaMoeLayerWeights")
        field_names = [
            node.target.id for node in layer_weights.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        ]
        self.assertIn("workspace", field_names)
        self.assertIn("workspace: object", ast.unparse(layer_weights))

        reference_tree = ast.parse(REFERENCE_MODEL.read_text())
        load = _method(_class(reference_tree, "ReferenceExpertPreparation"), "load")
        load_source = ast.unparse(load)
        self.assertIn("workspaces[geometry] = MegaMoeWorkspace(geometry", load_source)
        self.assertIn("ws = workspaces[geometry]", load_source)
        self.assertIn("MegaMoeLayerWeights(routed, shared, ws", load_source)

        bootstrap_source = BOOTSTRAP.read_text()
        self.assertIn(
            "workspace_bytes = sum(workspace.buffer.nbytes for workspace in {\n"
            "        id(w.workspace): w.workspace for w in experts.weights.values()}.values())",
            bootstrap_source,
        )
        self.assertIn('"megamoe_workspace_bytes": workspace_bytes', bootstrap_source)


if __name__ == "__main__":
    unittest.main()

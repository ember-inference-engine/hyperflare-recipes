# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs for the reference expert-staging decision zero range."""

import ast
import importlib.util
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER = REPO_ROOT / "hyperflare_recipes" / "components" / "megamoe_staging_zero.py"
STAGING = REPO_ROOT / "hyperflare_recipes" / "components" / "megamoe_staging.py"
BOOTSTRAP = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "bootstrap.py"
REFERENCE_MODEL = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "reference_model.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location(
        "megamoe_staging_zero_test_module", HELPER
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_helper = _load_helper()


class _Tensor:
    def __init__(self, ptr, nbytes):
        self._ptr = ptr
        self.nbytes = nbytes

    def data_ptr(self):
        return self._ptr


class _Stager:
    def __init__(self, decision, canonical=None):
        self.decision = decision
        self.canonical = canonical


def _find_class(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name!r} not found")


def _find_method(cls, name):
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"method {cls.name}.{name} not found")


def _assignment_value(node, attr):
    for child in ast.walk(node):
        if isinstance(child, ast.Assign):
            for target in child.targets:
                if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                        and target.value.id == "self" and target.attr == attr):
                    return child.value
    raise AssertionError(f"assignment to self.{attr} not found")


class ExpertStageDecisionZeroRangeTests(unittest.TestCase):
    def test_helper_exposes_only_decision_observation_range(self):
        self.assertEqual(_helper.EXPERT_STAGE_ZERO_ROLES, ("decision",))
        stagers = [
            _Stager(_Tensor(0x1000, 4), _Tensor(0x2000, 16)),
            _Stager(_Tensor(0x3000, 4)),
        ]
        self.assertEqual(
            _helper.expert_stage_zero_ranges(stagers),
            ((0x1000, 4), (0x3000, 4)),
        )
        self.assertEqual(
            _helper.expert_stage_zero_tensors(stagers),
            (stagers[0].decision, stagers[1].decision),
        )

    def test_helper_empty_and_missing_fail_closed(self):
        self.assertEqual(_helper.expert_stage_zero_tensors(()), ())
        self.assertEqual(_helper.expert_stage_zero_ranges(()), ())
        with self.assertRaisesRegex(ValueError, "decision"):
            _helper.expert_stage_zero_ranges((_Stager(None),))
        with self.assertRaisesRegex(ValueError, "decision"):
            _helper.expert_stage_zero_ranges((object(),))

    def test_component_allocates_zero_decision_and_method_returns_only_it(self):
        tree = ast.parse(STAGING.read_text())
        cls = _find_class(tree, "PreparedExpertStage")
        init = _find_method(cls, "__init__")
        decision = _assignment_value(init, "decision")
        self.assertIsInstance(decision, ast.Call)
        self.assertEqual(ast.unparse(decision.func), "persistent_zeros")
        self.assertEqual(ast.unparse(decision.args[0]), "(1,)")
        keywords = {kw.arg: ast.unparse(kw.value) for kw in decision.keywords}
        self.assertEqual(keywords, {"device": "mapping.device", "dtype": "torch.int32"})
        self.assertEqual(ast.unparse(_assignment_value(init, "canonical").func), "persistent_copy")

        method = _find_method(cls, "zero_ranges")
        self.assertIn("runtime-initialized", ast.get_docstring(method))
        self.assertIn("canonical", ast.get_docstring(method))
        self.assertEqual(
            ast.unparse(method.body[-1].value),
            "expert_stage_zero_ranges((self,))",
        )
        namespace = {"expert_stage_zero_ranges": _helper.expert_stage_zero_ranges}
        module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
        exec(compile(module, str(STAGING), "exec"), namespace)
        stager = _Stager(_Tensor(0xABCD0, 4), _Tensor(0xBEEF0, 16))
        self.assertEqual(namespace["zero_ranges"](stager), ((0xABCD0, 4),))

    def test_reference_assembly_exports_stager_decision_ranges(self):
        tree = ast.parse(BOOTSTRAP.read_text())
        imported = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "hyperflare_recipes.components.megamoe_staging_zero"
            and [alias.name for alias in node.names] == ["expert_stage_zero_ranges"]
            for node in tree.body
        )
        self.assertTrue(imported)
        function = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_assemble_reference_prepared_model"
        )
        prepared_model = next(
            node for node in ast.walk(function)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "PreparedModel"
        )
        keyword = next(kw for kw in prepared_model.keywords if kw.arg == "export_zero_ranges")
        exported = ast.unparse(keyword.value)
        self.assertIn("storage_ranges(disposable)", exported)
        self.assertIn("completion_zero_ranges(completion)", exported)
        self.assertIn("expert_stage_zero_ranges(model.expert_stagers.values())", exported)

        self.assertTrue(any(
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "model.bind_prefill_staging"
            and any(ast.unparse(arg) == "expert_stagers" for arg in node.args)
            for node in ast.walk(function)
        ))
        zeroed = any(
            isinstance(node, ast.For)
            and ast.unparse(node.iter) == "expert_stagers.values()"
            and any(
                isinstance(stmt, ast.Expr)
                and ast.unparse(stmt.value) == "stager.decision.zero_()"
                for stmt in node.body
            )
            for node in ast.walk(function)
        )
        self.assertTrue(zeroed)

    def test_reference_model_binds_stager_mapping(self):
        tree = ast.parse(REFERENCE_MODEL.read_text())
        cls = _find_class(tree, "ReferenceModel")
        method = _find_method(cls, "bind_prefill_staging")
        value = _assignment_value(method, "expert_stagers")
        self.assertEqual(ast.unparse(value), "dict(expert_stagers)")


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs for SM103 mega-attention zero-initialized workspace export ranges.

``MegaAttentionWorkspace`` owns four persistent-zero tensors shared across serialized
SM103 reference decode graph variants. ``_assemble_reference_prepared_model`` retains the
workspace in ``sm103_decode_resources`` but previously declared only
``storage_ranges(disposable)`` + ``completion.zero_ranges()`` in ``export_zero_ranges``,
so the workspace zeros were serialized instead of being omitted and zeroed at load.
"""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
MEGA_ATTENTION = REPO_ROOT / "hyperflare_recipes" / "components" / "mega_attention.py"
BOOTSTRAP = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "bootstrap.py"
REFERENCE_MODEL = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "reference_model.py"


def _find_class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name!r} not found")


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"function {name!r} not found")


def _method(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"method {name!r} not found")


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    raise AssertionError(f"unsupported call target {ast.dump(func)}")


def _compile_methods(cls: ast.ClassDef, names: tuple[str, ...]):
    body = [_method(cls, name) for name in names]
    module = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"torch": SimpleNamespace(Tensor=object)}
    exec(compile(module, str(MEGA_ATTENTION), "exec"), namespace)
    return namespace


class _FakeTensor:
    def __init__(self, data_ptr: int, nbytes: int):
        self._data_ptr = data_ptr
        self.nbytes = nbytes

    def data_ptr(self) -> int:
        return self._data_ptr


class MegaAttentionZeroRangesStaticTest(unittest.TestCase):
    def test_workspace_tensors_are_four_persistent_zero_allocations(self):
        source = MEGA_ATTENTION.read_text()
        tree = ast.parse(source)
        init = _method(_find_class(tree, "MegaAttentionWorkspace"), "__init__")

        words_assigns = [
            node for node in ast.walk(init)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "words" for t in node.targets)
        ]
        self.assertEqual(len(words_assigns), 1)
        words_expr = ast.get_source_segment(source, words_assigns[0].value)
        self.assertEqual(
            words_expr,
            "min(capacity, 16) * 10 * (128 + 128 + 2048 + 1)",
        )

        tensors_assigns = [
            node for node in ast.walk(init)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                and t.value.id == "self" and t.attr == "tensors"
                for t in node.targets
            )
        ]
        self.assertEqual(len(tensors_assigns), 1)
        value = tensors_assigns[0].value
        self.assertIsInstance(value, ast.List)
        self.assertEqual(len(value.elts), 4)
        expected = (
            ("(2 * words,)", "torch.float32"),
            ("(1,)", "torch.float32"),
            ("(1,)", "torch.int32"),
            ("(2,)", "torch.int32"),
        )
        for elt, (shape, dtype) in zip(value.elts, expected):
            self.assertIsInstance(elt, ast.Call)
            self.assertEqual(_call_name(elt), "persistent_zeros")
            self.assertEqual(ast.get_source_segment(source, elt.args[0]), shape)
            dtype_kw = [kw for kw in elt.keywords if kw.arg == "dtype"]
            self.assertEqual(len(dtype_kw), 1)
            self.assertEqual(ast.get_source_segment(source, dtype_kw[0].value), dtype)

        for node in ast.walk(init):
            if isinstance(node, ast.Call):
                self.assertNotEqual(_call_name(node), "persistent_empty")

    def test_zero_tensors_and_zero_ranges_methods(self):
        source = MEGA_ATTENTION.read_text()
        tree = ast.parse(source)
        cls = _find_class(tree, "MegaAttentionWorkspace")
        zero_tensors_node = _method(cls, "zero_tensors")
        zero_ranges_node = _method(cls, "zero_ranges")

        self.assertIn("zero_tensors", ast.unparse(zero_tensors_node))
        self.assertIn("self.zero_tensors()", ast.unparse(zero_ranges_node))
        self.assertIsInstance(zero_tensors_node.returns, ast.Subscript)
        self.assertEqual(ast.unparse(zero_tensors_node.returns), "tuple[torch.Tensor, ...]")
        self.assertEqual(ast.unparse(zero_ranges_node.returns), "tuple[tuple[int, int], ...]")

        ns = _compile_methods(cls, ("zero_tensors", "zero_ranges"))
        fake = SimpleNamespace(
            tensors=(
                _FakeTensor(0x10000, 2_950_400),
                _FakeTensor(0x30000, 4),
                _FakeTensor(0x30010, 4),
                _FakeTensor(0x30020, 8),
            )
        )
        fake.zero_tensors = lambda: ns["zero_tensors"](fake)
        self.assertIs(ns["zero_tensors"](fake), fake.tensors)
        self.assertEqual(
            ns["zero_ranges"](fake),
            (
                (0x10000, 2_950_400),
                (0x30000, 4),
                (0x30010, 4),
                (0x30020, 8),
            ),
        )

    def test_workspace_zero_bytes_formula(self):
        def bytes_at(capacity: int) -> int:
            words = min(capacity, 16) * 10 * (128 + 128 + 2048 + 1)
            return (2 * words) * 4 + 1 * 4 + 1 * 4 + 2 * 4

        self.assertEqual(bytes_at(1), 184_416)
        self.assertEqual(bytes_at(2), 368_816)
        self.assertEqual(bytes_at(15), 2_766_016)
        self.assertEqual(bytes_at(16), 2_950_416)
        self.assertEqual(bytes_at(64), 2_950_416)
        self.assertEqual(bytes_at(76), 2_950_416)
        self.assertEqual(
            bytes_at(64),
            2_950_416,
        )
        # Every capacity in the constructor's valid 1..76 range agrees with
        # 184,400 * min(capacity, 16) + 16.
        for capacity in range(1, 77):
            self.assertEqual(bytes_at(capacity), 184_400 * min(capacity, 16) + 16)

    def test_reference_assembly_appends_workspace_zero_tensors_before_export(self):
        source = BOOTSTRAP.read_text()
        tree = ast.parse(source)
        fn = _find_function(tree, "_assemble_reference_prepared_model")

        prepared_calls = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Call) and _call_name(node) == "PreparedModel"
        ]
        self.assertEqual(len(prepared_calls), 1)
        prepared = prepared_calls[0]
        kw = {kw.arg: kw.value for kw in prepared.keywords}
        export_expr = ast.unparse(kw["export_zero_ranges"])
        self.assertEqual(
            export_expr,
            "(*storage_ranges(disposable), *completion_zero_ranges(completion), *sm103_zero_ranges, *experts.zero_ranges(), *expert_stage_zero_ranges(model.expert_stagers.values()))",
        )
        resources_expr = ast.unparse(kw["resources"])
        self.assertIn("*sm103_decode_resources", resources_expr)

        loops = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.For)
            and isinstance(node.iter, ast.Name)
            and node.iter.id == "sm103_decode_resources"
        ]
        self.assertEqual(len(loops), 1)
        loop = loops[0]
        self.assertEqual(ast.unparse(loop.target), "resource")
        body = "\n".join(ast.unparse(stmt) for stmt in loop.body)
        self.assertIn("zero_tensors = getattr(resource, 'zero_tensors', None)", body)
        self.assertIn("if zero_tensors is not None:", body)
        self.assertIn("disposable.extend(zero_tensors())", body)
        self.assertLess(loop.lineno, prepared.lineno)

        # The loop must appear after the disposable list is seeded and before
        # the one and only PreparedModel export_zero_ranges construction.
        disposable_assigns = [
            node for node in fn.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "disposable" for t in node.targets)
        ]
        self.assertEqual(len(disposable_assigns), 1)
        self.assertLess(disposable_assigns[0].lineno, loop.lineno)

    def test_reference_model_owns_workspace_in_sm103_decode_resources(self):
        source = REFERENCE_MODEL.read_text()
        tree = ast.parse(source)
        fn = next(
            node
            for cls in tree.body
            if isinstance(cls, ast.ClassDef)
            for node in cls.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "bind_sm103_decode_optimizations"
        )
        calls = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Call) and _call_name(node) == "MegaAttentionWorkspace"
        ]
        self.assertEqual(len(calls), 1)
        self.assertTrue(
            any(
                isinstance(node, ast.Call)
                and _call_name(node) == "append"
                and ast.unparse(node.args[0]) == "workspace"
                for node in ast.walk(fn)
            )
        )
        self.assertIn(
            "max(all_attn_rows)",
            ast.unparse(calls[0].args[0]),
        )
        self.assertIn("return tuple(resources)", ast.unparse(fn))


if __name__ == "__main__":
    unittest.main()

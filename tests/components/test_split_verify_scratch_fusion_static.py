# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contract checks for the fused SA split-verify proposal extension."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
PACKED_SPEC_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "packed_speculation.py"


def _parse_module() -> ast.Module:
    return ast.parse(PACKED_SPEC_PATH.read_text(encoding="utf-8"), filename=str(PACKED_SPEC_PATH))


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    matches = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    ]
    assert len(matches) == 1, f"expected one top-level {name}, found {len(matches)}"
    return matches[0]


def _class_function(tree: ast.Module, class_name: str, method: str) -> ast.FunctionDef:
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
    assert len(classes) == 1, f"expected one class {class_name}, found {len(classes)}"
    methods = [
        node for node in classes[0].body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == method
    ]
    assert len(methods) == 1, f"expected one {class_name}.{method}, found {len(methods)}"
    return methods[0]


def _calls(function: ast.AST, attribute: str) -> list[ast.Call]:
    found = []
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == attribute
        ):
            found.append(node)
    return found


def _statement_has_cat(statements: list[ast.stmt]) -> bool:
    for statement in statements:
        if _calls(statement, "cat"):
            return True
    return False


def _statement_has_sa_kernel_call(statements: list[ast.stmt]) -> bool:
    for statement in statements:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and node.id == "_split_verify_sa_grant_kernel":
                return True
    return False


class TestSplitVerifyScratchFusionStatic(unittest.TestCase):
    def test_sa_kernel_writes_extended_proposal_outputs(self) -> None:
        tree = _parse_module()
        kernel = _function(tree, "_split_verify_sa_grant_kernel")
        arguments = [argument.arg for argument in kernel.args.args]
        self.assertEqual(
            arguments[:12],
            [
                "Admitted",
                "PrefixLimits",
                "QueryLengths",
                "SaDrafts",
                "SaLens",
                "SrcCandidates",
                "SrcDrafts",
                "SrcValid",
                "OutCandidates",
                "OutDrafts",
                "OutValid",
                "B",
            ],
        )
        self.assertNotIn("SafeSaOut", arguments)
        self.assertNotIn("SaOkOut", arguments)
        for name in (
            "PROP_W",
            "PROP_D",
            "TARGET_W",
            "TARGET_D",
            "CAND_STRIDE",
            "DRAFT_STRIDE",
            "VALID_STRIDE",
        ):
            self.assertIn(name, arguments)

        source = ast.unparse(kernel)
        for token in (
            "tl.static_range(PROP_W)",
            "tl.static_range(PROP_D)",
            "tl.static_range(SA_EXT_D)",
            "OutCandidates + row_i64 * TARGET_W + c",
            "OutDrafts + row_i64 * TARGET_D + c",
            "OutValid + row_i64 * TARGET_D + c",
            "OutCandidates + row_i64 * TARGET_W + PROP_W + c",
            "OutDrafts + row_i64 * TARGET_D + PROP_D + c",
            "OutValid + row_i64 * TARGET_D + PROP_D + c",
        ):
            self.assertIn(token, source)
        # The fused kernel must preserve the original SA query-length grant math.
        for token in (
            "tl.cumsum(want_extra, axis=0)",
            "rem_cap = tl.maximum(TARGET_CAP - used_cap, 0)",
            "tl.store(QueryLengths + row",
        ):
            self.assertIn(token, source)

    def test_split_verify_keeps_graph_pool_scratch_without_persistent_buffers(self) -> None:
        tree = _parse_module()
        init = _class_function(tree, "PreparedSplitVerifyRound", "__init__")
        call = _class_function(tree, "PreparedSplitVerifyRound", "__call__")
        # __init__ retains only its pre-existing validation input and admitted buffers.
        # All per-round scratch remains functional graph_pool temporaries in __call__.
        self.assertEqual(len(_calls(init, "empty")), 2)
        class_node = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "PreparedSplitVerifyRound"
        )
        self.assertNotIn("_scratch", ast.unparse(class_node))
        call_source = ast.unparse(call)
        for expected in (
            "slots = torch.empty((batch,), dtype=torch.int64",
            "submitted = torch.empty((batch,), dtype=torch.bool",
            "source_valid = torch.empty((batch,), dtype=torch.bool",
            "validation = torch.empty(self.validation_shape, dtype=torch.bfloat16",
            "new_admitted = torch.empty((batch,), dtype=torch.bool",
        ):
            self.assertIn(expected, call_source)

    def test_fused_sa_branch_avoids_cat_and_keeps_fallback(self) -> None:
        tree = _parse_module()
        call = _class_function(tree, "PreparedSplitVerifyRound", "__call__")
        fused_branches = []
        for node in ast.walk(call):
            if (
                isinstance(node, ast.If)
                and _statement_has_sa_kernel_call(node.body)
                and _statement_has_cat(node.orelse)
            ):
                fused_branches.append(node)
        self.assertEqual(len(fused_branches), 1)
        branch = fused_branches[0]
        fused_module = ast.Module(body=branch.body, type_ignores=[])
        self.assertEqual(_calls(fused_module, "cat"), [])
        self.assertEqual(len(_calls(fused_module, "empty")), 3)
        self.assertEqual(len(_calls(branch, "cat")), 3)
        self.assertEqual(len(_calls(ast.Module(body=branch.orelse, type_ignores=[]), "cat")), 3)
        self.assertEqual(len(_calls(call, "cat")), 3)

        fused_source = ast.unparse(fused_module)
        for expected in (
            "candidates = torch.empty((batch, t.width), dtype=torch.int64",
            "drafts = torch.empty((batch, t.width - 1), dtype=torch.int64",
            "valid = torch.empty((batch, t.width - 1), dtype=torch.bool",
        ):
            self.assertIn(expected, fused_source)
        for keyword in (
            "PROP_D",
            "TARGET_W",
            "TARGET_D",
            "CAND_STRIDE",
            "DRAFT_STRIDE",
            "VALID_STRIDE",
        ):
            self.assertIn(keyword, fused_source)
        branch_source = ast.unparse(branch.test)
        for guard in (
            "can_fuse_prologue",
            "st.candidates.stride(1) == 1",
            "st.drafts.stride(1) == 1",
            "st.valid.stride(1) == 1",
        ):
            self.assertIn(guard, branch_source)

    def test_split_verify_paths_add_no_env_or_precision_switch(self) -> None:
        tree = _parse_module()
        kernel_source = ast.unparse(_function(tree, "_split_verify_sa_grant_kernel"))
        class_node = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "PreparedSplitVerifyRound"
        )
        class_source = ast.unparse(class_node)
        for source in (kernel_source, class_source):
            self.assertNotIn("os.environ", source)
            self.assertNotIn("getenv", source)


if __name__ == "__main__":
    unittest.main()

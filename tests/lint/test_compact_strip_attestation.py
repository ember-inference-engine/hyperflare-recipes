# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU contract tests for the reusable 64-row compact score strip.

Ember's `packed_mask_contract.rs` attests captured kernel arguments for the
split-grammar verifier. For compact verification wider than one 64-row strip,
recipes reuses one fixed scores workspace across chunks while each compact
kernel advances `row_offset`, and both kernels mark `row_offset` as
unspecialized. These source contracts keep the recipes side of that interface
aligned with Ember at commit 138101ec46 without importing torch or triton.
"""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "speculation.py"
DRAFT_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "parallel_draft.py"

COMPACT_KERNEL_RUNTIME_ARGS = (
    "Logits", "Histogram", "Candidates", "Slots", "Params", "GrammarMask",
    "GrammarEnabled", "Scores", "BlockMax", "PackedGrammar", "TokenRequests",
    "QueryStartLoc", "TokenLimits", "hist_stride", "mask_row_stride",
    "mask_col_stride", "candidate_stride", "packed_row_stride", "packed_col_stride",
)
FINISH_KERNEL_RUNTIME_ARGS = (
    "BlockMax", "Candidates", "Slots", "Generations", "LiveRows", "Generation",
    "Status", "TopK", "Params", "GrammarEnabled", "GrammarMaskCount", "TokenLimits",
    "TokenRequests", "QueryStartLoc", "Maximum", "CompactValid", "PackedTopK",
    "PackedTopP", "candidate_stride",
)
COMPACT_LAUNCH_PREFIX = (
    "logits", "state.histogram", "candidates", "slots", "state.parameters",
    "gmask", "state.grammar_enabled", "scores_dest", "bmax", "packed",
    "token_requests", "query_start_loc", "limits_arg",
)
FINISH_LAUNCH_PREFIX = (
    "bmax", "candidates", "slots", "generations", "live_rows", "state.generation",
    "state.status", "state.top_k", "state.parameters", "state.grammar_enabled",
    "gcount", "limits_arg", "token_requests", "query_start_loc", "scratch['maximum']",
    "scratch['compact_valid']", "scratch['packed_top_k']", "scratch['packed_top_p']",
    "candidates.stride(0)",
)


def _function(tree: ast.AST, name: str) -> ast.FunctionDef:
    matches = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    if len(matches) != 1:
        raise AssertionError(f"expected one function {name!r}, found {len(matches)}")
    return matches[0]


def _kernel_calls(function: ast.FunctionDef) -> dict[str, list[ast.Call]]:
    calls: dict[str, list[ast.Call]] = {}
    for node in ast.walk(function):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Subscript):
            continue
        base = node.func.value
        if not (isinstance(base, ast.Call) and isinstance(base.func, ast.Attribute)
                and base.func.attr == "wrap_triton" and base.args):
            continue
        name = base.args[0]
        if isinstance(name, ast.Name):
            calls.setdefault(name.id, []).append(node)
    return calls


def _keyword(call: ast.Call, name: str) -> str:
    for keyword in call.keywords:
        if keyword.arg == name:
            return ast.unparse(keyword.value)
    raise AssertionError(f"missing keyword {name!r} in {ast.unparse(call)}")


class CompactStripAttestationTests(unittest.TestCase):
    def test_compact_workspace_caps_at_64_rows(self) -> None:
        tree = ast.parse(DRAFT_PATH.read_text(encoding="utf-8"))
        node = _function(tree, "_speculative_filter_batch")
        module = ast.Module(body=[node], type_ignores=[])
        ast.fix_missing_locations(module)
        namespace: dict[str, object] = {}
        exec(compile(module, str(DRAFT_PATH), "exec"), namespace)
        filter_batch = namespace["_speculative_filter_batch"]
        self.assertEqual(filter_batch(1536, 6, compact=True), 64)
        self.assertEqual(filter_batch(1024, 8, compact=True), 64)
        self.assertEqual(filter_batch(65, 8, compact=True), 64)
        self.assertIsNone(filter_batch(64, 8, compact=True))
        self.assertIsNone(filter_batch(8, 8, compact=True))
        self.assertEqual(filter_batch(64, 8, compact=False), 8)
        self.assertEqual(filter_batch(64, 16, compact=False), 4)
        self.assertIsNone(filter_batch(4, 16, compact=False))

    def test_compact_kernels_keep_ember_argument_order_and_row_offset(self) -> None:
        tree = ast.parse(SPEC_PATH.read_text(encoding="utf-8"))
        for name, runtime_args in (
            ("_target_scores_compact_kernel", COMPACT_KERNEL_RUNTIME_ARGS),
            ("_target_scores_compact_finish", FINISH_KERNEL_RUNTIME_ARGS),
        ):
            with self.subTest(kernel=name):
                node = _function(tree, name)
                args = [argument.arg for argument in node.args.args]
                self.assertEqual(tuple(args[:len(runtime_args)]), runtime_args)
                self.assertEqual(args[-1], "row_offset")
                self.assertEqual(ast.unparse(node.args.defaults[-1]), "0")
                decorators = [
                    decorator for decorator in node.decorator_list
                    if isinstance(decorator, ast.Call)
                    and ast.unparse(decorator.func) == "triton.jit"
                ]
                self.assertEqual(len(decorators), 1)
                values = {
                    keyword.arg: ast.unparse(keyword.value)
                    for keyword in decorators[0].keywords
                }
                self.assertEqual(values, {"do_not_specialize": "('row_offset',)"})

    def test_compact_launch_passes_scores_out_base_and_row_offset(self) -> None:
        tree = ast.parse(SPEC_PATH.read_text(encoding="utf-8"))
        calls = _kernel_calls(_function(tree, "_prepare_scores_compact"))
        compact = calls["_target_scores_compact_kernel"]
        finish = calls["_target_scores_compact_finish"]
        self.assertEqual(len(compact), 1)
        self.assertEqual(len(finish), 1)
        compact_args = [ast.unparse(argument) for argument in compact[0].args]
        finish_args = [ast.unparse(argument) for argument in finish[0].args]
        self.assertEqual(tuple(compact_args[:len(COMPACT_LAUNCH_PREFIX)]), COMPACT_LAUNCH_PREFIX)
        self.assertEqual(compact_args[17], "*packed_strides")
        self.assertEqual(tuple(finish_args[:len(FINISH_LAUNCH_PREFIX)]), FINISH_LAUNCH_PREFIX)
        self.assertEqual(_keyword(compact[0], "row_offset"), "row_offset")
        self.assertEqual(_keyword(finish[0], "row_offset"), "row_offset")

    def test_reusable_compact_loop_keeps_fixed_scores_base(self) -> None:
        tree = ast.parse(SPEC_PATH.read_text(encoding="utf-8"))
        function = _function(tree, "_run_compact")
        loops = [
            node for node in ast.walk(function)
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name)
            and node.target.id == "r0"
            and any(
                isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "_prepare_scores_compact"
                for child in node.body for call in ast.walk(child)
            )
        ]
        self.assertEqual(len(loops), 1)
        loop = loops[0]
        self.assertEqual(ast.unparse(loop.iter), "range(0, compact_rows, fb)")
        assignments = {}
        prepare_calls = []
        for statement in loop.body:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target = statement.targets[0]
                if isinstance(target, ast.Name):
                    assignments[target.id] = ast.unparse(statement.value)
            for node in ast.walk(statement):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "_prepare_scores_compact"):
                    prepare_calls.append(node)
        self.assertEqual(assignments["r1"], "min(r0 + fb, compact_rows)")
        self.assertEqual(assignments["cb"], "r1 - r0")
        self.assertEqual(assignments["probs_r"], "probabilities[r0:r1]")
        self.assertEqual(assignments["ws_r"], "scratch['scores'][:cb]")
        self.assertEqual(assignments["scores_r"], "probs_r if reuses_scores else ws_r")
        self.assertEqual(assignments["filter_out_r"], "ws_r if reuses_scores else probs_r")
        self.assertEqual(len(prepare_calls), 1)
        call = prepare_calls[0]
        self.assertEqual(_keyword(call, "scores_out"), "scores_r")
        self.assertEqual(_keyword(call, "row_offset"), "r0")
        self.assertEqual(_keyword(call, "row_count"), "cb")
        self.assertEqual(_keyword(call, "_resolved_compact"), "resolved_compact")
        self.assertEqual(_keyword(call, "compute_params"), "False")


if __name__ == "__main__":
    unittest.main()

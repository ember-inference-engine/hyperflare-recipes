# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for the wide DP-EP DSpark draft dead-scratch skip."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "draft_dp_ep_scratch.py"
)
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"
DSPARK_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "dspark.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "bootstrap.py"
COMPONENT_DSPARK_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "dspark.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


helper = _load_module("deepseek41_draft_dp_ep_scratch_test", HELPER_PATH)


def _class_function(tree: ast.Module, cls: str, fn: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == fn:
                    return item
    raise AssertionError(f"missing {cls}.{fn}")


def _assert_role_alloc_calls_only_in_dp_ep_skip(function: ast.FunctionDef) -> None:
    roles = set(helper.DRAFT_DEAD_SCRATCH_ROLES)
    found = 0
    for node in ast.walk(function):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Name) and func.id == "alloc" and node.args):
            continue
        first = node.args[0]
        if not (isinstance(first, ast.Constant) and first.value in roles):
            continue
        found += 1
        # Walk up through parents: must live under `if not dp_ep:`.
        parents = {}
        for parent in ast.walk(function):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        guard = parents.get(node)
        while guard is not None and not isinstance(guard, ast.If):
            guard = parents.get(guard)
        assert isinstance(guard, ast.If), f"{first.value} alloc has no dp_ep guard"
        test = guard.test
        assert (
            isinstance(test, ast.UnaryOp)
            and isinstance(test.op, ast.Not)
            and isinstance(test.operand, ast.Name)
            and test.operand.id == "dp_ep"
        ), f"{first.value} alloc not under `if not dp_ep:`"
    assert found == len(roles), f"expected {len(roles)} dead-role alloc calls, found {found}"


class TestDeepSeek41DraftDpEpScratch(unittest.TestCase):
    def test_draft_dp_ep_enabled_truth_table_and_validation(self):
        self.assertTrue(
            helper.draft_dp_ep_enabled(
                config_dp_ep=True,
                is_dfly2=False,
                draft_ep_runtime_present=True,
                world_size=4,
            )
        )
        for kwargs in (
            {"config_dp_ep": False, "is_dfly2": False, "draft_ep_runtime_present": True, "world_size": 4},
            {"config_dp_ep": True, "is_dfly2": True, "draft_ep_runtime_present": True, "world_size": 4},
            {"config_dp_ep": True, "is_dfly2": False, "draft_ep_runtime_present": False, "world_size": 4},
            {"config_dp_ep": True, "is_dfly2": False, "draft_ep_runtime_present": True, "world_size": 1},
        ):
            self.assertFalse(helper.draft_dp_ep_enabled(**kwargs), kwargs)
        for bad in (1, 0, None, "true"):
            with self.assertRaises(TypeError):
                helper.draft_dp_ep_enabled(
                    config_dp_ep=bad,
                    is_dfly2=False,
                    draft_ep_runtime_present=True,
                    world_size=4,
                )
        for bad in (0, -1, True, 4.0):
            with self.assertRaises(ValueError):
                helper.draft_dp_ep_enabled(
                    config_dp_ep=True,
                    is_dfly2=False,
                    draft_ep_runtime_present=True,
                    world_size=bad,
                )

    def test_exact_dead_role_bytes(self):
        # Production wide DP-EP DSpark: request_capacity=256, draft_tokens=7,
        # tokens=1792, hidden=5120, two BF16 roles.
        self.assertEqual(helper.draft_dead_scratch_role_bytes(1792), 36_700_160)
        self.assertEqual(helper.draft_dead_scratch_role_bytes(1792), 35 * 1024 * 1024)
        self.assertEqual(helper.draft_dead_scratch_role_bytes(4096), 83_886_080)
        self.assertEqual(helper.draft_dead_scratch_role_bytes(1), 20_480)
        self.assertEqual(helper.DRAFT_DEAD_SCRATCH_ROLES, ("scratch.routed", "scratch.mlp_partial"))
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                helper.draft_dead_scratch_role_bytes(bad)
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                helper.draft_dead_scratch_role_bytes(16, hidden_size=bad)

    def test_scratch_allocate_skips_dead_dp_ep_roles_without_declaration_keys(self):
        tree = ast.parse(DECODER_PATH.read_text(encoding="utf-8"), filename=str(DECODER_PATH))
        allocate = _class_function(tree, "Scratch", "allocate")
        kw = {arg.arg: arg for arg in allocate.args.kwonlyargs}
        self.assertIn("dp_ep", kw)
        default = allocate.args.kw_defaults[allocate.args.kwonlyargs.index(kw["dp_ep"])]
        self.assertIsInstance(default, ast.Constant)
        self.assertIs(default.value, False)
        source = ast.get_source_segment(DECODER_PATH.read_text(encoding="utf-8"), allocate)
        self.assertIn("if type(dp_ep) is not bool:", source)
        self.assertIn('raise TypeError("dp_ep must be a boolean")', source)
        # Either an inline embedding alias or the folded B6-4 helper is acceptable;
        # the executable fake-runtime test below verifies the resulting storage/keys.
        self.assertTrue(
            "routed = partial = embedding" in source
            or "alias_dp_ep_dead_scratch_slabs" in source
        )
        _assert_role_alloc_calls_only_in_dp_ep_skip(allocate)

    def test_bootstrap_wires_dp_ep_only_to_wide_draft_scratch_kwargs(self):
        source = BOOTSTRAP_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(BOOTSTRAP_PATH))

        assignments = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "wide_draft_dp_ep":
                    assignments.append(node)
        self.assertEqual(len(assignments), 1)
        assign = assignments[0]
        call = assign.value
        self.assertIsInstance(call, ast.Call)
        self.assertIsInstance(call.func, ast.Name)
        self.assertEqual(call.func.id, "draft_dp_ep_enabled")
        keywords = {kw.arg: kw.value for kw in call.keywords}
        self.assertEqual(
            set(keywords),
            {"config_dp_ep", "is_dfly2", "draft_ep_runtime_present", "world_size"},
        )
        self.assertEqual(ast.unparse(keywords["config_dp_ep"]), "config.dp_ep")
        self.assertEqual(ast.unparse(keywords["is_dfly2"]), "config.is_dfly2")
        self.assertEqual(ast.unparse(keywords["draft_ep_runtime_present"]), "draft_ep_collective is not None")
        self.assertEqual(ast.unparse(keywords["world_size"]), "shard.world_size")

        spec_calls = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id == "SpeculativePreparation":
                spec_calls.append(node)
        self.assertEqual(len(spec_calls), 3, "expected wide, narrow, and DCP spec calls")
        spec_calls.sort(key=lambda n: n.lineno)
        wide, narrow, dcp = spec_calls
        self.assertLess(assign.lineno, wide.lineno)

        def has_dp_ep(node: ast.AST) -> bool:
            return any(
                isinstance(child, ast.Constant) and child.value == "dp_ep"
                for child in ast.walk(node)
            )

        def kwargs_of(call: ast.Call) -> ast.Dict:
            for kw in call.keywords:
                if kw.arg == "draft_scratch_kwargs":
                    self.assertIsInstance(kw.value, ast.Dict)
                    return kw.value
            raise AssertionError("missing draft_scratch_kwargs")

        wide_kw = kwargs_of(wide)
        self.assertTrue(has_dp_ep(wide_kw))
        # The conditional `**({"dp_ep": True} if wide_draft_dp_ep else {})` is a
        # dict-unpacking entry in the wide call and only there.
        wide_source = ast.get_source_segment(source, wide_kw)
        self.assertIn('**({"dp_ep": True} if wide_draft_dp_ep else {})', wide_source)
        self.assertFalse(has_dp_ep(kwargs_of(narrow)))
        self.assertFalse(has_dp_ep(kwargs_of(dcp)))
        # The component-level SpeculativePreparation contract stays flag-free.
        comp_tree = ast.parse(
            COMPONENT_DSPARK_PATH.read_text(encoding="utf-8"),
            filename=str(COMPONENT_DSPARK_PATH),
        )
        comp_init = _class_function(comp_tree, "SpeculativePreparation", "__init__")
        comp_args = {arg.arg for arg in (*comp_init.args.args, *comp_init.args.kwonlyargs)}
        self.assertNotIn("dp_ep", comp_args)
        # Existing kwargs are still the sole channel from bootstrap to allocate.
        self.assertEqual(
            sum(
                1
                for node in ast.walk(comp_init)
                if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "scratch_kwargs" for t in node.targets)
            ),
            1,
        )
        self.assertTrue(
            any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "allocate"
                and any(
                    kw.arg is None and isinstance(kw.value, ast.Name) and kw.value.id == "scratch_kwargs"
                    for kw in node.keywords
                )
                for node in ast.walk(comp_init)
            )
        )

    def test_prepared_draft_dp_ep_forwards_to_layers_and_never_reads_dead_roles(self):
        tree = ast.parse(DSPARK_PATH.read_text(encoding="utf-8"), filename=str(DSPARK_PATH))
        init = _class_function(tree, "PreparedDraft", "__init__")
        dp_ep_assigns = [
            node
            for node in ast.walk(init)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Attribute) and t.attr == "dp_ep" for t in node.targets
            )
        ]
        self.assertEqual(len(dp_ep_assigns), 1)
        expr = ast.unparse(dp_ep_assigns[0].value)
        self.assertIn("dp_ep", expr)
        self.assertIn("ep_runtime is not None", expr)
        self.assertIn("weights.shard.world_size > 1", expr)
        self.assertTrue(
            any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "PreparedLayer"
                and any(
                    kw.arg == "dp_ep" and ast.unparse(kw.value) == "self.dp_ep"
                    for kw in node.keywords
                )
                for node in ast.walk(init)
            )
        )
        # No draft code path reads or writes the two dead scratch roles.
        attrs = {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
        }
        self.assertNotIn("routed", attrs)
        self.assertNotIn("mlp_partial", attrs)

    def test_fake_runtime_dp_ep_skips_declarations_and_preserves_non_dp(self):
        # Reuse the pure-stdlib fake-torch production Scratch harness already
        # maintained for the overlay suite; it compiles the actual Scratch class.
        overlay_test_path = (
            REPO_ROOT / "tests" / "recipes" / "test_deepseek41_attention_logits_overlay_static.py"
        )
        overlay = _load_module("deepseek41_overlay_harness_for_dp_ep", overlay_test_path)
        fake_torch, _, _, DraftScratch, _ = overlay._build_production_scratch_env()

        examples = {}
        plain = DraftScratch.allocate(
            8, 8, 1, "cpu",
            candidate_tokens=1, full_logits_rows=0, examples=examples,
        )
        roles = set(helper.DRAFT_DEAD_SCRATCH_ROLES)
        plain_roles = {key[0] for key in examples if isinstance(key, tuple) and key}
        self.assertTrue(roles <= plain_roles)
        self.assertIsNot(plain.routed, plain.embedding)
        self.assertIsNot(plain.mlp_partial, plain.embedding)

        dp_examples = dict(examples)
        dp_ep = DraftScratch.allocate(
            8, 8, 1, "cpu",
            candidate_tokens=1, full_logits_rows=0, examples=dp_examples, dp_ep=True,
        )
        dp_roles = {key[0] for key in dp_examples if isinstance(key, tuple) and key}
        self.assertFalse(roles & dp_roles)
        self.assertIn("scratch.embedding", dp_roles)
        self.assertIs(dp_ep.routed, dp_ep.embedding)
        self.assertIs(dp_ep.mlp_partial, dp_ep.embedding)
        self.assertEqual(dp_ep.routed.untyped_storage().data_ptr(), dp_ep.embedding.untyped_storage().data_ptr())
        self.assertEqual(tuple(dp_ep.routed.shape), (8, 5120))

        for bad in (1, 0, None, "yes"):
            with self.assertRaises(TypeError):
                DraftScratch.allocate(
                    8, 8, 1, "cpu", candidate_tokens=1, examples=None, dp_ep=bad,
                )


if __name__ == "__main__":
    unittest.main()

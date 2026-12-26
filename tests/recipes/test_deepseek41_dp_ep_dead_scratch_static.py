# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs for DP-EP dead decoder scratch declaration aliasing."""

import ast
import importlib.util
from pathlib import Path
import sys
import unittest

RECIPE_DIR = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes" / "deepseek41"
DECODER = RECIPE_DIR / "decoder.py"
BOOTSTRAP = RECIPE_DIR / "bootstrap.py"


def _load_scratch_lifetime():
    spec = importlib.util.spec_from_file_location(
        "deepseek41_scratch_lifetime_dp_ep_test_module", RECIPE_DIR / "scratch_lifetime.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_scratch_lifetime = _load_scratch_lifetime()
DP_EP_DEAD_SCRATCH_ROLES = _scratch_lifetime.DP_EP_DEAD_SCRATCH_ROLES
INTERLEAVED_KV_PAGE_BYTES = _scratch_lifetime.INTERLEAVED_KV_PAGE_BYTES
alias_dp_ep_dead_scratch_slabs = _scratch_lifetime.alias_dp_ep_dead_scratch_slabs
plan_dp_ep_dead_scratch = _scratch_lifetime.plan_dp_ep_dead_scratch
plan_scratch_lifetime = _scratch_lifetime.plan_scratch_lifetime


class _Storage:
    def __init__(self, identity):
        self._cdata = ("storage", identity)


class _FakeTensor:
    def __init__(self, identity, shape=(4, 5120), dtype="bf16", device="cpu"):
        self._identity = identity
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device

    def untyped_storage(self):
        return _Storage(self._identity)

    def data_ptr(self):
        return 1000 + self._identity


def _tensor(identity, **kwargs):
    return _FakeTensor(identity, **kwargs)


def _function_node(path: Path, name: str, class_name: str | None = None):
    tree = ast.parse(path.read_text())
    body = tree.body
    if class_name is not None:
        owner = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name
        )
        body = owner.body
    return next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == name), tree


def _keyword_map(call: ast.Call) -> dict[str, ast.expr]:
    return {keyword.arg: keyword.value for keyword in call.keywords if keyword.arg is not None}


def _is_false(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is False


def _is_name(node: ast.expr | None, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


class TestDpEpDeadScratchPlan(unittest.TestCase):
    def test_exact_declaration_bytes_and_pages(self):
        self.assertEqual(DP_EP_DEAD_SCRATCH_ROLES, ("scratch.routed", "scratch.mlp_partial"))
        self.assertEqual(INTERLEAVED_KV_PAGE_BYTES, 113_920)

        main = plan_dp_ep_dead_scratch(4096)
        self.assertEqual(main.role_count, 2)
        self.assertEqual(main.role_bytes, 41_943_040)  # 40 MiB
        self.assertEqual(main.saved_bytes, 83_886_080)  # 80 MiB
        self.assertEqual(main.kv_page_equivalents(), 736)

        suffix = plan_dp_ep_dead_scratch(2048)
        self.assertEqual(suffix.role_bytes, 20_971_520)  # 20 MiB
        self.assertEqual(suffix.saved_bytes, 41_943_040)  # 40 MiB
        self.assertEqual(suffix.kv_page_equivalents(), 368)

        # The existing non-DP-EP lifetime plan remains five roles onto two slabs.
        base = plan_scratch_lifetime(4096)
        self.assertEqual((base.role_count, base.slab_count, base.saved_bytes), (5, 2, 125_829_120))
        self.assertEqual(base.kv_page_equivalents(), 1_104)

    def test_plan_rejects_invalid_geometry(self):
        for bad in (0, -1, True, 1.5, "4096"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    plan_dp_ep_dead_scratch(bad)


class TestDpEpDeadScratchAlias(unittest.TestCase):
    def _build(self):
        embedding = _tensor(1)
        routed = _tensor(2)
        mlp_partial = _tensor(3)
        residual = _tensor(4)
        examples = {
            ("scratch.embedding", "bf16", "cpu"): embedding,
            ("scratch.routed", "bf16", "cpu"): routed,
            ("scratch.mlp_partial", "bf16", "cpu"): mlp_partial,
            ("scratch.residual", "bf16", "cpu"): residual,
        }
        return embedding, routed, mlp_partial, residual, examples

    def test_rehomes_dead_roles_onto_embedding_and_drops_stale_keys(self):
        embedding, routed, mlp_partial, residual, examples = self._build()
        out_embedding, out_routed, out_partial = alias_dp_ep_dead_scratch_slabs(
            tokens=4,
            hidden_size=5120,
            examples=examples,
            embedding=embedding,
            routed=routed,
            mlp_partial=mlp_partial,
        )
        self.assertIs(out_embedding, embedding)
        self.assertIs(out_routed, embedding)
        self.assertIs(out_partial, embedding)
        self.assertEqual(
            set(examples),
            {
                ("scratch.embedding", "bf16", "cpu"),
                ("scratch.residual", "bf16", "cpu"),
            },
        )
        self.assertIs(examples[("scratch.embedding", "bf16", "cpu")], embedding)
        self.assertIs(examples[("scratch.residual", "bf16", "cpu")], residual)
        self.assertEqual(
            len({out.untyped_storage()._cdata for out in (out_embedding, out_routed, out_partial)}),
            1,
        )

    def test_zero_alloc_embedding_call_removes_stale_role_keys_by_name(self):
        embedding = _tensor(1)
        stale = _tensor(7)
        residual = _tensor(4)
        examples = {
            ("scratch.embedding", "bf16", "cpu"): embedding,
            ("scratch.routed", "bf16", "cpu"): stale,
            ("scratch.mlp_partial", "bf16", "cpu"): stale,
            ("scratch.residual", "bf16", "cpu"): residual,
        }
        out_embedding, out_routed, out_partial = alias_dp_ep_dead_scratch_slabs(
            tokens=4,
            hidden_size=5120,
            examples=examples,
            embedding=embedding,
            routed=embedding,
            mlp_partial=embedding,
        )
        self.assertIs(out_embedding, embedding)
        self.assertIs(out_routed, embedding)
        self.assertIs(out_partial, embedding)
        self.assertEqual(
            set(examples),
            {
                ("scratch.embedding", "bf16", "cpu"),
                ("scratch.residual", "bf16", "cpu"),
            },
        )

    def test_standalone_examples_none_and_non_tensor_placeholders(self):
        embedding, routed, mlp_partial, _, _ = self._build()
        result = alias_dp_ep_dead_scratch_slabs(
            tokens=4,
            hidden_size=5120,
            examples=None,
            embedding=embedding,
            routed=routed,
            mlp_partial=mlp_partial,
        )
        self.assertEqual(result, (embedding, embedding, embedding))

        examples = {"stub": ("role", (4, 5120), "bf16")}
        placeholders = (("embedding",), ("routed",), ("mlp_partial",))
        result = alias_dp_ep_dead_scratch_slabs(
            tokens=4,
            hidden_size=5120,
            examples=examples,
            embedding=placeholders[0],
            routed=placeholders[1],
            mlp_partial=placeholders[2],
        )
        self.assertEqual(result, placeholders)
        self.assertEqual(examples, {"stub": ("role", (4, 5120), "bf16")})

    def test_mismatched_tensor_contract_fails_closed_before_deleting_keys(self):
        for variant in ({"shape": (8, 5120)}, {"dtype": "fp32"}, {"device": "cuda:0"}):
            with self.subTest(variant=variant):
                embedding, routed, mlp_partial, _, examples = self._build()
                broken = _tensor(5, **variant)
                with self.assertRaises(ValueError):
                    alias_dp_ep_dead_scratch_slabs(
                        tokens=4,
                        hidden_size=5120,
                        examples=examples,
                        embedding=embedding,
                        routed=routed,
                        mlp_partial=broken,
                    )
                self.assertEqual(len(examples), 4)
        embedding, routed, mlp_partial, _, _ = self._build()
        with self.assertRaises(TypeError):
            alias_dp_ep_dead_scratch_slabs(
                tokens=4,
                hidden_size=5120,
                examples=[],
                embedding=embedding,
                routed=routed,
                mlp_partial=mlp_partial,
            )


class TestDpEpDeadScratchWiring(unittest.TestCase):
    def test_scratch_allocate_signature_and_guarded_alias(self):
        allocate, _ = _function_node(DECODER, "allocate", "Scratch")
        kwonly = {arg.arg: default for arg, default in zip(
            allocate.args.kwonlyargs, allocate.args.kw_defaults, strict=True
        )}
        self.assertIn("dp_ep", kwonly)
        self.assertTrue(_is_false(kwonly["dp_ep"]))

        calls = [
            node for node in ast.walk(allocate)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "alias_dp_ep_dead_scratch_slabs"
        ]
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(
            set(_keyword_map(call)),
            {"tokens", "hidden_size", "examples", "embedding", "routed", "mlp_partial"},
        )
        self.assertTrue(_is_name(_keyword_map(call).get("routed"), "embedding"))
        self.assertTrue(_is_name(_keyword_map(call).get("mlp_partial"), "embedding"))
        dead_alloc_calls = [
            node for node in ast.walk(allocate)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "alloc"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value in DP_EP_DEAD_SCRATCH_ROLES
        ]
        self.assertEqual(len(dead_alloc_calls), 2)
        for alloc_call in dead_alloc_calls:
            not_dp_ep_guards = [
                node for node in ast.walk(allocate)
                if isinstance(node, ast.If)
                and isinstance(node.test, ast.UnaryOp)
                and isinstance(node.test.op, ast.Not)
                and _is_name(node.test.operand, "dp_ep")
                and any(
                    candidate is alloc_call
                    for statement in node.body
                    for candidate in ast.walk(statement)
                )
            ]
            self.assertEqual(len(not_dp_ep_guards), 1)
            self.assertLess(alloc_call.lineno, call.lineno)
        guards = [
            node for node in ast.walk(allocate)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "dp_ep"
            and any(candidate is call for candidate in ast.walk(node))
        ]
        self.assertEqual(len(guards), 1)
        returns = [node for node in allocate.body if isinstance(node, ast.Return)]
        self.assertLess(guards[0].lineno, returns[-1].lineno)

        existing_calls = [
            node for node in ast.walk(allocate)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "alias_scratch_lifetime_slabs"
        ]
        self.assertEqual(len(existing_calls), 1)
        self.assertLess(existing_calls[0].lineno, call.lineno)
        for forbidden in ("attention_output", "mlp_output", "attention_hc", "ffn_hc"):
            self.assertNotIn(forbidden, _keyword_map(call))

    def test_dp_ep_layer_branch_disables_pipelined_and_uses_dp_ep_routed(self):
        init, _ = _function_node(DECODER, "__init__", "PreparedLayer")
        dp_ep_branches = [
            node for node in ast.walk(init)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Attribute)
            and isinstance(node.test.value, ast.Name)
            and node.test.value.id == "self"
            and node.test.attr == "dp_ep"
        ]
        self.assertTrue(dp_ep_branches)
        fixed = None
        for branch in dp_ep_branches:
            assignments = {
                target.id: node.value
                for node in branch.body
                if isinstance(node, ast.Assign)
                for target in node.targets
                if isinstance(target, ast.Name)
            }
            if {"pipelined_ffn", "row_shard_dma", "row_shard_roce", "runtime"} <= set(assignments):
                fixed = assignments
                break
        self.assertIsNotNone(fixed)
        for field in ("pipelined_ffn", "pipelined_attn_hc", "row_shard_dma", "row_shard_roce",
                      "row_shard_attn", "defer_mlp_b", "defer_engram_reduce"):
            self.assertTrue(_is_false(fixed[field]), field)
        self.assertIsInstance(fixed["runtime"], ast.Constant)
        self.assertIsNone(fixed["runtime"].value)

        routed_declarations = []
        for node in ast.walk(init):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "declaration_tensor"):
                continue
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) \
                    and node.args[1].value == "dp_ep.routed":
                routed_declarations.append(node)
        self.assertGreaterEqual(len(routed_declarations), 2)

        mlp_reduce_none = 0
        for node in ast.walk(init):
            if not isinstance(node, ast.Assign):
                continue
            if not any(isinstance(target, ast.Attribute) and target.attr == "mlp_reduce"
                       for target in node.targets):
                continue
            if isinstance(node.value, ast.Constant) and node.value.value is None:
                mlp_reduce_none += 1
            elif (
                isinstance(node.value, ast.IfExp)
                and isinstance(node.value.test, ast.Attribute)
                and node.value.test.attr == "dp_ep"
                and isinstance(node.value.body, ast.Constant)
                and node.value.body.value is None
            ):
                mlp_reduce_none += 1
        self.assertGreaterEqual(mlp_reduce_none, 2)

        # Every `self.dp_ep` / `self.dp_ep_cp` true branch must avoid the two
        # plain declaration roles that the catalog aliases onto embedding.
        marked = set()
        for node in ast.walk(init):
            if not isinstance(node, ast.If):
                continue
            test = node.test
            if not (
                isinstance(test, ast.Attribute)
                and isinstance(test.value, ast.Name)
                and test.value.id == "self"
                and test.attr in ("dp_ep", "dp_ep_cp")
            ):
                continue
            for statement in node.body:
                marked.update(id(descendant) for descendant in ast.walk(statement))
        leaked = [
            node for node in ast.walk(init)
            if id(node) in marked
            and isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "s"
            and node.attr in ("routed", "mlp_partial")
        ]
        self.assertEqual(leaked, [])

    def test_bootstrap_enables_dp_ep_only_for_wide_catalogs(self):
        prepare_rank, _ = _function_node(BOOTSTRAP, "prepare_rank")
        scratch_calls = []
        preseed_calls = []
        for node in ast.walk(prepare_rank):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Attribute) and node.func.attr == "allocate" \
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "Scratch":
                scratch_calls.append(node)
            if isinstance(node.func, ast.Name) and node.func.id == "_preseed_decoder_suffix_examples":
                preseed_calls.append(node)
        scratch_calls.sort(key=lambda node: node.lineno)
        self.assertEqual(len(scratch_calls), 6)
        wide, narrow_or_dcp = scratch_calls[:3], scratch_calls[3:]
        for call in wide:
            self.assertTrue(_is_name(_keyword_map(call).get("dp_ep"), "wide_dp_ep"))
        for call in narrow_or_dcp:
            self.assertNotIn("dp_ep", _keyword_map(call))

        preseed_calls.sort(key=lambda node: node.lineno)
        self.assertEqual(len(preseed_calls), 2)
        self.assertTrue(_is_name(_keyword_map(preseed_calls[0]).get("dp_ep"), "wide_dp_ep"))
        narrow_dp_ep = _keyword_map(preseed_calls[1]).get("dp_ep")
        self.assertTrue(_is_false(narrow_dp_ep))

        # Negative control: config.dp_ep=True on a single-rank export keeps
        # ep_collective=None, so the runtime path is non-DP and must NOT alias.
        from types import SimpleNamespace
        assignments = [
            node for node in ast.walk(prepare_rank)
            if isinstance(node, ast.Assign)
            and any(_is_name(target, "wide_dp_ep") for target in node.targets)
        ]
        self.assertEqual(len(assignments), 1)
        assignment = assignments[0]
        self.assertLess(assignment.lineno, min(call.lineno for call in wide))
        self.assertIsInstance(assignment.value, ast.Call)
        self.assertTrue(_is_name(assignment.value.func, "bool"))
        expression = ast.fix_missing_locations(ast.Expression(body=assignment.value))
        for dp_ep, ep_collective, expected in (
            (True, None, False),
            (True, object(), True),
            (False, object(), False),
        ):
            with self.subTest(dp_ep=dp_ep, has_ep_collective=ep_collective is not None):
                namespace = {
                    "config": SimpleNamespace(dp_ep=dp_ep),
                    "ep_collective": ep_collective,
                }
                actual = eval(compile(expression, str(BOOTSTRAP), "eval"), namespace)
                self.assertIs(actual, expected)

        preseed, _ = _function_node(BOOTSTRAP, "_preseed_decoder_suffix_examples")
        preseed_kwonly = {arg.arg: default for arg, default in zip(
            preseed.args.kwonlyargs, preseed.args.kw_defaults, strict=True
        )}
        self.assertTrue(_is_false(preseed_kwonly["dp_ep"]))
        suffix_calls = [
            node for node in ast.walk(preseed)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "_suffix_output_scratch"
        ]
        self.assertEqual(len(suffix_calls), 1)
        self.assertTrue(_is_name(_keyword_map(suffix_calls[0]).get("dp_ep"), "dp_ep"))

    def test_suffix_output_scratch_forwards_dp_ep(self):
        helper, _ = _function_node(DECODER, "_suffix_output_scratch")
        kwonly = {arg.arg: default for arg, default in zip(
            helper.args.kwonlyargs, helper.args.kw_defaults, strict=True
        )}
        self.assertTrue(_is_false(kwonly["dp_ep"]))
        allocate_calls = [
            node for node in ast.walk(helper)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "allocate"
        ]
        self.assertEqual(len(allocate_calls), 2)
        for call in allocate_calls:
            self.assertTrue(_is_name(_keyword_map(call).get("dp_ep"), "dp_ep"))
        key_assigns = [
            node for node in ast.walk(helper)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and _is_name(node.targets[0], "output_key")
        ]
        self.assertEqual(len(key_assigns), 1)
        self.assertIn("bool(dp_ep)", ast.unparse(key_assigns[0].value))

        init, _ = _function_node(DECODER, "__init__", "PreparedDecoder")
        calls = [
            node for node in ast.walk(init)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "_suffix_output_scratch"
        ]
        self.assertEqual(len(calls), 1)
        value = _keyword_map(calls[0]).get("dp_ep")
        self.assertIsInstance(value, ast.Attribute)
        self.assertEqual((value.attr, getattr(value.value, "id", None)), ("dp_ep", "self"))


if __name__ == "__main__":
    unittest.main()

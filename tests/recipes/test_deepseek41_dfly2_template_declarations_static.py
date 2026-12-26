# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof that DFly2 planning templates use shared declaration examples."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
DFLY2_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "dfly2.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "bootstrap.py"

CORRECTION_ROLES = (
    "dfly2.correction.tokens",
    "dfly2.correction.embedding",
    "dfly2.correction.embedding_norm",
    "dfly2.correction.e_proj",
    "dfly2.correction.swiglu",
    "dfly2.correction.q_low",
    "dfly2.correction.q",
    "dfly2.correction.attn_out",
    "dfly2.correction.mlp_partial",
    "dfly2.correction.reduced",
    "dfly2.correction.window_indices",
    "dfly2.correction.window_lengths",
    "dfly2.correction.index_indices",
    "dfly2.correction.index_lengths",
    "dfly2.correction.page_table",
    "dfly2.correction.angles",
    "dfly2.correction.local_logits",
)

DRAFT_ROLES = (
    "dfly2.draft.slot0_hidden",
    "dfly2.draft.last_hidden",
    "dfly2.draft.mtp_fusion_input",
    "dfly2.draft.mtp_fusion_output",
    "dfly2.draft.h_norm",
    "dfly2.draft.h_proj",
)


def _parse_dfly2():
    return ast.parse(DFLY2_PATH.read_text())


def _function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


def _class_init(tree, name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            for child in node.body:
                if isinstance(child, ast.FunctionDef) and child.name == "__init__":
                    return child
    raise AssertionError(f"missing {name}.__init__")


def _template_calls(init_node):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "_dfly2_templates_static", DFLY2_PATH.with_name("dfly2_templates.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    declaration_role_for_template = mod.declaration_role_for_template

    calls = []
    for node in ast.walk(init_node):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "_planning_template":
            assert node.args and isinstance(node.args[0], ast.Name) and node.args[0].id == "examples"
            assert len(node.args) > 1 and isinstance(node.args[1], ast.Constant)
            fill = None
            for kw in node.keywords:
                if kw.arg == "fill":
                    assert isinstance(kw.value, ast.UnaryOp) and isinstance(kw.value.operand, ast.Constant)
                    fill = -kw.value.operand.value
            calls.append((node.args[1].value, fill))
        elif isinstance(node.func, ast.Name) and node.func.id == "_prep_template":
            assert len(node.args) > 1 and isinstance(node.args[1], ast.Constant)
            assert any(
                kw.arg == "examples" and isinstance(kw.value, ast.Name) and kw.value.id == "examples"
                for kw in node.keywords
            )
            calls.append((declaration_role_for_template(node.args[1].value), None))
    return calls


def _raw_torch_allocations(init_node):
    allocs = []
    for node in ast.walk(init_node):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "torch"
            and func.attr in ("zeros", "zeros_like", "empty", "ones", "full")
        ):
            allocs.append(func.attr)
    return allocs


class _FakeTensor:
    def __init__(self, shape, dtype, device):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.value = 0

    def fill_(self, value):
        self.value = value
        return self


class _FakeTorch:
    @staticmethod
    def zeros(shape, *, dtype=None, device=None):
        return _FakeTensor(shape, dtype, device)

    @staticmethod
    def full(shape, fill, *, dtype=None, device=None):
        tensor = _FakeTensor(shape, dtype, device)
        tensor.value = fill
        return tensor


def _load_planning_helper():
    tree = _parse_dfly2()
    helper = _function(tree, "_planning_template")
    module = ast.Module(body=[helper], type_ignores=[])
    ast.fix_missing_locations(module)
    calls = []

    def fake_declaration_tensor(examples, role, shape, dtype, device):
        calls.append((role, tuple(shape), dtype, device))
        key = (role, dtype, device)
        tensor = examples.get(key)
        if tensor is None:
            tensor = _FakeTensor(shape, dtype, device)
            examples[key] = tensor
        assert tensor.shape == tuple(shape)
        return tensor

    namespace = {
        "torch": _FakeTorch,
        "declaration_tensor": fake_declaration_tensor,
    }
    exec(compile(module, str(DFLY2_PATH), "exec"), namespace)
    return namespace["_planning_template"], calls


class DFly2TemplateDeclarationTests(unittest.TestCase):
    def test_helper_uses_shared_declarations_and_preserves_raw_fallback(self):
        helper, calls = _load_planning_helper()
        examples = {}

        indices = helper(
            examples, "dfly2.correction.window_indices", (2, 128), "int32", "cuda", fill=-1
        )
        self.assertEqual(indices.value, -1)
        self.assertEqual(indices.shape, (2, 128))
        self.assertEqual(calls, [("dfly2.correction.window_indices", (2, 128), "int32", "cuda")])
        self.assertEqual(
            set(examples), {("dfly2.correction.window_indices", "int32", "cuda")}
        )
        # Reusing the same role returns the same declaration storage and keeps its fill.
        again = helper(
            examples, "dfly2.correction.window_indices", (2, 128), "int32", "cuda", fill=-1
        )
        self.assertIs(again, indices)
        self.assertEqual(again.value, -1)
        self.assertEqual(len(calls), 2)

        plain = helper(examples, "dfly2.correction.tokens", (2,), "int64", "cuda")
        self.assertEqual(plain.value, 0)
        self.assertEqual(len(examples), 2)

        before = len(calls)
        raw_zero = helper(None, "unused", (4, 8), "bf16", "cuda")
        raw_fill = helper(None, "unused", (4, 8), "bf16", "cuda", fill=-1)
        self.assertEqual((raw_zero.shape, raw_zero.value), ((4, 8), 0))
        self.assertEqual((raw_fill.shape, raw_fill.value), ((4, 8), -1))
        self.assertEqual(len(calls), before)
        self.assertNotIn("unused", examples)

    def test_correction_and_draft_route_every_planning_template(self):
        tree = _parse_dfly2()
        correction = _class_init(tree, "PreparedDFly2Correction")
        draft = _class_init(tree, "PreparedDFly2Draft")

        correction_calls = _template_calls(correction)
        draft_calls = _template_calls(draft)
        self.assertEqual(tuple(role for role, _ in correction_calls), CORRECTION_ROLES)
        self.assertEqual(tuple(role for role, _ in draft_calls), DRAFT_ROLES)
        self.assertEqual(len(set(CORRECTION_ROLES + DRAFT_ROLES)), 23)
        self.assertEqual(
            [role for role, fill in correction_calls if fill == -1],
            ["dfly2.correction.window_indices", "dfly2.correction.index_indices"],
        )
        self.assertTrue(all(fill is None for _, fill in draft_calls))
        self.assertEqual(_raw_torch_allocations(correction), [])
        self.assertEqual(_raw_torch_allocations(draft), [])

        correction_args = {arg.arg: default for arg, default in zip(
            correction.args.kwonlyargs, correction.args.kw_defaults
        )}
        self.assertIn("examples", correction_args)
        self.assertIsInstance(correction_args["examples"], ast.Constant)
        self.assertIsNone(correction_args["examples"].value)
        draft_args = {
            arg.arg: default
            for arg, default in zip(draft.args.kwonlyargs, draft.args.kw_defaults)
        }
        self.assertIn("examples", draft_args)

        forwarded = [
            node for node in ast.walk(draft)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "PreparedDFly2Correction"
            and any(kw.arg == "examples" and isinstance(kw.value, ast.Name) and kw.value.id == "examples"
                    for kw in node.keywords)
        ]
        self.assertEqual(len(forwarded), 1)

    def test_bootstrap_keeps_passing_examples_to_dfly2_draft_factory(self):
        tree = ast.parse(BOOTSTRAP_PATH.read_text())
        factories = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "partial"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "PreparedDFly2Draft"
            and any(kw.arg == "examples" and isinstance(kw.value, ast.Name) and kw.value.id == "examples"
                    for kw in node.keywords)
        ]
        self.assertEqual(len(factories), 1)

    def test_default_geometry_template_bytes_match_claim(self):
        # DFly2 default target geometry at TP4 (hidden=5120, q_lora_rank=1280,
        # local_corr_inter=1280, local_heads=16, fused_rows=4368 non-MXFP8,
        # local_vocab=32320, index_topk=512); page_table adds 4*blocks bytes.
        hidden = 5120
        q_rank = 1280
        inter = 1280
        heads = 16
        head_dim = 512
        fused_rows = 4368
        vocab = 32320
        topk = 512
        correction_base = (
            8                         # tokens int64
            + 2 * hidden              # embedding bf16
            + 2 * hidden              # embedding_norm bf16
            + 2 * fused_rows          # e_proj bf16
            + 2 * inter               # swiglu bf16
            + 2 * q_rank              # q_low bf16
            + 2 * heads * head_dim    # q bf16
            + 2 * heads * head_dim    # attn_out bf16
            + 2 * hidden              # mlp_partial bf16
            + 2 * hidden              # reduced bf16
            + 128 * 4                 # window_indices int32
            + 4                       # window_lengths int32
            + topk * 4                # index_indices int32
            + 4                       # index_lengths int32
            + 64 * 4                  # angles fp32
            + 2 * vocab               # local_logits bf16
        )
        draft_base = (
            2 * hidden                # slot0_hidden bf16
            + 2 * hidden              # last_hidden bf16
            + 2 * (2 * hidden)        # mtp_fusion_input bf16
            + 2 * hidden              # mtp_fusion_output bf16
            + 6 * 2 * hidden          # h_norm bf16 (tokens = 6 * batch)
            + 6 * 2 * fused_rows      # h_proj bf16 (tokens = 6 * batch)
        )
        self.assertEqual(correction_base, 155_056)
        self.assertEqual(draft_base, 165_056)
        self.assertEqual(correction_base + draft_base, 320_112)
        self.assertEqual((correction_base + draft_base) * 32, 10_243_584)
        self.assertEqual((correction_base + draft_base) * 256, 81_948_672)
        # Per-graph batch=32 and batch=256 footprint in MiB (page table excluded).
        self.assertAlmostEqual(10_243_584 / (1 << 20), 9.7690, places=4)
        self.assertAlmostEqual(81_948_672 / (1 << 20), 78.1523, places=4)


if __name__ == "__main__":
    unittest.main()

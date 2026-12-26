# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks for DFly2 preparation-template packing into scratch.local_logits."""

from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
DFLY2_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "dfly2.py"
TEMPLATES_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "dfly2_templates.py"
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


templates_mod = _load_module("deepseek41_dfly2_templates_test", TEMPLATES_PATH)

BASELINE_GEOMETRY = {
    "batch": 256,
    "tokens": 1536,
    "hidden_size": 5120,
    "fused_rows": 4480,
    "local_corr_inter": 1280,
    "q_lora_rank": 1280,
    "local_heads": 16,
    "head_dim": 512,
    "local_vocab": 32320,
}
EXPECTED_SHAPES = {
    "slot0_tpl": (256, 5120),
    "last_hidden_tpl": (256, 5120),
    "mf_in_tpl": (256, 10240),
    "mf_out_tpl": (256, 5120),
    "h_norm_tpl": (1536, 5120),
    "h_proj_tpl": (1536, 4480),
    "emb_tpl": (256, 5120),
    "enorm_tpl": (256, 5120),
    "eproj_tpl": (256, 4480),
    "swiglu_tpl": (256, 1280),
    "qlow_tpl": (256, 1280),
    "q_tpl": (256, 16, 512),
    "out_tpl": (256, 16, 512),
    "partial_tpl": (256, 5120),
    "reduced_tpl": (256, 5120),
    "local_logits_tpl": (256, 32320),
}


class _FakeFlat:
    def __init__(self, base):
        self.base = base

    def __getitem__(self, key):
        assert isinstance(key, slice) and key.step in (None, 1)
        start = 0 if key.start is None else key.start
        stop = self.base.numel() if key.stop is None else min(key.stop, self.base.numel())
        assert 0 <= start <= stop <= self.base.numel()
        return _FakeView(self.base, start, stop - start)


class _FakeView:
    def __init__(self, base, start, numel):
        self.base = base
        self.start = start
        self.numel_value = numel

    def view(self, shape):
        shape = tuple(shape)
        assert math.prod(shape) == self.numel_value
        return _FakeTensor(self.base, shape, self.start, self.numel_value)


class _FakeDtype:
    def __init__(self, name):
        self.name = name

    def __str__(self):
        return f"torch.{self.name}"


class _FakeTensor:
    def __init__(
        self,
        base,
        shape,
        start=0,
        numel=None,
        *,
        dtype=None,
        contiguous=True,
    ):
        self._base = base
        self.shape = tuple(shape)
        self.dtype = dtype if dtype is not None else _FakeDtype("bfloat16")
        self.contiguous = contiguous
        self.start = start
        self._numel = math.prod(shape) if numel is None else numel

    def numel(self):
        return self._numel

    def is_contiguous(self):
        return self.contiguous

    def reshape(self, *args):
        assert len(args) == 1 and args[0] == -1
        return _FakeFlat(self)

    @classmethod
    def base(cls, shape, *, dtype="bfloat16", contiguous=True, numel=None):
        return cls(
            None,
            shape,
            dtype=_FakeDtype(dtype),
            contiguous=contiguous,
            numel=numel,
        )


class Dfly2PrepTemplatePlanTests(unittest.TestCase):
    def test_baseline_plan_is_disjoint_aligned_and_exact(self):
        available = 1536 * 32320
        plan = templates_mod.plan_dfly2_prep_templates(
            available_elements=available, **BASELINE_GEOMETRY
        )
        self.assertEqual(plan.shapes, EXPECTED_SHAPES)
        self.assertEqual(plan.required_elements, 40_812_544)
        self.assertEqual(plan.available_elements, 49_643_520)
        self.assertEqual(available - plan.required_elements, 8_830_976)
        self.assertTrue(plan.packed)
        self.assertEqual(plan.saved_bytes(), 81_625_088)
        self.assertEqual(plan.saved_bytes(), 2 * plan.required_elements)
        self.assertAlmostEqual(plan.saved_bytes() / (1024 * 1024), 77.844, places=2)
        ordered = sorted(plan.offsets.items(), key=lambda item: item[1])
        cursor = 0
        for role, offset in ordered:
            self.assertEqual(offset % templates_mod.TEMPLATE_ALIGNMENT_ELEMENTS, 0, role)
            self.assertGreaterEqual(offset, cursor, role)
            cursor = offset + math.prod(plan.shapes[role])
        self.assertLessEqual(cursor, plan.available_elements)

    def test_plan_falls_back_when_storage_is_smaller(self):
        small_available = (256 * 6 * 16192)  # e.g. world8 local vocabulary
        plan = templates_mod.plan_dfly2_prep_templates(
            available_elements=small_available, **BASELINE_GEOMETRY
        )
        self.assertFalse(plan.packed)
        self.assertEqual(plan.saved_bytes(), 0)
        self.assertIsNone(templates_mod.pack_dfly2_prep_templates(None, plan))
        base = _FakeTensor.base((1536, 32320))
        self.assertIsNone(templates_mod.pack_dfly2_prep_templates(base, plan))

    def test_packer_rejects_incompatible_live_storage(self):
        available = 1536 * 32320
        plan = templates_mod.plan_dfly2_prep_templates(
            available_elements=available, **BASELINE_GEOMETRY
        )
        self.assertIsNone(
            templates_mod.pack_dfly2_prep_templates(
                _FakeTensor.base((1536, 32320), dtype="float32"), plan
            )
        )
        self.assertIsNone(
            templates_mod.pack_dfly2_prep_templates(
                _FakeTensor.base((1536, 32320), contiguous=False), plan
            )
        )
        too_small = _FakeTensor.base((1536, 32320), numel=plan.required_elements - 1)
        self.assertTrue(plan.packed)
        self.assertIsNone(templates_mod.pack_dfly2_prep_templates(too_small, plan))

    def test_packer_returns_disjoint_typed_views_of_live_base(self):
        available = 1536 * 32320
        plan = templates_mod.plan_dfly2_prep_templates(
            available_elements=available, **BASELINE_GEOMETRY
        )
        base = _FakeTensor.base((1536, 32320))
        packed = templates_mod.pack_dfly2_prep_templates(base, plan)
        self.assertIsNotNone(packed)
        assert packed is not None
        self.assertEqual(set(packed), set(EXPECTED_SHAPES))
        intervals = []
        for role, tensor in packed.items():
            self.assertEqual(tensor.shape, EXPECTED_SHAPES[role])
            self.assertEqual(str(tensor.dtype), "torch.bfloat16")
            self.assertEqual(tensor.start, plan.offsets[role])
            numel = math.prod(tensor.shape)
            self.assertEqual(tensor.numel(), numel)
            intervals.append((tensor.start, tensor.start + numel, role))
        intervals.sort()
        for (left_start, left_end, left_role), (right_start, _right_end, right_role) in zip(
            intervals, intervals[1:]
        ):
            self.assertLessEqual(left_end, right_start, f"{left_role} overlaps {right_role}")

    def test_declaration_role_split_matches_b6_19_pr151(self):
        mapping = templates_mod.DECLARATION_ROLE_BY_PACKED_ROLE
        self.assertEqual(len(mapping), 16)
        self.assertEqual(set(mapping), set(EXPECTED_SHAPES))
        small = templates_mod.SMALL_DECLARATION_ROLES
        self.assertEqual(len(small), 7)
        self.assertEqual(len(set(small)), 7)
        self.assertFalse(set(small) & set(mapping.values()))
        self.assertEqual(set(mapping.values()) | set(small), {
            "dfly2.draft.slot0_hidden", "dfly2.draft.last_hidden",
            "dfly2.draft.mtp_fusion_input", "dfly2.draft.mtp_fusion_output",
            "dfly2.draft.h_norm", "dfly2.draft.h_proj",
            "dfly2.correction.tokens", "dfly2.correction.embedding",
            "dfly2.correction.embedding_norm", "dfly2.correction.e_proj",
            "dfly2.correction.swiglu", "dfly2.correction.q_low",
            "dfly2.correction.q", "dfly2.correction.attn_out",
            "dfly2.correction.mlp_partial", "dfly2.correction.reduced",
            "dfly2.correction.window_indices", "dfly2.correction.window_lengths",
            "dfly2.correction.index_indices", "dfly2.correction.index_lengths",
            "dfly2.correction.page_table", "dfly2.correction.angles",
            "dfly2.correction.local_logits",
        })
        self.assertEqual(templates_mod.declaration_role_for_template("emb_tpl"), "dfly2.correction.embedding")
        with self.assertRaises(ValueError):
            templates_mod.declaration_role_for_template("tokens")

    def test_plan_validates_arguments(self):
        with self.assertRaises(ValueError):
            templates_mod.plan_dfly2_prep_templates(
                available_elements=0, **{**BASELINE_GEOMETRY, "batch": 0}
            )
        with self.assertRaises(ValueError):
            templates_mod.plan_dfly2_prep_templates(
                available_elements=-1, **BASELINE_GEOMETRY
            )
        with self.assertRaises(ValueError):
            templates_mod.plan_dfly2_prep_templates(
                available_elements=1,
                **{**BASELINE_GEOMETRY, "alignment_elements": 0},
            )
        plan = templates_mod.plan_dfly2_prep_templates(
            available_elements=1536 * 32320, **BASELINE_GEOMETRY
        )
        with self.assertRaises(ValueError):
            plan.saved_bytes(0)


class Dfly2WiringStaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = DFLY2_PATH.read_text()
        cls.tree = ast.parse(cls.source)
        cls.classes = {
            node.name: node
            for node in cls.tree.body
            if isinstance(node, ast.ClassDef)
        }

    def _method(self, class_name, method_name):
        for node in self.classes[class_name].body:
            if isinstance(node, ast.FunctionDef) and node.name == method_name:
                return node
        self.fail(f"missing {class_name}.{method_name}")

    def _prep_template_roles(self, method):
        roles = set()
        for node in ast.walk(method):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id == "_prep_template":
                self.assertGreaterEqual(len(node.args), 2)
                role = node.args[1]
                self.assertIsInstance(role, ast.Constant)
                roles.add(role.value)
        return roles

    def test_all_sixteen_templates_use_packed_helper(self):
        draft_roles = self._prep_template_roles(
            self._method("PreparedDFly2Draft", "__init__")
        )
        correction_roles = self._prep_template_roles(
            self._method("PreparedDFly2Correction", "__init__")
        )
        self.assertEqual(
            draft_roles,
            {
                "slot0_tpl",
                "last_hidden_tpl",
                "mf_in_tpl",
                "mf_out_tpl",
                "h_norm_tpl",
                "h_proj_tpl",
            },
        )
        self.assertEqual(
            correction_roles,
            {
                "emb_tpl",
                "enorm_tpl",
                "eproj_tpl",
                "swiglu_tpl",
                "qlow_tpl",
                "q_tpl",
                "out_tpl",
                "partial_tpl",
                "reduced_tpl",
                "local_logits_tpl",
            },
        )
        self.assertEqual(draft_roles | correction_roles, set(EXPECTED_SHAPES))

    def test_draft_plans_and_packs_local_logits_and_passes_templates(self):
        draft = self._method("PreparedDFly2Draft", "__init__")
        calls = [
            node
            for node in ast.walk(draft)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
        ]
        names = {call.func.id for call in calls}
        self.assertIn("plan_dfly2_prep_templates", names)
        self.assertIn("pack_dfly2_prep_templates", names)
        for call in calls:
            if call.func.id == "pack_dfly2_prep_templates":
                self.assertEqual(len(call.args), 2)
                self.assertEqual(call.args[0].id, "local_logits")
                self.assertEqual(call.args[1].id, "template_plan")
        recursive = [
            node
            for node in ast.walk(draft)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "PreparedDFly2Correction"
        ]
        self.assertEqual(len(recursive), 1)
        templates_kwarg = [kw for kw in recursive[0].keywords if kw.arg == "templates"]
        self.assertEqual(len(templates_kwarg), 1)
        self.assertEqual(templates_kwarg[0].value.id, "templates")

    def test_correction_accepts_templates_and_fallback_is_bf16_zeros(self):
        correction = self._method("PreparedDFly2Correction", "__init__")
        self.assertIn("templates", [arg.arg for arg in correction.args.kwonlyargs])
        helper = None
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "_prep_template":
                helper = node
                break
        self.assertIsNotNone(helper)
        assert helper is not None
        self.assertEqual([arg.arg for arg in helper.args.args], ["templates", "role", "shape", "device"])
        fallback_zero = False
        for node in ast.walk(helper):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                    if node.func.attr == "zeros":
                        kws = {kw.arg: kw.value for kw in node.keywords}
                        dtype = kws.get("dtype")
                        if (
                            isinstance(dtype, ast.Attribute)
                            and isinstance(dtype.value, ast.Name)
                            and dtype.value.id == "torch"
                            and dtype.attr == "bfloat16"
                        ):
                            fallback_zero = True
        self.assertTrue(fallback_zero, "fallback must allocate BF16 torch.zeros")

    def test_no_removed_bf16_template_zeros_remain_in_init_methods(self):
        removed = {
            "slot0_tpl",
            "last_hidden_tpl",
            "mf_in_tpl",
            "mf_out_tpl",
            "h_norm_tpl",
            "h_proj_tpl",
            "emb_tpl",
            "enorm_tpl",
            "eproj_tpl",
            "swiglu_tpl",
            "qlow_tpl",
            "q_tpl",
            "out_tpl",
            "partial_tpl",
            "reduced_tpl",
            "local_logits_tpl",
        }
        for class_name in ("PreparedDFly2Draft", "PreparedDFly2Correction"):
            method = self._method(class_name, "__init__")
            for node in ast.walk(method):
                if not isinstance(node, ast.Assign):
                    continue
                targets = [
                    target.id for target in node.targets if isinstance(target, ast.Name)
                ]
                if not any(target in removed for target in targets):
                    continue
                value = node.value
                if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute):
                    if value.func.attr in ("zeros", "zeros_like"):
                        self.fail(f"{class_name} still allocates a packed template: {targets}")


if __name__ == "__main__":
    unittest.main()

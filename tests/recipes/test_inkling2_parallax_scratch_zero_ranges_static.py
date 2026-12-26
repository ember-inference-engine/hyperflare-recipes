# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs for Inkling-2 Parallax shared-scratch zero-range export."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = REPO_ROOT / "hyperflare_recipes/recipes/inkling2_parallax/scratch_zero.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/inkling2_parallax/bootstrap.py"
DECODER_PATH = REPO_ROOT / "hyperflare_recipes/recipes/inkling2_parallax/decoder.py"
SM103_PATH = REPO_ROOT / "hyperflare_recipes/recipes/inkling2_parallax/sm103_blocks.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location(
        "_inkling2_parallax_scratch_zero", HELPER_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_helper = _load_helper()


class _Tensor:
    def __init__(self, address: int, nbytes: int):
        self._address = address
        self.nbytes = nbytes

    def data_ptr(self) -> int:
        return self._address


def _scratch(*, include_optional=True, base=0x100000):
    values = {}
    names = list(_helper.REQUIRED_ZERO_ROLES)
    if include_optional:
        names += list(_helper.SM103_OPTIONAL_ZERO_ROLES)
    for index, name in enumerate(names):
        values[name] = _Tensor(base + index * 0x1000, 16)
    sentinel_index = len(names)
    for offset, name in enumerate(
        _helper.EXCLUDED_SENTINEL_ROLES + _helper.EXCLUDED_NONZERO_ROLES
    ):
        values[name] = _Tensor(base + (sentinel_index + offset) * 0x1000, 16)
    return values


class RoleTests(unittest.TestCase):
    def test_roles_and_exclusions(self):
        self.assertEqual(
            _helper.DECODER_ZERO_ROLES,
            (
                "moe_route_scratch",
                "moe_hbm_active_count",
                "moe_cold_active_count",
                "moe_pred_count",
                "moe_pred_scratch",
                "moe_delta_count",
                "moe_grace_cold_rt_off",
            ),
        )
        self.assertEqual(
            _helper.SM103_ZERO_ROLES,
            ("sub_seq_idx", "sub_cu_q", "sub_seq_len", "mxfp8_asf"),
        )
        self.assertEqual(
            _helper.SM103_OPTIONAL_ZERO_ROLES, ("auxiliary_tail_qstart",)
        )
        self.assertEqual(
            _helper.EXCLUDED_SENTINEL_ROLES, ("moe_pred_slot_map",)
        )
        self.assertEqual(_helper.EXCLUDED_NONZERO_ROLES, ("ones_gain",))
        selected = set(_helper.REQUIRED_ZERO_ROLES) | set(
            _helper.SM103_OPTIONAL_ZERO_ROLES
        )
        excluded = set(_helper.EXCLUDED_SENTINEL_ROLES) | set(
            _helper.EXCLUDED_NONZERO_ROLES
        )
        self.assertTrue(selected.isdisjoint(excluded))
        self.assertEqual(len(selected), len(_helper.REQUIRED_ZERO_ROLES) + 1)
        self.assertNotIn("moe_pred_slot_map", _helper.REQUIRED_ZERO_ROLES)
        self.assertNotIn("ones_gain", _helper.REQUIRED_ZERO_ROLES)

    def test_selection_order_and_sentinel_exclusion(self):
        scratch = _scratch()
        selected = _helper.scratch_zero_tensors(scratch)
        self.assertEqual(
            selected,
            tuple(scratch[name] for name in _helper.REQUIRED_ZERO_ROLES)
            + (scratch["auxiliary_tail_qstart"],),
        )
        self.assertNotIn(scratch["moe_pred_slot_map"], selected)
        self.assertNotIn(scratch["ones_gain"], selected)
        self.assertTrue(
            all(tensor is not scratch["moe_pred_slot_map"] for tensor in selected)
        )

    def test_optional_auxiliary_tail_is_conditional(self):
        scratch = _scratch(include_optional=False)
        selected = _helper.scratch_zero_tensors(scratch)
        self.assertEqual(
            selected,
            tuple(scratch[name] for name in _helper.REQUIRED_ZERO_ROLES),
        )

    def test_missing_none_invalid_and_alias_fail_closed(self):
        for name in _helper.REQUIRED_ZERO_ROLES:
            scratch = _scratch()
            del scratch[name]
            with self.assertRaises(ValueError, msg=name):
                _helper.scratch_zero_tensors(scratch)
        for name in _helper.EXCLUDED_SENTINEL_ROLES + _helper.EXCLUDED_NONZERO_ROLES:
            scratch = _scratch()
            del scratch[name]
            with self.assertRaises(ValueError, msg=name):
                _helper.scratch_zero_tensors(scratch)
        scratch = _scratch()
        scratch["mxfp8_asf"] = None
        with self.assertRaises(ValueError):
            _helper.scratch_zero_tensors(scratch)
        scratch = _scratch()
        scratch["mxfp8_asf"] = object()
        with self.assertRaises(TypeError):
            _helper.scratch_zero_tensors(scratch)
        scratch = _scratch()
        scratch["mxfp8_asf"] = _Tensor(0, 16)
        with self.assertRaises(ValueError):
            _helper.scratch_zero_tensors(scratch)
        scratch = _scratch()
        scratch["mxfp8_asf"] = _Tensor(1, 0)
        with self.assertRaises(ValueError):
            _helper.scratch_zero_tensors(scratch)
        scratch = _scratch()
        scratch["auxiliary_tail_qstart"] = None
        with self.assertRaises(ValueError):
            _helper.scratch_zero_tensors(scratch)
        scratch = _scratch()
        scratch["moe_route_scratch"] = _Tensor(0x200000, 1024)
        scratch["moe_pred_scratch"] = _Tensor(0x200100, 128)
        with self.assertRaises(ValueError):
            _helper.scratch_zero_tensors(scratch)
        scratch = _scratch()
        scratch["mxfp8_asf"] = scratch["moe_pred_slot_map"]
        with self.assertRaises(ValueError):
            _helper.scratch_zero_tensors(scratch)
        scratch = _scratch()
        scratch["moe_pred_slot_map"] = scratch["sub_cu_q"]
        with self.assertRaises(ValueError):
            _helper.scratch_zero_tensors(scratch)
        with self.assertRaises(TypeError):
            _helper.scratch_zero_tensors([])


class ByteWitnessTests(unittest.TestCase):
    def test_default_parallax_geometry(self):
        # Default PreparationConfig: max_tokens=24576, Small text args.
        self.assertEqual(
            _helper.scratch_zero_bytes(
                max_tokens=24576,
                experts=384,
                hidden=4608,
                heads=48,
                head_dim=128,
            ),
            4_740_920,
        )
        self.assertEqual(
            _helper.scratch_zero_bytes(
                max_tokens=24576,
                experts=384,
                hidden=4608,
                heads=48,
                head_dim=128,
                include_auxiliary_tail_qstart=False,
            ),
            4_740_912,
        )
        self.assertEqual(4_388 + 4 * 384, 5_924)
        self.assertEqual(
            4 * 4_096 + 8 + 4 + 192 * 48 * 512 + 8, 4_734_996
        )
        self.assertEqual(5_924 + 4_734_996, 4_740_920)

    def test_formula_tracks_geometry(self):
        expected = (
            4_388
            + 4 * 384
            + 4 * 4096
            + 8
            + 4
            + (4096 // 128) * 48 * 512
            + 8
        )
        self.assertEqual(
            _helper.scratch_zero_bytes(
                max_tokens=4096,
                experts=384,
                hidden=4608,
                heads=48,
                head_dim=128,
            ),
            expected,
        )
        self.assertEqual(expected, 808_760)

    def test_bad_arguments_raise(self):
        base = dict(
            max_tokens=24576,
            experts=384,
            hidden=4608,
            heads=48,
            head_dim=128,
        )
        for name in ("max_tokens", "experts", "hidden", "heads", "head_dim"):
            for value in (-1, 0, True, 1.5):
                kwargs = dict(base, **{name: value})
                with self.assertRaises(ValueError, msg=f"{name}={value!r}"):
                    _helper.scratch_zero_bytes(**kwargs)
        with self.assertRaises(ValueError):
            _helper.scratch_zero_bytes(
                **base, include_auxiliary_tail_qstart=1
            )


class SourceWiringTests(unittest.TestCase):
    def test_helper_is_pure_stdlib(self):
        tree = ast.parse(HELPER_PATH.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertEqual([alias.name for alias in node.names], ["__future__"])
            elif isinstance(node, ast.ImportFrom):
                self.assertIn(
                    node.module, ("__future__", "collections.abc")
                )
        self.assertFalse(
            any(
                isinstance(node, ast.Name) and node.id == "torch"
                for node in ast.walk(tree)
            )
        )

    def test_decoder_and_sm103_sources_match_roles(self):
        decoder = DECODER_PATH.read_text()
        sm103 = SM103_PATH.read_text()
        for snippet in (
            '"moe_route_scratch": torch.zeros((1060,), dtype=torch.int32, device=device)',
            '"moe_hbm_active_count": torch.zeros((1,), dtype=torch.int32, device=device)',
            '"moe_cold_active_count": torch.zeros((1,), dtype=torch.int32, device=device)',
            '"moe_pred_count": torch.zeros((1,), dtype=torch.int32, device=device)',
            '"moe_pred_scratch": torch.zeros((32,), dtype=torch.int32, device=device)',
            '"moe_delta_count": torch.zeros((1,), dtype=torch.int32, device=device)',
            '"moe_grace_cold_rt_off": torch.zeros((E + 1,), dtype=torch.int32, device=device)',
            '"moe_pred_slot_map": torch.full((E,), -1, dtype=torch.int32, device=device)',
        ):
            self.assertIn(snippet, decoder)
        for snippet in (
            "PREFILL_ATTN_SUBCHUNK = 4096",
            '"sub_seq_idx": persistent_zeros((q_rel_tokens,), torch.int32, device)',
            '"sub_cu_q": torch.zeros((2,), dtype=torch.int32, device=device)',
            '"sub_seq_len": torch.zeros((1,), dtype=torch.int32, device=device)',
            '"mxfp8_asf": torch.zeros((max_sf_bytes,), dtype=torch.uint8, device=device)',
            '"auxiliary_tail_qstart"] = persistent_zeros((2,), torch.int32, device)',
            "max_k_mxfp8 = max(int(text.hidden), H * D)",
            "max_sf_bytes = triton.cdiv(max_tokens, 128) * triton.cdiv(max_k_mxfp8 // 32, 4) * 512",
            '"ones_gain": persistent_empty((D,), torch.bfloat16, device).fill_(1.0)',
            "if max_tokens > aux_tail_tokens and global_stages:",
        ):
            self.assertIn(snippet, sm103)
        self.assertIn("PREFILL_ATTN_SUBCHUNK = 4096", sm103)
        self.assertEqual(_helper.PREFILL_ATTN_SUBCHUNK, 4096)

    def test_bootstrap_appends_after_prepared_model_without_editing_base_export(self):
        source = BOOTSTRAP_PATH.read_text()
        tree = ast.parse(source)
        prepare = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare_single_gpu"
        )
        prepared_assign = None
        extension = None
        for node in ast.walk(prepare):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "prepared"
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "PreparedModel"
            ):
                prepared_assign = node
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Attribute)
                and isinstance(node.targets[0].value, ast.Name)
                and node.targets[0].value.id == "prepared"
                and node.targets[0].attr == "export_zero_ranges"
            ):
                extension = node
        self.assertIsNotNone(prepared_assign)
        self.assertIsNotNone(extension)
        self.assertGreater(extension.lineno, prepared_assign.lineno)
        rhs = ast.get_source_segment(source, extension.value)
        self.assertIn("storage_ranges(scratch_zero_tensors(shared_scratch))", rhs)
        self.assertIn("*prepared.export_zero_ranges", rhs)
        # B6-85/PR #394 + B6-121/PR #545 own the base export_zero_ranges keyword hunk.
        self.assertIn("*completion_zero_ranges(completion)", source)
        self.assertIn("vision_state, shared_scratch, proposal_confidence", source)
        imports = [
            node
            for node in ast.walk(prepare)
            if isinstance(node, ast.ImportFrom)
        ]
        self.assertTrue(
            any(
                node.level == 1
                and node.module == "scratch_zero"
                and [a.name for a in node.names] == ["scratch_zero_tensors"]
                for node in imports
            )
        )
        self.assertTrue(
            any(
                node.level == 0
                and node.module == "ignition.preparation.disposable"
                and [a.name for a in node.names] == ["storage_ranges"]
                for node in imports
            )
        )


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for packed-capacity-capped split verify target widths."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "bootstrap.py"
PACKED_SPEC_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "packed_speculation.py"
LIMITS_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "split_verify_limits.py"


def _load_geometry_helper():
    tree = ast.parse(BOOTSTRAP_PATH.read_text(encoding="utf-8"), filename=str(BOOTSTRAP_PATH))
    names = {"_packed_proposal_depth", "_split_verify_target_geometry"}
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected} == names
    module = ast.Module(body=selected, type_ignores=[])
    namespace: dict[str, object] = {}
    exec(compile(module, str(BOOTSTRAP_PATH), "exec"), namespace)
    return namespace["_split_verify_target_geometry"]


def _load_limits():
    spec = importlib.util.spec_from_file_location("split_verify_limits_target_test", LIMITS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestSplitVerifyTargetWidthStatic(unittest.TestCase):
    def test_width_is_bounded_by_packed_token_capacity(self):
        geometry = _load_geometry_helper()
        common = {
            "logical_width": 6,
            "split_drafts": 5,
            "sa_extension_depth": 10,
            "is_dfly2": False,
            "can_reuse_fused": False,
        }
        for packed in range(7, 17):
            for batch in (1, 2, 4, 8, 16):
                if packed < batch:
                    continue
                width, sa_depth = geometry(batch, packed, **common)
                self.assertEqual(width, min(16, packed))
                self.assertEqual(sa_depth, width - 6)
                self.assertTrue(batch <= packed <= batch * width)
                self.assertGreaterEqual(width, 7)
                self.assertLessEqual(sa_depth, 10)
        # Full published width is retained once the packed budget covers it.
        for packed in (16, 17, 48, 512, 1536):
            self.assertEqual(geometry(8, packed, **common), (16, 10))
        # Without SA extension the existing parity rule is unchanged.
        no_sa = {**common, "sa_extension_depth": 0}
        self.assertEqual(geometry(2, 12, **no_sa), (6, 0))
        self.assertEqual(geometry(1, 4, **no_sa), (4, 0))
        # DFly2 follows the same packed-budget cap.
        dfly = {**common, "logical_width": 5, "split_drafts": 4, "is_dfly2": True}
        self.assertEqual(geometry(1, 9, **dfly), (9, 4))
        self.assertEqual(geometry(1, 15, **dfly), (15, 10))

    def test_v040_fixture_wide_and_narrow_slot_savings(self):
        geometry = _load_geometry_helper()
        common = {
            "logical_width": 6,
            "split_drafts": 5,
            "sa_extension_depth": 10,
            "is_dfly2": False,
            "can_reuse_fused": False,
        }
        wide_shapes = (
            (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 16),
            (2, 4), (2, 5), (2, 6), (2, 8), (2, 10), (2, 12), (2, 32),
            (4, 6), (4, 8), (4, 10), (4, 12), (4, 16), (4, 20), (4, 24), (4, 40), (4, 64),
            (6, 12), (6, 16), (6, 20), (6, 24), (6, 32), (6, 36), (6, 64), (6, 96),
            (8, 12), (8, 16), (8, 20), (8, 24), (8, 32), (8, 39), (8, 48), (8, 80), (8, 128),
            (16, 24), (16, 32), (16, 39), (16, 48), (16, 64), (16, 78), (16, 96), (16, 160), (16, 256),
            (32, 48), (32, 64), (32, 78), (32, 96), (32, 128), (32, 157), (32, 192), (32, 320), (32, 512),
            (64, 96), (64, 128), (64, 157), (64, 192), (64, 256), (64, 314), (64, 384), (64, 624), (64, 1024),
            (128, 192), (128, 256), (128, 314), (128, 384), (128, 512), (128, 627), (128, 768), (128, 1536),
            (256, 384), (256, 512), (256, 768), (256, 1024), (256, 1536),
        )
        expected_trimmed = {
            (2, 8): (8, 2),
            (2, 10): (10, 4),
            (2, 12): (12, 6),
            (4, 8): (8, 2),
            (4, 10): (10, 4),
            (4, 12): (12, 6),
            (6, 12): (12, 6),
            (8, 12): (12, 6),
        }

        def expected_width(batch: int, packed: int) -> tuple[int, int]:
            if packed <= 6:
                return (6 if batch > 1 else min(5, packed - 1) + 1), 0
            width = min(16, packed)
            return width, width - 6

        widths = []
        for batch, packed in wide_shapes:
            result = geometry(batch, packed, **common)
            self.assertEqual(result, expected_trimmed.get((batch, packed), expected_width(batch, packed)))
            width, sa_depth = result
            self.assertEqual(sa_depth > 0, packed > 6)
            self.assertTrue(batch <= packed <= batch * width)
            widths.append(width)
        # #15 used 1164 wide slots; trimming the eight P in 7..15 shapes saves 44.
        self.assertEqual(sum(widths), 1120)

        narrow_shapes = (
            (1, 2), (1, 3), (1, 4), (1, 6), (1, 16),
            (2, 4), (2, 5), (2, 7), (2, 9), (2, 12), (2, 32),
            (4, 12), (4, 16), (4, 24), (4, 40), (4, 64),
            (6, 12), (6, 16), (6, 24), (6, 36), (6, 64), (6, 96),
            (8, 16), (8, 24), (8, 32), (8, 48), (8, 80), (8, 128),
            (16, 32), (16, 48), (16, 64), (16, 96), (16, 160), (16, 256),
            (32, 64), (32, 96), (32, 128), (32, 192), (32, 320), (32, 512),
        )
        narrow_expected = {
            (2, 7): (7, 1),
            (2, 9): (9, 3),
            (2, 12): (12, 6),
            (4, 12): (12, 6),
            (6, 12): (12, 6),
        }
        narrow_widths = []
        for batch, packed in narrow_shapes:
            result = geometry(batch, packed, **common)
            if (batch, packed) in narrow_expected:
                self.assertEqual(result, narrow_expected[(batch, packed)])
            else:
                self.assertEqual(result, expected_width(batch, packed))
            width, sa_depth = result
            self.assertEqual(sa_depth > 0, packed > 6)
            self.assertTrue(batch <= packed <= batch * width)
            narrow_widths.append(width)
        self.assertEqual(sum(narrow_widths), 543)

    def test_v040_fixture_cp4_slot_savings(self):
        geometry = _load_geometry_helper()
        common = {
            "logical_width": 6,
            "split_drafts": 5,
            "sa_extension_depth": 10,
            "is_dfly2": False,
            "can_reuse_fused": False,
        }
        cp4_shapes = (
            (1, 2), (1, 3), (1, 4), (1, 6), (1, 16),
            (2, 4), (2, 5), (2, 7), (2, 9), (2, 12), (2, 32),
            (4, 12), (4, 16), (4, 24), (4, 40), (4, 64),
        )
        expected_trimmed = {
            (2, 7): (7, 1),
            (2, 9): (9, 3),
            (2, 12): (12, 6),
            (4, 12): (12, 6),
        }
        widths = []
        for batch, packed in cp4_shapes:
            width, sa_depth = geometry(batch, packed, **common)
            if (batch, packed) in expected_trimmed:
                self.assertEqual((width, sa_depth), expected_trimmed[(batch, packed)])
            else:
                expected_width = (
                    (6 if batch > 1 else min(5, packed - 1) + 1) if packed <= 6
                    else min(16, packed)
                )
                self.assertEqual(width, expected_width)
            self.assertEqual(sa_depth > 0, packed > 6)
            self.assertTrue(batch <= packed <= batch * width)
            widths.append(width)
        # CP4/DCP4 adds 4 trimmed graph instances (3 new shapes over narrow) and
        # drops 24 width slots from the #15 layout (187 -> 163).
        self.assertEqual(sum(widths), 163)

    def test_sa_limit_domain_stays_published_while_target_is_trimmed(self):
        limits = _load_limits()
        for width, depth in ((7, 1), (8, 2), (9, 3), (10, 4), (12, 6), (16, 10)):
            geometry = limits.split_verify_limit_geometry(
                proposal_width=6,
                target_width=width,
                reported_verification_width=16,
                sa_extension_depth=depth,
            )
            self.assertEqual(geometry.published_width, 16)
            self.assertTrue(geometry.clamp_limits)
            self.assertTrue(geometry.accepts_host_limit(16))
            self.assertFalse(geometry.accepts_host_limit(17))
            self.assertEqual(geometry.allocation_limit(16), 6)
        with self.assertRaises(ValueError):
            limits.split_verify_limit_geometry(
                proposal_width=6,
                target_width=12,
                reported_verification_width=16,
                sa_extension_depth=10,
            )

    def test_packed_speculation_uses_trimmed_sa_depth_and_shared_stride(self):
        reactor = PACKED_SPEC_PATH.read_text(encoding="utf-8")
        self.assertIn("SA_EXT_STRIDE: tl.constexpr,", reactor)
        self.assertIn("row_i64 * SA_EXT_STRIDE + c", reactor)
        self.assertIn("SA_EXT_STRIDE=int(self.sa_extension_drafts.stride(0)),", reactor)
        self.assertIn("sa_ext_d = t.width - proposal_width", reactor)
        self.assertIn(
            "SA-extended split verify target width ({t.width}) must lie in ",
            reactor,
        )
        self.assertIn(
            "self.sa_extension_drafts[:batch, :sa_ext_d].to(torch.int64)",
            reactor,
        )
        # The bootstrap target round advertises the full catalog width while the
        # verifier graph name and host width stay unchanged.
        bootstrap = BOOTSTRAP_PATH.read_text(encoding="utf-8")
        self.assertIn("target = PreparedParallelDraftRound(speculation, batch, eff_width, target_name,", bootstrap)
        self.assertIn("reported_verification_width=verify_width,", bootstrap)
        self.assertIn("target_kwargs = {\"probabilistic_drafts\": split_drafts} if graph_sa_ext_d > 0 else {}", bootstrap)

    def test_verify_inputs_bind_sa_only_for_sa_extended_graphs(self):
        bootstrap = BOOTSTRAP_PATH.read_text(encoding="utf-8")
        self.assertIn(
            "base_verify_inputs = (*packed_inputs, \"packed_grammar_mask\") if packed_grammar_mask else packed_inputs",
            bootstrap,
        )
        self.assertIn(
            "verify_inputs_with_sa = (\n"
            "            (*base_verify_inputs, \"sa_extension_drafts\", \"sa_extension_lengths\")\n"
            "            if sa_ext_d > 0\n"
            "            else base_verify_inputs\n"
            "        )",
            bootstrap,
        )
        self.assertIn(
            "verify_inputs = verify_inputs_with_sa if graph_sa_ext_d > 0 else base_verify_inputs",
            bootstrap,
        )
        # A P <= W graph has graph_sa_ext_d == 0 and omits SA inputs; a P > W
        # graph keeps the catalog-wide SA buffer bindings.
        self.assertNotIn("if sa_ext_d > 0:\n            verify_inputs =", bootstrap)


if __name__ == "__main__":
    unittest.main()

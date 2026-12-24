# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for split-verification target width with SA extension."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "bootstrap.py"


def _load_geometry_helper():
    """Extract the pure helpers from bootstrap.py without importing torch."""
    tree = ast.parse(BOOTSTRAP_PATH.read_text(encoding="utf-8"), filename=str(BOOTSTRAP_PATH))
    names = {"_packed_proposal_depth", "_split_verify_target_geometry"}
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected} == names
    module = ast.Module(body=selected, type_ignores=[])
    namespace: dict[str, object] = {}
    exec(compile(module, str(BOOTSTRAP_PATH), "exec"), namespace)
    return namespace["_split_verify_target_geometry"]


class TestSplitVerifySAWidthStatic(unittest.TestCase):
    def test_target_width_policy_matrix(self):
        geometry = _load_geometry_helper()
        common = {
            "logical_width": 6,
            "split_drafts": 5,
            "sa_extension_depth": 10,
            "is_dfly2": False,
            "can_reuse_fused": False,
        }

        # Packed capacities at or below the proposal width cannot grant SA tail tokens.
        for batch, packed, expected_width in ((1, 2, 2), (1, 3, 3), (1, 4, 4), (1, 6, 6), (2, 4, 6), (2, 5, 6)):
            self.assertEqual(geometry(batch, packed, **common), (expected_width, 0))
            self.assertEqual(geometry(batch, packed, **{**common, "sa_extension_depth": 0}), (expected_width, 0))

        # Capacities above the proposal width cap the target row width at the
        # packed budget and trim the SA depth to match.
        self.assertEqual(geometry(1, 7, **common), (7, 1))
        self.assertEqual(geometry(1, 16, **common), (16, 10))
        self.assertEqual(geometry(2, 7, **common), (7, 1))
        self.assertEqual(geometry(2, 12, **common), (12, 6))
        self.assertEqual(geometry(8, 48, **common), (16, 10))
        self.assertEqual(geometry(32, 512, **common), (16, 10))

        # Without global SA extension, batched targets keep the proposal row stride and
        # batch-one targets narrow to their packed capacity.
        no_sa = {**common, "sa_extension_depth": 0}
        self.assertEqual(geometry(1, 2, **no_sa), (2, 0))
        self.assertEqual(geometry(2, 4, **no_sa), (6, 0))
        self.assertEqual(geometry(2, 12, **no_sa), (6, 0))
        self.assertEqual(geometry(2, 4, **{**no_sa, "can_reuse_fused": True}), (4, 0))

        # DFly2 keeps its configured split draft width on unextended batch-one targets.
        dfly = {**common, "logical_width": 5, "split_drafts": 4, "is_dfly2": True}
        self.assertEqual(geometry(1, 3, **dfly), (5, 0))
        self.assertEqual(geometry(1, 9, **dfly), (9, 4))

    def test_v040_narrow_profile_width_slots_drop_impossible_sa_padding(self):
        geometry = _load_geometry_helper()
        profile_shapes = (
            (1, 2), (1, 3), (1, 4), (1, 6), (1, 16),
            (2, 4), (2, 5), (2, 7), (2, 9), (2, 12), (2, 32),
            (4, 12), (4, 16), (4, 24), (4, 40), (4, 64),
            (6, 12), (6, 16), (6, 24), (6, 36), (6, 64), (6, 96),
            (8, 16), (8, 24), (8, 32), (8, 48), (8, 80), (8, 128),
            (16, 32), (16, 48), (16, 64), (16, 96), (16, 160), (16, 256),
            (32, 64), (32, 96), (32, 128), (32, 192), (32, 320), (32, 512),
        )
        widths = []
        for batch, packed in profile_shapes:
            width, sa_depth = geometry(
                batch,
                packed,
                logical_width=6,
                split_drafts=5,
                sa_extension_depth=10,
                is_dfly2=False,
                can_reuse_fused=False,
            )
            self.assertTrue(batch <= packed <= batch * width)
            self.assertLessEqual(width, 16)
            self.assertEqual(sa_depth > 0, packed > 6)
            widths.append(width)
        # #15 reduced the 40 * 16 = 640 width slots to 571; capping rows by packed
        # capacity trims the five P in 7..15 shapes to 543 total slots.
        self.assertEqual(sum(widths), 543)

    def test_catalog_wiring_uses_per_graph_sa_geometry(self):
        source = BOOTSTRAP_PATH.read_text(encoding="utf-8")
        self.assertIn("eff_width, graph_sa_ext_d = _split_verify_target_geometry(", source)
        self.assertIn('target_kwargs = {"probabilistic_drafts": split_drafts} if graph_sa_ext_d > 0 else {}', source)
        self.assertIn("if graph_sa_ext_d > 0", source)
        self.assertIn(
            'verify_name = f"{name_prefix}packed-verify{batch}x{verify_width}-drafts{split_drafts}-tokens{packed_tokens}"',
            source,
        )
        self.assertIn(
            'add(verify_name, verify_forward, "speculative", batch, verify_width, verify_inputs,',
            source,
        )


if __name__ == "__main__":
    unittest.main()

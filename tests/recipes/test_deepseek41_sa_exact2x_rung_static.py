# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for exact-2x SA split-verify midpoint rungs."""

from __future__ import annotations

import ast
from fractions import Fraction
from math import isqrt
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "config.py"


def _load_sa_extension_helpers():
    tree = ast.parse(CONFIG_PATH.read_text(encoding="utf-8"), filename=str(CONFIG_PATH))
    names = {
        "_narrow_aligned_midpoint",
        "sa_extended_split_packed_shapes",
    }
    constants = {
        "_SA_INTERMEDIATE_RUNG_MIN_DELTA",
        "_MAX_SPLIT_VERIFY_RUNGS_PER_BATCH",
    }
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in constants
            for target in node.targets
        ):
            selected.append(node)
    assert {node.name for node in selected if isinstance(node, ast.FunctionDef)} == names
    assert sum(1 for node in selected if isinstance(node, ast.Assign)) == len(constants)
    namespace: dict[str, object] = {"Fraction": Fraction, "isqrt": isqrt}
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(module, str(CONFIG_PATH), "exec"), namespace)
    return namespace["sa_extended_split_packed_shapes"]


class TestSaExact2xRungStatic(unittest.TestCase):
    def test_exact_2x_jump_inserts_tile_aligned_midpoint(self):
        sa_extended = _load_sa_extension_helpers()
        base = ((128, 384), (128, 512), (128, 768))
        extended = sa_extended(
            base,
            split_draft_tokens=5,
            sa_extension_depth=10,
            max_token_capacity=1536,
        )
        # B=128 verify_width=16 -> desired=min(2048, 1536)=1536 == 2 * 768.
        # Full-split endpoint (128, 768) is already present, so exact-2x midpoint
        # 1088 is inserted (padding cliff drops from 2.0x to ~1.42x).
        self.assertEqual(
            sorted(set(extended) - set(base)),
            [(128, 1088), (128, 1536)],
        )
        self.assertLess(Fraction(1536, 1088), 2)
        self.assertLess(Fraction(1088, 768), 2)
        self.assertTrue(set(base).issubset(extended))

    def test_full_split_endpoint_bridges_exact_2x_without_redundant_midpoint(self):
        sa_extended = _load_sa_extension_helpers()
        base = ((128, 384), (128, 512))
        extended = sa_extended(
            base,
            split_draft_tokens=5,
            sa_extension_depth=10,
            max_token_capacity=1024,
        )
        # Full-split endpoint (128, 768) already bridges 512 -> 1024 (< 2x each step),
        # so synthesis avoids emitting a redundant midpoint (128, 720) 48 tokens below 768.
        self.assertEqual(
            sorted(set(extended) - set(base)),
            [(128, 768), (128, 1024)],
        )
        self.assertLess(Fraction(768, 512), 2)
        self.assertLess(Fraction(1024, 768), 2)

    def test_strictly_sub_2x_jump_adds_only_top_rung(self):
        sa_extended = _load_sa_extension_helpers()
        base = ((128, 384), (128, 512), (128, 768))
        extended = sa_extended(
            base,
            split_draft_tokens=5,
            sa_extension_depth=10,
            max_token_capacity=1024,
        )
        # 768 -> 1024 is 1.33x, so no midpoint is inserted.
        self.assertEqual(sorted(set(extended) - set(base)), [(128, 1024)])

    def test_exact_2x_below_min_delta_stays_single_step(self):
        sa_extended = _load_sa_extension_helpers()
        base = ((1, 8),)
        extended = sa_extended(
            base,
            split_draft_tokens=5,
            sa_extension_depth=10,
            max_token_capacity=16,
        )
        # 8 -> 16 is exact 2x but only 8 tokens (< 32), so no midpoint is inserted
        # in (8, 16); full-split endpoint (1, 6) is retained.
        self.assertEqual(extended, ((1, 6), (1, 8), (1, 16)))

    def test_existing_high_cap_midpoint_contract_is_unchanged(self):
        sa_extended = _load_sa_extension_helpers()
        base = (
            (64, 192),
            (64, 256),
            (64, 384),
            (128, 384),
            (128, 512),
            (128, 768),
        )
        extended = sa_extended(
            base,
            split_draft_tokens=5,
            sa_extension_depth=10,
            max_token_capacity=1024,
        )
        self.assertEqual(
            sorted(set(extended) - set(base)),
            [(64, 624), (64, 1024), (128, 1024)],
        )
        self.assertEqual(
            max(sum(1 for b, _ in extended if b == batch) for batch in {b for b, _ in extended}),
            5,
        )

    def test_twelve_rung_budget_wins_over_exact_2x_midpoint(self):
        sa_extended = _load_sa_extension_helpers()
        base = tuple((32, p) for p in (48, 56, 64, 72, 80, 96, 112, 128, 144, 160, 192))
        extended = sa_extended(
            base,
            split_draft_tokens=5,
            sa_extension_depth=10,
            max_token_capacity=512,
        )
        self.assertEqual(len(extended), 12)
        self.assertEqual(set(extended) - set(base), {(32, 512)})

    def test_no_extension_depth_is_identity(self):
        sa_extended = _load_sa_extension_helpers()
        base = ((128, 512),)
        self.assertEqual(
            sa_extended(
                base,
                split_draft_tokens=5,
                sa_extension_depth=0,
                max_token_capacity=1024,
            ),
            base,
        )
        self.assertEqual(
            sa_extended((), split_draft_tokens=5, sa_extension_depth=10, max_token_capacity=1024),
            (),
        )


if __name__ == "__main__":
    unittest.main()

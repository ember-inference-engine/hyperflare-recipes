# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks for full split-wave verification rung coverage."""

from __future__ import annotations

import ast
from fractions import Fraction
import heapq
from math import isqrt
from pathlib import Path
import sys
import types
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "config.py"

_HELPERS = {
    "_MAX_SPLIT_VERIFY_RUNGS_PER_BATCH",
    "_SA_INTERMEDIATE_RUNG_MIN_DELTA",
    "_align_up",
    "_narrow_verify_lower_bound",
    "_narrow_aligned_midpoint",
    "_split_packed_shapes",
    "narrow_batch_capacities",
    "narrow_packed_speculative_shapes",
    "sa_extended_split_packed_shapes",
}


def _load_helpers() -> dict[str, object]:
    tree = ast.parse(CONFIG_PATH.read_text(encoding="utf-8"), filename=str(CONFIG_PATH))
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _HELPERS:
            nodes.append(node)
        elif isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & _HELPERS:
                nodes.append(node)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id in _HELPERS:
                nodes.append(node)
    ns: dict[str, object] = {
        "heapq": heapq,
        "Fraction": Fraction,
        "isqrt": isqrt,
        "mxfp8_packed_bytes": lambda rows, cols: rows * cols + 2 * (rows * cols // 32),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(CONFIG_PATH), "exec"), ns)
    return ns


class TestSplitRungBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ns = _load_helpers()
        ignition = types.ModuleType("ignition")
        components = types.ModuleType("ignition.components")
        capacity = types.ModuleType("ignition.components.capacity")
        capacity.BATCH_CAPACITIES = (1, 2, 4, 6, 8, 16, 32, 48, 64, 96, 128, 192, 256)
        capacity.speculative_token_capacity = (
            lambda max_batch, width, token_capacity: (
                max_batch * width
                if token_capacity is None
                else min(token_capacity, max(max_batch * width, width))
            )
        )
        cls._saved_modules = {
            key: sys.modules[key]
            for key in ("ignition", "ignition.components", "ignition.components.capacity")
            if key in sys.modules
        }
        sys.modules["ignition"] = ignition
        sys.modules["ignition.components"] = components
        sys.modules["ignition.components.capacity"] = capacity

    @classmethod
    def tearDownClass(cls) -> None:
        for key in ("ignition", "ignition.components", "ignition.components.capacity"):
            if key in cls._saved_modules:
                sys.modules[key] = cls._saved_modules[key]
            else:
                sys.modules.pop(key, None)

    def test_narrow_sa16_split_schedule_covers_full_split_wave(self) -> None:
        raw = self.ns["narrow_packed_speculative_shapes"](32, 8, token_capacity=1536, graph_budget=64)
        split = self.ns["_split_packed_shapes"](raw, split_draft_tokens=5)
        sa = self.ns["sa_extended_split_packed_shapes"](
            split, split_draft_tokens=5, sa_extension_depth=10, max_token_capacity=512
        )
        batches = {batch for batch, _ in raw}
        self.assertEqual({batch for batch, _ in sa}, batches)
        for batch in batches:
            self.assertIn((batch, batch * 6), sa)
        for expected in ((1, 6), (2, 12), (6, 36), (32, 192)):
            self.assertNotIn(expected, raw)
            self.assertNotIn(expected, split)
            self.assertIn(expected, sa)
        # Existing SA midpoint choices stay stable when the full-split endpoint is added.
        for existing in ((6, 48), (32, 256)):
            self.assertIn(existing, sa)
        by_batch: dict[int, list[int]] = {}
        for batch, packed in sa:
            by_batch.setdefault(batch, []).append(packed)
        self.assertLessEqual(max(len(rungs) for rungs in by_batch.values()), 12)
        for expected in ((1, 16), (2, 32), (4, 64), (8, 128), (16, 256), (32, 512)):
            self.assertIn(expected, sa)
        self.assertEqual(max(packed for _, packed in sa), 512)
        self.assertEqual(len(sa), len(set(sa)))

    def test_split_fallback_and_full_wave_cap_respect_rung_limit(self) -> None:
        split = self.ns["_split_packed_shapes"]
        sa_extend = self.ns["sa_extended_split_packed_shapes"]
        self.assertEqual(split(((4, 40), (4, 64)), split_draft_tokens=1), ((4, 8),))
        # Nine base rungs leave room for the SA midpoint, SA top rung, and full-split endpoint.
        nine = tuple((32, packed) for packed in range(46, 64, 2))
        extended = sa_extend(
            nine, split_draft_tokens=5, sa_extension_depth=10, max_token_capacity=1024
        )
        self.assertIn((32, 192), extended)
        self.assertIn((32, 512), extended)
        self.assertEqual(len([p for b, p in extended if b == 32]), 12)
        # A batch already holding 12 split rungs does not gain a thirteenth.
        twelve = tuple((32, packed) for packed in range(42, 64, 2)) + ((32, 512),)
        capped = sa_extend(
            twelve, split_draft_tokens=5, sa_extension_depth=10, max_token_capacity=1024
        )
        self.assertNotIn((32, 192), capped)
        self.assertEqual(len([p for b, p in capped if b == 32]), 12)
        identity = ((1, 6), (32, 192))
        self.assertEqual(
            sa_extend(identity, split_draft_tokens=5, sa_extension_depth=0, max_token_capacity=512),
            identity,
        )
        # A batch whose full-split endpoint exceeds the token capacity is not extended past it.
        over_cap = ((128, 384), (128, 512))
        self.assertEqual(
            sa_extend(over_cap, split_draft_tokens=5, sa_extension_depth=10, max_token_capacity=512),
            over_cap,
        )
        under_cap = sa_extend(
            ((64, 192), (64, 256)),
            split_draft_tokens=5,
            sa_extension_depth=10,
            max_token_capacity=512,
        )
        self.assertIn((64, 384), under_cap)
        self.assertTrue(all(packed <= 512 for _, packed in under_cap))


if __name__ == "__main__":
    unittest.main()

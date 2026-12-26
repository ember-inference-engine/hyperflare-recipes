# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for eight-rows-per-lane SA split-verify demand rungs."""

from __future__ import annotations

import ast
import pathlib
import types
import unittest
from fractions import Fraction
from math import isqrt


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/config.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"

_WIDE_FIXTURE = (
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

_NARROW_FIXTURE = (
    (1, 2), (1, 3), (1, 4), (1, 6), (1, 16),
    (2, 4), (2, 5), (2, 7), (2, 9), (2, 12), (2, 32),
    (4, 12), (4, 16), (4, 24), (4, 40), (4, 64),
    (6, 12), (6, 16), (6, 24), (6, 36), (6, 64), (6, 96),
    (8, 16), (8, 24), (8, 32), (8, 48), (8, 80), (8, 128),
    (16, 32), (16, 48), (16, 64), (16, 96), (16, 160), (16, 256),
    (32, 64), (32, 96), (32, 128), (32, 192), (32, 320), (32, 512),
)

# Actual SA-extended Narrow ladder for draft=7, split=5, SA=10, token_capacity=1536
# (narrow capacity=256): B=8/16 lose their raw 64/128 rungs in _split_packed_shapes,
# while B=32 re-gains 256 as the 128 -> 512 tile-aligned SA midpoint.
_ACTUAL_NARROW_SA_LADDER = (
    (1, 2), (1, 4), (1, 16),
    (2, 4), (2, 8), (2, 32),
    (4, 12), (4, 16), (4, 24), (4, 40), (4, 64),
    (6, 16), (6, 32), (6, 48), (6, 96),
    (8, 16), (8, 24), (8, 32), (8, 48), (8, 80), (8, 128),
    (16, 32), (16, 48), (16, 64), (16, 96), (16, 176), (16, 256),
    (32, 64), (32, 96), (32, 128), (32, 176), (32, 256), (32, 512),
)


def _load_config_helpers() -> dict:
    tree = ast.parse(CONFIG_PATH.read_text(encoding="utf-8"), filename=str(CONFIG_PATH))
    keep_names = {
        "_MAX_SPLIT_VERIFY_RUNGS_PER_BATCH",
        "_SA_INTERMEDIATE_RUNG_MIN_DELTA",
        "_SA_DEMAND_ROWS_PER_LANE",
        "_SA_DEMAND_RUNG_BATCHES",
        "_align_up",
        "_narrow_aligned_midpoint",
        "_split_packed_shapes",
        "sa_extended_split_packed_shapes",
        "sa_demand_aligned_split_packed_shapes",
    }
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id in keep_names for t in node.targets):
                nodes.append(node)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id in keep_names:
                nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in keep_names:
            nodes.append(node)
    ns: dict = {"Fraction": Fraction, "isqrt": isqrt}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(CONFIG_PATH), "exec"), ns)
    return ns


class SaDemandRungsStaticTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ns = _load_config_helpers()
        self.demand = self.ns["sa_demand_aligned_split_packed_shapes"]
        self.assertEqual(self.ns["_SA_DEMAND_ROWS_PER_LANE"], 8)

    def _demand(self, shapes, *, split_draft_tokens=5, sa_extension_depth=10, max_token_capacity):
        return self.demand(
            tuple(shapes),
            split_draft_tokens=split_draft_tokens,
            sa_extension_depth=sa_extension_depth,
            max_token_capacity=max_token_capacity,
        )

    def test_v040_wide_fixture_adds_exact_eight_rows_per_lane_rungs(self) -> None:
        out = self._demand(_WIDE_FIXTURE, max_token_capacity=1536)
        self.assertEqual(
            sorted(set(out) - set(_WIDE_FIXTURE)),
            [(8, 64), (16, 128), (32, 256), (64, 512), (128, 1024)],
        )
        self.assertTrue(set(_WIDE_FIXTURE).issubset(out))
        self.assertEqual(max(tokens for _, tokens in out), 1536)
        by_batch: dict[int, set[int]] = {}
        for batch, tokens in out:
            self.assertLessEqual(batch, tokens)
            self.assertLessEqual(tokens, batch * 16)
            by_batch.setdefault(batch, set()).add(tokens)
        for batch in (8, 16, 32, 64, 128):
            self.assertIn(batch * 8, by_batch[batch])
        self.assertLessEqual(max(len(rungs) for rungs in by_batch.values()), 12)

    def test_v040_narrow_fixture_adds_three_eight_rows_per_lane_rungs(self) -> None:
        out = self._demand(_NARROW_FIXTURE, max_token_capacity=512)
        self.assertEqual(
            sorted(set(out) - set(_NARROW_FIXTURE)),
            [(8, 64), (16, 128), (32, 256)],
        )
        self.assertTrue(set(_NARROW_FIXTURE).issubset(out))
        self.assertEqual(max(tokens for _, tokens in out), 512)
        by_batch: dict[int, set[int]] = {}
        for batch, tokens in out:
            by_batch.setdefault(batch, set()).add(tokens)
        for batch in (8, 16, 32):
            self.assertIn(batch * 8, by_batch[batch])
        self.assertLessEqual(max(len(rungs) for rungs in by_batch.values()), 12)

    def test_actual_narrow_ladder_adds_only_the_two_missing_demand_rungs(self) -> None:
        out = self._demand(_ACTUAL_NARROW_SA_LADDER, max_token_capacity=512)
        self.assertEqual(
            sorted(set(out) - set(_ACTUAL_NARROW_SA_LADDER)),
            [(8, 64), (16, 128)],
        )
        self.assertIn((32, 256), _ACTUAL_NARROW_SA_LADDER)
        self.assertEqual(max(tokens for _, tokens in out), 512)
        self.assertEqual(
            tuple(out),
            tuple(
                self.demand(
                    out,
                    split_draft_tokens=5,
                    sa_extension_depth=10,
                    max_token_capacity=512,
                )
            ),
        )

    def test_cap_clipping_and_existing_demand_rungs_are_noops(self) -> None:
        shapes = ((8, 16), (8, 64), (8, 128), (16, 32), (16, 128), (16, 256))
        self.assertEqual(self._demand(shapes, max_token_capacity=512), tuple(shapes))
        capped_identity = ((8, 16), (8, 24), (8, 32))
        self.assertEqual(self._demand(capped_identity, max_token_capacity=32), capped_identity)
        capped = ((8, 16), (8, 32), (8, 80), (8, 128))
        out = self._demand(capped, max_token_capacity=128)
        self.assertEqual(set(out) - set(capped), {(8, 64)})
        self.assertEqual(max(tokens for _, tokens in out), 128)

    def test_no_target_batch_noop_and_no_envelope_inflation(self) -> None:
        shapes = (
            (2, 24), (2, 32),
            (4, 40), (4, 64),
            (6, 64), (6, 96),
            (256, 1024), (256, 1536),
        )
        self.assertEqual(self._demand(shapes, max_token_capacity=1536), tuple(shapes))
        # A non-SA-extended ladder whose top is below demand must not be extended:
        # the helper never raises a batch top (and thus never decode_tokens).
        low = ((8, 24), (8, 48), (16, 64), (16, 96))
        self.assertEqual(self._demand(low, max_token_capacity=2048), low)

    def test_twelve_rung_lockstep_ceiling_is_respected(self) -> None:
        batch8_twelve = tuple((8, t) for t in (12, 16, 20, 24, 32, 36, 40, 44, 48, 80, 96, 128))
        batch16_eleven = tuple((16, t) for t in (24, 32, 40, 48, 64, 80, 96, 144, 176, 224, 256))
        base = batch8_twelve + batch16_eleven
        out = self._demand(base, max_token_capacity=512)
        added = sorted(set(out) - set(base))
        self.assertEqual(added, [(16, 128)])
        by_batch: dict[int, list[int]] = {}
        for batch, tokens in out:
            by_batch.setdefault(batch, []).append(tokens)
        self.assertEqual(len(by_batch[8]), 12)
        self.assertEqual(len(by_batch[16]), 12)

    def test_zero_sa_depth_and_empty_shapes_are_identity(self) -> None:
        shapes = ((8, 48), (8, 128))
        self.assertEqual(self._demand(shapes, sa_extension_depth=0, max_token_capacity=512), shapes)
        self.assertEqual(self._demand((), max_token_capacity=512), ())

    def test_bootstrap_imports_and_wiring_after_sa_extension(self) -> None:
        bootstrap = BOOTSTRAP_PATH.read_text(encoding="utf-8")
        config = CONFIG_PATH.read_text(encoding="utf-8")
        self.assertIn(
            "sa_demand_aligned_split_packed_shapes as _sa_demand_aligned_split_packed_shapes",
            bootstrap,
        )
        boot_tree = ast.parse(bootstrap, filename=str(BOOTSTRAP_PATH))
        config_tree = ast.parse(config, filename=str(CONFIG_PATH))

        def calls_in_function(tree, name, callee):
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == name:
                    return any(
                        isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Name)
                        and call.func.id == callee
                        for call in ast.walk(node)
                    )
            return False

        self.assertTrue(
            calls_in_function(
                boot_tree, "wide_split_packed_speculative_shapes",
                "_sa_demand_aligned_split_packed_shapes",
            )
        )
        self.assertTrue(
            calls_in_function(
                boot_tree, "_resolve_speculative_packed_plan",
                "_sa_demand_aligned_split_packed_shapes",
            )
            and calls_in_function(
                boot_tree, "_prepare_speculation_catalog",
                "_resolve_speculative_packed_plan",
            )
        )
        self.assertTrue(
            calls_in_function(
                config_tree, "narrow_catalog_sizing",
                "sa_demand_aligned_split_packed_shapes",
            )
        )
        # The new helper leaves the existing SA midpoint/endpoint function body untouched.
        self.assertNotIn(
            "sa_demand_aligned_split_packed_shapes", config[
                config.index("def sa_extended_split_packed_shapes("):
                config.index("def sa_demand_aligned_split_packed_shapes(")
            ]
        )

    def test_bootstrap_wide_property_returns_demand_rung(self) -> None:
        tree = ast.parse(BOOTSTRAP_PATH.read_text(encoding="utf-8"), filename=str(BOOTSTRAP_PATH))
        method = None
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "PreparationConfig":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "wide_split_packed_speculative_shapes":
                        method = item
        self.assertIsNotNone(method)
        cloned = ast.FunctionDef(
            name="boot_wide_split_packed_speculative_shapes",
            args=method.args,
            body=method.body,
            decorator_list=[],
            returns=method.returns,
        )
        ast.fix_missing_locations(cloned)
        ns = {
            "_split_packed_shapes": lambda shapes, _split: tuple(shapes),
            "_sa_extended_split_packed_shapes": lambda shapes, **_: tuple(shapes),
            "_sa_demand_aligned_split_packed_shapes": self.demand,
        }
        exec(compile(ast.Module(body=[cloned], type_ignores=[]), "wide_property.py", "exec"), ns)
        cfg = types.SimpleNamespace(
            dspark=True,
            draft_tokens=7,
            split_speculative_drafts=5,
            resolved_split_drafts=5,
            sa_extension_depth=10,
            speculative_schedule="split",
            speculative_token_capacity=1536,
            packed_speculative_shapes=((8, 48), (8, 80), (8, 128)),
        )
        out = ns["boot_wide_split_packed_speculative_shapes"](cfg)
        self.assertIn((8, 64), out)
        self.assertTrue({(8, 48), (8, 80), (8, 128)}.issubset(out))


if __name__ == "__main__":
    unittest.main()

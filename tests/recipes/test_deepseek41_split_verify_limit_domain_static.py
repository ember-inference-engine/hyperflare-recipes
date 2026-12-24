# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contract tests for split verification host prefix-limit domain."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "split_verify_limits.py"
PACKED_SPEC_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "packed_speculation.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location("split_verify_limits", HELPER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


limits = _load_helper()


class TestSplitVerifyLimitDomain(unittest.TestCase):
    def test_no_tail_graph_retains_published_width_and_clamps_to_proposal(self) -> None:
        geometry = limits.split_verify_limit_geometry(
            proposal_width=6,
            target_width=6,
            reported_verification_width=16,
            sa_extension_depth=0,
        )
        self.assertEqual(geometry.published_width, 16)
        self.assertTrue(geometry.clamp_limits)
        for raw_limit in range(1, 17):
            self.assertTrue(geometry.accepts_host_limit(raw_limit))
            self.assertEqual(geometry.allocation_limit(raw_limit), min(raw_limit, 6))
        self.assertFalse(geometry.accepts_host_limit(17))
        self.assertFalse(geometry.accepts_host_limit(0))
        self.assertEqual(geometry.allocation_limit(7), 6)
        with self.assertRaises(ValueError):
            geometry.allocation_limit(17)

    def test_no_tail_batch_one_narrow_target_keeps_published_domain(self) -> None:
        geometry = limits.split_verify_limit_geometry(
            proposal_width=6,
            target_width=4,
            reported_verification_width=16,
            sa_extension_depth=0,
        )
        self.assertEqual(geometry.published_width, 16)
        self.assertTrue(geometry.clamp_limits)
        self.assertEqual(geometry.allocation_limit(16), 6)

    def test_sa_extended_graph_matches_previous_clamp_domain(self) -> None:
        geometry = limits.split_verify_limit_geometry(
            proposal_width=6,
            target_width=16,
            reported_verification_width=16,
            sa_extension_depth=10,
        )
        self.assertEqual((geometry.published_width, geometry.clamp_limits), (16, True))
        self.assertEqual(geometry.allocation_limit(16), 6)
        self.assertTrue(geometry.accepts_host_limit(1))

    def test_without_sa_or_wider_reported_width_domain_is_unchanged(self) -> None:
        geometry = limits.split_verify_limit_geometry(
            proposal_width=6,
            target_width=4,
            reported_verification_width=None,
            sa_extension_depth=0,
        )
        self.assertEqual((geometry.published_width, geometry.clamp_limits), (6, False))
        for raw_limit in range(1, 7):
            self.assertEqual(geometry.allocation_limit(raw_limit), raw_limit)
        with self.assertRaises(ValueError):
            geometry.allocation_limit(7)
        equal = limits.split_verify_limit_geometry(
            proposal_width=6,
            target_width=6,
            reported_verification_width=6,
            sa_extension_depth=0,
        )
        self.assertFalse(equal.clamp_limits)
        with self.assertRaises(ValueError):
            limits.split_verify_limit_geometry(
                proposal_width=6,
                target_width=16,
                reported_verification_width=16,
                sa_extension_depth=10,
            ).allocation_limit(17)
        with self.assertRaises(TypeError):
            limits.split_verify_limit_geometry(
                proposal_width=6,
                target_width=16,
                reported_verification_width=16,
                sa_extension_depth=10,
            ).allocation_limit(True)

    def test_invalid_geometry_is_rejected(self) -> None:
        for kwargs in (
            dict(proposal_width=1, target_width=1, reported_verification_width=1, sa_extension_depth=0),
            dict(proposal_width=6, target_width=4, reported_verification_width=3, sa_extension_depth=0),
            dict(proposal_width=6, target_width=6, reported_verification_width=16, sa_extension_depth=10),
            dict(proposal_width=6, target_width=6, reported_verification_width=16, sa_extension_depth=-1),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    limits.split_verify_limit_geometry(**kwargs)

    def test_split_verify_round_wires_geometry_into_fused_and_eager_paths(self) -> None:
        tree = ast.parse(PACKED_SPEC_PATH.read_text(encoding="utf-8"), filename=str(PACKED_SPEC_PATH))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PreparedSplitVerifyRound")
        calls = [node for node in ast.walk(cls) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "split_verify_limit_geometry"]
        self.assertGreaterEqual(len(calls), 1)
        keywords = {keyword.arg for keyword in calls[0].keywords}
        self.assertEqual(keywords, {
            "proposal_width", "target_width", "reported_verification_width", "sa_extension_depth",
        })
        source = PACKED_SPEC_PATH.read_text(encoding="utf-8")
        self.assertIn("TARGET_WIDTH=published_width", source)
        self.assertIn("CLAMP_LIMITS=clamp_limits", source)
        self.assertIn("source_valid = source_valid & (raw_limits <= published_width)", source)
        self.assertNotIn("HAS_SA_EXT", source)


if __name__ == "__main__":
    unittest.main()

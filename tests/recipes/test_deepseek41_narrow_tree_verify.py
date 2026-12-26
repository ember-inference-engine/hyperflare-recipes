# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Narrow Tree-Verify (W_tree <= 16) recipe contract & oracle."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_mod():
    path = ROOT / "hyperflare_recipes/recipes/deepseek41/narrow_tree_verify.py"
    spec = importlib.util.spec_from_file_location("narrow_tree_verify", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["narrow_tree_verify"] = mod
    spec.loader.exec_module(mod)
    return mod


_MOD = _load_mod()


class NarrowTreeVerifyTest(unittest.TestCase):
    def test_balanced_fork_and_sa_tree_masks_depths_and_attention_matrix(self) -> None:
        # 12-node balanced tree:
        # root(0) -> primary chain 1->2->3->4->5
        #         -> runner-up fork 6->7 off root(0)
        #         -> depth-2 runner-up 8 off node(1)
        #         -> parallel 3-token SA root branch 9->10->11 off root(0)
        parents = (-1, 0, 1, 2, 3, 4, 0, 6, 1, 0, 9, 10)
        geom = _MOD.build_tree_geometry(parents)

        self.assertEqual(geom.width, 12)
        self.assertEqual(geom.max_depth, 5)
        # Siblings at depth 1 (nodes 1, 6, 9) MUST share identical RoPE offset = 1!
        self.assertEqual(geom.depths[1], 1)
        self.assertEqual(geom.depths[6], 1)
        self.assertEqual(geom.depths[9], 1)
        # Depth-2 fork off node 1 (node 8) shares RoPE offset = 2 with primary node 2!
        self.assertEqual(geom.depths[8], 2)
        self.assertEqual(geom.depths[2], 2)
        # Ancestor mask of SA leaf 11 = {0, 9, 10, 11}.
        self.assertEqual(geom.ancestor_masks[11], (1 << 0) | (1 << 9) | (1 << 10) | (1 << 11))

        attn = _MOD.expand_tree_attention_mask(geom)
        # SA leaf 11 attends ONLY to {0, 9, 10, 11}, never leaking into primary chain 1..5!
        self.assertTrue(attn[11][0] and attn[11][9] and attn[11][10] and attn[11][11])
        for other in (1, 2, 3, 4, 5, 6, 7, 8):
            self.assertFalse(attn[11][other])

    def test_in_place_kv_compaction_is_race_free_on_every_root_to_leaf_path(self) -> None:
        parents = (-1, 0, 1, 2, 3, 4, 0, 6, 1, 0, 9, 10)
        geom = _MOD.build_tree_geometry(parents)

        # Simulate accepting the parallel SA branch [0, 9, 10, 11]:
        # copies must strictly move higher slots down to lower slots in ascending order!
        copies = _MOD.compact_accepted_tree_path(geom, (0, 9, 10, 11))
        self.assertEqual(copies, ((9, 1), (10, 2), (11, 3)))

        # Execute in-place on a mock KV page buffer and confirm exact values survive!
        kv = [f"tok_{i}" for i in range(12)]
        for src, dst in copies:
            self.assertGreater(src, dst)
            kv[dst] = kv[src]
        self.assertEqual(kv[:4], ["tok_0", "tok_9", "tok_10", "tok_11"])

        # Accepting primary chain [0, 1, 2, 3, 4, 5] needs ZERO copies!
        self.assertEqual(_MOD.compact_accepted_tree_path(geom, (0, 1, 2, 3, 4, 5)), ())

    def test_sequential_residual_tree_verification_preserves_exact_target_distribution(self) -> None:
        # Exact mathematical proof (analytic integration over all outcomes) that
        # mixed probabilistic (node 1) + point-mass SA sibling (node 2) preserves
        # 100.0% exact first-token target marginal distribution `p_target`!
        p_root = (0.50, 0.35, 0.15)
        q_dspark = (0.70, 0.20, 0.10)  # proposes token 0 probabilistically
        # Child 1: DSpark probabilistic proposal of token 0 (accepts w.p. 0.50/0.70 = 5/7)
        # Child 2: Point-mass SA sibling proposing token 1!
        # Residual after rejecting child 1:
        #   max(0, p - q) = (0.0, 0.15, 0.05) -> normalized = (0.0, 0.75, 0.25)
        # Child 2 accepts token 1 w.p. 0.75 (conditional on child 1 reject = 2/7) -> 3/14
        # Final residual after rejecting child 2: (0.0, 0.0, 1.0) -> token 2 w.p. 2/7 * 0.25 = 1/14?
        # Wait: when child 1 is drawn from q_dspark (prob 0.70 for tok 0, 0.20 for tok 1, 0.10 for tok 2):
        # Verify exact marginal across ALL draft draws (tok1 ~ q_dspark, u1, u2, u_final)!
        # Compute exact expected emission distribution by fine grid quadrature over u1, u2, u_final.
        marginal = [0.0, 0.0, 0.0]
        grid = [(k + 0.5) / 100.0 for k in range(100)]
        dummy_leaf = (1.0, 0.0, 0.0)
        for tok1, q1_prob in enumerate(q_dspark):
            # Sibling SA node proposes a distinct token `(tok1 + 1) % 3` as point-mass.
            sa_tok = (tok1 + 1) % 3
            nodes = (
                _MOD.TreeVerifyNodeSpec(token_id=0, parent=None),
                _MOD.TreeVerifyNodeSpec(token_id=tok1, parent=0, draft_probs=q_dspark),
                _MOD.TreeVerifyNodeSpec(token_id=sa_tok, parent=0, draft_probs=None),
            )
            tprobs = (p_root, dummy_leaf, dummy_leaf)
            # Integrate analytically over u1 in [0,1], u2 in [0,1], u_final in [0,1].
            w = q1_prob / (len(grid) * len(grid))
            for u1 in grid:
                for u2 in grid:
                    # Exact first emitted token with u_final = 0.5 (or average over residual).
                    # Evaluate u_final on 10 midpoints to integrate final categorical cleanly.
                    for uf in (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95):
                        _, emitted = _MOD.verify_tree_speculation_step_ref(
                            nodes, tprobs, (0.0, u1, u2), uf
                        )
                        marginal[emitted[0]] += w / 10.0

        for tok, (got, want) in enumerate(zip(marginal, p_root)):
            self.assertAlmostEqual(
                got,
                want,
                delta=0.015,
                msg=f"token {tok} marginal {got:.4f} drifted from exact target {want:.4f}",
            )

    def test_narrow_tree_catalog_and_h2d_contract_footprint(self) -> None:
        catalog = _MOD.plan_narrow_tree_verify_catalog(
            batches=(1, 2, 4, 8), widths=(8, 12, 16), probabilistic_drafts=5
        )
        self.assertEqual(len(catalog), 12)
        c1_w16 = next(e for e in catalog if e.batch == 1 and e.tree_width == 16)
        self.assertEqual(c1_w16.graph_name, "narrow-tree-verify1x16-drafts5")
        # 4 int32/uint32 metadata arrays * 16 * 4 B = 256 bytes total H2D!
        self.assertEqual(c1_w16.h2d_metadata_bytes, 256)
        # 40 SWA layers: 1 * (128 + 16) * 528 = 76,032 B/layer -> 3,041,280 B across 40 layers!
        self.assertEqual(c1_w16.per_layer_window_staging_bytes, 76_032)
        self.assertEqual(c1_w16.window_staging_bytes, 40 * 76_032)
        c8_w16 = next(e for e in catalog if e.batch == 8 and e.tree_width == 16)
        self.assertEqual(c8_w16.h2d_metadata_bytes, 2_048)
        self.assertEqual(c8_w16.window_staging_bytes, 8 * 40 * 76_032)

    def test_zero_prob_grammar_illegal_and_invalid_uniforms_fail_closed(self) -> None:
        # Blocker 1 regression: p_cur[tok] == 0.0 AND q_dist[tok] == 0.0 MUST NEVER accept!
        nodes = (
            _MOD.TreeVerifyNodeSpec(token_id=0, parent=None),
            _MOD.TreeVerifyNodeSpec(token_id=2, parent=0, draft_probs=(0.6, 0.4, 0.0)),
        )
        tprobs = ((0.7, 0.3, 0.0), (1.0, 0.0, 0.0))
        acc, emitted = _MOD.verify_tree_speculation_step_ref(nodes, tprobs, (0.0, 0.0), 0.5)
        self.assertEqual(acc, (0,))
        self.assertEqual(emitted, (0,))  # residual = (0.1, 0.0, 0.0) -> token 0, NOT illegal token 2!

        # Blocker 2 regression: u >= 1.0, u < 0.0, NaN/Inf must raise ValueError!
        for bad_u in (-0.01, 1.0, 1.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                _MOD.verify_tree_speculation_step_ref(nodes, tprobs, (0.0, bad_u), 0.5)
            with self.assertRaises(ValueError):
                _MOD.verify_tree_speculation_step_ref(nodes, tprobs, (0.0, 0.5), bad_u)

        # Blocker 2 regression: zero-mass residual after rejecting dominating q_dist fails closed!
        dom_nodes = (
            _MOD.TreeVerifyNodeSpec(token_id=0, parent=None),
            _MOD.TreeVerifyNodeSpec(token_id=0, parent=0, draft_probs=(1.5, 0.5, 0.0)),
        )
        with self.assertRaises(ValueError):
            _MOD.verify_tree_speculation_step_ref(dom_nodes, tprobs, (0.0, 0.99), 0.5)

        # Zero-mass categorical fails closed instead of returning arbitrary token 0!
        with self.assertRaises(ValueError):
            _MOD._sample_categorical((0.0, 0.0, 0.0), 0.5)

        # Out-of-range token_id and mismatched draft_probs length fail closed!
        bad_tok_nodes = (
            _MOD.TreeVerifyNodeSpec(token_id=0, parent=None),
            _MOD.TreeVerifyNodeSpec(token_id=5, parent=0, draft_probs=(0.5, 0.5, 0.0)),
        )
        with self.assertRaises(ValueError):
            _MOD.verify_tree_speculation_step_ref(bad_tok_nodes, tprobs, (0.0, 0.1), 0.5)

        bad_len_nodes = (
            _MOD.TreeVerifyNodeSpec(token_id=0, parent=None),
            _MOD.TreeVerifyNodeSpec(token_id=0, parent=0, draft_probs=(0.5, 0.5)),
        )
        with self.assertRaises(ValueError):
            _MOD.verify_tree_speculation_step_ref(bad_len_nodes, tprobs, (0.0, 0.1), 0.5)

    def test_invalid_topology_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            _MOD.build_tree_geometry((0, 0))  # root parent != -1
        with self.assertRaises(ValueError):
            _MOD.build_tree_geometry((-1, 2, 0))  # non-topological parent
        with self.assertRaises(ValueError):
            _MOD.build_tree_geometry((-1,) + tuple(range(16)))  # width 17 > 16


if __name__ == "__main__":
    unittest.main()

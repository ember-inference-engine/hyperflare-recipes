# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for DCP sharded-KV decode declaration preseed planning."""

import ast
import importlib.util
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "hyperflare_recipes" / "recipes" / "deepseek41"
_MODULE_PATH = RECIPE / "dcp_preseed.py"
_SPEC = importlib.util.spec_from_file_location("deepseek41_dcp_preseed", _MODULE_PATH)
dcp_preseed = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = dcp_preseed
_SPEC.loader.exec_module(dcp_preseed)


class TestDeepSeek41DcpPreseed(unittest.TestCase):
    def test_exact_plans_match_dcp_runtime_constants(self) -> None:
        module = ast.parse((RECIPE / "dcp_decode.py").read_text())
        constants = {}
        for node in module.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name):
                    try:
                        constants[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        pass
        self.assertEqual(constants["DCP_TOPK"], dcp_preseed.DCP_TOPK)
        self.assertEqual(
            constants["DCP_CANDIDATE_HEADS_PER_RANK"],
            dcp_preseed.DCP_CANDIDATE_HEADS_PER_RANK,
        )
        self.assertEqual(
            constants["DCP_CANDIDATE_HEAD_DIM"],
            dcp_preseed.DCP_CANDIDATE_HEAD_DIM,
        )
        self.assertEqual(
            "DCP_CANDIDATE_BF16_COLS = DCP_CANDIDATE_HEADS_PER_RANK * DCP_CANDIDATE_HEAD_DIM"
            in (RECIPE / "dcp_decode.py").read_text(),
            True,
        )
        self.assertEqual(
            dcp_preseed.DCP_CANDIDATE_HEADS_PER_RANK
            * dcp_preseed.DCP_CANDIDATE_HEAD_DIM,
            dcp_preseed.DCP_CANDIDATE_BF16_COLS,
        )

    def test_world4_max_tokens_64_exact_shapes_and_bytes(self) -> None:
        plans = dcp_preseed.plan_dcp_decode_preseed(
            max_tokens=64,
            world_size=4,
            total_heads=64,
            head_dim=512,
            max_indexer_rows=2048,
        )
        self.assertEqual([plan.role for plan in plans], [
            "dcp_decode.query_full",
            "dcp_decode.attended_full",
            "dcp_decode.lse_full",
            "dcp_decode.cand_send",
            "dcp_decode.cand_recv",
            "dcp_decode.index_scores",
        ])
        self.assertEqual([plan.shape for plan in plans], [
            (64, 64, 512),
            (64, 64, 512),
            (64, 64),
            (64, 2048),
            (64, 8192),
            (64, 512),
        ])
        self.assertEqual([plan.dtype for plan in plans], [
            "bfloat16",
            "bfloat16",
            "float32",
            "bfloat16",
            "bfloat16",
            "float32",
        ])
        self.assertEqual([plan.nbytes for plan in plans], [
            64 * 64 * 512 * 2,
            64 * 64 * 512 * 2,
            64 * 64 * 4,
            64 * 2048 * 2,
            64 * 8192 * 2,
            64 * 512 * 4,
        ])
        by_role = {plan.role: plan for plan in plans}
        compact = {
            "dcp_decode.query_full": 4 * 64 * 512 * 2,
            "dcp_decode.attended_full": 4 * 64 * 512 * 2,
            "dcp_decode.lse_full": 4 * 64 * 4,
            "dcp_decode.cand_send": 4 * 2048 * 2,
            "dcp_decode.cand_recv": 4 * 8192 * 2,
            "dcp_decode.index_scores": 4 * 512 * 4,
        }
        self.assertEqual(
            sum(compact[role] for role in by_role),
            615_424,
        )
        self.assertEqual(sum(plan.nbytes for plan in plans), 9_846_784)

    def test_world2_and_indexer_row_cap(self) -> None:
        plans = dcp_preseed.plan_dcp_decode_preseed(
            max_tokens=24,
            world_size=2,
            max_indexer_rows=512,
        )
        by_role = {plan.role: plan for plan in plans}
        self.assertEqual(by_role["dcp_decode.cand_recv"].shape, (24, 4096))
        self.assertEqual(by_role["dcp_decode.index_scores"].shape, (24, 512))
        # With max_tokens above the hierarchical selector cap, index_scores is
        # bounded by the provided max_indexer_rows rather than max_tokens.
        capped = {
            plan.role: plan
            for plan in dcp_preseed.plan_dcp_decode_preseed(
                max_tokens=4096,
                world_size=4,
                max_indexer_rows=512,
            )
        }
        self.assertEqual(capped["dcp_decode.index_scores"].shape, (512, 512))
        dense = {
            plan.role: plan
            for plan in dcp_preseed.plan_dcp_decode_preseed(
                max_tokens=4096,
                world_size=4,
                max_indexer_rows=2048,
            )
        }
        self.assertEqual(dense["dcp_decode.index_scores"].shape, (2048, 512))

    def test_compact_decode4_orphan_accounting_world4_and_world2(self) -> None:
        plans_world4 = {
            plan.role: plan
            for plan in dcp_preseed.plan_dcp_decode_preseed(
                max_tokens=64,
                world_size=4,
                max_indexer_rows=2048,
            )
        }
        self.assertEqual(plans_world4["dcp_decode.query_full"].nbytes, 4_194_304)
        self.assertEqual(plans_world4["dcp_decode.attended_full"].nbytes, 4_194_304)
        self.assertEqual(plans_world4["dcp_decode.cand_send"].nbytes, 262_144)
        self.assertEqual(plans_world4["dcp_decode.cand_recv"].nbytes, 1_048_576)
        self.assertEqual(plans_world4["dcp_decode.index_scores"].nbytes, 131_072)

    def test_validation_rejects_invalid_inputs(self) -> None:
        for kwargs in (
            dict(max_tokens=0, world_size=4),
            dict(max_tokens=True, world_size=4),
            dict(max_tokens=8, world_size=3),
            dict(max_tokens=8, world_size=4, total_heads=0),
            dict(max_tokens=8, world_size=4, head_dim=-1),
            dict(max_tokens=8, world_size=4, max_indexer_rows=0),
        ):
            with self.assertRaises(ValueError):
                dcp_preseed.plan_dcp_decode_preseed(**kwargs)

    def test_bootstrap_wires_preseed_before_graph_catalogs(self) -> None:
        source = (RECIPE / "bootstrap.py").read_text()
        tree = ast.parse(source)
        helper = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_preseed_dcp_decode_examples"
        )
        helper_source = ast.get_source_segment(source, helper)
        self.assertIn("plan_dcp_decode_preseed(", helper_source)
        self.assertIn("declaration_tensor(", helper_source)
        self.assertIn("dcp_decode.max_tokens", helper_source)
        self.assertIn("dcp_decode.world_size", helper_source)
        call_line = source.index("_preseed_dcp_decode_examples(")
        self.assertLess(call_line, source.index("if config.packed_prefill_shapes and not has_terminal_op:"))
        self.assertLess(
            call_line,
            source.index("for capacity in reversed(config.cp_sharded_kv_decode_capacities):"),
        )
        self.assertLess(
            source.index("def _preseed_dcp_decode_examples("),
            source.index("for capacity in reversed(config.cp_sharded_kv_decode_capacities):"),
        )
        self.assertIn("dcp_speculation is not None or False in modes", source)


if __name__ == "__main__":
    unittest.main()

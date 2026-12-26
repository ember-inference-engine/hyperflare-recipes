# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib verification for DeepSeek V4.1 CP4 terminal prefill, CP overlap, and draft gating."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
PREFILL_POLICY_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "prefill_policy.py"
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"
COMP_DSPARK_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "dspark.py"
REC_DSPARK_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "dspark.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _exec_functions(path: Path, names: set[str]) -> dict[str, object]:
    """Compile and execute selected top-level constants and functions from a module without importing torch."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & names:
                selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, object] = {}
    exec(compile(mod, str(path), "exec"), ns)
    return ns


policy = _load_module("deepseek41_prefill_policy_test", PREFILL_POLICY_PATH)


class TestArm1Cp4TerminalAndDraftGating(unittest.TestCase):
    def test_cp4_terminal_capacities_match_ember_payload2_contract(self):
        full_catalog = {2: (2048, 4096, 8192), 4: (2048, 4096, 8192, 16384)}
        self.assertEqual(
            policy.cp_terminal_prefill_capacities(full_catalog, 4096, world_size=4),
            {4: (2048, 4096)},
        )
        # Never emit cp2_terminal_prefill* or capacities outside {2048, 4096}.
        self.assertEqual(
            policy.cp_terminal_prefill_capacities(full_catalog, 2048, world_size=4),
            {4: (2048,)},
        )
        self.assertEqual(
            policy.cp_terminal_prefill_capacities(full_catalog, 16384, world_size=4),
            {4: (2048, 4096)},
        )
        self.assertEqual(
            policy.cp_terminal_prefill_capacities(full_catalog, 4096, world_size=2),
            {},
        )
        self.assertEqual(
            policy.cp_terminal_prefill_capacities({2: (2048, 4096)}, 4096, world_size=4),
            {},
        )
        with self.assertRaises(ValueError):
            policy.cp_terminal_prefill_capacities(full_catalog, 0, world_size=4)

    def test_suffix_transport_geometry_and_zero_extra_vram_under_cp4_16k(self):
        self.assertEqual(policy.CP_SUFFIX_STATE_BF16_COLS, 4 * 5120 + 5120 + 24 * 2)
        self.assertEqual(policy.CP_SUFFIX_STATE_TRANSPORT_COLS, 512)
        self.assertEqual(policy.CP_SUFFIX_STATE_STRIPS_PER_TOKEN, 51)
        self.assertEqual(policy.cp_terminal_suffix_gather_rows(128), 6528)
        # cp4_prefill16384 sizes DcpAllToAll to 5 * (16384 // 8) = 10240 rows >= 6528 rows -> 0 extra bytes.
        max_st_16k = 16384 // (2 * 4)
        self.assertGreaterEqual(5 * max_st_16k, policy.cp_terminal_suffix_gather_rows(128))
        # Bounds for both full-chunk and short prompts.
        self.assertEqual(policy.cp_terminal_suffix_bounds(4096), (3968, 4096))
        self.assertEqual(policy.cp_terminal_suffix_bounds(64), (0, 64))

    def test_cp4_zigzag_and_linear_suffix_owner_roundtrip(self):
        for total in (2048, 4096):
            half = total // 2
            shard = half // 4
            for zigzag in (True, False):
                covered = {}
                for rank in range(4):
                    s0_a = rank * shard
                    s0_b = ((3 - rank) if zigzag else rank) * shard
                    for pos in range(s0_a, s0_a + shard):
                        covered[pos] = rank
                    for pos in range(half + s0_b, half + s0_b + shard):
                        covered[pos] = rank
                self.assertEqual(len(covered), total)
                for pos in range(total):
                    self.assertEqual(
                        policy.cp_suffix_owner_rank(
                            pos, half_tokens=half, shard_tokens=shard, cp_world_size=4, zigzag=zigzag
                        ),
                        covered[pos],
                    )
            # Dead row sentinel (-1) clamps safely into [0, 3].
            self.assertEqual(
                policy.cp_suffix_owner_rank(-1, half_tokens=half, shard_tokens=shard, cp_world_size=4, zigzag=True),
                0,
            )

    def test_cp_half_b_shared_mlp_overlaps_before_ch0_finish_dispatch(self):
        tree = ast.parse(DECODER_PATH.read_text(encoding="utf-8"), filename=str(DECODER_PATH))
        run_dp_ep_cp = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_run_dp_ep_cp":
                run_dp_ep_cp = node
                break
        self.assertIsNotNone(run_dp_ep_cp)
        lines = DECODER_PATH.read_text(encoding="utf-8").splitlines()
        body_src = "\n".join(lines[run_dp_ep_cp.lineno - 1 : run_dp_ep_cp.end_lineno])
        idx_p1 = body_src.index("p1 = ch1.start_dispatch(")
        idx_shared_b = body_src.index("shared_b = _run_shared_half(", idx_p1)
        idx_fin_a = body_src.index("ch0.finish_dispatch(", idx_p1)
        idx_comb_a = body_src.index("comb_p0 = ch0.start_combine(", idx_p1)
        idx_fin_b = body_src.index("ch1.finish_dispatch(", idx_p1)
        self.assertLess(idx_p1, idx_shared_b)
        self.assertLess(idx_shared_b, idx_fin_a)
        self.assertLess(idx_fin_a, idx_comb_a)
        self.assertLess(idx_comb_a, idx_fin_b)
        self.assertIn("dependencies=(shared_a, shared_b, *ch1_tok)", body_src)

    def test_dspark_context_and_draft_head_live_row_gating_thresholds(self):
        ctx_ns = _exec_functions(
            COMP_DSPARK_PATH,
            {
                "_DSPARK_CONTEXT_LIVE_MIN_ROWS",
                "_dspark_context_live_gating_eligible",
                "_dspark_context_benchmark_live_rows",
            },
        )
        eligible = ctx_ns["_dspark_context_live_gating_eligible"]
        bench = ctx_ns["_dspark_context_benchmark_live_rows"]
        self.assertFalse(eligible(16, False, True))
        self.assertTrue(eligible(32, False, True))
        self.assertTrue(eligible(128, False, True))
        self.assertFalse(eligible(64, True, True))
        self.assertFalse(eligible(64, False, False))
        # Two-thirds partial fill across all gated capacities; identical to max(128, 2*T//3) for T >= 192.
        self.assertEqual(bench(32), 21)
        self.assertEqual(bench(64), 42)
        self.assertEqual(bench(128), 85)
        self.assertEqual(bench(192), 128)
        self.assertEqual(bench(256), 170)

        head_ns = _exec_functions(
            REC_DSPARK_PATH,
            {
                "_DRAFT_HEAD_LIVE_GATING_MIN_ROWS",
                "_DRAFT_HEAD_BF16_SMALL_BAND_MAX_ROWS",
                "_DRAFT_HEAD_BF16_SINGLE_TILE_BAND_MAX_ROWS",
                "_draft_head_live_gating_enabled",
                "_draft_head_benchmark_live_rows",
            },
        )
        head_ok = head_ns["_draft_head_live_gating_enabled"]
        head_bench = head_ns["_draft_head_benchmark_live_rows"]
        # Quantized (MXFP8/NVFP4) heads gate every multi-row rung above 8 rows.
        self.assertFalse(head_ok(5, tensor_fp8_head=False, has_live_counts=True))
        self.assertFalse(head_ok(8, tensor_fp8_head=False, has_live_counts=True))
        self.assertTrue(head_ok(10, tensor_fp8_head=False, has_live_counts=True))
        self.assertTrue(head_ok(40, tensor_fp8_head=False, has_live_counts=True))
        self.assertTrue(head_ok(120, tensor_fp8_head=False, has_live_counts=True))
        self.assertTrue(head_ok(128, tensor_fp8_head=False, has_live_counts=True))
        self.assertFalse(head_ok(60, tensor_fp8_head=True, has_live_counts=True))
        self.assertFalse(head_ok(60, tensor_fp8_head=False, has_live_counts=False))
        # BF16 tensor heads gate <=32 and >128 rows, skipping the 33..128 single-M-tile band.
        self.assertFalse(head_ok(8, tensor_fp8_head=False, has_live_counts=True, bf16_tensor_head=True))
        self.assertTrue(head_ok(10, tensor_fp8_head=False, has_live_counts=True, bf16_tensor_head=True))
        self.assertTrue(head_ok(32, tensor_fp8_head=False, has_live_counts=True, bf16_tensor_head=True))
        self.assertFalse(head_ok(33, tensor_fp8_head=False, has_live_counts=True, bf16_tensor_head=True))
        self.assertFalse(head_ok(40, tensor_fp8_head=False, has_live_counts=True, bf16_tensor_head=True))
        self.assertFalse(head_ok(64, tensor_fp8_head=False, has_live_counts=True, bf16_tensor_head=True))
        self.assertFalse(head_ok(128, tensor_fp8_head=False, has_live_counts=True, bf16_tensor_head=True))
        self.assertTrue(head_ok(129, tensor_fp8_head=False, has_live_counts=True, bf16_tensor_head=True))
        self.assertTrue(head_ok(256, tensor_fp8_head=False, has_live_counts=True, bf16_tensor_head=True))
        self.assertEqual(head_bench(10), 6)
        self.assertEqual(head_bench(32), 21)
        self.assertEqual(head_bench(120), 80)
        self.assertEqual(head_bench(192), 128)
        self.assertEqual(head_bench(256), 170)

        # PreparedDraft.__init__ must pass bf16_tensor_head=isinstance(head, torch.Tensor).
        dspark_src = REC_DSPARK_PATH.read_text(encoding="utf-8")
        self.assertIn("bf16_tensor_head=isinstance(head, torch.Tensor)", dspark_src)


if __name__ == "__main__":
    unittest.main()

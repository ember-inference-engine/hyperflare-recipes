# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for DeepSeek-V4.1 PreparedLayer live-row gating."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"


def _load_layer_gating_helpers() -> dict[str, object]:
    src = DECODER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(DECODER_PATH))
    names = {
        "_LAYER_MHC_LIVE_GATING_MIN_TOKENS",
        "_LAYER_ROUTER_LIVE_GATING_MIN_TOKENS",
        "_LAYER_SHARED_LIVE_GATING_MIN_TOKENS",
        "_layer_benchmark_live_tokens",
        "_layer_mhc_live_gating_enabled",
        "_layer_router_live_gating_enabled",
        "_layer_shared_live_gating_enabled",
    }
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    selected.append(node)
                    break
    assert len(selected) == len(names), f"expected {names}, found {len(selected)} nodes"
    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict[str, object] = {}
    exec(compile(mod, str(DECODER_PATH), "exec"), ns)
    return ns


def _prepared_layer_method_source(method_name: str) -> str:
    src = DECODER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(DECODER_PATH))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "PreparedLayer":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    segment = ast.get_source_segment(src, item)
                    assert segment is not None
                    return segment
    raise AssertionError(f"PreparedLayer.{method_name} not found")


class TestDeepSeek41LayerLiveGatingStatic(unittest.TestCase):
    def test_mhc_router_and_shared_gating_thresholds(self):
        ns = _load_layer_gating_helpers()
        mhc_ok = ns["_layer_mhc_live_gating_enabled"]
        router_ok = ns["_layer_router_live_gating_enabled"]
        shared_ok = ns["_layer_shared_live_gating_enabled"]

        self.assertEqual(ns["_LAYER_MHC_LIVE_GATING_MIN_TOKENS"], 32)
        self.assertEqual(ns["_LAYER_ROUTER_LIVE_GATING_MIN_TOKENS"], 32)
        self.assertEqual(ns["_LAYER_SHARED_LIVE_GATING_MIN_TOKENS"], 64)

        base_mhc = dict(
            has_live_counts=True,
            dp_ep_cp=False,
            row_shard_dma=False,
            row_shard_roce=False,
            pipelined_attn_hc=False,
            pipelined_ffn=False,
            pipelined_attn=None,
        )
        # mHC & router gate at >= 32 across verify/prefill/draft and stay off below 32 or in decode.
        for tok in (1, 8, 16, 24, 31):
            self.assertFalse(mhc_ok("verify", tok, **base_mhc))
            self.assertFalse(router_ok("verify", tok, has_valid_tokens=True))
        for tok in (32, 39, 48, 64, 78, 80, 96, 128, 157, 160, 192, 512):
            for mode in ("verify", "prefill", "draft"):
                self.assertTrue(mhc_ok(mode, tok, **base_mhc))
                self.assertTrue(router_ok(mode, tok, has_valid_tokens=True))
            self.assertFalse(mhc_ok("decode", tok, **base_mhc))
            self.assertFalse(router_ok("decode", tok, has_valid_tokens=True))

        # mHC exclusions remain enforced.
        for flag in ("dp_ep_cp", "row_shard_dma", "row_shard_roce", "pipelined_attn_hc", "pipelined_ffn"):
            self.assertFalse(mhc_ok("verify", 128, **{**base_mhc, flag: True}))
        self.assertFalse(mhc_ok("verify", 128, **{**base_mhc, "pipelined_attn": "full"}))
        self.assertFalse(mhc_ok("verify", 128, **{**base_mhc, "has_live_counts": False}))
        self.assertFalse(router_ok("verify", 128, has_valid_tokens=False))

        # shared MLP gates at >= 64 only when ConcurrentSharedExpert is inactive.
        for tok in (1, 16, 32, 48, 63):
            self.assertFalse(
                shared_ok("verify", tok, has_valid_tokens=True, use_concurrent_shared=False)
            )
        for tok in (64, 78, 80, 96, 128, 157, 160, 192, 512):
            for mode in ("verify", "prefill", "draft"):
                self.assertTrue(
                    shared_ok(mode, tok, has_valid_tokens=True, use_concurrent_shared=False)
                )
                self.assertFalse(
                    shared_ok(mode, tok, has_valid_tokens=True, use_concurrent_shared=True)
                )
            self.assertFalse(
                shared_ok("decode", tok, has_valid_tokens=True, use_concurrent_shared=False)
            )
        self.assertFalse(
            shared_ok("verify", 128, has_valid_tokens=False, use_concurrent_shared=False)
        )

        for bad in (True, False, 1.5):
            with self.assertRaises(ValueError):
                mhc_ok("verify", bad, **base_mhc)
            with self.assertRaises(ValueError):
                router_ok("verify", bad, has_valid_tokens=True)
            with self.assertRaises(ValueError):
                shared_ok("verify", bad, has_valid_tokens=True, use_concurrent_shared=False)

    def test_layer_benchmark_live_tokens_preserves_wide_cache_and_partial_fill(self):
        ns = _load_layer_gating_helpers()
        bench = ns["_layer_benchmark_live_tokens"]

        expected_small = {
            32: 21,
            39: 26,
            48: 32,
            64: 42,
            78: 52,
            80: 53,
            96: 64,
            128: 85,
            157: 104,
            160: 106,
        }
        for rows, expected in expected_small.items():
            actual = bench(rows)
            self.assertEqual(actual, expected)
            self.assertGreaterEqual(actual, 1)
            self.assertLess(actual, rows)

        # >= 192 matches legacy max(128, (rows * 2) // 3) bit-for-bit.
        for rows in (192, 256, 314, 384, 512, 627, 768, 1024, 2048):
            self.assertEqual(bench(rows), max(128, (rows * 2) // 3))

        self.assertEqual(bench(1), 1)
        for bad in (0, -8, True, False, 32.0):
            with self.assertRaises(ValueError):
                bench(bad)

    def test_prepared_layer_init_and_tbo_route_strip_wiring(self):
        init_src = _prepared_layer_method_source("__init__")
        self.assertIn("_layer_mhc_live_gating_enabled(", init_src)
        self.assertIn("_layer_router_live_gating_enabled(", init_src)
        self.assertIn("_layer_shared_live_gating_enabled(", init_src)
        self.assertEqual(init_src.count("_layer_benchmark_live_tokens("), 3)
        self.assertIn("use_concurrent_shared =", init_src)
        self.assertNotIn("tokens >= 192", init_src)
        self.assertNotIn("router_norm.shape[0] >= 192", init_src)
        self.assertNotIn("shared_norm.shape[0] >= 192", init_src)

        for method in ("_run_dp_ep_ffn_tbo_dual_channel", "_run_dp_ep_ffn_tbo"):
            tbo_src = _prepared_layer_method_source(method)
            self.assertIn('getattr(self.router_projection, "live_tokens_gating", False)', tbo_src)
            self.assertIn("self.router_projection(norm_s, **router_proj_kwargs)", tbo_src)


if __name__ == "__main__":
    unittest.main()

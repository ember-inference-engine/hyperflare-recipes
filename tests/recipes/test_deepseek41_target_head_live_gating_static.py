# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for DeepSeek-V4.1 target LM-head live-row gating."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"


def _load_target_head_helpers() -> dict[str, object]:
    src = DECODER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(DECODER_PATH))
    names = {
        "_TARGET_HEAD_LIVE_GATING_MIN_ROWS",
        "_TARGET_HEAD_LIVE_GATING_SMALL_MAX_ROWS",
        "_TARGET_HEAD_LIVE_GATING_LARGE_MIN_ROWS",
        "_target_head_live_gating_enabled",
        "_target_head_benchmark_live_rows",
        "_effective_head_live_gating",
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


def _prepare_head_source() -> str:
    src = DECODER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(DECODER_PATH))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "PreparedDecoder":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_prepare_head":
                    segment = ast.get_source_segment(src, item)
                    assert segment is not None
                    return segment
    raise AssertionError("PreparedDecoder._prepare_head not found")


class TestDeepSeek41TargetHeadLiveGatingStatic(unittest.TestCase):
    def test_target_head_live_gating_thresholds_and_modes(self):
        ns = _load_target_head_helpers()
        min_rows = ns["_TARGET_HEAD_LIVE_GATING_MIN_ROWS"]
        enabled = ns["_target_head_live_gating_enabled"]

        self.assertEqual(min_rows, 8)
        self.assertEqual(ns["_TARGET_HEAD_LIVE_GATING_SMALL_MAX_ROWS"], 32)
        self.assertEqual(ns["_TARGET_HEAD_LIVE_GATING_LARGE_MIN_ROWS"], 128)
        # Small rungs (<= 8) stay ungated to leave C=1 / narrow decode untouched.
        for rows in (1, 2, 4, 6, 8):
            self.assertFalse(
                enabled("verify", rows, is_bf16_tensor_head=True, has_live_counts=True, compact_head=True)
            )
            self.assertFalse(
                enabled("verify", rows, is_bf16_tensor_head=True, has_live_counts=True, compact_head=False)
            )

        # Sub-capacity monolithic verify rungs (9..32 and > 128) enable live-row gating.
        for rows in (10, 12, 16, 20, 24, 32, 160, 192, 256, 384, 512, 1536):
            self.assertTrue(
                enabled("verify", rows, is_bf16_tensor_head=True, has_live_counts=True, compact_head=True)
            )
            self.assertTrue(
                enabled("verify", rows, is_bf16_tensor_head=True, has_live_counts=True, compact_head=False)
            )

        # Single-M-tile monolithic band (33..128) stays ungated without sub-capacity b12x tiles,
        # while chunked heads >= 128 stay gated so trailing empty chunks bypass the projection.
        for rows in (33, 39, 48, 64, 78, 80, 96, 128):
            self.assertFalse(
                enabled("verify", rows, is_bf16_tensor_head=True, has_live_counts=True, compact_head=True)
            )
            self.assertFalse(
                enabled("verify", rows, is_bf16_tensor_head=True, has_live_counts=True, compact_head=False)
            )
        for chunk_rows in (128, 256, 512):
            self.assertTrue(
                enabled(
                    "verify",
                    chunk_rows,
                    is_bf16_tensor_head=True,
                    has_live_counts=True,
                    compact_head=True,
                    chunked=True,
                )
            )
            self.assertTrue(
                enabled(
                    "verify",
                    chunk_rows,
                    is_bf16_tensor_head=True,
                    has_live_counts=True,
                    compact_head=False,
                    chunked=True,
                )
            )

        # Prefill gates only compact heads (where __call__ forwards live_counts[:1]).
        self.assertTrue(
            enabled("prefill", 24, is_bf16_tensor_head=True, has_live_counts=True, compact_head=True)
        )
        self.assertTrue(
            enabled("prefill", 256, is_bf16_tensor_head=True, has_live_counts=True, compact_head=True)
        )
        self.assertFalse(
            enabled("prefill", 24, is_bf16_tensor_head=True, has_live_counts=True, compact_head=False)
        )
        self.assertFalse(
            enabled("prefill", 256, is_bf16_tensor_head=True, has_live_counts=True, compact_head=False)
        )

        # Decode, missing live_counts, and non-tensor heads stay ungated.
        self.assertFalse(
            enabled("decode", 24, is_bf16_tensor_head=True, has_live_counts=True, compact_head=False)
        )
        self.assertFalse(
            enabled("decode", 256, is_bf16_tensor_head=True, has_live_counts=True, compact_head=True)
        )
        self.assertFalse(
            enabled("verify", 24, is_bf16_tensor_head=False, has_live_counts=True, compact_head=True)
        )
        self.assertFalse(
            enabled("verify", 24, is_bf16_tensor_head=True, has_live_counts=False, compact_head=True)
        )
        self.assertFalse(
            enabled(None, 24, is_bf16_tensor_head=True, has_live_counts=True, compact_head=True)
        )

        for bad in (True, False, 1.5, "64"):
            with self.assertRaises(ValueError):
                enabled("verify", bad, is_bf16_tensor_head=True, has_live_counts=True)

    def test_benchmark_live_rows_preserves_wide_cache_and_avoids_full_fill_saturation(self):
        ns = _load_target_head_helpers()
        bench = ns["_target_head_benchmark_live_rows"]

        # C=32 / mid-M buckets benchmark at 2/3 partial fill (strictly < capacity).
        expected_small = {
            10: 6,
            12: 8,
            16: 10,
            20: 13,
            24: 16,
            32: 21,
            39: 26,
            48: 32,
            64: 42,
            78: 52,
            80: 53,
            96: 64,
            128: 85,
            160: 106,
        }
        for rows, expected in expected_small.items():
            actual = bench(rows)
            self.assertEqual(actual, expected)
            self.assertGreaterEqual(actual, 1)
            self.assertLess(actual, rows)

        # All >= 192 buckets match legacy max(128, (rows * 2) // 3) exactly.
        for rows in (192, 256, 314, 384, 512, 627, 768, 1024, 1536):
            self.assertEqual(bench(rows), max(128, (rows * 2) // 3))

        self.assertEqual(bench(1), 1)
        for bad in (0, -4, True, False, 12.0):
            with self.assertRaises(ValueError):
                bench(bad)

    def test_prepare_head_wires_helpers_across_all_three_head_paths(self):
        src = _prepare_head_source()
        self.assertEqual(src.count("_target_head_live_gating_enabled("), 3)
        self.assertEqual(src.count("_target_head_benchmark_live_rows("), 3)
        self.assertEqual(src.count("_effective_head_live_gating("), 4)
        self.assertNotIn("head_rows > 128", src)
        self.assertNotIn("max(128, (head_rows * 2) // 3)", src)
        self.assertNotIn("max(128, (compact_chunk_rows * 2) // 3)", src)
        self.assertNotIn("max(128, (chunk_rows * 2) // 3)", src)

    def test_effective_head_live_gating_syncs_with_projection_capability(self):
        from types import SimpleNamespace

        ns = _load_target_head_helpers()
        effective = ns["_effective_head_live_gating"]

        # Requested False stays False regardless of projection attribute.
        self.assertFalse(effective(SimpleNamespace(projection=SimpleNamespace(live_tokens_gating=True)), False))
        # SM120 UnquantizedProjection (live_tokens_gating=True) stays True.
        self.assertTrue(effective(SimpleNamespace(projection=SimpleNamespace(live_tokens_gating=True)), True))
        # SM103 dense UnquantizedProjection (live_tokens_gating=False) disables effective flag.
        self.assertFalse(effective(SimpleNamespace(projection=SimpleNamespace(live_tokens_gating=False)), True))
        # Widened quantized wrapper delegates to inner QuantizedProjection.live_tokens_gating.
        widened_on = SimpleNamespace(projection=SimpleNamespace(projection=SimpleNamespace(live_tokens_gating=True)))
        widened_off = SimpleNamespace(projection=SimpleNamespace(projection=SimpleNamespace(live_tokens_gating=False)))
        self.assertTrue(effective(widened_on, True))
        self.assertFalse(effective(widened_off, True))
        # Minimal mock heads without projection attribute preserve requested flag.
        self.assertTrue(effective(SimpleNamespace(), True))


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static AST tests for DeepSeek-V4.1 attention and compressor live-row gating floors."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
ATTENTION_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "attention.py"
)

_EXPORTED_CONSTS = frozenset(
    {
        "_COMPRESSOR_VG_LIVE_GATING_MIN_TOKENS",
        "_ATTENTION_PROJECTION_LIVE_GATING_MIN_TOKENS",
        "_ATTENTION_MLA_LIVE_GATING_MIN_TOKENS",
    }
)
_EXPORTED_FUNCS = frozenset(
    {
        "_attention_benchmark_live_tokens",
        "_attention_mla_benchmark_live_tokens",
        "_compressor_vg_live_gating_enabled",
        "_attention_projection_live_gating_enabled",
        "_attention_mla_live_gating_enabled",
    }
)


def _load_attention_live_gating_symbols() -> tuple[ast.Module, dict[str, object]]:
    source = ATTENTION_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(ATTENTION_PATH))
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [
                t.id for t in node.targets if isinstance(t, ast.Name) and t.id in _EXPORTED_CONSTS
            ]
            if targets:
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in _EXPORTED_FUNCS:
            selected.append(node)
    namespace: dict[str, object] = {}
    mod = ast.Module(body=selected, type_ignores=[])
    exec(compile(mod, str(ATTENTION_PATH), "exec"), namespace)
    return tree, namespace


def _class_method(tree: ast.Module, class_name: str, method_name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"missing {class_name}.{method_name} in {ATTENTION_PATH}")


def _called_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
            names.add(child.func.id)
    return names


class DeepSeek41AttentionLiveGatingStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tree, cls.ns = _load_attention_live_gating_symbols()

    def test_floor_constants(self) -> None:
        self.assertEqual(self.ns["_COMPRESSOR_VG_LIVE_GATING_MIN_TOKENS"], 64)
        self.assertEqual(self.ns["_ATTENTION_PROJECTION_LIVE_GATING_MIN_TOKENS"], 64)
        self.assertEqual(self.ns["_ATTENTION_MLA_LIVE_GATING_MIN_TOKENS"], 96)

    def test_projection_benchmark_live_tokens_bounds_and_warm_cache_identity(self) -> None:
        bench = self.ns["_attention_benchmark_live_tokens"]
        self.assertEqual(bench(1), 1)
        for tokens in (32, 39, 48, 64, 78, 80, 96, 128, 160, 192, 256, 384, 512):
            live = bench(tokens)
            self.assertGreaterEqual(live, 1)
            self.assertLess(live, tokens)
            self.assertEqual(live, (tokens * 2) // 3)
        for tokens in range(192, 2049):
            self.assertEqual(bench(tokens), max(128, (tokens * 2) // 3))

    def test_mla_benchmark_live_tokens_bounds_and_warm_cache_identity(self) -> None:
        bench_mla = self.ns["_attention_mla_benchmark_live_tokens"]
        # Prefill preserves max(128, (tokens * 2) // 3) for every capacity >= 192.
        for tokens in range(192, 2049):
            self.assertEqual(
                bench_mla(tokens, mode="prefill"),
                max(128, (tokens * 2) // 3),
            )
        # Verify/draft preserves max(40, (tokens * 43) // 100) for every capacity >= 96.
        for tokens in range(96, 2049):
            self.assertEqual(
                bench_mla(tokens, mode="verify"),
                max(40, (tokens * 43) // 100),
            )
            self.assertEqual(
                bench_mla(tokens, mode="draft"),
                max(40, (tokens * 43) // 100),
            )
        # Smaller single-pass capacities stay strictly within [1, tokens] (no 40 > 39 overflow).
        expected_small = {32: 13, 33: 14, 39: 16, 48: 20, 64: 27, 78: 33, 80: 34, 95: 40}
        for tokens, expected in expected_small.items():
            actual = bench_mla(tokens, mode="verify")
            self.assertEqual(actual, expected)
            self.assertGreaterEqual(actual, 1)
            self.assertLess(actual, tokens)

    def test_compressor_vg_live_gating_policy(self) -> None:
        enabled = self.ns["_compressor_vg_live_gating_enabled"]
        for tokens in (64, 78, 80, 96, 128, 160, 256, 512):
            self.assertTrue(
                enabled(
                    row_shard=False,
                    proj_tokens=tokens,
                    compress_tokens=tokens,
                    has_live_counts=True,
                )
            )
        for tokens in (1, 16, 32, 39, 48, 63):
            self.assertFalse(
                enabled(
                    row_shard=False,
                    proj_tokens=tokens,
                    compress_tokens=tokens,
                    has_live_counts=True,
                )
            )
        self.assertFalse(
            enabled(row_shard=True, proj_tokens=128, compress_tokens=128, has_live_counts=True)
        )
        self.assertFalse(
            enabled(row_shard=False, proj_tokens=64, compress_tokens=128, has_live_counts=True)
        )
        self.assertFalse(
            enabled(row_shard=False, proj_tokens=128, compress_tokens=128, has_live_counts=False)
        )

    def test_attention_projection_live_gating_policy(self) -> None:
        enabled = self.ns["_attention_projection_live_gating_enabled"]
        for mode in ("verify", "prefill", "draft"):
            for tokens in (64, 78, 80, 96, 128, 160, 192, 256, 512):
                self.assertTrue(
                    enabled(
                        mode=mode,
                        sharded=False,
                        row_shard_attention=False,
                        prefix_tokens=tokens,
                        mla_tokens=tokens,
                        tokens=tokens,
                        has_live_counts=True,
                    )
                )
            for tokens in (1, 16, 32, 39, 48, 63):
                self.assertFalse(
                    enabled(
                        mode=mode,
                        sharded=False,
                        row_shard_attention=False,
                        prefix_tokens=tokens,
                        mla_tokens=tokens,
                        tokens=tokens,
                        has_live_counts=True,
                    )
                )
        base = dict(
            mode="verify",
            sharded=False,
            row_shard_attention=False,
            prefix_tokens=128,
            mla_tokens=128,
            tokens=128,
            has_live_counts=True,
        )
        self.assertFalse(enabled(**{**base, "mode": "decode"}))
        self.assertFalse(enabled(**{**base, "sharded": True}))
        self.assertFalse(enabled(**{**base, "row_shard_attention": True}))
        self.assertFalse(enabled(**{**base, "prefix_tokens": 64}))
        self.assertFalse(enabled(**{**base, "mla_tokens": 64}))
        self.assertFalse(enabled(**{**base, "has_live_counts": False}))

    def test_attention_mla_live_gating_policy(self) -> None:
        enabled = self.ns["_attention_mla_live_gating_enabled"]
        for mode in ("verify", "prefill", "draft"):
            for mla_mode in ("extend", "verify", "draft_extend"):
                for tokens in (96, 128, 256):
                    self.assertTrue(
                        enabled(
                            mode=mode,
                            mla_mode=mla_mode,
                            sharded=False,
                            row_shard_attention=False,
                            mla_tokens=tokens,
                            tokens=tokens,
                            has_live_counts=True,
                        )
                    )
                for tokens in (1, 8, 16, 24, 31, 32, 39, 48, 64, 78, 80, 95):
                    self.assertFalse(
                        enabled(
                            mode=mode,
                            mla_mode=mla_mode,
                            sharded=False,
                            row_shard_attention=False,
                            mla_tokens=tokens,
                            tokens=tokens,
                            has_live_counts=True,
                        )
                    )
        base = dict(
            mode="verify",
            mla_mode="extend",
            sharded=False,
            row_shard_attention=False,
            mla_tokens=96,
            tokens=96,
            has_live_counts=True,
        )
        self.assertFalse(enabled(**{**base, "mode": "decode"}))
        self.assertFalse(enabled(**{**base, "mla_mode": "decode"}))
        self.assertFalse(enabled(**{**base, "sharded": True}))
        self.assertFalse(enabled(**{**base, "row_shard_attention": True}))
        self.assertFalse(enabled(**{**base, "mla_tokens": 24}))
        self.assertFalse(enabled(**{**base, "has_live_counts": False}))

    def test_prepared_classes_wire_policy_helpers(self) -> None:
        comp_calls = _called_names(_class_method(self.tree, "PreparedCompressor", "__init__"))
        self.assertIn("_compressor_vg_live_gating_enabled", comp_calls)
        self.assertIn("_attention_benchmark_live_tokens", comp_calls)

        attn_calls = _called_names(_class_method(self.tree, "PreparedAttention", "__init__"))
        self.assertIn("_attention_projection_live_gating_enabled", attn_calls)
        self.assertIn("_attention_benchmark_live_tokens", attn_calls)
        self.assertIn("_attention_mla_live_gating_enabled", attn_calls)
        self.assertIn("_attention_mla_benchmark_live_tokens", attn_calls)


if __name__ == "__main__":
    unittest.main()

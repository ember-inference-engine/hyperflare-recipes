# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for DeepSeek-V4.1 Engram projection live-row gating."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
ENGRAM_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "engram.py"


def _load_engram_helpers() -> dict[str, object]:
    src = ENGRAM_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(ENGRAM_PATH))
    names = {
        "_ENGRAM_PROJECTION_LIVE_GATING_MIN_TOKENS",
        "_engram_projection_live_gating_enabled",
        "_engram_projection_benchmark_live_tokens",
    }
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id in names for target in node.targets):
                selected.append(node)
    assert selected
    namespace: dict[str, object] = {}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(ENGRAM_PATH), "exec"), namespace)
    return namespace


class TestEngramLiveGatingStatic(unittest.TestCase):
    def setUp(self) -> None:
        self.ns = _load_engram_helpers()
        self.enabled = self.ns["_engram_projection_live_gating_enabled"]
        self.benchmark_live = self.ns["_engram_projection_benchmark_live_tokens"]

    def _call(self, tokens: int, **overrides: bool) -> bool:
        kwargs = {
            "has_row_shard_indices": False,
            "sharded": False,
            "local_full_projection": False,
            "tokens": tokens,
            "has_live_counts": True,
        }
        kwargs.update(overrides)
        return self.enabled(**kwargs)

    def test_floor_matches_64_row_b12x_m_tile(self) -> None:
        self.assertEqual(self.ns["_ENGRAM_PROJECTION_LIVE_GATING_MIN_TOKENS"], 64)
        self.assertFalse(self._call(0))
        self.assertFalse(self._call(64))
        self.assertTrue(self._call(65))
        self.assertTrue(self._call(96))
        self.assertTrue(self._call(128))
        self.assertTrue(self._call(192))

    def test_safety_guards_are_preserved(self) -> None:
        for tokens in (32, 65, 128, 192, 512):
            self.assertFalse(self._call(tokens, has_row_shard_indices=True))
            self.assertFalse(self._call(tokens, sharded=True, local_full_projection=False))
            self.assertFalse(self._call(tokens, has_live_counts=False))
            self.assertEqual(
                self._call(tokens, sharded=True, local_full_projection=True),
                tokens > 64,
            )

    def test_two_m_tile_skip_at_65_to_128_tokens(self) -> None:
        # QuantizedProjection passes actual row count with expected_m unset below
        # the 2048-row MXFP8 prefill threshold; for n=25600 > 1536 b12x policy's
        # wide-N MXFP8 fallback selects (64, 128), so tokens 65..128 span 2 M tiles.
        # An explicit expected_m hint in 65..128 falls to (32, 128) (tile_m <= 64).
        for tokens in (65, 78, 80, 96, 128):
            self.assertTrue(self._call(tokens))
            self.assertEqual(math.ceil(tokens / 64), 2)
            self.assertEqual(math.ceil(40 / 64), 1)
            self.assertLess(math.ceil(40 / 64), math.ceil(tokens / 64))

    def test_benchmark_live_tokens_never_exceeds_tokens_and_preserves_old_keys(self) -> None:
        # Newly gated 65..128-row graphs tune at 2/3 partial fill clamped to tokens;
        # previous >=129 keys stay bit-identical max(128, 2/3 * tokens).
        for tokens in (65, 78, 80, 96, 128):
            expected = min(tokens, max(1, (tokens * 2) // 3))
            self.assertEqual(self.benchmark_live(tokens), expected)
            self.assertLessEqual(self.benchmark_live(tokens), tokens)
            self.assertLess(self.benchmark_live(tokens), tokens)
        for tokens in (129, 191, 192, 256, 512, 1536):
            expected = max(128, (tokens * 2) // 3)
            self.assertEqual(self.benchmark_live(tokens), expected)
            self.assertLessEqual(self.benchmark_live(tokens), tokens)
        self.assertEqual(self.benchmark_live(192), 128)
        self.assertEqual(self.benchmark_live(191), 128)

    def test_source_wires_helper_and_keeps_benchmark_formula(self) -> None:
        src = ENGRAM_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(ENGRAM_PATH))
        prepared = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PreparedEngram"
        )
        init = next(
            node for node in prepared.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        calls = [
            node
            for node in ast.walk(init)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_engram_projection_live_gating_enabled"
        ]
        self.assertEqual(len(calls), 1)
        keywords = {kw.arg: kw.value for kw in calls[0].keywords}
        self.assertEqual(
            set(keywords),
            {
                "has_row_shard_indices",
                "sharded",
                "local_full_projection",
                "tokens",
                "has_live_counts",
            },
        )
        self.assertIn('"benchmark_live_tokens"', src)
        self.assertIn("_engram_projection_benchmark_live_tokens(tokens)", src)
        self.assertIn("max(128, (tokens * 2) // 3)", src)


if __name__ == "__main__":
    unittest.main()

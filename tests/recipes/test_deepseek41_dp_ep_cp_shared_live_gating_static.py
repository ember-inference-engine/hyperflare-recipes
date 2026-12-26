# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks for the dp_ep_cp shared-MLP live-gating floor and benchmark clamp."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"


def _exec_nodes(names: set[str]) -> dict[str, object]:
    tree = ast.parse(DECODER_PATH.read_text(encoding="utf-8"), filename=str(DECODER_PATH))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & names:
                selected.append(node)
    module = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(module)
    ns: dict[str, object] = {}
    exec(compile(module, str(DECODER_PATH), "exec"), ns)
    return ns


NS = _exec_nodes({"_dp_ep_cp_shared_live_kwargs", "_DP_EP_CP_SHARED_LIVE_GATING_MIN_TOKENS"})
shared_kwargs = NS["_dp_ep_cp_shared_live_kwargs"]
FLOOR = NS["_DP_EP_CP_SHARED_LIVE_GATING_MIN_TOKENS"]


class TestDpEpCpSharedLiveGating(unittest.TestCase):
    def test_floor_matches_64_row_tile(self):
        self.assertEqual(FLOOR, 64)
        self.assertEqual(shared_kwargs(63, True), {})
        self.assertEqual(
            shared_kwargs(64, True),
            {"live_tokens_gating": True, "benchmark_live_tokens": 42},
        )
        self.assertEqual(shared_kwargs(64, False), {})

    def test_benchmark_is_clamped_to_partial_fill_for_small_tile_buckets(self):
        for rows, expected in ((65, 43), (96, 64), (127, 84), (128, 85), (191, 127)):
            with self.subTest(rows=rows):
                self.assertEqual(
                    shared_kwargs(rows, True),
                    {"live_tokens_gating": True, "benchmark_live_tokens": expected},
                )
                self.assertLessEqual(expected, rows)

    def test_legacy_benchmark_preserved_at_192_and_above(self):
        for rows in (192, 193, 194, 256, 512, 1024, 4096):
            expected = max(128, (rows * 2) // 3)
            self.assertEqual(
                shared_kwargs(rows, True)["benchmark_live_tokens"],
                expected,
            )
            self.assertLessEqual(expected, rows)

    def test_invalid_rows_fail_closed(self):
        for bad in (0, -1, True, 64.0, "64"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    shared_kwargs(bad, True)

    def test_prepared_layer_dp_ep_cp_branch_uses_helper_and_keeps_decode_hunk(self):
        source = DECODER_PATH.read_text(encoding="utf-8")
        self.assertIn(
            "shared_live_kwargs = _dp_ep_cp_shared_live_kwargs(st, self.has_valid_tokens)",
            source,
        )
        # Only the dp_ep_cp shared-MLP site had both the 192 floor and 128 clamp;
        # ensure that legacy pair is gone from the source.
        self.assertNotIn("if (self.has_valid_tokens and st >= 192)", source)
        self.assertNotIn('"benchmark_live_tokens": max(128, (st * 2) // 3)', source)


if __name__ == "__main__":
    unittest.main()

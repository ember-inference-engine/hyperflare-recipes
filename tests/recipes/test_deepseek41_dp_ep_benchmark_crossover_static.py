# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for the DP-EP benchmark representative M128 crossover boundary."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"
HELPER_NAMES = {
    "_DP_EP_HETERO_ENVELOPE_MIN_TOKENS",
    "_DP_EP_SMALL_M_BENCH_TOKENS",
    "_DP_EP_HETERO_M128_BENCH_FLOOR_TOKENS",
    "_DP_EP_M128_MIN_ROUTED_ROWS",
    "_DP_EP_M128_ROWS_PER_EXPERT",
    "_dp_ep_benchmark_live_tokens",
}


def _decoder_tree():
    return ast.parse(DECODER_PATH.read_text(encoding="utf-8"), filename=str(DECODER_PATH))


def _load_helper():
    tree = _decoder_tree()
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_dp_ep_benchmark_live_tokens":
            selected.append(node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in HELPER_NAMES:
                selected.append(node)
    assert {getattr(node, "name", None) or node.targets[0].id for node in selected} == HELPER_NAMES
    module = ast.Module(body=selected, type_ignores=[])
    namespace: dict[str, object] = {}
    exec(compile(module, str(DECODER_PATH), "exec"), namespace)
    return namespace["_dp_ep_benchmark_live_tokens"]


def _calls_helper(tree, name):
    return [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
    ]


class TestDpEpBenchmarkCrossoverStatic(unittest.TestCase):
    def test_exact_equality_non_prefill_joins_small_band_prefill_keeps_1024(self):
        helper = _load_helper()
        # Target E=96, T=128, world 4: ep_nom=512 and 512*6 == 32*96 == 3072.
        for mode in ("decode", "verify", "draft"):
            with self.subTest(mode=mode):
                self.assertEqual(
                    helper(
                        world_size=4, max_local_tokens=128, max_ep_tokens=12288,
                        num_experts=96, top_k=6, mode=mode,
                    ),
                    256,
                )
        # The 128-token terminal_prefill suffix keeps the existing 1024 mapping.
        self.assertEqual(
            helper(
                world_size=4, max_local_tokens=128, max_ep_tokens=12288,
                num_experts=96, top_k=6, mode="prefill",
            ),
            1024,
        )
        # E>=98 at the same T=128 was already below the crossover (3136 > 3072)
        # and is unchanged for prefill and non-prefill graphs.
        for mode in ("verify", "prefill"):
            with self.subTest(num_experts=98, mode=mode):
                self.assertEqual(
                    helper(
                        world_size=4, max_local_tokens=128, max_ep_tokens=12288,
                        num_experts=98, top_k=6, mode=mode,
                    ),
                    256,
                )
        # Single-rank boundary: 511*6 < 3072; 512*6 == 3072 splits on mode;
        # 513*6 > 3072 keeps 1024 for every mode.
        for max_local, mode, expected in (
            (511, "verify", 256),
            (511, "prefill", 256),
            (512, "decode", 256),
            (512, "verify", 256),
            (512, "prefill", 1024),
            (513, "decode", 1024),
            (513, "verify", 1024),
            (513, "prefill", 1024),
        ):
            with self.subTest(max_local=max_local, mode=mode):
                self.assertEqual(
                    helper(
                        world_size=1,
                        max_local_tokens=max_local,
                        max_ep_tokens=12288,
                        num_experts=96,
                        top_k=6,
                        mode=mode,
                    ),
                    expected,
                )
        # E=64, top_k=4 equality: 512*4 == 32*64 == 2048.
        self.assertEqual(
            helper(
                world_size=1, max_local_tokens=512, max_ep_tokens=12288,
                num_experts=64, top_k=4, mode="verify",
            ),
            256,
        )
        self.assertEqual(
            helper(
                world_size=1, max_local_tokens=512, max_ep_tokens=12288,
                num_experts=64, top_k=4, mode="prefill",
            ),
            1024,
        )
        # Mode is a required keyword argument; the retired reserve_sms kwarg fails closed.
        with self.assertRaises(TypeError):
            helper(world_size=4, max_local_tokens=128, max_ep_tokens=12288, num_experts=96, top_k=6)
        with self.assertRaises(TypeError):
            helper(
                world_size=4, max_local_tokens=128, max_ep_tokens=12288,
                num_experts=96, top_k=6, mode="verify", reserve_sms=2,
            )

    def test_non_equality_bands_and_guards_are_unchanged(self):
        helper = _load_helper()
        # Draft E=32, top_k=3: sparse small-M band and above-1024 nominal fleet target.
        for max_local, expected in ((1, 256), (80, 256), (112, 256), (320, 1280), (1280, None)):
            with self.subTest(max_local=max_local):
                self.assertEqual(
                    helper(
                        world_size=4,
                        max_local_tokens=max_local,
                        max_ep_tokens=5120,
                        num_experts=32,
                        top_k=3,
                        mode="draft",
                    ),
                    expected,
                )
        # Target E=96 above the crossover: T=129/157 keep 1024; T=314 uses ep_nom.
        for max_local in (129, 157):
            with self.subTest(max_local=max_local):
                self.assertEqual(
                    helper(
                        world_size=4, max_local_tokens=max_local, max_ep_tokens=12288,
                        num_experts=96, top_k=6, mode="verify",
                    ),
                    1024,
                )
        self.assertEqual(
            helper(
                world_size=4, max_local_tokens=314, max_ep_tokens=12288,
                num_experts=96, top_k=6, mode="verify",
            ),
            1256,
        )
        self.assertIsNone(
            helper(
                world_size=4, max_local_tokens=3072, max_ep_tokens=12288,
                num_experts=96, top_k=6, mode="verify",
            )
        )
        # Non-hetero, sub-2048 HeteroSplit, high-top_k cap, and validation guards.
        self.assertIsNone(
            helper(world_size=4, max_local_tokens=64, max_ep_tokens=256,
                   num_experts=96, top_k=6, mode="verify")
        )
        self.assertEqual(
            helper(world_size=4, max_local_tokens=16, max_ep_tokens=1024,
                   num_experts=96, top_k=6, mode="verify"),
            64,
        )
        self.assertEqual(
            helper(world_size=4, max_local_tokens=16, max_ep_tokens=4096,
                   num_experts=16, top_k=8, mode="verify"),
            255,
        )
        valid = dict(
            world_size=4, max_local_tokens=64, max_ep_tokens=12288,
            num_experts=96, top_k=6, mode="verify",
        )
        for field in ("world_size", "max_local_tokens", "max_ep_tokens", "num_experts", "top_k"):
            for bad in (0, -1, True, 1.5):
                with self.subTest(field=field, bad=bad):
                    with self.assertRaisesRegex(ValueError, f"{field} must be a positive integer"):
                        helper(**{**valid, field: bad})
        for bad in (None, "", "chunk", 1, True):
            with self.subTest(mode=bad):
                with self.assertRaisesRegex(
                    ValueError, "mode must be 'prefill', 'decode', 'verify', or 'draft'"
                ):
                    helper(**{**valid, "mode": bad})

    def test_exact_equality_reuses_existing_small_m_p5_obligation(self):
        helper = _load_helper()
        # T=96 decode/verify already creates the 256-token small-M target key; T=128
        # decode/verify shares that obligation instead of creating a 1024 key.
        for mode in ("decode", "verify"):
            live_96 = helper(
                world_size=4, max_local_tokens=96, max_ep_tokens=12288,
                num_experts=96, top_k=6, mode=mode,
            )
            live_128 = helper(
                world_size=4, max_local_tokens=128, max_ep_tokens=12288,
                num_experts=96, top_k=6, mode=mode,
            )
            self.assertEqual(live_96, 256)
            self.assertEqual(live_128, live_96)
        # Prefill T=128 keeps the 1024 live already used by prefill T=256/512/1024.
        self.assertEqual(
            helper(
                world_size=4, max_local_tokens=128, max_ep_tokens=12288,
                num_experts=96, top_k=6, mode="prefill",
            ),
            1024,
        )
        for max_local, expected in ((256, 1024), (512, 2048), (1024, 4096)):
            with self.subTest(max_local=max_local):
                self.assertEqual(
                    helper(
                        world_size=4, max_local_tokens=max_local, max_ep_tokens=12288,
                        num_experts=96, top_k=6, mode="prefill",
                    ),
                    expected,
                )
        # Above-equality non-prefill graphs still populate the 1024 target key.
        self.assertEqual(
            helper(
                world_size=4, max_local_tokens=157, max_ep_tokens=12288,
                num_experts=96, top_k=6, mode="verify",
            ),
            1024,
        )
        # Draft proposals keep their existing 256 small-M band for b<=32 and 1024+
        # representative at b=64, so no draft obligation changes.
        for max_local, expected in ((5, 256), (160, 256), (320, 1280), (1280, None)):
            with self.subTest(draft_max_local=max_local):
                self.assertEqual(
                    helper(
                        world_size=4, max_local_tokens=max_local, max_ep_tokens=5120,
                        num_experts=32, top_k=3, mode="draft",
                    ),
                    expected,
                )

    def test_crossover_is_strict_and_all_call_sites_forward_mode(self):
        tree = _decoder_tree()
        function = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_dp_ep_benchmark_live_tokens"
        )
        boundary_ops = []
        for node in ast.walk(function):
            if not isinstance(node, ast.Compare):
                continue
            if len(node.ops) != 1 or not isinstance(node.ops[0], (ast.Gt, ast.GtE)):
                continue
            if any(
                isinstance(operand, ast.Name) and operand.id == "m128_crossover_rows"
                for operand in (*node.comparators, node.left)
            ):
                boundary_ops.append(node.ops[0])
        self.assertEqual(len(boundary_ops), 1)
        self.assertIsInstance(boundary_ops[0], ast.Gt)
        arguments = [arg.arg for arg in function.args.kwonlyargs]
        self.assertIn("mode", arguments)
        self.assertNotIn("reserve_sms", arguments)
        calls = _calls_helper(tree, "_dp_ep_benchmark_live_tokens")
        self.assertEqual(len(calls), 3)
        for call in calls:
            keywords = {kw.arg: kw.value for kw in call.keywords}
            self.assertIn("mode", keywords)
            self.assertNotIn("reserve_sms", keywords)
        prefill_literal_calls = [
            node for node in calls
            if isinstance(node.keywords[[kw.arg for kw in node.keywords].index("mode")].value, ast.Constant)
            and node.keywords[[kw.arg for kw in node.keywords].index("mode")].value.value == "prefill"
        ]
        self.assertEqual(len(prefill_literal_calls), 1)


if __name__ == "__main__":
    unittest.main()

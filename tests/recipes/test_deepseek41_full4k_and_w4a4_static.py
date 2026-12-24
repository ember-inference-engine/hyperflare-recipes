# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only contract tests for full-4K packed prefill and W4A4_MX / live-tokens wiring."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse(rel_path: str) -> ast.Module:
    return ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path)


class Full4KPackedPrefillStaticTest(unittest.TestCase):
    def setUp(self) -> None:
        self.packed = _load_module(
            "test_packed_prefill_mod",
            "hyperflare_recipes/components/packed_prefill.py",
        )

    def test_default_shapes_unchanged_when_full_4k_false(self) -> None:
        default_shapes = self.packed.packed_prefill_shapes(
            enabled=True,
            max_active=1024,
            request_capacity=256,
            prefill_chunk_size=4096,
            include_wide=False,
            include_full_4k=False,
        )
        self.assertEqual(default_shapes, self.packed.DEFAULT_PACKED_PREFILL_CANDIDATES)

        wide_shapes = self.packed.packed_prefill_shapes(
            enabled=True,
            max_active=1024,
            request_capacity=256,
            prefill_chunk_size=4096,
            include_wide=True,
            include_full_4k=False,
        )
        self.assertEqual(
            wide_shapes,
            self.packed.DEFAULT_PACKED_PREFILL_CANDIDATES
            + self.packed.WIDE_PACKED_PREFILL_CANDIDATES,
        )

    def test_full_4k_terminal_and_encoder_shapes_respect_suffix_and_chunk_bounds(self) -> None:
        shapes = self.packed.packed_prefill_shapes(
            enabled=True,
            max_active=1024,
            request_capacity=256,
            prefill_chunk_size=4096,
            include_wide=False,
            include_full_4k=True,
        )
        expected = (
            self.packed.DEFAULT_PACKED_PREFILL_CANDIDATES
            + self.packed.WIDE_PACKED_PREFILL_CANDIDATES
            + self.packed.FULL_4K_WIDE_PACKED_PREFILL_CANDIDATES
        )
        self.assertEqual(shapes, expected)
        for batch, width, packed in shapes:
            self.assertLessEqual(packed, 4096)
            # Bounded decoder suffix replay is at most min(width, 128) per request -> <= 2048 rows.
            self.assertLessEqual(batch * min(width, 128), 2048)

        # When prefill_chunk_size is 2048, 4096 shapes must filter out cleanly.
        shapes_2k = self.packed.packed_prefill_shapes(
            enabled=True,
            max_active=1024,
            request_capacity=256,
            prefill_chunk_size=2048,
            include_full_4k=True,
        )
        self.assertTrue(all(packed <= 2048 for _, _, packed in shapes_2k))

        enc_shapes = self.packed.packed_encoder_prefill_shapes(
            enabled=True,
            max_active=1024,
            request_capacity=256,
            prefill_chunk_size=4096,
        )
        self.assertEqual(enc_shapes, ((2, 2048, 4096), (4, 1024, 4096), (8, 512, 4096)))
        self.assertEqual(
            self.packed.packed_encoder_prefill_shapes(
                enabled=False,
                max_active=1024,
                request_capacity=256,
                prefill_chunk_size=4096,
            ),
            (),
        )
        self.assertEqual(
            self.packed.packed_encoder_prefill_shapes(
                enabled=True,
                max_active=1024,
                request_capacity=256,
                prefill_chunk_size=2048,
            ),
            (),
        )

    def test_packed_encoder_graph_naming(self) -> None:
        self.assertEqual(
            self.packed.packed_encoder_prefill_graph_name(4, 1024, 4096),
            "packed-prefill-b4-w1024-p4096",
        )
        self.assertEqual(
            self.packed.packed_encoder_prefill_graph_name(2, 2048, 4096, suffix="-no-mtp"),
            "packed-prefill-b2-w2048-p4096-no-mtp",
        )


class DeepSeek41RecipeAndWiringStaticTest(unittest.TestCase):
    def test_recipe_parameters_declared_default_off_and_not_in_default_manifest(self) -> None:
        src = (REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/recipe.py").read_text(
            encoding="utf-8"
        )
        for flag in (
            "--full-4k-packed-prefill",
            "--prefill-w4a4-mx",
            "--prefill-w4a4-mx-p1-only",
        ):
            self.assertIn(flag, src)
        # Preserve existing test_deepseek41_dp_ep contract: ep_dispatch_codec stays mxfp8/bf16.
        self.assertIn('choices=("mxfp8", "bf16")', src)
        # Default-OFF flags must be omitted from manifest_parameters when False.
        for attr in ("full_4k_packed_prefill", "prefill_w4a4_mx", "prefill_w4a4_mx_p1_only"):
            self.assertIn(f"if not self.{attr}:", src)
        # Validation guards must exist.
        self.assertIn("if self.full_4k_packed_prefill and not self.packed_prefill:", src)
        self.assertIn("if self.prefill_w4a4_mx_p1_only and not self.prefill_w4a4_mx:", src)
        # No environment-variable behavior switches (Design-Review Principle 10).
        for rel in (
            "hyperflare_recipes/components/packed_prefill.py",
            "hyperflare_recipes/components/linear.py",
            "hyperflare_recipes/components/moe.py",
            "hyperflare_recipes/recipes/deepseek41/recipe.py",
            "hyperflare_recipes/recipes/deepseek41/decoder.py",
            "hyperflare_recipes/recipes/deepseek41/bootstrap.py",
        ):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("B12X_PREFILL_LIVE_TOKENS_GATING", text)
            self.assertNotIn("os.environ", text)

    def test_moe_w4a4_wiring_and_feature_detection(self) -> None:
        tree = _parse("hyperflare_recipes/components/moe.py")
        fn_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        self.assertIn("supports_execution_w4a4_mx", fn_names)

        src = (REPO_ROOT / "hyperflare_recipes/components/moe.py").read_text(encoding="utf-8")
        self.assertIn("w4a4_mx_activations: bool = False", src)
        self.assertIn("w4a4_mx_p1_only: bool = False", src)
        self.assertIn('w4a4_capacity_kwargs["w4a4_mx_activations"] = True', src)
        self.assertIn('w4a4_capacity_kwargs["w4a4_mx_p1_only"] = True', src)
        # Unsupported backends must fail explicitly when w4a4_mx is requested.
        self.assertIn("does not support w4a4_mx_activations / w4a4_mx_p1_only", src)

    def test_linear_live_tokens_forwarding_helper(self) -> None:
        tree = _parse("hyperflare_recipes/components/linear.py")
        fn_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        self.assertIn("_callable_accepts_kwarg", fn_names)

        src = (REPO_ROOT / "hyperflare_recipes/components/linear.py").read_text(encoding="utf-8")
        self.assertIn("live_tokens: torch.Tensor | None = None", src)
        self.assertIn('_callable_accepts_kwarg(gemm.mxfp8_mm_bases, "live_tokens")', src)
        self.assertIn('_callable_accepts_kwarg(blockscaled.mm, "live_tokens")', src)

    def test_decoder_and_bootstrap_w4a4_and_packed_encoder_plumbing(self) -> None:
        decoder_src = (
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/decoder.py"
        ).read_text(encoding="utf-8")
        self.assertIn("prefill_w4a4_mx: bool = False", decoder_src)
        self.assertIn("prefill_w4a4_mx_p1_only: bool = False", decoder_src)
        self.assertIn('"w4a4_mx_activations": True', decoder_src)
        self.assertIn('"w4a4_mx_p1_only": bool(prefill_w4a4_mx_p1_only)', decoder_src)

        bootstrap_src = (
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"
        ).read_text(encoding="utf-8")
        self.assertIn("include_full_4k=self.full_4k_packed_prefill", bootstrap_src)
        self.assertIn("def packed_encoder_prefill_shapes(self)", bootstrap_src)
        self.assertIn("packed_encoder_prefill_graph_name(", bootstrap_src)
        self.assertIn('tuning_payload["prefill_w4a4_mx"] = True', bootstrap_src)
        self.assertIn('tuning_payload["prefill_w4a4_mx_p1_only"] = True', bootstrap_src)
        # Packed EncoderOnly graphs must be emitted with encoder_only=True, sample=False, kind="prefill".
        self.assertIn("for batch_rows, req_tokens, packed_tokens in packed_encoder_prefill_catalog:", bootstrap_src)
        self.assertIn('add(\n                    name, forward, "prefill", batch_rows, req_tokens,', bootstrap_src)

    def test_prepared_mlp_and_dp_ep_shared_forward_live_tokens(self) -> None:
        try:
            import torch
            from hyperflare_recipes.components.linear import QuantizedProjection
            from hyperflare_recipes.components.mlp import PreparedMLP
            from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer
        except ImportError:
            self.skipTest("requires torch + hyperflare_recipes runtime imports")

        # 1. PreparedMLP forwards live_tokens to QuantizedProjection up/down calls.
        seen_up: list[object] = []
        seen_down: list[object] = []

        class _FakeQuantProj(QuantizedProjection):
            def __init__(self, log: list[object]):
                self._log = log

            def __call__(self, source, output=None, *, encoded_bases=None, weight=None, live_tokens=None):
                del output, encoded_bases, weight
                self._log.append(live_tokens)
                return source

        mlp = object.__new__(PreparedMLP)
        mlp.up_projection = _FakeQuantProj(seen_up)
        mlp.down_projection = _FakeQuantProj(seen_down)
        mlp.fused_swiglu_down = None
        mlp.gate_up = torch.zeros((4, 8), dtype=torch.bfloat16)
        mlp.intermediate = torch.zeros((4, 4), dtype=torch.bfloat16)
        mlp.output = torch.zeros((4, 4), dtype=torch.bfloat16)
        mlp.swiglu_limit = float("inf")
        mlp.round_silu = True
        mlp.activation_plan = None
        mlp._functional_layout = None

        live = torch.tensor([2], dtype=torch.int32)
        src = torch.zeros((4, 4), dtype=torch.bfloat16)
        from unittest import mock

        with mock.patch("hyperflare_recipes.components.mlp.hyperconnection.run_swiglu"):
            mlp(src, live_tokens=live)
            mlp(src)
        self.assertEqual(seen_up, [live, None])
        self.assertEqual(seen_down, [live, None])

        # 2. DP-EP _run_dp_ep_ffn forwards live_local into shared PreparedMLP.
        shared_seen: list[object] = []

        class _FakeShared:
            accepts_live_tokens = True

            def __call__(self, x, *, live_tokens=None):
                shared_seen.append(live_tokens)
                return x

        class _FakeEp:
            ep_valid_tokens = None

            def start_dispatch(self, norm, ids, weights, *, live_local=None, dependencies=()):
                del ids, weights, live_local, dependencies
                return norm

            def finish_dispatch(self, pending, *, dependencies=()):
                del dependencies
                return pending, None, None, None

            def combine(self, ep_out, *, addend=None, live_local=None):
                del addend, live_local
                return ep_out

        layer = object.__new__(PreparedLayer)
        layer.ep_num_strips = 1
        layer.ep_a2a = _FakeEp()
        layer.shared = _FakeShared()
        layer.experts = lambda vals, ids, weights, a_scales=None, **kw: vals
        layer._run_dp_ep_ffn(src, None, None, live_local=live)
        layer._run_dp_ep_ffn(src, None, None, live_local=None)
        self.assertEqual(shared_seen, [live, None])


if __name__ == "__main__":
    unittest.main()

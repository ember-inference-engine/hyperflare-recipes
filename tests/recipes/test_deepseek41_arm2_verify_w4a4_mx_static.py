# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for DP-EP verify and draft W4A4_MX routing and manifest contracts."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_w4a4_helper():
    """Extract and exec _dp_ep_w4a4_mx_kwargs from decoder.py without importing torch."""
    decoder_path = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"
    tree = ast.parse(decoder_path.read_text(encoding="utf-8"), filename=str(decoder_path))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in (
                    "_DP_EP_VERIFY_W4A4_MX_MIN_TOKENS_DEFAULT",
                    "_DRAFT_W4A4_MX_MIN_TOKENS",
                ):
                    selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "_dp_ep_w4a4_mx_kwargs":
            selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict[str, object] = {}
    exec(compile(mod, str(decoder_path), "exec"), ns)
    return ns["_dp_ep_w4a4_mx_kwargs"]


def _load_qualify_flag_sets():
    qualify_path = REPO_ROOT / "qualify" / "deepseek41_dp_ep.py"
    tree = ast.parse(qualify_path.read_text(encoding="utf-8"), filename=str(qualify_path))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in (
                    "_DP_EP_VALUE_FLAGS",
                    "_DP_EP_BOOL_FLAGS",
                ):
                    call = node.value
                    assert isinstance(call, ast.Call)
                    found[target.id] = ast.literal_eval(call.args[0])
    return found


class TestArm2VerifyAndDraftW4a4MxStatic(unittest.TestCase):
    def test_w4a4_mx_kwargs_policy_matrix(self):
        select = _load_w4a4_helper()

        # Default off: zero activation changes on any mode or shape.
        for mode in ("decode", "verify", "draft", "prefill"):
            for tokens in (1, 78, 96, 128, 192, 512, 4096):
                self.assertEqual(
                    select(
                        mode=mode,
                        tokens=tokens,
                        prefill_w4a4_mx=False,
                        prefill_w4a4_mx_p1_only=False,
                        dp_ep_verify_w4a4_mx=False,
                        dp_ep_verify_w4a4_mx_p1_only=False,
                        draft_w4a4_mx=False,
                    ),
                    {},
                )

        # Wide verify gating with default threshold 128.
        for tokens in (6, 48, 78, 96, 127):
            self.assertEqual(
                select(
                    mode="verify",
                    tokens=tokens,
                    prefill_w4a4_mx=False,
                    prefill_w4a4_mx_p1_only=False,
                    dp_ep_verify_w4a4_mx=True,
                ),
                {},
            )
        for tokens in (128, 192, 384):
            self.assertEqual(
                select(
                    mode="verify",
                    tokens=tokens,
                    prefill_w4a4_mx=False,
                    prefill_w4a4_mx_p1_only=False,
                    dp_ep_verify_w4a4_mx=True,
                ),
                {"w4a4_mx_activations": True, "w4a4_mx_p1_only": False},
            )
        # Hybrid P1-only verify and custom min_tokens threshold.
        self.assertEqual(
            select(
                mode="verify",
                tokens=96,
                prefill_w4a4_mx=False,
                prefill_w4a4_mx_p1_only=False,
                dp_ep_verify_w4a4_mx=True,
                dp_ep_verify_w4a4_mx_p1_only=True,
                dp_ep_verify_w4a4_mx_min_tokens=96,
            ),
            {"w4a4_mx_activations": True, "w4a4_mx_p1_only": True},
        )
        # Decode never activates W4A4_MX even with all flags enabled.
        self.assertEqual(
            select(
                mode="decode",
                tokens=256,
                prefill_w4a4_mx=True,
                prefill_w4a4_mx_p1_only=False,
                dp_ep_verify_w4a4_mx=True,
                draft_w4a4_mx=True,
            ),
            {},
        )
        # Draft mode requires both prefill_w4a4_mx and draft_w4a4_mx and tokens >= 128.
        self.assertEqual(
            select(
                mode="draft",
                tokens=192,
                prefill_w4a4_mx=False,
                prefill_w4a4_mx_p1_only=False,
                draft_w4a4_mx=True,
            ),
            {},
        )
        self.assertEqual(
            select(
                mode="draft",
                tokens=127,
                prefill_w4a4_mx=True,
                prefill_w4a4_mx_p1_only=False,
                draft_w4a4_mx=True,
            ),
            {},
        )
        self.assertEqual(
            select(
                mode="draft",
                tokens=192,
                prefill_w4a4_mx=True,
                prefill_w4a4_mx_p1_only=True,
                draft_w4a4_mx=True,
            ),
            {"w4a4_mx_activations": True, "w4a4_mx_p1_only": True},
        )
        # Prefill preserves existing 512-token / mxfp4-codec rules.
        self.assertEqual(
            select(
                mode="prefill",
                tokens=256,
                prefill_w4a4_mx=True,
                prefill_w4a4_mx_p1_only=False,
                ep_dispatch_codec="mxfp8",
            ),
            {},
        )
        self.assertEqual(
            select(
                mode="prefill",
                tokens=256,
                prefill_w4a4_mx=True,
                prefill_w4a4_mx_p1_only=False,
                ep_dispatch_codec="mxfp4",
            ),
            {"w4a4_mx_activations": True, "w4a4_mx_p1_only": False},
        )
        self.assertEqual(
            select(
                mode="prefill",
                tokens=512,
                prefill_w4a4_mx=True,
                prefill_w4a4_mx_p1_only=True,
                ep_dispatch_codec="mxfp8",
            ),
            {"w4a4_mx_activations": True, "w4a4_mx_p1_only": True},
        )

    def test_parameters_validation_and_default_manifest_invariance(self):
        recipe_path = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "recipe.py"
        recipe_src = recipe_path.read_text(encoding="utf-8")
        tree = ast.parse(recipe_src, filename=str(recipe_path))

        params_cls = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DeepSeek41Parameters"
        )
        ann_assigns = {
            node.target.id: node
            for node in params_cls.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        }
        # Verify defaults are strictly opt-in (False / 128) and scope defaults preserve baseline manifests.
        for field_name, expected_default in (
            ("dp_ep_verify_w4a4_mx", False),
            ("dp_ep_verify_w4a4_mx_p1_only", False),
            ("dp_ep_verify_w4a4_mx_min_tokens", 128),
            ("draft_w4a4_mx", False),
        ):
            self.assertIn(field_name, ann_assigns)
            call = ann_assigns[field_name].value
            self.assertIsInstance(call, ast.Call)
            self.assertIsInstance(call.args[0], ast.Constant)
            self.assertEqual(call.args[0].value, expected_default)

        # Verify _DP_EP_DEPENDENT_OPTIONS includes all three verify W4A4_MX flags.
        self.assertIn('("dp_ep_verify_w4a4_mx", "--dp-ep-verify-w4a4-mx", False)', recipe_src)
        self.assertIn('("dp_ep_verify_w4a4_mx_p1_only", "--dp-ep-verify-w4a4-mx-p1-only", False)', recipe_src)
        self.assertIn('("dp_ep_verify_w4a4_mx_min_tokens", "--dp-ep-verify-w4a4-mx-min-tokens", 128)', recipe_src)

        # Verify validation rules and opt-in manifest emission.
        for expected_snippet in (
            "--dp-ep-verify-w4a4-mx-p1-only requires --dp-ep-verify-w4a4-mx",
            "--dp-ep-verify-w4a4-mx-min-tokens requires --dp-ep-verify-w4a4-mx",
            "--draft-w4a4-mx requires --prefill-w4a4-mx",
            "--draft-w4a4-mx requires --dp-ep",
            "--draft-w4a4-mx requires positive learned draft depth",
            "--draft-w4a4-mx requires DSpark draft layers",
            'entries.append(("dp_ep_verify_w4a4_mx", ParameterScope.COMBINE, True))',
            'if not self.draft_w4a4_mx:',
        ):
            self.assertIn(expected_snippet, recipe_src)

    @unittest.skipIf(importlib.util.find_spec("ignition") is None, "requires ignition")
    def test_recipe_parameters_validation_and_manifest_runtime(self):
        from ignition.parameters import ParameterContext, ParameterScope, SpeculationParameters
        from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters

        ctx = ParameterContext(world_size=4)
        base = DeepSeek41Parameters(dp_ep=True, max_concurrency_per_rank=32)
        base_manifest = {k: (s, v) for k, s, v in base.manifest_parameters(ctx)}
        for key in (
            "dp_ep_verify_w4a4_mx",
            "dp_ep_verify_w4a4_mx_p1_only",
            "dp_ep_verify_w4a4_mx_min_tokens",
            "draft_w4a4_mx",
        ):
            self.assertNotIn(key, base_manifest)
            self.assertNotIn(key, base.to_dict(ctx))

        enabled = DeepSeek41Parameters(
            dp_ep=True,
            max_concurrency_per_rank=32,
            prefill_w4a4_mx=True,
            dp_ep_verify_w4a4_mx=True,
            dp_ep_verify_w4a4_mx_p1_only=True,
            dp_ep_verify_w4a4_mx_min_tokens=192,
            draft_w4a4_mx=True,
            speculation=SpeculationParameters(draft_tokens=5, max_draft_tokens=5),
        )
        en_manifest = {k: (s, v) for k, s, v in enabled.manifest_parameters(ctx)}
        self.assertEqual(en_manifest["dp_ep_verify_w4a4_mx"], (ParameterScope.COMBINE, True))
        self.assertEqual(en_manifest["dp_ep_verify_w4a4_mx_p1_only"], (ParameterScope.COMBINE, True))
        self.assertEqual(en_manifest["dp_ep_verify_w4a4_mx_min_tokens"], (ParameterScope.COMBINE, 192))
        self.assertEqual(en_manifest["draft_w4a4_mx"], (ParameterScope.COMBINE, True))
        self.assertEqual(enabled.to_dict(ctx)["dp_ep_verify_w4a4_mx"], True)
        self.assertEqual(enabled.to_dict(ctx)["dp_ep_verify_w4a4_mx_min_tokens"], 192)

        with self.assertRaises(ValueError):
            DeepSeek41Parameters(dp_ep=False, dp_ep_verify_w4a4_mx=True)
        with self.assertRaises(ValueError):
            DeepSeek41Parameters(dp_ep=True, max_concurrency_per_rank=32, dp_ep_verify_w4a4_mx_p1_only=True)
        with self.assertRaises(ValueError):
            DeepSeek41Parameters(dp_ep=True, max_concurrency_per_rank=32, dp_ep_verify_w4a4_mx_min_tokens=64)
        with self.assertRaises(ValueError):
            DeepSeek41Parameters(
                dp_ep=True, max_concurrency_per_rank=32, dp_ep_verify_w4a4_mx=True, dp_ep_verify_w4a4_mx_min_tokens=0
            )
        with self.assertRaises(ValueError):
            DeepSeek41Parameters(dp_ep=True, max_concurrency_per_rank=32, draft_w4a4_mx=True)
        with self.assertRaises(ValueError):
            DeepSeek41Parameters(dp_ep=True, max_concurrency_per_rank=32, prefill_w4a4_mx=True, draft_w4a4_mx=True)
        with self.assertRaises(ValueError):
            DeepSeek41Parameters(dp_ep=False, prefill_w4a4_mx=True, draft_w4a4_mx=True)
        with self.assertRaises(ValueError):
            DeepSeek41Parameters(
                dp_ep=True,
                max_concurrency_per_rank=32,
                prefill_w4a4_mx=True,
                draft_w4a4_mx=True,
                speculation=SpeculationParameters(method="dfly2", draft_tokens=5, max_draft_tokens=5),
            )

    def test_decoder_dspark_bootstrap_and_qualify_wiring(self):
        decoder_src = (REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py").read_text(
            encoding="utf-8"
        )
        bootstrap_src = (REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "bootstrap.py").read_text(
            encoding="utf-8"
        )
        dspark_src = (REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "dspark.py").read_text(
            encoding="utf-8"
        )

        # Verify coexec_ep_tail disables dp_ep_verify_w4a4_mx cleanly and ep_scales forwarding stays intact.
        self.assertIn("dp_ep_verify_w4a4_mx=False if self.coexec_ep_tail else dp_ep_verify_w4a4_mx", decoder_src)
        self.assertIn("ep_scales = self.ep_a2a.ep_scales if self.ep_a2a.uses_prequantized_scales else None", decoder_src)
        self.assertIn("a_scales=ep_scales", decoder_src)
        self.assertIn("w4a4_kwargs = _dp_ep_w4a4_mx_kwargs(", decoder_src)

        # Verify draft factory and tuning/memory wiring.
        self.assertIn("draft_w4a4_mx=draft_w4a4_mx", bootstrap_src)
        self.assertIn("dp_ep_verify_w4a4_mx=config.dp_ep_verify_w4a4_mx", bootstrap_src)
        self.assertIn('tuning_payload["dp_ep_verify_w4a4_mx"] = True', bootstrap_src)
        self.assertIn('tuning_payload["draft_w4a4_mx"] = True', bootstrap_src)
        self.assertIn("draft_w4a4_mx=draft_w4a4_mx", dspark_src)

        # Verify qualify CLI flags are whitelisted.
        flags = _load_qualify_flag_sets()
        self.assertIn("--dp-ep-verify-w4a4-mx-min-tokens", flags["_DP_EP_VALUE_FLAGS"])
        for flag in (
            "--dp-ep-verify-w4a4-mx",
            "--no-dp-ep-verify-w4a4-mx",
            "--dp-ep-verify-w4a4-mx-p1-only",
            "--no-dp-ep-verify-w4a4-mx-p1-only",
            "--draft-w4a4-mx",
            "--no-draft-w4a4-mx",
        ):
            self.assertIn(flag, flags["_DP_EP_BOOL_FLAGS"])


if __name__ == "__main__":
    unittest.main()

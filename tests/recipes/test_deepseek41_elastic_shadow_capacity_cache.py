# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU contract tests for elastic EP shadow CSF capacity cache keys."""

from __future__ import annotations

import dataclasses
import enum
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_module_direct(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_shadow_modules():
    saved = {}
    for key in (
        "hyperflare_recipes",
        "hyperflare_recipes.parameters",
        "hyperflare_recipes.components",
        "hyperflare_recipes.components.shadow_csf",
        "hyperflare_recipes.recipes",
        "hyperflare_recipes.recipes.deepseek41",
        "hyperflare_recipes.recipes.deepseek41.config",
        "hyperflare_recipes.recipes.deepseek41.shadow_accounting",
    ):
        saved[key] = sys.modules.get(key)

    pkg_root = types.ModuleType("hyperflare_recipes")
    pkg_root.__path__ = [str(REPO_ROOT / "hyperflare_recipes")]
    pkg_comp = types.ModuleType("hyperflare_recipes.components")
    pkg_comp.__path__ = [str(REPO_ROOT / "hyperflare_recipes/components")]
    pkg_rec = types.ModuleType("hyperflare_recipes.recipes")
    pkg_rec.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes")]
    pkg_ds41 = types.ModuleType("hyperflare_recipes.recipes.deepseek41")
    pkg_ds41.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes/deepseek41")]
    fake_params = types.ModuleType("hyperflare_recipes.parameters")
    fake_params.mxfp8_packed_bytes = lambda r, c: r * c + 2 * (r * c // 32)

    sys.modules["hyperflare_recipes"] = pkg_root
    sys.modules["hyperflare_recipes.parameters"] = fake_params
    sys.modules["hyperflare_recipes.components"] = pkg_comp
    sys.modules["hyperflare_recipes.recipes"] = pkg_rec
    sys.modules["hyperflare_recipes.recipes.deepseek41"] = pkg_ds41

    try:
        shadow_csf = _load_module_direct(
            "hyperflare_recipes.components.shadow_csf",
            "hyperflare_recipes/components/shadow_csf.py",
        )
        config = _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.config",
            "hyperflare_recipes/recipes/deepseek41/config.py",
        )
        accounting = _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.shadow_accounting",
            "hyperflare_recipes/recipes/deepseek41/shadow_accounting.py",
        )
        return shadow_csf, config, accounting
    finally:
        for key, prev in saved.items():
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev


def _load_recipe_module(csf_mod, cfg_mod, acct):
    saved_modules = {
        k: v for k, v in sys.modules.items()
        if k == "ignition" or k.startswith("ignition.")
        or k == "hyperflare_recipes" or k.startswith("hyperflare_recipes.")
    }
    try:
        for k in list(sys.modules):
            if k == "ignition" or k.startswith("ignition.") or k.startswith("hyperflare_recipes.recipes.deepseek41"):
                sys.modules.pop(k, None)

        @dataclasses.dataclass(frozen=True)
        class StubCheckpoint:
            alias: str = ""
            repository: str = ""
            revision: str = ""
            architecture: str = ""
            stored_bytes: int = 0
            device_bytes: int = 0
            draft_bytes: int = 0
            scale_compressed_device_bytes: dict = dataclasses.field(default_factory=dict)
            ranks: object = None
            plain_ranks: object = None

        class StubScope(enum.Enum):
            NONE = "none"
            COMBINE = "combine"
            DEPLOYMENT = "deployment"
            TARGET_WEIGHT = "target_weight"

        @dataclasses.dataclass(frozen=True)
        class StubParameterContext:
            checkpoint: object = None
            world_size: int | None = None
            gpus: tuple = ()
            explicit_flags: frozenset = frozenset()
            recipe: object = None
            root: object = None
            defaults: object = None
            command: str | None = None

        @dataclasses.dataclass(frozen=True)
        class StubRecipeParameters:
            max_concurrency: int = 32
            max_concurrency_limit: int = 256
            prefill_chunk: int = 4096
            speculation: object = None
            vision: object = None
            prompt_logprobs: object = None
            tensor_parallel: int | None = None
            multi_host: bool = False
            roce_ring: bool = False
            roce_chain: bool = False

            def adjust_weights_bytes(self, weights_bytes: int, context: object) -> int:
                return weights_bytes

            def manifest_parameters(self, context: object) -> list:
                return []

        def stub_param(default=None, **kwargs):
            return default

        ign = types.ModuleType("ignition")
        ign.planning = SimpleNamespace()
        ign_cap = types.ModuleType("ignition.components.capacity")
        ign_cap.MAX_CONCURRENCY = 256
        ign_cap.request_capacity = lambda n: int(n)
        ign_cap.packed_speculative_shapes = lambda *a, **kw: ()
        ign_decl = types.ModuleType("ignition.declaration")
        ign_decl.Checkpoint = StubCheckpoint
        ign_decl.RankCosts = lambda *a, **kw: SimpleNamespace(args=a, kwargs=kw)
        ign_decl.RankUsage = lambda *a, **kw: SimpleNamespace(args=a, kwargs=kw)
        ign_decl.Recipe = lambda **kw: SimpleNamespace(**kw)
        ign_decl.SamplingDefaults = lambda **kw: SimpleNamespace(**kw)
        ign_decl.SamplingRange = lambda *a, **kw: SimpleNamespace(args=a, kwargs=kw)
        ign_decl.SpeculativeMethod = lambda *a, **kw: SimpleNamespace(args=a, kwargs=kw)
        ign_err = types.ModuleType("ignition.errors")
        ign_err.UsageError = type("UsageError", (Exception,), {})
        ign_params = types.ModuleType("ignition.parameters")
        ign_params.EXPLICIT_FLAGS_ATTR = "_explicit_flags"
        ign_params.ParameterContext = StubParameterContext
        ign_params.ParameterScope = StubScope

        @dataclasses.dataclass(frozen=True)
        class StubDraftQuant:
            draft_head_choices: tuple = ()
            draft_body_choices: tuple = ()
            markov_head_choices: tuple = ()
            markov_head_quantization: str | None = None

        @dataclasses.dataclass(frozen=True)
        class StubScaleCompression:
            encoding: str | None = "csf"

        @dataclasses.dataclass(frozen=True)
        class StubEnabled:
            enabled: bool = False

        @dataclasses.dataclass(frozen=True)
        class StubStreamOverlap:
            enabled: bool = True

        @dataclasses.dataclass(frozen=True)
        class StubTieredOffload:
            enabled: bool = False
            offload_only: bool = False
            uses_shared_extents: bool = False
            extents_dir: str | None = None
            offloaded_expert_bytes: int = 0
            default_predictor_model: str = "deepseek41"

        @dataclasses.dataclass(frozen=True)
        class StubPromptLogprobs:
            enabled: bool = False

        @dataclasses.dataclass(frozen=True)
        class StubVision:
            separable_encoder: bool = True

        @dataclasses.dataclass(frozen=True)
        class StubSpeculation:
            draft_tokens: int = 0
            max_draft_tokens: int = 0
            token_capacity: int = 0
            packed_verification: bool = False
            draft_prefix_selection: str = "gpu"
            graph_budget: int = 64
            method: str = "dspark"
            widths: tuple = (1,)

        ign_params.PromptLogprobsParameters = StubPromptLogprobs
        ign_params.RecipeParameters = StubRecipeParameters
        ign_params.SpeculationParameters = StubSpeculation
        ign_params.VisionParameters = StubVision
        ign_params.param = stub_param
        ign_boot = types.ModuleType("ignition.preparation.bootstrap")
        ign_boot.common_preparation_kwargs = lambda *a, **kw: {}
        hf_params = types.ModuleType("hyperflare_recipes.parameters")
        hf_params.DraftQuantizationParameters = StubDraftQuant
        hf_params.ExpertScaleCompressionParameters = StubScaleCompression
        hf_params.NativeDenseActivationsParameters = StubEnabled
        hf_params.StreamOverlapParameters = StubStreamOverlap
        hf_params.TieredMoeOffloadParameters = StubTieredOffload
        tmx_stub = types.ModuleType("hyperflare_recipes.recipes.deepseek41.trellismx")
        tmx_stub.resolve_trellismx_source = lambda *a, **kw: None
        tmx_stub.trellismx_predictor_model_tag = lambda *a, **kw: "deepseek41"
        packed_prefill_stub = types.ModuleType("hyperflare_recipes.components.packed_prefill")
        packed_prefill_stub.packed_prefill_shapes = lambda **kw: ()
        packed_prefill_stub.packed_prefill_max_tokens = lambda shapes: 0
        collectives_stub = types.ModuleType("hyperflare_recipes.components.collectives")
        collectives_stub.ep_all_to_all_supports_alias = lambda: False
        pkg_root = types.ModuleType("hyperflare_recipes")
        pkg_root.__path__ = [str(REPO_ROOT / "hyperflare_recipes")]
        pkg_comp = types.ModuleType("hyperflare_recipes.components")
        pkg_comp.__path__ = [str(REPO_ROOT / "hyperflare_recipes/components")]
        pkg_rec = types.ModuleType("hyperflare_recipes.recipes")
        pkg_rec.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes")]
        pkg_ds41 = types.ModuleType("hyperflare_recipes.recipes.deepseek41")
        pkg_ds41.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes/deepseek41")]
        for name, mod in {
            "ignition": ign,
            "ignition.components": types.ModuleType("ignition.components"),
            "ignition.components.capacity": ign_cap,
            "ignition.declaration": ign_decl,
            "ignition.errors": ign_err,
            "ignition.parameters": ign_params,
            "ignition.preparation": types.ModuleType("ignition.preparation"),
            "ignition.preparation.bootstrap": ign_boot,
            "hyperflare_recipes": pkg_root,
            "hyperflare_recipes.parameters": hf_params,
            "hyperflare_recipes.components": pkg_comp,
            "hyperflare_recipes.components.collectives": collectives_stub,
            "hyperflare_recipes.components.packed_prefill": packed_prefill_stub,
            "hyperflare_recipes.components.shadow_csf": csf_mod,
            "hyperflare_recipes.recipes": pkg_rec,
            "hyperflare_recipes.recipes.deepseek41": pkg_ds41,
            "hyperflare_recipes.recipes.deepseek41.config": cfg_mod,
            "hyperflare_recipes.recipes.deepseek41.shadow_accounting": acct,
            "hyperflare_recipes.recipes.deepseek41.trellismx": tmx_stub,
        }.items():
            sys.modules[name] = mod
        spec = importlib.util.spec_from_file_location(
            "hyperflare_recipes.recipes.deepseek41.recipe",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/recipe.py",
        )
        assert spec is not None and spec.loader is not None
        recipe_module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = recipe_module
        spec.loader.exec_module(recipe_module)
        return recipe_module, StubCheckpoint, StubParameterContext, StubScope
    except Exception:
        for key in list(sys.modules):
            if key == "ignition" or key.startswith("ignition.") or key == "hyperflare_recipes" or key.startswith("hyperflare_recipes."):
                sys.modules.pop(key, None)
        sys.modules.update(saved_modules)
        raise


class ElasticShadowCapacityCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_modules = {
            key: value for key, value in sys.modules.items()
            if key == "ignition" or key.startswith("ignition.")
            or key == "hyperflare_recipes" or key.startswith("hyperflare_recipes.")
        }
        cls.shadow_csf, cls.config, cls.accounting = _load_shadow_modules()

    @classmethod
    def tearDownClass(cls) -> None:
        for key in list(sys.modules):
            if key == "ignition" or key.startswith("ignition.") or key == "hyperflare_recipes" or key.startswith("hyperflare_recipes."):
                sys.modules.pop(key, None)
        sys.modules.update(cls._saved_modules)

    def test_registration_uses_elastic_budget_key_and_rejects_all_positive_fallback_for_zeros(self) -> None:
        recipe, Checkpoint, _, _ = _load_recipe_module(self.shadow_csf, self.config, self.accounting)
        try:
            recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES.clear()
            budgets = (3,) * 20 + (0,) * 20
            full_w13, full_w2 = (64,) * 40, (32,) * 40
            masked_w13 = tuple(v if b > 0 else 0 for v, b in zip(full_w13, budgets))
            masked_w2 = tuple(v if b > 0 else 0 for v, b in zip(full_w2, budgets))

            full_ckpt = Checkpoint(repository="repo/full", revision="rev-full")
            recipe._register_ep_shadow_csf_capacities(
                full_ckpt, full_w13, full_w2, layer_shadow_experts=budgets,
            )
            self.assertIn(("repo/full", "rev-full", budgets), recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES)
            self.assertIn(("repo/full", "rev-full", None), recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES)

            zero_ckpt = Checkpoint(repository="repo/zero", revision="rev-zero")
            recipe._register_ep_shadow_csf_capacities(
                zero_ckpt, masked_w13, masked_w2, layer_shadow_experts=budgets,
            )
            self.assertIn(("repo/zero", "rev-zero", budgets), recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES)
            self.assertNotIn(("repo/zero", "rev-zero", None), recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES)
        finally:
            recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES.clear()

    def test_snapshot_registration_keys_by_resolved_elastic_budgets(self) -> None:
        recipe, Checkpoint, _, _ = _load_recipe_module(self.shadow_csf, self.config, self.accounting)
        original = self.accounting.inspect_checkpoint_csf_shadow_metadata
        try:
            recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES.clear()
            budgets = (2,) * 30 + (0,) * 10
            params = SimpleNamespace(
                dp_ep=True,
                ep_shadow_experts=4,
                expert_scale_compression=SimpleNamespace(encoding="csf"),
                _ep_shadow_layer_budgets=lambda: budgets,
            )
            checkpoint = Checkpoint(repository="repo/snapshot", revision="rev-snapshot")
            plan = SimpleNamespace(parameters=params, checkpoint=checkpoint)
            full_w13, full_w2 = (48,) * 40, (16,) * 40
            self.accounting.inspect_checkpoint_csf_shadow_metadata = lambda snapshot: (
                full_w13, full_w2, "mxfp4",
            )
            recipe._register_snapshot_ep_shadow_csf_capacities(plan, "/unused/snapshot")

            self.assertIn(("repo/snapshot", "rev-snapshot", budgets), recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES)
            resolved = recipe._resolve_ep_shadow_csf_metadata(
                checkpoint, num_shadow_experts=4, layer_shadow_experts=budgets,
            )
            self.assertEqual(resolved, (full_w13, full_w2, "mxfp4"))
            masked_w13, masked_w2 = self.accounting.mask_ep_shadow_csf_capacities(
                w13_caps=full_w13,
                w2_caps=full_w2,
                num_shadow_experts=4,
                layer_shadow_experts=budgets,
            )
            self.assertEqual(masked_w13[:30], (48,) * 30)
            self.assertEqual(masked_w13[30:], (0,) * 10)
            self.assertEqual(masked_w2[:30], (16,) * 30)
            self.assertEqual(masked_w2[30:], (0,) * 10)
        finally:
            self.accounting.inspect_checkpoint_csf_shadow_metadata = original
            recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES.clear()

    def test_prepared_elastic_report_emits_signed_capacities_with_cold_zero_layers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = root / "elastic.json"
            budgets = [4] * 20 + [0] * 20
            profile.write_text(
                json.dumps({"counts": [[1] * 384 for _ in range(40)], "shadow_experts": budgets}),
                encoding="utf-8",
            )
            recipe, Checkpoint, ParameterContext, Scope = _load_recipe_module(
                self.shadow_csf, self.config, self.accounting,
            )
            try:
                recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES.clear()
                checkpoint = Checkpoint(
                    alias="deepseek-v4.1-flash",
                    repository="remote/checkpoint",
                    revision="rev-remote",
                    architecture="DeepseekV41ForCausalLM",
                )
                params = recipe.DeepSeek41Parameters(
                    dp_ep=True,
                    ep_shadow_experts=4,
                    ep_shadow_profile=str(profile),
                )
                context = ParameterContext(checkpoint=checkpoint, world_size=4)
                pre_manifest = {name: (scope, value) for name, scope, value in params.manifest_parameters(context)}
                self.assertNotIn("ep_shadow_csf_w13_record_capacity", pre_manifest)

                w13 = tuple(64 if b > 0 else 0 for b in budgets)
                w2 = tuple(32 if b > 0 else 0 for b in budgets)
                prepared = SimpleNamespace(
                    memory_report={
                        "ranks": [
                            {
                                "ep_shadow_csf_w13_record_capacity": list(w13),
                                "ep_shadow_csf_w2_record_capacity": list(w2),
                                "ep_shadow_csf_quantization": "mxfp4",
                            },
                            {
                                "ep_shadow_csf_w13_record_capacity": list(w13),
                                "ep_shadow_csf_w2_record_capacity": list(w2),
                                "ep_shadow_csf_quantization": "mxfp4",
                            },
                        ]
                    }
                )
                recipe._record_prepared_ep_shadow_csf_capacities(
                    SimpleNamespace(parameters=params, checkpoint=checkpoint), prepared,
                )
                self.assertIn(
                    ("remote/checkpoint", "rev-remote", tuple(budgets)),
                    recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES,
                )
                manifest = {name: (scope, value) for name, scope, value in params.manifest_parameters(context)}
                self.assertEqual(
                    manifest["ep_shadow_csf_w13_record_capacity"],
                    (Scope.TARGET_WEIGHT, list(w13)),
                )
                self.assertEqual(
                    manifest["ep_shadow_csf_w2_record_capacity"],
                    (Scope.TARGET_WEIGHT, list(w2)),
                )
                self.assertEqual(manifest["ep_shadow_csf_w13_record_capacity"][1][20:], [0] * 20)
                self.assertTrue(all(v % 16 == 0 for v in manifest["ep_shadow_csf_w13_record_capacity"][1][:20]))
            finally:
                recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES.clear()

    def test_plan_profile_resolver_fails_closed_on_bad_or_nonregular_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe, _, _, _ = _load_recipe_module(
                self.shadow_csf, self.config, self.accounting,
            )
            def plan_for(path):
                return SimpleNamespace(
                    parameters=SimpleNamespace(
                        dp_ep=True,
                        ep_shadow_experts=4,
                        ep_shadow_profile=str(path),
                    )
                )
            cases = (
                ("malformed", b"{not-json", ValueError),
                ("duplicate", b'{"shadow_experts":[1,0,0,0],"shadow_experts":[0,0,0,1]}', ValueError),
                ("deep", ("[" * 10000 + "]" * 10000).encode("utf-8"), (ValueError, RecursionError)),
            )
            for name, raw, error in cases:
                path = root / f"{name}.json"
                path.write_bytes(raw)
                with self.subTest(name=name), self.assertRaises(error):
                    recipe._plan_ep_shadow_layer_budgets(plan_for(path))

            missing = root / "missing.json"
            with self.assertRaisesRegex(ValueError, "does not exist or is not a regular file"):
                recipe._plan_ep_shadow_layer_budgets(plan_for(missing))

            fifo = root / "profile.pipe"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "does not exist or is not a regular file"):
                recipe._plan_ep_shadow_layer_budgets(plan_for(fifo))

            directory = root / "profile-dir"
            directory.mkdir()
            with self.assertRaisesRegex(ValueError, "does not exist or is not a regular file"):
                recipe._plan_ep_shadow_layer_budgets(plan_for(directory))

            legacy = root / "legacy.json"
            legacy.write_text(json.dumps({"counts": [[1]]}), encoding="utf-8")
            self.assertIsNone(recipe._plan_ep_shadow_layer_budgets(plan_for(legacy)))

            valid = root / "valid.json"
            budgets = [2] * 30 + [0] * 10
            valid.write_text(
                json.dumps({"counts": [[1]], "shadow_experts": budgets}),
                encoding="utf-8",
            )
            self.assertEqual(
                recipe._plan_ep_shadow_layer_budgets(plan_for(valid)), tuple(budgets)
            )

            callable_plan = SimpleNamespace(
                parameters=SimpleNamespace(
                    dp_ep=True,
                    ep_shadow_experts=4,
                    ep_shadow_profile=str(missing),
                    _ep_shadow_layer_budgets=lambda: budgets,
                )
            )
            self.assertEqual(
                recipe._plan_ep_shadow_layer_budgets(callable_plan), tuple(budgets)
            )
            no_profile = SimpleNamespace(
                parameters=SimpleNamespace(
                    dp_ep=True, ep_shadow_experts=4, ep_shadow_profile=None
                )
            )
            self.assertIsNone(recipe._plan_ep_shadow_layer_budgets(no_profile))

    def test_list_budget_keys_normalize_and_profile_only_params_resolve_budgets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = root / "elastic.json"
            budgets = [2] * 30 + [0] * 10
            profile.write_text(
                json.dumps({"counts": [[1] * 384 for _ in range(40)], "shadow_experts": budgets}),
                encoding="utf-8",
            )
            recipe, Checkpoint, _, _ = _load_recipe_module(
                self.shadow_csf, self.config, self.accounting,
            )
            try:
                recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES.clear()
                checkpoint = Checkpoint(repository="repo/list-key", revision="rev-list")
                params = SimpleNamespace(
                    dp_ep=True,
                    ep_shadow_experts=4,
                    expert_scale_compression=SimpleNamespace(encoding="csf"),
                    ep_shadow_profile=str(profile),
                )
                recipe._register_ep_shadow_csf_capacities(
                    checkpoint,
                    (64,) * 40,
                    (32,) * 40,
                    layer_shadow_experts=budgets,
                )
                self.assertIn(
                    ("repo/list-key", "rev-list", tuple(budgets)),
                    recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES,
                )
                self.assertEqual(
                    recipe._plan_ep_shadow_layer_budgets(
                        SimpleNamespace(parameters=params, checkpoint=checkpoint)
                    ),
                    tuple(budgets),
                )
                w13 = tuple(64 if b > 0 else 0 for b in budgets)
                w2 = tuple(32 if b > 0 else 0 for b in budgets)
                prepared = SimpleNamespace(
                    memory_report={
                        "ep_shadow_csf_w13_record_capacity": list(w13),
                        "ep_shadow_csf_w2_record_capacity": list(w2),
                        "ep_shadow_csf_quantization": "mxfp4",
                    }
                )
                profile_ckpt = Checkpoint(repository="repo/profile-only", revision="rev-profile")
                recipe._record_prepared_ep_shadow_csf_capacities(
                    SimpleNamespace(parameters=params, checkpoint=profile_ckpt), prepared,
                )
                key = ("repo/profile-only", "rev-profile", tuple(budgets))
                self.assertIn(key, recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES)
                self.assertNotIn(
                    ("repo/profile-only", "rev-profile", None),
                    recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES,
                )
                resolved = recipe._resolve_ep_shadow_csf_metadata(
                    profile_ckpt, num_shadow_experts=4, layer_shadow_experts=budgets,
                )
                self.assertEqual(resolved, (w13, w2, "mxfp4"))
            finally:
                recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES.clear()


if __name__ == "__main__":
    unittest.main()

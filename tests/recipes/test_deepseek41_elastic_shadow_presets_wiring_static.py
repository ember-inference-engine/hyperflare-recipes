# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU contract tests for --ep-shadow-layer-experts preset wiring."""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_direct(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_wiring_modules():
    saved = {
        key: value
        for key, value in sys.modules.items()
        if key == "ignition"
        or key.startswith("ignition.")
        or key == "hyperflare_recipes"
        or key.startswith("hyperflare_recipes.")
    }
    for key in list(sys.modules):
        if (
            key == "ignition"
            or key.startswith("ignition.")
            or key == "hyperflare_recipes"
            or key.startswith("hyperflare_recipes.")
        ):
            sys.modules.pop(key, None)

    @dataclasses.dataclass(frozen=True)
    class _StubCheckpoint:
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

    class _StubScope(enum.Enum):
        NONE = "none"
        COMBINE = "combine"
        DEPLOYMENT = "deployment"
        TARGET_WEIGHT = "target_weight"

    @dataclasses.dataclass(frozen=True)
    class _StubParameterContext:
        checkpoint: object = None
        world_size: int | None = None
        gpus: tuple = ()
        explicit_flags: frozenset = frozenset()
        recipe: object = None
        root: object = None
        defaults: object = None
        command: str | None = None

    @dataclasses.dataclass(frozen=True)
    class _StubRecipeParameters:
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

        def capacity_relief_options(self, attempt, context: object) -> list:
            return []

        def _subgroups(self):
            return ()

        def manifest_parameters(self, context: object) -> list:
            return []

    def _stub_param(default=None, **kwargs):
        return default

    ign = types.ModuleType("ignition")
    ign.planning = types.SimpleNamespace()
    ign_cap = types.ModuleType("ignition.components.capacity")
    ign_cap.MAX_CONCURRENCY = 256
    ign_cap.request_capacity = lambda n: int(n)
    ign_cap.packed_speculative_shapes = lambda *a, **kw: ()
    ign_decl = types.ModuleType("ignition.declaration")
    ign_decl.Checkpoint = _StubCheckpoint
    ign_decl.RankCosts = lambda *a, **kw: types.SimpleNamespace(args=a, kwargs=kw)
    ign_decl.RankUsage = lambda *a, **kw: types.SimpleNamespace(args=a, kwargs=kw)
    ign_decl.Recipe = lambda **kw: types.SimpleNamespace(**kw)
    ign_decl.SamplingDefaults = lambda **kw: types.SimpleNamespace(**kw)
    ign_decl.SamplingRange = lambda *a, **kw: types.SimpleNamespace(args=a, kwargs=kw)
    ign_decl.SpeculativeMethod = lambda *a, **kw: types.SimpleNamespace(args=a, kwargs=kw)
    ign_err = types.ModuleType("ignition.errors")
    ign_err.UsageError = type("UsageError", (Exception,), {})
    ign_params = types.ModuleType("ignition.parameters")
    ign_params.EXPLICIT_FLAGS_ATTR = "_explicit_flags"
    ign_params.ParameterContext = _StubParameterContext
    ign_params.ParameterScope = _StubScope

    @dataclasses.dataclass(frozen=True)
    class _StubDraftQuant:
        draft_head_choices: tuple = ()
        draft_body_choices: tuple = ()
        markov_head_choices: tuple = ()
        markov_head_quantization: str | None = None

    @dataclasses.dataclass(frozen=True)
    class _StubScaleCompression:
        encoding: str | None = "csf"

    @dataclasses.dataclass(frozen=True)
    class _StubEnabled:
        enabled: bool = False

    @dataclasses.dataclass(frozen=True)
    class _StubStreamOverlap:
        enabled: bool = True

    @dataclasses.dataclass(frozen=True)
    class _StubTieredOffload:
        enabled: bool = False
        offload_only: bool = False
        uses_shared_extents: bool = False
        extents_dir: str | None = None
        offloaded_expert_bytes: int = 0
        default_predictor_model: str = "deepseek41"

    @dataclasses.dataclass(frozen=True)
    class _StubPromptLogprobs:
        enabled: bool = False

    @dataclasses.dataclass(frozen=True)
    class _StubVision:
        separable_encoder: bool = True

    @dataclasses.dataclass(frozen=True)
    class _StubSpeculation:
        draft_tokens: int = 0
        max_draft_tokens: int = 0
        token_capacity: int = 0
        packed_verification: bool = False
        draft_prefix_selection: str = "gpu"
        graph_budget: int = 64
        method: str = "dspark"
        widths: tuple = (1,)

        def capacity_relief_options(self, attempt, context: object) -> list:
            return []

    ign_params.PromptLogprobsParameters = _StubPromptLogprobs
    ign_params.RecipeParameters = _StubRecipeParameters
    ign_params.SpeculationParameters = _StubSpeculation
    ign_params.VisionParameters = _StubVision
    ign_params.param = _stub_param
    ign_boot = types.ModuleType("ignition.preparation.bootstrap")
    ign_boot.common_preparation_kwargs = lambda *a, **kw: {}
    hf_params = types.ModuleType("hyperflare_recipes.parameters")
    hf_params.DraftQuantizationParameters = _StubDraftQuant
    hf_params.ExpertScaleCompressionParameters = _StubScaleCompression
    hf_params.NativeDenseActivationsParameters = _StubEnabled
    hf_params.StreamOverlapParameters = _StubStreamOverlap
    hf_params.TieredMoeOffloadParameters = _StubTieredOffload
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
    fake_params = types.ModuleType("hyperflare_recipes.parameters")
    fake_params.mxfp8_packed_bytes = lambda r, c: r * c + 2 * (r * c // 32)
    fake_params.DraftQuantizationParameters = _StubDraftQuant
    fake_params.ExpertScaleCompressionParameters = _StubScaleCompression
    fake_params.NativeDenseActivationsParameters = _StubEnabled
    fake_params.StreamOverlapParameters = _StubStreamOverlap
    fake_params.TieredMoeOffloadParameters = _StubTieredOffload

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
        "hyperflare_recipes.parameters": fake_params,
        "hyperflare_recipes.components": pkg_comp,
        "hyperflare_recipes.components.collectives": collectives_stub,
        "hyperflare_recipes.components.packed_prefill": packed_prefill_stub,
        "hyperflare_recipes.recipes": pkg_rec,
        "hyperflare_recipes.recipes.deepseek41": pkg_ds41,
        "hyperflare_recipes.recipes.deepseek41.trellismx": tmx_stub,
    }.items():
        sys.modules[name] = mod

    shadow_csf = _load_direct(
        "hyperflare_recipes.components.shadow_csf",
        "hyperflare_recipes/components/shadow_csf.py",
    )
    config = _load_direct(
        "hyperflare_recipes.recipes.deepseek41.config",
        "hyperflare_recipes/recipes/deepseek41/config.py",
    )
    accounting = _load_direct(
        "hyperflare_recipes.recipes.deepseek41.shadow_accounting",
        "hyperflare_recipes/recipes/deepseek41/shadow_accounting.py",
    )
    presets = _load_direct(
        "hyperflare_recipes.recipes.deepseek41.shadow_presets",
        "hyperflare_recipes/recipes/deepseek41/shadow_presets.py",
    )
    sys.modules["hyperflare_recipes.components.shadow_csf"] = shadow_csf
    sys.modules["hyperflare_recipes.recipes.deepseek41.config"] = config
    sys.modules["hyperflare_recipes.recipes.deepseek41.shadow_accounting"] = accounting
    sys.modules["hyperflare_recipes.recipes.deepseek41.shadow_presets"] = presets
    recipe = _load_direct(
        "hyperflare_recipes.recipes.deepseek41.recipe",
        "hyperflare_recipes/recipes/deepseek41/recipe.py",
    )
    return {
        "recipe": recipe,
        "presets": presets,
        "config": config,
        "context": _StubParameterContext,
        "scope": _StubScope,
        "checkpoint": _StubCheckpoint,
        "saved": saved,
    }


class TestElasticShadowPresetWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = _load_wiring_modules()

    @classmethod
    def tearDownClass(cls):
        saved = cls.m["saved"]
        for key in list(sys.modules):
            if (
                key == "ignition"
                or key.startswith("ignition.")
                or key == "hyperflare_recipes"
                or key.startswith("hyperflare_recipes.")
            ):
                sys.modules.pop(key, None)
        sys.modules.update(saved)

    def test_recipe_presets_derive_budgets_and_cap(self):
        rec = self.m["recipe"]
        presets = self.m["presets"]
        params = rec.DeepSeek41Parameters(dp_ep=True, ep_shadow_layer_experts="k2")
        self.assertEqual(params.ep_shadow_experts, 7)
        self.assertEqual(params._ep_shadow_layer_budgets(), presets.preset_layer_budgets("k2"))
        for name, cap in (("k4", 14), ("k6", 16), ("k8", 16)):
            p = rec.DeepSeek41Parameters(dp_ep=True, ep_shadow_layer_experts=name)
            self.assertEqual(p.ep_shadow_experts, cap)
            budgets = p._ep_shadow_layer_budgets()
            self.assertEqual(budgets, presets.preset_layer_budgets(name))
            self.assertEqual(sum(budgets), presets.preset_average_k(name) * 40)
            self.assertEqual([i for i, b in enumerate(budgets) if b == 0], [30, 31, 33, 35, 38, 39])

    def test_recipe_preset_rejections_and_profile_conflicts(self):
        rec = self.m["recipe"]
        with self.assertRaisesRegex(ValueError, "requires --dp-ep"):
            rec.DeepSeek41Parameters(dp_ep=False, ep_shadow_layer_experts="k2")
        with self.assertRaisesRegex(ValueError, "requires --ep-shadow-experts >= 16"):
            rec.DeepSeek41Parameters(
                dp_ep=True, ep_shadow_experts=8, ep_shadow_layer_experts="k8"
            )
        with self.assertRaisesRegex(ValueError, "requires --ep-shadow-experts <= 16"):
            rec.DeepSeek41Parameters(
                dp_ep=True, ep_shadow_experts=17, ep_shadow_layer_experts="k2"
            )
        with self.assertRaisesRegex(ValueError, "must be one of"):
            rec.DeepSeek41Parameters(
                dp_ep=True, ep_shadow_experts=8, ep_shadow_layer_experts="bogus"
            )
        with tempfile.TemporaryDirectory() as tmp:
            conflict = Path(tmp) / "conflict.json"
            conflict.write_text(
                json.dumps(
                    {
                        "counts": [[1] * 384 for _ in range(40)],
                        "shadow_experts": [1] * 40,
                    }
                ),
                encoding="utf-8",
            )
            p_conflict = rec.DeepSeek41Parameters(
                dp_ep=True,
                ep_shadow_experts=8,
                ep_shadow_profile=str(conflict),
                ep_shadow_layer_experts="k2",
            )
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                p_conflict._ep_shadow_layer_budgets()
            counts_only = Path(tmp) / "counts.json"
            counts_only.write_text(
                json.dumps({"counts": [[1] * 384 for _ in range(40)]}),
                encoding="utf-8",
            )
            p_ok = rec.DeepSeek41Parameters(
                dp_ep=True,
                ep_shadow_experts=8,
                ep_shadow_profile=str(counts_only),
                ep_shadow_layer_experts="k2",
            )
            self.assertEqual(p_ok._ep_shadow_layer_budgets(), self.m["presets"].preset_layer_budgets("k2"))

    def test_manifest_budget_only_profile_uses_router_bias_selection(self):
        rec = self.m["recipe"]
        ctx_cls = self.m["context"]
        scope = self.m["scope"]
        ckpt = self.m["checkpoint"](repository="org/model", revision="rev-budget-only")
        budgets = [2 if layer % 5 == 0 else 0 for layer in range(40)]
        with tempfile.TemporaryDirectory() as tmp:
            budget_path = Path(tmp) / "budget_only.json"
            budget_path.write_text(json.dumps({"shadow_experts": budgets}), encoding="utf-8")
            params = rec.DeepSeek41Parameters(
                dp_ep=True,
                ep_shadow_experts=2,
                ep_shadow_profile=str(budget_path),
            )
            ctx = ctx_cls(checkpoint=ckpt, world_size=4, gpus=(), explicit_flags=frozenset())
            manifest = {k: (s, v) for k, s, v in params.manifest_parameters(ctx)}
            self.assertEqual(params._ep_shadow_layer_budgets(), tuple(budgets))
            self.assertEqual(
                manifest["ep_shadow_selection"],
                (scope.TARGET_WEIGHT, "router_correction_bias"),
            )
            self.assertEqual(manifest["ep_shadow_layer_experts"], (scope.TARGET_WEIGHT, budgets))
            self.assertEqual(
                manifest["ep_shadow_profile_sha256"],
                (scope.TARGET_WEIGHT, hashlib.sha256(budget_path.read_bytes()).hexdigest()),
            )
            self.assertNotIn("ep_shadow_layer_experts_preset", manifest)

            routing_path = Path(tmp) / "routing_only.json"
            routing_path.write_text(
                json.dumps({"counts": [[1] * 384 for _ in range(40)]}),
                encoding="utf-8",
            )
            routing_params = rec.DeepSeek41Parameters(
                dp_ep=True,
                ep_shadow_experts=2,
                ep_shadow_profile=str(routing_path),
            )
            routing_manifest = {
                k: (s, v) for k, s, v in routing_params.manifest_parameters(ctx)
            }
            self.assertEqual(
                routing_manifest["ep_shadow_selection"],
                (scope.TARGET_WEIGHT, "profile"),
            )

    def test_capacity_relief_hints_remove_preset_and_profile_flags(self):
        rec = self.m["recipe"]
        ctx = self.m["context"]()

        def attempt(candidate):
            if (
                candidate.ep_shadow_experts == 0
                and candidate.ep_shadow_profile is None
                and candidate.ep_shadow_layer_experts is None
            ):
                return "ok"
            return None

        plain = rec.DeepSeek41Parameters(dp_ep=True, ep_shadow_experts=4)
        self.assertEqual(plain.capacity_relief_options(attempt, ctx), ["--ep-shadow-experts 0"])

        preset = rec.DeepSeek41Parameters(dp_ep=True, ep_shadow_layer_experts="k8")
        preset_options = preset.capacity_relief_options(attempt, ctx)
        self.assertEqual(len(preset_options), 1)
        self.assertIn("--ep-shadow-experts 0", preset_options[0])
        self.assertIn("--ep-shadow-layer-experts k8", preset_options[0])
        self.assertIn("remove", preset_options[0])

        with tempfile.TemporaryDirectory() as tmp:
            profile_path = str(Path(tmp) / "shadow profile.json")
            profile = rec.DeepSeek41Parameters(
                dp_ep=True,
                ep_shadow_experts=8,
                ep_shadow_profile=profile_path,
                ep_shadow_layer_experts="k2",
            )
            profile_options = profile.capacity_relief_options(attempt, ctx)
            self.assertEqual(len(profile_options), 1)
            self.assertIn(f"--ep-shadow-profile '{profile_path}'", profile_options[0])
            self.assertEqual(
                profile._shadow_disable_relief_option(),
                f"--ep-shadow-experts 0 (also remove --ep-shadow-profile '{profile_path}', "
                "--ep-shadow-layer-experts k2)",
            )
            self.assertIn("--ep-shadow-layer-experts k2", profile_options[0])

        narrow = rec.DeepSeek41Parameters(
            dp_ep=True,
            max_concurrency=32,
            ep_shadow_layer_experts="k8",
            dp_ep_narrow_max_fleet_concurrency=16,
            speculation=rec.SpeculationParameters(draft_tokens=3),
        )
        narrow_options = narrow.capacity_relief_options(attempt, ctx)
        self.assertTrue(
            any(
                option.startswith("--ep-shadow-experts 0")
                and "--ep-shadow-layer-experts k8" in option
                for option in narrow_options
            ),
            narrow_options,
        )

    def test_reconcile_profile_and_resolved_layer_budgets(self):
        config = self.m["config"]
        budgets = self.m["presets"].preset_layer_budgets("k2")
        self.assertEqual(
            config.reconcile_ep_shadow_layer_budgets(None, budgets),
            budgets,
        )
        self.assertEqual(
            config.reconcile_ep_shadow_layer_budgets(list(budgets), None),
            budgets,
        )
        self.assertEqual(
            config.reconcile_ep_shadow_layer_budgets(list(budgets), budgets),
            budgets,
        )
        self.assertIsNone(config.reconcile_ep_shadow_layer_budgets(None, None))
        conflict = list(budgets)
        conflict[3] = budgets[3] - 1
        with self.assertRaisesRegex(
            ValueError,
            "explicit elastic shadow layer budgets must match profile shadow_experts",
        ):
            config.reconcile_ep_shadow_layer_budgets(conflict, budgets)

    def test_manifest_emits_preset_hash_budgets_and_signed_capacities(self):
        rec = self.m["recipe"]
        presets = self.m["presets"]
        ctx_cls = self.m["context"]
        scope = self.m["scope"]
        ckpt = self.m["checkpoint"](repository="org/model", revision="rev1")
        budgets = presets.preset_layer_budgets("k2")
        w13 = [64 if layer_idx not in (30, 31, 33, 35, 38, 39) else 0 for layer_idx in range(40)]
        w2 = [32 if layer_idx not in (30, 31, 33, 35, 38, 39) else 0 for layer_idx in range(40)]
        rec._register_ep_shadow_csf_capacities(
            ckpt, tuple(w13), tuple(w2), layer_shadow_experts=budgets
        )
        params = rec.DeepSeek41Parameters(
            dp_ep=True, ep_shadow_experts=7, ep_shadow_layer_experts="k2"
        )
        ctx = ctx_cls(checkpoint=ckpt, world_size=4, gpus=(), explicit_flags=frozenset())
        manifest = {k: (s, v) for k, s, v in params.manifest_parameters(ctx)}
        self.assertEqual(manifest["ep_shadow_experts"], (scope.TARGET_WEIGHT, 7))
        self.assertEqual(
            manifest["ep_shadow_selection"],
            (scope.TARGET_WEIGHT, "router_correction_bias"),
        )
        self.assertEqual(manifest["ep_shadow_layer_experts_preset"], (scope.TARGET_WEIGHT, "k2"))
        self.assertEqual(
            manifest["ep_shadow_profile_sha256"],
            (scope.TARGET_WEIGHT, presets.preset_profile_sha256("k2")),
        )
        self.assertEqual(manifest["ep_shadow_layer_experts"], (scope.TARGET_WEIGHT, list(budgets)))
        self.assertEqual(manifest["ep_shadow_csf_w13_record_capacity"], (scope.TARGET_WEIGHT, w13))
        self.assertEqual(manifest["ep_shadow_csf_w2_record_capacity"], (scope.TARGET_WEIGHT, w2))
        self.assertEqual(manifest["ep_shadow_csf_quantization"], (scope.TARGET_WEIGHT, "mxfp4"))

    def test_manifest_emits_resolved_csf_quantization_with_capacities(self):
        rec = self.m["recipe"]
        ctx_cls = self.m["context"]
        scope = self.m["scope"]
        ckpt = self.m["checkpoint"](repository="org/model", revision="rev-nvfp4")
        budgets = self.m["presets"].preset_layer_budgets("k2")
        w13 = [32 if budget > 0 else 0 for budget in budgets]
        w2 = [16 if budget > 0 else 0 for budget in budgets]
        rec._register_ep_shadow_csf_capacities(
            ckpt,
            tuple(w13),
            tuple(w2),
            quantization="nvfp4",
            layer_shadow_experts=budgets,
        )
        params = rec.DeepSeek41Parameters(
            dp_ep=True, ep_shadow_experts=7, ep_shadow_layer_experts="k2"
        )
        ctx = ctx_cls(checkpoint=ckpt, world_size=4, gpus=(), explicit_flags=frozenset())
        manifest = {k: (s, v) for k, s, v in params.manifest_parameters(ctx)}
        self.assertEqual(manifest["ep_shadow_csf_quantization"], (scope.TARGET_WEIGHT, "nvfp4"))
        self.assertEqual(manifest["ep_shadow_csf_w13_record_capacity"], (scope.TARGET_WEIGHT, w13))
        self.assertEqual(manifest["ep_shadow_csf_w2_record_capacity"], (scope.TARGET_WEIGHT, w2))

    def test_tensor_snapshot_rejects_mixed_active_csf_encodings(self):
        rec = self.m["recipe"]
        tensors = {}
        for layer, suffix in (
            (0, ".mxfp4_csf_exceptions"),
            (1, ".csf32_exceptions"),
        ):
            for expert in range(384):
                for projection in ("w3", "w1", "w2"):
                    base = f"layers.{layer}.ffn.experts.{expert}.{projection}.scale"
                    tensors[base + suffix] = {"nbytes": 64}
        checkpoint = types.SimpleNamespace(
            repository="org/model",
            revision="rev-mixed-encodings",
            tensors=tensors,
        )
        budgets = (1, 1) + (0,) * 38
        with self.assertRaisesRegex(
            ValueError,
            "mixes compact CSF scale encodings across layers",
        ):
            rec._resolve_ep_shadow_csf_metadata(
                checkpoint,
                num_shadow_experts=1,
                layer_shadow_experts=budgets,
            )
        cold_mixed_tensors = {}
        for layer, suffix in (
            (0, ".mxfp4_csf_exceptions"),
            (1, ".mxfp4_csf_exceptions"),
            (2, ".csf32_exceptions"),
        ):
            for expert in range(384):
                for projection in ("w3", "w1", "w2"):
                    base = f"layers.{layer}.ffn.experts.{expert}.{projection}.scale"
                    cold_mixed_tensors[base + suffix] = {"nbytes": 64}
        cold_checkpoint = types.SimpleNamespace(
            repository="org/model",
            revision="rev-cold-mixed-encodings",
            tensors=cold_mixed_tensors,
        )
        with self.assertRaisesRegex(
            ValueError,
            "mixes compact CSF scale encodings across layers",
        ):
            rec._resolve_ep_shadow_csf_metadata(
                cold_checkpoint,
                num_shadow_experts=1,
                layer_shadow_experts=budgets,
            )

    def test_tensor_snapshot_reports_consistent_active_csf_encoding(self):
        rec = self.m["recipe"]
        tensors = {}
        for layer in (0, 1):
            for expert in range(384):
                for projection in ("w3", "w1", "w2"):
                    base = f"layers.{layer}.ffn.experts.{expert}.{projection}.scale"
                    tensors[base + ".csf32_exceptions"] = {"nbytes": 64}
        checkpoint = types.SimpleNamespace(
            repository="org/model",
            revision="rev-consistent-encodings",
            tensors=tensors,
        )
        budgets = (1, 1) + (0,) * 38
        w13, w2, quantization = rec._resolve_ep_shadow_csf_metadata(
            checkpoint,
            num_shadow_experts=1,
            layer_shadow_experts=budgets,
        )
        self.assertEqual(quantization, "nvfp4")
        self.assertEqual(w13[:2], (32, 32))
        self.assertEqual(w2[:2], (32, 32))
        self.assertTrue(all(value == 0 for value in w13[2:]))
        self.assertTrue(all(value == 0 for value in w2[2:]))

    def test_manifest_rejects_unsupported_csf_quantization(self):
        rec = self.m["recipe"]
        ctx_cls = self.m["context"]
        ckpt = self.m["checkpoint"](repository="org/model", revision="rev-bad-quant")
        budgets = self.m["presets"].preset_layer_budgets("k2")
        w13 = [32 if budget > 0 else 0 for budget in budgets]
        w2 = [16 if budget > 0 else 0 for budget in budgets]
        rec._register_ep_shadow_csf_capacities(
            ckpt,
            tuple(w13),
            tuple(w2),
            quantization="bf16",
            layer_shadow_experts=budgets,
        )
        params = rec.DeepSeek41Parameters(
            dp_ep=True, ep_shadow_experts=7, ep_shadow_layer_experts="k2"
        )
        ctx = ctx_cls(checkpoint=ckpt, world_size=4, gpus=(), explicit_flags=frozenset())
        with self.assertRaisesRegex(ValueError, "ep_shadow_csf_quantization must be"):
            params.manifest_parameters(ctx)

    def test_elastic_capacity_registration_is_keyed_by_budget_tuple(self):
        rec = self.m["recipe"]
        ctx_cls = self.m["context"]
        ckpt_cls = self.m["checkpoint"]
        presets = self.m["presets"]
        budgets_k4 = presets.preset_layer_budgets("k4")
        w13 = [48 if budget > 0 else 0 for budget in budgets_k4]
        w2 = [32 if budget > 0 else 0 for budget in budgets_k4]
        params = rec.DeepSeek41Parameters(
            dp_ep=True, ep_shadow_experts=14, ep_shadow_layer_experts="k4"
        )
        for revision, register in (
            (
                "rev-k4-snapshot",
                lambda ckpt: rec._register_ep_shadow_csf_capacities(
                    ckpt, tuple(w13), tuple(w2), layer_shadow_experts=budgets_k4
                ),
            ),
            (
                "rev-k4-prepared",
                lambda ckpt: rec._record_prepared_ep_shadow_csf_capacities(
                    types.SimpleNamespace(parameters=params, checkpoint=ckpt),
                    types.SimpleNamespace(
                        memory_report={
                            "ranks": [
                                {
                                    "ep_shadow_csf_w13_record_capacity": w13,
                                    "ep_shadow_csf_w2_record_capacity": w2,
                                    "ep_shadow_csf_quantization": "mxfp4",
                                }
                            ]
                        }
                    ),
                ),
            ),
        ):
            ckpt = ckpt_cls(repository="org/model", revision=revision)
            register(ckpt)
            self.assertEqual(
                rec._resolve_ep_shadow_csf_metadata(
                    ckpt, num_shadow_experts=14, layer_shadow_experts=budgets_k4
                ),
                (tuple(w13), tuple(w2), "mxfp4"),
            )
            # The uniform budget key remains unresolved for elastic zero-layer capacities.
            self.assertIsNone(
                rec._resolve_ep_shadow_csf_metadata(
                    ckpt, num_shadow_experts=14, layer_shadow_experts=(4,) * 40
                )
            )
            ctx = ctx_cls(checkpoint=ckpt, world_size=4, gpus=(), explicit_flags=frozenset())
            manifest = {k: (s, v) for k, s, v in params.manifest_parameters(ctx)}
            self.assertEqual(manifest["ep_shadow_csf_w13_record_capacity"][1], w13)
            self.assertEqual(manifest["ep_shadow_csf_w2_record_capacity"][1], w2)
            self.assertEqual(manifest["ep_shadow_csf_quantization"][1], "mxfp4")

    def test_qualifier_forwarding_and_reference_stripping_for_preset_flag(self):
        module = _load_direct("qualify.deepseek41_dp_ep", "qualify/deepseek41_dp_ep.py")
        raw = ["--dp-ep", "--ep-shadow-layer-experts", "k4", "--ep-shadow-experts", "14"]
        candidate = module.build_model_subprocess_argv(
            raw,
            role="candidate",
            gpus=("0", "1"),
            output_path=Path("candidate.json"),
            trace_path=Path("candidate.pt"),
        )
        self.assertIn("--ep-shadow-layer-experts", candidate)
        self.assertEqual(candidate[candidate.index("--ep-shadow-layer-experts") + 1], "k4")
        reference = module.build_model_subprocess_argv(
            raw,
            role="reference",
            gpus=("0", "1"),
            output_path=Path("reference.json"),
            trace_path=Path("reference.pt"),
        )
        self.assertNotIn("--ep-shadow-layer-experts", reference)
        self.assertNotIn("--ep-shadow-experts", reference)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU tests for DeepSeek V4.1 in-export manifest, CSF, and shadow checks."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _write_mini_csf_safetensors(
    directory: Path,
    *,
    num_layers: int = 2,
    num_experts: int = 4,
    w13_exc_per_layer: list[int],
    w2_exc_per_layer: list[int],
    suffix: str = ".mxfp4_csf_exceptions",
) -> Path:
    """Write a header-only safetensors checkpoint with exact CSF exception counts."""
    header: dict[str, dict[str, object]] = {}
    offset = 0
    for layer in range(num_layers):
        for expert in range(num_experts):
            for proj, count in (
                ("w3", w13_exc_per_layer[layer]),
                ("w1", max(1, w13_exc_per_layer[layer] - 1)),
                ("w2", w2_exc_per_layer[layer]),
            ):
                key = f"layers.{layer}.ffn.experts.{expert}.{proj}.scale{suffix}"
                # 4-byte uint32 record for mxfp4_csf_exceptions, 2-byte uint16 for csf32_exceptions.
                record_width = 2 if suffix == ".csf32_exceptions" else 4
                nbytes = count * record_width
                header[key] = {
                    "dtype": "U16" if record_width == 2 else "U32",
                    "shape": [count],
                    "data_offsets": [offset, offset + nbytes],
                }
                offset += nbytes
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    shard = directory / "model.safetensors"
    shard.write_bytes(struct.pack("<Q", len(encoded)) + encoded)
    return directory


def _load_export_audit_bundle():
    """Load pure-stdlib DeepSeek shadow/export audit modules without torch or ignition."""
    saved = {
        k: v
        for k, v in sys.modules.items()
        if k == "hyperflare_recipes" or k.startswith("hyperflare_recipes.")
    }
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

    def load(name: str, rel: str):
        spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    try:
        shadow_csf = load(
            "hyperflare_recipes.components.shadow_csf",
            "hyperflare_recipes/components/shadow_csf.py",
        )
        config = load(
            "hyperflare_recipes.recipes.deepseek41.config",
            "hyperflare_recipes/recipes/deepseek41/config.py",
        )
        presets = load(
            "hyperflare_recipes.recipes.deepseek41.shadow_presets",
            "hyperflare_recipes/recipes/deepseek41/shadow_presets.py",
        )
        accounting = load(
            "hyperflare_recipes.recipes.deepseek41.shadow_accounting",
            "hyperflare_recipes/recipes/deepseek41/shadow_accounting.py",
        )
        audit = load(
            "hyperflare_recipes.recipes.deepseek41.shadow_manifest_audit",
            "hyperflare_recipes/recipes/deepseek41/shadow_manifest_audit.py",
        )
        export_audit = load(
            "hyperflare_recipes.recipes.deepseek41.export_audit",
            "hyperflare_recipes/recipes/deepseek41/export_audit.py",
        )
        return SimpleNamespace(
            shadow_csf=shadow_csf,
            config=config,
            presets=presets,
            accounting=accounting,
            audit=audit,
            export_audit=export_audit,
        )
    finally:
        for k in list(sys.modules):
            if k == "hyperflare_recipes" or k.startswith("hyperflare_recipes."):
                sys.modules.pop(k, None)
        sys.modules.update(saved)


class DeepSeek41InExportAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mods = _load_export_audit_bundle()

    def _valid_rank_config_and_memory(self, *, elastic: bool = True, csf: bool = True):
        budgets = tuple(self.mods.presets.preset_layer_budgets("k4")) if elastic else None
        shadow_experts = 14 if elastic else 4
        w13 = [48 if b > 0 else 0 for b in budgets] if budgets is not None else [48] * 40
        w2 = [32 if b > 0 else 0 for b in budgets] if budgets is not None else [32] * 40
        config = SimpleNamespace(
            dp_ep=True,
            ep_dispatch_codec="mxfp8",
            ep_combine_codec="bf16",
            ep_expert_layout="compact_w4a8",
            ep_shadow_experts=shadow_experts,
            ep_shadow_layer_budgets=budgets,
            expert_scale_compression="csf" if csf else None,
            dp_ep_prefill_tbo=True,
            dp_ep_verify_tbo=False,
            dp_ep_coexec_prefill=True,
            dp_ep_cp_prefill=True,
            dp_ep_cp_sharded_kv_decode=True,
            dp_ep_verify_w4a4_mx=False,
            dp_ep_narrow_max_fleet_concurrency=32,
            dp_ep_narrow_dma_mxfp8=True,
            prefill_dma_codec="bf16",
            prefill_w4a4_mx=False,
            draft_w4a4_mx=False,
            full_4k_packed_prefill=False,
            interleaved_kv_pages=True,
            packed_grammar_mask=True,
            sa_extension_depth=16,
            speculative_schedule="split",
            split_speculative_drafts=1,
        )
        memory = {
            "dp_ep": True,
            "ep_dispatch_codec": "mxfp8",
            "ep_combine_codec": "bf16",
            "ep_expert_layout": "compact_w4a8",
            "ep_max_local_tokens": 1024,
            "ep_shadow_experts": shadow_experts,
            "ep_shadow_layer_experts": list(budgets) if budgets is not None else None,
            "ep_shadow_csf_w13_record_capacity": w13 if csf else None,
            "ep_shadow_csf_w2_record_capacity": w2 if csf else None,
            "ep_shadow_csf_quantization": "mxfp4" if csf else None,
            "dp_ep_prefill_tbo": True,
            "dp_ep_verify_tbo": False,
            "dp_ep_coexec_prefill": True,
            "dp_ep_cp_prefill": True,
            "dp_ep_cp_zigzag": True,
            "dp_ep_cp_sharded_kv_decode": True,
            "dp_ep_narrow_max_fleet_concurrency": 32,
            "dp_ep_narrow_dma_mxfp8": True,
            "interleaved_kv_pages": True,
            "packed_grammar_mask": True,
            "sa_extension_depth": 16,
            "speculative_schedule": "split",
            "split_speculative_drafts": 1,
        }
        return config, memory

    def test_local_repository_path_discovery_fails_closed_on_non_directory(self):
        ea = self.mods.export_audit
        mini_text = {"num_hidden_layers": 2, "n_routed_experts": 4}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            regular = root / "checkpoint-file"
            regular.write_text("not a checkpoint directory", encoding="utf-8")
            fifo = root / "checkpoint-fifo"
            os.mkfifo(fifo)
            dangling = root / "checkpoint-dangling"
            dangling.symlink_to(root / "missing-checkpoint")
            missing = root / "missing-checkpoint"
            for label, path in (
                ("regular file", regular),
                ("FIFO", fifo),
                ("dangling symlink", dangling),
            ):
                with self.subTest(label=label):
                    source = SimpleNamespace(repository=str(path))
                    with self.assertRaises(ValueError):
                        ea._inspect_checkpoint_csf_source(
                            source,
                            num_shadow_experts=4,
                            layer_shadow_experts=(4, 2),
                            text=mini_text,
                        )
                    result = ea.audit_checkpoint_csf_consistency(
                        source,
                        w13_caps=(48, 32),
                        w2_caps=(32, 16),
                        quantization="mxfp4",
                        num_shadow_experts=4,
                        layer_shadow_experts=(4, 2),
                        text=mini_text,
                    )
                    self.assertTrue(result.checked)
                    self.assertFalse(result.ok)
                    self.assertTrue(any("checkpoint CSF inspection failed" in issue for issue in result.issues))

            absent = SimpleNamespace(repository=str(missing))
            self.assertIsNone(
                ea._inspect_checkpoint_csf_source(
                    absent,
                    num_shadow_experts=4,
                    layer_shadow_experts=(4, 2),
                    text=mini_text,
                )
            )
            absent_result = ea.audit_checkpoint_csf_consistency(
                absent,
                w13_caps=(48, 32),
                w2_caps=(32, 16),
                quantization="mxfp4",
                num_shadow_experts=4,
                layer_shadow_experts=(4, 2),
                text=mini_text,
            )
            self.assertFalse(absent_result.checked)
            self.assertTrue(absent_result.ok)

            flat = root / "flat-checkpoint"
            flat.mkdir()
            _write_mini_csf_safetensors(
                flat,
                num_layers=2,
                num_experts=4,
                w13_exc_per_layer=[35, 19],
                w2_exc_per_layer=[17, 12],
                suffix=".mxfp4_csf_exceptions",
            )
            directory_result = ea.audit_checkpoint_csf_consistency(
                SimpleNamespace(repository=str(flat)),
                w13_caps=(48, 32),
                w2_caps=(32, 16),
                quantization="mxfp4",
                num_shadow_experts=4,
                layer_shadow_experts=(4, 2),
                text=mini_text,
            )
            self.assertTrue(directory_result.checked)
            self.assertTrue(directory_result.ok, directory_result.issues)

            linked = root / "linked-checkpoint"
            linked.symlink_to(flat, target_is_directory=True)
            linked_result = ea.audit_checkpoint_csf_consistency(
                SimpleNamespace(repository=str(linked)),
                w13_caps=(48, 32),
                w2_caps=(32, 16),
                quantization="mxfp4",
                num_shadow_experts=4,
                layer_shadow_experts=(4, 2),
                text=mini_text,
            )
            self.assertTrue(linked_result.checked)
            self.assertTrue(linked_result.ok, linked_result.issues)

    def test_bootstrap_and_recipe_wire_in_export_checks_with_cleanup(self) -> None:
        bootstrap_tree = ast.parse(
            (REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py").read_text(encoding="utf-8")
        )
        prepare_rank = next(
            node
            for node in bootstrap_tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare_rank"
        )
        rank_try_blocks = [node for node in ast.walk(prepare_rank) if isinstance(node, ast.Try)]
        self.assertTrue(
            any(
                any(
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == "validate_rank_export_contract"
                    for stmt in block.body
                    for call in ast.walk(stmt)
                )
                and any(
                    isinstance(handler_node, ast.Call)
                    and isinstance(handler_node.func, ast.Name)
                    and handler_node.func.id == "close"
                    for handler in block.handlers
                    for handler_node in ast.walk(handler)
                )
                for block in rank_try_blocks
            ),
            "prepare_rank() must wrap validate_rank_export_contract in try/except closing model",
        )

        recipe_tree = ast.parse(
            (REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/recipe.py").read_text(encoding="utf-8")
        )
        prepare_fn = next(
            node
            for node in recipe_tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare"
        )
        prep_try_blocks = [node for node in ast.walk(prepare_fn) if isinstance(node, ast.Try)]
        self.assertTrue(
            any(
                {
                    "_record_prepared_ep_shadow_csf_capacities",
                    "validate_prepared_export_manifest",
                }.issubset(
                    {
                        call.func.id
                        for stmt in block.body
                        for call in ast.walk(stmt)
                        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    }
                )
                and any(
                    isinstance(hnode, ast.Name) and hnode.id == "_EP_SHADOW_CSF_RUNTIME_CAPACITIES"
                    for handler in block.handlers
                    for hnode in ast.walk(handler)
                )
                and any(
                    isinstance(hnode, ast.Call)
                    and isinstance(hnode.func, ast.Name)
                    and hnode.func.id == "close"
                    for handler in block.handlers
                    for hnode in ast.walk(handler)
                )
                for block in prep_try_blocks
            ),
            "prepare() must wrap registration + export audit in try/except restoring cache and closing prepared",
        )

    def test_rank_export_contract_accepts_valid_and_rejects_broken_csf_and_flags(self) -> None:
        ea = self.mods.export_audit
        cfg, mem = self._valid_rank_config_and_memory(elastic=True, csf=True)
        ea.validate_rank_export_contract(cfg, mem)

        # Native-scale shadow export without CSF fields passes.
        cfg_nat, mem_nat = self._valid_rank_config_and_memory(elastic=True, csf=False)
        ea.validate_rank_export_contract(cfg_nat, mem_nat)

        # Missing CSF capacities on a CSF shadow export fails closed inside bootstrap.py.
        bad_missing = dict(mem, ep_shadow_csf_w13_record_capacity=None)
        with self.assertRaisesRegex(ValueError, "omitted ep_shadow_csf_w13_record_capacity"):
            ea.validate_rank_export_contract(cfg, bad_missing)

        # Bool masquerading as int must be rejected before int coercion.
        bad_bool = dict(mem)
        bad_bool["ep_shadow_csf_w13_record_capacity"] = [False if v == 0 else v for v in mem["ep_shadow_csf_w13_record_capacity"]]
        with self.assertRaisesRegex(ValueError, "must be an integer"):
            ea.validate_rank_export_contract(cfg, bad_bool)

        # Ember u32 cap: aligned 2**32 - 16 passes, 2**32 fails.
        ok_u32 = dict(mem)
        ok_u32["ep_shadow_csf_w13_record_capacity"] = [
            ea.MAX_U32_ALIGNED_CSF_CAPACITY if v > 0 else 0
            for v in mem["ep_shadow_csf_w13_record_capacity"]
        ]
        ea.validate_rank_export_contract(cfg, ok_u32)

        bad_u32 = dict(mem)
        bad_u32["ep_shadow_csf_w13_record_capacity"] = [
            (1 << 32) if v > 0 else 0 for v in mem["ep_shadow_csf_w13_record_capacity"]
        ]
        with self.assertRaisesRegex(ValueError, "exceeds aligned u32 limit"):
            ea.validate_rank_export_contract(cfg, bad_u32)

        # Non-zero capacity on a cold K_l=0 layer fails closed.
        bad_cold = dict(mem)
        caps = list(mem["ep_shadow_csf_w13_record_capacity"])
        zero_idx = caps.index(0)
        caps[zero_idx] = 16
        bad_cold["ep_shadow_csf_w13_record_capacity"] = caps
        with self.assertRaisesRegex(ValueError, "must be 0 for a K_l=0"):
            ea.validate_rank_export_contract(cfg, bad_cold)

        # Elastic layer vector with ep_shadow_experts > 16 violates Ember EpShadowContract::validate.
        cfg_over16 = SimpleNamespace(**vars(cfg))
        cfg_over16.ep_shadow_experts = 20
        mem_over16 = dict(mem, ep_shadow_experts=20)
        with self.assertRaisesRegex(ValueError, "exceeds elastic maximum"):
            ea.validate_rank_export_contract(cfg_over16, mem_over16)

        # Stale CSF metadata on a non-CSF shadow export fails closed.
        bad_stale_csf = dict(mem_nat, ep_shadow_csf_quantization="mxfp4")
        with self.assertRaisesRegex(ValueError, "stale CSF metadata"):
            ea.validate_rank_export_contract(cfg_nat, bad_stale_csf)

        # Dropped active flag in memory_report fails closed.
        bad_flag = dict(mem, dp_ep_cp_zigzag=False)
        with self.assertRaisesRegex(ValueError, "dp_ep_cp_zigzag"):
            ea.validate_rank_export_contract(cfg, bad_flag)

        # Missing non-default speculative_schedule / split_speculative_drafts fail closed.
        bad_no_sched = dict(mem)
        bad_no_sched.pop("speculative_schedule")
        with self.assertRaisesRegex(ValueError, "speculative_schedule"):
            ea.validate_rank_export_contract(cfg, bad_no_sched)
        bad_no_drafts = dict(mem)
        bad_no_drafts.pop("split_speculative_drafts")
        with self.assertRaisesRegex(ValueError, "split_speculative_drafts"):
            ea.validate_rank_export_contract(cfg, bad_no_drafts)

        # Uniform shadow config rejects unexpected elastic layer budgets in memory_report.
        cfg_uni, mem_uni = self._valid_rank_config_and_memory(elastic=False, csf=True)
        ea.validate_rank_export_contract(cfg_uni, mem_uni)
        bad_uni_elastic = dict(mem_uni, ep_shadow_layer_experts=[1] * 40)
        with self.assertRaisesRegex(ValueError, "unexpected ep_shadow_layer_experts for a uniform shadow config"):
            ea.validate_rank_export_contract(cfg_uni, bad_uni_elastic)

    def test_prepared_csf_rank_reports_rejects_coercion_partial_and_invalid_quant(self) -> None:
        ea = self.mods.export_audit
        budgets = tuple(self.mods.presets.preset_layer_budgets("k4"))
        w13 = [48 if b > 0 else 0 for b in budgets]
        w2 = [32 if b > 0 else 0 for b in budgets]
        params = SimpleNamespace(
            dp_ep=True,
            ep_shadow_experts=14,
            expert_scale_compression=SimpleNamespace(encoding="csf"),
            _ep_shadow_layer_budgets=lambda: budgets,
        )
        plan = SimpleNamespace(parameters=params, checkpoint=SimpleNamespace(repository="r", revision="1"))

        # Valid 2-rank agreement passes.
        good = SimpleNamespace(
            memory_report={
                "ranks": [
                    {
                        "ep_shadow_csf_w13_record_capacity": w13,
                        "ep_shadow_csf_w2_record_capacity": w2,
                        "ep_shadow_csf_quantization": "mxfp4",
                    },
                    {
                        "ep_shadow_csf_w13_record_capacity": w13,
                        "ep_shadow_csf_w2_record_capacity": w2,
                        "ep_shadow_csf_quantization": "mxfp4",
                    },
                ]
            }
        )
        self.assertEqual(
            ea.validate_prepared_csf_rank_reports(plan, good),
            (tuple(w13), tuple(w2), "mxfp4"),
        )

        # String or bool entries are rejected BEFORE int coercion.
        bad_str = SimpleNamespace(
            memory_report={
                "ep_shadow_csf_w13_record_capacity": ["48" if b > 0 else 0 for b in budgets],
                "ep_shadow_csf_w2_record_capacity": w2,
                "ep_shadow_csf_quantization": "mxfp4",
            }
        )
        with self.assertRaisesRegex(ValueError, "must be an integer"):
            ea.validate_prepared_csf_rank_reports(plan, bad_str)

        # Missing quantization is rejected rather than silently defaulting to mxfp4.
        bad_no_quant = SimpleNamespace(
            memory_report={
                "ep_shadow_csf_w13_record_capacity": w13,
                "ep_shadow_csf_w2_record_capacity": w2,
            }
        )
        with self.assertRaisesRegex(ValueError, "omitted ep_shadow_csf_quantization"):
            ea.validate_prepared_csf_rank_reports(plan, bad_no_quant)

        # Unknown quantization is rejected.
        bad_quant = SimpleNamespace(
            memory_report={
                "ep_shadow_csf_w13_record_capacity": w13,
                "ep_shadow_csf_w2_record_capacity": w2,
                "ep_shadow_csf_quantization": "fp8",
            }
        )
        with self.assertRaisesRegex(ValueError, "ep_shadow_csf_quantization must be one of"):
            ea.validate_prepared_csf_rank_reports(plan, bad_quant)

        # Partial rank report (rank 0 reports capacities, rank 1 omits them) fails closed.
        partial = SimpleNamespace(
            memory_report={
                "ranks": [
                    {
                        "ep_shadow_csf_w13_record_capacity": w13,
                        "ep_shadow_csf_w2_record_capacity": w2,
                        "ep_shadow_csf_quantization": "mxfp4",
                    },
                    {"ep_shadow_experts": 14},
                ]
            }
        )
        with self.assertRaisesRegex(ValueError, "only a subset of prepared ranks reported"):
            ea.validate_prepared_csf_rank_reports(plan, partial)

        # Diverging rank reports (rank 0 vs rank 1 disagree on capacity) fail closed.
        w13_div = [64 if b > 0 else 0 for b in budgets]
        diverging = SimpleNamespace(
            memory_report={
                "ranks": [
                    {
                        "ep_shadow_csf_w13_record_capacity": w13,
                        "ep_shadow_csf_w2_record_capacity": w2,
                        "ep_shadow_csf_quantization": "mxfp4",
                    },
                    {
                        "ep_shadow_csf_w13_record_capacity": w13_div,
                        "ep_shadow_csf_w2_record_capacity": w2,
                        "ep_shadow_csf_quantization": "mxfp4",
                    },
                ]
            }
        )
        with self.assertRaisesRegex(ValueError, "diverged on EP shadow CSF record capacities"):
            ea.validate_prepared_csf_rank_reports(plan, diverging)

        # All ranks omitting CSF capacities or missing memory_report on a CSF export fail closed.
        all_omitted = SimpleNamespace(memory_report={"ranks": [{"ep_shadow_experts": 14}]})
        with self.assertRaisesRegex(ValueError, "omitted ep_shadow_csf_w13_record_capacity"):
            ea.validate_prepared_csf_rank_reports(plan, all_omitted)
        with self.assertRaisesRegex(ValueError, "missing memory_report for a CSF shadow export"):
            ea.validate_prepared_csf_rank_reports(plan, SimpleNamespace(memory_report=None))

        # Stale CSF capacities on a native-scale export are rejected.
        native_params = SimpleNamespace(
            dp_ep=True,
            ep_shadow_experts=14,
            expert_scale_compression=SimpleNamespace(encoding=None),
            _ep_shadow_layer_budgets=lambda: budgets,
        )
        native_plan = SimpleNamespace(parameters=native_params, checkpoint=plan.checkpoint)
        with self.assertRaisesRegex(ValueError, "stale EP shadow CSF capacities"):
            ea.validate_prepared_csf_rank_reports(native_plan, good)
        # Native-scale export omitting CSF fields returns None cleanly.
        self.assertIsNone(ea.validate_prepared_csf_rank_reports(native_plan, all_omitted))

    def test_checkpoint_csf_consistency_catches_stale_capacities_and_quant_drift(self) -> None:
        ea = self.mods.export_audit
        mini_text = {"num_hidden_layers": 2, "n_routed_experts": 4}
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp)
            _write_mini_csf_safetensors(
                ckpt_dir,
                num_layers=2,
                num_experts=4,
                w13_exc_per_layer=[35, 19],
                w2_exc_per_layer=[17, 12],
                suffix=".mxfp4_csf_exceptions",
            )
            # Aligned capacities: layer 0 -> w13=48, w2=32; layer 1 -> w13=32, w2=16.
            res_ok = ea.audit_checkpoint_csf_consistency(
                ckpt_dir,
                w13_caps=(48, 32),
                w2_caps=(32, 16),
                quantization="mxfp4",
                num_shadow_experts=4,
                layer_shadow_experts=(4, 2),
                text=mini_text,
            )
            self.assertTrue(res_ok.checked)
            self.assertTrue(res_ok.ok, res_ok.issues)

            # Elastic masking K_1=0 masks layer 1 to 0.
            res_masked = ea.audit_checkpoint_csf_consistency(
                ckpt_dir,
                w13_caps=(48, 0),
                w2_caps=(32, 0),
                quantization="mxfp4",
                num_shadow_experts=4,
                layer_shadow_experts=(4, 0),
                text=mini_text,
            )
            self.assertTrue(res_masked.checked)
            self.assertTrue(res_masked.ok, res_masked.issues)

            # Stale capacity on layer 1 is caught with exact layer diagnostic.
            res_stale = ea.audit_checkpoint_csf_consistency(
                ckpt_dir,
                w13_caps=(48, 64),
                w2_caps=(32, 16),
                quantization="mxfp4",
                num_shadow_experts=4,
                layer_shadow_experts=(4, 2),
                text=mini_text,
            )
            self.assertTrue(res_stale.checked)
            self.assertFalse(res_stale.ok)
            self.assertTrue(any("layer 1: declared=64 checkpoint=32" in msg for msg in res_stale.issues))

            # Quantization drift (nvfp4 vs checkpoint mxfp4) is caught.
            res_quant = ea.audit_checkpoint_csf_consistency(
                ckpt_dir,
                w13_caps=(48, 32),
                w2_caps=(32, 16),
                quantization="nvfp4",
                num_shadow_experts=4,
                layer_shadow_experts=(4, 2),
                text=mini_text,
            )
            self.assertFalse(res_quant.ok)
            self.assertTrue(any("disagrees with checkpoint" in msg for msg in res_quant.issues))

        # Native checkpoint directory (no CSF exception tensors) is skipped cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            res_native = ea.audit_checkpoint_csf_consistency(
                Path(tmp),
                w13_caps=(48, 32),
                w2_caps=(32, 16),
                quantization="mxfp4",
                num_shadow_experts=4,
                text=mini_text,
            )
            self.assertFalse(res_native.checked)
            self.assertTrue(res_native.ok)

    def test_prepared_export_manifest_e2e_and_cleanup_on_failure(self) -> None:
        from tests.recipes.test_deepseek41_elastic_shadow_capacity_cache import (
            _load_recipe_module,
            _load_shadow_modules,
        )

        saved_sys_modules = {
            key: value
            for key, value in sys.modules.items()
            if key == "ignition"
            or key.startswith("ignition.")
            or key == "hyperflare_recipes"
            or key.startswith("hyperflare_recipes.")
        }
        recipe = None
        try:
            csf_mod, cfg_mod, acct_mod = _load_shadow_modules()
            recipe, Checkpoint, ParameterContext, Scope = _load_recipe_module(csf_mod, cfg_mod, acct_mod)
            # Mirror real ignition.parameters.RecipeParameters.manifest_parameters for non-DP-EP fields.
            base_cls = recipe.DeepSeek41Parameters.__mro__[1]

            def _stub_base_manifest(self, context):
                entries = [
                    (
                        name,
                        Scope.DEPLOYMENT
                        if name in ("row_shard_prefill", "row_shard_attention")
                        else Scope.COMBINE,
                        getattr(self, name),
                    )
                    for name in (
                        "mla_compute_mode",
                        "prefill_dma_codec",
                        "speculative_schedule",
                        "split_speculative_drafts",
                        "sa_extension_depth",
                        "packed_grammar_mask",
                        "proposal_probabilities_dtype",
                        "row_shard_prefill",
                        "row_shard_attention",
                        "packed_prefill",
                        "wide_packed_prefill",
                        "interleaved_kv_pages",
                        "full_4k_packed_prefill",
                        "prefill_w4a4_mx",
                        "prefill_w4a4_mx_p1_only",
                        "draft_w4a4_mx",
                    )
                    if hasattr(self, name)
                ]
                enc = getattr(getattr(self, "expert_scale_compression", None), "encoding", None)
                if enc is not None:
                    entries.append(("expert_scale_compression", Scope.TARGET_WEIGHT, enc))
                nda = getattr(self, "native_dense_activations", None)
                if nda is not None:
                    entries.append(("native_dense_activations", Scope.DEPLOYMENT, bool(getattr(nda, "enabled", False))))
                so = getattr(self, "stream_overlap", None)
                if so is not None:
                    entries.append(("stream_overlap", Scope.DEPLOYMENT, bool(getattr(so, "enabled", True))))
                sidecar = getattr(self, "steering_sidecar", None)
                if sidecar is not None:
                    entries.append(("steering_sidecar", Scope.COMBINE, sidecar))
                offload = getattr(self, "tiered_moe_offload", None)
                if offload is not None:
                    entries.append(("tiered_moe_offload", Scope.DEPLOYMENT, bool(getattr(offload, "enabled", False))))
                    entries.append(("offload_predictor", Scope.DEPLOYMENT, getattr(offload, "predictor_mode", "auto")))
                    if getattr(offload, "predictor_weights", None) is not None:
                        entries.append(("offload_predictor_weights", Scope.DEPLOYMENT, offload.predictor_weights))
                return entries

            base_cls.manifest_parameters = _stub_base_manifest
            budgets_k4 = self.mods.presets.preset_layer_budgets("k4")
            w13 = [48 if b > 0 else 0 for b in budgets_k4]
            w2 = [32 if b > 0 else 0 for b in budgets_k4]
            recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES.clear()
            ckpt = Checkpoint(
                alias="deepseek-v4.1-flash",
                repository="deepseek-ai/DeepSeek-V4.1-Flash-1214",
                revision="rev-e2e-audit",
                architecture="DeepseekV41ForCausalLM",
            )
            # Active verify-TBO with default min_tokens=627 must NOT false-positive on omitted min_tokens.
            params = recipe.DeepSeek41Parameters(
                dp_ep=True,
                ep_shadow_experts=14,
                ep_shadow_layer_experts="k4",
                dp_ep_verify_tbo=True,
                dp_ep_verify_tbo_min_tokens=cfg_mod.DP_EP_VERIFY_TBO_MIN_TOKENS,
                prefill_w4a4_mx=True,
            )
            ctx = ParameterContext(checkpoint=ckpt, world_size=4)
            # Pre-prepare HF checkpoint still omits CSF capacities (no regression on planning path).
            pre = {k: v for k, _, v in params.manifest_parameters(ctx)}
            self.assertNotIn("ep_shadow_csf_w13_record_capacity", pre)
            self.assertNotIn("dp_ep_verify_tbo_min_tokens", pre)

            plan = SimpleNamespace(parameters=params, checkpoint=ckpt, world_size=4, parameter_context=ctx)
            closed = []

            class FakePrepared:
                def __init__(self, report):
                    self.memory_report = report

                def close(self):
                    closed.append(True)

            # 1. If ranks omit CSF capacities on a CSF shadow export, post-prepare audit fails closed.
            missing_csf = FakePrepared({"ranks": [{"ep_shadow_experts": 14}]})
            with self.assertRaisesRegex(ValueError, "ep_shadow_csf_w13_record_capacity"):
                recipe._record_prepared_ep_shadow_csf_capacities(plan, missing_csf)
                from hyperflare_recipes.recipes.deepseek41.export_audit import validate_prepared_export_manifest

                validate_prepared_export_manifest(plan, missing_csf)

            # 2. When ranks report valid agreed CSF capacities, registration + export audit passes.
            good_prepared = FakePrepared(
                {
                    "ranks": [
                        {
                            "ep_shadow_experts": 14,
                            "ep_shadow_layer_experts": list(budgets_k4),
                            "ep_shadow_csf_w13_record_capacity": w13,
                            "ep_shadow_csf_w2_record_capacity": w2,
                            "ep_shadow_csf_quantization": "mxfp4",
                        }
                    ]
                }
            )
            recipe._record_prepared_ep_shadow_csf_capacities(plan, good_prepared)
            from hyperflare_recipes.recipes.deepseek41.export_audit import validate_prepared_export_manifest

            validate_prepared_export_manifest(plan, good_prepared)

            # 3. Full recipe.prepare() hook closes prepared resources when post-prepare validation fails.
            fake_rank_group = types.ModuleType("ignition.preparation.rank_group")
            fake_rank_group.prepare_group = lambda *a, **kw: missing_csf
            fake_bootstrap = types.ModuleType("hyperflare_recipes.recipes.deepseek41.bootstrap")
            fake_bootstrap.PreparationConfig = lambda **kw: SimpleNamespace(**kw)
            fake_bootstrap.prepare_rank = lambda *a, **kw: missing_csf
            saved_mods = {
                k: sys.modules.get(k)
                for k in (
                    "ignition.preparation.rank_group",
                    "hyperflare_recipes.recipes.deepseek41.bootstrap",
                )
            }
            sys.modules["ignition.preparation.rank_group"] = fake_rank_group
            sys.modules["hyperflare_recipes.recipes.deepseek41.bootstrap"] = fake_bootstrap
            try:
                recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES.clear()
                plan_bad = SimpleNamespace(
                    parameters=params,
                    checkpoint=ckpt,
                    world_size=1,
                    minimum_pages=0,
                    speculation=None,
                    hub_cache=None,
                    parameter_context=ctx,
                )
                with self.assertRaisesRegex(ValueError, "ep_shadow_csf_w13_record_capacity"):
                    recipe.prepare(
                        "/nonexistent/native/snapshot",
                        plan_bad,
                        compile_forwards=False,
                        kernel_cache=None,
                        progress=None,
                    )
                self.assertEqual(closed, [True], "prepare() must close prepared model when pre-pack audit fails")
            finally:
                for k, prev in saved_mods.items():
                    if prev is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = prev

            # 4. Non-default dp_ep_verify_tbo_min_tokens=128 is required when active; dropping it fails.
            params_nondef = recipe.DeepSeek41Parameters(
                dp_ep=True,
                dp_ep_verify_tbo=True,
                dp_ep_verify_tbo_min_tokens=128,
            )
            plan_nondef = SimpleNamespace(
                parameters=params_nondef,
                checkpoint=ckpt,
                world_size=4,
                parameter_context=ctx,
            )
            validate_prepared_export_manifest(plan_nondef, FakePrepared({"ranks": [{}]}))

            # Simulate a stale/buggy manifest_parameters dropping dp_ep_verify_tbo_min_tokens.
            class DroppedFlagParams:
                def __getattr__(self, name):
                    return getattr(params_nondef, name)

                def manifest_parameters(self, context):
                    return [
                        entry
                        for entry in params_nondef.manifest_parameters(context)
                        if entry[0] != "dp_ep_verify_tbo_min_tokens"
                    ]

            plan_dropped = SimpleNamespace(
                parameters=DroppedFlagParams(),
                checkpoint=ckpt,
                world_size=4,
                parameter_context=ctx,
            )
            with self.assertRaisesRegex(ValueError, "missing required manifest parameter dp_ep_verify_tbo_min_tokens"):
                validate_prepared_export_manifest(plan_dropped, FakePrepared({"ranks": [{}]}))

            # 5. Ember admission violations (duplicate/null params, >16 elastic, missing selection, bias+digest without layers) fail closed.
            class BadEmberParams:
                dp_ep = True
                ep_shadow_experts = 20
                ep_shadow_profile = None
                ep_shadow_layer_experts = None
                ep_dispatch_codec = "mxfp8"
                ep_combine_codec = "bf16"
                ep_expert_layout = "compact_w4a8"
                expert_scale_compression = SimpleNamespace(encoding=None)

                def manifest_parameters(self, context):
                    return [
                        ("dp_ep", Scope.DEPLOYMENT, True),
                        ("ep_dispatch_codec", Scope.COMBINE, "mxfp8"),
                        ("ep_combine_codec", Scope.COMBINE, "bf16"),
                        ("ep_expert_layout", Scope.TARGET_WEIGHT, "compact_w4a8"),
                        ("ep_shadow_experts", Scope.TARGET_WEIGHT, 20),
                        ("ep_shadow_selection", Scope.TARGET_WEIGHT, "router_correction_bias"),
                        ("ep_shadow_profile_sha256", Scope.TARGET_WEIGHT, "a" * 64),
                        ("ep_shadow_layer_experts", Scope.TARGET_WEIGHT, [1] * 40),
                    ]

            plan_ember_bad = SimpleNamespace(
                parameters=BadEmberParams(),
                checkpoint=ckpt,
                world_size=4,
                parameter_context=ctx,
            )
            with self.assertRaisesRegex(ValueError, "Ember admission rejects ep_shadow_experts"):
                validate_prepared_export_manifest(plan_ember_bad, FakePrepared({"ranks": [{}]}))

            class DuplicateNullParams:
                dp_ep = False
                ep_shadow_experts = 0

                def manifest_parameters(self, context):
                    return [
                        ("prefill_dma_codec", Scope.COMBINE, None),
                        ("prefill_w4a4_mx", Scope.COMBINE, True),
                        ("prefill_w4a4_mx", Scope.COMBINE, True),
                    ]

            plan_dup = SimpleNamespace(
                parameters=DuplicateNullParams(),
                checkpoint=ckpt,
                world_size=1,
                parameter_context=ctx,
            )
            with self.assertRaisesRegex(ValueError, "must not be null.*duplicate manifest parameter"):
                validate_prepared_export_manifest(plan_dup, FakePrepared({"ranks": [{}]}))

            # 6. Full recipe.prepare() catches checkpoint-vs-prepared CSF drift and closes prepared.
            with tempfile.TemporaryDirectory() as tmp_ckpt:
                ckpt_dir = Path(tmp_ckpt)
                _write_mini_csf_safetensors(
                    ckpt_dir,
                    num_layers=40,
                    num_experts=384,
                    w13_exc_per_layer=[35] * 40,
                    w2_exc_per_layer=[17] * 40,
                    suffix=".mxfp4_csf_exceptions",
                )
                closed_drift = []

                class DriftPrepared:
                    def __init__(self):
                        # Stale capacity 64 instead of checkpoint-aligned 48 on active layers!
                        self.memory_report = {
                            "ranks": [
                                {
                                    "ep_shadow_experts": 14,
                                    "ep_shadow_layer_experts": list(budgets_k4),
                                    "ep_shadow_csf_w13_record_capacity": [64 if b > 0 else 0 for b in budgets_k4],
                                    "ep_shadow_csf_w2_record_capacity": [32 if b > 0 else 0 for b in budgets_k4],
                                    "ep_shadow_csf_quantization": "mxfp4",
                                }
                            ]
                        }

                    def close(self):
                        closed_drift.append(True)

                drift_prepared = DriftPrepared()
                fake_rank_group2 = types.ModuleType("ignition.preparation.rank_group")
                fake_rank_group2.prepare_group = lambda *a, **kw: drift_prepared
                fake_bootstrap2 = types.ModuleType("hyperflare_recipes.recipes.deepseek41.bootstrap")
                fake_bootstrap2.PreparationConfig = lambda **kw: SimpleNamespace(**kw)
                fake_bootstrap2.prepare_rank = lambda *a, **kw: drift_prepared
                saved_mods2 = {
                    k: sys.modules.get(k)
                    for k in (
                        "ignition.preparation.rank_group",
                        "hyperflare_recipes.recipes.deepseek41.bootstrap",
                    )
                }
                sys.modules["ignition.preparation.rank_group"] = fake_rank_group2
                sys.modules["hyperflare_recipes.recipes.deepseek41.bootstrap"] = fake_bootstrap2
                try:
                    recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES.clear()
                    drift_ckpt = Checkpoint(
                        alias="deepseek-v4.1-flash",
                        repository="deepseek-ai/DeepSeek-V4.1-Flash-1214",
                        revision="rev-drift-test",
                        architecture="DeepseekV41ForCausalLM",
                    )
                    drift_ctx = ParameterContext(checkpoint=drift_ckpt, world_size=4)
                    plan_drift = SimpleNamespace(
                        parameters=params,
                        checkpoint=drift_ckpt,
                        world_size=1,
                        minimum_pages=0,
                        speculation=None,
                        hub_cache=None,
                        parameter_context=drift_ctx,
                    )
                    with self.assertRaisesRegex(ValueError, "disagrees with checkpoint safetensors headers"):
                        recipe.prepare(
                            ckpt_dir,
                            plan_drift,
                            compile_forwards=False,
                            kernel_cache=None,
                            progress=None,
                        )
                    self.assertEqual(
                        closed_drift,
                        [True],
                        "prepare() must close prepared model on checkpoint CSF header drift",
                    )
                    # Runtime CSF cache must NOT retain drifted 64/32 capacities after failed export audit.
                    drift_key = (drift_ckpt.repository, drift_ckpt.revision, tuple(budgets_k4))
                    cached_after = recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES.get(drift_key)
                    if cached_after is not None:
                        self.assertNotEqual(
                            cached_after[0][0],
                            64,
                            "failed export audit must roll back drifted runtime CSF capacities",
                        )
                finally:
                    for k, prev in saved_mods2.items():
                        if prev is None:
                            sys.modules.pop(k, None)
                        else:
                            sys.modules[k] = prev
        finally:
            if recipe is not None:
                recipe._EP_SHADOW_CSF_RUNTIME_CAPACITIES.clear()
            for key in list(sys.modules):
                if (
                    key == "ignition"
                    or key.startswith("ignition.")
                    or key == "hyperflare_recipes"
                    or key.startswith("hyperflare_recipes.")
                ):
                    sys.modules.pop(key, None)
            sys.modules.update(saved_sys_modules)

    def test_cp_admission_limits_and_paired_tbo_cp_terminal_keys(self) -> None:
        ea = self.mods.export_audit
        Scope = SimpleNamespace(DEPLOYMENT="deployment", COMBINE="combine", TARGET_WEIGHT="target_weight")

        # 1. DP8 + dp_ep_cp_prefill fails closed (Ember parallelism.rs:554 only supports world_size 2 or 4).
        params_dp8_cp = SimpleNamespace(
            dp_ep=True,
            ep_dispatch_codec="mxfp8",
            ep_combine_codec="mxfp8",
            ep_expert_layout="interleaved",
            dp_ep_cp_prefill=True,
            manifest_parameters=lambda ctx: [
                ("dp_ep", Scope.DEPLOYMENT, True),
                ("ep_dispatch_codec", Scope.COMBINE, "mxfp8"),
                ("ep_combine_codec", Scope.COMBINE, "mxfp8"),
                ("ep_expert_layout", Scope.TARGET_WEIGHT, "interleaved"),
                ("dp_ep_cp_prefill", Scope.DEPLOYMENT, True),
                ("dp_ep_cp_zigzag", Scope.DEPLOYMENT, True),
                ("dp_ep_cp_group_sizes", Scope.DEPLOYMENT, [2, 4]),
                ("ep_cp_prefill_max_tokens", Scope.DEPLOYMENT, 16384),
            ],
        )
        plan_dp8 = SimpleNamespace(parameters=params_dp8_cp, checkpoint=None, world_size=8, parameter_context=None)
        issues_dp8 = ea.audit_prepared_export_manifest(plan_dp8, SimpleNamespace(memory_report={}))
        self.assertTrue(
            any("rejects dp_ep_cp_prefill for world_size=8" in msg for msg in issues_dp8),
            issues_dp8,
        )

        # 2. Narrow-3 + cp_sharded_kv_decode emitting [1, 2, 4] fails closed (Ember parallelism.rs:710).
        params_narrow3 = SimpleNamespace(
            dp_ep=True,
            ep_dispatch_codec="mxfp8",
            ep_combine_codec="mxfp8",
            ep_expert_layout="interleaved",
            dp_ep_narrow_max_fleet_concurrency=3,
            dp_ep_cp_sharded_kv_decode=True,
            effective_cp_sharded_kv_decode_capacities=lambda world_size=None: (1, 2, 4),
            manifest_parameters=lambda ctx: [
                ("dp_ep", Scope.DEPLOYMENT, True),
                ("ep_dispatch_codec", Scope.COMBINE, "mxfp8"),
                ("ep_combine_codec", Scope.COMBINE, "mxfp8"),
                ("ep_expert_layout", Scope.TARGET_WEIGHT, "interleaved"),
                ("dp_ep_narrow_max_fleet_concurrency", Scope.DEPLOYMENT, 3),
                ("dp_ep_cp_sharded_kv_decode", Scope.DEPLOYMENT, True),
                ("dp_ep_cp_sharded_kv_group_size", Scope.DEPLOYMENT, 4),
                ("dp_ep_cp_sharded_kv_capacities", Scope.DEPLOYMENT, [1, 2, 4]),
            ],
        )
        plan_narrow3 = SimpleNamespace(parameters=params_narrow3, checkpoint=None, world_size=4, parameter_context=None)
        issues_narrow3 = ea.audit_prepared_export_manifest(plan_narrow3, SimpleNamespace(memory_report={}))
        self.assertTrue(
            any("dp_ep_cp_sharded_kv_capacities max (4) > dp_ep_narrow_max_fleet_concurrency (3)" in msg for msg in issues_narrow3),
            issues_narrow3,
        )

        # 3. Paired TBO hetero recv + prefill_tbo_min_tokens=1024 and CP terminal prefill completeness.
        params_paired = SimpleNamespace(
            dp_ep=True,
            ep_dispatch_codec="mxfp8",
            ep_combine_codec="mxfp8",
            ep_expert_layout="interleaved",
            dp_ep_prefill_tbo=True,
            effective_ep_tbo_hetero_recv_tokens=lambda ws: 2048,
            dp_ep_cp_prefill=True,
            effective_cp_prefill_capacities=lambda world_size=None: {4: (4096, 16384)},
            effective_cp_terminal_prefill_capacities=lambda world_size=None: {4: (4096,)},
            manifest_parameters=lambda ctx: [
                ("dp_ep", Scope.DEPLOYMENT, True),
                ("ep_dispatch_codec", Scope.COMBINE, "mxfp8"),
                ("ep_combine_codec", Scope.COMBINE, "mxfp8"),
                ("ep_expert_layout", Scope.TARGET_WEIGHT, "interleaved"),
                ("dp_ep_prefill_tbo", Scope.DEPLOYMENT, True),
                ("dp_ep_cp_prefill", Scope.DEPLOYMENT, True),
                ("dp_ep_cp_zigzag", Scope.DEPLOYMENT, True),
                ("dp_ep_cp_group_sizes", Scope.DEPLOYMENT, [4]),
                ("ep_cp_prefill_max_tokens", Scope.DEPLOYMENT, 16384),
            ],
        )
        plan_paired = SimpleNamespace(parameters=params_paired, checkpoint=None, world_size=4, parameter_context=None)
        issues_paired = ea.audit_prepared_export_manifest(plan_paired, SimpleNamespace(memory_report={}))
        for missing_key in (
            "ep_tbo_hetero_recv_tokens",
            "ep_prefill_tbo_min_tokens",
            "dp_ep_cp_terminal_prefill",
            "ep_cp_terminal_prefill_max_tokens",
        ):
            self.assertTrue(
                any(missing_key in msg for msg in issues_paired),
                f"expected missing {missing_key} in {issues_paired}",
            )

    def test_ember_cp_admission_mirror_bounds_ordering_and_cross_checks(self) -> None:
        ea = self.mods.export_audit
        Scope = SimpleNamespace(DEPLOYMENT="deployment", COMBINE="combine", TARGET_WEIGHT="target_weight")
        self.assertEqual(ea.MAX_EP_CP_PREFILL_TOKENS, 16384)
        self.assertEqual(ea.MAX_CP_SHARDED_KV_DECODE_BATCH, 64)

        def admission_issues(manifest: dict[str, object], *, world_size: int = 4) -> list[str]:
            issues: list[str] = []
            ea._check_ember_cp_admission_rules(manifest, world_size=world_size, issues=issues)
            return issues

        valid_cp = {
            "dp_ep_cp_prefill": True,
            "dp_ep_cp_group_sizes": [2, 4],
            "ep_cp_prefill_max_tokens": 16384,
        }
        valid_sharded = {
            "dp_ep_cp_sharded_kv_decode": True,
            "dp_ep_narrow_max_fleet_concurrency": 32,
            "dp_ep_cp_sharded_kv_group_size": 4,
            "dp_ep_cp_sharded_kv_capacities": [1, 2, 4],
        }
        self.assertEqual(admission_issues(valid_cp), [])
        self.assertEqual(admission_issues(valid_sharded), [])
        self.assertEqual(admission_issues(valid_cp | valid_sharded), [])
        self.assertEqual(
            admission_issues({
                "dp_ep_cp_sharded_kv_decode": True,
                "dp_ep_narrow_max_fleet_concurrency": 8,
                "dp_ep_cp_sharded_kv_group_size": 4,
                "dp_ep_cp_sharded_kv_capacities": [5],
            }),
            [],
        )

        too_large = admission_issues(dict(valid_cp, ep_cp_prefill_max_tokens=32768))
        self.assertTrue(any("1..=16384" in msg for msg in too_large), too_large)
        for groups in ([4, 2], [2, 2]):
            ordered = admission_issues(dict(valid_cp, dp_ep_cp_group_sizes=groups))
            self.assertTrue(
                any("strictly ascending without duplicates" in msg for msg in ordered),
                ordered,
            )
        for caps in ([1, 2, 2], [4, 1]):
            canonical = admission_issues(dict(valid_sharded, dp_ep_cp_sharded_kv_capacities=caps))
            self.assertTrue(
                any("sorted without duplicates" in msg for msg in canonical),
                canonical,
            )
        over_cap = admission_issues(dict(valid_sharded, dp_ep_cp_sharded_kv_capacities=[65]))
        self.assertTrue(any("exceeds 64" in msg for msg in over_cap), over_cap)
        no_lanes = admission_issues(
            {k: v for k, v in valid_sharded.items() if k != "dp_ep_narrow_max_fleet_concurrency"}
        )
        self.assertTrue(
            any("requires positive dp_ep_narrow_max_fleet_concurrency" in msg for msg in no_lanes),
            no_lanes,
        )
        too_many_lanes = admission_issues(dict(valid_sharded, dp_ep_narrow_max_fleet_concurrency=65))
        self.assertTrue(any("0..=64" in msg for msg in too_many_lanes), too_many_lanes)
        missing = admission_issues({
            "dp_ep_cp_sharded_kv_decode": True,
            "dp_ep_narrow_max_fleet_concurrency": 32,
        })
        self.assertTrue(any("requires dp_ep_cp_sharded_kv_group_size" in msg for msg in missing), missing)
        self.assertTrue(any("requires dp_ep_cp_sharded_kv_capacities" in msg for msg in missing), missing)
        undeclared_group = admission_issues(
            dict(valid_cp, dp_ep_cp_group_sizes=[2]) | valid_sharded
        )
        self.assertTrue(
            any("is not declared in dp_ep_cp_group_sizes" in msg for msg in undeclared_group),
            undeclared_group,
        )

        params = SimpleNamespace(
            dp_ep=True,
            ep_dispatch_codec="mxfp8",
            ep_combine_codec="mxfp8",
            ep_expert_layout="interleaved",
            dp_ep_cp_prefill=True,
            manifest_parameters=lambda ctx: [
                ("dp_ep", Scope.DEPLOYMENT, True),
                ("ep_dispatch_codec", Scope.COMBINE, "mxfp8"),
                ("ep_combine_codec", Scope.COMBINE, "mxfp8"),
                ("ep_expert_layout", Scope.TARGET_WEIGHT, "interleaved"),
                ("dp_ep_cp_prefill", Scope.DEPLOYMENT, True),
                ("dp_ep_cp_zigzag", Scope.DEPLOYMENT, True),
                ("dp_ep_cp_group_sizes", Scope.DEPLOYMENT, [2, 4]),
                ("ep_cp_prefill_max_tokens", Scope.DEPLOYMENT, 32768),
            ],
        )
        plan = SimpleNamespace(parameters=params, checkpoint=None, world_size=4, parameter_context=None)
        issues = ea.audit_prepared_export_manifest(plan, SimpleNamespace(memory_report={}))
        self.assertTrue(
            any("ep_cp_prefill_max_tokens (32768) must be an integer in 1..=16384" in msg for msg in issues),
            issues,
        )

    def test_checkpoint_csf_strict_header_hardening_layouts_and_length_mismatch(self) -> None:
        ea = self.mods.export_audit
        mini_text = {"num_hidden_layers": 2, "n_routed_experts": 2}

        # 1. Indexed layout with missing shard file fails closed instead of silently skipping.
        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp)
            (idx_dir / "model.safetensors.index.json").write_text(
                json.dumps({
                    "weight_map": {
                        "layers.0.ffn.experts.0.w3.scale.mxfp4_csf_exceptions": "missing-00001.safetensors",
                    }
                }),
                encoding="utf-8",
            )
            res = ea.audit_checkpoint_csf_consistency(
                idx_dir,
                w13_caps=(16, 16),
                w2_caps=(16, 16),
                quantization="mxfp4",
                num_shadow_experts=2,
                text=mini_text,
            )
            self.assertTrue(res.checked)
            self.assertFalse(res.ok)
            self.assertTrue(any("missing referenced safetensors shard" in i for i in res.issues), res.issues)

        # 2. Byte length not divisible by record width (4 for mxfp4) fails closed.
        with tempfile.TemporaryDirectory() as tmp:
            bad_width_dir = Path(tmp)
            header_bytes = json.dumps({
                "layers.0.ffn.experts.0.w3.scale.mxfp4_csf_exceptions": {
                    "dtype": "U8",
                    "shape": [15],
                    "data_offsets": [0, 15],
                }
            }).encode("utf-8")
            (bad_width_dir / "model.safetensors").write_bytes(
                struct.pack("<Q", len(header_bytes)) + header_bytes
            )
            res = ea.audit_checkpoint_csf_consistency(
                bad_width_dir,
                w13_caps=(16, 16),
                w2_caps=(16, 16),
                quantization=None,
                num_shadow_experts=2,
                text=mini_text,
            )
            self.assertTrue(res.checked)
            self.assertFalse(res.ok)
            self.assertTrue(any("not divisible by mxfp4 record width (4)" in i for i in res.issues), res.issues)

        # 3. Container layout (`manifest.json` + `tensors/*.safetensors`) + length-only mismatch messaging.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tensors_dir = root / "tensors"
            tensors_dir.mkdir()
            _write_mini_csf_safetensors(
                tensors_dir,
                num_layers=2,
                num_experts=2,
                w13_exc_per_layer=[20, 10],
                w2_exc_per_layer=[12, 8],
                suffix=".csf32_exceptions",
            )
            (root / "manifest.json").write_text(
                json.dumps({"shards": [{"file": "model.safetensors"}]}),
                encoding="utf-8",
            )
            res_ok = ea.audit_checkpoint_csf_consistency(
                root,
                w13_caps=(32, 16),
                w2_caps=(16, 16),
                quantization=None,
                num_shadow_experts=2,
                text=mini_text,
            )
            self.assertTrue(res_ok.checked)
            self.assertTrue(res_ok.ok, res_ok.issues)
            self.assertEqual(res_ok.quantization, "nvfp4")

            res_len = ea.audit_checkpoint_csf_consistency(
                root,
                w13_caps=(32,),
                w2_caps=(16, 16),
                quantization="nvfp4",
                num_shadow_experts=2,
                text=mini_text,
            )
            self.assertFalse(res_len.ok)
            self.assertTrue(any("length (1) disagrees with checkpoint layer count (2)" in i for i in res_len.issues), res_len.issues)

    def test_shared_strict_reader_rejects_malformed_json_shards_and_duplicates_in_export_audit(self) -> None:
        ea = self.mods.export_audit
        acct = self.mods.accounting
        mini_text = {"num_hidden_layers": 2, "n_routed_experts": 4}

        def _valid_entries() -> dict[str, dict[str, object]]:
            entries: dict[str, dict[str, object]] = {}
            offset = 0
            for layer, (w3_c, w1_c, w2_c) in enumerate(((12, 20, 9), (40, 33, 18))):
                for expert in range(4):
                    for proj, count in (("w3", w3_c), ("w1", w1_c), ("w2", w2_c)):
                        key = f"layers.{layer}.ffn.experts.{expert}.{proj}.scale.mxfp4_csf_exceptions"
                        nbytes = 4 * count
                        entries[key] = {
                            "dtype": "U32",
                            "shape": [count],
                            "data_offsets": [offset, offset + nbytes],
                        }
                        offset += nbytes
            return entries

        def _write_raw_safetensors(path: Path, raw_json: bytes) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            padded = raw_json + b" " * (-len(raw_json) % 8)
            path.write_bytes(struct.pack("<Q", len(padded)) + padded)

        entries = _valid_entries()
        valid_bytes = json.dumps(entries, separators=(",", ":")).encode("utf-8")

        # 1. Container with empty, non-list, or absent `shards` fails closed (never globs unlisted shards).
        with tempfile.TemporaryDirectory() as tmp:
            container = Path(tmp) / "container"
            (container / "metadata").mkdir(parents=True)
            _write_raw_safetensors(container / "tensors" / "shard-0.safetensors", valid_bytes)
            for bad_manifest in (
                {"shards": []},
                {"shards": "shard-0.safetensors"},
                {"schema": "lil-mxfp4-csf-checkpoint/1"},
                {"shards": [{"file": "shard-0.safetensors"}, {"file": "shard-0.safetensors"}]},
            ):
                (container / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
                self.assertIsNone(acct.inspect_checkpoint_csf_shadow_metadata(container / "metadata", text=mini_text))
                res = ea.audit_checkpoint_csf_consistency(
                    container / "metadata",
                    w13_caps=(32, 0),
                    w2_caps=(16, 0),
                    quantization="mxfp4",
                    num_shadow_experts=1,
                    layer_shadow_experts=(1, 0),
                    text=mini_text,
                )
                self.assertTrue(res.checked, bad_manifest)
                self.assertFalse(res.ok, bad_manifest)

            # Duplicate JSON key in container manifest.json fails closed.
            (container / "manifest.json").write_text(
                '{"shards":[{"file":"shard-0.safetensors"}],"shards":[{"file":"shard-0.safetensors"}]}',
                encoding="utf-8",
            )
            res_dup_man = ea.audit_checkpoint_csf_consistency(
                container / "metadata",
                w13_caps=(32, 0),
                w2_caps=(16, 0),
                quantization="mxfp4",
                num_shadow_experts=1,
                layer_shadow_experts=(1, 0),
                text=mini_text,
            )
            self.assertTrue(res_dup_man.checked)
            self.assertFalse(res_dup_man.ok)
            self.assertTrue(any("duplicate JSON key" in i for i in res_dup_man.issues), res_dup_man.issues)

        # 2. Duplicate CSF tensor across two distinct shards fails closed instead of overwriting.
        with tempfile.TemporaryDirectory() as tmp:
            container = Path(tmp) / "dup_tensor_container"
            (container / "metadata").mkdir(parents=True)
            _write_raw_safetensors(container / "tensors" / "shard-0.safetensors", valid_bytes)
            dup_key = next(k for k in entries if k.startswith("layers.0."))
            override = {dup_key: {"dtype": "U32", "shape": [400], "data_offsets": [0, 1600]}}
            _write_raw_safetensors(
                container / "tensors" / "shard-1.safetensors",
                json.dumps(override, separators=(",", ":")).encode("utf-8"),
            )
            (container / "manifest.json").write_text(
                json.dumps({"shards": [{"file": "shard-0.safetensors"}, {"file": "shard-1.safetensors"}]}),
                encoding="utf-8",
            )
            self.assertIsNone(acct.inspect_checkpoint_csf_shadow_metadata(container / "metadata", text=mini_text))
            res_dup_t = ea.audit_checkpoint_csf_consistency(
                container / "metadata",
                w13_caps=(400, 0),
                w2_caps=(16, 0),
                quantization="mxfp4",
                num_shadow_experts=1,
                layer_shadow_experts=(1, 0),
                text=mini_text,
            )
            self.assertTrue(res_dup_t.checked)
            self.assertFalse(res_dup_t.ok)
            self.assertTrue(any("duplicate checkpoint CSF tensor" in i for i in res_dup_t.issues), res_dup_t.issues)

        # 3. Duplicate header key, non-finite NaN, negative data_offsets, and duplicate index key fail closed.
        with tempfile.TemporaryDirectory() as tmp:
            flat = Path(tmp)
            dup_key = next(k for k in entries if k.startswith("layers.0."))
            pairs = [f"{json.dumps(k)}:{json.dumps(v, separators=(',', ':'))}" for k, v in entries.items()]
            dup_raw = ("{" + ",".join(pairs) + f",{json.dumps(dup_key)}:{{\"dtype\":\"U32\",\"shape\":[400],\"data_offsets\":[0,1600]}}}}" ).encode("utf-8")
            _write_raw_safetensors(flat / "model.safetensors", dup_raw)
            res_dup_h = ea.audit_checkpoint_csf_consistency(
                flat, w13_caps=(400, 0), w2_caps=(16, 0), quantization="mxfp4",
                num_shadow_experts=1, layer_shadow_experts=(1, 0), text=mini_text,
            )
            self.assertTrue(res_dup_h.checked)
            self.assertFalse(res_dup_h.ok)
            self.assertTrue(any("duplicate JSON key" in i for i in res_dup_h.issues), res_dup_h.issues)

            nan_raw = ("{" + ",".join(pairs) + ',"unrelated":{"shape":[NaN],"data_offsets":[0,0]}}').encode("utf-8")
            _write_raw_safetensors(flat / "model.safetensors", nan_raw)
            res_nan = ea.audit_checkpoint_csf_consistency(
                flat, w13_caps=(32, 0), w2_caps=(16, 0), quantization="mxfp4",
                num_shadow_experts=1, layer_shadow_experts=(1, 0), text=mini_text,
            )
            self.assertTrue(res_nan.checked)
            self.assertFalse(res_nan.ok)
            self.assertTrue(any("non-finite" in i for i in res_nan.issues), res_nan.issues)

            neg = dict(entries)
            neg[dup_key] = {"dtype": "U32", "shape": [12], "data_offsets": [-4, 0]}
            _write_raw_safetensors(flat / "model.safetensors", json.dumps(neg, separators=(",", ":")).encode("utf-8"))
            res_neg = ea.audit_checkpoint_csf_consistency(
                flat, w13_caps=(32, 0), w2_caps=(16, 0), quantization="mxfp4",
                num_shadow_experts=1, layer_shadow_experts=(1, 0), text=mini_text,
            )
            self.assertTrue(res_neg.checked)
            self.assertFalse(res_neg.ok)
            self.assertTrue(any("invalid data_offsets" in i for i in res_neg.issues), res_neg.issues)

            # Duplicate weight_map key in model.safetensors.index.json fails closed.
            _write_raw_safetensors(flat / "part-0.safetensors", valid_bytes)
            wm = json.dumps({k: "part-0.safetensors" for k in entries}, separators=(",", ":"))
            (flat / "model.safetensors.index.json").write_text(
                f'{{"weight_map":{wm},"weight_map":{wm}}}', encoding="utf-8"
            )
            res_idx = ea.audit_checkpoint_csf_consistency(
                flat, w13_caps=(32, 0), w2_caps=(16, 0), quantization="mxfp4",
                num_shadow_experts=1, layer_shadow_experts=(1, 0), text=mini_text,
            )
            self.assertTrue(res_idx.checked)
            self.assertFalse(res_idx.ok)
            self.assertTrue(any("duplicate JSON key" in i for i in res_idx.issues), res_idx.issues)

        # 4. Declared CSF container missing CSF tensors fails closed; genuinely native container skips cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native_header = json.dumps(
                {"layers.0.ffn.experts.0.w3.scale": {"dtype": "U8", "shape": [16], "data_offsets": [0, 16]}}
            ).encode("utf-8")

            csf_empty = root / "declared_csf_empty"
            (csf_empty / "metadata").mkdir(parents=True)
            _write_raw_safetensors(csf_empty / "tensors" / "shard-0.safetensors", native_header)
            (csf_empty / "manifest.json").write_text(
                json.dumps({"schema": "lil-mxfp4-csf-checkpoint/1", "shards": [{"file": "shard-0.safetensors"}]}),
                encoding="utf-8",
            )
            res_csf_empty = ea.audit_checkpoint_csf_consistency(
                csf_empty / "metadata", w13_caps=(32, 0), w2_caps=(16, 0), quantization="mxfp4",
                num_shadow_experts=1, layer_shadow_experts=(1, 0), text=mini_text,
            )
            self.assertTrue(res_csf_empty.checked)
            self.assertFalse(res_csf_empty.ok)

            native_container = root / "native_container"
            (native_container / "metadata").mkdir(parents=True)
            _write_raw_safetensors(native_container / "tensors" / "shard-0.safetensors", native_header)
            (native_container / "manifest.json").write_text(
                json.dumps({"schema": "native-checkpoint/1", "shards": [{"file": "shard-0.safetensors"}]}),
                encoding="utf-8",
            )
            res_native = ea.audit_checkpoint_csf_consistency(
                native_container / "metadata", w13_caps=(32, 0), w2_caps=(16, 0), quantization="mxfp4",
                num_shadow_experts=1, layer_shadow_experts=(1, 0), text=mini_text,
            )
            self.assertFalse(res_native.checked)
            self.assertTrue(res_native.ok)

    def test_active_manifest_completeness_and_stale_contradictory_key_rejection(self) -> None:
        ea = self.mods.export_audit
        Scope = SimpleNamespace(DEPLOYMENT="deployment", COMBINE="combine", TARGET_WEIGHT="target_weight")

        # 1. Missing active non-DP-EP, offload, draft-quant, expert_scale_compression, and streaming_bar1 keys fail closed.
        params_active = SimpleNamespace(
            dp_ep=True,
            ep_dispatch_codec="mxfp8",
            ep_combine_codec="bf16",
            ep_expert_layout="interleaved",
            effective_ep_max_local_tokens=lambda ws: 1024,
            effective_ep_streaming_bar1=lambda: True,
            expert_scale_compression=SimpleNamespace(encoding="csf"),
            packed_prefill=True,
            row_shard_prefill=True,
            row_shard_attention=True,
            mla_compute_mode="auto",
            native_dense_activations=SimpleNamespace(enabled=True),
            stream_overlap=SimpleNamespace(enabled=False),
            steering_sidecar="/tmp/steer.safetensors",
            tiered_moe_offload=SimpleNamespace(
                enabled=True, predictor_mode="learned", predictor_weights="/tmp/pred.safetensors"
            ),
            speculation=SimpleNamespace(method="dspark", draft_tokens=4),
            vocabulary_parallel_sampling=True,
            draft_quantization=SimpleNamespace(
                draft_head_quantization="nvfp4",
                draft_body_quantization="mxfp8",
                markov_head_quantization="fp8",
            ),
            manifest_parameters=lambda ctx: [
                ("dp_ep", Scope.DEPLOYMENT, True),
                ("ep_dispatch_codec", Scope.COMBINE, "mxfp8"),
                ("ep_combine_codec", Scope.COMBINE, "bf16"),
                ("ep_expert_layout", Scope.TARGET_WEIGHT, "interleaved"),
                ("ep_max_local_tokens", Scope.DEPLOYMENT, 1024),
            ],
        )
        issues_missing = ea.audit_prepared_export_manifest(
            SimpleNamespace(parameters=params_active, checkpoint=None, world_size=4, parameter_context=None),
            SimpleNamespace(memory_report={}),
        )
        for expected_missing in (
            "expert_scale_compression",
            "packed_prefill",
            "row_shard_prefill",
            "row_shard_attention",
            "mla_compute_mode",
            "native_dense_activations",
            "stream_overlap",
            "steering_sidecar",
            "tiered_moe_offload",
            "offload_predictor",
            "offload_predictor_weights",
            "speculation.vocabulary_parallel_sampling",
            "speculation.draft_head_quantization",
            "speculation.draft_body_quantization",
            "speculation.markov_head_quantization",
            "ep_streaming_bar1",
        ):
            self.assertTrue(
                any(expected_missing in msg for msg in issues_missing),
                f"expected missing {expected_missing} in {issues_missing}",
            )

        # 2. Contradictory stale manifest values on default-off parameters fail closed.
        params_defaults = SimpleNamespace(
            dp_ep=True,
            ep_dispatch_codec="mxfp8",
            ep_combine_codec="bf16",
            ep_expert_layout="interleaved",
            dp_ep_verify_tbo=True,
            dp_ep_verify_tbo_min_tokens=627,
            dp_ep_tbo_reserve_sms=8,
            prefill_dma_codec="bf16",
            speculative_schedule="fused",
            packed_prefill=False,
            prefill_w4a4_mx=False,
            expert_scale_compression=SimpleNamespace(encoding="csf"),
            manifest_parameters=lambda ctx: [
                ("dp_ep", Scope.DEPLOYMENT, True),
                ("ep_dispatch_codec", Scope.COMBINE, "mxfp8"),
                ("ep_combine_codec", Scope.COMBINE, "bf16"),
                ("ep_expert_layout", Scope.TARGET_WEIGHT, "interleaved"),
                ("dp_ep_verify_tbo", Scope.DEPLOYMENT, True),
                ("dp_ep_verify_tbo_min_tokens", Scope.DEPLOYMENT, 512),
                ("dp_ep_tbo_reserve_sms", Scope.DEPLOYMENT, 4),
                ("prefill_dma_codec", Scope.COMBINE, "mxfp8"),
                ("speculative_schedule", Scope.COMBINE, "split"),
                ("packed_prefill", Scope.COMBINE, True),
                ("prefill_w4a4_mx", Scope.COMBINE, True),
                ("expert_scale_compression", Scope.TARGET_WEIGHT, "native"),
            ],
        )
        issues_stale = ea.audit_prepared_export_manifest(
            SimpleNamespace(parameters=params_defaults, checkpoint=None, world_size=4, parameter_context=None),
            SimpleNamespace(memory_report={}),
        )
        for bad_key in (
            "dp_ep_verify_tbo_min_tokens",
            "dp_ep_tbo_reserve_sms",
            "prefill_dma_codec",
            "speculative_schedule",
            "packed_prefill",
            "prefill_w4a4_mx",
            "expert_scale_compression",
        ):
            self.assertTrue(
                any(bad_key in msg for msg in issues_stale),
                f"expected stale/contradictory {bad_key} in {issues_stale}",
            )

        # 3. Uniform shadow plan rejects unexpected ep_shadow_layer_experts in manifest & rank report;
        # CSF shadow plan fails closed when rank report omits CSF capacities even if manifest has them.
        params_uni_csf = SimpleNamespace(
            dp_ep=True,
            ep_dispatch_codec="mxfp8",
            ep_combine_codec="bf16",
            ep_expert_layout="interleaved",
            ep_shadow_experts=4,
            ep_shadow_profile=None,
            ep_shadow_layer_experts=None,
            expert_scale_compression=SimpleNamespace(encoding="csf"),
            manifest_parameters=lambda ctx: [
                ("dp_ep", Scope.DEPLOYMENT, True),
                ("ep_dispatch_codec", Scope.COMBINE, "mxfp8"),
                ("ep_combine_codec", Scope.COMBINE, "bf16"),
                ("ep_expert_layout", Scope.TARGET_WEIGHT, "interleaved"),
                ("expert_scale_compression", Scope.TARGET_WEIGHT, "csf"),
                ("ep_shadow_experts", Scope.TARGET_WEIGHT, 4),
                ("ep_shadow_selection", Scope.TARGET_WEIGHT, "router_correction_bias"),
                ("ep_shadow_csf_w13_record_capacity", Scope.TARGET_WEIGHT, [48] * 40),
                ("ep_shadow_csf_w2_record_capacity", Scope.TARGET_WEIGHT, [32] * 40),
                ("ep_shadow_csf_quantization", Scope.TARGET_WEIGHT, "mxfp4"),
            ],
        )
        issues_rank_omit = ea.audit_prepared_export_manifest(
            SimpleNamespace(parameters=params_uni_csf, checkpoint=None, world_size=4, parameter_context=None),
            SimpleNamespace(memory_report={"ranks": [{"ep_shadow_experts": 4, "ep_shadow_layer_experts": [1] * 40}]}),
        )
        self.assertTrue(
            any("omitted ep_shadow_csf_w13_record_capacity" in msg for msg in issues_rank_omit),
            issues_rank_omit,
        )
        self.assertTrue(
            any("unexpected ep_shadow_layer_experts for uniform shadow export" in msg for msg in issues_rank_omit),
            issues_rank_omit,
        )
        issues_no_report = ea.audit_prepared_export_manifest(
            SimpleNamespace(parameters=params_uni_csf, checkpoint=None, world_size=4, parameter_context=None),
            SimpleNamespace(memory_report=None),
        )
        self.assertTrue(
            any("missing memory_report for CSF shadow export" in msg for msg in issues_no_report),
            issues_no_report,
        )

    def test_manifest_parameter_scopes_fail_closed(self) -> None:
        ea = self.mods.export_audit
        Scope = SimpleNamespace(
            DEPLOYMENT="deployment",
            COMBINE="combine",
            TARGET_WEIGHT="target_weight",
            DRAFT_WEIGHT="draft_weight",
        )
        for raw, expected in (
            ("combine", "combine"),
            ("COMBINE", "combine"),
            ("PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT", "target_weight"),
            ("ParameterScope.DRAFT_WEIGHT", "draft_weight"),
            (1, "deployment"),
            (4, "draft_weight"),
            (SimpleNamespace(value=2), "combine"),
        ):
            self.assertEqual(ea._normalize_manifest_scope(raw), expected)
        for invalid in ("none", "bogus", "", 0, 5, True, False, None):
            self.assertIsNone(ea._normalize_manifest_scope(invalid))

        clean_entries = [
            ("dp_ep", Scope.DEPLOYMENT, True),
            ("ep_dispatch_codec", Scope.COMBINE, "mxfp8"),
            ("ep_combine_codec", Scope.COMBINE, "bf16"),
            ("ep_expert_layout", Scope.TARGET_WEIGHT, "interleaved"),
            ("ep_max_local_tokens", Scope.DEPLOYMENT, 1024),
            ("row_shard_prefill", Scope.DEPLOYMENT, True),
            ("expert_scale_compression", Scope.TARGET_WEIGHT, "csf"),
            ("ep_shadow_experts", Scope.TARGET_WEIGHT, 4),
            ("ep_shadow_selection", Scope.TARGET_WEIGHT, "router_correction_bias"),
            ("ep_shadow_csf_w13_record_capacity", Scope.TARGET_WEIGHT, [48] * 40),
            ("ep_shadow_csf_w2_record_capacity", Scope.TARGET_WEIGHT, [32] * 40),
            ("ep_shadow_csf_quantization", Scope.TARGET_WEIGHT, "mxfp4"),
        ]

        def audit(entries):
            params = SimpleNamespace(
                dp_ep=True,
                ep_dispatch_codec="mxfp8",
                ep_combine_codec="bf16",
                ep_expert_layout="interleaved",
                effective_ep_max_local_tokens=lambda world_size: 1024,
                row_shard_prefill=True,
                ep_shadow_experts=4,
                ep_shadow_profile=None,
                ep_shadow_layer_experts=None,
                expert_scale_compression=SimpleNamespace(encoding="csf"),
                manifest_parameters=lambda ctx: entries,
            )
            report = {
                "ranks": [{
                    "ep_shadow_experts": 4,
                    "ep_shadow_csf_w13_record_capacity": [48] * 40,
                    "ep_shadow_csf_w2_record_capacity": [32] * 40,
                    "ep_shadow_csf_quantization": "mxfp4",
                }]
            }
            return ea.audit_prepared_export_manifest(
                SimpleNamespace(parameters=params, checkpoint=None, world_size=4, parameter_context=None),
                SimpleNamespace(memory_report=report),
            )

        self.assertEqual(audit(clean_entries), ())
        clean_with_extension = [*clean_entries, ("custom_extension", "deployment", "x")]
        self.assertFalse(any("scope" in msg for msg in audit(clean_with_extension)))

        def with_scope(entries, key, scope):
            return [
                (k, scope if k == key else s, v)
                for k, s, v in entries
            ]

        for key, scope, expected in (
            ("ep_dispatch_codec", Scope.DEPLOYMENT, "combine"),
            ("ep_expert_layout", Scope.COMBINE, "target_weight"),
            ("row_shard_prefill", Scope.COMBINE, "deployment"),
            ("expert_scale_compression", Scope.COMBINE, "target_weight"),
            ("ep_shadow_experts", Scope.DEPLOYMENT, "target_weight"),
            ("ep_shadow_csf_w13_record_capacity", Scope.COMBINE, "target_weight"),
        ):
            issues = audit(with_scope(clean_entries, key, scope))
            self.assertTrue(
                any(
                    f"manifest parameter {key} has scope" in msg
                    and f"expected {expected!r}" in msg
                    for msg in issues
                ),
                (key, issues),
            )

        for entries, key in (
            (with_scope(clean_entries, "ep_dispatch_codec", "bogus"), "ep_dispatch_codec"),
            (with_scope(clean_entries, "ep_dispatch_codec", None), "ep_dispatch_codec"),
            ([*clean_entries, ("custom_extension", "bogus", "x")], "custom_extension"),
            ([*clean_entries, ("custom_extension", None, "x")], "custom_extension"),
        ):
            issues = audit(entries)
            self.assertTrue(
                any(f"manifest parameter {key} has unrecognized scope" in msg for msg in issues),
                (key, issues),
            )

    def test_manifest_ep_ping_pong_true_or_non_boolean_fails_closed(self) -> None:
        ea = self.mods.export_audit
        Scope = SimpleNamespace(DEPLOYMENT="deployment", COMBINE="combine", TARGET_WEIGHT="target_weight")

        def audit(ping_pong, *, dp_ep: bool = True):
            entries = [
                ("dp_ep", Scope.DEPLOYMENT, dp_ep),
            ]
            if dp_ep:
                entries.extend([
                    ("ep_dispatch_codec", Scope.COMBINE, "mxfp8"),
                    ("ep_combine_codec", Scope.COMBINE, "mxfp8"),
                    ("ep_expert_layout", Scope.TARGET_WEIGHT, "interleaved"),
                ])
            if ping_pong is not ...:
                entries.append(("ep_ping_pong", Scope.DEPLOYMENT, ping_pong))
            params = SimpleNamespace(
                dp_ep=dp_ep,
                ep_dispatch_codec="mxfp8" if dp_ep else None,
                ep_combine_codec="mxfp8" if dp_ep else None,
                ep_expert_layout="interleaved" if dp_ep else None,
                manifest_parameters=lambda ctx: entries,
            )
            plan = SimpleNamespace(parameters=params, checkpoint=None, world_size=4, parameter_context=None)
            return ea.audit_prepared_export_manifest(plan, SimpleNamespace(memory_report={}))

        self.assertEqual(audit(...), ())
        self.assertEqual(audit(False), ())
        for value in (True, 1, 0, "false", "true"):
            with self.subTest(value=value):
                issues = audit(value)
                self.assertTrue(
                    any("ep_ping_pong" in issue and "ping-pong disabled" in issue for issue in issues),
                    issues,
                )
        for value in (False, True):
            with self.subTest(dp_ep=False, value=value):
                issues = audit(value, dp_ep=False)
                self.assertTrue(
                    any("ep_ping_pong" in issue for issue in issues),
                    issues,
                )

    def test_budget_only_profile_requires_bias_selection_expectation(self) -> None:
        ea = self.mods.export_audit
        with tempfile.TemporaryDirectory() as tmp:
            budget_path = Path(tmp) / "budget_only.json"
            budget_path.write_text(json.dumps({"shadow_experts": [1] * 40}), encoding="utf-8")
            routing_path = Path(tmp) / "routing.json"
            routing_path.write_text(
                json.dumps({"counts": [[1] * 384 for _ in range(40)]}),
                encoding="utf-8",
            )
            for path, expected in (
                (budget_path, "router_correction_bias"),
                (routing_path, "profile"),
            ):
                params = SimpleNamespace(
                    dp_ep=True,
                    ep_dispatch_codec="mxfp8",
                    ep_combine_codec="bf16",
                    ep_expert_layout="interleaved",
                    ep_shadow_experts=2,
                    ep_shadow_profile=str(path),
                    ep_shadow_layer_experts=None,
                    expert_scale_compression=SimpleNamespace(encoding=None),
                )
                required, _, _ = ea._collect_manifest_contract_expectations(
                    params,
                    world_size=4,
                    require_csf_capacities=False,
                )
                self.assertEqual(required["ep_shadow_selection"], expected)


if __name__ == "__main__":
    unittest.main()

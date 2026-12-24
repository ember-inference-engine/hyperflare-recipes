# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and PyTorch parity tests for B6-202 persistent weight VRAM & Unknown-storage savings:

1. ``BlockFP8WeightLoader`` / ``DeepSeekWeightLoader`` omitting dead ``MXFP8Rows.scale_rows``
   when b12x supports ``retain_scale_rows=False`` (companion ``flashinfer-lil#81``), using
   temporary ``torch.cat``/``torch.empty`` for discarded ``scales`` instead of persistent
   allocators (reclaiming 247.93–272.59 MiB/rank post-#50 of persistent weight VRAM and .pkg
   disk payload at 0-ULP bit-exact parity).
2. Zero-copy shared-storage loading of ratio-2 ``compressor.wkv.weight`` and
   ``compressor.wgate.weight`` in ``DeepSeekWeightLoader.load_layer`` plus the zero-copy
   shared-storage fast path in ``attention.py::_compressor_vg_weight`` (eliminating 30.00 MiB/rank
   of untracked ``_COMPRESSOR_VG_WEIGHT_CACHE`` Unknown storage while keeping ``--reuse-weights``
   fallback intact).
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:  # pragma: no cover - CPU cells without torch
    torch = None


REPO_ROOT = Path(__file__).resolve().parents[2]
BLOCK_FP8_PATH = REPO_ROOT / "hyperflare_recipes/components/block_fp8_weights.py"
DS41_WEIGHTS_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/weights.py"
DS41_ATTN_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/attention.py"
VOCAB_PATH = REPO_ROOT / "hyperflare_recipes/components/vocabulary.py"
LINEAR_PATH = REPO_ROOT / "hyperflare_recipes/components/linear.py"


def _find_class(tree: ast.AST, name: str) -> ast.ClassDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name} not found")


def _find_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"function {name} not found")


def _find_method(tree: ast.AST, cls_name: str, method_name: str) -> ast.FunctionDef:
    cls = _find_class(tree, cls_name)
    for item in cls.body:
        if isinstance(item, ast.FunctionDef) and item.name == method_name:
            return item
    raise AssertionError(f"{cls_name}.{method_name} not found")


class PersistentWeightScaleRowsAndVGContractTests(unittest.TestCase):
    """Pure-stdlib static, production-helper, and byte-accounting tests for B6-202."""

    def test_block_fp8_loader_and_deepseek_loader_drop_scale_rows_contract(self) -> None:
        src = BLOCK_FP8_PATH.read_text()
        tree = ast.parse(src)

        # Compile and test production _accepts_kwarg helper directly.
        fn_node = _find_function(tree, "_accepts_kwarg")
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        ns = {"inspect": inspect}
        exec(compile(mod, str(BLOCK_FP8_PATH), "exec"), ns)
        accepts = ns["_accepts_kwarg"]

        self.assertTrue(accepts(lambda a, *, retain_scale_rows=True: None, "retain_scale_rows"))
        self.assertTrue(accepts(lambda a, **kw: None, "retain_scale_rows"))
        self.assertFalse(accepts(lambda a, *, allocate=None: None, "retain_scale_rows"))

        cls = _find_class(tree, "BlockFP8WeightLoader")
        cls_src = ast.get_source_segment(src, cls) or ""
        self.assertIn("retain_scale_rows: bool = True", cls_src)

        pack_src = ast.get_source_segment(src, _find_method(tree, "BlockFP8WeightLoader", "_pack_blocks")) or ""
        self.assertIn('keep_scale_rows = bool(self.retain_scale_rows) or not _accepts_kwarg(pack_weight, "retain_scale_rows")', pack_src)
        self.assertIn("torch.cat if (temporary or columns % k_alignment or not keep_scale_rows) else persistent_cat", pack_src)
        self.assertIn('options["retain_scale_rows"] = False', pack_src)

        wo_src = ast.get_source_segment(src, _find_method(tree, "BlockFP8WeightLoader", "load_attention_output")) or ""
        self.assertIn('_accepts_kwarg(wo_projection.pack_weights, "retain_scale_rows")', wo_src)
        self.assertIn('"retain_scale_rows": False', wo_src)

        # DeepSeekWeightLoader opts in to retain_scale_rows = False.
        w_src = DS41_WEIGHTS_PATH.read_text()
        w_tree = ast.parse(w_src)
        ds_cls = _find_class(w_tree, "DeepSeekWeightLoader")
        ds_cls_src = ast.get_source_segment(w_src, ds_cls) or ""
        self.assertIn("retain_scale_rows: bool = False", ds_cls_src)

    def test_vocabulary_mxfp8_draft_head_defaults_retain_true_and_deepseek41_opts_out(self) -> None:
        v_src = VOCAB_PATH.read_text()
        v_tree = ast.parse(v_src)

        # nvfp4_draft_projection keeps strict scale_rows validation (preserves test_glm53_nvfp4_draft).
        proj_src = ast.get_source_segment(v_src, _find_function(v_tree, "nvfp4_draft_projection")) or ""
        self.assertIn('raise ValueError("NVFP4 draft projection requires MXFP8 scale_rows")', proj_src)

        # mxfp8_draft_head defaults to retain_scale_rows=True so Qwen3.8/GLM/tests stay intact.
        head_fn = _find_function(v_tree, "mxfp8_draft_head")
        kw_defaults = {
            arg.arg: ast.unparse(default) if default is not None else None
            for arg, default in zip(head_fn.args.kwonlyargs, head_fn.args.kw_defaults)
        }
        self.assertEqual(kw_defaults.get("retain_scale_rows"), "True")
        head_src = ast.get_source_segment(v_src, head_fn) or ""
        self.assertIn("not bool(retain_scale_rows)", head_src)
        self.assertIn('_accepts_kwarg(pack_weight, "retain_scale_rows")', head_src)
        self.assertIn("scale_alloc = torch.empty if drop_scale_rows else persistent_empty", head_src)
        self.assertIn('pack_kwargs = {"retain_scale_rows": False} if drop_scale_rows else {}', head_src)

        # DeepSeek V4.1 explicitly opts out of scale_rows for both wide and narrow draft heads.
        w_src = DS41_WEIGHTS_PATH.read_text()
        self.assertEqual(w_src.count("retain_scale_rows=loader.retain_scale_rows"), 2)

    def test_compressor_vg_shared_storage_load_and_zero_copy_fast_path(self) -> None:
        w_src = DS41_WEIGHTS_PATH.read_text()
        w_tree = ast.parse(w_src)
        load_layer_src = ast.get_source_segment(w_src, _find_method(w_tree, "DeepSeekWeightLoader", "load_layer")) or ""
        self.assertIn("vg = persistent_empty((v_rows + g_rows, cols)", load_layer_src)
        self.assertIn("v_view = vg[:v_rows]", load_layer_src)
        self.assertIn("g_view = vg[v_rows:]", load_layer_src)
        self.assertIn("provenance.record(", load_layer_src)
        self.assertIn('"values": v_view', load_layer_src)
        self.assertIn('"gates": g_view', load_layer_src)

    def test_quantized_projection_guards_none_scale_rows_before_record_numeric_tensor(self) -> None:
        l_src = LINEAR_PATH.read_text()
        l_tree = ast.parse(l_src)
        init_node = _find_method(l_tree, "QuantizedProjection", "__init__")
        init_src = ast.get_source_segment(l_src, init_node) or ""
        self.assertIn(
            "for tensor in (packed.values, packed.scale_rows, packed.scale_mma):\n"
            "                if tensor is not None:\n"
            "                    record_numeric_tensor(tensor)",
            init_src,
        )

        a_src = DS41_ATTN_PATH.read_text()
        a_tree = ast.parse(a_src)
        vg_src = ast.get_source_segment(a_src, _find_function(a_tree, "_compressor_vg_weight")) or ""
        self.assertIn('values_weight.device.type != "meta"', vg_src)
        self.assertIn("v_storage = values_weight.untyped_storage()", vg_src)
        self.assertIn("int(gates_weight.storage_offset())", vg_src)
        self.assertIn(".set_(", vg_src)
        # Legacy fallback cache stays intact for --reuse-weights.
        self.assertIn("_COMPRESSOR_VG_WEIGHT_CACHE[key] =", vg_src)

    def test_total_persistent_vram_savings_accounting(self) -> None:
        # Physical resident weight/.pkg byte delta per rank (post-#50, DP4-EP4 + Narrow TP4 + DSpark).
        # Conservative planning figures in deepseek41/config.py (packed_mxfp8_linear_weight_bytes)
        # intentionally remain an upper bound separate from these physical estimates.
        def sr(n: int, k_pad: int) -> int:
            return n * (k_pad // 32)

        wide_layer = (
            sr(1792, 5120) + sr(32768, 1280) + sr(8192, 4096) + sr(5120, 8192)
            + sr(4608, 5120) + sr(5120, 2304)
        )
        scale_rows_bf16_head = (
            40 * wide_layer + 8 * sr(4096, 1280) + 2 * sr(25600, 6144)
            + 3 * wide_layer + sr(5120, 15360) + sr(1536, 5120)
            + 43 * (sr(5120, 2048) + sr(1152, 5120) + sr(5120, 576))
            + 2 * sr(25600, 1536)
        )
        scale_rows_mxfp8_head = scale_rows_bf16_head + sr(129280, 5120) + sr(32320, 5120)
        # 3 ratio-2 KV source layers [2, 8, 14] x (512 + 512) x 5120 x 2 B = 30.00 MiB/rank.
        compressor_vg_bytes = 3 * 1024 * 5120 * 2
        self.assertEqual(compressor_vg_bytes, 30 * 1024 * 1024)
        self.assertAlmostEqual((scale_rows_bf16_head + compressor_vg_bytes) / (1024 * 1024), 277.93, delta=0.05)
        self.assertAlmostEqual((scale_rows_mxfp8_head + compressor_vg_bytes) / (1024 * 1024), 302.59, delta=0.05)


@unittest.skipIf(torch is None, "torch is required for runtime zero-copy VG parity tests")
class CompressorVGZeroCopyTorchTests(unittest.TestCase):
    """Compact CPU/CUDA torch tests for zero-copy _compressor_vg_weight (< 50 MiB RAM)."""

    def test_shared_storage_vg_returns_zero_copy_view_without_populating_cache(self) -> None:
        from hyperflare_recipes.recipes.deepseek41 import attention as ds_attn

        torch.manual_seed(6202)
        vg = torch.randn((32, 64), dtype=torch.bfloat16)
        values = vg[:16]
        gates = vg[16:]

        cache_before = set(ds_attn._COMPRESSOR_VG_WEIGHT_CACHE)
        merged = ds_attn._compressor_vg_weight(values, gates)
        self.assertEqual(set(ds_attn._COMPRESSOR_VG_WEIGHT_CACHE), cache_before)
        self.assertEqual(merged.shape, (32, 64))
        self.assertTrue(merged.is_contiguous())
        self.assertEqual(merged.data_ptr(), vg.data_ptr())
        self.assertTrue(torch.equal(merged, vg))

        # Reversed slice order (gates before values) must NOT alias incorrectly; falls back to cache.
        swapped = ds_attn._compressor_vg_weight(gates, values)
        self.assertTrue(torch.equal(swapped, torch.cat((gates, values), dim=0)))
        self.assertNotEqual(swapped.data_ptr(), vg.data_ptr())

        # Separate allocations (--reuse-weights legacy export) fall back cleanly to cache.
        sep_v = torch.randn((16, 64), dtype=torch.bfloat16)
        sep_g = torch.randn((16, 64), dtype=torch.bfloat16)
        sep_merged = ds_attn._compressor_vg_weight(sep_v, sep_g)
        self.assertTrue(torch.equal(sep_merged, torch.cat((sep_v, sep_g), dim=0)))
        self.assertIn(id(sep_v), ds_attn._COMPRESSOR_VG_WEIGHT_CACHE)

        # Meta tensors must never alias via data_ptr() == 0.
        meta_v = torch.empty((16, 64), dtype=torch.bfloat16, device="meta")
        meta_g = torch.empty((16, 64), dtype=torch.bfloat16, device="meta")
        meta_merged = ds_attn._compressor_vg_weight(meta_v, meta_g)
        self.assertEqual(meta_merged.shape, (32, 64))
        self.assertEqual(meta_merged.device.type, "meta")


if __name__ == "__main__":
    unittest.main()

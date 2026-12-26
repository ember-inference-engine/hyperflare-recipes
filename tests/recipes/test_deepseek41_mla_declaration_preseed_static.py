# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks for the DeepSeek V4.1 MLA/QKV declaration preseed planner."""

from __future__ import annotations

import ast
import importlib.util
import math
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
PLANNER_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "mla_declaration_preseed.py"
)
BOOTSTRAP_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "bootstrap.py"
)
CONFIG_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "config.py"
)
MIB = 1 << 20


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


planner = _load_module("deepseek41_mla_declaration_preseed_test", PLANNER_PATH)


def _spec_bytes(specs) -> int:
    # All declared dtypes (float8_e4m3fn and uint8) are one byte per element.
    return sum(math.prod(shape) for _, shape, dtype in specs if dtype in ("float8_e4m3fn", "uint8"))


def _bytes_by_role(specs) -> dict[str, int]:
    return {role: math.prod(shape) for role, shape, _ in specs}


class DenseShapeContractTest(unittest.TestCase):
    def test_exact_4096_row_shapes_and_bytes(self):
        qkv = planner.dense_rows_storage_shapes(4096, 5120)
        self.assertEqual(
            qkv,
            (
                (4096, 5120),
                (1, 4096, 160),
                (1, 32, 40, 32, 4, 4),
            ),
        )
        query = planner.dense_rows_storage_shapes(4096, 1280)
        self.assertEqual(
            query,
            (
                (4096, 1280),
                (1, 4096, 40),
                (1, 32, 10, 32, 4, 4),
            ),
        )
        specs = planner.mla_declaration_specs(4096, write_scale_rows=False)
        by_role = _bytes_by_role(specs)
        self.assertEqual(by_role["attention.qkv_a.values"], 20_971_520)
        self.assertEqual(by_role["attention.qkv_a.scale_rows"], 655_360)
        self.assertEqual(by_role["attention.qkv_a.scale_mma"], 655_360)
        self.assertEqual(by_role["mla.query.values"], 5_242_880)
        self.assertEqual(by_role["mla.query.scale_mma"], 163_840)
        self.assertNotIn("mla.query.scale_rows", by_role)
        self.assertEqual(_spec_bytes(specs), 27_688_960)
        self.assertEqual(_spec_bytes(specs) / MIB, 26.40625)

    def test_scale_rows_fallback_matches_legacy_b12x(self):
        specs = planner.mla_declaration_specs(4096, write_scale_rows=True)
        by_role = _bytes_by_role(specs)
        self.assertEqual(by_role["mla.query.scale_rows"], 163_840)
        self.assertEqual(_spec_bytes(specs), 27_852_800)
        self.assertEqual(_spec_bytes(specs) / MIB, 26.5625)
        self.assertEqual(
            [role for role, _, _ in specs],
            [
                "attention.qkv_a.values",
                "attention.qkv_a.scale_rows",
                "attention.qkv_a.scale_mma",
                "mla.query.values",
                "mla.query.scale_rows",
                "mla.query.scale_mma",
            ],
        )

    def test_padded_rows_round_mma_tiles_up(self):
        specs = planner.mla_declaration_specs(200, write_scale_rows=False)
        shapes = {role: shape for role, shape, _ in specs}
        self.assertEqual(shapes["attention.qkv_a.values"], (200, 5120))
        self.assertEqual(shapes["attention.qkv_a.scale_rows"], (1, 200, 160))
        self.assertEqual(shapes["attention.qkv_a.scale_mma"], (1, 2, 40, 32, 4, 4))
        self.assertEqual(shapes["mla.query.scale_mma"], (1, 2, 10, 32, 4, 4))

    def test_invalid_inputs_rejected(self):
        for bad in (0, -1, True, 1.5, "4096"):
            with self.assertRaises(ValueError):
                planner.dense_rows_storage_shapes(bad, 5120)
        for bad in (0, -128, 64, 129, True, "1280"):
            with self.assertRaises(ValueError):
                planner.dense_rows_storage_shapes(16, bad)
        with self.assertRaises(ValueError):
            planner.mla_declaration_specs(0)
        with self.assertRaises(TypeError):
            planner.mla_declaration_specs(16, write_scale_rows=1)


class PlannerMaxRowsTest(unittest.TestCase):
    def _max_rows(self, specs) -> int:
        self.assertTrue(specs)
        return specs[0][1][0]

    def test_graph_order_independent_and_considers_all_catalogs(self):
        base = dict(
            prefill_capacities=(128, 256, 512, 1024, 2048, 4096),
            packed_prefill_shapes=((4, 128, 512), (8, 128, 1024)),
            packed_encoder_prefill_shapes=((2, 512, 4096),),
            cp_prefill_catalog={2: (4096, 8192), 4: (4096, 16384)},
            cp_terminal_prefill_catalog={2: (4096,), 4: (8192, 16384)},
            coexec_capacities=(1024,),
            decode_tokens=1024,
            verification_samples=2048,
            speculative_shapes=((64, 16),),
            packed_speculative_shapes=((32, 1536),),
            write_scale_rows=False,
        )
        forward = planner.plan_mla_declaration_preseed(**base)
        backward = planner.plan_mla_declaration_preseed(
            **{**base, "prefill_capacities": tuple(reversed(base["prefill_capacities"]))}
        )
        self.assertEqual(forward, backward)
        # packed_encoder_prefill_shapes contributes 4096; CP4 contributes
        # 16384 // (2 * 4) = 2048 under internal row-sharded attention.
        self.assertEqual(self._max_rows(forward), 4096)
        self.assertEqual(_spec_bytes(forward), 27_688_960)

    def test_packed_and_cp_max_can_dominate(self):
        specs = planner.plan_mla_declaration_preseed(
            prefill_capacities=(256, 512),
            packed_encoder_prefill_shapes=((4, 256, 2048),),
            write_scale_rows=False,
        )
        self.assertEqual(self._max_rows(specs), 2048)
        specs = planner.plan_mla_declaration_preseed(
            prefill_capacities=(1024,),
            cp_prefill_catalog={2: (8192,), 4: (16384,)},
            cp_terminal_prefill_catalog={4: (4096, 8192)},
            decoder_start=20,
            write_scale_rows=False,
        )
        # CP graphs run row-sharded attention at capacity // (2 * cp_ws):
        # 16384 // 8 = 2048 (cp_prefill) dominates the 1024 prefill and 128 suffix.
        self.assertEqual(self._max_rows(specs), 2048)
        self.assertEqual(
            _spec_bytes(specs),
            _spec_bytes(planner.mla_declaration_specs(2048, write_scale_rows=False)),
        )

    def test_narrow_speculative_and_dcp_catalogs(self):
        specs = planner.plan_mla_declaration_preseed(
            narrow_prefill_capacities=(256, 1024),
            narrow_packed_prefill_shapes=((8, 128, 1024),),
            narrow_decode_tokens=512,
            narrow_verification_samples=768,
            narrow_speculative_shapes=((32, 16),),
            narrow_packed_speculative_shapes=((16, 1536),),
            write_scale_rows=False,
        )
        self.assertEqual(self._max_rows(specs), 1536)
        specs = planner.plan_mla_declaration_preseed(
            dcp_decode_capacities=(256, 1024),
            write_scale_rows=False,
        )
        self.assertEqual(self._max_rows(specs), 1024)
        specs = planner.plan_mla_declaration_preseed(
            dcp_decode_capacities=(256, 1024),
            dcp_packed_speculative_shapes=((4, 1536),),
            dcp_speculative_draft_rows=384,
            write_scale_rows=False,
        )
        self.assertEqual(self._max_rows(specs), 1536)

    def test_verification_samples_do_not_inflate_attention_rows(self):
        # verification_samples is the logical sample/logits dimension; attention
        # rows come only from token-row catalogs and draft decoder rows.
        specs = planner.plan_mla_declaration_preseed(
            prefill_capacities=(256,),
            decode_tokens=128,
            verification_samples=4096,
            narrow_verification_samples=8192,
            write_scale_rows=False,
        )
        self.assertEqual(self._max_rows(specs), 256)
        specs = planner.plan_mla_declaration_preseed(
            decode_tokens=64,
            verification_samples=4096,
            speculative_shapes=((8, 4),),
            packed_speculative_shapes=((4, 256),),
            speculative_draft_rows=384,
            write_scale_rows=False,
        )
        # max(batch*width=32, packed_tokens=256, draft_rows=384) = 384 < 4096.
        self.assertEqual(self._max_rows(specs), 384)
        specs = planner.plan_mla_declaration_preseed(
            verification_samples=4096,
            narrow_speculative_draft_rows=512,
            write_scale_rows=False,
        )
        self.assertEqual(self._max_rows(specs), 512)

    def test_row_shard_attention_prefix_rows_and_suffix(self):
        # DMA TP4 rows are capacity // (2 * world_size) = 512 at 4096 rows;
        # the single-request suffix replay needs 128 rows.
        specs = planner.plan_mla_declaration_preseed(
            prefill_capacities=(1024, 4096),
            row_shard_prefill=True,
            row_shard_attention=True,
            row_shard_dma=True,
            world_size=4,
            decoder_start=20,
            write_scale_rows=False,
        )
        self.assertEqual(self._max_rows(specs), 512)
        # RoCE row-shard attention uses capacity // world_size = 1024 rows.
        specs = planner.plan_mla_declaration_preseed(
            prefill_capacities=(4096,),
            row_shard_prefill=True,
            row_shard_attention=True,
            row_shard_roce=True,
            world_size=4,
            decoder_start=20,
            write_scale_rows=False,
        )
        self.assertEqual(self._max_rows(specs), 1024)
        # On SM121 RoCE overlap runtimes the DMA row-shard path requires
        # >= 16384 tokens, so 4096 tokens use the RoCE C // world rows instead.
        specs = planner.plan_mla_declaration_preseed(
            prefill_capacities=(1024, 4096),
            row_shard_prefill=True,
            row_shard_attention=True,
            row_shard_dma=True,
            row_shard_roce=True,
            world_size=4,
            roce_overlap_min_tokens=16384,
            decoder_start=20,
            write_scale_rows=False,
        )
        self.assertEqual(self._max_rows(specs), 1024)
        specs = planner.plan_mla_declaration_preseed(
            prefill_capacities=(16384,),
            row_shard_prefill=True,
            row_shard_attention=True,
            row_shard_dma=True,
            row_shard_roce=True,
            world_size=4,
            roce_overlap_min_tokens=16384,
            decoder_start=20,
            write_scale_rows=False,
        )
        self.assertEqual(self._max_rows(specs), 2048)
        # Multi-request packed prefill graphs (starts > 1) do not row-shard attention
        # and contribute their full packed token rows instead.
        specs = planner.plan_mla_declaration_preseed(
            prefill_capacities=(1024,),
            packed_prefill_shapes=((4, 128, 2048),),
            row_shard_prefill=True,
            row_shard_attention=True,
            row_shard_dma=True,
            world_size=4,
            decoder_start=20,
            write_scale_rows=False,
        )
        self.assertEqual(self._max_rows(specs), 2048)
        # A single-request packed prefill (batch_rows == 1) does row-shard; its
        # suffix replay rows (128) are smaller than the 1024-row shard.
        specs = planner.plan_mla_declaration_preseed(
            packed_prefill_shapes=((1, 128, 4096),),
            row_shard_prefill=True,
            row_shard_attention=True,
            row_shard_dma=True,
            world_size=4,
            decoder_start=20,
            write_scale_rows=False,
        )
        self.assertEqual(self._max_rows(specs), 512)

    def test_empty_and_zero_catalogs_return_nothing(self):
        self.assertEqual(planner.plan_mla_declaration_preseed(), ())
        self.assertEqual(
            planner.plan_mla_declaration_preseed(
                prefill_capacities=(),
                packed_prefill_shapes=(),
                decode_tokens=0,
                verification_samples=0,
                cp_prefill_catalog={2: ()},
            ),
            (),
        )

    def test_invalid_catalog_values_rejected(self):
        with self.assertRaises(ValueError):
            planner.plan_mla_declaration_preseed(prefill_capacities=(0, -1))
        with self.assertRaises(ValueError):
            planner.plan_mla_declaration_preseed(cp_prefill_catalog={2: (256, -1)})
        with self.assertRaises(ValueError):
            planner.plan_mla_declaration_preseed(cp_prefill_catalog={0: (256,)})
        with self.assertRaises(ValueError):
            planner.plan_mla_declaration_preseed(packed_prefill_shapes=((4, 128),))
        with self.assertRaises(ValueError):
            planner.plan_mla_declaration_preseed(packed_speculative_shapes=((4, 128, 512),))
        with self.assertRaises(ValueError):
            planner.plan_mla_declaration_preseed(decode_tokens=-1)
        with self.assertRaises(TypeError):
            planner.plan_mla_declaration_preseed(scoring=1)

    def test_scored_prefill_disables_row_shard_and_suffix(self):
        # prompt_logprobs emits scored_prefill graphs for the wide prefill
        # catalog.  PreparedDecoder disables suffix packing and row-sharding when
        # `scoring is not None`, so the scored graph at max(prefills) declares
        # full 4096 attention rows, not the 512-row DMA shard.
        for kwargs in (
            dict(row_shard_dma=True),
            dict(row_shard_roce=True),
        ):
            with self.subTest(kwargs=kwargs):
                base = dict(
                    prefill_capacities=(128, 512, 1024, 4096),
                    row_shard_prefill=True,
                    row_shard_attention=True,
                    world_size=4,
                    decoder_start=20,
                    write_scale_rows=False,
                    **kwargs,
                )
                self.assertEqual(
                    self._max_rows(planner.plan_mla_declaration_preseed(**base)), 512
                    if kwargs.get("row_shard_dma") else 1024,
                )
                scored = planner.plan_mla_declaration_preseed(scoring=True, **base)
                self.assertEqual(self._max_rows(scored), 4096)
                self.assertEqual(
                    _spec_bytes(scored),
                    _spec_bytes(planner.mla_declaration_specs(4096, write_scale_rows=False)),
                )
        # Pipeline-full/half selection does not shrink scored graphs below full
        # rows: MLA layers in scored graphs are non-row-sharded and either
        # non-pipelined or `mla_wo` (prefix_tokens remains full capacity).
        for full_rows in (True, False):
            specs = planner.plan_mla_declaration_preseed(
                prefill_capacities=(4096,),
                row_shard_prefill=True,
                row_shard_attention=True,
                row_shard_dma=True,
                world_size=4,
                decoder_start=20,
                prefill_pipeline=True,
                pipeline_full_rows=full_rows,
                scoring=True,
                write_scale_rows=False,
            )
            self.assertEqual(self._max_rows(specs), 4096)
        # Empty prefill catalog adds no scored rows; decode rows remain.
        self.assertEqual(
            self._max_rows(
                planner.plan_mla_declaration_preseed(
                    scoring=True, decode_tokens=256, write_scale_rows=False
                )
            ),
            256,
        )
        self.assertEqual(
            planner.plan_mla_declaration_preseed(
                scoring=True, write_scale_rows=False
            ),
            (),
        )


class RepresentativeSavingsTest(unittest.TestCase):
    def test_ascending_capacity_catalog_shares_one_max_slab(self):
        prefill = (128, 256, 512, 1024, 2048, 4096)
        packed = ((4, 128, 512), (8, 128, 1024), (16, 128, 1024), (16, 128, 2048))
        specs = planner.plan_mla_declaration_preseed(
            prefill_capacities=prefill,
            packed_prefill_shapes=packed,
            write_scale_rows=False,
        )
        self.assertEqual(specs[0][1][0], 4096)
        distinct_rows = sorted(set(prefill) | {shape[2] for shape in packed})
        self.assertEqual(distinct_rows, [128, 256, 512, 1024, 2048, 4096])
        retained_before = sum(
            _spec_bytes(planner.mla_declaration_specs(rows, write_scale_rows=False))
            for rows in distinct_rows
        )
        after = _spec_bytes(specs)
        self.assertEqual(retained_before, 54_512_640)
        self.assertEqual(after, 27_688_960)
        self.assertEqual(retained_before - after, 26_823_680)
        self.assertEqual((retained_before - after) / MIB, 25.5810546875)

    def test_legacy_scale_rows_savings_are_exact(self):
        prefill = (128, 256, 512, 1024, 2048, 4096)
        specs = planner.plan_mla_declaration_preseed(
            prefill_capacities=prefill, write_scale_rows=True
        )
        distinct_before = sum(
            _spec_bytes(planner.mla_declaration_specs(rows, write_scale_rows=True))
            for rows in prefill
        )
        self.assertEqual(distinct_before, 54_835_200)
        self.assertEqual(_spec_bytes(specs), 27_852_800)
        self.assertEqual(distinct_before - _spec_bytes(specs), 26_982_400)


class BootstrapWiringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = BOOTSTRAP_PATH.read_text()
        cls.tree = ast.parse(cls.source)
        cls.functions = {
            node.name: node
            for node in cls.tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

    def _call_names(self, fn):
        return {
            node.func.id
            for node in ast.walk(fn)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }

    def _call_keywords(self, fn, name):
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name:
                return {kw.arg for kw in node.keywords if kw.arg is not None}
        self.fail(f"{name} call not found")

    def test_helper_gate_mirrors_prepared_attention(self):
        helper = self.functions["_preseed_mla_declarations"]
        calls = self._call_names(helper)
        self.assertIn("declaration_tensor", calls)
        src = ast.get_source_segment(self.source, helper)
        for needle in (
            "sm103_projection.is_sm103(device)",
            'text", {}).get("rms_norm_eps") != 1e-20',
            "mla_norm_mxfp8.is_supported(device)",
            "mxfp8.MXFP8Rows",
            "max_rows <= 28",
            "native_dense_activations",
            "row_shard_attention",
            "row_shard_attention_encoder_layers(config)",
            'q_b_full',
            'attention.get("q_b")',
        ):
            self.assertIn(needle, src)
        writings = self.functions["_mla_norm_writes_scale_rows"]
        self.assertIn("supports_optional_outputs", ast.get_source_segment(self.source, writings))

    def test_preseed_call_precedes_wide_graph_loop_with_all_catalogs(self):
        prepare = self.functions["prepare_rank"]
        keywords = self._call_keywords(prepare, "plan_mla_declaration_preseed")
        for required in (
            "prefill_capacities",
            "packed_prefill_shapes",
            "packed_encoder_prefill_shapes",
            "cp_prefill_catalog",
            "cp_terminal_prefill_catalog",
            "coexec_capacities",
            "decode_tokens",
            "speculative_shapes",
            "packed_speculative_shapes",
            "narrow_prefill_capacities",
            "narrow_packed_prefill_shapes",
            "narrow_decode_tokens",
            "narrow_speculative_shapes",
            "narrow_packed_speculative_shapes",
            "dcp_decode_capacities",
            "dcp_packed_speculative_shapes",
            "speculative_draft_rows",
            "narrow_speculative_draft_rows",
            "dcp_speculative_draft_rows",
            "row_shard_prefill",
            "row_shard_attention",
            "row_shard_dma",
            "row_shard_roce",
            "world_size",
            "roce_overlap_min_tokens",
            "decoder_start",
            "prefill_pipeline",
            "pipeline_full_rows",
            "write_scale_rows",
            "scoring",
        ):
            self.assertIn(required, keywords)
        self.assertNotIn("verification_samples", keywords)
        self.assertNotIn("narrow_verification_samples", keywords)
        preseed_keywords = self._call_keywords(prepare, "_preseed_mla_declarations")
        self.assertEqual(
            preseed_keywords,
            {"weights", "config", "specs", "native_dense_activations"},
        )
        call_line = next(
            node.lineno
            for node in ast.walk(prepare)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_preseed_mla_declarations"
        )
        graph_loops = [
            node.lineno
            for node in ast.walk(prepare)
            if isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and node.target.id == "enabled"
            and isinstance(node.iter, ast.Name)
            and node.iter.id == "modes"
        ]
        later_loops = [line for line in graph_loops if line > call_line]
        self.assertTrue(later_loops)
        self.assertLess(call_line, min(later_loops))

    def test_suffix_preseed_is_not_modified_by_mla_roles(self):
        suffix = self.functions["_preseed_decoder_suffix_examples"]
        suffix_src = ast.get_source_segment(self.source, suffix)
        self.assertNotIn("attention.qkv_a", suffix_src)
        self.assertNotIn("mla.query", suffix_src)
        self.assertNotIn("plan_mla_declaration_preseed", suffix_src)
        self.assertNotIn("_preseed_mla_declarations", suffix_src)


class RowShardLayerSelectionTest(unittest.TestCase):
    """Execute the real ``_preseed_mla_declarations`` AST with fake b12x weights."""

    def _load_helper(self, declarations):
        bootstrap_source = BOOTSTRAP_PATH.read_text()
        tree = ast.parse(bootstrap_source)
        helper = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_preseed_mla_declarations"
        )
        config_source = CONFIG_PATH.read_text()
        config_tree = ast.parse(config_source)
        selector = next(
            node for node in config_tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "row_shard_attention_encoder_layers"
        )
        class FakeRows:
            pass
        mla_norm_mxfp8 = ModuleType("b12x.quantization.mla_norm_mxfp8")
        mla_norm_mxfp8.is_supported = lambda device: True
        mxfp8 = ModuleType("b12x.quantization.mxfp8")
        mxfp8.MXFP8Rows = FakeRows
        quantization = ModuleType("b12x.quantization")
        quantization.mla_norm_mxfp8 = mla_norm_mxfp8
        quantization.mxfp8 = mxfp8
        b12x = ModuleType("b12x")
        b12x.quantization = quantization
        sm103_projection = ModuleType("sm103_projection")
        sm103_projection.is_sm103 = lambda device: False
        components = ModuleType("hyperflare_recipes.components")
        components.sm103_projection = sm103_projection
        saved = {
            name: sys.modules.get(name)
            for name in (
                "b12x", "b12x.quantization", "b12x.quantization.mla_norm_mxfp8",
                "b12x.quantization.mxfp8", "hyperflare_recipes",
                "hyperflare_recipes.components",
            )
        }
        hyperflare_recipes = ModuleType("hyperflare_recipes")
        hyperflare_recipes.components = components
        sys.modules.update({
            "b12x": b12x,
            "b12x.quantization": quantization,
            "b12x.quantization.mla_norm_mxfp8": mla_norm_mxfp8,
            "b12x.quantization.mxfp8": mxfp8,
            "hyperflare_recipes": hyperflare_recipes,
            "hyperflare_recipes.components": components,
        })
        namespace = {
            "Mapping": Mapping,
            "declaration_tensor": declarations,
            "torch": SimpleNamespace(float8_e4m3fn=object(), uint8=object()),
        }
        selector_ns = {}
        exec(
            compile(ast.Module(body=[selector], type_ignores=[]), "config.py", "exec"),
            selector_ns,
        )
        namespace["row_shard_attention_encoder_layers"] = selector_ns[
            "row_shard_attention_encoder_layers"
        ]
        exec(
            compile(ast.Module(body=[helper], type_ignores=[]), "bootstrap.py", "exec"),
            namespace,
        )
        def restore():
            for name, value in saved.items():
                if value is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value
        return namespace["_preseed_mla_declarations"], FakeRows, restore

    @staticmethod
    def _weights(FakeRows, *, encoder_q_b_full=True, suffix_q_b=True):
        layers = []
        replicated = {}
        for index in range(22):
            attention = {"qkv_a": SimpleNamespace(weight=FakeRows())}
            if index < 20:
                if suffix_q_b and index == 0:
                    # Encoder layers may also carry partitioned q_b; replication
                    # uses q_b_full for the row-sharded encoder set.
                    attention["q_b"] = SimpleNamespace(weight=FakeRows())
                if encoder_q_b_full:
                    replicated[index] = {
                        "q_b_full": SimpleNamespace(weight=FakeRows()),
                    }
            elif suffix_q_b:
                attention["q_b"] = SimpleNamespace(weight=FakeRows())
            layers.append(SimpleNamespace(attention=attention))
        return SimpleNamespace(
            config=SimpleNamespace(text={"rms_norm_eps": 1e-20}),
            layers=tuple(layers),
            replicated_attention=replicated,
        )

    def test_mixed_encoder_and_suffix_layers_use_per_layer_weights(self):
        calls = []
        helper, FakeRows, restore = self._load_helper(
            lambda examples, role, shape, dtype, device: calls.append((role, shape, dtype))
        )
        try:
            config = SimpleNamespace(
                row_shard_attention=True,
                decoder_start=20,
                text={"candidate_source_layer_id": 20},
            )
            specs = planner.mla_declaration_specs(4096, write_scale_rows=False)
            checked = helper(
                {},
                "cuda",
                weights=self._weights(FakeRows),
                config=config,
                specs=specs,
            )
            self.assertEqual(checked, 22)
            self.assertEqual(len(calls), len(specs))
            self.assertEqual([role for role, _, _ in calls], [s[0] for s in specs])
        finally:
            restore()

    def test_missing_suffix_q_b_or_encoder_q_b_full_skips_preseed(self):
        calls = []
        helper, FakeRows, restore = self._load_helper(
            lambda examples, role, shape, dtype, device: calls.append(role)
        )
        try:
            config = SimpleNamespace(
                row_shard_attention=True,
                decoder_start=20,
                text={"candidate_source_layer_id": 20},
            )
            specs = planner.mla_declaration_specs(4096, write_scale_rows=False)
            missing_suffix = self._weights(FakeRows, suffix_q_b=False)
            self.assertEqual(
                helper({}, "cuda", weights=missing_suffix, config=config, specs=specs),
                0,
            )
            missing_encoder = self._weights(FakeRows, encoder_q_b_full=False)
            self.assertEqual(
                helper({}, "cuda", weights=missing_encoder, config=config, specs=specs),
                0,
            )
            self.assertEqual(calls, [])
        finally:
            restore()


if __name__ == "__main__":
    unittest.main()

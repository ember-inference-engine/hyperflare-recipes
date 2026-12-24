# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for Arm 4 compressed DMA codecs, MXFP4 EP combine, and TBO aliasing."""

from __future__ import annotations

import ast
import importlib.util
import inspect
from pathlib import Path
import sys
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module


def _load_collective_dma_functions():
    source = (REPO_ROOT / "hyperflare_recipes/components/collectives.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="collectives.py")
    wanted = {
        "_dma_cls_supports_wire_codec",
        "dma_all_reduce_supports_wire_codec",
        "create_dma_all_reduce_runtime",
        "create_prefill_dma_all_reduce_runtime",
    }
    selected = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in selected} == wanted
    namespace: dict = {"inspect": inspect}
    exec(compile(ast.Module(body=selected, type_ignores=[]), "collectives.py", "exec"), namespace)
    return namespace


def _load_ep_channel_bytes():
    src = (REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/config.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="config.py")
    wanted = {"_align_up", "EP_NUM_BANKS", "_ep_channel_bytes"}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id in wanted for t in node.targets):
                nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted:
            nodes.append(node)
    ns: dict = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "config.py", "exec"), ns)
    return ns["_ep_channel_bytes"]


class TestArm4CompressedDmaAndMxfp4CombineStatic(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = _load_module(
            "test_prefill_dma_policy", "hyperflare_recipes/recipes/deepseek41/prefill_dma.py"
        )

    def _with_fake_pcie(self, dma_cls, *, normalizer=None):
        saved = {
            name: sys.modules.get(name)
            for name in ("b12x", "b12x.comm", "b12x.comm.pcie", "b12x.comm.pcie.pcie_dma")
        }
        b12x = types.ModuleType("b12x")
        comm = types.ModuleType("b12x.comm")
        pcie = types.ModuleType("b12x.comm.pcie")
        pcie_dma = types.ModuleType("b12x.comm.pcie.pcie_dma")
        pcie.DmaAllReduce = dma_cls
        if normalizer is not None:
            pcie_dma._normalize_fp8_mode = normalizer
        pcie.pcie_dma = pcie_dma
        comm.pcie = pcie
        b12x.comm = comm
        sys.modules["b12x"] = b12x
        sys.modules["b12x.comm"] = comm
        sys.modules["b12x.comm.pcie"] = pcie
        sys.modules["b12x.comm.pcie.pcie_dma"] = pcie_dma
        return saved

    def _restore(self, saved):
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value

    def test_prefill_dma_codec_table_includes_mxfp8_and_lil39_lil154_modes(self) -> None:
        expected = {
            "bf16": "",
            "mxfp8": "mx_ring",
            "mxfp8-ag": "mx",
            "mxfp8-a2a": "mx_a2a",
            "mxfp8-2x2": "mx_2x2",
            "mxfp4-a2a": "mx4_a2a",
        }
        self.assertEqual(self.policy.PREFILL_DMA_CODECS, tuple(expected.keys()))
        for codec, mode in expected.items():
            self.assertEqual(self.policy.validate_prefill_dma_codec(codec), codec)
            self.assertEqual(self.policy.prefill_dma_wire_mode(codec), mode)
            self.assertEqual(self.policy.prefill_dma_compressed(codec), codec != "bf16")
        for bad in ("mxfp4", "mx_ring", "mx_2x2", "", None):
            with self.assertRaises(ValueError):
                self.policy.prefill_dma_wire_mode(bad)  # type: ignore[arg-type]

    def test_dma_runtime_fail_closed_capability_detection(self) -> None:
        ns = _load_collective_dma_functions()
        missing = object()

        class ExplicitDma:
            def __init__(self, *, exchange_group, device, max_bytes, ipc=None, fp8=missing):
                self.fp8 = fp8
                self.max_bytes = max_bytes

        def baseline_norm(mode: str) -> str:
            if mode in ("", "mx", "mx_ring", "mx_a2a"):
                return mode
            raise ValueError(f"unsupported mode {mode!r}")

        saved = self._with_fake_pcie(ExplicitDma, normalizer=baseline_norm)
        try:
            self.assertTrue(ns["dma_all_reduce_supports_wire_codec"]("mx_ring"))
            self.assertTrue(ns["dma_all_reduce_supports_wire_codec"]("mx_a2a"))
            # Modes from lil#39 (mx_2x2) and lil#154 (mx4_a2a) fail closed when not supported.
            self.assertFalse(ns["dma_all_reduce_supports_wire_codec"]("mx_2x2"))
            self.assertFalse(ns["dma_all_reduce_supports_wire_codec"]("mx4_a2a"))
            self.assertEqual(
                ns["create_dma_all_reduce_runtime"](
                    None, "cpu", max_tokens=4096, hidden_size=5120, wire_codec=""
                ).fp8,
                "",
            )
            self.assertEqual(
                ns["create_dma_all_reduce_runtime"](
                    None, "cpu", max_tokens=4096, hidden_size=5120, wire_codec="mx_ring"
                ).fp8,
                "mx_ring",
            )
            self.assertIs(
                ns["create_dma_all_reduce_runtime"](
                    None, "cpu", max_tokens=4096, hidden_size=5120
                ).fp8,
                missing,
            )
        finally:
            self._restore(saved)

        class LegacyDma:
            def __init__(self, *, exchange_group, device, max_bytes, ipc=None):
                self.max_bytes = max_bytes

        saved = self._with_fake_pcie(LegacyDma)
        try:
            self.assertFalse(ns["dma_all_reduce_supports_wire_codec"]())
            with self.assertRaises(RuntimeError):
                ns["create_dma_all_reduce_runtime"](
                    None, "cpu", max_tokens=4096, hidden_size=5120, wire_codec="mx_ring"
                )
        finally:
            self._restore(saved)

    def test_mxfp4_ep_combine_slab_bytes_match_lil236_layout(self) -> None:
        ep_bytes = _load_ep_channel_bytes()
        b_bf16 = ep_bytes(
            4, max_local_tokens=2048, hidden_size=5120, topk=6,
            dispatch_codec="mxfp8", combine_codec="bf16",
        )
        b_fp8 = ep_bytes(
            4, max_local_tokens=2048, hidden_size=5120, topk=6,
            dispatch_codec="mxfp8", combine_codec="mxfp8",
        )
        b_fp4 = ep_bytes(
            4, max_local_tokens=2048, hidden_size=5120, topk=6,
            dispatch_codec="mxfp8", combine_codec="mxfp4",
        )
        # Per combine record for H=5120: bf16=10240 B, mxfp8=5120+160=5280 B, mxfp4=2560+160=2720 B.
        # Across 2 banks * 4 ranks * 2048 tokens = 16384 combine slots per rank:
        self.assertEqual(b_bf16 - b_fp8, 2 * 4 * 2048 * (10240 - 5280))
        self.assertEqual(b_fp8 - b_fp4, 2 * 4 * 2048 * (5280 - 2720))
        self.assertEqual(b_bf16 - b_fp4, 2 * 4 * 2048 * (10240 - 2720))

    def test_recipe_moe_bootstrap_qualifier_and_mutual_exclusion_wiring(self) -> None:
        recipe_src = (REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/recipe.py").read_text(encoding="utf-8")
        self.assertIn('choices=("bf16", "mxfp8", "mxfp4")', recipe_src)
        self.assertIn('choices=("auto", "bf16", "mxfp8", "mxfp4")', recipe_src)
        self.assertIn('{"mxfp4": 0, "mxfp8": 1, "bf16": 2}', recipe_src)
        self.assertIn("def _pcie_ep_supports_mxfp4_combine() -> bool:", recipe_src)
        self.assertIn("cannot be combined with --dp-ep-narrow-dma-mxfp8", recipe_src)
        self.assertIn('flag="--prefill-dma-codec"', recipe_src)
        self.assertIn('flag="--dp-ep-narrow-dma-mxfp8"', recipe_src)

        moe_src = (REPO_ROOT / "hyperflare_recipes/components/moe.py").read_text(encoding="utf-8")
        self.assertIn("mxfp4_prequant_input = bool(self.prequantized_input and source.dtype == torch.uint8)", moe_src)

        qual_src = (REPO_ROOT / "qualify/deepseek41_dp_ep.py").read_text(encoding="utf-8")
        for pair in ('("bf16", "mxfp4")', '("mxfp8", "mxfp4")', '("mxfp4", "mxfp4")'):
            self.assertIn(pair, qual_src)
        self.assertIn('"--prefill-dma-codec"', qual_src)
        self.assertIn('"--dp-ep-narrow-dma-mxfp8"', qual_src)

        qualifier = _load_module("test_arm4_qualifier", "qualify/deepseek41_dp_ep.py")
        argv = [
            "--dp-ep", "--max-concurrency-per-rank", "64",
            "--ep-combine-codec", "mxfp4",
            "--prefill-dma-codec", "mxfp8-2x2",
            "--dp-ep-narrow-dma-mxfp8",
        ]
        kwargs = dict(
            gpus=("0", "1", "2", "3"),
            output_path=Path("/tmp/arm4_candidate.json"),
            trace_path=Path("/tmp/arm4_candidate.pt"),
        )
        cand = qualifier.build_model_subprocess_argv(argv, role="candidate", **kwargs)
        ref = qualifier.build_model_subprocess_argv(argv, role="reference", **kwargs)
        for token in ("--ep-combine-codec", "mxfp4", "--prefill-dma-codec", "mxfp8-2x2", "--dp-ep-narrow-dma-mxfp8"):
            self.assertIn(token, cand)
            self.assertNotIn(token, ref)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for SA-extended DP-EP token envelopes across C=128/256/512/1024."""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import sys
import types
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PKG = REPO_ROOT / "hyperflare_recipes"
CONFIG_PATH = PKG / "recipes/deepseek41/config.py"
RECIPE_PATH = PKG / "recipes/deepseek41/recipe.py"
BOOTSTRAP_PATH = PKG / "recipes/deepseek41/bootstrap.py"
PACKED_PREFILL_PATH = PKG / "components/packed_prefill.py"


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_config_helpers() -> dict:
    src = CONFIG_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(CONFIG_PATH))
    keep_names = {
        "TEXT_GEOMETRY",
        "DRAFT_DEFAULT_TOP_K",
        "EP_NUM_BANKS",
        "EP_MAX_LOCAL_TOKENS",
        "DP_EP_VERIFY_TBO_MIN_TOKENS",
        "_MAX_SPLIT_VERIFY_RUNGS_PER_BATCH",
        "_SA_INTERMEDIATE_RUNG_MIN_DELTA",
        "_SA_DEMAND_ROWS_PER_LANE",
        "_SA_DEMAND_RUNG_BATCHES",
        "_align_up",
        "_narrow_aligned_midpoint",
        "_split_packed_shapes",
        "sa_extended_split_packed_shapes",
        "sa_demand_aligned_split_packed_shapes",
        "_ep_channel_bytes",
        "can_alias_draft_ep_collective",
        "dp_ep_collective_bytes",
    }
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id in keep_names for t in targets):
                nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in keep_names:
            nodes.append(node)
    ns: dict = {
        "Fraction": __import__("fractions").Fraction,
        "isqrt": __import__("math").isqrt,
        "math": __import__("math"),
        "mxfp8_packed_bytes": lambda rows, cols: rows * cols + rows * (cols // 32),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(CONFIG_PATH), "exec"), ns)
    return ns


def _load_recipe_and_bootstrap_methods(cfg_ns: dict) -> dict:
    rec_tree = ast.parse(RECIPE_PATH.read_text(encoding="utf-8"), filename=str(RECIPE_PATH))
    rec_names = {
        "_ep_token_envelopes",
        "effective_ep_slab_max_local_tokens",
        "effective_ep_tbo_slab_max_local_tokens",
        "effective_ep_tbo_hetero_recv_tokens",
        "effective_ep_max_local_tokens",
    }
    rec_nodes = []
    for node in rec_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "DeepSeek41Parameters":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in rec_names:
                    rec_nodes.append(item)

    boot_tree = ast.parse(BOOTSTRAP_PATH.read_text(encoding="utf-8"), filename=str(BOOTSTRAP_PATH))
    boot_names = {
        "resolved_split_drafts",
        "wide_split_packed_speculative_shapes",
        "emitted_packed_speculative_shapes",
        "decode_tokens",
    }
    boot_nodes = []
    for node in boot_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "PreparationConfig":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in boot_names:
                    # Strip @property decorator so we can invoke the exact method body directly.
                    cloned = ast.FunctionDef(
                        name=f"boot_{item.name}",
                        args=item.args,
                        body=item.body,
                        decorator_list=[],
                        returns=item.returns,
                    )
                    ast.fix_missing_locations(cloned)
                    boot_nodes.append(cloned)

    ns: dict = {
        "EP_MAX_LOCAL_TOKENS": cfg_ns["EP_MAX_LOCAL_TOKENS"],
        "DP_EP_VERIFY_TBO_MIN_TOKENS": cfg_ns["DP_EP_VERIFY_TBO_MIN_TOKENS"],
        "_split_packed_shapes": cfg_ns["_split_packed_shapes"],
        "_sa_extended_split_packed_shapes": cfg_ns["sa_extended_split_packed_shapes"],
        "_sa_demand_aligned_split_packed_shapes": cfg_ns["sa_demand_aligned_split_packed_shapes"],
        "__package__": "hyperflare_recipes.recipes.deepseek41",
    }
    exec(compile(ast.Module(body=rec_nodes + boot_nodes, type_ignores=[]), "envelopes.py", "exec"), ns)
    return ns


def _synthetic_packed_speculative_shapes(
    max_concurrency: int,
    max_width: int,
    token_capacity: int | None,
    _graph_budget: int,
) -> tuple[tuple[int, int], ...]:
    """Representative DP-EP batch ladder covering C=1..1024 (per-rank 1..256)."""
    buckets = [b for b in (1, 2, 4, 6, 8, 16, 32, 64, 128, 256) if b <= max_concurrency]
    if not buckets:
        return ()
    cap = token_capacity if token_capacity is not None else max_concurrency * max_width
    shapes = set()
    for batch in buckets:
        full = min(batch * max_width, cap)
        if full > batch:
            shapes.add((batch, full))
        half = min(batch * max(2, max_width // 2), cap)
        if half > batch:
            shapes.add((batch, half))
    return tuple(sorted(shapes))


class TestSaExtendedEpTokenEnvelopeStatic(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg_ns = _load_config_helpers()
        self.ns = _load_recipe_and_bootstrap_methods(self.cfg_ns)
        self.packed_prefill = _load_module("test_sa_ep_packed_prefill", PACKED_PREFILL_PATH)

        # Install minimal pure-stdlib stubs for the two lazy imports inside _ep_token_envelopes.
        self._saved_modules: dict[str, object] = {}
        stub_ignition = types.ModuleType("ignition")
        stub_components = types.ModuleType("ignition.components")
        stub_capacity = types.ModuleType("ignition.components.capacity")
        stub_capacity.packed_speculative_shapes = _synthetic_packed_speculative_shapes
        stub_capacity.request_capacity = lambda max_conc: max_conc

        stub_hr = types.ModuleType("hyperflare_recipes")
        stub_hr_comp = types.ModuleType("hyperflare_recipes.components")
        stub_hr_rec = types.ModuleType("hyperflare_recipes.recipes")
        stub_hr_ds = types.ModuleType("hyperflare_recipes.recipes.deepseek41")
        stub_hr_cfg = types.ModuleType("hyperflare_recipes.recipes.deepseek41.config")
        stub_hr_cfg.sa_extended_split_packed_shapes = self.cfg_ns["sa_extended_split_packed_shapes"]
        stub_hr_cfg.sa_demand_aligned_split_packed_shapes = self.cfg_ns[
            "sa_demand_aligned_split_packed_shapes"
        ]

        inject = {
            "ignition": stub_ignition,
            "ignition.components": stub_components,
            "ignition.components.capacity": stub_capacity,
            "hyperflare_recipes": stub_hr,
            "hyperflare_recipes.components": stub_hr_comp,
            "hyperflare_recipes.components.packed_prefill": self.packed_prefill,
            "hyperflare_recipes.recipes": stub_hr_rec,
            "hyperflare_recipes.recipes.deepseek41": stub_hr_ds,
            "hyperflare_recipes.recipes.deepseek41.config": stub_hr_cfg,
        }
        for key, mod in inject.items():
            if key in sys.modules:
                self._saved_modules[key] = sys.modules[key]
            sys.modules[key] = mod
        self._injected_keys = tuple(inject.keys())

    def tearDown(self) -> None:
        for key in self._injected_keys:
            if key in self._saved_modules:
                sys.modules[key] = self._saved_modules[key]
            else:
                sys.modules.pop(key, None)

    def _make_params(
        self,
        *,
        max_concurrency: int,
        draft_tokens: int,
        token_capacity: int | None,
        speculative_schedule: str,
        split_speculative_drafts: int,
        sa_extension_depth: int,
        prefill_chunk: int = 4096,
        dp_ep_prefill_tbo: bool = False,
        dp_ep_verify_tbo: bool = True,
        dp_ep_verify_tbo_min_tokens: int = 627,
        ep_hetero_recv_tokens: int = 0,
        overlap: bool = True,
    ):
        spec = types.SimpleNamespace(
            widths=tuple(range(1, draft_tokens + 2)),
            draft_tokens=draft_tokens,
            effective_token_capacity=lambda _mc: token_capacity,
            effective_graph_budget=lambda _mc: 64,
        )
        p = types.SimpleNamespace(
            dp_ep=True,
            max_concurrency=max_concurrency,
            prefill_chunk=prefill_chunk,
            packed_prefill=True,
            wide_packed_prefill=True,
            full_4k_packed_prefill=False,
            speculation=spec,
            speculative_schedule=speculative_schedule,
            split_speculative_drafts=split_speculative_drafts,
            sa_extension_depth=sa_extension_depth,
            dp_ep_prefill_tbo=dp_ep_prefill_tbo,
            dp_ep_verify_tbo=dp_ep_verify_tbo,
            dp_ep_verify_tbo_min_tokens=dp_ep_verify_tbo_min_tokens,
            ep_hetero_recv_tokens=ep_hetero_recv_tokens,
            stream_overlap=types.SimpleNamespace(enabled=overlap),
        )
        for name in (
            "_ep_token_envelopes",
            "effective_ep_slab_max_local_tokens",
            "effective_ep_tbo_slab_max_local_tokens",
            "effective_ep_tbo_hetero_recv_tokens",
            "effective_ep_max_local_tokens",
        ):
            setattr(p, name, types.MethodType(self.ns[name], p))
        return p

    def _bootstrap_decode_tokens(self, params) -> int:
        raw_shapes = _synthetic_packed_speculative_shapes(
            params.max_concurrency,
            max(params.speculation.widths),
            params.speculation.effective_token_capacity(params.max_concurrency),
            params.speculation.effective_graph_budget(params.max_concurrency),
        )
        cfg = types.SimpleNamespace(
            dspark=True,
            draft_tokens=max(params.speculation.widths) - 1,
            request_capacity=params.max_concurrency,
            packed_speculative_shapes=raw_shapes,
            speculative_token_capacity=params.speculation.effective_token_capacity(params.max_concurrency),
            speculative_schedule=params.speculative_schedule,
            split_speculative_drafts=params.split_speculative_drafts,
            sa_extension_depth=params.sa_extension_depth,
        )
        cfg.resolved_split_drafts = self.ns["boot_resolved_split_drafts"](cfg)
        cfg.wide_split_packed_speculative_shapes = self.ns["boot_wide_split_packed_speculative_shapes"](cfg)
        cfg.emitted_packed_speculative_shapes = self.ns["boot_emitted_packed_speculative_shapes"](cfg)
        return self.ns["boot_decode_tokens"](cfg)

    def test_c256_verify_tbo_clamps_manifest_and_sizes_tbo_slab(self) -> None:
        # C=256 fleet (64 lanes/rank), split drafts=5 + SA depth=10 over raw width=16 (cap=1024):
        # _split_packed_shapes truncates B=64 to 384 (< 627), then sa_extended_split_packed_shapes
        # re-extends B=64 to (64, 640) and (64, 1024) (>= 627 verify-TBO threshold).
        params = self._make_params(
            max_concurrency=64,
            draft_tokens=15,
            token_capacity=1024,
            speculative_schedule="split",
            split_speculative_drafts=5,
            sa_extension_depth=10,
            dp_ep_prefill_tbo=True,
            dp_ep_verify_tbo=True,
            dp_ep_verify_tbo_min_tokens=627,
        )
        _, decode_tokens, _ = params._ep_token_envelopes(4)
        self.assertEqual(decode_tokens, 1024)
        self.assertEqual(decode_tokens, self._bootstrap_decode_tokens(params))
        # Manifest ep_max_local_tokens MUST clamp to 626 so Helios never co-schedules
        # two-strip (64, 640)/(64, 1024) with single-strip peers in a heterogeneous wave.
        self.assertEqual(params.effective_ep_max_local_tokens(4), 626)

        # Without prefill TBO, verify TBO alone must still allocate a 512-token secondary TBO slab.
        params_verify_only = self._make_params(
            max_concurrency=64,
            draft_tokens=15,
            token_capacity=1024,
            speculative_schedule="split",
            split_speculative_drafts=5,
            sa_extension_depth=10,
            dp_ep_prefill_tbo=False,
            dp_ep_verify_tbo=True,
            dp_ep_verify_tbo_min_tokens=627,
        )
        self.assertEqual(params_verify_only.effective_ep_tbo_slab_max_local_tokens(4), 512)
        self.assertEqual(params_verify_only.effective_ep_max_local_tokens(4), 626)
        vram_with_tbo = self.cfg_ns["dp_ep_collective_bytes"](
            4,
            max_local_tokens=params_verify_only.effective_ep_slab_max_local_tokens(4),
            tbo_max_local_tokens=params_verify_only.effective_ep_tbo_slab_max_local_tokens(4),
        )
        vram_no_tbo = self.cfg_ns["dp_ep_collective_bytes"](
            4,
            max_local_tokens=params_verify_only.effective_ep_slab_max_local_tokens(4),
            tbo_max_local_tokens=0,
        )
        self.assertGreater(vram_with_tbo, vram_no_tbo)

    def test_c512_and_c1024_verify_tbo_slabs_cover_sa_extended_half_strips(self) -> None:
        # C=512 fleet (128 lanes/rank), draft_tokens=7, split=5, sa=10, cap=1024:
        # base split truncates B=128 to 768 (half-strip 384), SA re-extends to 1024 (half-strip 512).
        c512 = self._make_params(
            max_concurrency=128,
            draft_tokens=7,
            token_capacity=1024,
            speculative_schedule="split",
            split_speculative_drafts=5,
            sa_extension_depth=10,
            dp_ep_prefill_tbo=False,
            dp_ep_verify_tbo=True,
        )
        self.assertEqual(c512._ep_token_envelopes(4)[1], 1024)
        self.assertEqual(c512.effective_ep_tbo_slab_max_local_tokens(4), 512)
        self.assertEqual(c512.effective_ep_max_local_tokens(4), 626)

        # C=1024 fleet (256 lanes/rank), draft_tokens=7, split=5, sa=10, cap=2048:
        # base split truncates B=256 to 1536 (half-strip 768), SA re-extends to 2048 (half-strip 1024).
        c1024 = self._make_params(
            max_concurrency=256,
            draft_tokens=7,
            token_capacity=2048,
            speculative_schedule="split",
            split_speculative_drafts=5,
            sa_extension_depth=10,
            prefill_chunk=1024,
            dp_ep_prefill_tbo=True,
            dp_ep_verify_tbo=True,
        )
        self.assertEqual(c1024._ep_token_envelopes(4)[1], 2048)
        self.assertEqual(c1024.effective_ep_tbo_slab_max_local_tokens(4), 1024)
        self.assertEqual(c1024.effective_ep_slab_max_local_tokens(4), 1024)
        self.assertEqual(c1024.effective_ep_max_local_tokens(4), 626)

    def test_exact_parity_with_bootstrap_decode_tokens_across_sweep(self) -> None:
        for max_conc in (1, 16, 32, 64, 128, 256):
            for draft_tokens in (5, 7, 15):
                for token_cap in (None, 512, 1024, 2048):
                    for schedule in ("fused", "split", "both"):
                        for split_d in (0, 3, 5):
                            if split_d > draft_tokens:
                                continue
                            for sa_d in (0, 4, 10):
                                if schedule == "fused" and sa_d > 0:
                                    continue
                                if (split_d or draft_tokens) + sa_d > 15:
                                    continue
                                params = self._make_params(
                                    max_concurrency=max_conc,
                                    draft_tokens=draft_tokens,
                                    token_capacity=token_cap,
                                    speculative_schedule=schedule,
                                    split_speculative_drafts=split_d,
                                    sa_extension_depth=sa_d,
                                )
                                recipe_decode = params._ep_token_envelopes(4)[1]
                                boot_decode = self._bootstrap_decode_tokens(params)
                                self.assertEqual(
                                    recipe_decode,
                                    boot_decode,
                                    f"mismatch for mc={max_conc} d={draft_tokens} cap={token_cap} "
                                    f"sched={schedule} split_d={split_d} sa_d={sa_d}",
                                )

    def test_zero_regression_without_sa_and_empty_shapes_fallback(self) -> None:
        no_sa = self._make_params(
            max_concurrency=64,
            draft_tokens=15,
            token_capacity=1024,
            speculative_schedule="split",
            split_speculative_drafts=5,
            sa_extension_depth=0,
            dp_ep_prefill_tbo=False,
            dp_ep_verify_tbo=True,
        )
        self.assertEqual(no_sa._ep_token_envelopes(4)[1], 384)
        self.assertEqual(no_sa.effective_ep_tbo_slab_max_local_tokens(4), 0)

        # Empty packed_speculative_shapes still honors verify_width floor split_d + 1 + sa_d.
        orig = sys.modules["ignition.components.capacity"].packed_speculative_shapes
        sys.modules["ignition.components.capacity"].packed_speculative_shapes = lambda *a: ()
        try:
            empty_p = self._make_params(
                max_concurrency=1,
                draft_tokens=5,
                token_capacity=16,
                speculative_schedule="split",
                split_speculative_drafts=5,
                sa_extension_depth=10,
            )
            self.assertEqual(empty_p._ep_token_envelopes(4)[1], 16)
        finally:
            sys.modules["ignition.components.capacity"].packed_speculative_shapes = orig


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for shared DeepSeek-V4.1 MXFP4-CSF scale_scratch & export_zero_ranges."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import importlib.util
from math import prod
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPONENTS_WEIGHTS_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "weights.py"
DS41_WEIGHTS_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "weights.py"
DS41_DFLY2_WEIGHTS_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "dfly2_weights.py"
DS41_BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "bootstrap.py"
DS41_PRESETS_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "shadow_presets.py"


def _load_module_direct(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_class(tree: ast.Module, name: str) -> ast.ClassDef:
    return next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)


def _find_method(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
    return next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)


def _compile_method(source_path: Path, class_name: str, method_name: str, namespace: dict):
    src = source_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(source_path))
    cls_node = _find_class(tree, class_name)
    method_node = _find_method(cls_node, method_name)
    mod = ast.Module(body=[method_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(source_path), "exec"), namespace)
    return namespace[method_name]


class _FakeTensor:
    _next_storage = 1

    def __init__(self, shape: tuple[int, ...], *, dtype: str, device: str, storage_id: int | None = None, offset: int = 0):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        if storage_id is None:
            storage_id = _FakeTensor._next_storage
            _FakeTensor._next_storage += 1
        self.storage_id = storage_id
        self.offset = offset

    @property
    def nbytes(self) -> int:
        return prod(self.shape)

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            if step != 1 or start != 0:
                raise AssertionError(f"expected zero-offset contiguous prefix slice, got {item!r}")
            return _FakeTensor(
                (stop, *self.shape[1:]),
                dtype=self.dtype,
                device=self.device,
                storage_id=self.storage_id,
                offset=self.offset,
            )
        raise TypeError(f"unsupported slice {item!r}")


class TestDeepSeek41SharedScaleScratchStatic(unittest.TestCase):
    def setUp(self) -> None:
        self.retained_entries = 0
        self.allocated_tensors: list[_FakeTensor] = []

        @contextmanager
        def _retained_storage_context():
            self.retained_entries += 1
            yield

        def _aligned_range(interval, full, alignment):
            if interval is None:
                return 0, full
            first, last = interval
            assert first % alignment == 0 and last % alignment == 0
            return first, last

        fake_torch = ModuleType("torch")
        fake_torch.uint8 = "uint8"

        def _fake_empty(shape, *, dtype, device):
            tensor = _FakeTensor(shape, dtype=dtype, device=device)
            self.allocated_tensors.append(tensor)
            return tensor

        fake_torch.empty = _fake_empty
        self._orig_torch = sys.modules.get("torch")
        sys.modules["torch"] = fake_torch

        ns = {
            "_aligned_range": _aligned_range,
            "retained_storage_context": _retained_storage_context,
        }
        self.load_mxfp4_experts = _compile_method(
            COMPONENTS_WEIGHTS_PATH, "DirectWeightLoader", "load_mxfp4_experts", ns
        )

    def tearDown(self) -> None:
        if self._orig_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = self._orig_torch

    def _make_stub_loader(self, *, csf_prefixes: set[str]):
        calls: list[tuple[str, dict]] = []
        sources = {}
        for prefix in csf_prefixes:
            for proj in ("w3", "w1", "w2"):
                sources[f"{prefix}.{proj}.scale.mxfp4_csf_fixed"] = True
                sources[f"{prefix}.{proj}.scale.mxfp4_csf_exceptions"] = True

        class _Stub:
            device = "cuda:0"
            manifest = SimpleNamespace(compressed_scales=frozenset())
            _sources = sources

            def _require_open(self):
                pass

            def load_fp4_experts(self, prefixes, **kwargs):
                calls.append(("fp4", {"prefixes": prefixes, **kwargs}))
                return kwargs.get("scale_scratch")

            def load_mxfp4_csf_experts(self, prefixes, **kwargs):
                calls.append(("csf", {"prefixes": prefixes, **kwargs}))
                return kwargs.get("scale_scratch")

        return _Stub(), calls

    def test_k4_and_dspark_share_single_backing_pair_reclaiming_672_mib_per_rank(self) -> None:
        presets = _load_module_direct("ds41_shadow_presets_test", DS41_PRESETS_PATH)
        k4 = presets.ELASTIC_SHADOW_PRESETS["k4"]
        layer_counts = [96 + k for k in k4] + [32, 32, 32]
        max_count = max(layer_counts)
        self.assertEqual(max_count, 110)

        all_prefixes = [f"layers.{i}.ffn.experts.{e}" for i, cnt in enumerate(layer_counts) for e in range(cnt)]
        stub, calls = self._make_stub_loader(csf_prefixes=set(all_prefixes))
        scale_scratch: dict = {}

        for i, cnt in enumerate(layer_counts):
            prefixes = [f"layers.{i}.ffn.experts.{e}" for e in range(cnt)]
            received = self.load_mxfp4_experts(
                stub,
                prefixes,
                hidden_size=5120,
                intermediate_size=2304,
                scale_scratch=scale_scratch,
                scale_compression="csf",
                projection_names=("w3", "w1", "w2"),
                scale_name="scale",
                scale_scratch_experts=max_count,
            )
            self.assertEqual(received[0].shape, (cnt, 5120 // 32, 2 * 2304))
            self.assertEqual(received[1].shape, (cnt, 2304 // 32, 5120))
            self.assertEqual(received[0].offset, 0)
            self.assertEqual(received[1].offset, 0)

        # Exactly one backing pair allocated across all 40 target + 3 draft layers.
        self.assertEqual(len(scale_scratch), 1)
        self.assertEqual(self.retained_entries, 1)
        self.assertEqual(len(self.allocated_tensors), 2)
        backing_w13, backing_w2 = scale_scratch[(110, 5120, 2304)]
        for kind, payload in calls:
            self.assertEqual(kind, "csf")
            w13_slice, w2_slice = payload["scale_scratch"]
            self.assertEqual(w13_slice.storage_id, backing_w13.storage_id)
            self.assertEqual(w2_slice.storage_id, backing_w2.storage_id)

        # Verify exact byte savings against legacy per-count keying.
        bytes_per_expert = (5120 // 32) * (2 * 2304) + (2304 // 32) * 5120
        self.assertEqual(bytes_per_expert, 1_105_920)
        shared_bytes = sum(t.nbytes for t in self.allocated_tensors)
        distinct_counts = sorted(set(layer_counts))
        self.assertEqual(distinct_counts, [32, 96, 98, 100, 102, 104, 106, 110])
        legacy_bytes = sum(c * bytes_per_expert for c in distinct_counts)
        self.assertEqual(shared_bytes, 110 * bytes_per_expert)
        self.assertEqual(legacy_bytes, 748 * bytes_per_expert)
        saved_bytes = legacy_bytes - shared_bytes
        self.assertEqual(saved_bytes, 638 * bytes_per_expert)
        self.assertAlmostEqual(saved_bytes / (1 << 20), 672.890625, places=6)

    def test_legacy_default_without_scale_scratch_experts_preserves_per_count_keys(self) -> None:
        prefixes = ["l0.e0", "l0.e1", "draft.e0"]
        stub, _ = self._make_stub_loader(csf_prefixes=set(prefixes))
        scale_scratch: dict = {}
        first = self.load_mxfp4_experts(
            stub,
            ["l0.e0", "l0.e1"],
            hidden_size=128,
            intermediate_size=64,
            scale_scratch=scale_scratch,
            scale_compression="csf",
            projection_names=("w3", "w1", "w2"),
            scale_name="scale",
        )
        draft = self.load_mxfp4_experts(
            stub,
            ["draft.e0"],
            hidden_size=128,
            intermediate_size=64,
            scale_scratch=scale_scratch,
            scale_compression="csf",
            projection_names=("w3", "w1", "w2"),
            scale_name="scale",
        )
        self.assertEqual(set(scale_scratch.keys()), {(2, 128, 64), (1, 128, 64)})
        self.assertNotEqual(first[0].storage_id, draft[0].storage_id)

    def test_non_csf_checkpoint_allocates_zero_scratch_even_with_hint(self) -> None:
        stub, calls = self._make_stub_loader(csf_prefixes=set())
        scale_scratch: dict = {}
        self.load_mxfp4_experts(
            stub,
            ["l0.e0", "l0.e1"],
            hidden_size=128,
            intermediate_size=64,
            scale_scratch=scale_scratch,
            scale_compression=None,
            projection_names=("w3", "w1", "w2"),
            scale_name="scale",
            scale_scratch_experts=110,
        )
        self.assertEqual(scale_scratch, {})
        self.assertEqual(self.allocated_tensors, [])
        self.assertEqual(calls[0][0], "fp4")

    def test_invalid_scale_scratch_experts_fails_closed(self) -> None:
        stub, _ = self._make_stub_loader(csf_prefixes=set())
        for bad in (0, -4, True, False, "110", 1.5):
            with self.assertRaises(ValueError):
                self.load_mxfp4_experts(
                    stub,
                    ["l0.e0"],
                    hidden_size=128,
                    intermediate_size=64,
                    scale_scratch={},
                    scale_compression=None,
                    scale_scratch_experts=bad,
                )

    def test_max_expert_scale_scratch_count_covers_dp_ep_tp4_and_offload_modes(self) -> None:
        presets = _load_module_direct("ds41_shadow_presets_test2", DS41_PRESETS_PATH)

        def _ep_expert_indices(total, rank, world_size, layout):
            if layout == "interleaved":
                return tuple(range(rank, total, world_size))
            per = total // world_size
            return tuple(range(rank * per, (rank + 1) * per))

        ns = {"ep_expert_indices": _ep_expert_indices}
        max_count_fn = _compile_method(
            DS41_WEIGHTS_PATH, "DeepSeekWeightLoader", "_max_expert_scale_scratch_count", ns
        )
        buffers_fn = _compile_method(
            DS41_WEIGHTS_PATH, "DeepSeekWeightLoader", "expert_scale_scratch_buffers", {}
        )

        def _make_loader(**overrides):
            defaults = dict(
                config=SimpleNamespace(
                    text={"n_routed_experts": 384},
                    draft=SimpleNamespace(experts=128),
                ),
                shard=SimpleNamespace(rank=0, world_size=4),
                dp_ep=True,
                ep_expert_layout="interleaved",
                ep_shadow_experts=16,
                _ep_shadow_layer_budgets=presets.ELASTIC_SHADOW_PRESETS["k4"],
                dspark=True,
                trellismx_source=None,
                tiered_packer=None,
                share_expert_slabs=False,
                _expert_scale_scratch={},
            )
            defaults.update(overrides)
            return SimpleNamespace(**defaults)

        # k4 uses max(budgets)=14 even when ep_shadow_experts cap is 16 -> 96 + 14 = 110.
        k4_loader = _make_loader()
        self.assertEqual(max_count_fn(k4_loader, draft=False), 110)
        self.assertEqual(max_count_fn(k4_loader, draft=True), 110)

        # k8 max budget is 16 -> 96 + 16 = 112.
        k8_loader = _make_loader(_ep_shadow_layer_budgets=presets.ELASTIC_SHADOW_PRESETS["k8"])
        self.assertEqual(max_count_fn(k8_loader, draft=False), 112)
        self.assertEqual(max_count_fn(k8_loader, draft=True), 112)

        # Uniform ep_shadow_experts=4 (no per-layer budgets) -> 96 + 4 = 100.
        uniform_loader = _make_loader(ep_shadow_experts=4, _ep_shadow_layer_budgets=None)
        self.assertEqual(max_count_fn(uniform_loader, draft=False), 100)
        self.assertEqual(max_count_fn(uniform_loader, draft=True), 100)

        # Non-shadow DP-EP -> 96 (draft=32 shares target's 96).
        no_shadow_loader = _make_loader(ep_shadow_experts=0, _ep_shadow_layer_budgets=None)
        self.assertEqual(max_count_fn(no_shadow_loader, draft=False), 96)
        self.assertEqual(max_count_fn(no_shadow_loader, draft=True), 96)

        # TP4 (dp_ep=False) -> target=384, draft=128 shares 384.
        tp4_loader = _make_loader(dp_ep=False, ep_shadow_experts=0, _ep_shadow_layer_budgets=None)
        self.assertEqual(max_count_fn(tp4_loader, draft=False), 384)
        self.assertEqual(max_count_fn(tp4_loader, draft=True), 384)

        # Tiered offload / TrellisMX (target does not use scale_scratch): draft sizes to 128, not 384.
        offload_loader = _make_loader(
            dp_ep=False, ep_shadow_experts=0, _ep_shadow_layer_budgets=None, tiered_packer=object()
        )
        self.assertEqual(max_count_fn(offload_loader, draft=True), 128)
        tmx_loader = _make_loader(
            dp_ep=False, ep_shadow_experts=0, _ep_shadow_layer_budgets=None, trellismx_source=object()
        )
        self.assertEqual(max_count_fn(tmx_loader, draft=True), 128)

        # expert_scale_scratch_buffers deduplicates identical tensor objects while preserving order.
        a, b = object(), object()
        buf_loader = _make_loader(_expert_scale_scratch={(110, 5120, 2304): (a, b), (96, 5120, 2304): (a, b)})
        self.assertEqual(buffers_fn(buf_loader), (a, b))

    def test_deepseek41_weights_and_bootstrap_wiring_and_no_scales_expanded(self) -> None:
        w_src = DS41_WEIGHTS_PATH.read_text(encoding="utf-8")
        w_tree = ast.parse(w_src, filename=str(DS41_WEIGHTS_PATH))

        loader_cls = _find_class(w_tree, "DeepSeekWeightLoader")
        load_experts = _find_method(loader_cls, "load_experts")
        load_experts_src = ast.get_source_segment(w_src, load_experts) or ""
        self.assertIn("scale_scratch_experts=self._max_expert_scale_scratch_count(draft=draft)", load_experts_src)

        model_cls = _find_class(w_tree, "ModelWeights")
        model_src = ast.get_source_segment(w_src, model_cls) or ""
        self.assertIn("scale_scratch: tuple[torch.Tensor, ...] = ()", model_src)
        self.assertIn("expert_scale_scratch_buffers", model_src)
        self.assertIn("scale_scratch=self.scale_scratch", model_src)

        b_src = DS41_BOOTSTRAP_PATH.read_text(encoding="utf-8")
        self.assertIn('if getattr(weights, "scale_scratch", ()):', b_src)
        self.assertIn("disposable.append(weights.scale_scratch)", b_src)
        self.assertIn("*storage_ranges(disposable)", b_src)

        # DeepSeek-V4.1 never sets scales_expanded=True across layers, so every non-inline
        # CSF MoE call expands scales into scale_scratch before reading (safe to share & zero-range).
        ds41_dir = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41"
        for py_file in ds41_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            self.assertNotIn("scales_expanded", content, f"{py_file.name} references scales_expanded")
            self.assertNotIn("expand_scales", content, f"{py_file.name} references expand_scales")

    def test_dfly2_scale_scratch_exposed_and_merged_into_export_zero_ranges(self) -> None:
        dfly_src = DS41_DFLY2_WEIGHTS_PATH.read_text(encoding="utf-8")
        dfly_tree = ast.parse(dfly_src, filename=str(DS41_DFLY2_WEIGHTS_PATH))
        dfly_cls = _find_class(dfly_tree, "DFly2Weights")
        dfly_cls_src = ast.get_source_segment(dfly_src, dfly_cls) or ""
        self.assertIn("scale_scratch: tuple[torch.Tensor, ...] = ()", dfly_cls_src)
        self.assertIn("scale_scratch=scale_scratch_buffers", dfly_cls_src)
        # @weight_container must NOT include disposable scale_scratch (rebuild_manifest).
        wc_dec = next(
            d for d in dfly_cls.decorator_list
            if isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "weight_container"
        )
        wc_names = ast.literal_eval(wc_dec.args[0])
        self.assertNotIn("scale_scratch", wc_names)

        b_src = DS41_BOOTSTRAP_PATH.read_text(encoding="utf-8")
        self.assertIn('*getattr(dfly_weights, "scale_scratch", ())', b_src)

    def test_finalize_ep_runtimes_includes_aliased_owned_zero_tensors_without_breaking_legacy(self) -> None:
        b_src = DS41_BOOTSTRAP_PATH.read_text(encoding="utf-8")
        b_tree = ast.parse(b_src, filename=str(DS41_BOOTSTRAP_PATH))
        fn_node = next(
            node for node in b_tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_finalize_ep_runtimes"
        )
        syncs: list[object] = []
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(synchronize=lambda dev: syncs.append(dev)),
            distributed=SimpleNamespace(barrier=lambda group=None: None),
        )
        ns: dict[str, object] = {"torch": fake_torch}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(DS41_BOOTSTRAP_PATH), "exec"), ns)
        finalize = ns["_finalize_ep_runtimes"]

        owner = SimpleNamespace(
            is_aliased=False,
            slab_bytes=1024,
            resets=0,
            _owned_zero_tensors=[object()],
            zero_ranges=lambda: [(0x1000, 1024)],
        )
        owner.reset_state = lambda: setattr(owner, "resets", owner.resets + 1)

        # Legacy aliased mock without _owned_zero_tensors (matches test_deepseek41_dp_ep.py:1333).
        legacy_alias = SimpleNamespace(
            is_aliased=True,
            slab_bytes=512,
            resets=0,
            zero_ranges=lambda: [(0x2000, 512)],
        )
        legacy_alias.reset_state = lambda: setattr(legacy_alias, "resets", legacy_alias.resets + 1)

        # Fully aliased b12x runtime with empty _owned_zero_tensors -> contributes 0 ranges.
        full_alias = SimpleNamespace(
            is_aliased=True,
            slab_bytes=512,
            resets=0,
            _owned_zero_tensors=[],
            zero_ranges=lambda: (),
        )
        full_alias.reset_state = lambda: setattr(full_alias, "resets", full_alias.resets + 1)

        # Codec-mismatch aliased b12x runtime (e.g. BF16 prefill over MXFP8 base) with owned unaliased scratch.
        codec_alias = SimpleNamespace(
            is_aliased=True,
            slab_bytes=512,
            resets=0,
            _owned_zero_tensors=[object()],
            zero_ranges=lambda: [(0x1000, 1024), (0x3000, 80 << 20)],
        )
        codec_alias.reset_state = lambda: setattr(codec_alias, "resets", codec_alias.resets + 1)

        ep_rts, close_rts, slab_bytes, zero_ranges = finalize(
            owner, legacy_alias, full_alias, codec_alias, device="cpu", group=None,
        )
        self.assertEqual(ep_rts, (owner, legacy_alias, full_alias, codec_alias))
        self.assertEqual(close_rts, (codec_alias, full_alias, legacy_alias, owner))
        self.assertEqual(owner.resets, 1)
        self.assertEqual(legacy_alias.resets, 0)
        self.assertEqual(full_alias.resets, 0)
        self.assertEqual(codec_alias.resets, 0)
        self.assertEqual(slab_bytes, 1024)
        # Legacy alias skipped; codec_alias's unaliased 80 MiB scratch included; duplicate owner range deduplicated.
        self.assertEqual(zero_ranges, ((0x1000, 1024), (0x3000, 80 << 20)))
        self.assertEqual(syncs, ["cpu"])


if __name__ == "__main__":
    unittest.main()

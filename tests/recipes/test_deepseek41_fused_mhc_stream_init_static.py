# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for fused DeepSeek-V4.1 4-stream mHC initialization."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPES_DIR = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41"
MHC_INIT_PATH = RECIPES_DIR / "mhc_stream_init.py"
DECODER_PATH = RECIPES_DIR / "decoder.py"
DSPARK_PATH = RECIPES_DIR / "dspark.py"
DFLY2_PATH = RECIPES_DIR / "dfly2.py"


def _load_mhc_init():
    name = "deepseek41_mhc_stream_init_static_test"
    spec = importlib.util.spec_from_file_location(name, MHC_INIT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: str = "bfloat16",
        is_cuda: bool = True,
        device: str = "cuda:0",
        strides: tuple[int, ...] | None = None,
        contiguous: bool | None = None,
        data=None,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.device = device
        if strides is None:
            s = []
            acc = 1
            for d in reversed(self.shape):
                s.append(acc)
                acc *= max(d, 1)
            strides = tuple(reversed(s))
        self._strides = tuple(strides)
        self._contiguous = (
            contiguous
            if contiguous is not None
            else all(
                self._strides[i] == (1 if i == self.ndim - 1 else self._strides[i + 1] * max(self.shape[i + 1], 1))
                for i in range(self.ndim)
            )
        )
        self.data = data

    def stride(self, dim: int) -> int:
        return self._strides[dim]

    def is_contiguous(self) -> bool:
        return self._contiguous

    def __getitem__(self, item):
        if item == (slice(None), None, slice(None)):
            return _FakeExpanded3D(self.data, self.device)
        if item == (slice(None), 0):
            return _FakeColSlice(self.data, 0)
        raise TypeError(item)


class _FakeColSlice:
    def __init__(self, rows: list[list[float]], col: int):
        self.rows = rows
        self.col = col

    def fill_(self, value: float):
        for r in self.rows:
            r[self.col] = float(value)
        return self


class _FakeExpanded3D:
    def __init__(self, rows: list[list[float]], device: str):
        self.rows = rows
        self.device = device
        self.streams = 1

    def expand(self, _d0: int, streams: int, _d2: int):
        self.streams = streams
        return self

    def contiguous(self):
        data = [[list(r) for _ in range(self.streams)] for r in self.rows]
        h = len(self.rows[0]) if self.rows else 0
        return _FakeTensor((len(self.rows), self.streams, h), is_cuda=False, device=self.device, data=data)


class FusedMhcStreamInitStaticTest(unittest.TestCase):
    def test_grid_and_read_bytes_saved_contracts(self):
        mod = _load_mhc_init()
        self.assertEqual(mod.mhc_stream_init_grid(1, 5120), (1, 10))
        self.assertEqual(mod.mhc_stream_init_grid(1536, 5120), (1536, 10))
        self.assertEqual(mod.mhc_stream_init_grid(17, 513), (17, 2))
        for bad in (0, -1, True):
            with self.assertRaises(ValueError):
                mod.mhc_stream_init_grid(bad, 5120)
            with self.assertRaises(ValueError):
                mod.mhc_stream_init_grid(16, bad)
            with self.assertRaises(ValueError):
                mod.mhc_stream_init_grid(16, 5120, block_h=bad)

        # Direct: saves 3 * rows * hidden * 2 bytes (30 MiB at T=1024, 45 MiB at T=1536).
        self.assertEqual(mod.mhc_stream_init_read_bytes_saved(1024, 5120), 31_457_280)
        self.assertEqual(mod.mhc_stream_init_read_bytes_saved(1536, 5120), 47_185_920)
        # Indexed row-shard: also avoids index_select write+read (+2 passes -> 5 passes saved).
        self.assertEqual(mod.mhc_stream_init_read_bytes_saved(1024, 5120, indexed=True), 52_428_800)
        self.assertEqual(mod.mhc_stream_init_read_bytes_saved(0, 5120), 0)

    def test_can_fuse_guard_rejects_bad_layouts_and_accepts_valid_cuda_slices(self):
        mod = _load_mhc_init()
        fake_torch = types.SimpleNamespace(
            Tensor=_FakeTensor,
            bfloat16="bfloat16",
            float16="float16",
            float32="float32",
            int32="int32",
            int64="int64",
        )
        orig_torch, orig_triton, orig_tl = mod.torch, mod.triton, mod.tl
        try:
            mod.torch = fake_torch
            mod.triton = object()
            mod.tl = object()

            # Valid contiguous BF16 / FP16 / FP32 and row-sliced views.
            self.assertTrue(mod.can_fuse_mhc_stream_init(_FakeTensor((1, 5120))))
            self.assertTrue(mod.can_fuse_mhc_stream_init(_FakeTensor((1536, 5120), dtype="float16")))
            self.assertTrue(mod.can_fuse_mhc_stream_init(_FakeTensor((32, 5120), dtype="float32")))
            self.assertTrue(mod.can_fuse_mhc_stream_init(_FakeTensor((512, 5120), strides=(5120, 1))))
            self.assertTrue(mod.can_fuse_mhc_stream_init(_FakeTensor((64, 5120), strides=(5184, 1))))

            # Valid indexed gather (int64 and int32).
            emb = _FakeTensor((256, 5120))
            self.assertTrue(mod.can_fuse_mhc_stream_init(emb, _FakeTensor((64,), dtype="int64")))
            self.assertTrue(mod.can_fuse_mhc_stream_init(emb, _FakeTensor((64,), dtype="int32")))

            # Rejected embeddings: CPU, wrong ndim, bad dtype, empty, oversized hidden, bad strides.
            self.assertFalse(mod.can_fuse_mhc_stream_init(_FakeTensor((32, 5120), is_cuda=False, device="cpu")))
            self.assertFalse(mod.can_fuse_mhc_stream_init(_FakeTensor((32, 4, 5120))))
            self.assertFalse(mod.can_fuse_mhc_stream_init(_FakeTensor((32, 5120), dtype="int64")))
            self.assertFalse(mod.can_fuse_mhc_stream_init(_FakeTensor((0, 5120))))
            self.assertFalse(mod.can_fuse_mhc_stream_init(_FakeTensor((32, 0))))
            self.assertFalse(mod.can_fuse_mhc_stream_init(_FakeTensor((32, 65537))))
            self.assertFalse(mod.can_fuse_mhc_stream_init(_FakeTensor((1, 5120), strides=(0, 1))))
            self.assertFalse(mod.can_fuse_mhc_stream_init(_FakeTensor((32, 5120), strides=(10240, 2))))

            # Rejected row_indices: CPU, different GPU, non-1D, empty, non-contiguous, float dtype.
            self.assertFalse(mod.can_fuse_mhc_stream_init(emb, _FakeTensor((64,), dtype="int64", is_cuda=False, device="cpu")))
            self.assertFalse(mod.can_fuse_mhc_stream_init(emb, _FakeTensor((64,), dtype="int64", device="cuda:1")))
            self.assertFalse(mod.can_fuse_mhc_stream_init(emb, _FakeTensor((8, 8), dtype="int64")))
            self.assertFalse(mod.can_fuse_mhc_stream_init(emb, _FakeTensor((0,), dtype="int64")))
            self.assertFalse(mod.can_fuse_mhc_stream_init(emb, _FakeTensor((64,), dtype="int64", strides=(2,), contiguous=False)))
            self.assertFalse(mod.can_fuse_mhc_stream_init(emb, _FakeTensor((64,), dtype="float32")))
        finally:
            mod.torch, mod.triton, mod.tl = orig_torch, orig_triton, orig_tl

    def test_triton_kernel_and_dispatch_contract(self):
        src = MHC_INIT_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(MHC_INIT_PATH))

        kernel_fn = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_init_mhc_streams_kernel"
        )
        dec_src = "\n".join(ast.get_source_segment(src, d) or "" for d in kernel_fn.decorator_list)
        self.assertIn("triton.jit", dec_src)
        self.assertIn("do_not_specialize", dec_src)
        self.assertIn("emb_row_stride", dec_src)
        self.assertIn("src_rows", dec_src)

        kernel_src = ast.get_source_segment(src, kernel_fn) or ""
        self.assertIn("gdc_wait", kernel_src)
        self.assertIn("gdc_launch_dependents", kernel_src)
        # Single load of Embedding, four stores to Residual, one store to PreMix.
        self.assertEqual(kernel_src.count("tl.load(Embedding"), 1)
        self.assertEqual(kernel_src.count("tl.store(dst_base"), 4)
        self.assertEqual(kernel_src.count("tl.store(PreMix"), 1)
        self.assertIn("if col_block == 0:", kernel_src)

        init_fn = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "init_mhc_streams"
        )
        init_src = ast.get_source_segment(src, init_fn) or ""
        self.assertIn("torch.library.wrap_triton(_init_mhc_streams_kernel)", init_src)
        self.assertIn("torch.index_select", init_src)
        self.assertIn(".expand(-1, MHC_STREAMS, -1).contiguous()", init_src)

    def test_call_sites_wired_in_decoder_dspark_and_dfly2(self):
        specs = [
            (DECODER_PATH, "PreparedDecoder", 6),
            (DSPARK_PATH, "PreparedDraft", 1),
            (DFLY2_PATH, "PreparedDFly2Draft", 1),
        ]
        for path, cls_name, expected_calls in specs:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
            call_fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
            calls = [
                n for n in ast.walk(call_fn)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "init_mhc_streams"
            ]
            self.assertEqual(len(calls), expected_calls, msg=f"{path.name}::{cls_name}.__call__")
            call_src = ast.get_source_segment(src, call_fn) or ""
            self.assertNotIn(".expand(-1, 4, -1)", call_src, msg=f"stale expand in {path.name}")
            self.assertNotIn("pre_mix[:, 0].fill_", call_src, msg=f"stale pre_mix fill in {path.name}")

    def test_eager_fallback_exact_parity_with_fake_tensors(self):
        mod = _load_mhc_init()

        def _zeros(shape, dtype=None, device=None):
            return _FakeTensor(
                shape,
                dtype=str(dtype),
                is_cuda=False,
                device=str(device),
                data=[[0.0] * shape[1] for _ in range(shape[0])],
            )

        def _index_select(tensor, dim, indices):
            assert dim == 0
            picked = [tensor.data[i] for i in indices.data]
            return _FakeTensor((len(picked), tensor.shape[1]), is_cuda=False, device=tensor.device, data=picked)

        fake_torch = types.SimpleNamespace(
            Tensor=_FakeTensor,
            float32="float32",
            zeros=_zeros,
            index_select=_index_select,
        )
        orig_torch, orig_triton, orig_tl = mod.torch, mod.triton, mod.tl
        try:
            mod.torch = fake_torch
            mod.triton = None
            mod.tl = None

            emb = _FakeTensor(
                (3, 4),
                is_cuda=False,
                device="cpu",
                data=[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
            )
            res, pm = mod.init_mhc_streams(emb)
            self.assertEqual(res.shape, (3, 4, 4))
            self.assertEqual(pm.shape, (3, 4))
            for r in range(3):
                for s in range(4):
                    self.assertEqual(res.data[r][s], emb.data[r])
                self.assertEqual(pm.data[r], [1.0, 0.0, 0.0, 0.0])

            idx = _FakeTensor((4,), dtype="int64", is_cuda=False, device="cpu", data=[2, 0, 2, 1])
            res_i, pm_i = mod.init_mhc_streams(emb, row_indices=idx)
            self.assertEqual(res_i.shape, (4, 4, 4))
            for r, src_r in enumerate(idx.data):
                for s in range(4):
                    self.assertEqual(res_i.data[r][s], emb.data[src_r])
                self.assertEqual(pm_i.data[r], [1.0, 0.0, 0.0, 0.0])
        finally:
            mod.torch, mod.triton, mod.tl = orig_torch, orig_triton, orig_tl


if __name__ == "__main__":
    unittest.main()

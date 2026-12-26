# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for chunked sample_indices gathering in _normalized_head."""

from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
HEAD_COLLAPSE_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "head_collapse.py"
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"


def _load_head_collapse():
    name = "deepseek41_head_collapse_gather_test"
    spec = importlib.util.spec_from_file_location(name, HEAD_COLLAPSE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _extract_normalized_head(extra_globals: dict):
    tree = ast.parse(DECODER_PATH.read_text(encoding="utf-8"), filename=str(DECODER_PATH))
    fn = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_normalized_head"
    )
    mod = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = dict(extra_globals)
    exec(compile(mod, str(DECODER_PATH), "exec"), ns)
    return ns["_normalized_head"]


class _FakeIdx:
    def __init__(self, indices: list[int]):
        self.indices = list(indices)
        self.shape = (len(self.indices),)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return _FakeIdx(self.indices[item])
        raise TypeError(item)


class _Fake2D:
    def __init__(self, rows: list[list[float]]):
        self.rows = [list(r) for r in rows]
        self.shape = (len(self.rows), len(self.rows[0]) if self.rows else 0)
        self.device = "cpu"

    def __getitem__(self, item):
        if isinstance(item, _FakeIdx):
            return _Fake2D([self.rows[i] for i in item.indices])
        if isinstance(item, slice):
            return _Fake2D(self.rows[item])
        if isinstance(item, tuple) and len(item) == 3 and item[2] is None:
            return self
        raise TypeError(item)

    def __setitem__(self, item, value):
        assert isinstance(item, slice)
        self.rows[item] = [list(r) for r in value.rows]

    def bfloat16(self):
        return _Fake2D([[round(v, 5) for v in r] for r in self.rows])


class _Fake3D:
    def __init__(self, rows: list[list[list[float]]], *, gather_sizes: list[int] | None = None):
        self.rows = [[list(s) for s in r] for r in rows]
        self.shape = (
            len(self.rows),
            len(self.rows[0]) if self.rows else 0,
            len(self.rows[0][0]) if self.rows and self.rows[0] else 0,
        )
        self.device = "cpu"
        self.gather_sizes = gather_sizes

    def __getitem__(self, item):
        if isinstance(item, _FakeIdx):
            if self.gather_sizes is not None:
                self.gather_sizes.append(len(item.indices))
            return _Fake3D([self.rows[i] for i in item.indices])
        if isinstance(item, slice):
            sliced = self.rows[item]
            if self.gather_sizes is not None:
                self.gather_sizes.append(len(sliced))
            return _Fake3D(sliced)
        raise TypeError(item)

    def float(self):
        return self

    def __mul__(self, mix: _Fake2D):
        assert len(self.rows) == len(mix.rows)
        out = []
        for r, m in zip(self.rows, mix.rows):
            out.append([[v * m[a] for v in r[a]] for a in range(len(r))])
        return _Fake3D(out)

    def sum(self, dim: int):
        assert dim == 1
        out = []
        for r in self.rows:
            width = len(r[0]) if r else 0
            out.append([sum(r[a][c] for a in range(len(r))) for c in range(width)])
        return _Fake2D(out)


def _fake_normalize(src: _Fake2D, weight: list[float], dst: _Fake2D, eps: float):
    rows = []
    for r in src.rows:
        mean_sq = sum(v * v for v in r) / len(r)
        inv = 1.0 / math.sqrt(mean_sq + eps)
        rows.append([round(v * inv * w, 5) for v, w in zip(r, weight)])
    dst.rows[:] = rows


class ChunkedNormalizedHeadGatherStaticTest(unittest.TestCase):
    def test_gather_temp_bytes_savings_at_wide_verify_geometries(self):
        hc = _load_head_collapse()
        hidden = 5120
        # S=1024 eager gather = 40 MiB, chunked = 10 MiB (-30 MiB).
        self.assertEqual(hc.head_collapse_gather_temp_bytes(1024, hidden), 41_943_040)
        self.assertEqual(
            hc.head_collapse_gather_temp_bytes(1024, hidden, chunk_rows=hc.HEAD_COLLAPSE_CHUNK_ROWS),
            10_485_760,
        )
        # S=1536 eager gather = 60 MiB, chunked = 10 MiB (-50 MiB).
        self.assertEqual(hc.head_collapse_gather_temp_bytes(1536, hidden), 62_914_560)
        self.assertEqual(
            hc.head_collapse_gather_temp_bytes(1536, hidden, chunk_rows=hc.HEAD_COLLAPSE_CHUNK_ROWS),
            10_485_760,
        )
        self.assertEqual(hc.head_collapse_gather_temp_bytes(0, hidden, chunk_rows=256), 0)

    def test_normalized_head_chunks_sample_indices_gather_with_exact_parity(self):
        hc = _load_head_collapse()
        fake_torch = types.SimpleNamespace(
            bfloat16="bf16",
            empty=lambda shape, dtype=None, device=None: _Fake2D([[0.0] * shape[1] for _ in range(shape[0])]),
            empty_like=lambda t: _Fake2D([[0.0] * t.shape[1] for _ in range(t.shape[0])]),
        )
        norm_head = _extract_normalized_head({
            "torch": fake_torch,
            "HEAD_COLLAPSE_CHUNK_ROWS": hc.HEAD_COLLAPSE_CHUNK_ROWS,
            "collapse_chunk_bounds": hc.collapse_chunk_bounds,
            "normalize": _fake_normalize,
        })

        src_rows = 31
        width = 4
        base_res_data = [
            [[((r * 7 + a * 3 + c + 1) % 13 - 6) * 0.25 for c in range(width)] for a in range(4)]
            for r in range(src_rows)
        ]
        base_mix_data = [[0.1 * (a + 1) + 0.01 * r for a in range(4)] for r in range(src_rows)]
        weight = [0.9, 1.1, 0.8, 1.2]

        for n_samples in (0, 1, 255, 256, 257, 513, 1024):
            gather_sizes: list[int] = []
            res = _Fake3D(base_res_data, gather_sizes=gather_sizes)
            mix = _Fake2D(base_mix_data)
            # Non-monotonic repeated indices covering all source rows.
            idx = _FakeIdx([(i * 11 + 5) % src_rows for i in range(n_samples)])
            actual = norm_head(res, mix, weight, 1e-6, sample_indices=idx)

            # Reference: eager gather + direct non-indexed _normalized_head.
            eager_res = _Fake3D([base_res_data[i] for i in idx.indices])
            eager_mix = _Fake2D([base_mix_data[i] for i in idx.indices])
            expected = norm_head(eager_res, eager_mix, weight, 1e-6)
            self.assertEqual(actual.rows, expected.rows, msg=f"parity mismatch at n_samples={n_samples}")
            if n_samples > 0:
                self.assertLessEqual(
                    max(gather_sizes),
                    hc.HEAD_COLLAPSE_CHUNK_ROWS,
                    msg=f"gather tile exceeded 256 at n_samples={n_samples}: {gather_sizes}",
                )
                self.assertEqual(sum(gather_sizes), n_samples)

    def test_prepared_decoder_call_forwards_sample_indices_without_eager_residual_gather(self):
        src = DECODER_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(DECODER_PATH))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PreparedDecoder")
        call_fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
        norm_calls = [
            node for node in ast.walk(call_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_normalized_head"
        ]
        self.assertEqual(len(norm_calls), 1)
        norm_call = norm_calls[0]
        # Verify residual[samples] / pre_mix[samples] is no longer eagerly evaluated as positional args.
        for arg in norm_call.args[:2]:
            self.assertIsInstance(arg, ast.Name, msg="expected direct residual/pre_mix without eager gather")
        kw_names = {kw.arg for kw in norm_call.keywords}
        self.assertIn("sample_indices", kw_names)


if __name__ == "__main__":
    unittest.main()

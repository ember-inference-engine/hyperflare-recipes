# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static and reference tests for fused DSpark context slot computation."""

from __future__ import annotations

import ast
from pathlib import Path
import random
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
DSPARK_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "dspark.py"


def _extract_functions(names: tuple[str, ...], extra_globals: dict) -> dict:
    src = DSPARK_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(DSPARK_PATH))
    selected = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = dict(extra_globals)
    exec(compile(mod, str(DSPARK_PATH), "exec"), ns)
    return ns


class _Fake1D:
    def __init__(
        self,
        values: list[int],
        *,
        dtype: str = "int64",
        is_cuda: bool = True,
        device: str = "cuda:0",
        stride0: int = 1,
        contiguous: bool = True,
        ndim: int = 1,
    ):
        self.values = list(values)
        self.shape = (len(self.values),) if ndim == 1 else (len(self.values), 1)
        self.ndim = ndim
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.device = device
        self._stride0 = stride0
        self._contiguous = contiguous

    def stride(self, dim: int) -> int:
        assert dim == 0
        return self._stride0

    def is_contiguous(self) -> bool:
        return self._contiguous


def _eager_oracle(positions, requests, starts, counts, state_rows):
    out = []
    for pos, req in zip(positions, requests):
        start = starts[req]
        count = counts[req]
        offset = pos - start
        min_offset = max(count - 128, 0)
        live = (pos >= 0) and (offset < count) and (offset >= min_offset)
        out.append(state_rows[req] * 128 + (pos % 128) if live else -1)
    return out


def _kernel_oracle(positions, requests, starts, counts, state_rows):
    n_req = len(starts)
    out = []
    for pos, raw_req in zip(positions, requests):
        if pos < 0:
            out.append(-1)
            continue
        req = raw_req + n_req if raw_req < 0 else raw_req
        req = min(max(req, 0), n_req - 1)
        start = starts[req]
        count = counts[req]
        offset = pos - start
        min_offset = max(count - 128, 0)
        live = (offset < count) and (offset >= min_offset)
        out.append(state_rows[req] * 128 + (pos & 127) if live else -1)
    return out


class DSparkContextSlotsStaticTest(unittest.TestCase):
    def test_guard_accepts_valid_cuda_inputs_and_rejects_bad_layouts(self):
        fake_torch = types.SimpleNamespace(
            Tensor=_Fake1D,
            int32="int32",
            int64="int64",
            float32="float32",
        )
        ns = _extract_functions(("_can_fuse_dspark_context_slots",), {"torch": fake_torch})
        can_fuse = ns["_can_fuse_dspark_context_slots"]

        pos = _Fake1D([0, 1, 2, -1], dtype="int32")
        req = _Fake1D([0, 0, 1, 1], dtype="int32")
        starts = _Fake1D([0, 10], dtype="int32")
        counts = _Fake1D([2, 1], dtype="int32")
        state_rows = _Fake1D([3, 7], dtype="int64")

        self.assertTrue(can_fuse(pos, req, starts, counts, state_rows))
        self.assertTrue(
            can_fuse(
                _Fake1D([5], dtype="int64"),
                _Fake1D([0], dtype="int64"),
                _Fake1D([0], dtype="int64"),
                _Fake1D([6], dtype="int64"),
                _Fake1D([1], dtype="int64"),
            )
        )

        # Reject CPU, mismatched devices, wrong ndim, non-contiguous, bad stride, wrong dtypes, mismatched lengths.
        self.assertFalse(can_fuse(_Fake1D([0], is_cuda=False, device="cpu"), req, starts, counts, state_rows))
        self.assertFalse(can_fuse(pos, _Fake1D([0, 0, 1, 1], device="cuda:1"), starts, counts, state_rows))
        self.assertFalse(can_fuse(_Fake1D([0, 1, 2, -1], ndim=2), req, starts, counts, state_rows))
        self.assertFalse(can_fuse(_Fake1D([0, 1, 2, -1], contiguous=False), req, starts, counts, state_rows))
        self.assertFalse(can_fuse(_Fake1D([0, 1, 2, -1], stride0=2), req, starts, counts, state_rows))
        self.assertFalse(can_fuse(pos, req, starts, counts, _Fake1D([3, 7], dtype="int32")))
        self.assertFalse(can_fuse(_Fake1D([0, 1, 2, -1], dtype="float32"), req, starts, counts, state_rows))
        self.assertFalse(can_fuse(_Fake1D([]), _Fake1D([]), starts, counts, state_rows))
        self.assertFalse(can_fuse(pos, _Fake1D([0, 0, 1]), starts, counts, state_rows))
        self.assertFalse(can_fuse(pos, req, _Fake1D([]), _Fake1D([]), _Fake1D([])))
        self.assertFalse(can_fuse(pos, req, starts, _Fake1D([2]), state_rows))
        self.assertFalse(can_fuse(pos, req, starts, counts, _Fake1D([3])))

    def test_kernel_oracle_matches_eager_across_boundaries_and_random_batches(self):
        # Edge cases: pos < 0, count == 0, negative count, count == 128, count > 128 (ring wrap),
        # exact window boundary offset == count - 128 and offset == count - 129, offset == count.
        positions = [-1, 0, 127, 128, 129, 255, 256, 99, 100, 171, 172, 299, 300, 500]
        requests = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2]
        starts = [0, 100, 500]
        counts = [200, 200, 0]
        state_rows = [5, 11, 19]
        self.assertEqual(
            _kernel_oracle(positions, requests, starts, counts, state_rows),
            _eager_oracle(positions, requests, starts, counts, state_rows),
        )

        rng = random.Random(2026)
        for _ in range(50):
            n_req = rng.randint(1, 32)
            n_tok = rng.randint(1, 512)
            starts_r = [rng.randint(0, 100_000) for _ in range(n_req)]
            counts_r = [rng.choice([-2, 0, 1, 6, 127, 128, 129, 256, rng.randint(0, 400)]) for _ in range(n_req)]
            state_r = [rng.randint(0, 4096) for _ in range(n_req)]
            req_r = [rng.randint(0, n_req - 1) for _ in range(n_tok)]
            pos_r = []
            for r in req_r:
                if rng.random() < 0.25:
                    pos_r.append(-1)
                else:
                    pos_r.append(starts_r[r] + rng.randint(-2, max(counts_r[r], 0) + 5))
            self.assertEqual(
                _kernel_oracle(pos_r, req_r, starts_r, counts_r, state_r),
                _eager_oracle(pos_r, req_r, starts_r, counts_r, state_r),
            )

    def test_kernel_contract_and_all_three_prepared_context_paths_wired(self):
        src = DSPARK_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(DSPARK_PATH))

        kernel_fn = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_dspark_context_slots_kernel"
        )
        dec_src = "\n".join(ast.get_source_segment(src, d) or "" for d in kernel_fn.decorator_list)
        self.assertIn("triton.jit", dec_src)
        self.assertIn("do_not_specialize", dec_src)
        self.assertIn("n_tokens", dec_src)
        self.assertIn("n_requests", dec_src)

        k_src = ast.get_source_segment(src, kernel_fn) or ""
        self.assertIn("gdc_wait", k_src)
        self.assertIn("gdc_launch_dependents", k_src)
        self.assertIn("in_live_pos", k_src)
        self.assertIn("(pos & 127)", k_src)

        helper_fn = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_compute_dspark_context_slots"
        )
        h_src = ast.get_source_segment(src, helper_fn) or ""
        self.assertIn("torch.library.wrap_triton(_dspark_context_slots_kernel)", h_src)
        self.assertIn("positions % 128", h_src)  # eager fallback preserved

        ctx_cls = next(
            n for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "PreparedContext"
        )
        for method_name in ("commit_prepared_main", "commit_prepared", "__call__"):
            fn = next(n for n in ctx_cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
            m_src = ast.get_source_segment(src, fn) or ""
            self.assertIn("_compute_dspark_context_slots(", m_src, msg=f"PreparedContext.{method_name}")
            self.assertNotIn("m.state_rows[m.requests]", m_src, msg=f"stale eager slots in {method_name}")


if __name__ == "__main__":
    unittest.main()

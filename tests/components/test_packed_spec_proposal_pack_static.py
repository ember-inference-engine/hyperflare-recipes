# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static and reference tests for fused proposal tensor slice/pad packing."""

from __future__ import annotations

import ast
from pathlib import Path
import random
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKED_SPEC_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "packed_speculation.py"


def _extract_symbols(names: tuple[str, ...], extra_globals: dict) -> dict:
    src = PACKED_SPEC_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(PACKED_SPEC_PATH))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in names for t in targets):
                selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = dict(extra_globals)
    exec(compile(mod, str(PACKED_SPEC_PATH), "exec"), ns)
    return ns


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: str,
        is_cuda: bool = True,
        device: str = "cuda:0",
        strides: tuple[int, ...] | None = None,
        contiguous: bool | None = None,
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

    def stride(self, dim: int) -> int:
        return self._strides[dim]

    def is_contiguous(self) -> bool:
        return self._contiguous


def _oracle_pack(active, admitted, cand, draft, valid, conf, dst_w: int, dst_d: int):
    act_out = [a and b for a, b in zip(active, admitted)]

    def _fit(rows, dst_cols, zero):
        out = []
        for r in rows:
            if len(r) >= dst_cols:
                out.append(list(r[:dst_cols]))
            else:
                out.append(list(r) + [zero] * (dst_cols - len(r)))
        return out

    return (
        act_out,
        _fit(cand, dst_w, 0),
        _fit(draft, dst_d, 0),
        _fit(valid, dst_d, False),
        _fit(conf, dst_d, 0.0),
    )


class PackedSpecProposalPackStaticTest(unittest.TestCase):
    def test_guard_accepts_valid_slice_and_pad_geometries_and_rejects_bad_layouts(self):
        fake_torch = types.SimpleNamespace(
            Tensor=_FakeTensor,
            bool="bool",
            int32="int32",
            int64="int64",
            float32="float32",
        )
        ns = _extract_symbols(
            ("_PACK_PROPOSAL_MAX_W", "_PACK_PROPOSAL_MAX_D", "_can_fuse_pack_proposal_tensors"),
            {"torch": fake_torch},
        )
        can_fuse = ns["_can_fuse_pack_proposal_tensors"]

        act = _FakeTensor((32,), dtype="bool")
        adm = _FakeTensor((32,), dtype="bool")
        # Slice case: wider SplitProposalStorage (width=16, depth=15) with pre-sliced confidence (depth=5) sliced to eff_w=6, eff_d=5.
        cand = _FakeTensor((32, 16), dtype="int64")
        draft = _FakeTensor((32, 15), dtype="int64")
        valid = _FakeTensor((32, 15), dtype="bool")
        conf = _FakeTensor((32, 5), dtype="float32", strides=(15, 1), contiguous=False)
        self.assertTrue(can_fuse(act, adm, cand, draft, valid, conf, dst_w=6, dst_d=5, allow_fuse=True))

        # Pad case: source width=4, depth=3 padded to target width=6, depth=5.
        self.assertTrue(
            can_fuse(
                act,
                adm,
                _FakeTensor((32, 4), dtype="int64"),
                _FakeTensor((32, 3), dtype="int64"),
                _FakeTensor((32, 3), dtype="bool"),
                _FakeTensor((32, 3), dtype="float32"),
                dst_w=6,
                dst_d=5,
                allow_fuse=True,
            )
        )
        # Single-row batch=1 and depth=0 (width=1).
        self.assertTrue(
            can_fuse(
                _FakeTensor((1,), dtype="bool"),
                _FakeTensor((1,), dtype="bool"),
                _FakeTensor((1, 1), dtype="int64"),
                _FakeTensor((1, 0), dtype="int64"),
                _FakeTensor((1, 0), dtype="bool"),
                _FakeTensor((1, 0), dtype="float32"),
                dst_w=1,
                dst_d=0,
                allow_fuse=True,
            )
        )

        # Reject allow_fuse=False, CPU, mismatched device, wrong dtype, oversized width/depth, bad strides.
        self.assertFalse(can_fuse(act, adm, cand, draft, valid, conf, dst_w=6, dst_d=5, allow_fuse=False))
        self.assertFalse(
            can_fuse(_FakeTensor((32,), dtype="bool", is_cuda=False, device="cpu"), adm, cand, draft, valid, conf, dst_w=6, dst_d=5, allow_fuse=True)
        )
        self.assertFalse(
            can_fuse(act, _FakeTensor((32,), dtype="bool", device="cuda:1"), cand, draft, valid, conf, dst_w=6, dst_d=5, allow_fuse=True)
        )
        self.assertFalse(
            can_fuse(act, adm, _FakeTensor((32, 16), dtype="int32"), draft, valid, conf, dst_w=6, dst_d=5, allow_fuse=True)
        )
        self.assertFalse(
            can_fuse(act, adm, cand, draft, valid, _FakeTensor((32, 15), dtype="float16"), dst_w=6, dst_d=5, allow_fuse=True)
        )
        self.assertFalse(can_fuse(act, adm, cand, draft, valid, conf, dst_w=33, dst_d=5, allow_fuse=True))
        self.assertFalse(can_fuse(act, adm, cand, draft, valid, conf, dst_w=6, dst_d=33, allow_fuse=True))
        self.assertFalse(
            can_fuse(act, adm, _FakeTensor((32, 16), dtype="int64", strides=(32, 2)), draft, valid, conf, dst_w=6, dst_d=5, allow_fuse=True)
        )
        self.assertFalse(
            can_fuse(act, adm, _FakeTensor((32, 16), dtype="int64", strides=(8, 1)), draft, valid, conf, dst_w=6, dst_d=5, allow_fuse=True)
        )
        self.assertFalse(
            can_fuse(act, adm, cand, draft, _FakeTensor((32, 14), dtype="bool"), conf, dst_w=6, dst_d=5, allow_fuse=True)
        )

    def test_kernel_contract_and_both_round_call_sites_wired(self):
        src = PACKED_SPEC_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(PACKED_SPEC_PATH))

        kernel_fn = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_pack_proposal_tensors_kernel"
        )
        dec_src = "\n".join(ast.get_source_segment(src, d) or "" for d in kernel_fn.decorator_list)
        self.assertIn("triton.jit", dec_src)
        self.assertIn("do_not_specialize", dec_src)
        for stride_name in ("cand_stride", "draft_stride", "valid_stride", "conf_stride"):
            self.assertIn(stride_name, dec_src)

        k_src = ast.get_source_segment(src, kernel_fn) or ""
        self.assertIn("gdc_wait", k_src)
        self.assertIn("gdc_launch_dependents", k_src)
        self.assertIn("row.to(tl.int64)", k_src)
        for flag in ("COPY_CAND", "COPY_DRAFTS", "COPY_VALID", "COPY_CONF"):
            self.assertIn(f"if {flag}:", k_src)

        helper_fn = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_pack_proposal_tensors"
        )
        h_src = ast.get_source_segment(src, helper_fn) or ""
        self.assertIn("torch.library.wrap_triton(_pack_proposal_tensors_kernel)", h_src)
        self.assertIn("if not (copy_cand or copy_drafts or copy_valid or copy_conf):", h_src)

        for cls_name in ("PreparedPackedSpeculativeRound", "PreparedSplitVerifyRound"):
            cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
            call_fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
            call_src = ast.get_source_segment(src, call_fn) or ""
            self.assertIn("_pack_proposal_tensors(", call_src, msg=f"{cls_name}.__call__")

        # Confirm _split_verify_sa_grant_kernel preserves its SA grant operands
        # (including folded PR #39's SrcCandidates/SrcDrafts fusion inputs).
        sa_fn = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_split_verify_sa_grant_kernel"
        )
        sa_args = [a.arg for a in sa_fn.args.args]
        self.assertEqual(sa_args[:5], [
            "Admitted", "PrefixLimits", "QueryLengths", "SaDrafts", "SaLens",
        ])
        for required in ("SrcCandidates", "SrcDrafts", "OutCandidates", "OutDrafts", "OutValid"):
            self.assertIn(required, sa_args)

    def test_slice_and_pad_reference_oracle_parity(self):
        rng = random.Random(2026)
        for src_w, dst_w in ((16, 6), (6, 6), (4, 6), (6, 2), (2, 8)):
            src_d, dst_d = src_w - 1, dst_w - 1
            batch = 17
            act = [rng.choice([True, False]) for _ in range(batch)]
            adm = [rng.choice([True, False]) for _ in range(batch)]
            cand = [[rng.randint(0, 129279) for _ in range(src_w)] for _ in range(batch)]
            draft = [[rng.randint(0, 129279) for _ in range(src_d)] for _ in range(batch)]
            valid = [[rng.choice([True, False]) for _ in range(src_d)] for _ in range(batch)]
            conf = [[round(rng.random(), 4) for _ in range(src_d)] for _ in range(batch)]

            a_o, c_o, d_o, v_o, f_o = _oracle_pack(act, adm, cand, draft, valid, conf, dst_w, dst_d)
            self.assertEqual(len(a_o), batch)
            self.assertEqual(len(c_o[0]), dst_w)
            self.assertEqual(len(d_o[0]), dst_d)
            for b in range(batch):
                self.assertEqual(a_o[b], act[b] and adm[b])
                for col in range(dst_w):
                    self.assertEqual(c_o[b][col], cand[b][col] if col < src_w else 0)
                for col in range(dst_d):
                    self.assertEqual(d_o[b][col], draft[b][col] if col < src_d else 0)
                    self.assertEqual(v_o[b][col], valid[b][col] if col < src_d else False)
                    self.assertEqual(f_o[b][col], conf[b][col] if col < src_d else 0.0)


if __name__ == "__main__":
    unittest.main()

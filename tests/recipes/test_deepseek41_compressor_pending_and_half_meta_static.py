# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static, AST, and oracle tests for fused compressor half-meta and ratio-2 pending save."""

from __future__ import annotations

import ast
import pathlib
import types
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_ATTN_PATH = _REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "attention.py"


def _load_attention_ast() -> tuple[str, ast.Module]:
    source = _ATTN_PATH.read_text(encoding="utf-8")
    return source, ast.parse(source, filename=str(_ATTN_PATH))


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found in {_ATTN_PATH}")


def _find_method(tree: ast.Module, class_name: str, method_name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"Method {class_name}.{method_name} not found in {_ATTN_PATH}")


class _FakeDtype:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"torch.{self.name}"


class _FakeTorch:
    int32 = _FakeDtype("int32")
    int64 = _FakeDtype("int64")
    float32 = _FakeDtype("float32")
    bfloat16 = _FakeDtype("bfloat16")


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: _FakeDtype,
        *,
        device: str = "cuda:0",
        strides: tuple[int, ...] | None = None,
        contiguous: bool = True,
    ):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = device
        self.is_cuda = device.startswith("cuda")
        self._contiguous = contiguous
        if strides is None:
            computed = []
            acc = 1
            for dim in reversed(self.shape):
                computed.append(acc)
                acc *= max(1, dim)
            self._strides = tuple(reversed(computed))
        else:
            self._strides = tuple(strides)

    def stride(self, dim: int) -> int:
        return self._strides[dim]

    def is_contiguous(self) -> bool:
        return self._contiguous


def _exec_guard_helpers() -> dict:
    source, tree = _load_attention_ast()
    ns = {"torch": _FakeTorch}
    for name in ("_can_fuse_compress_half_meta", "_can_fuse_save_ratio2_pending"):
        fn_node = _find_function(tree, name)
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, str(_ATTN_PATH), "exec"), ns)
    return ns


def _oracle_compress_half_meta(
    live_counts: list[int],
    query_start_loc: list[int],
    starts: list[int],
    half_rows: int,
    half_idx: int,
) -> tuple[list[int], list[int], list[int]]:
    offset = 0 if half_idx == 0 else half_rows
    nt = max(0, min(half_rows, live_counts[0] - offset))
    qsl = [query_start_loc[0], nt]
    counts = [nt, live_counts[1]]
    out_starts = list(starts) if half_idx == 0 else [s + half_rows for s in starts]
    return qsl, counts, out_starts


def _oracle_save_ratio2_pending(
    pending_values: list[list[float]],
    pending_gates: list[list[float]],
    pending_position: list[int],
    lengths: list[int],
    state_rows: list[int],
    dest_values: list[list[float]],
    dest_gates: list[list[float]],
    dest_position: list[int],
    *,
    gate_carry_by_pos: bool,
) -> None:
    dest_rows = len(dest_values)
    for row, length in enumerate(lengths):
        if length <= 0:
            continue
        slot = state_rows[row]
        if slot <= 0 or slot >= dest_rows:
            continue
        pos = pending_position[row]
        dest_position[slot] = pos
        if (not gate_carry_by_pos) or (pos >= 0):
            dest_values[slot] = list(pending_values[row])
            dest_gates[slot] = list(pending_gates[row])


class TestCompressorPendingAndHalfMetaStatic(unittest.TestCase):
    def test_kernel_ast_contracts_pdl_and_do_not_specialize(self) -> None:
        source, tree = _load_attention_ast()
        for kernel_name, expected_dns in (
            ("_prepare_compress_half_meta_kernel", ("offset", "half_rows", "rows")),
            ("_save_ratio2_pending_kernel", ("pvs", "pgs", "pps", "dvs", "dgs", "dps", "dest_rows")),
        ):
            fn = _find_function(tree, kernel_name)
            # Must have @triton.jit(do_not_specialize=...) with exact runtime stride/dim args.
            self.assertEqual(len(fn.decorator_list), 1)
            dec = fn.decorator_list[0]
            self.assertIsInstance(dec, ast.Call)
            dns_kw = next((kw for kw in dec.keywords if kw.arg == "do_not_specialize"), None)
            self.assertIsNotNone(dns_kw, f"{kernel_name} missing do_not_specialize")
            self.assertEqual(ast.literal_eval(dns_kw.value), expected_dns)

            # No early return statements so gdc_launch_dependents() at exit is always reached.
            returns = [node for node in ast.walk(fn) if isinstance(node, ast.Return)]
            self.assertEqual(returns, [], f"{kernel_name} must not have early returns bypassing PDL")

            # Must wait on PDL at entry and signal dependents at exit.
            fn_src = ast.get_source_segment(source, fn)
            self.assertIsNotNone(fn_src)
            self.assertIn("tl.extra.cuda.gdc_wait()", fn_src)
            self.assertIn("tl.extra.cuda.gdc_launch_dependents()", fn_src)
            self.assertLess(fn_src.index("gdc_wait()"), fn_src.index("gdc_launch_dependents()"))

            # No ast.IfExp containing tl.load, and positional dtype only in tl.full.
            for node in ast.walk(fn):
                if isinstance(node, ast.IfExp):
                    has_load = any(
                        isinstance(sub, ast.Attribute) and sub.attr == "load"
                        for sub in ast.walk(node)
                    )
                    self.assertFalse(has_load, f"{kernel_name} has tl.load inside ast.IfExp")
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "full"
                ):
                    self.assertFalse(
                        any(kw.arg == "dtype" for kw in node.keywords),
                        f"{kernel_name} uses keyword dtype= in tl.full",
                    )

        # Verify save kernel enforces slot bounds (0 < slot < dest_rows) matching save_hidden.
        save_src = ast.get_source_segment(source, _find_function(tree, "_save_ratio2_pending_kernel"))
        self.assertIn("(slot > 0) & (slot < dest_rows64)", save_src)
        self.assertIn('eviction_policy="evict_first"', save_src)

    def test_prepared_compressor_call_sites_wired_and_fallback_preserved(self) -> None:
        source, tree = _load_attention_ast()
        ch_src = ast.get_source_segment(source, _find_method(tree, "PreparedCompressor", "compress_half"))
        call_src = ast.get_source_segment(source, _find_method(tree, "PreparedCompressor", "__call__"))
        self.assertIn("_prepare_compress_half_meta(m, h, half_idx)", ch_src)
        self.assertIn("_save_ratio2_pending(", ch_src)
        self.assertIn("gate_carry_by_pos=True", ch_src)
        self.assertIn("_save_ratio2_pending(", call_src)
        self.assertIn("gate_carry_by_pos=False", call_src)

        # Verify wrapper helpers preserve eager fallback paths cleanly.
        meta_wrap = ast.get_source_segment(source, _find_function(tree, "_prepare_compress_half_meta"))
        self.assertIn("torch.cat((metadata.query_start_loc[:1], nt), dim=0)", meta_wrap)
        self.assertIn("torch.cat((nt, metadata.live_counts[1:2]), dim=0)", meta_wrap)
        save_wrap = ast.get_source_segment(source, _find_function(tree, "_save_ratio2_pending"))
        self.assertIn("save_hidden(", save_wrap)
        self.assertIn("BLOCK=max(16, triton.next_power_of_2(width))", save_wrap)

    def test_compress_half_meta_eligibility_guard(self) -> None:
        guard = _exec_guard_helpers()["_can_fuse_compress_half_meta"]

        def make_meta(
            *,
            device: str = "cuda:0",
            lc_shape=(2,),
            lc_dtype=_FakeTorch.int32,
            qsl_shape=(2,),
            qsl_dtype=_FakeTorch.int32,
            starts_shape=(1,),
            starts_dtype=_FakeTorch.int64,
            starts_device: str | None = None,
            contiguous: bool = True,
        ):
            return types.SimpleNamespace(
                live_counts=_FakeTensor(lc_shape, lc_dtype, device=device, contiguous=contiguous),
                query_start_loc=_FakeTensor(qsl_shape, qsl_dtype, device=device, contiguous=contiguous),
                starts=_FakeTensor(
                    starts_shape,
                    starts_dtype,
                    device=device if starts_device is None else starts_device,
                    contiguous=contiguous,
                ),
            )

        self.assertTrue(guard(make_meta(), 4096, 0))
        self.assertTrue(guard(make_meta(), 4096, 1))
        self.assertTrue(guard(make_meta(starts_shape=(64,), starts_dtype=_FakeTorch.int32), 2048, 1))
        # Reject CPU, mismatched device, wrong dtypes, non-contiguous, bad half_idx/half_rows, oversized starts.
        self.assertFalse(guard(make_meta(device="cpu"), 4096, 0))
        self.assertFalse(guard(make_meta(starts_device="cuda:1"), 4096, 1))
        self.assertFalse(guard(make_meta(lc_dtype=_FakeTorch.int64), 4096, 0))
        self.assertFalse(guard(make_meta(qsl_dtype=_FakeTorch.int64), 4096, 0))
        self.assertFalse(guard(make_meta(starts_dtype=_FakeTorch.float32), 4096, 1))
        self.assertFalse(guard(make_meta(contiguous=False), 4096, 0))
        self.assertFalse(guard(make_meta(lc_shape=(1,)), 4096, 0))
        self.assertFalse(guard(make_meta(starts_shape=(1025,)), 4096, 1))
        self.assertFalse(guard(make_meta(), 0, 0))
        self.assertFalse(guard(make_meta(), True, 0))
        self.assertFalse(guard(make_meta(), 4096, True))
        self.assertFalse(guard(make_meta(), 4096, 2))

    def test_save_ratio2_pending_eligibility_guard(self) -> None:
        guard = _exec_guard_helpers()["_can_fuse_save_ratio2_pending"]

        def make_args(
            *,
            rows: int = 4,
            width: int = 512,
            dest_rows: int = 16,
            device: str = "cuda:0",
            pos_ndim: int = 1,
            pv_strides: tuple[int, int] | None = None,
            dv_strides: tuple[int, int] | None = None,
            alias_values: bool = False,
            dest_dtype=_FakeTorch.float32,
            pos_dtype=_FakeTorch.int64,
            lengths_dtype=_FakeTorch.int32,
            state_dtype=_FakeTorch.int64,
        ):
            pv = _FakeTensor((rows, width), _FakeTorch.float32, device=device, strides=pv_strides)
            pg = _FakeTensor((rows, width), _FakeTorch.float32, device=device)
            pp = _FakeTensor((rows,) if pos_ndim == 1 else (rows, 1), pos_dtype, device=device)
            lengths = _FakeTensor((rows,), lengths_dtype, device=device)
            state_rows = _FakeTensor((rows,), state_dtype, device=device)
            dv = pv if alias_values else _FakeTensor((dest_rows, width), dest_dtype, device=device, strides=dv_strides)
            dg = _FakeTensor((dest_rows, width), _FakeTorch.float32, device=device)
            dp = _FakeTensor((dest_rows, 1), _FakeTorch.int64, device=device)
            return pv, pg, pp, lengths, state_rows, dv, dg, dp

        self.assertTrue(guard(*make_args()))
        self.assertTrue(guard(*make_args(pos_ndim=2)))
        self.assertTrue(guard(*make_args(dv_strides=(1024, 1))))
        self.assertTrue(guard(*make_args(width=384, lengths_dtype=_FakeTorch.int64, state_dtype=_FakeTorch.int32)))
        # Reject CPU, aliasing, dtype mismatches, bad strides, oversized width, zero rows.
        self.assertFalse(guard(*make_args(device="cpu")))
        self.assertFalse(guard(*make_args(alias_values=True)))
        self.assertFalse(guard(*make_args(dest_dtype=_FakeTorch.bfloat16)))
        self.assertFalse(guard(*make_args(pos_dtype=_FakeTorch.int32)))
        self.assertFalse(guard(*make_args(pv_strides=(256, 1))))
        self.assertFalse(guard(*make_args(dv_strides=(512, 2))))
        self.assertFalse(guard(*make_args(width=4096)))
        self.assertFalse(guard(*make_args(rows=0)))

    def test_python_oracles_match_edge_cases(self) -> None:
        # 1. compress_half metadata boundaries across half_idx in {0, 1}.
        h = 2048
        for live in (-3, 0, 1, 1024, 2048, 2049, 4096, 5000):
            for half_idx in (0, 1):
                qsl, counts, starts = _oracle_compress_half_meta([live, 1], [0, live], [128], h, half_idx)
                expected_nt = max(0, min(h, live - (0 if half_idx == 0 else h)))
                self.assertEqual(qsl, [0, expected_nt])
                self.assertEqual(counts, [expected_nt, 1])
                self.assertEqual(starts, [128 if half_idx == 0 else 128 + h])

        # 2. Ratio-2 pending save with inactive rows, reserved slot 0, OOB slot, and negative pos carry.
        for gate_by_pos in (False, True):
            pv = [[float(r * 10 + c) for c in range(4)] for r in range(6)]
            pg = [[-float(r * 10 + c) for c in range(4)] for r in range(6)]
            pp = [10, -1, 20, 30, 40, 50]
            lengths = [4, 2, 0, 5, 3, 1]
            state_rows = [1, 2, 3, 0, 5, -1]  # row 2 inactive, row 3 reserved slot 0, row 4 OOB (dest_rows=5), row 5 < 0
            dv = [[99.0] * 4 for _ in range(5)]
            dg = [[88.0] * 4 for _ in range(5)]
            dp = [77] * 5
            _oracle_save_ratio2_pending(
                pv, pg, pp, lengths, state_rows, dv, dg, dp, gate_carry_by_pos=gate_by_pos
            )
            # Slot 0 untouched; slot 1 updated; slot 3 and 4 untouched.
            self.assertEqual(dp[0], 77)
            self.assertEqual(dv[0], [99.0] * 4)
            self.assertEqual(dp[1], 10)
            self.assertEqual(dv[1], pv[0])
            self.assertEqual(dg[1], pg[0])
            self.assertEqual(dp[3], 77)
            self.assertEqual(dp[4], 77)
            # Slot 2 has active length=2 and pos=-1: position always written, carry gated only when gate_by_pos=True.
            self.assertEqual(dp[2], -1)
            if gate_by_pos:
                self.assertEqual(dv[2], [99.0] * 4)
                self.assertEqual(dg[2], [88.0] * 4)
            else:
                self.assertEqual(dv[2], pv[1])
                self.assertEqual(dg[2], pg[1])


if __name__ == "__main__":
    unittest.main()

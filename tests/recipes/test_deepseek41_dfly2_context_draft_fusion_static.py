# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static, AST, and oracle tests for fused DFly2 context and draft kernels."""

from __future__ import annotations

import ast
import pathlib
import types
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DFLY2_PATH = _REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "dfly2.py"


def _load_dfly2_ast() -> tuple[str, ast.Module]:
    source = _DFLY2_PATH.read_text(encoding="utf-8")
    return source, ast.parse(source, filename=str(_DFLY2_PATH))


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found in {_DFLY2_PATH}")


def _find_method(tree: ast.Module, class_name: str, method_name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"Method {class_name}.{method_name} not found in {_DFLY2_PATH}")


class _FakeDtype:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"torch.{self.name}"


class _FakeTorch:
    int32 = _FakeDtype("int32")
    int64 = _FakeDtype("int64")
    float16 = _FakeDtype("float16")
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

    def numel(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def is_contiguous(self) -> bool:
        return self._contiguous


def _exec_guard_helpers() -> dict:
    _, tree = _load_dfly2_ast()
    ns = {"torch": _FakeTorch}
    for name in (
        "_can_fuse_save_dfly2_draft_indices",
        "_can_fuse_dfly2_slot0_and_idx_lengths",
        "_can_fuse_dfly2_corr_context",
    ):
        fn_node = _find_function(tree, name)
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, str(_DFLY2_PATH), "exec"), ns)
    return ns


def _oracle_save_dfly2_indices(
    aux: list[list[list[int]]],
    counts: list[int],
    state_rows: list[int],
    dests: list[list[list[int]]],
    *,
    mode: int,
    qsl: list[int] | None = None,
    last_indices: list[int] | None = None,
) -> None:
    aux_rows = len(aux)
    dest_rows = len(dests[0])
    for row, count in enumerate(counts):
        if count <= 0:
            continue
        slot = state_rows[row]
        if slot <= 0 or slot >= dest_rows:
            continue
        if mode == 0:
            src_row = max(0, min(aux_rows - 1, qsl[row] + count - 1))
        elif mode == 1:
            kept = min(count, aux_rows)
            src_row = max(0, kept - 1)
        else:
            src_row = max(0, min(aux_rows - 1, last_indices[row]))
        for ordinal in range(3):
            dests[ordinal][slot] = list(aux[src_row][ordinal])


def _oracle_corr_context(
    lengths: list[int],
    starts: list[int],
    state_rows: list[int],
) -> tuple[list[list[int]], list[int], list[int], list[int]]:
    corr_w_idx, ctx_swa_len, corr_i_len, starts_masked = [], [], [], []
    for length, start, srow in zip(lengths, starts, state_rows):
        active = length > 0
        swa = min(start, 128) if active else 0
        ilen = min(start, 512) if active else 0
        sm = start if active else 0
        left = max(start - 128, 0)
        row_idx = []
        for off in range(128):
            if off < swa:
                row_idx.append(srow * 128 + ((left + off) % 128))
            else:
                row_idx.append(-1)
        corr_w_idx.append(row_idx)
        ctx_swa_len.append(swa)
        corr_i_len.append(ilen)
        starts_masked.append(sm)
    return corr_w_idx, ctx_swa_len, corr_i_len, starts_masked


class TestDFly2ContextDraftFusionStatic(unittest.TestCase):
    def test_kernel_ast_contracts_pdl_fp_fusion_and_lint_rules(self) -> None:
        source, tree = _load_dfly2_ast()
        kernel_specs = (
            (
                "_save_dfly2_draft_indices_kernel",
                ("aux_rows", "aux_s0", "aux_s1", "d0s", "d1s", "d2s", "dest_rows"),
            ),
            (
                "_apply_dfly2_slot0_and_idx_lengths_kernel",
                ("batch", "hidden", "emb_s0", "fused_s0", "out_s0"),
            ),
            (
                "_build_dfly2_corr_context_kernel",
                None,
            ),
        )
        for kernel_name, expected_dns in kernel_specs:
            fn = _find_function(tree, kernel_name)
            self.assertEqual(len(fn.decorator_list), 1)
            dec = fn.decorator_list[0]
            if expected_dns is not None:
                self.assertIsInstance(dec, ast.Call)
                dns_kw = next((kw for kw in dec.keywords if kw.arg == "do_not_specialize"), None)
                self.assertIsNotNone(dns_kw, f"{kernel_name} missing do_not_specialize")
                self.assertEqual(ast.literal_eval(dns_kw.value), expected_dns)

            # No early return so gdc_launch_dependents() at exit is always reached.
            returns = [node for node in ast.walk(fn) if isinstance(node, ast.Return)]
            self.assertEqual(returns, [], f"{kernel_name} has early return bypassing PDL")

            fn_src = ast.get_source_segment(source, fn)
            self.assertIsNotNone(fn_src)
            self.assertIn("tl.extra.cuda.gdc_wait()", fn_src)
            self.assertIn("tl.extra.cuda.gdc_launch_dependents()", fn_src)
            self.assertLess(fn_src.index("gdc_wait()"), fn_src.index("gdc_launch_dependents()"))

            # No ast.IfExp containing tl.load, and no keyword dtype= in tl.full.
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

        # Save kernel enforces 0 < slot < dest_rows64 matching save_hidden.
        save_src = ast.get_source_segment(source, _find_function(tree, "_save_dfly2_draft_indices_kernel"))
        self.assertIn("(slot > 0) & (slot < dest_rows64)", save_src)
        self.assertIn('eviction_policy="evict_first"', save_src)

        # Slot0 wrapper disables FP fusion to keep bit-exact BF16 mul -> BF16 add semantics.
        slot0_wrap = ast.get_source_segment(source, _find_function(tree, "_apply_dfly2_slot0_and_idx_lengths"))
        self.assertIn('"enable_fp_fusion": False', slot0_wrap)

    def test_call_sites_wired_and_fallbacks_preserved(self) -> None:
        source, tree = _load_dfly2_ast()
        ctx_src = ast.get_source_segment(source, _find_method(tree, "PreparedDFly2Context", "__call__"))
        draft_src = ast.get_source_segment(source, _find_method(tree, "PreparedDFly2Draft", "__call__"))
        self.assertIn("_save_dfly2_draft_indices_kernel", ctx_src)
        self.assertIn("save_hidden(", ctx_src)
        self.assertIn("_apply_dfly2_slot0_and_idx_lengths(", draft_src)
        self.assertIn("_build_dfly2_corr_context(", draft_src)

        # Eager fallback preserved in both wrappers.
        slot0_wrap = ast.get_source_segment(source, _find_function(tree, "_apply_dfly2_slot0_and_idx_lengths"))
        self.assertIn("delta_slot0 = mtp_gate.to(fused.dtype) * fused", slot0_wrap)
        corr_wrap = ast.get_source_segment(source, _find_function(tree, "_build_dfly2_corr_context"))
        self.assertIn("ring_pos = (left[:, None] + window_offsets[None, :]) % 128", corr_wrap)

    def test_save_dfly2_indices_eligibility_guard(self) -> None:
        guard = _exec_guard_helpers()["_can_fuse_save_dfly2_draft_indices"]

        def make_args(
            *,
            aux_rows: int = 24,
            layers: int = 3,
            width: int = 512,
            rows: int = 4,
            dest_rows: int = 16,
            device: str = "cuda:0",
            dest_dtype=_FakeTorch.int32,
            alias: bool = False,
            qsl_shape=(5,),
        ):
            aux = _FakeTensor((aux_rows, layers, width), _FakeTorch.int32, device=device)
            counts = _FakeTensor((rows,), _FakeTorch.int32, device=device)
            srows = _FakeTensor((rows,), _FakeTorch.int64, device=device)
            d0 = aux if alias else _FakeTensor((dest_rows, width), dest_dtype, device=device)
            d1 = _FakeTensor((dest_rows, width), dest_dtype, device=device)
            d2 = _FakeTensor((dest_rows, width), dest_dtype, device=device)
            qsl = _FakeTensor(qsl_shape, _FakeTorch.int32, device=device) if qsl_shape is not None else None
            return aux, counts, srows, (d0, d1, d2), qsl

        aux, counts, srows, dests, qsl = make_args()
        self.assertTrue(guard(aux, counts, srows, dests, query_start_loc=qsl))
        self.assertTrue(guard(aux, counts, srows, dests))
        self.assertFalse(guard(*make_args(device="cpu")[:4]))
        self.assertFalse(guard(*make_args(layers=2)[:4]))
        self.assertFalse(guard(*make_args(alias=True)[:4]))
        self.assertFalse(guard(*make_args(dest_dtype=_FakeTorch.int64)[:4]))
        self.assertFalse(guard(*make_args(rows=0)[:4]))
        self.assertFalse(guard(*make_args(width=4096)[:4]))
        aux, counts, srows, dests, bad_qsl = make_args(qsl_shape=(3,))
        self.assertFalse(guard(aux, counts, srows, dests, query_start_loc=bad_qsl))

    def test_slot0_and_corr_context_eligibility_guards(self) -> None:
        ns = _exec_guard_helpers()
        guard_slot0 = ns["_can_fuse_dfly2_slot0_and_idx_lengths"]
        guard_corr = ns["_can_fuse_dfly2_corr_context"]

        def make_slot0(
            *,
            tokens: int = 24,
            batch: int = 4,
            hidden: int = 5120,
            device: str = "cuda:0",
            gate_shape: tuple[int, ...] = (),
            emb_dtype=_FakeTorch.bfloat16,
            fused_dtype=_FakeTorch.bfloat16,
            gate_dtype=_FakeTorch.float32,
        ):
            emb = _FakeTensor((tokens, hidden), emb_dtype, device=device)
            fused = _FakeTensor((batch, hidden), fused_dtype, device=device)
            gate = _FakeTensor(gate_shape, gate_dtype, device=device)
            meta = types.SimpleNamespace(
                positions=_FakeTensor((tokens,), _FakeTorch.int64, device=device),
                requests=_FakeTensor((tokens,), _FakeTorch.int64, device=device),
                starts=_FakeTensor((batch,), _FakeTorch.int64, device=device),
            )
            return emb, fused, gate, meta

        self.assertTrue(guard_slot0(*make_slot0(gate_shape=())))
        self.assertTrue(guard_slot0(*make_slot0(gate_shape=(1,))))
        self.assertTrue(guard_slot0(*make_slot0(gate_shape=(5120,))))
        self.assertFalse(guard_slot0(*make_slot0(device="cpu")))
        self.assertFalse(guard_slot0(*make_slot0(gate_shape=(64,))))
        self.assertFalse(guard_slot0(*make_slot0(fused_dtype=_FakeTorch.float32)))
        self.assertFalse(guard_slot0(*make_slot0(gate_dtype=_FakeTorch.int32)))

        meta_ok = types.SimpleNamespace(
            lengths=_FakeTensor((8,), _FakeTorch.int32, device="cuda:0"),
            starts=_FakeTensor((8,), _FakeTorch.int64, device="cuda:0"),
            state_rows=_FakeTensor((8,), _FakeTorch.int64, device="cuda:0"),
        )
        self.assertTrue(guard_corr(meta_ok))
        meta_cpu = types.SimpleNamespace(
            lengths=_FakeTensor((8,), _FakeTorch.int32, device="cpu"),
            starts=_FakeTensor((8,), _FakeTorch.int64, device="cpu"),
            state_rows=_FakeTensor((8,), _FakeTorch.int64, device="cpu"),
        )
        self.assertFalse(guard_corr(meta_cpu))
        meta_mismatch = types.SimpleNamespace(
            lengths=_FakeTensor((7,), _FakeTorch.int32, device="cuda:0"),
            starts=_FakeTensor((8,), _FakeTorch.int64, device="cuda:0"),
            state_rows=_FakeTensor((8,), _FakeTorch.int64, device="cuda:0"),
        )
        self.assertFalse(guard_corr(meta_mismatch))

    def test_python_oracles_edge_cases(self) -> None:
        # 1. DFly2 context save across modes 0, 1, 2 with inactive rows, slot 0, and OOB slots.
        aux = [[[t * 100 + o * 10 + c for c in range(4)] for o in range(3)] for t in range(10)]
        dests = [[[-9] * 4 for _ in range(5)] for _ in range(3)]
        _oracle_save_dfly2_indices(
            aux,
            counts=[3, 0, 2, 1, 4],
            state_rows=[1, 2, 0, 5, 4],  # row 1 inactive, row 2 slot 0, row 3 OOB (dest_rows=5)
            dests=dests,
            mode=0,
            qsl=[0, 3, 4, 6, 7],
        )
        for o in range(3):
            self.assertEqual(dests[o][0], [-9] * 4)
            self.assertEqual(dests[o][1], aux[2][o])  # qsl=0 + count=3 - 1 = 2
            self.assertEqual(dests[o][2], [-9] * 4)
            self.assertEqual(dests[o][3], [-9] * 4)
            self.assertEqual(dests[o][4], aux[9][o])  # clamp(7 + 4 - 1, 0, 9) = 9

        # 2. AttentiveCorrection SWA ring-buffer indices: start < 128, start == 128, start > 128, inactive.
        widx, swa, ilen, sm = _oracle_corr_context(
            lengths=[6, 0, 6, 6],
            starts=[0, 200, 5, 133],
            state_rows=[1, 2, 3, 4],
        )
        self.assertEqual(swa, [0, 0, 5, 128])
        self.assertEqual(ilen, [0, 0, 5, 133])
        self.assertEqual(sm, [0, 0, 5, 133])
        self.assertEqual(widx[0], [-1] * 128)
        self.assertEqual(widx[1], [-1] * 128)
        self.assertEqual(widx[2][:5], [3 * 128 + i for i in range(5)])
        self.assertEqual(widx[2][5:], [-1] * 123)
        # start=133 -> left=5, ring_pos=(5 + offs) % 128
        self.assertEqual(widx[3], [4 * 128 + ((5 + i) % 128) for i in range(128)])


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static and contract tests for deferred-head DSpark context overlap."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
DECODER_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/decoder.py"
PARALLEL_DRAFT_PATH = REPO_ROOT / "hyperflare_recipes/components/parallel_draft.py"
DSPARK_PATH = REPO_ROOT / "hyperflare_recipes/components/dspark.py"


class _FakeTensor:
    """Minimal pure-Python stand-in for tensor slicing (views), clamping, and indexing."""

    def __init__(
        self,
        rows: list[int],
        cols: int = 1,
        dtype: str = "float32",
        device: str = "cuda",
        *,
        _parent: "_FakeTensor | None" = None,
        _offset: int = 0,
        _length: int | None = None,
    ):
        self._storage = rows if _parent is None else _parent._storage
        self._offset = _offset
        self._length = len(rows) if _length is None else _length
        self.cols = cols
        self.dtype = dtype
        self.device = device

    @property
    def rows(self) -> list[int]:
        return self._storage[self._offset : self._offset + self._length]

    @property
    def shape(self) -> tuple[int, ...]:
        return (self._length, self.cols) if self.cols > 1 else (self._length,)

    def numel(self) -> int:
        return self._length * self.cols

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self._length)
            if step != 1:
                raise ValueError("only unit-stride slices are supported")
            return _FakeTensor(
                self._storage,
                cols=self.cols,
                dtype=self.dtype,
                device=self.device,
                _parent=self,
                _offset=self._offset + start,
                _length=max(0, stop - start),
            )
        if isinstance(key, _FakeTensor):
            vals = self.rows
            return _FakeTensor([vals[i] for i in key.rows], cols=self.cols, dtype=self.dtype, device=self.device)
        raise TypeError(f"unsupported index {key!r}")

    def copy_(self, other: "_FakeTensor") -> "_FakeTensor":
        self._storage[self._offset : self._offset + self._length] = list(other.rows)
        return self

    def __mul__(self, factor: int) -> "_FakeTensor":
        return _FakeTensor([v * factor for v in self.rows], cols=self.cols, dtype=self.dtype, device=self.device)

    def __sub__(self, offset: int) -> "_FakeTensor":
        return _FakeTensor([v - offset for v in self.rows], cols=self.cols, dtype=self.dtype, device=self.device)

    def clamp(self, lo: int, hi: int) -> "_FakeTensor":
        return _FakeTensor([max(lo, min(hi, v)) for v in self.rows], cols=self.cols, dtype=self.dtype, device=self.device)

    def to(self, dtype: str) -> "_FakeTensor":
        return _FakeTensor(self.rows, cols=self.cols, dtype=dtype, device=self.device)


def _load_parallel_draft_helpers(fake_tensor_cls: type) -> dict[str, object]:
    src = PARALLEL_DRAFT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(PARALLEL_DRAFT_PATH))
    wanted = {"_supports_deferred_overlap_head", "_context_overlap_dependency"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    ns: dict[str, object] = {
        "torch": SimpleNamespace(Tensor=fake_tensor_cls),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(PARALLEL_DRAFT_PATH), "exec"), ns)
    return ns


def _load_project_deferred_head() -> object:
    src = DECODER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(DECODER_PATH))
    cls_node = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PreparedDecoder"
    )
    fn_node = next(
        node for node in cls_node.body if isinstance(node, ast.FunctionDef) and node.name == "project_deferred_head"
    )
    fake_torch = SimpleNamespace(
        Tensor=_FakeTensor,
        bfloat16="bfloat16",
        float32="float32",
        int32="int32",
        empty=lambda shape, dtype="float32", device="cuda": _FakeTensor(
            [0] * shape[0], cols=shape[1] if len(shape) > 1 else 1, dtype=dtype, device=device
        ),
        zeros=lambda shape, dtype="float32", device="cuda": _FakeTensor(
            [0] * shape[0], cols=shape[1] if len(shape) > 1 else 1, dtype=dtype, device=device
        ),
    )
    ns: dict[str, object] = {"torch": fake_torch}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(DECODER_PATH), "exec"), ns)
    return ns["project_deferred_head"]


class DeepSeek41DeferredHeadContextOverlapStaticTest(unittest.TestCase):
    def test_prepared_decoder_exposes_deferred_head_and_avoids_duplication(self) -> None:
        src = DECODER_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(DECODER_PATH))
        cls_node = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PreparedDecoder"
        )
        cls_attrs = {
            target.id: ast.unparse(node.value)
            for node in cls_node.body
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        self.assertEqual(cls_attrs.get("supports_deferred_head"), "True")

        call_fn = next(
            node for node in cls_node.body if isinstance(node, ast.FunctionDef) and node.name == "__call__"
        )
        call_src = ast.get_source_segment(src, call_fn)
        assert call_src is not None
        self.assertIn("hidden, logits = self.project_deferred_head(hidden, metadata)", call_src)
        self.assertNotIn("self.head(", call_src)

    def test_project_deferred_head_matches_all_head_branches(self) -> None:
        project_deferred_head = _load_project_deferred_head()

        # 1. Monolithic non-compact verify with live_tokens gating.
        calls: list[tuple] = []
        dec_mono = SimpleNamespace(
            head_chunk_rows=None,
            head_live_tokens_gating=True,
            compact_head=False,
            compact_logits=False,
            mode="verify",
            head=lambda h, *, row_indices=None, live_tokens=None: (
                calls.append((h.rows, row_indices, None if live_tokens is None else live_tokens.rows))
                or _FakeTensor(h.rows, cols=8)
            ),
        )
        meta_mono = SimpleNamespace(
            sample_indices=_FakeTensor(list(range(48))),
            starts=_FakeTensor(list(range(8))),
            live_counts=_FakeTensor([30, 5]),
        )
        hidden_in = _FakeTensor(list(range(48)), cols=4)
        out_h, out_l = project_deferred_head(dec_mono, hidden_in, meta_mono)
        self.assertEqual(out_h.rows, list(range(48)))
        self.assertEqual(out_l.shape, (48, 8))
        self.assertEqual(calls, [(list(range(48)), None, [30])])

        # 2. Compact head with expanded logits: passes row_indices and expands hidden.
        calls.clear()
        samples_exp = _FakeTensor([0, 1, 1, 2, 2, 2])
        dec_compact_exp = SimpleNamespace(
            head_chunk_rows=None,
            head_live_tokens_gating=True,
            compact_head=True,
            compact_logits=False,
            mode="verify",
            head=lambda h, *, row_indices=None, live_tokens=None: (
                calls.append((h.rows, row_indices.rows if row_indices is not None else None, live_tokens.rows))
                or _FakeTensor(row_indices.rows, cols=8)
            ),
        )
        meta_exp = SimpleNamespace(
            sample_indices=samples_exp,
            starts=_FakeTensor([0, 1]),
            live_counts=_FakeTensor([3, 2]),
        )
        out_h, out_l = project_deferred_head(dec_compact_exp, _FakeTensor([10, 20, 30], cols=4), meta_exp)
        self.assertEqual(out_h.rows, [10, 20, 20, 30, 30, 30])
        self.assertEqual(out_l.rows, [0, 1, 1, 2, 2, 2])
        self.assertEqual(calls, [([10, 20, 30], [0, 1, 1, 2, 2, 2], [3])])

        # 3. Local compact target logits: keeps compact hidden unexpanded and row_indices=None.
        calls.clear()
        dec_compact_local = SimpleNamespace(
            head_chunk_rows=None,
            head_live_tokens_gating=True,
            compact_head=True,
            compact_logits=True,
            mode="verify",
            head=lambda h, *, row_indices=None, live_tokens=None: (
                calls.append((h.rows, row_indices, live_tokens.rows)) or _FakeTensor(h.rows, cols=8)
            ),
        )
        out_h, out_l = project_deferred_head(dec_compact_local, _FakeTensor([10, 20, 30], cols=4), meta_exp)
        self.assertEqual(out_h.rows, [10, 20, 30])
        self.assertEqual(out_l.rows, [10, 20, 30])
        self.assertEqual(calls, [([10, 20, 30], None, [3])])

        # 4. Chunked head_chunk_rows path with partial tail padding and clamped live_tokens.
        chunk_calls: list[tuple] = []

        def fake_project_head(chunk_h, *, output=None, live_tokens=None):
            chunk_calls.append((chunk_h.rows, None if live_tokens is None else live_tokens.rows))
            output.copy_(_FakeTensor([v + 100 for v in chunk_h.rows], cols=output.cols))
            return output

        dec_chunked = SimpleNamespace(
            head_chunk_rows=4,
            head_live_tokens_gating=True,
            compact_head=True,
            compact_logits=True,
            mode="verify",
            weights=SimpleNamespace(head=_FakeTensor([0] * 16, cols=4)),
            project_head=fake_project_head,
        )
        meta_chunked = SimpleNamespace(
            sample_indices=_FakeTensor([0, 1, 2, 3, 4, 5]),
            starts=_FakeTensor([0, 1]),
            live_counts=_FakeTensor([5, 2]),
        )
        out_h, out_l = project_deferred_head(dec_chunked, _FakeTensor([1, 2, 3, 4, 5, 6], cols=4), meta_chunked)
        self.assertEqual(out_h.rows, [1, 2, 3, 4, 5, 6])
        self.assertEqual(out_l.rows, [101, 102, 103, 104, 105, 106])
        self.assertEqual(out_l.dtype, "float32")
        self.assertEqual(out_l.shape, (6, 16))
        self.assertEqual(chunk_calls, [([1, 2, 3, 4], [4]), ([5, 6, 0, 0], [1])])

        # 5. Chunked path with non-tensor quantized head (PR #20 composition, #79478):
        # derives width from .out_features and allocates BF16 logits.
        chunk_calls.clear()
        dec_quant_chunked = SimpleNamespace(
            head_chunk_rows=4,
            head_live_tokens_gating=True,
            compact_head=True,
            compact_logits=True,
            mode="verify",
            weights=SimpleNamespace(head=SimpleNamespace(out_features=32)),
            project_head=fake_project_head,
        )
        out_h_q, out_l_q = project_deferred_head(
            dec_quant_chunked, _FakeTensor([1, 2, 3, 4, 5, 6], cols=4), meta_chunked
        )
        self.assertEqual(out_h_q.rows, [1, 2, 3, 4, 5, 6])
        self.assertEqual(out_l_q.shape, (6, 32))
        self.assertEqual(out_l_q.dtype, "bfloat16")
        self.assertEqual(chunk_calls, [([1, 2, 3, 4], [4]), ([5, 6, 0, 0], [1])])

    def test_parallel_draft_helpers_and_verify_ordering_contract(self) -> None:
        ns = _load_parallel_draft_helpers(_FakeTensor)
        supports = ns["_supports_deferred_overlap_head"]
        dep_of = ns["_context_overlap_dependency"]

        # Only decoders advertising supports_deferred_head + callable project_deferred_head opt in.
        self.assertFalse(supports(None))
        self.assertFalse(supports(SimpleNamespace()))
        self.assertFalse(supports(SimpleNamespace(supports_deferred_head=True)))
        self.assertFalse(supports(SimpleNamespace(project_deferred_head=lambda h, m: (h, None))))
        self.assertTrue(
            supports(SimpleNamespace(supports_deferred_head=True, project_deferred_head=lambda h, m: (h, None)))
        )

        # Tuple dependency positions match PreparedContext.start_prepare (idx 4) & start_prepare_main (idx 1).
        t0, t1, t2, t3, t4, t5 = (_FakeTensor([i]) for i in range(6))
        self.assertIs(dep_of((t0, t1, t2, t3, t4, t5), main_only=False), t4)
        self.assertIs(dep_of((t0, t1, t2, t3), main_only=True), t1)
        self.assertIs(dep_of((t0, t1, t2), main_only=True), t1)
        self.assertIsNone(dep_of(("not-a-tensor", "also-not"), main_only=True))
        self.assertIsNone(dep_of(object(), main_only=False))

        # Verify PreparedContext tuple positions in components/dspark.py match indices 4 and 1.
        dspark_src = DSPARK_PATH.read_text(encoding="utf-8")
        dspark_tree = ast.parse(dspark_src, filename=str(DSPARK_PATH))
        ctx_cls = next(
            node for node in dspark_tree.body if isinstance(node, ast.ClassDef) and node.name == "PreparedContext"
        )
        start_fn = next(
            node for node in ctx_cls.body if isinstance(node, ast.FunctionDef) and node.name == "start_prepare"
        )
        start_main_fn = next(
            node for node in ctx_cls.body if isinstance(node, ast.FunctionDef) and node.name == "start_prepare_main"
        )
        start_returns = [n for n in ast.walk(start_fn) if isinstance(n, ast.Return)]
        self.assertEqual(len(start_returns), 1)
        self.assertIsInstance(start_returns[0].value, ast.Tuple)
        self.assertEqual(ast.unparse(start_returns[0].value.elts[4]), "normalized_all")
        main_returns = [n for n in ast.walk(start_main_fn) if isinstance(n, ast.Return)]
        self.assertEqual(len(main_returns), 2)
        for ret in main_returns:
            self.assertIsInstance(ret.value, ast.Tuple)
            self.assertEqual(ast.unparse(ret.value.elts[1]), "local_projected")

        # Verify PreparedParallelDraftRound.verify ordering and absence of inspect.signature in forward.
        pd_src = PARALLEL_DRAFT_PATH.read_text(encoding="utf-8")
        pd_tree = ast.parse(pd_src, filename=str(PARALLEL_DRAFT_PATH))
        round_cls = next(
            node
            for node in pd_tree.body
            if isinstance(node, ast.ClassDef) and node.name == "PreparedParallelDraftRound"
        )
        verify_fn = next(
            node for node in round_cls.body if isinstance(node, ast.FunctionDef) and node.name == "verify"
        )
        verify_src = ast.get_source_segment(pd_src, verify_fn)
        assert verify_src is not None
        self.assertNotIn("inspect.signature", verify_src)

        pos_defer = verify_src.index('decoder_kw["defer_head"] = True')
        pos_decoder = verify_src.index("self.decoder(metadata, **decoder_kw)")
        pos_start = verify_src.index("self.context.start_prepare(auxiliary, metadata)")
        pos_barrier = verify_src.index("order_barrier(hidden, [ctx_dep])")
        pos_proj = verify_src.index("self.decoder.project_deferred_head(hidden, metadata)")
        self.assertLess(pos_defer, pos_decoder)
        self.assertLess(pos_decoder, pos_start)
        self.assertLess(pos_start, pos_barrier)
        self.assertLess(pos_barrier, pos_proj)


if __name__ == "__main__":
    unittest.main()

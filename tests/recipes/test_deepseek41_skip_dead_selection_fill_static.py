# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for skipping dead initial/boundary selection fills."""

from __future__ import annotations

import ast
from pathlib import Path
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"
DSPARK_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "dspark.py"


def _extract_functions(path: Path, names: set[str], extra_globals: dict):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    missing = names - {node.name for node in nodes}
    if missing:
        raise AssertionError(f"missing functions {sorted(missing)} in {path}")
    mod = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = dict(extra_globals)
    exec(compile(mod, str(path), "exec"), ns)
    return ns


def _extract_method(path: Path, class_name: str, method_name: str, extra_globals: dict):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    mod = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = dict(extra_globals)
    exec(compile(mod, str(path), "exec"), ns)
    return ns[method_name]


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...], *, dtype="bf16", device="cuda", tag="t"):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.tag = tag

    def numel(self) -> int:
        out = 1
        for dim in self.shape:
            out *= dim
        return out

    def __getitem__(self, item):
        if isinstance(item, tuple) and len(item) == 3 and item[1] is None:
            return _FakeTensor((self.shape[0], 1, self.shape[1]), dtype=self.dtype, device=self.device, tag=self.tag)
        return self

    def expand(self, *dims):
        resolved = tuple(self.shape[i] if d == -1 else d for i, d in enumerate(dims))
        return _FakeTensor(resolved, dtype=self.dtype, device=self.device, tag=self.tag)

    def contiguous(self):
        return self

    def fill_(self, _val):
        return self

    def copy_(self, _src):
        return self

    def view(self, *dims):
        known = 1
        neg_idx = None
        out = list(dims)
        for i, d in enumerate(out):
            if d == -1:
                neg_idx = i
            else:
                known *= d
        if neg_idx is not None:
            out[neg_idx] = self.numel() // known
        return _FakeTensor(tuple(out), dtype=self.dtype, device=self.device, tag=self.tag)

    def reshape(self, *dims):
        return self.view(*dims)

    def to(self, dtype):
        return _FakeTensor(self.shape, dtype=dtype, device=self.device, tag=self.tag)

    def __mul__(self, _other):
        return self


def _make_fake_torch(full_calls: list):
    def fake_full(shape, fill_value, *, dtype=None, device=None):
        full_calls.append((tuple(shape), fill_value, dtype, device))
        return _FakeTensor(tuple(shape), dtype=dtype, device=device, tag="full")

    return types.SimpleNamespace(
        Tensor=_FakeTensor,
        float32="fp32",
        int32="i32",
        bfloat16="bf16",
        uint8="u8",
        full=fake_full,
        zeros=lambda shape, dtype=None, device=None: _FakeTensor(tuple(shape), dtype=dtype, device=device, tag="zeros"),
        empty=lambda shape, dtype=None, device=None: _FakeTensor(tuple(shape), dtype=dtype, device=device, tag="empty"),
        empty_like=lambda t: _FakeTensor(t.shape, dtype=t.dtype, device=t.device, tag="empty_like"),
    )


def _layer(ratio: int = 0, selectors: tuple = (), *, dfly_indexed: bool = False, boundary=None):
    attn = types.SimpleNamespace(ratio=ratio, selectors=list(selectors), dfly_indexed=dfly_indexed)
    return types.SimpleNamespace(attention=attn, boundary=boundary, has_image_mask=False)


class SkipDeadSelectionFillStaticTest(unittest.TestCase):
    def test_needs_initial_selection_policy_matrix(self):
        fn = _extract_functions(DECODER_PATH, {"_needs_initial_selection"}, {})["_needs_initial_selection"]

        # 1. DeepSeek-V4.1 DSpark 3-layer pure SWA draft: never consumes selection[0].
        draft_layers = tuple(_layer(ratio=0) for _ in range(3))
        self.assertFalse(fn(draft_layers))

        # 2. DeepSeek-V4.1 40-layer target ([0,0] + [2]*18 + [1]*20; layer 2 & 20 have selectors).
        target_layers = (
            _layer(ratio=0),
            _layer(ratio=0),
            _layer(ratio=2, selectors=("sel2",)),
            *(_layer(ratio=2) for _ in range(17)),
            _layer(ratio=1, selectors=("sel20",), boundary=object()),
            *(_layer(ratio=1) for _ in range(19)),
        )
        self.assertFalse(fn(target_layers, index_capture_layers=(2, 20), stop_at_boundary=True))
        self.assertFalse(fn(target_layers[20:], index_capture_layers=(0,)))

        # 3. DFly2 indexed layer (even with selectors present) stays True.
        self.assertTrue(fn((_layer(ratio=0), _layer(ratio=0, dfly_indexed=True))))
        self.assertTrue(fn((_layer(ratio=0, selectors=("s",), dfly_indexed=True),)))

        # 4. Indexed layer (ratio > 0) before any selector stays True.
        self.assertTrue(fn((_layer(ratio=0), _layer(ratio=2))))

        # 5. index_capture_layers before first selector stays True; at/after selector is False.
        self.assertTrue(fn((_layer(ratio=0), _layer(ratio=2, selectors=("s",))), index_capture_layers=(0,)))
        self.assertFalse(fn((_layer(ratio=0), _layer(ratio=2, selectors=("s",))), index_capture_layers=(1,)))

        # 6. Boundary at layer 0 stops pre-boundary scan, while post-boundary inspects layer 0+.
        b0_layers = (_layer(ratio=2, selectors=("s",), boundary=object()), _layer(ratio=2))
        self.assertFalse(fn(b0_layers, stop_at_boundary=True))
        self.assertFalse(fn(b0_layers))
        b0_no_sel = (_layer(ratio=2, boundary=object()),)
        self.assertFalse(fn(b0_no_sel, stop_at_boundary=True))
        self.assertTrue(fn(b0_no_sel))

        # 7. Mock layer without `.attention` fails closed (True).
        self.assertTrue(fn((types.SimpleNamespace(),)))

    def test_prepared_draft_call_skips_dead_selection_full_when_safe(self):
        full_calls: list = []
        fake_torch = _make_fake_torch(full_calls)
        call_fn = _extract_method(
            DSPARK_PATH,
            "PreparedDraft",
            "__call__",
            {
                "torch": fake_torch,
                "_collapse_draft_head": lambda residual, pre_mix, idx: _FakeTensor((idx.numel(), residual.shape[-1]), tag="collapsed"),
                "normalize": lambda src, w, dst, eps: dst,
                "init_mhc_streams": lambda emb, row_indices=None: (
                    _FakeTensor((emb.shape[0], 4, emb.shape[1]), tag="res"),
                    _FakeTensor((emb.shape[0], 4), tag="pre_mix"),
                ),
            },
        )

        seen_selections: list = []

        def run_draft(needs_flag):
            seen_selections.clear()
            full_calls.clear()

            def fake_layer(incoming, pre_mix, metadata, indices, selection):
                seen_selections.append(selection)
                return incoming, pre_mix, None, selection

            draft = types.SimpleNamespace(
                embedding=lambda token_ids, num_rows: _FakeTensor((16, 5120), tag="emb"),
                window_metadata=lambda metadata: "idx",
                layers=(fake_layer, fake_layer, fake_layer),
                logit_slice=None,
                final_norm=lambda x: x,
                head_live_tokens_gating=False,
                head=lambda h, **kw: ("logits", h.shape),
            )
            if needs_flag is not None:
                draft._needs_initial_selection = needs_flag
            metadata = types.SimpleNamespace(
                token_ids=_FakeTensor((16,)),
                live_counts=_FakeTensor((2,)),
                sample_indices=_FakeTensor((16,)),
                starts=_FakeTensor((4,)),
            )
            return call_fn(draft, metadata)

        out_skip = run_draft(False)
        self.assertEqual(full_calls, [])
        self.assertEqual(seen_selections, [(None, None, None)] * 3)

        out_keep = run_draft(True)
        self.assertEqual(len(full_calls), 1)
        self.assertEqual(full_calls[0][:2], ((16, 512), -1))
        self.assertEqual(out_skip[0], out_keep[0])

        # Missing attribute on legacy mock defaults to safe True.
        run_draft(None)
        self.assertEqual(len(full_calls), 1)

    def test_prepared_decoder_call_skips_initial_and_boundary_selection_fills(self):
        full_calls: list = []
        fake_torch = _make_fake_torch(full_calls)
        call_fn = _extract_method(
            DECODER_PATH,
            "PreparedDecoder",
            "__call__",
            {
                "torch": fake_torch,
                "AttentionGeometry": type("AttentionGeometry", (), {}),
                "_normalized_head": lambda res, mix, w, eps, sample_indices=None: _FakeTensor((res.shape[0], res.shape[-1]), tag="normed"),
                "init_mhc_streams": lambda emb, row_indices=None: (
                    _FakeTensor((emb.shape[0], 4, emb.shape[1]), tag="res"),
                    _FakeTensor((emb.shape[0], 4), tag="pre_mix"),
                ),
            },
        )

        def run_decoder(*, needs_initial: bool, boundary_needs: bool):
            full_calls.clear()
            layer_inputs: list = []

            class _FakeLayer:
                def __init__(self, idx: int, *, has_selector: bool = False, has_boundary: bool = False):
                    self.idx = idx
                    self.has_image_mask = False
                    self.has_selector = has_selector
                    self.attention = types.SimpleNamespace(selectors=["sel"] if has_selector else [])
                    if has_boundary:
                        def boundary_fn(incoming, pre_mix, metadata, indices, sel0):
                            suffix = types.SimpleNamespace(
                                metadata=types.SimpleNamespace(
                                    positions=_FakeTensor((8,)),
                                    token_ids=_FakeTensor((8,)),
                                    sample_indices=_FakeTensor((8,)),
                                    live_counts=_FakeTensor((2,)),
                                    lengths=_FakeTensor((2,)),
                                ),
                                replay_start=0,
                                live=_FakeTensor((8,)),
                            )
                            return suffix, "state", pre_mix
                        self.boundary = boundary_fn
                    else:
                        self.boundary = None

                def __call__(self, incoming, pre_mix, metadata, indices, selection, **kw):
                    layer_inputs.append((self.idx, selection[0]))
                    if self.has_selector:
                        selection = (_FakeTensor((metadata.positions.numel(), 512), tag=f"sel_{self.idx}"), None, None)
                    return incoming, pre_mix, f"rec_{self.idx}", selection

            layers = (
                _FakeLayer(0, has_selector=False),
                _FakeLayer(1, has_selector=True),
                _FakeLayer(2, has_selector=True, has_boundary=True),
            )
            aux_copies: list = []
            decoder = types.SimpleNamespace(
                weights=types.SimpleNamespace(
                    steering=None,
                    embedding=_FakeTensor((128, 5120)),
                    norm=_FakeTensor((5120,)),
                    head=_FakeTensor((128, 5120)),
                    config=types.SimpleNamespace(decoder_start=2, text={"rms_norm_eps": 1e-6}),
                ),
                vision=None,
                table_requests=lambda m: "raw_hist",
                embedding=lambda token_ids, num_rows: _FakeTensor((16, 5120), tag="emb"),
                window_metadata=lambda m: "wm",
                suffix_window_metadata=lambda m, replay_start=0: "swm",
                staging_shape=None,
                layer_staging_shape=None,
                encoder_only=False,
                dfly2_indices=False,
                aux_layers=(),
                auxiliary_shape=(16, 1, 512),
                auxiliary_dtype="i32",
                engram_consumers={},
                engram_overlaps={},
                ffn_engram_overlaps={},
                engram_projects={},
                layers=layers,
                index_capture_layers=(1,),
                scoring=None,
                compact_head=True,
                compact_logits=False,
                head_live_tokens_gating=False,
                head=lambda h, **kw: ("logits", h.shape),
                project_deferred_head=lambda h, m: (h, ("logits", h.shape)),
                mode="verify",
                _needs_initial_selection=needs_initial,
                _boundary_needs_selection={2: boundary_needs},
            )
            metadata = types.SimpleNamespace(
                positions=_FakeTensor((16,)),
                token_ids=_FakeTensor((16,)),
                sample_indices=_FakeTensor((16,)),
                live_counts=_FakeTensor((2,)),
                lengths=_FakeTensor((2,)),
            )
            res = call_fn(decoder, metadata)
            return res, list(full_calls), layer_inputs

        res_skip, calls_skip, inputs_skip = run_decoder(needs_initial=False, boundary_needs=False)
        self.assertEqual(calls_skip, [])
        self.assertIsNone(inputs_skip[0][1])
        self.assertIsNone(inputs_skip[1][1])
        self.assertIsNone(inputs_skip[2][1])  # reset to None at boundary, overwritten inside layer 2

        res_keep, calls_keep, inputs_keep = run_decoder(needs_initial=True, boundary_needs=True)
        self.assertEqual(len(calls_keep), 2)
        self.assertEqual(calls_keep[0][:2], ((16, 512), -1))
        self.assertEqual(calls_keep[1][:2], ((8, 512), -1))
        self.assertEqual(res_skip[0].shape, res_keep[0].shape)
        self.assertEqual(res_skip[1], res_keep[1])
        self.assertEqual(res_skip[3][1], res_keep[3][1])


if __name__ == "__main__":
    unittest.main()

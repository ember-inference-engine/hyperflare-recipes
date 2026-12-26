# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib verification for splitting DP-EP shared-MLP forward across dispatch and combine."""

import ast
import pathlib
import types
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MLP_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "mlp.py"
COLLECTIVES_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "collectives.py"
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"


def _extract_class_methods(path: pathlib.Path, class_name: str, method_names: tuple[str, ...], extra_globals: dict):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    target_cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    selected = []
    class_attrs = {}
    for node in target_cls.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                class_attrs[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
        elif isinstance(node, ast.FunctionDef) and node.name in method_names:
            selected.append(node)
    found = {node.name for node in selected}
    missing = set(method_names) - found
    if missing:
        raise AssertionError(f"{path}:{class_name} missing methods: {sorted(missing)}")
    ns = dict(extra_globals)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), ns)
    return class_attrs, ns


class _FakeTensor:
    def __init__(self, rows: list[list[float]], *, dtype: str = "bf16", device: str = "cuda"):
        self.rows = [list(r) for r in rows]
        self.dtype = dtype
        self.device = device

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), len(self.rows[0]) if self.rows else 0)

    @property
    def ndim(self) -> int:
        return 2

    def __getitem__(self, item):
        if isinstance(item, slice):
            return _FakeTensor(self.rows[item], dtype=self.dtype, device=self.device)
        return self.rows[item]

    def __add__(self, other):
        return _FakeTensor(
            [[a + b for a, b in zip(r0, r1)] for r0, r1 in zip(self.rows, other.rows)],
            dtype=self.dtype,
            device=self.device,
        )

    def __eq__(self, other):
        return isinstance(other, _FakeTensor) and self.rows == other.rows


class _FakeScalar:
    def __init__(self, value: int):
        self.value = int(value)

    def __sub__(self, other: int):
        return _FakeScalar(self.value - int(other))

    def clamp(self, lo: int, hi: int):
        return _FakeScalar(max(lo, min(hi, self.value)))

    def to(self, _dtype):
        return self


class _FakeTorch:
    int32 = "int32"
    Tensor = _FakeTensor

    class nn:
        class functional:
            @staticmethod
            def pad(tensor: _FakeTensor, pad_spec, value=0.0):
                pad_bottom = pad_spec[3]
                cols = tensor.shape[1]
                return _FakeTensor(
                    tensor.rows + [[float(value)] * cols for _ in range(pad_bottom)],
                    dtype=tensor.dtype,
                    device=tensor.device,
                )

    @staticmethod
    def empty(shape, *, dtype=None, device=None):
        rows, cols = shape
        return _FakeTensor([[0.0] * cols for _ in range(rows)], dtype=dtype, device=device)

    @staticmethod
    def empty_strided(shape, stride, *, dtype=None, device=None):
        del stride
        return _FakeTorch.empty(shape, dtype=dtype, device=device)

    @staticmethod
    def cat(tensors, dim=0):
        assert dim == 0
        rows = []
        for t in tensors:
            rows.extend(t.rows)
        return _FakeTensor(rows, dtype=tensors[0].dtype, device=tensors[0].device)


class TestDpEpSplitSharedOverlapStatic(unittest.TestCase):
    def test_prepared_mlp_split_forward_matches_call_all_modes(self):
        class _FakeQuantizedProjection:
            def __init__(self, fn, calls: list):
                self.fn = fn
                self.calls = calls

            def __call__(self, x, **kwargs):
                self.calls.append(dict(kwargs))
                return self.fn(x, **kwargs)

        def _fake_run_swiglu(gate_up, *, limit, round_silu, out, plan):
            del limit, round_silu, plan
            out.rows = [[row[0] * 0.5 + row[1], row[1] * 0.25] for row in gate_up.rows]

        attrs, ns = _extract_class_methods(
            MLP_PATH,
            "PreparedMLP",
            ("forward_up", "forward_down", "__call__"),
            {
                "torch": _FakeTorch,
                "QuantizedProjection": _FakeQuantizedProjection,
                "hyperconnection": types.SimpleNamespace(run_swiglu=_fake_run_swiglu),
            },
        )
        self.assertTrue(attrs.get("accepts_live_tokens"))
        self.assertTrue(attrs.get("supports_split_forward"))

        src = _FakeTensor([[1.0, 2.0], [3.0, 4.0]])
        res = _FakeTensor([[0.5, -0.5], [1.0, -1.0]])
        live = _FakeScalar(2)
        bases = ("v", "r", "m")

        for fused in (True, False):
            for functional in (True, False):
                up_calls: list[dict] = []
                down_calls: list[dict] = []
                gate_up_buf = _FakeTensor([[0.0, 0.0], [0.0, 0.0]])
                inter_buf = _FakeTensor([[0.0, 0.0], [0.0, 0.0]])

                def _up_fn(x, *, encoded_bases=None, live_tokens=None):
                    bias = 10.0 if encoded_bases is not None else 0.0
                    out = _FakeTensor([[v * 2.0 + bias for v in row] for row in x.rows])
                    if not functional:
                        gate_up_buf.rows = [list(r) for r in out.rows]
                    return out

                def _down_fn(h, *, residual=None, live_tokens=None):
                    out = _FakeTensor([[row[0] + 3.0 * row[1], row[1] - row[0]] for row in h.rows])
                    return out if residual is None else out + residual

                mlp = types.SimpleNamespace(
                    up_projection=_FakeQuantizedProjection(_up_fn, up_calls),
                    down_projection=_FakeQuantizedProjection(_down_fn, down_calls),
                    fused_swiglu_down=_FakeQuantizedProjection(_down_fn, down_calls) if fused else None,
                    gate_up=None if functional else gate_up_buf,
                    intermediate=None if functional else inter_buf,
                    swiglu_limit=float("inf"),
                    round_silu=False,
                    activation_plan="plan",
                    _functional_layout=((2, 2), (2, 1), "bf16", (2, 2), (2, 1), "bf16", (2, 2), (2, 1), "bf16")
                    if functional
                    else None,
                )
                mlp.forward_up = types.MethodType(ns["forward_up"], mlp)
                mlp.forward_down = types.MethodType(ns["forward_down"], mlp)
                mlp.__call__ = types.MethodType(ns["__call__"], mlp)

                whole = mlp.__call__(src, encoded_bases=bases, residual=res, live_tokens=live)
                up_calls.clear()
                down_calls.clear()

                mid = mlp.forward_up(src, encoded_bases=bases, live_tokens=live)
                split = mlp.forward_down(mid, residual=res, live_tokens=live)
                self.assertEqual(split, whole, f"mismatch for fused={fused}, functional={functional}")
                self.assertEqual(up_calls, [{"encoded_bases": bases, "live_tokens": live}])
                if fused:
                    self.assertEqual(down_calls, [{"residual": res, "live_tokens": live}])
                else:
                    self.assertEqual(down_calls, [{"live_tokens": live}])

    def test_prepared_ep_all_to_all_finish_combine_deferred_addend_and_errors(self):
        calls = []

        def _fake_ep_combine(ep_out, addend, live, token, output, handle):
            calls.append(("sync", ep_out, addend, live, token, handle))
            output.rows = (ep_out + addend).rows if addend is not None else [list(r) for r in ep_out.rows]

        def _fake_ep_combine_wait(ep_out, addend, live, token, deps, output, handle, done_ev):
            calls.append(("async", ep_out, addend, live, token, tuple(deps), handle, done_ev))
            output.rows = (ep_out + addend).rows if addend is not None else [list(r) for r in ep_out.rows]

        attrs, ns = _extract_class_methods(
            COLLECTIVES_PATH,
            "PreparedEpAllToAll",
            ("finish_combine",),
            {
                "torch": _FakeTorch,
                "_ep_combine": _fake_ep_combine,
                "_ep_combine_wait": _fake_ep_combine_wait,
            },
        )
        self.assertTrue(attrs.get("supports_deferred_combine_addend"))

        ep = types.SimpleNamespace(
            max_local_tokens=2,
            hidden_size=2,
            handle=7,
            combine_done_ev=types.SimpleNamespace(handle=11),
        )
        ep.finish_combine = types.MethodType(ns["finish_combine"], ep)

        ep_out = _FakeTensor([[1.0, 2.0], [3.0, 4.0]])
        shared = _FakeTensor([[10.0, 20.0], [30.0, 40.0]])
        live = _FakeScalar(2)
        tok = _FakeTensor([[0.0]])

        # Async with deferred addend.
        out_async = ep.finish_combine((ep_out, None, live, tok, True), addend=shared, dependencies=(shared,))
        self.assertEqual(out_async, ep_out + shared)
        self.assertEqual(calls[-1][0], "async")
        self.assertIs(calls[-1][2], shared)
        self.assertEqual(calls[-1][5], (shared,))

        # Legacy caller supplying addend in start_combine still works.
        out_legacy = ep.finish_combine((ep_out, shared, live, tok, True))
        self.assertEqual(out_legacy, ep_out + shared)
        self.assertIs(calls[-1][2], shared)

        # Sync fallback with deferred addend.
        out_sync = ep.finish_combine((ep_out, None, live, tok, False), addend=shared)
        self.assertEqual(out_sync, ep_out + shared)
        self.assertEqual(calls[-1][0], "sync")
        self.assertIs(calls[-1][2], shared)

        # Providing addend in both start_combine and finish_combine fails closed.
        with self.assertRaises(ValueError):
            ep.finish_combine((ep_out, shared, live, tok, True), addend=shared)

    def test_run_dp_ep_ffn_splits_shared_across_dispatch_and_combine_with_order_barrier(self):
        barriers = []

        def _fake_order_barrier(anchor, deps):
            barriers.append((anchor, tuple(deps)))

        def _fake_steer(tensor, steering, scale):
            return _FakeTensor([[v + steering for v in row] for row in tensor.rows])

        def _fake_slice_bases(bases, start, end):
            return tuple((tag, start, end) for tag in bases)

        _, ns = _extract_class_methods(
            DECODER_PATH,
            "PreparedLayer",
            ("_slice_dp_ep_prequant_kwargs", "_run_dp_ep_ffn"),
            {
                "torch": _FakeTorch,
                "order_barrier": _fake_order_barrier,
                "steer_shared_expert": _fake_steer,
                "_slice_encoded_bases": _fake_slice_bases,
                "_slice_dp_ep_shared_encoded_bases": lambda bases, start, strip_len, _s_tok: _fake_slice_bases(bases, start, start + strip_len),
            },
        )

        def _build_layer(*, num_strips: int, strip_tokens: int, split_enabled: bool, async_combine: bool):
            trace = []
            token_obj = _FakeTensor([[99.0]])

            class _FakeEpA2A:
                supports_async_combine = async_combine
                supports_deferred_combine_addend = split_enabled
                ep_valid_tokens = _FakeScalar(strip_tokens)

                def start_dispatch(self, norm, ids, weights, *, live_local=None, dependencies=(), **kw):
                    trace.append(("start_dispatch", norm.shape[0], tuple(sorted(kw.keys()))))
                    return (norm, ids, weights, live_local)

                def finish_dispatch(self, pending, *, dependencies=()):
                    trace.append(("finish_dispatch", len(dependencies)))
                    norm, ids, weights, _ = pending
                    return (norm, "scales", ids, weights)

                def start_combine(self, ep_out, *, addend=None, live_local=None, dependencies=()):
                    trace.append(("start_combine", addend is None))
                    return (ep_out, addend, live_local, token_obj, async_combine)

                def finish_combine(self, pending, *, addend=None, dependencies=()):
                    ep_out, pending_addend, _, _, _ = pending
                    resolved = pending_addend if addend is None else addend
                    trace.append(("finish_combine", resolved is not None, len(dependencies)))
                    return ep_out + resolved

                def combine(self, ep_out, *, addend=None, live_local=None):
                    trace.append(("combine", addend is not None))
                    return ep_out + addend

            class _FakeShared:
                accepts_live_tokens = True
                supports_split_forward = split_enabled

                def forward_up(self, x, *, encoded_bases=None, live_tokens=None):
                    trace.append(("shared.forward_up", encoded_bases is not None, live_tokens is not None))
                    bias = 1.0 if encoded_bases is not None else 0.0
                    return _FakeTensor([[v * 2.0 + bias for v in row] for row in x.rows])

                def forward_down(self, h, *, residual=None, live_tokens=None):
                    del residual
                    trace.append(("shared.forward_down", live_tokens is not None))
                    return _FakeTensor([[v + 3.0 for v in row] for row in h.rows])

                def __call__(self, x, *, encoded_bases=None, live_tokens=None):
                    trace.append(("shared.__call__", encoded_bases is not None, live_tokens is not None))
                    return self.forward_down(
                        self.forward_up(x, encoded_bases=encoded_bases, live_tokens=live_tokens),
                        live_tokens=live_tokens,
                    )

            def _experts(vals, ids, weights, *, a_scales=None, live_tokens=None):
                del ids, weights, a_scales
                trace.append(("experts", vals.shape[0], live_tokens is not None))
                return _FakeTensor([[v * 5.0 for v in row] for row in vals.rows])

            layer = types.SimpleNamespace(
                ep_num_strips=num_strips,
                ep_strip_tokens=strip_tokens,
                ep_a2a=_FakeEpA2A(),
                shared=_FakeShared(),
                experts=_experts,
            )
            layer._slice_dp_ep_prequant_kwargs = types.MethodType(
                ns["_slice_dp_ep_prequant_kwargs"], layer
            )
            layer._run_dp_ep_ffn = types.MethodType(ns["_run_dp_ep_ffn"], layer)
            return layer, trace, token_obj

        norm = _FakeTensor([[float(r + c) for c in range(2)] for r in range(4)])
        ids = _FakeTensor([[0.0] for _ in range(4)])
        weights = _FakeTensor([[1.0] for _ in range(4)])
        live = _FakeScalar(3)
        prequant = (_FakeTensor([[1.0, 2.0]] * 4), _FakeTensor([[1.0]] * 4))

        # 1. Single-strip: even when async combine & split forward are available,
        # `_run_dp_ep_ffn` MUST overlap full `shared.__call__` behind dispatch
        # and execute blocking `combine()` (zero `start_combine` 80 MiB x 40
        # `flare.snapshot` copies and zero 188-CTA combine SM contention;
        # wide-decode profiling).
        barriers.clear()
        layer, trace, _ = _build_layer(
            num_strips=1, strip_tokens=4, split_enabled=True, async_combine=True
        )
        ref_layer, ref_trace, _ = _build_layer(
            num_strips=1, strip_tokens=4, split_enabled=False, async_combine=False
        )
        out = layer._run_dp_ep_ffn(
            norm, ids, weights, live_local=live, steering=0.5, token_scale=norm,
            shared_encoded_bases=("v", "r", "m"), ep_prequant=prequant,
        )
        out_ref = ref_layer._run_dp_ep_ffn(
            norm, ids, weights, live_local=live, steering=0.5, token_scale=norm,
            shared_encoded_bases=("v", "r", "m"), ep_prequant=prequant,
        )
        self.assertEqual(out, out_ref)
        expected_single = [
            "start_dispatch", "shared.__call__", "shared.forward_up", "shared.forward_down",
            "finish_dispatch", "experts", "combine",
        ]
        self.assertEqual([item[0] for item in trace], expected_single)
        self.assertEqual([item[0] for item in ref_trace], expected_single)
        self.assertNotIn("start_combine", [item[0] for item in trace])
        self.assertEqual(barriers, [])

        # 2. Multi-strip sequential: same no-async-combine invariant per strip.
        barriers.clear()
        ms_layer, ms_trace, _ = _build_layer(
            num_strips=2, strip_tokens=2, split_enabled=True, async_combine=True
        )
        ms_ref, _, _ = _build_layer(
            num_strips=2, strip_tokens=2, split_enabled=False, async_combine=False
        )
        out_ms = ms_layer._run_dp_ep_ffn(
            norm, ids, weights, live_local=live, steering=0.25, token_scale=norm,
            shared_encoded_bases=("v", "r", "m"), ep_prequant=prequant,
        )
        out_ms_ref = ms_ref._run_dp_ep_ffn(
            norm, ids, weights, live_local=live, steering=0.25, token_scale=norm,
            shared_encoded_bases=("v", "r", "m"), ep_prequant=prequant,
        )
        self.assertEqual(out_ms, out_ms_ref)
        self.assertEqual([item[0] for item in ms_trace], expected_single * 2)
        self.assertNotIn("start_combine", [item[0] for item in ms_trace])
        self.assertEqual(barriers, [])


if __name__ == "__main__":
    unittest.main()

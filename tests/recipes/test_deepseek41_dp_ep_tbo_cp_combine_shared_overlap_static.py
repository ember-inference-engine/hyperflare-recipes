# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for dual-channel DP-EP TBO & CP strip-1/half-B shared-MLP combine overlap."""

from __future__ import annotations

import ast
from pathlib import Path
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
COLLECTIVES_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "collectives.py"
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"


def _extract_class_methods(path: Path, class_name: str, method_names: set[str], extra_globals: dict):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    class_node = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    selected = [
        node for node in class_node.body
        if isinstance(node, ast.FunctionDef) and node.name in method_names
    ]
    found = {node.name for node in selected}
    missing = method_names - found
    if missing:
        raise AssertionError(f"missing {class_name} methods {sorted(missing)} in {path}")
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = dict(extra_globals)
    exec(compile(mod, str(path), "exec"), ns)
    return ns


class _FakeTensor:
    def __init__(self, rows: list[list[float]], *, tag: str = ""):
        self.rows = [list(r) for r in rows]
        self.shape = (len(self.rows), len(self.rows[0]) if self.rows else 0)
        self.ndim = 2
        self.dtype = "bf16"
        self.device = "cpu"
        self.tag = tag

    def __getitem__(self, item):
        if isinstance(item, slice):
            return _FakeTensor(self.rows[item], tag=f"{self.tag}[{item.start}:{item.stop}]")
        raise TypeError(item)

    def __eq__(self, other):
        return isinstance(other, _FakeTensor) and self.rows == other.rows

    def __repr__(self):
        return f"_FakeTensor({self.rows!r})"


class _FakeToken(_FakeTensor):
    def __init__(self, label: str):
        super().__init__([[0.0]], tag=label)
        self.label = label


class _FakeLiveScalar:
    def __init__(self, value: int):
        self.value = int(value)

    def __sub__(self, other: int):
        return _FakeLiveScalar(self.value - int(other))

    def clamp(self, lo: int, hi: int):
        return _FakeLiveScalar(max(int(lo), min(int(hi), self.value)))

    def to(self, _dtype):
        return _FakeLiveScalar(self.value)


class _FakeEncodedSlice:
    def __init__(self, rows: list[list[float]], tag: str):
        self.rows = [list(r) for r in rows]
        self.tag = tag


class _FakeEncodedBase(_FakeTensor):
    def __init__(self, rows: list[list[float]], tag: str):
        super().__init__(rows, tag=tag)


def _fake_cat(tensors, dim=0):
    assert dim == 0
    rows = []
    for t in tensors:
        rows.extend(t.rows)
    return _FakeTensor(rows)


def _fake_zeros(shape, dtype=None, device=None):
    return _FakeTensor([[0.0] * shape[1] for _ in range(shape[0])])


def _fake_empty(shape, dtype=None, device=None):
    return _FakeTensor([[0.0] * shape[1] for _ in range(shape[0])])


def _fake_empty_like(tensor):
    return _FakeTensor([[0.0] * tensor.shape[1] for _ in range(tensor.shape[0])])


def _fake_pad(tensor, pad):
    left, right, top, bottom = pad
    assert left == 0 and right == 0 and top == 0
    cols = tensor.shape[1]
    return _FakeTensor(tensor.rows + [[0.0] * cols for _ in range(bottom)], tag=f"{tensor.tag}+pad{bottom}")


def _fake_torch():
    return types.SimpleNamespace(
        Tensor=_FakeTensor,
        int32="int32",
        cat=_fake_cat,
        zeros=_fake_zeros,
        empty=_fake_empty,
        empty_like=_fake_empty_like,
        nn=types.SimpleNamespace(functional=types.SimpleNamespace(pad=_fake_pad)),
    )


class _StrictEpChannel:
    """Strict per-channel EP round-owner mock supporting optional deferred combine addend."""

    def __init__(self, label: str, trace: list[str], *, deferred_addend: bool, async_combine: bool = True):
        self.label = label
        self.trace = trace
        self.supports_async_combine = async_combine
        self.supports_deferred_combine_addend = deferred_addend
        self._token = _FakeToken(f"{label}.token")
        self.state = "idle"
        self.round_idx = 0
        self.ep_valid_tokens = None
        self.combine_start_addends: list[object] = []
        self.combine_finish_addends: list[object] = []
        self.combine_finish_deps: list[tuple[object, ...]] = []
        self.dispatch_finish_deps: list[tuple[object, ...]] = []

    def start_dispatch(
        self,
        source,
        ids,
        weights,
        *,
        live_local=None,
        dependencies=(),
        prequant_values=None,
        prequant_scales=None,
    ):
        if self.state != "idle":
            raise RuntimeError(f"{self.label}: start_dispatch while state={self.state}")
        self.state = "dispatching"
        self.trace.append(f"{self.label}.start_dispatch:{self.round_idx}")
        return (self.round_idx, source, ids, weights, live_local)

    def finish_dispatch(self, pending, *, dependencies=()):
        if self.state != "dispatching":
            raise RuntimeError(f"{self.label}: finish_dispatch while state={self.state}")
        idx, source, ids, weights, live_local = pending
        self.dispatch_finish_deps.append(tuple(dependencies))
        self.state = "routed"
        self.trace.append(f"{self.label}.finish_dispatch:{idx}")
        return source, None, ids, weights

    def start_combine(self, ep_out, *, addend=None, live_local=None, dependencies=()):
        if self.state != "routed":
            raise RuntimeError(f"{self.label}: start_combine while state={self.state}")
        self.state = "combining"
        self.combine_start_addends.append(addend)
        self.trace.append(f"{self.label}.start_combine:{self.round_idx}")
        return (ep_out, addend, live_local, self._token, True)

    def finish_combine(self, pending, *, addend=None, dependencies=()):
        if self.state != "combining":
            raise RuntimeError(f"{self.label}: finish_combine while state={self.state}")
        ep_out, pending_addend, live_local, _token, _async_active = pending
        if pending_addend is not None and addend is not None:
            raise ValueError("duplicate addend in start_combine and finish_combine")
        resolved = pending_addend if addend is None else addend
        self.combine_finish_addends.append(resolved)
        self.combine_finish_deps.append(tuple(dependencies))
        idx = self.round_idx
        self.round_idx += 1
        self.state = "idle"
        self.trace.append(f"{self.label}.finish_combine:{idx}")
        n_valid = ep_out.shape[0] if live_local is None else live_local.value
        rows = []
        for r_idx, row in enumerate(ep_out.rows):
            if r_idx < n_valid:
                add_row = resolved.rows[r_idx] if resolved is not None else [0.0] * len(row)
                rows.append([a + b for a, b in zip(row, add_row)])
            else:
                rows.append([0.0] * len(row))
        return _FakeTensor(rows, tag=f"{self.label}.out:{idx}")

    def combine(self, ep_out, *, addend=None, live_local=None):
        pending = self.start_combine(ep_out, addend=addend, live_local=live_local)
        return self.finish_combine(pending)


class DualChannelTboCpCombineSharedOverlapStaticTest(unittest.TestCase):
    def test_finish_combine_deferred_addend_contract(self):
        src = COLLECTIVES_PATH.read_text(encoding="utf-8")
        self.assertIn("supports_deferred_combine_addend = True", src)

        calls: list[tuple] = []

        def fake_ep_combine(ep_out, addend, live, token, output, handle):
            calls.append(("blocking", addend))

        def fake_ep_combine_wait(ep_out, addend, live, token, dependencies, output, handle, done_ev):
            calls.append(("async_wait", addend, tuple(dependencies), done_ev))

        ns = _extract_class_methods(
            COLLECTIVES_PATH,
            "PreparedEpAllToAll",
            {"finish_combine"},
            {
                "torch": _fake_torch(),
                "_ep_combine": fake_ep_combine,
                "_ep_combine_wait": fake_ep_combine_wait,
            },
        )
        ep = types.SimpleNamespace(
            max_local_tokens=4,
            hidden_size=2,
            handle=7,
            combine_done_ev=types.SimpleNamespace(handle=11),
        )
        ep_out = _FakeTensor([[1.0, 2.0]] * 4)
        addend = _FakeTensor([[3.0, 4.0]] * 4)
        token = _FakeToken("tok")

        ns["finish_combine"](ep, (ep_out, None, _FakeLiveScalar(4), token, True), addend=addend, dependencies=(token,))
        self.assertEqual(calls[-1], ("async_wait", addend, (token,), 11))

        ns["finish_combine"](ep, (ep_out, None, _FakeLiveScalar(4), token, False), addend=addend)
        self.assertEqual(calls[-1], ("blocking", addend))

        with self.assertRaises(ValueError):
            ns["finish_combine"](ep, (ep_out, addend, _FakeLiveScalar(4), token, True), addend=addend)

    def test_dual_channel_tbo_defers_strip1_shared_behind_ch1_combine(self):
        barriers: list[tuple[str, str]] = []

        def record_barrier(anchor, deps):
            barriers.append((anchor.tag, deps[0].tag))
            trace_ref.append(f"order_barrier:{anchor.tag}<-{deps[0].tag}")

        def slice_bases(bases, start, end):
            return (
                _FakeTensor(bases[0].rows[start:end], tag=f"enc_v[{start}:{end}]"),
                bases[1],
                _FakeTensor(bases[2].rows[start:end], tag=f"enc_m[{start}:{end}]"),
            )

        def steer_shared(out, steering, scale):
            return _FakeTensor([[v * (1.0 + scale.rows[r][0]) for v in row] for r, row in enumerate(out.rows)])

        trace_ref: list[str] = []
        ns = _extract_class_methods(
            DECODER_PATH,
            "PreparedLayer",
            {
                "_slice_dp_ep_tbo_strip",
                "_run_dp_ep_ffn",
                "_run_dp_ep_ffn_tbo_dual_channel",
                "_run_dp_ep_ffn_tbo",
            },
            {
                "torch": _fake_torch(),
                "order_barrier": record_barrier,
                "_slice_encoded_bases": slice_bases,
                "_slice_dp_ep_shared_encoded_bases": lambda bases, start, strip_len, _s_tok: slice_bases(bases, start, start + strip_len),
                "steer_shared_expert": steer_shared,
            },
        )

        def make_layer(trace: list[str], *, num_strips: int, strip_tokens: int, dual: bool, deferred: bool):
            nonlocal trace_ref
            trace_ref = trace
            layer = types.SimpleNamespace(
                ep_num_strips=num_strips,
                ep_strip_tokens=strip_tokens,
                ep_tail_live=_FakeLiveScalar(strip_tokens),
                ep_a2a=_StrictEpChannel("ch0", trace, deferred_addend=deferred),
                ep_a2a_alt=_StrictEpChannel("ch1", trace, deferred_addend=deferred) if dual else None,
            )

            def router_projection(x):
                trace.append(f"router_proj:{x.shape[0]}")
                return _FakeTensor([[row[0] * 0.5] for row in x.rows])

            def router(logits, image_mask=None, num_valid_tokens=None):
                n_valid = logits.shape[0] if num_valid_tokens is None else num_valid_tokens.value
                trace.append(f"router:{n_valid}/{logits.shape[0]}")
                ids = _FakeTensor([[idx % 4 if idx < n_valid else -1] for idx in range(logits.shape[0])])
                weights = _FakeTensor([
                    [1.0 + row[0] if idx < n_valid else 0.0] for idx, row in enumerate(logits.rows)
                ])
                return types.SimpleNamespace(ids=ids, weights=weights)

            def shared(x, live_tokens=None, encoded_bases=None):
                n_valid = x.shape[0] if live_tokens is None else live_tokens.value
                src = x if encoded_bases is None else encoded_bases[0]
                tag = "preq" if encoded_bases is not None else "raw"
                trace.append(f"shared({tag}):{n_valid}/{src.shape[0]}")
                return _FakeTensor([
                    [v * 2.0 + 1.0 for v in row] if idx < n_valid else [0.0] * len(row)
                    for idx, row in enumerate(src.rows)
                ], tag=f"shared_{tag}_{len(trace)}")

            shared.accepts_live_tokens = True

            def experts(vals, ids, weights, a_scales=None, **kw):
                trace.append(f"experts:{vals.shape[0]}")
                return _FakeTensor([
                    [v * w[0] + float(i[0]) for v in row]
                    for row, i, w in zip(vals.rows, ids.rows, weights.rows)
                ])

            layer.router_projection = router_projection
            layer.router = router
            layer.shared = shared
            layer.experts = experts
            for name in (
                "_slice_dp_ep_tbo_strip",
                "_run_dp_ep_ffn",
                "_run_dp_ep_ffn_tbo_dual_channel",
                "_run_dp_ep_ffn_tbo",
            ):
                setattr(layer, name, types.MethodType(ns[name], layer))
            return layer

        # 1. Exact parity + overlap order on 2 strips (8 = 4 + 4) with raw & prequantized bases.
        norm8 = _FakeTensor([[float(r + c) for c in range(4)] for r in range(8)], tag="norm8")
        enc_bases = (
            _FakeEncodedBase([[float(r + c) for c in range(4)] for r in range(8)], tag="enc_v"),
            _FakeEncodedBase([[1.0] for _ in range(8)], tag="enc_s"),
            _FakeEncodedBase([[1.0] for _ in range(8)], tag="enc_m"),
        )
        ref_trace: list[str] = []
        ref_layer = make_layer(ref_trace, num_strips=1, strip_tokens=8, dual=False, deferred=False)
        ref_route = ref_layer.router(ref_layer.router_projection(norm8))
        ref_out = ref_layer._run_dp_ep_ffn(norm8, ref_route.ids, ref_route.weights)

        deferred_trace: list[str] = []
        barriers.clear()
        deferred_layer = make_layer(deferred_trace, num_strips=2, strip_tokens=4, dual=True, deferred=True)
        deferred_out = deferred_layer._run_dp_ep_ffn_tbo(norm8, shared_encoded_bases=enc_bases)
        self.assertEqual(deferred_out, ref_out)
        self.assertEqual(deferred_layer.ep_a2a.state, "idle")
        self.assertEqual(deferred_layer.ep_a2a_alt.state, "idle")
        self.assertEqual(deferred_layer.ep_a2a_alt.combine_start_addends, [None])
        self.assertIsNotNone(deferred_layer.ep_a2a_alt.combine_finish_addends[0])
        self.assertEqual(
            deferred_trace,
            [
                "router_proj:4",
                "router:4/4",
                "ch0.start_dispatch:0",
                "router_proj:4",
                "router:4/4",
                "ch1.start_dispatch:0",
                "shared(preq):4/4",
                "ch0.finish_dispatch:0",
                "experts:4",
                "ch0.start_combine:0",
                "ch1.finish_dispatch:0",
                "experts:4",
                "ch1.start_combine:0",
                "order_barrier:norm8[4:8]<-ch1.token",
                "order_barrier:enc_v<-ch1.token",
                "order_barrier:enc_m<-ch1.token",
                "shared(preq):4/4",
                "ch0.finish_combine:0",
                "ch1.finish_combine:0",
            ],
        )
        # ch0.finish_combine depends on deferred shared_1 + ch1._token; ch1.finish_combine depends on out_0.
        shared_1_out = deferred_layer.ep_a2a_alt.combine_finish_addends[0]
        self.assertIn(shared_1_out, deferred_layer.ep_a2a.combine_finish_deps[0])
        self.assertIn(deferred_layer.ep_a2a_alt._token, deferred_layer.ep_a2a.combine_finish_deps[0])

        # 2. Odd padded tail strip (7 = 4 + 3+1pad) across all live_local boundaries + steering.
        norm7 = _FakeTensor([[float(r * 2 + c + 1) for c in range(4)] for r in range(7)], tag="norm7")
        scale7 = _FakeTensor([[0.1 * (r + 1)] for r in range(7)], tag="scale7")
        for live_n in (0, 1, 3, 4, 5, 7, None):
            live_arg = None if live_n is None else _FakeLiveScalar(live_n)
            leg_trace: list[str] = []
            leg_layer = make_layer(leg_trace, num_strips=2, strip_tokens=4, dual=True, deferred=False)
            leg_layer.ep_tail_live = _FakeLiveScalar(3)
            leg_out = leg_layer._run_dp_ep_ffn_tbo(norm7, live_local=live_arg, steering=True, token_scale=scale7)

            def_trace: list[str] = []
            def_layer = make_layer(def_trace, num_strips=2, strip_tokens=4, dual=True, deferred=True)
            def_layer.ep_tail_live = _FakeLiveScalar(3)
            def_out = def_layer._run_dp_ep_ffn_tbo(norm7, live_local=live_arg, steering=True, token_scale=scale7)
            self.assertEqual(def_out, leg_out, msg=f"mismatch at live_n={live_n}")
            self.assertEqual(def_layer.ep_a2a_alt.combine_start_addends, [None])
            self.assertEqual(
                def_trace.index("ch1.start_combine:0") < len(def_trace) - 1 - def_trace[::-1].index("shared(raw):" + (f"{max(0, min(3, live_n - 4))}/4" if live_n is not None else "3/4")),
                True,
            )

        # 3. Legacy fallback preserves old schedule when supports_deferred_combine_addend=False.
        legacy_trace: list[str] = []
        legacy_layer = make_layer(legacy_trace, num_strips=2, strip_tokens=4, dual=True, deferred=False)
        legacy_out = legacy_layer._run_dp_ep_ffn_tbo(norm8)
        self.assertEqual(legacy_out, ref_out)
        self.assertIsNotNone(legacy_layer.ep_a2a_alt.combine_start_addends[0])
        self.assertLess(legacy_trace.index("ch1.finish_dispatch:0"), legacy_trace.index("ch1.start_combine:0"))
        self.assertEqual(legacy_trace[10], "shared(raw):4/4")

    def test_dp_ep_cp_defers_half_b_shared_behind_ch1_combine(self):
        trace_ref: list[str] = []

        def record_barrier(anchor, deps):
            trace_ref.append(f"order_barrier:{anchor.tag}<-{deps[0].tag}")

        ns = _extract_class_methods(
            DECODER_PATH,
            "PreparedLayer",
            {"_run_dp_ep_cp"},
            {
                "torch": _fake_torch(),
                "order_barrier": record_barrier,
                "steer_attention": lambda x, s, sc: x,
                "steer_shared_expert": lambda x, s, sc: x,
            },
        )

        def run_cp(deferred: bool):
            nonlocal trace_ref
            trace: list[str] = []
            trace_ref = trace
            ch0 = _StrictEpChannel("ch0", trace, deferred_addend=deferred)
            ch1 = _StrictEpChannel("ch1", trace, deferred_addend=deferred)
            norm_a = _FakeTensor([[1.0, 2.0], [3.0, 4.0]], tag="ffn_norm_a")
            norm_b = _FakeTensor([[5.0, 6.0], [7.0, 8.0]], tag="ffn_norm_b")

            def attn_hc(res, pre_mix=None, pre_out=None):
                return res, res, res, res

            def ffn_hc(att, res, post, comb, pre_mix=None, pre_out=None):
                return res, post, comb, (norm_a if att.tag == "att_a" else norm_b)

            def router_projection(x):
                trace.append(f"router_proj:{x.tag}")
                return _FakeTensor([[row[0] * 0.25] for row in x.rows])

            def router(logits, image_mask=None, num_valid_tokens=None):
                n_valid = logits.shape[0] if num_valid_tokens is None else num_valid_tokens.value
                trace.append(f"router:{n_valid}")
                ids = _FakeTensor([[r] for r in range(logits.shape[0])])
                weights = _FakeTensor([[1.0 + row[0]] for row in logits.rows])
                return types.SimpleNamespace(ids=ids, weights=weights)

            def shared(x, live_tokens=None):
                n_valid = x.shape[0] if live_tokens is None else live_tokens.value
                trace.append(f"shared:{x.tag}:{n_valid}")
                return _FakeTensor([
                    [v * 3.0 + 0.5 for v in row] if r < n_valid else [0.0] * len(row)
                    for r, row in enumerate(x.rows)
                ], tag=f"shared_{x.tag}")

            shared.accepts_live_tokens = True

            def experts(vals, ids, weights, a_scales=None, **kw):
                trace.append(f"experts:{vals.tag}")
                return _FakeTensor([
                    [v * w[0] + float(i[0]) for v in row]
                    for row, i, w in zip(vals.rows, ids.rows, weights.rows)
                ], tag=f"ep_{vals.tag}")

            class _FakeAttn:
                mode = "prefill"
                ratio = 0

                def run_shard_qkv_q(self, x, **kw):
                    return x, x, None

                def init_window_cache(self, metadata, device):
                    return None

                def run_shard_mla_wo(self, q, kv, metadata, selection, **kw):
                    tag = "att_a" if kw["half_idx"] == 0 else "att_b"
                    return _FakeTensor([[0.0, 0.0], [0.0, 0.0]], tag=tag)

                def commit(self, lengths, records, metadata):
                    pass

            class _FakeLiveCounts:
                def __init__(self, value: int):
                    self.value = value

                def __getitem__(self, item):
                    return _FakeLiveScalar(self.value)

            layer = types.SimpleNamespace(
                shard_tokens=2,
                shard_offset_a=0,
                shard_offset_b=2,
                shard_rows_a=None,
                shard_rows_b=None,
                cp_zigzag=False,
                pipelined_attn="qkv_q",
                engram=None,
                has_image_mask=False,
                has_valid_tokens=True,
                steering=None,
                attention_hc=attn_hc,
                ffn_hc=ffn_hc,
                attention=_FakeAttn(),
                kv_gather_0=object(),
                kv_gather_1=object(),
                _gather_kv_shard=lambda gather, x, dependencies=(), reverse_ranks=False: x,
                router_projection=router_projection,
                router=router,
                shared=shared,
                experts=experts,
                ep_a2a=ch0,
                ep_a2a_alt=ch1,
                post=None,
            )
            layer._run_dp_ep_cp = types.MethodType(ns["_run_dp_ep_cp"], layer)
            res_a = _FakeTensor([[0.0, 0.0], [0.0, 0.0]], tag="res_a")
            res_b = _FakeTensor([[0.0, 0.0], [0.0, 0.0]], tag="res_b")
            pre_a = _FakeTensor([[1.0, 0.0]], tag="pre_a")
            pre_b = _FakeTensor([[1.0, 0.0]], tag="pre_b")
            metadata = types.SimpleNamespace(lengths=None, live_counts=_FakeLiveCounts(3))
            inc, _, _, _ = layer._run_dp_ep_cp(
                (res_a, res_b),
                (pre_a, pre_b),
                metadata,
                None,
                ((None, None), None, None),
                shard_inputs=None,
            )
            return inc[0], inc[4], trace, ch0, ch1

        leg_a, leg_b, leg_trace, _, leg_ch1 = run_cp(deferred=False)
        def_a, def_b, def_trace, def_ch0, def_ch1 = run_cp(deferred=True)

        self.assertEqual(def_a, leg_a)
        self.assertEqual(def_b, leg_b)
        self.assertEqual(def_ch1.combine_start_addends, [None])
        self.assertIsNotNone(def_ch1.combine_finish_addends[0])
        self.assertEqual(
            def_trace,
            [
                "router_proj:ffn_norm_a",
                "router:2",
                "ch0.start_dispatch:0",
                "shared:ffn_norm_a:2",
                "router_proj:ffn_norm_b",
                "router:1",
                "ch1.start_dispatch:0",
                "ch0.finish_dispatch:0",
                "experts:ffn_norm_a",
                "ch0.start_combine:0",
                "ch1.finish_dispatch:0",
                "experts:ffn_norm_b",
                "ch1.start_combine:0",
                "order_barrier:ffn_norm_b<-ch1.token",
                "shared:ffn_norm_b:1",
                "ch0.finish_combine:0",
                "ch1.finish_combine:0",
            ],
        )
        # Verify ch0.finish_dispatch is not blocked by shared_b, and ch0.finish_combine anchors shared_b.
        self.assertEqual(len(def_ch0.dispatch_finish_deps[0]), 2)  # (shared_a, ch1._token)
        self.assertIn(def_ch1.combine_finish_addends[0], def_ch0.combine_finish_deps[0])
        self.assertIn(def_ch1._token, def_ch0.combine_finish_deps[0])
        # Legacy path still places shared_b before ch0.finish_dispatch.
        self.assertIsNotNone(leg_ch1.combine_start_addends[0])
        self.assertLess(leg_trace.index("shared:ffn_norm_b:1"), leg_trace.index("ch0.finish_dispatch:0"))


if __name__ == "__main__":
    unittest.main()

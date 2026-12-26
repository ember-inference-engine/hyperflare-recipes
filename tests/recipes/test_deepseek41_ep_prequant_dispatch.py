# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU, FX storage-DAG, and wiring tests for DeepSeek-V4.1 pre-quantized MXFP8 EP dispatch."""

from collections import deque
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.collectives import (
    PreparedEpAllToAll,
    _ep_runtime_supports_prequant_mxfp8,
)
from hyperflare_recipes.recipes.deepseek41 import decoder
from ignition.preparation.compilation import _lower_storage


@torch.library.custom_op("flare::test_ep_prequant_shared_stub", mutates_args=("out",))
def _test_shared_stub(x_fp8: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_test_shared_stub.register_fake
def _fake_test_shared_stub(x_fp8, out):
    pass


class _FakePrequantEpRuntime:
    def __init__(
        self,
        *,
        world_size: int = 4,
        max_local_tokens: int = 64,
        hidden_size: int = 5120,
        topk: int = 8,
        dispatch_codec: str = "mxfp8",
        support_prequant: bool = True,
        support_shadow: bool = True,
    ):
        self.world_size = world_size
        self.local_experts = 64
        self.total_experts = world_size * 64
        self.max_local_tokens = max_local_tokens
        self.device = torch.device("cpu")
        self.layout = SimpleNamespace(
            max_local_tokens=max_local_tokens,
            hidden_size=hidden_size,
            topk=topk,
            dispatch_codec=dispatch_codec,
        )
        max_ep = world_size * max_local_tokens
        val_cols = hidden_size // 2 if dispatch_codec == "mxfp4" else hidden_size
        self._ep_values = torch.zeros((max_ep, val_cols), dtype=torch.uint8)
        self._ep_scales = (
            torch.zeros((max_ep, hidden_size // 32), dtype=torch.uint8)
            if dispatch_codec in ("mxfp8", "mxfp4")
            else None
        )
        self._ep_topk_ids = torch.zeros((max_ep, topk), dtype=torch.int32)
        self._ep_topk_weights = torch.zeros((max_ep, topk), dtype=torch.float32)
        self.ep_valid_tokens = torch.zeros((1,), dtype=torch.int32)
        self.prime_calls: list[dict] = []
        self.dispatch_calls: list[dict] = []
        self._support_prequant = support_prequant
        self._support_shadow = support_shadow
        if not support_prequant:
            # Bind a legacy dispatch_start signature without x_q / x_sf.
            def _legacy_dispatch_start(
                x, topk_ids, topk_weights, *, live_local_tokens=None, max_local_tokens=None,
                shadow_local_expert_id=None, stream=None,
            ):
                self.dispatch_calls.append(
                    dict(x=x, topk_ids=topk_ids, topk_weights=topk_weights,
                         live_local_tokens=live_local_tokens, max_local_tokens=max_local_tokens,
                         shadow_local_expert_id=shadow_local_expert_id)
                )

            self.dispatch_start = _legacy_dispatch_start
            self.prime = self._legacy_prime

    def _legacy_prime(self, *, has_addend: bool = False, with_shadow_map: bool = False):
        self.prime_calls.append(dict(has_addend=has_addend, with_shadow_map=with_shadow_map))

    def prime(
        self,
        *,
        has_addend: bool = False,
        has_prequant_mxfp8: bool = False,
        with_shadow_map: bool = False,
    ):
        self.prime_calls.append(
            dict(
                has_addend=has_addend,
                has_prequant_mxfp8=has_prequant_mxfp8,
                with_shadow_map=with_shadow_map,
            )
        )

    def dispatch_start(
        self,
        x,
        topk_ids,
        topk_weights,
        *,
        x_q=None,
        x_sf=None,
        live_local_tokens=None,
        max_local_tokens=None,
        shadow_local_expert_id=None,
        stream=None,
    ):
        self.dispatch_calls.append(
            dict(
                x=x,
                x_q=x_q,
                x_sf=x_sf,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                live_local_tokens=live_local_tokens,
                max_local_tokens=max_local_tokens,
                shadow_local_expert_id=shadow_local_expert_id,
            )
        )

    def dispatch_wait(self, *, live_local_tokens=None, max_local_tokens=None, max_ep_tokens=None, stream=None):
        n = max_ep_tokens or (self.world_size * self.max_local_tokens)
        return SimpleNamespace(
            values=self._ep_values[:n],
            scales=None if self._ep_scales is None else self._ep_scales[:n],
            topk_ids=self._ep_topk_ids[:n],
            topk_weights=self._ep_topk_weights[:n],
            num_valid_tokens=self.ep_valid_tokens,
        )

    def combine_start(self, ep_out, *, max_ep_tokens=None, stream=None):
        pass

    def combine_wait(self, ep_out, *, out=None, addend=None, live_local_tokens=None,
                     max_local_tokens=None, max_ep_tokens=None, stream=None):
        return out if out is not None else torch.zeros_like(ep_out[: self.max_local_tokens])


def _storage_root(node):
    cur = node
    while isinstance(cur, torch.fx.Node) and cur.op == "call_function":
        target = cur.target
        if isinstance(target, torch._ops.OpOverload):
            schema = target._schema
            if schema.is_mutable or any(a.alias_info is not None for a in schema.returns):
                if cur.args and isinstance(cur.args[0], torch.fx.Node):
                    cur = cur.args[0]
                    continue
        break
    return cur


def _trace_storage_dag(fn):
    module = make_fx(
        fn, tracing_mode="fake", _allow_non_fake_inputs=True, _disable_torch_fn_metadata_mode=True
    )()
    calls = _lower_storage(module)
    call_names = [
        inv.target._schema.name
        if isinstance(inv.target, torch._ops.OpOverload)
        else getattr(inv.target, "__name__", str(inv.target))
        for inv in calls
    ]
    storage_nodes = []
    for node in module.graph.nodes:
        if node.op == "call_function" and node.target is torch.ops.flare.storage_call.default:
            reads = {_storage_root(x) for x in node.args[0] if isinstance(x, torch.fx.Node)}
            writes = {_storage_root(x) for x in node.args[1] if isinstance(x, torch.fx.Node)}
            handle = int(node.args[2])
            storage_nodes.append((handle, reads, writes))
    adj = {h: set() for h, _, _ in storage_nodes}
    n = len(storage_nodes)
    for i in range(n):
        hi, ri, wi = storage_nodes[i]
        for j in range(i + 1, n):
            hj, rj, wj = storage_nodes[j]
            if (wi & rj) or (wi & wj) or (ri & wj):
                adj[hi].add(hj)
    return call_names, adj


def _has_path(adj, start_idx: int, end_idx: int) -> bool:
    seen = {start_idx}
    q = deque([start_idx])
    while q:
        cur = q.popleft()
        if cur == end_idx:
            return True
        for nxt in adj.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return False


def test_runtime_detection_priming_and_fail_closed_validation():
    rt_prequant = _FakePrequantEpRuntime(support_prequant=True)
    rt_bf16 = _FakePrequantEpRuntime(support_prequant=False)
    rt_mxfp4 = _FakePrequantEpRuntime(dispatch_codec="mxfp4", support_prequant=True)

    assert _ep_runtime_supports_prequant_mxfp8(None) is False
    assert _ep_runtime_supports_prequant_mxfp8(rt_bf16) is False
    assert _ep_runtime_supports_prequant_mxfp8(rt_prequant) is True

    # Primed once across multiple layers sharing one runtime.
    ep0 = PreparedEpAllToAll(
        rt_prequant, max_local_tokens=16, hidden_size=5120, topk=8,
        dispatch_codec="mxfp8", has_addend=True, has_prequant_mxfp8=True,
    )
    ep1 = PreparedEpAllToAll(
        rt_prequant, max_local_tokens=16, hidden_size=5120, topk=8,
        dispatch_codec="mxfp8", has_addend=True, has_prequant_mxfp8=True,
    )
    assert ep0.supports_prequant_mxfp8 is True
    assert ep1.supports_prequant_mxfp8 is True
    assert len(rt_prequant.prime_calls) == 1
    assert rt_prequant.prime_calls[0]["has_prequant_mxfp8"] is True

    # Fail-closed construction on non-mxfp8 codec or legacy runtime.
    with pytest.raises(ValueError, match="dispatch_codec='mxfp8'"):
        PreparedEpAllToAll(
            rt_mxfp4, max_local_tokens=16, hidden_size=5120, topk=8,
            dispatch_codec="mxfp4", has_prequant_mxfp8=True,
        )
    with pytest.raises(RuntimeError, match="x_q and x_sf"):
        PreparedEpAllToAll(
            rt_bf16, max_local_tokens=16, hidden_size=5120, topk=8,
            dispatch_codec="mxfp8", has_prequant_mxfp8=True,
        )

    # Runtime dispatch forwarding (both normal and shadow).
    src = torch.zeros((16, 5120), dtype=torch.bfloat16)
    x_q = torch.zeros((16, 5120), dtype=torch.uint8)
    x_sf = torch.full((16, 160), 127, dtype=torch.uint8)
    ids = torch.zeros((16, 8), dtype=torch.int32)
    weights = torch.ones((16, 8), dtype=torch.float32)

    pending = ep0.start_dispatch(src, ids, weights, prequant_values=x_q, prequant_scales=x_sf)
    assert len(pending) == 7
    assert rt_prequant.dispatch_calls[-1]["x"] is None
    assert rt_prequant.dispatch_calls[-1]["x_q"] is x_q
    assert rt_prequant.dispatch_calls[-1]["x_sf"] is x_sf
    ep0.finish_dispatch(pending)

    # Shadow table + prequantized dispatch forwards both shadow_local_expert_id and (x_q, x_sf).
    shadow = torch.full((256,), -1, dtype=torch.int32)
    ep_shadow = PreparedEpAllToAll(
        rt_prequant, max_local_tokens=16, hidden_size=5120, topk=8,
        dispatch_codec="mxfp8", has_addend=True, has_prequant_mxfp8=True,
        shadow_local_expert_id=shadow,
    )
    pending_s = ep_shadow.start_dispatch(src, ids, weights, prequant_values=x_q, prequant_scales=x_sf)
    assert rt_prequant.dispatch_calls[-1]["x"] is None
    assert rt_prequant.dispatch_calls[-1]["x_q"] is x_q
    assert rt_prequant.dispatch_calls[-1]["x_sf"] is x_sf
    assert rt_prequant.dispatch_calls[-1]["shadow_local_expert_id"] is shadow
    ep_shadow.finish_dispatch(pending_s)

    # Fail-closed start_dispatch guards.
    with pytest.raises(ValueError, match="both prequant_values and prequant_scales"):
        ep0.start_dispatch(src, ids, weights, prequant_values=x_q)
    with pytest.raises(ValueError, match="prequant_values"):
        ep0.start_dispatch(src, ids, weights, prequant_values=src, prequant_scales=x_sf)
    with pytest.raises(ValueError, match="prequant_scales"):
        ep0.start_dispatch(
            src, ids, weights, prequant_values=x_q, prequant_scales=torch.zeros((16, 128), dtype=torch.uint8)
        )


def test_make_fx_lower_storage_dag_orders_prequant_dispatch_shared_and_wait(monkeypatch):
    """FX storage DAG enforces ep_dispatch_start_prequant -> shared(x_q.view(fp8)) -> ep_dispatch_wait."""
    rt = _FakePrequantEpRuntime(max_local_tokens=16, hidden_size=5120, topk=8)
    fake_stream = SimpleNamespace(cuda_stream=12345)
    ws = SimpleNamespace(auxiliary_stream=fake_stream, overlap=True)
    ep = PreparedEpAllToAll(
        rt, max_local_tokens=16, hidden_size=5120, topk=8,
        dispatch_codec="mxfp8", has_addend=True, has_prequant_mxfp8=True, workspace=ws,
    )
    norm = torch.zeros((16, 5120), dtype=torch.bfloat16)
    x_q = torch.zeros((16, 5120), dtype=torch.uint8)
    x_sf = torch.full((16, 160), 127, dtype=torch.uint8)
    ids = torch.zeros((16, 8), dtype=torch.int32)
    weights = torch.ones((16, 8), dtype=torch.float32)

    def fn():
        x_fp8_view = x_q.view(torch.float8_e4m3fn)
        pending = ep.start_dispatch(
            norm, ids, weights, prequant_values=x_q, prequant_scales=x_sf
        )
        shared_out = torch.empty_like(norm)
        _test_shared_stub(x_fp8_view, shared_out)
        vals, scales, _, _ = ep.finish_dispatch(pending, dependencies=(shared_out,))
        return vals, scales, shared_out

    call_names, adj = _trace_storage_dag(fn)
    start_idx = next(i for i, n in enumerate(call_names) if "ep_dispatch_start_prequant" in n)
    shared_idx = next(i for i, n in enumerate(call_names) if "test_ep_prequant_shared_stub" in n)
    wait_idx = next(i for i, n in enumerate(call_names) if "ep_dispatch_wait" in n)

    assert _has_path(adj, start_idx, shared_idx), (
        "ep_dispatch_start_prequant must precede shared MLP reading x_q.view(fp8) via order_barrier"
    )
    assert _has_path(adj, shared_idx, wait_idx), (
        "shared MLP must precede ep_dispatch_wait via dependencies=(shared_out,)"
    )

    # Negative control: dropping order_barrier breaks the edge into shared MLP reading x_q.view(fp8).
    monkeypatch.setattr(collectives, "order_barrier", lambda anchor, deps: None)
    call_names_nb, adj_nb = _trace_storage_dag(fn)
    start_nb = next(i for i, n in enumerate(call_names_nb) if "ep_dispatch_start_prequant" in n)
    shared_nb = next(i for i, n in enumerate(call_names_nb) if "test_ep_prequant_shared_stub" in n)
    assert not _has_path(adj_nb, start_nb, shared_nb)


def test_decoder_dp_ep_ffn_multi_strip_padded_tail_preserves_prequant():
    """Full strips forward zero-copy MXFP8 slices; padded tail strips preserve and pad prequant."""
    hidden = 512
    tokens = 384
    strip = 256
    norm = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    vals = torch.arange(tokens * hidden, dtype=torch.int64).remainder(251).to(torch.uint8).view(tokens, hidden)
    scales = torch.full((tokens, hidden // 32), 127, dtype=torch.uint8)
    ids = torch.zeros((tokens, 8), dtype=torch.int32)
    weights = torch.ones((tokens, 8), dtype=torch.float32)

    recorded = []

    class _TailEp:
        ep_valid_tokens = None

        def start_dispatch(
            self, source, route_ids, route_weights, *, prequant_values=None, prequant_scales=None,
            live_local=None, dependencies=(),
        ):
            recorded.append((source.shape[0], prequant_values, prequant_scales))
            return (source,)

        def finish_dispatch(self, pending, *, dependencies=()):
            src = pending[0]
            return (
                torch.zeros((src.shape[0], hidden), dtype=torch.uint8),
                None,
                ids[: src.shape[0]],
                weights[: src.shape[0]],
            )

        def combine(self, ep_out, *, addend=None, live_local=None):
            return addend

    layer = object.__new__(decoder.PreparedLayer)
    layer.ep_num_strips = 2
    layer.ep_strip_tokens = strip
    layer.ep_tail_live = torch.tensor([tokens - strip], dtype=torch.int32)
    layer.ep_a2a = _TailEp()
    layer.shared = lambda x, **kw: x
    layer.experts = lambda v, i, w, **kw: torch.zeros((v.shape[0], hidden), dtype=torch.bfloat16)

    out = layer._run_dp_ep_ffn(norm, ids, weights, ep_prequant=(vals, scales))
    assert out.shape == (tokens, hidden)
    assert len(recorded) == 2
    # Strip 0 (full 256 rows): zero-copy contiguous prequant slices.
    assert recorded[0][0] == strip
    assert recorded[0][1] is not None and recorded[0][1].is_contiguous()
    assert recorded[0][2] is not None and recorded[0][2].is_contiguous()
    assert torch.equal(recorded[0][1], vals[0:strip])
    assert torch.equal(recorded[0][2], scales[0:strip])
    # Strip 1 (padded tail 128 < 256 rows): preserves real rows, pads values=0 & scales=127.
    tail_len = tokens - strip
    assert recorded[1][0] == strip
    assert recorded[1][1] is not None and recorded[1][1].is_contiguous()
    assert recorded[1][2] is not None and recorded[1][2].is_contiguous()
    assert recorded[1][1].shape == (strip, hidden)
    assert recorded[1][2].shape == (strip, hidden // 32)
    assert torch.equal(recorded[1][1][:tail_len], vals[strip:tokens])
    assert torch.equal(recorded[1][1][tail_len:], torch.zeros((strip - tail_len, hidden), dtype=torch.uint8))
    assert torch.equal(recorded[1][2][:tail_len], scales[strip:tokens])
    assert torch.equal(recorded[1][2][tail_len:], torch.full((strip - tail_len, hidden // 32), 127, dtype=torch.uint8))


def test_decoder_dp_ep_ffn_forwarding_single_strip_and_dual_channel_tbo():
    """Verify _run_dp_ep_ffn, _run_dp_ep_ffn_tbo, and dual-channel TBO forward (x_q, x_sf) slices."""
    hidden = 512
    tokens = 256
    strip = 128
    norm = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    x_q = torch.randint(0, 255, (tokens, hidden), dtype=torch.uint8)
    x_sf = torch.full((tokens, hidden // 32), 127, dtype=torch.uint8)
    ids = torch.zeros((tokens, 8), dtype=torch.int32)
    weights = torch.ones((tokens, 8), dtype=torch.float32)

    class _RecorderEp:
        def __init__(self, tag):
            self.tag = tag
            self.starts = []
            self.supports_async_combine = True
            self.ep_valid_tokens = torch.tensor([strip], dtype=torch.int32)
            self._token = torch.zeros((1,), dtype=torch.uint8)

        def start_dispatch(
            self, source, route_ids, route_weights, *, prequant_values=None, prequant_scales=None,
            live_local=None, dependencies=(),
        ):
            self.starts.append((self.tag, source.shape[0], prequant_values, prequant_scales))
            return (source, prequant_values, prequant_scales)

        def finish_dispatch(self, pending, *, dependencies=()):
            src = pending[0]
            return (
                torch.zeros((src.shape[0], hidden), dtype=torch.uint8),
                torch.zeros((src.shape[0], hidden // 32), dtype=torch.uint8),
                ids[: src.shape[0]],
                weights[: src.shape[0]],
            )

        def combine(self, ep_out, *, addend=None, live_local=None):
            return addend

        def start_combine(self, ep_out, *, addend=None, live_local=None, dependencies=()):
            return addend

        def finish_combine(self, pending, *, dependencies=()):
            return pending

    # 1. Single-strip _run_dp_ep_ffn
    layer = object.__new__(decoder.PreparedLayer)
    layer.ep_num_strips = 1
    layer.ep_strip_tokens = tokens
    layer.ep_a2a = _RecorderEp("ch0")
    layer.shared = lambda x, **kw: x
    layer.experts = lambda v, i, w, **kw: torch.zeros((v.shape[0], hidden), dtype=torch.bfloat16)
    out = layer._run_dp_ep_ffn(norm, ids, weights, ep_prequant=(x_q, x_sf))
    assert out.shape == (tokens, hidden)
    assert len(layer.ep_a2a.starts) == 1
    assert layer.ep_a2a.starts[0][2] is x_q
    assert layer.ep_a2a.starts[0][3] is x_sf

    # 2. Dual-channel TBO (2 strips of 128 across ch0 and ch1)
    ch0 = _RecorderEp("ch0")
    ch1 = _RecorderEp("ch1")
    layer.ep_num_strips = 2
    layer.ep_strip_tokens = strip
    layer.ep_a2a = ch0
    layer.ep_a2a_alt = ch1
    layer.router_projection = lambda x: torch.zeros((x.shape[0], 16), dtype=torch.bfloat16)
    layer.router = lambda logits, **kw: SimpleNamespace(
        ids=ids[: logits.shape[0]], weights=weights[: logits.shape[0]]
    )
    out_tbo = layer._run_dp_ep_ffn_tbo(norm, ep_prequant=(x_q, x_sf))
    assert out_tbo.shape == (tokens, hidden)
    assert len(ch0.starts) == 1 and len(ch1.starts) == 1
    assert torch.equal(ch0.starts[0][2], x_q[0:128])
    assert torch.equal(ch0.starts[0][3], x_sf[0:128])
    assert torch.equal(ch1.starts[0][2], x_q[128:256])
    assert torch.equal(ch1.starts[0][3], x_sf[128:256])

    # 3. Single-channel TBO with odd padded tail (tokens=192, strip=128 -> strip 0 full, strip 1 padded)
    ch_single = _RecorderEp("single")
    layer.ep_a2a = ch_single
    layer.ep_a2a_alt = None
    layer.ep_tail_live = torch.tensor([64], dtype=torch.int32)
    out_odd = layer._run_dp_ep_ffn_tbo(norm[:192], ep_prequant=(x_q[:192], x_sf[:192]))
    assert out_odd.shape == (192, hidden)
    assert len(ch_single.starts) == 2
    # Strip 0 (full 128 rows) uses prequantized slice; strip 1 (64 rows padded to 128) pads vals=0 & scales=127.
    assert torch.equal(ch_single.starts[0][2], x_q[0:128])
    assert torch.equal(ch_single.starts[0][3], x_sf[0:128])
    assert ch_single.starts[1][2] is not None and ch_single.starts[1][2].shape == (128, hidden)
    assert ch_single.starts[1][3] is not None and ch_single.starts[1][3].shape == (128, hidden // 32)
    assert torch.equal(ch_single.starts[1][2][:64], x_q[128:192])
    assert torch.equal(ch_single.starts[1][2][64:], torch.zeros((64, hidden), dtype=torch.uint8))
    assert torch.equal(ch_single.starts[1][3][:64], x_sf[128:192])
    assert torch.equal(ch_single.starts[1][3][64:], torch.full((64, hidden // 32), 127, dtype=torch.uint8))


def test_prepared_layer_wires_ep_prequant_for_small_large_and_legacy_runtimes(monkeypatch):
    """PreparedLayer enables has_prequant_mxfp8 + ffn_hc emit_mxfp8 automatically when b12x supports it."""
    import b12x.norm.mhc as b12x_mhc

    hidden = 5120
    monkeypatch.setattr(
        b12x_mhc,
        "supports_split_lagged",
        lambda device, max_tokens, h, dtype: 1 <= int(max_tokens) <= 4096,
    )
    monkeypatch.setattr(decoder, "_split_mhc_qkv_encoded", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(decoder.collectives, "_roce", lambda _r: False)

    def _run_case(*, rows: int, shared_encoded, support_prequant: bool, dispatch_codec: str = "mxfp8"):
        monkeypatch.setattr(decoder, "_split_mhc_shared_encoded", lambda *a, **kw: shared_encoded)
        captured = {"split_mhc": [], "ep_a2a": []}

        class _Comp:
            plan = object()
            accepts_live_tokens = True
            supports_residual = False
            fused_addend = False
            ep_values = torch.empty((rows * 4, hidden), dtype=torch.uint8, device="meta")
            ep_scales = torch.empty((rows * 4, hidden // 32), dtype=torch.uint8, device="meta")
            ep_topk_ids = torch.empty((rows * 4, 8), dtype=torch.int32, device="meta")
            ep_topk_weights = torch.empty((rows * 4, 8), dtype=torch.float32, device="meta")
            uses_prequantized_scales = dispatch_codec in ("mxfp8", "mxfp4")
            world_size = 4
            max_local_tokens = rows
            max_ep_tokens = rows * 4

            def __init__(self, *a, **kw):
                self.kwargs = kw

            def functional(self, **kw):
                return self

            def live_count_tensor(self, n):
                return torch.tensor([n], dtype=torch.int32, device="meta")

        monkeypatch.setattr(
            decoder,
            "SplitLaggedMHC",
            lambda *a, **kw: (captured["split_mhc"].append(kw), _Comp(**kw))[1],
        )
        monkeypatch.setattr(
            decoder,
            "PreparedEpAllToAll",
            lambda *a, **kw: (captured["ep_a2a"].append(kw), _Comp(**kw))[1],
        )
        for name in (
            "PreparedMHC",
            "PreparedAttention",
            "UnquantizedProjection",
            "PreparedRouter",
            "PreparedRoutedExperts",
            "PreparedMLP",
            "PreparedMHCPost",
            "PreparedAllReduce",
        ):
            monkeypatch.setattr(decoder, name, lambda *a, **kw: _Comp(**kw))

        class _FakeArena(decoder.ScratchArena):
            def __init__(self):
                self.overlap = True

        text = dict(
            rms_norm_eps=1e-6,
            hc_eps=1e-6,
            hc_sinkhorn_iters=20,
            scoring_func="sigmoid",
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
            swiglu_limit=None,
        )
        residual_w = {
            f"hc_{p}_{k}": torch.empty(
                (24, 4 * hidden) if k == "fn" else ((3,) if k == "scale" else (24,)),
                dtype=torch.float32,
                device="meta",
            )
            for p in ("attn", "ffn")
            for k in ("fn", "scale", "base")
        }
        residual_w["attn_norm.weight"] = torch.empty((hidden,), dtype=torch.bfloat16, device="meta")
        residual_w["ffn_norm.weight"] = torch.empty((hidden,), dtype=torch.bfloat16, device="meta")
        weights = SimpleNamespace(
            config=SimpleNamespace(text=text),
            residual=residual_w,
            engram=None,
            attention={},
            experts=SimpleNamespace(
                router=torch.empty((256, hidden), dtype=torch.bfloat16, device="meta"),
                correction=None,
                vision_correction=None,
                experts=SimpleNamespace(num_experts=64),
                shared=SimpleNamespace(gate_up=object()),
            ),
        )

        def _hc_scratch(r):
            return SimpleNamespace(
                residual=torch.empty((r, 4, hidden), dtype=torch.bfloat16, device="meta"),
                normalized=torch.empty((r, hidden), dtype=torch.bfloat16, device="meta"),
                post=torch.empty((r, 4), dtype=torch.float32, device="meta"),
                comb=torch.empty((r, 4, 4), dtype=torch.float32, device="meta"),
                rows=lambda n: _hc_scratch(n),
            )

        scratch = SimpleNamespace(
            residual=torch.empty((rows, 4, hidden), dtype=torch.bfloat16, device="meta"),
            attention_hc=_hc_scratch(rows),
            ffn_hc=_hc_scratch(rows),
            attention=SimpleNamespace(output=torch.empty((rows, hidden), dtype=torch.bfloat16, device="meta")),
            attention_output=torch.empty((rows, hidden), dtype=torch.bfloat16, device="meta"),
            router_logits=torch.empty((rows, 256), dtype=torch.bfloat16, device="meta"),
            router=SimpleNamespace(
                ids=torch.empty((rows, 8), dtype=torch.int32, device="meta"),
                weights=torch.empty((rows, 8), dtype=torch.float32, device="meta"),
                rows=lambda n: SimpleNamespace(
                    ids=torch.empty((n, 8), dtype=torch.int32, device="meta"),
                    weights=torch.empty((n, 8), dtype=torch.float32, device="meta"),
                ),
            ),
            routed=torch.empty((rows, hidden), dtype=torch.bfloat16, device="meta"),
            shared=SimpleNamespace(
                gate_up=torch.empty((rows, 3072), dtype=torch.bfloat16, device="meta"),
                intermediate=torch.empty((rows, 1536), dtype=torch.bfloat16, device="meta"),
                output=torch.empty((rows, hidden), dtype=torch.bfloat16, device="meta"),
                rows=lambda n: SimpleNamespace(
                    gate_up=torch.empty((n, 3072), dtype=torch.bfloat16, device="meta"),
                    intermediate=torch.empty((n, 1536), dtype=torch.bfloat16, device="meta"),
                    output=torch.empty((n, hidden), dtype=torch.bfloat16, device="meta"),
                ),
            ),
            mlp_partial=torch.empty((rows, hidden), dtype=torch.bfloat16, device="meta"),
            mlp_output=torch.empty((rows, hidden), dtype=torch.bfloat16, device="meta"),
            pre_mix=torch.empty((rows, 4), dtype=torch.float32, device="meta"),
            attn_mix=torch.empty((rows, 4), dtype=torch.float32, device="meta"),
        )
        ep_rt = _FakePrequantEpRuntime(
            max_local_tokens=rows,
            hidden_size=hidden,
            topk=8,
            dispatch_codec=dispatch_codec,
            support_prequant=support_prequant,
        )
        layer = decoder.PreparedLayer(
            3,
            weights,
            None,
            scratch,
            SimpleNamespace(live_counts=None),
            SimpleNamespace(config=SimpleNamespace(text=text)),
            SimpleNamespace(),
            shard=SimpleNamespace(rank=0, world_size=4),
            mode="verify",
            runtime=None,
            coordinator=None,
            session=SimpleNamespace(),
            name="layer3",
            workspace=_FakeArena(),
            carry=True,
            defer_post=True,
            dp_ep=True,
            ep_runtime=ep_rt,
            ep_dispatch_codec=dispatch_codec,
        )
        return layer, captured

    # 1. Small batch (rows=16, shared A16 so shared_uses_prequant=False): ep_uses_prequant still True,
    #    and ffn_hc emits rowwise MXFP8 without wasting MMA scale packing.
    layer_small, cap_small = _run_case(rows=16, shared_encoded=None, support_prequant=True)
    assert layer_small.shared_uses_prequant is False
    assert layer_small.ep_uses_prequant is True
    assert cap_small["ep_a2a"][0]["has_prequant_mxfp8"] is True
    ffn_hc_small = cap_small["split_mhc"][1]
    assert ffn_hc_small.get("emit_mxfp8") is True
    assert not ffn_hc_small.get("emit_mxfp8_mma", False)

    # 2. Large batch (rows=64, shared quantized): both shared_uses_prequant and ep_uses_prequant True,
    #    ffn_hc emits both rowwise and MMA scales once for both consumers.
    layer_large, cap_large = _run_case(rows=64, shared_encoded=("enc",), support_prequant=True)
    assert layer_large.shared_uses_prequant is True
    assert layer_large.ep_uses_prequant is True
    assert cap_large["ep_a2a"][0]["has_prequant_mxfp8"] is True
    ffn_hc_large = cap_large["split_mhc"][1]
    assert ffn_hc_large.get("emit_mxfp8") is True
    assert ffn_hc_large.get("emit_mxfp8_mma") is True

    # 3. Runtime without x_q / x_sf on dispatch_start: ep_uses_prequant stays False cleanly.
    layer_bf16, cap_bf16 = _run_case(rows=16, shared_encoded=None, support_prequant=False)
    assert layer_bf16.ep_uses_prequant is False
    assert cap_bf16["ep_a2a"][0]["has_prequant_mxfp8"] is False
    assert not cap_bf16["split_mhc"][1].get("emit_mxfp8", False)

    # 4. Non-MXFP8 dispatch codec (mxfp4): ep_uses_prequant stays False cleanly.
    layer_fp4, cap_fp4 = _run_case(
        rows=64, shared_encoded=("enc",), support_prequant=True, dispatch_codec="mxfp4"
    )
    assert layer_fp4.ep_uses_prequant is False
    assert cap_fp4["ep_a2a"][0]["has_prequant_mxfp8"] is False

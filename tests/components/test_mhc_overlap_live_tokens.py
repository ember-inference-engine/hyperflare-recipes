# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit, FX storage-lowering, and PreparedLayer tests for SplitLaggedMHC live_tokens gating."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import mhc_overlap
from hyperflare_recipes.components.mhc import MHCWeights
from hyperflare_recipes.recipes.deepseek41 import decoder
from ignition.preparation.compilation import _lower_storage


def _make_split_mhc(
    monkeypatch,
    *,
    tokens: int = 512,
    hidden: int = 5120,
    emit_mxfp8: bool = True,
    emit_mxfp8_mma: bool = True,
    live_tokens_gating: bool = True,
    backend_supports_live: bool = True,
    backend_supports_mma: bool = True,
):
    import b12x.norm.mhc as b12x_mhc

    monkeypatch.setattr(b12x_mhc, "supports_split_lagged", lambda *a, **kw: True)
    monkeypatch.setattr(b12x_mhc, "split_lagged_partials_shape", lambda t, h: (t, 80, 32))
    monkeypatch.setattr(mhc_overlap, "record_numeric_tensor", lambda *a, **kw: None)
    finalizers = []
    monkeypatch.setattr(
        mhc_overlap, "register_finalizer", lambda session, fn: finalizers.append(fn)
    )
    monkeypatch.setattr(
        mhc_overlap,
        "supports_split_lagged_live_tokens",
        lambda: backend_supports_live,
    )

    residual = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    weights = MHCWeights(
        fn=torch.zeros((24, 4 * hidden), dtype=torch.float32),
        scale=torch.ones((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
    )

    class _FakeArena(mhc_overlap.ScratchArena):
        overlap = True
        auxiliary_stream = SimpleNamespace(cuda_stream=7)

    workspace = _FakeArena.__new__(_FakeArena)
    op = mhc_overlap.SplitLaggedMHC(
        (residual,),
        weights,
        session=object(),
        workspace=workspace,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-6,
        emit_mxfp8=emit_mxfp8,
        emit_mxfp8_mma=emit_mxfp8_mma,
        live_tokens_gating=live_tokens_gating,
    )
    return op, finalizers, residual, backend_supports_mma


def _has_path(adj, start_idx: int, end_idx: int) -> bool:
    seen = {start_idx}
    queue = deque([start_idx])
    while queue:
        cur = queue.popleft()
        if cur == end_idx:
            return True
        for nxt in adj.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return False


def test_supports_split_lagged_live_tokens_probe(monkeypatch):
    import b12x.norm.mhc as b12x_mhc

    def post_with(ordinal, hidden, pre_only, eps, dtype, *, has_live_tokens=False):
        return None

    def post_without(ordinal, hidden, pre_only, eps, dtype):
        return None

    def ro_with(ordinal, hidden, rms_eps, hc_eps, iters, *, has_live_tokens=False):
        return None

    def ro_without(ordinal, hidden, rms_eps, hc_eps, iters):
        return None

    monkeypatch.setattr(b12x_mhc, "compile_cluster_post_y_norm", post_with)
    monkeypatch.setattr(b12x_mhc, "compile_readonly_fn_sinkhorn", ro_with)
    assert mhc_overlap.supports_split_lagged_live_tokens() is True

    monkeypatch.setattr(b12x_mhc, "compile_readonly_fn_sinkhorn", ro_without)
    assert mhc_overlap.supports_split_lagged_live_tokens() is False

    monkeypatch.setattr(b12x_mhc, "compile_cluster_post_y_norm", post_without)
    monkeypatch.setattr(b12x_mhc, "compile_readonly_fn_sinkhorn", ro_with)
    assert mhc_overlap.supports_split_lagged_live_tokens() is False


@pytest.mark.parametrize("backend_supports_live", [True, False])
def test_split_lagged_mhc_finalize_and_live_tokens_dispatch(
    monkeypatch, backend_supports_live: bool
):
    import b12x.norm.mhc as b12x_mhc
    import b12x.preparation as b12x_prep

    op, finalizers, residual, _ = _make_split_mhc(
        monkeypatch,
        tokens=512,
        hidden=256,
        emit_mxfp8=True,
        emit_mxfp8_mma=True,
        live_tokens_gating=True,
        backend_supports_live=backend_supports_live,
    )
    assert op.live_tokens_gating is backend_supports_live

    post_calls = []
    ro_calls = []

    if backend_supports_live:

        def fake_post(
            ordinal,
            hidden,
            pre_only,
            eps,
            dtype,
            *,
            cluster_size=None,
            emit_mxfp8=False,
            emit_mxfp8_mma=False,
            has_live_tokens=False,
        ):
            post_calls.append((emit_mxfp8, emit_mxfp8_mma, has_live_tokens))
            return ("post_runner", has_live_tokens)

        def fake_ro(
            ordinal,
            hidden,
            rms_eps,
            hc_eps,
            iters,
            *,
            max_tokens=None,
            has_live_tokens=False,
        ):
            ro_calls.append((max_tokens, has_live_tokens))
            return ("ro_runner", has_live_tokens)
    else:

        def fake_post(
            ordinal,
            hidden,
            pre_only,
            eps,
            dtype,
            *,
            cluster_size=None,
            emit_mxfp8=False,
            emit_mxfp8_mma=False,
        ):
            post_calls.append((emit_mxfp8, emit_mxfp8_mma, False))
            return ("post_runner", False)

        def fake_ro(ordinal, hidden, rms_eps, hc_eps, iters, *, max_tokens=None):
            ro_calls.append((max_tokens, False))
            return ("ro_runner", False)

    runners = {}
    monkeypatch.setattr(b12x_mhc, "compile_cluster_post_y_norm", fake_post)
    monkeypatch.setattr(b12x_mhc, "compile_readonly_fn_sinkhorn", fake_ro)
    monkeypatch.setattr(b12x_prep, "load_programs", lambda r: None)
    monkeypatch.setattr(mhc_overlap, "_SPLIT_MHC_RUNNERS", runners)

    finalizers[0]()
    assert post_calls == [(True, True, backend_supports_live)]
    assert len(ro_calls) == 1
    assert ro_calls[0][1] is backend_supports_live

    post_keys = [k for k in runners if k[0] == "post_y"]
    ro_keys = [k for k in runners if k[0] == "fn_sink"]
    assert len(post_keys) == 1 and len(ro_keys) == 1
    assert (len(post_keys[0]) == 10) is backend_supports_live
    assert (len(ro_keys[0]) == 8) is backend_supports_live

    pre_mix = torch.zeros((512, 4), dtype=torch.float32)
    live = torch.tensor([160], dtype=torch.int32)
    seen = []
    monkeypatch.setattr(
        mhc_overlap,
        "_mhc_cluster_post_y_norm_mxfp8_mma",
        lambda *args: seen.append(("post_mma", args)),
    )
    monkeypatch.setattr(
        mhc_overlap,
        "_start_mhc_fn_sinkhorn",
        lambda *args: seen.append(("start_sinkhorn", args)),
    )
    monkeypatch.setattr(
        mhc_overlap,
        "_join_mhc_fn_sinkhorn",
        lambda *args: seen.append(("join_sinkhorn", args)),
    )
    monkeypatch.setattr(mhc_overlap, "order_barrier", lambda anchor, deps: None)

    if backend_supports_live:
        out, y, av, asc, smma = op.post_y_norm(
            residual, pre_mix=pre_mix, return_mma=True, live_tokens=live
        )
        assert seen[-1][0] == "post_mma" and seen[-1][1][-1] is live
        pending = op.start_sinkhorn(out, y, live_tokens=live)
        assert pending.live_tokens is not None
        assert torch.equal(pending.live_tokens, live)
        assert seen[-1][0] == "start_sinkhorn" and seen[-1][1][-1] is pending.live_tokens
        op.finish_sinkhorn(pending, y)
        assert seen[-1][0] == "join_sinkhorn" and seen[-1][1][-1] is pending.live_tokens
    else:
        with pytest.raises(ValueError, match="live_tokens_gating=True"):
            op.post_y_norm(residual, pre_mix=pre_mix, return_mma=True, live_tokens=live)
        with pytest.raises(ValueError, match="live_tokens_gating=True"):
            op.start_sinkhorn(residual, torch.zeros((512, 256), dtype=torch.bfloat16), live_tokens=live)


def _storage_root(node: torch.fx.Node) -> torch.fx.Node:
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
    adj: dict[int, set[int]] = {h: set() for h, _, _ in storage_nodes}
    n = len(storage_nodes)
    for i in range(n):
        hi, ri, wi = storage_nodes[i]
        for j in range(i + 1, n):
            hj, rj, wj = storage_nodes[j]
            if (wi & rj) or (wi & wj) or (ri & wj):
                adj[hi].add(hj)
    return call_names, adj, storage_nodes


def test_split_lagged_mhc_live_tokens_fx_storage_lowering_keeps_order_and_keepalive(
    monkeypatch,
):
    """Real make_fx + _lower_storage confirms start -> consumer -> join order and live keepalive."""
    op, _, residual, _ = _make_split_mhc(
        monkeypatch,
        tokens=256,
        hidden=256,
        emit_mxfp8=True,
        emit_mxfp8_mma=True,
        live_tokens_gating=True,
        backend_supports_live=True,
    )
    op._native_mxfp8_mma = True
    pre_mix = torch.zeros((256, 4), dtype=torch.float32)
    live_counts = torch.tensor([128, 128], dtype=torch.int32)

    @torch.library.custom_op("flare::test_split_mhc_live_consumer", mutates_args=("dst",))
    def _consumer_stub(src: torch.Tensor, dst: torch.Tensor) -> None:
        pass

    @_consumer_stub.register_fake
    def _fake_consumer_stub(src, dst):
        pass

    def traced_block():
        live_tok = live_counts[:1]
        out, y, av, asc, smma = op.post_y_norm(
            residual, pre_mix=pre_mix, return_mma=True, live_tokens=live_tok
        )
        pending = op.start_sinkhorn(out, y, live_tokens=live_tok)
        dst = torch.empty_like(y)
        _consumer_stub(y, dst)
        post, comb, next_mix = op.finish_sinkhorn(pending, dst)
        return out, post, comb, next_mix, av, asc, smma

    call_names, adj, storage_nodes = _trace_storage_dag(traced_block)

    idx_post = next(
        i for i, name in enumerate(call_names) if "mhc_cluster_post_y_norm_mxfp8_mma" in name
    )
    idx_start = next(
        i for i, name in enumerate(call_names) if "start_mhc_fn_sinkhorn" in name
    )
    idx_cons = next(
        i for i, name in enumerate(call_names) if "test_split_mhc_live_consumer" in name
    )
    idx_join = next(
        i for i, name in enumerate(call_names) if "join_mhc_fn_sinkhorn" in name
    )

    assert _has_path(adj, idx_post, idx_start)
    assert _has_path(adj, idx_start, idx_cons)
    assert _has_path(adj, idx_cons, idx_join)

    # Confirm the materialized snapshot of live_tokens is read by both start and join.
    reads_by_handle = {h: r for h, r, _ in storage_nodes}
    snapshot_nodes = {
        n
        for n in reads_by_handle[idx_start]
        if n.op == "call_function" and "snapshot" in str(n.target)
    }
    assert snapshot_nodes, f"expected flare.snapshot in start_mhc_fn_sinkhorn reads: {reads_by_handle[idx_start]}"
    assert snapshot_nodes <= reads_by_handle[idx_join]


def test_prepared_layer_wires_split_mhc_live_tokens_and_forwards_in_call(monkeypatch):
    """Verify PreparedLayer enables live_tokens_gating on SplitLaggedMHC + final PreparedMHCPost."""
    import b12x.norm.mhc as b12x_mhc

    def _run_init_case(
        *,
        rows: int,
        mode: str,
        has_live_counts: bool,
        backend_supports_live: bool,
        defer_post: bool = False,
    ):
        hidden = 5120
        captured: dict[str, list] = {"split_mhc": [], "post": []}

        class _FakeSplitLagged:
            def __init__(self, *args, **kwargs):
                captured["split_mhc"].append(dict(kwargs))
                self.live_tokens_gating = bool(kwargs.get("live_tokens_gating", False))
                self.native_mxfp8_mma = False

            def functional(self):
                return self

        class _FakePost:
            def __init__(self, *args, **kwargs):
                captured["post"].append(dict(kwargs))
                self.live_tokens_gating = bool(kwargs.get("live_tokens_gating", False))

            def functional(self):
                return self

        class _Stub:
            def __init__(self, *args, **kwargs):
                self.plan = object()
                self.accepts_live_tokens = True
                self.supports_residual = False
                self.uses_prequantized_scales = False
                self.world_size = 4
                self.max_local_tokens = rows
                self.dispatch_codec = "mxfp8"
                self.topk = 8
                self.ep_scale_dtype = torch.uint8
                max_ep = rows * 4
                self.max_ep_tokens = max_ep
                self.ep_values = torch.empty((max_ep, hidden), dtype=torch.uint8, device="meta")
                self.ep_scales = torch.empty((max_ep, hidden // 32), dtype=torch.uint8, device="meta")
                self.ep_topk_ids = torch.empty((max_ep, 8), dtype=torch.int32, device="meta")
                self.ep_topk_weights = torch.empty((max_ep, 8), dtype=torch.float32, device="meta")
                self.ep_valid_tokens = torch.empty((1,), dtype=torch.int32, device="meta")

            def functional(self, *args, **kwargs):
                return self

        class _FakeArena(decoder.ScratchArena):
            overlap = True
            auxiliary_stream = SimpleNamespace(cuda_stream=1)

        monkeypatch.setattr(b12x_mhc, "supports_split_lagged", lambda *a, **kw: True)
        monkeypatch.setattr(
            decoder, "supports_split_lagged_live_tokens", lambda: backend_supports_live
        )
        monkeypatch.setattr(decoder, "SplitLaggedMHC", _FakeSplitLagged)
        monkeypatch.setattr(decoder, "PreparedMHCPost", _FakePost)
        monkeypatch.setattr(decoder, "PreparedAttention", _Stub)
        monkeypatch.setattr(decoder, "UnquantizedProjection", _Stub)
        monkeypatch.setattr(decoder, "PreparedRouter", _Stub)
        monkeypatch.setattr(decoder, "PreparedRoutedExperts", _Stub)
        monkeypatch.setattr(decoder, "PreparedMLP", _Stub)
        monkeypatch.setattr(decoder, "PreparedAllReduce", _Stub)
        monkeypatch.setattr(decoder, "_split_mhc_qkv_encoded", lambda *a, **kw: None)
        monkeypatch.setattr(decoder, "_split_mhc_shared_encoded", lambda *a, **kw: None)
        monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)
        monkeypatch.setattr(
            decoder.PreparedFusedMhcAllReducePostYNorm,
            "fits",
            staticmethod(lambda *a, **kw: False),
        )
        monkeypatch.setattr(decoder, "PreparedEpAllToAll", _Stub)

        hc_scratch = SimpleNamespace(
            residual=torch.zeros((rows, 4, hidden), dtype=torch.bfloat16),
            post=torch.zeros((rows, 4), dtype=torch.float32),
            comb=torch.zeros((rows, 4, 4), dtype=torch.float32),
            normalized=torch.zeros((rows, hidden), dtype=torch.bfloat16),
        )
        shared_scratch = SimpleNamespace(
            gate_up=torch.zeros((rows, 1024), dtype=torch.bfloat16),
            intermediate=torch.zeros((rows, 512), dtype=torch.bfloat16),
            output=torch.zeros((rows, hidden), dtype=torch.bfloat16),
            rows=lambda n: SimpleNamespace(
                gate_up=torch.zeros((n, 1024), dtype=torch.bfloat16),
                intermediate=torch.zeros((n, 512), dtype=torch.bfloat16),
                output=torch.zeros((n, hidden), dtype=torch.bfloat16),
            ),
        )
        scratch = SimpleNamespace(
            attention_hc=hc_scratch,
            ffn_hc=hc_scratch,
            attention=SimpleNamespace(output=torch.zeros((rows, hidden), dtype=torch.bfloat16)),
            attention_output=torch.zeros((rows, hidden), dtype=torch.bfloat16),
            mlp_partial=torch.zeros((rows, hidden), dtype=torch.bfloat16),
            mlp_output=torch.zeros((rows, hidden), dtype=torch.bfloat16),
            residual=torch.zeros((rows, 4, hidden), dtype=torch.bfloat16),
            pre_mix=torch.zeros((rows, 4), dtype=torch.float32),
            attn_mix=torch.zeros((rows, 4), dtype=torch.float32),
            router_logits=torch.zeros((rows, 384), dtype=torch.float32),
            router=SimpleNamespace(
                logits=torch.zeros((rows, 384), dtype=torch.float32),
                ids=torch.zeros((rows, 8), dtype=torch.int32),
                weights=torch.zeros((rows, 8), dtype=torch.float32),
                rows=lambda n: SimpleNamespace(
                    ids=torch.zeros((n, 8), dtype=torch.int32),
                    weights=torch.zeros((n, 8), dtype=torch.float32),
                ),
            ),
            routed=torch.zeros((rows, hidden), dtype=torch.bfloat16),
            shared=shared_scratch,
        )
        weights = SimpleNamespace(
            residual={
                "attn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
                "ffn_norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
                "hc_attn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
                "hc_attn_scale": torch.ones((3,), dtype=torch.float32),
                "hc_attn_base": torch.zeros((24,), dtype=torch.float32),
                "hc_ffn_fn": torch.zeros((24, 4 * hidden), dtype=torch.float32),
                "hc_ffn_scale": torch.ones((3,), dtype=torch.float32),
                "hc_ffn_base": torch.zeros((24,), dtype=torch.float32),
            },
            attention={},
            experts=SimpleNamespace(
                router=SimpleNamespace(),
                correction=None,
                vision_correction=None,
                experts=SimpleNamespace(num_experts=96, _is_offloaded_layer_scales=False),
                shared=SimpleNamespace(),
            ),
            engram=None,
            steering=None,
        )
        text_cfg = {
            "rms_norm_eps": 1e-6,
            "hc_rms_eps": 1e-20,
            "hc_eps": 1e-6,
            "hc_sinkhorn_iters": 20,
            "scoring_func": "sigmoid",
            "norm_topk_prob": True,
            "num_experts": 384,
            "num_experts_per_tok": 8,
            "routed_scaling_factor": 1.0,
            "swiglu_limit": 0.0,
        }
        pool = SimpleNamespace(config=SimpleNamespace(text=text_cfg))
        metadata = SimpleNamespace(
            live_counts=torch.tensor([rows // 2], dtype=torch.int32)
            if has_live_counts
            else None,
            token_ids=torch.zeros((rows,), dtype=torch.int32),
        )
        layer = decoder.PreparedLayer(
            42,
            weights,
            None,
            scratch,
            metadata,
            pool,
            SimpleNamespace(),
            shard=SimpleNamespace(rank=0, world_size=4),
            mode=mode,
            runtime=None,
            coordinator=None,
            session=SimpleNamespace(),
            name="layer42",
            workspace=_FakeArena.__new__(_FakeArena),
            carry=True,
            defer_post=defer_post,
            dp_ep=True,
            ep_runtime=SimpleNamespace(
                local_experts=96, dispatch_codec="mxfp8", max_local_tokens=rows
            ),
            ep_dispatch_codec="mxfp8",
        )
        return layer, captured

    # 1. Verify, tokens >= 32 (both C=32 rows=64 and wide rows=512), live_counts present, backend supported -> enabled.
    for active_rows in (64, 512):
        _, cap_on = _run_init_case(
            rows=active_rows, mode="verify", has_live_counts=True, backend_supports_live=True
        )
        assert len(cap_on["split_mhc"]) == 2
        assert cap_on["split_mhc"][0].get("live_tokens_gating") is True
        assert cap_on["split_mhc"][1].get("live_tokens_gating") is True
        assert cap_on["post"][0].get("live_tokens_gating") is True

    # 2. Below 32 tokens -> disabled.
    _, cap_small = _run_init_case(
        rows=16, mode="verify", has_live_counts=True, backend_supports_live=True
    )
    assert not cap_small["split_mhc"][0].get("live_tokens_gating", False)
    assert not cap_small["split_mhc"][1].get("live_tokens_gating", False)
    assert not cap_small["post"][0].get("live_tokens_gating", False)

    # 3. Decode mode -> disabled.
    _, cap_dec = _run_init_case(
        rows=256, mode="decode", has_live_counts=True, backend_supports_live=True
    )
    assert not cap_dec["split_mhc"][0].get("live_tokens_gating", False)
    assert not cap_dec["post"][0].get("live_tokens_gating", False)

    # 4. Backend without has_live_tokens -> disabled cleanly.
    _, cap_no_be = _run_init_case(
        rows=512, mode="verify", has_live_counts=True, backend_supports_live=False
    )
    assert not cap_no_be["split_mhc"][0].get("live_tokens_gating", False)
    assert not cap_no_be["split_mhc"][1].get("live_tokens_gating", False)
    assert not cap_no_be["post"][0].get("live_tokens_gating", False)

    # 5. PreparedLayer.__call__ forwards live_counts[:1] through split_mhc (both dp_ep and TP4).
    for dp_ep in (True, False):
        events = []

        class _RecSplit:
            def __init__(self, tag):
                self.tag = tag
                self.live_tokens_gating = True
                self.native_mxfp8_mma = False

            def post_y_norm(self, *args, pre_mix, live_tokens=None):
                events.append((self.tag, "post_y_norm", live_tokens))
                res = args[0] if len(args) == 1 else args[1]
                return res, torch.zeros((res.shape[0], res.shape[2]), dtype=res.dtype), None, None

            def start_sinkhorn(self, res, trig, trig2=None, *, live_tokens=None):
                events.append((self.tag, "start_sinkhorn", live_tokens))
                return SimpleNamespace(pre_out=torch.zeros((res.shape[0], 4)))

            def finish_sinkhorn(self, pending, dep):
                n = pending.pre_out.shape[0]
                return (
                    torch.zeros((n, 4)),
                    torch.zeros((n, 4, 4)),
                    torch.zeros((n, 4)),
                )

        class _RecPost:
            live_tokens_gating = True

            def __call__(self, out, res, post, comb, *, live_tokens=None):
                events.append(("post", "call", live_tokens))
                return res

        layer = object.__new__(decoder.PreparedLayer)
        layer.engram = None
        layer.dp_ep = dp_ep
        layer.dp_ep_cp = False
        layer.row_shard_dma = False
        layer.row_shard_roce = False
        layer.pipelined_attn_hc = False
        layer.pipelined_ffn = False
        layer.pipelined_attn = None
        layer.split_mhc = True
        layer.has_image_mask = False
        layer.has_valid_tokens = True
        layer.shared_uses_prequant = False
        layer.concurrent_shared = None
        layer.attention_hc = _RecSplit("attn")
        layer.ffn_hc = _RecSplit("ffn")
        layer.post = _RecPost()
        layer.attention = lambda y, meta, sel, **kw: (y, (), sel)
        layer.attention_reduce = lambda x, **kw: x
        layer.router_projection = lambda y: torch.zeros((y.shape[0], 384))
        layer.router = lambda logits, **kw: SimpleNamespace(
            ids=torch.zeros((logits.shape[0], 8), dtype=torch.int32),
            weights=torch.ones((logits.shape[0], 8)),
            selected_logits=None,
        )
        layer._run_dp_ep_ffn = lambda y, ids, w, **kw: y
        layer._ep_local_routes = lambda ids, w: (ids, w)
        layer.experts = lambda y, ids, w, **kw: y
        layer.shared = lambda y, **kw: y
        layer.mlp_reduce = lambda x, **kw: x

        rows = 256
        hidden = 128
        res = torch.zeros((rows, 4, hidden), dtype=torch.bfloat16)
        pre_mix = torch.zeros((rows, 4), dtype=torch.float32)
        meta = SimpleNamespace(live_counts=torch.tensor([99], dtype=torch.int32))
        layer((res,), pre_mix, meta, None, None)

        assert [e[:2] for e in events] == [
            ("attn", "post_y_norm"),
            ("attn", "start_sinkhorn"),
            ("ffn", "post_y_norm"),
            ("ffn", "start_sinkhorn"),
            ("post", "call"),
        ]
        for _, _, lt in events:
            assert lt is not None and int(lt.item()) == 99

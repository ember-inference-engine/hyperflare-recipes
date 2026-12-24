# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for DeepSeek-V4.1 router-ahead overlap, mHC Sinkhorn barriers, MXFP8 MoE tuning, and page-table/mask hoisting."""

from collections import deque
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import collectives, expert_overlap, mhc_overlap, moe
from hyperflare_recipes.fixtures import fused_moe as moe_fixtures
from hyperflare_recipes.recipes.deepseek41 import attention as ds41_attention
from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder
from ignition.preparation.compilation import _lower_storage


@torch.library.custom_op("flare::test_t3_norm_write", mutates_args=("out",))
def _t3_norm_write(inp: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_t3_norm_write.register_fake
def _fake_t3_norm_write(inp, out):
    pass


@torch.library.custom_op("flare::test_t3_router_proj", mutates_args=("logits",))
def _t3_router_proj(norm: torch.Tensor, logits: torch.Tensor) -> None:
    pass


@_t3_router_proj.register_fake
def _fake_t3_router_proj(norm, logits):
    pass


@torch.library.custom_op("flare::test_t3_router_topk", mutates_args=("ids", "weights"))
def _t3_router_topk(logits: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> None:
    pass


@_t3_router_topk.register_fake
def _fake_t3_router_topk(logits, ids, weights):
    pass


@torch.library.custom_op("flare::test_t3_experts", mutates_args=("out",))
def _t3_experts(norm: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_t3_experts.register_fake
def _fake_t3_experts(norm, ids, weights, out):
    pass


@torch.library.custom_op("flare::test_t3_main_use", mutates_args=("out",))
def _t3_main_use(inp: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_t3_main_use.register_fake
def _fake_t3_main_use(inp, out):
    pass


def _storage_root(node: torch.fx.Node) -> torch.fx.Node:
    cur = node
    while isinstance(cur, torch.fx.Node) and cur.op == "call_function":
        name = cur.target._schema.name if isinstance(cur.target, torch._ops.OpOverload) else ""
        if name.startswith(("aten::view", "aten::slice", "aten::as_strided", "aten::expand", "aten::reshape", "aten::alias")):
            if cur.args and isinstance(cur.args[0], torch.fx.Node):
                cur = cur.args[0]
                continue
        break
    return cur


def _trace_storage_dag(fn):
    module = make_fx(fn, tracing_mode="fake", _allow_non_fake_inputs=True, _disable_torch_fn_metadata_mode=True)()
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
    for i, (hi, ri, wi) in enumerate(storage_nodes):
        for hj, rj, wj in storage_nodes[i + 1:]:
            if (wi & rj) or (wi & wj) or (ri & wj):
                adj[hi].add(hj)
    return call_names, adj


def _has_dep_path(adj, src: int, dst: int) -> bool:
    seen = {src}
    queue = deque([src])
    while queue:
        cur = queue.popleft()
        if cur == dst:
            return True
        for nxt in adj.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return False


def _make_shared_expert(defer_launch: bool) -> expert_overlap.ConcurrentSharedExpert:
    owner = object.__new__(expert_overlap.ConcurrentSharedExpert)
    owner.activation = "swiglu"
    owner.limit = float("inf")
    owner.round_silu = False
    owner.launch_order = int(defer_launch)
    owner.weights = [torch.zeros((2, 4), dtype=torch.bfloat16), torch.zeros((4, 2), dtype=torch.bfloat16)]
    owner.scales = [None, None]
    owner.gains = [None, None]
    owner.activation_scales = [None, None]
    owner.scale_kinds = [0, 0]
    owner.plans = [1, 2, 3]
    owner.stream_handle = 11
    owner.quantizers = [0, 0]
    owner.encoding_offsets = [0, 0, 0]
    owner.fused_down_layout = None
    owner.outputs = None
    owner.output_layouts = (
        ((2, 4), (4, 1), torch.bfloat16),
        ((2, 2), (2, 1), torch.bfloat16),
        ((2, 4), (4, 1), torch.bfloat16),
    )
    owner.workspace_nbytes = 16
    owner.encoded_layouts = []
    return owner


@pytest.mark.parametrize("split_mhc", [False, True])
@pytest.mark.parametrize("defer_launch", [False, True])
def test_deepseek41_layer_orders_router_ahead_of_concurrent_shared(monkeypatch, split_mhc, defer_launch):
    layer = object.__new__(ds41_decoder.PreparedLayer)
    layer.engram = layer.boundary = layer.post = None
    layer.has_image_mask = layer.has_valid_tokens = False
    layer.pipelined_ffn = layer.pipelined_attn_hc = layer.row_shard_dma = layer.row_shard_roce = False
    layer.dp_ep = layer.ep_local_only = False
    layer.pipelined_attn = None
    layer.split_mhc = split_mhc
    layer.defer_mlp_reduce = False
    layer.ffn_fused_mhc = None
    layer.attn_fused_mhc = None
    layer.concurrent_shared = _make_shared_expert(defer_launch)
    layer.shared = None

    residual = torch.zeros((2, 4, 4), dtype=torch.bfloat16)
    pre_mix = torch.zeros((2, 4), dtype=torch.float32)
    metadata = SimpleNamespace(token_ids=torch.zeros(2, dtype=torch.int64))
    selection = (torch.zeros((2, 1), dtype=torch.int32), None, None)

    if split_mhc:
        layer.attention_hc = SimpleNamespace(
            native_mxfp8_mma=False,
            post_y_norm=lambda *args, **kw: (residual, torch.zeros((2, 4), dtype=torch.bfloat16), None, None),
            start_sinkhorn=lambda res, trig: SimpleNamespace(pre_out=torch.zeros((2, 4), dtype=torch.float32)),
            finish_sinkhorn=lambda pend, dep: (
                torch.zeros((2, 4), dtype=torch.float32),
                torch.zeros((2, 4, 4), dtype=torch.float32),
                torch.zeros((2, 4), dtype=torch.float32),
            ),
        )
        layer.ffn_hc = SimpleNamespace(
            post_y_norm=lambda x, res, post, comb, pre_mix: (
                res,
                (out := torch.empty((2, 4), dtype=torch.bfloat16), _t3_norm_write(x, out))[0],
                None,
                None,
            ),
            start_sinkhorn=lambda res, *args: SimpleNamespace(pre_out=torch.zeros((2, 4), dtype=torch.float32)),
            finish_sinkhorn=lambda pend, dep: (
                torch.zeros((2, 4), dtype=torch.float32),
                torch.zeros((2, 4, 4), dtype=torch.float32),
                torch.zeros((2, 4), dtype=torch.float32),
            ),
        )
    else:
        layer.attention_hc = lambda *args, **kw: (
            residual,
            torch.zeros((2, 4), dtype=torch.float32),
            torch.zeros((2, 4, 4), dtype=torch.float32),
            torch.zeros((2, 4), dtype=torch.bfloat16),
        )

        def _ffn_hc(x, res, post, comb, **kw):
            out = torch.empty((2, 4), dtype=torch.bfloat16)
            _t3_norm_write(x, out)
            return res, post, comb, out

        layer.ffn_hc = _ffn_hc

    layer.attention = lambda x, m, sel, **kw: (x, x, sel)
    layer.attention_reduce = lambda x, **kw: x

    def _router_proj(norm):
        logits = torch.empty((2, 4), dtype=torch.float32)
        _t3_router_proj(norm, logits)
        return logits

    def _router(logits, **kw):
        ids = torch.empty((2, 2), dtype=torch.int32)
        weights = torch.empty((2, 2), dtype=torch.float32)
        _t3_router_topk(logits, ids, weights)
        return SimpleNamespace(ids=ids, weights=weights, selected_logits=weights)

    def _experts(norm, ids, weights, **kw):
        out = torch.empty((2, 4), dtype=torch.bfloat16)
        _t3_experts(norm, ids, weights, out)
        return out

    layer.router_projection = _router_proj
    layer.router = _router
    layer.experts = _experts
    layer.mlp_reduce = lambda x, **kw: x

    def forward():
        incoming, _, _, _ = layer((residual,), pre_mix, metadata, None, selection)
        return incoming[0]

    names, adj = _trace_storage_dag(forward)
    proj_i = names.index("flare::test_t3_router_proj")
    start_i = names.index("flare::start_shared_expert")
    topk_i = names.index("flare::test_t3_router_topk")
    exp_i = names.index("flare::test_t3_experts")
    join_i = names.index("flare::join_shared_expert")

    assert _has_dep_path(adj, proj_i, start_i)
    assert _has_dep_path(adj, start_i, topk_i)
    assert _has_dep_path(adj, start_i, exp_i)
    assert _has_dep_path(adj, exp_i, join_i)

    # Negative control 1: dropping dependencies loses router_projection -> start_shared_expert.
    orig_start = layer.concurrent_shared.start
    monkeypatch.setattr(
        layer.concurrent_shared,
        "start",
        lambda src, *, anchors=(), dependencies=(): orig_start(src, anchors=anchors, dependencies=()),
    )
    names_nd, adj_nd = _trace_storage_dag(forward)
    assert not _has_dep_path(
        adj_nd,
        names_nd.index("flare::test_t3_router_proj"),
        names_nd.index("flare::start_shared_expert"),
    )

    # Negative control 2: dropping anchors loses start_shared_expert -> router_topk.
    monkeypatch.setattr(
        layer.concurrent_shared,
        "start",
        lambda src, *, anchors=(), dependencies=(): orig_start(src, anchors=(), dependencies=dependencies),
    )
    names_na, adj_na = _trace_storage_dag(forward)
    assert not _has_dep_path(
        adj_na,
        names_na.index("flare::start_shared_expert"),
        names_na.index("flare::test_t3_router_topk"),
    )


@pytest.mark.parametrize("with_trigger2", [False, True])
def test_split_lagged_mhc_start_sinkhorn_orders_ahead_of_main_stream(monkeypatch, with_trigger2):
    sl = object.__new__(mhc_overlap.SplitLaggedMHC)
    sl.partials_shape = (1, 2, 4)
    sl.weights = SimpleNamespace(
        fn=torch.zeros((4, 4), dtype=torch.bfloat16),
        scale=torch.zeros(4, dtype=torch.float32),
        base=torch.zeros(4, dtype=torch.float32),
    )
    sl.rms_eps = 1e-6
    sl.hc_eps = 1e-6
    sl.sinkhorn_iters = 20
    sl.stream_handle = 17

    residual = torch.zeros((2, 4, 4), dtype=torch.bfloat16)
    trigger = torch.zeros((2, 4), dtype=torch.bfloat16)
    trigger2 = torch.zeros((2, 4), dtype=torch.bfloat16) if with_trigger2 else None

    def forward():
        pending = sl.start_sinkhorn(residual, trigger, trigger2)
        out = torch.empty_like(trigger)
        _t3_main_use(trigger2 if with_trigger2 else trigger, out)
        post, comb, pre = sl.finish_sinkhorn(pending, out)
        return out, post, comb, pre

    names, adj = _trace_storage_dag(forward)
    start_i = names.index("flare::start_mhc_fn_sinkhorn")
    main_i = names.index("flare::test_t3_main_use")
    join_i = names.index("flare::join_mhc_fn_sinkhorn")
    assert _has_dep_path(adj, start_i, main_i)
    assert _has_dep_path(adj, main_i, join_i)

    # Negative control: removing order_barrier drops start_mhc_fn_sinkhorn -> main_use.
    monkeypatch.setattr(mhc_overlap, "order_barrier", lambda anchor, deps: None)
    names_no, adj_no = _trace_storage_dag(forward)
    assert not _has_dep_path(
        adj_no,
        names_no.index("flare::start_mhc_fn_sinkhorn"),
        names_no.index("flare::test_t3_main_use"),
    )


def test_quantize_mxfp8_rows_matches_ue8m0_dequantization():
    gen = torch.Generator(device="cpu").manual_seed(1234)
    x = torch.randn((4, 128), generator=gen, dtype=torch.bfloat16)
    x[1, :32] = 0.0
    x[2, 32:64] *= 1e-3
    x[3, 64:96] *= 50.0

    q_u8, scales_u8 = moe_fixtures._quantize_mxfp8_rows(x)
    assert q_u8.shape == (4, 128) and q_u8.dtype == torch.uint8 and q_u8.is_contiguous()
    assert scales_u8.shape == (4, 4) and scales_u8.dtype == torch.uint8 and scales_u8.is_contiguous()

    q_f32 = q_u8.view(torch.float8_e4m3fn).float().reshape(4, 4, 32)
    assert torch.isfinite(q_f32).all()
    scale_f32 = torch.ldexp(torch.ones_like(scales_u8, dtype=torch.float32), scales_u8.to(torch.int32) - 127)
    dequant = (q_f32 * scale_f32.unsqueeze(-1)).reshape(4, 128)
    rel_err = (dequant - x.float()).abs() / x.float().abs().clamp_min(1e-2)
    assert float(rel_err.max()) < 0.15
    assert torch.equal(dequant[1, :32], torch.zeros(32))


def test_moe_benchmark_call_binds_prequant_mxfp8_only_for_fq_false_compact(monkeypatch):
    class _Session:
        def __init__(self):
            self.cache = {}

        def resource(self, key, factory):
            if key not in self.cache:
                self.cache[key] = factory()
            return self.cache[key]

    session = _Session()
    monkeypatch.setattr(moe_fixtures, "benchmark_resource", lambda sess, key, fn: sess.resource(key, fn))
    monkeypatch.setattr(moe_fixtures, "planned_scratch", lambda specs, ws: torch.empty(16, dtype=torch.uint8))

    source = torch.zeros((8, 128), dtype=torch.bfloat16)
    experts = SimpleNamespace(
        num_experts=16,
        has_csf_blocks=False,
        w1_blockscale=torch.zeros(1),
        w2_blockscale=torch.zeros(1),
    )

    def _make_state(*, compact: bool, fq: bool):
        captured = {}

        def _bind(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(run=lambda: None)

        return (
            SimpleNamespace(
                compact_launches=object() if compact else None,
                config=SimpleNamespace(compact_fuse_input_quantization=fq),
                scratch=SimpleNamespace(
                    scratch_specs=lambda: (),
                    caps=SimpleNamespace(max_tokens=8),
                ),
                bind=_bind,
                run=lambda binding: None,
            ),
            captured,
        )

    # First prime the shared ("moe_inputs", name) entry through scale_expansion_benchmark_call,
    # mirroring CSF-compressed W4A8 tuning order where scale expansion runs before MoE execution.
    import b12x.preparation as b12x_prep

    monkeypatch.setattr(b12x_prep, "capture_benchmark_call", lambda call: call)
    scale_state = SimpleNamespace(bind=lambda **kw: SimpleNamespace(run=lambda: None))
    moe_fixtures.scale_expansion_benchmark_call(
        scale_state,
        source=source,
        experts=experts,
        top_k=4,
        session=session,
        name="layer0.experts",
        allocate_router=moe.RouterScratch.allocate,
        router_plan=None,
        prequant_mxfp8=True,
    )

    fq_false_state, fq_false_bound = _make_state(compact=True, fq=False)
    call_false = moe_fixtures.benchmark_call(
        fq_false_state,
        source=source,
        experts=experts,
        top_k=4,
        session=session,
        name="layer0.experts",
        workspace=None,
        allocate_router=moe.RouterScratch.allocate,
        router_plan=None,
        prequant_mxfp8=True,
    )
    assert "prequant_a_values" in fq_false_bound
    assert "prequant_a_scales" in fq_false_bound
    assert fq_false_bound["prequant_a_values"].shape == (8, 128)
    assert fq_false_bound["prequant_a_scales"].shape == (8, 4)
    call_false.produce()
    operands = call_false.owners[0]
    assert torch.equal(fq_false_bound["prequant_a_values"], operands.prequant_a_values_fixture)
    assert torch.equal(fq_false_bound["prequant_a_scales"], operands.prequant_a_scales_fixture)

    fq_true_state, fq_true_bound = _make_state(compact=True, fq=True)
    moe_fixtures.benchmark_call(
        fq_true_state,
        source=source,
        experts=experts,
        top_k=4,
        session=session,
        name="layer0.experts",
        workspace=None,
        allocate_router=moe.RouterScratch.allocate,
        router_plan=None,
        prequant_mxfp8=True,
    )
    assert "prequant_a_values" not in fq_true_bound
    assert "prequant_a_scales" not in fq_true_bound

    dynamic_state, dynamic_bound = _make_state(compact=False, fq=False)
    moe_fixtures.benchmark_call(
        dynamic_state,
        source=source,
        experts=experts,
        top_k=4,
        session=session,
        name="layer0.experts",
        workspace=None,
        allocate_router=moe.RouterScratch.allocate,
        router_plan=None,
        prequant_mxfp8=True,
    )
    assert "prequant_a_values" not in dynamic_bound
    assert "prequant_a_scales" not in dynamic_bound


def test_prepared_routed_experts_sets_prequant_mxfp8_invocation_key(monkeypatch):
    invocations = []
    scale_invocations = []

    class _FakePlan:
        def request(self, **kw):
            return SimpleNamespace(name=kw["name"], benchmark_call=kw.get("benchmark_call"))

    monkeypatch.setattr(moe.fused_moe, "materialize_scale_templates", lambda experts: None)
    monkeypatch.setattr(moe, "record_numeric_tensor", lambda tensor: None)
    monkeypatch.setattr(moe, "declare", lambda session, reqs: None)
    monkeypatch.setattr(moe, "register_finalizer", lambda session, cb, **kw: None)
    monkeypatch.setattr(
        moe.fused_moe,
        "plan_scale_expansion",
        lambda experts, **kw: (scale_invocations.append(dict(kw["invocation"])), _FakePlan())[1],
    )
    monkeypatch.setattr(
        moe.fused_moe,
        "plan_execution",
        lambda **kw: (invocations.append(dict(kw["invocation"])), _FakePlan())[1],
    )
    monkeypatch.setattr(moe.fused_moe, "supports_prequant_a4", lambda *a, **kw: False)

    experts = SimpleNamespace(
        num_experts=16,
        hidden_size=128,
        has_csf_blocks=True,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="token", a16_max_tokens=0)),
        w1_fp4=None,
        w2_fp4=None,
        w1_blockscale=None,
        w2_blockscale=None,
        w1_alphas=None,
        w2_alphas=None,
        a1_gscale=None,
        a2_gscale=None,
        representation=None,
        nvfp4_csf=None,
    )
    src = torch.zeros((4, 128), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.full((4, 2), 0.5, dtype=torch.float32)
    out = torch.zeros((4, 128), dtype=torch.bfloat16)

    moe.PreparedRoutedExperts(src, experts, ids, weights, out, session=None, name="e_off")
    moe.PreparedRoutedExperts(
        src, experts, ids, weights, out, session=None, name="e_on", prequant_mxfp8_benchmark=True
    )

    assert "tuning_prequant_mxfp8" not in invocations[0]
    assert invocations[1].get("tuning_prequant_mxfp8") is True
    assert "tuning_prequant_mxfp8" not in scale_invocations[1]

    with pytest.raises(ValueError, match="prequant_mxfp8_benchmark"):
        moe._strip_unsupported_ep_local_kwargs({"prequant_mxfp8_benchmark": True}, "Sm103RoutedExperts")
    assert moe._strip_unsupported_ep_local_kwargs({"prequant_mxfp8_benchmark": False}, "Sm103RoutedExperts") == {}


@pytest.mark.parametrize(
    "helper",
    [ds41_decoder._select_page_table_rows, ds41_attention._select_page_table_rows],
)
def test_select_page_table_rows_preserves_zero_copy_broadcast(helper):
    base = torch.arange(8, dtype=torch.int32).reshape(1, 8)
    broadcast = base.expand(16, 8)
    rows = torch.tensor([2, 5, 9, 12], dtype=torch.int64)

    sliced = helper(broadcast, rows)
    assert sliced.shape == (4, 8)
    assert sliced.stride(0) == 0
    assert sliced.data_ptr() == base.data_ptr()

    distinct = torch.arange(16 * 8, dtype=torch.int32).reshape(16, 8)
    selected = helper(distinct, rows)
    assert torch.equal(selected, torch.index_select(distinct, 0, rows))


def test_row_shard_dma_accepts_hoisted_image_mask_pair(monkeypatch):
    layer = object.__new__(ds41_decoder.PreparedLayer)
    layer.has_image_mask = True
    layer.shard_tokens = 2
    layer.shard_rows_a = torch.tensor([0, 2], dtype=torch.int64)
    layer.shard_rows_b = torch.tensor([1, 3], dtype=torch.int64)
    layer.engram = None
    layer.incoming_post = None
    layer.pipelined_attn_hc = False
    layer.pipelined_attn = "full"
    layer.attn_quantizer_plan = None
    layer.shard_offset_a = 0
    layer.shard_offset_b = 2
    layer.ffn_packed_gather = False

    mask_a = torch.tensor([True, False])
    mask_b = torch.tensor([False, True])
    seen_masks = []

    orig_index_select = torch.index_select

    def _guarded_index_select(tensor, dim, index):
        if tensor.dtype == torch.bool:
            raise AssertionError("row_shard_dma should not re-index hoisted (mask_a, mask_b)")
        return orig_index_select(tensor, dim, index)

    monkeypatch.setattr(torch, "index_select", _guarded_index_select)
    layer.attention_hc = lambda *args, **kw: (
        torch.zeros((2, 4, 4)),
        torch.zeros((2, 4)),
        torch.zeros((2, 4, 4)),
        torch.zeros((2, 4)),
    )
    layer.ffn_hc = lambda *args, **kw: (
        torch.zeros((2, 4, 4)),
        torch.zeros((2, 4)),
        torch.zeros((2, 4, 4)),
        torch.zeros((2, 4)),
    )
    layer.row_shard_attention = False
    _passthrough_cr = SimpleNamespace(
        start=lambda x, **kw: SimpleNamespace(output=x),
        finish=lambda pending, dep: pending.output,
    )
    layer.cr_attn_gather_0 = _passthrough_cr
    layer.cr_attn_gather_1 = _passthrough_cr
    layer.cr_att_0 = _passthrough_cr
    layer.cr_att_1 = _passthrough_cr
    layer.cr_ffn_vals_0 = _passthrough_cr
    layer.cr_ffn_meta_0 = _passthrough_cr
    layer.cr_ffn_vals_1 = _passthrough_cr
    layer.cr_ffn_meta_1 = _passthrough_cr
    layer.attention = SimpleNamespace(
        mode="decode",
        init_window_cache=lambda m, dev: None,
        run_half=lambda x, *a, **kw: x,
    )
    layer._unpack_attn_gathered = lambda x: (x, None)

    def _capture_ffn_shard(norm_sh, mask_sh, valid_sh):
        seen_masks.append(mask_sh)
        if len(seen_masks) == 2:
            raise StopIteration
        return norm_sh, norm_sh

    layer._prepare_ffn_shard = _capture_ffn_shard
    metadata = SimpleNamespace(
        token_ids=torch.tensor([129280, 1, 2, 129281]),
        live_counts=torch.tensor([4, 1], dtype=torch.int32),
    )
    with pytest.raises(StopIteration):
        layer._run_row_shard_dma(
            (torch.zeros((2, 4, 4)), torch.zeros((2, 4, 4))),
            (torch.zeros((2, 4)), torch.zeros((2, 4))),
            metadata,
            None,
            (None, None, None),
            image_mask=(mask_a, mask_b),
        )
    assert len(seen_masks) == 2
    assert seen_masks[0] is mask_a
    assert seen_masks[1] is mask_b


@pytest.mark.parametrize("offloaded", [False, True])
def test_split_mhc_omits_prequant_mxfp8_benchmark_for_offloaded_experts(monkeypatch, offloaded):
    expert_kwargs_seen = []

    class _Comp:
        plan = object()
        up_projection = SimpleNamespace(plan=object())
        activation_plan = object()
        down_projection = SimpleNamespace(plan=object())

        def functional(self, **kw):
            return self

    def _fake_experts(*args, **kwargs):
        expert_kwargs_seen.append(dict(kwargs))
        return _Comp()

    for attr in (
        "PreparedMHC",
        "SplitLaggedMHC",
        "PreparedAttention",
        "PreparedAllReduce",
        "UnquantizedProjection",
        "PreparedRouter",
        "PreparedMLP",
        "PreparedMHCPost",
    ):
        monkeypatch.setattr(ds41_decoder, attr, lambda *a, **kw: _Comp())
    import b12x.norm.mhc as b12x_mhc

    monkeypatch.setattr(ds41_decoder, "PreparedRoutedExperts", _fake_experts)
    monkeypatch.setattr(ds41_decoder, "_mhc_weights", lambda *a: None)
    monkeypatch.setattr(ds41_decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(ds41_decoder, "_is_roce_overlap_runtime", lambda rt: False)
    monkeypatch.setattr(ds41_decoder.collectives, "_roce", lambda rt: False)
    monkeypatch.setattr(b12x_mhc, "supports_split_lagged", lambda *a, **kw: True)
    monkeypatch.setattr(
        ds41_decoder.PreparedFusedMhcAllReducePostYNorm, "fits", staticmethod(lambda *a, **kw: False)
    )
    monkeypatch.setattr(ds41_decoder, "_split_mhc_qkv_encoded", lambda *a, **kw: None)
    monkeypatch.setattr(ds41_decoder, "ConcurrentSharedExpert", lambda *a, **kw: _Comp())

    class _FakeArena(ds41_decoder.ScratchArena):
        def __init__(self):
            self.overlap = True

    scratch = ds41_decoder.Scratch.allocate(8, 1, 4, "meta")
    text = dict(
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        swiglu_limit=10.0,
    )
    experts_obj = SimpleNamespace(_is_offloaded_layer_scales=offloaded)
    weights = SimpleNamespace(
        engram=None,
        attention={},
        residual={
            "attn_norm.weight": torch.empty(1, dtype=torch.bfloat16, device="meta"),
            "ffn_norm.weight": torch.empty(1, dtype=torch.bfloat16, device="meta"),
        },
        experts=SimpleNamespace(
            vision_correction=None,
            router=None,
            correction=None,
            experts=experts_obj,
            shared=None,
        ),
    )
    workspace = _FakeArena()
    metadata = SimpleNamespace(token_ids=torch.empty(8, device="meta"))
    layer = ds41_decoder.PreparedLayer(
        3,
        weights,
        None,
        scratch,
        metadata,
        SimpleNamespace(config=SimpleNamespace(text=text)),
        None,
        shard=SimpleNamespace(world_size=4),
        mode="decode",
        runtime=object(),
        coordinator=None,
        session=object(),
        name="layer3",
        workspace=workspace,
        carry=False,
        defer_post=True,
    )
    assert layer.split_mhc is True
    assert len(expert_kwargs_seen) == 1
    if offloaded:
        assert "prequant_mxfp8_benchmark" not in expert_kwargs_seen[0]
    else:
        assert expert_kwargs_seen[0].get("prequant_mxfp8_benchmark") is True

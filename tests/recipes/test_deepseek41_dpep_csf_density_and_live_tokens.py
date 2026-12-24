# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM120 GPU tests for DP-EP CSF routing density and mHC/MLA live_tokens wiring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import compressed_mla as cmla_comp
from hyperflare_recipes.components import mhc as mhc_comp
from hyperflare_recipes.components import moe as moe_comp
from hyperflare_recipes.fixtures import compressed_mla as cmla_fixtures
from hyperflare_recipes.fixtures import fused_moe as moe_fixtures


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 CUDA GPU required")
    return torch.device("cuda")


def test_strip_unsupported_ep_local_kwargs_handles_benchmark_ep_world_size() -> None:
    stripped = moe_comp._strip_unsupported_ep_local_kwargs(
        {
            "a": 1,
            "ep_local_world_size": 1,
            "ep_expert_layout": "interleaved",
            "benchmark_ep_world_size": 1,
            "benchmark_ep_layout": "interleaved",
            "benchmark_live_tokens": None,
        },
        "Sm103RoutedExperts",
    )
    assert stripped == {"a": 1}
    with pytest.raises(ValueError, match="benchmark_ep_world_size"):
        moe_comp._strip_unsupported_ep_local_kwargs(
            {"benchmark_ep_world_size": 4}, "Sm103RoutedExperts"
        )


def test_prepared_routed_experts_benchmark_ep_world_size_validation_and_invocation(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _FakePlan:
        def request(self, **kwargs):
            return SimpleNamespace(name=kwargs["name"], kwargs=kwargs)

    def _fake_plan_execution(*, experts, capacity, scale_expansion, invocation, routing, activation_mode):
        captured["capacity"] = capacity
        captured["invocation"] = invocation
        return _FakePlan()

    def _fake_plan_scale_expansion(experts, *, routes, ids_dtype, invocation):
        captured["scale_invocation"] = invocation
        return _FakePlan()

    monkeypatch.setattr(moe_comp.fused_moe, "materialize_scale_templates", lambda *_: None)
    monkeypatch.setattr(moe_comp.fused_moe, "plan_execution", _fake_plan_execution)
    monkeypatch.setattr(moe_comp.fused_moe, "plan_scale_expansion", _fake_plan_scale_expansion)
    monkeypatch.setattr(moe_comp, "declare", lambda *_: None)
    monkeypatch.setattr(moe_comp, "register_finalizer", lambda *_, **__: None)

    fake_experts = SimpleNamespace(
        num_experts=96,
        hidden_size=5120,
        device=torch.device("cpu"),
        has_csf_blocks=True,
        representation=None,
        nvfp4_csf=None,
        plan=SimpleNamespace(activation=SimpleNamespace(outer_scale="token", mode=SimpleNamespace(value="mxfp8"))),
        w1_fp4=torch.empty(1),
        w2_fp4=torch.empty(1),
        w1_blockscale=torch.empty(1),
        w2_blockscale=torch.empty(1),
        w1_alphas=torch.empty(1),
        w2_alphas=torch.empty(1),
        a1_gscale=torch.empty(1),
        a2_gscale=torch.empty(1),
    )
    source = torch.empty((1024, 5120), dtype=torch.float8_e4m3fn)
    a_scales = torch.empty((1024, 5120 // 32), dtype=torch.uint8)
    ids = torch.zeros((1024, 6), dtype=torch.int32)
    weights = torch.full((1024, 6), 1.0 / 6.0, dtype=torch.float32)
    output = torch.empty((1024, 5120), dtype=torch.bfloat16)

    moe_comp.PreparedRoutedExperts(
        source,
        fake_experts,
        ids,
        weights,
        output,
        session=SimpleNamespace(),
        name="dp_ep.experts",
        a_scales=a_scales,
        benchmark_live_tokens=256,
        benchmark_ep_world_size=4,
        benchmark_ep_layout="contiguous",
    )
    # ExecutionCapacity stays rank-global (ep_local_world_size=1) for DP-EP, while
    # P5 invocation and ExpertBenchmarkInputs carry true 1/4 EP routing sparsity.
    assert captured["capacity"].ep_local_world_size == 1
    assert captured["invocation"]["tuning_benchmark_ep_world_size"] == 4
    assert captured["invocation"]["tuning_benchmark_ep_layout"] == "contiguous"
    assert captured["scale_invocation"]["tuning_benchmark_ep_world_size"] == 4
    assert "tuning_ep_local_world_size" not in captured["invocation"]

    with pytest.raises(ValueError, match="benchmark_ep_world_size"):
        moe_comp.PreparedRoutedExperts(
            source, fake_experts, ids, weights, output,
            session=SimpleNamespace(), name="bad", benchmark_ep_world_size=0,
        )
    with pytest.raises(ValueError, match="contradicts"):
        moe_comp.PreparedRoutedExperts(
            source, fake_experts, ids, weights, output,
            session=SimpleNamespace(), name="bad", ep_local_world_size=2, benchmark_ep_world_size=4,
        )


def test_expert_benchmark_inputs_ep4_sparsity_matches_quarter_density() -> None:
    source = torch.empty((256, 64), dtype=torch.float8_e4m3fn)
    output = torch.empty((256, 64), dtype=torch.bfloat16)
    a_scales = torch.empty((256, 2), dtype=torch.uint8)
    dense = moe_fixtures.ExpertBenchmarkInputs(
        source,
        experts=96,
        top_k=6,
        allocate_router=moe_comp.RouterScratch.allocate,
        output_template=output,
        a_scales=a_scales,
        ep_local_world_size=1,
    )
    sparse = moe_fixtures.ExpertBenchmarkInputs(
        source,
        experts=96,
        top_k=6,
        allocate_router=moe_comp.RouterScratch.allocate,
        output_template=output,
        a_scales=a_scales,
        ep_local_world_size=4,
        ep_expert_layout="interleaved",
    )
    dense_active = (dense.routes >= 0).float().mean().item()
    sparse_active = (sparse.routes >= 0).float().mean().item()
    assert dense_active == pytest.approx(1.0)
    assert 0.20 <= sparse_active <= 0.30
    assert int(sparse.routes.max().item()) < 96


def test_mhc_live_tokens_feature_detection_fallback(monkeypatch) -> None:
    monkeypatch.setattr(mhc_comp, "supports_mhc_live_tokens", lambda: False)
    seen: dict[str, object] = {}

    class _FakePlan:
        handle = 1

        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

    def _fake_plan(caps, **kwargs):
        seen["plan_kwargs"] = kwargs
        return _FakePlan()

    monkeypatch.setattr(mhc_comp.mhc, "plan", _fake_plan)
    monkeypatch.setattr(mhc_comp, "declare", lambda *_: None)

    tokens, hidden = 192, 5120
    x = torch.empty((tokens, hidden), dtype=torch.bfloat16)
    res = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16)
    pp = torch.ones((tokens, 4), dtype=torch.float32)
    pc = torch.eye(4).expand(tokens, -1, -1).contiguous()
    pm = torch.full((tokens, 4), 0.25, dtype=torch.float32)
    po = torch.empty_like(pm)
    w = mhc_comp.MHCWeights(
        fn=torch.empty((24, 4 * hidden), dtype=torch.float32),
        scale=torch.empty((3,), dtype=torch.float32),
        base=torch.empty((24,), dtype=torch.float32),
        norm=torch.empty((hidden,), dtype=torch.bfloat16),
    )
    sc = mhc_comp.MHCScratch.allocate(tokens, hidden, torch.device("cpu"))
    op = mhc_comp.PreparedMHC(
        (x, res, pp, pc),
        w,
        sc,
        session=SimpleNamespace(),
        name="mhc",
        workspace=None,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-6,
        pre_mix=pm,
        pre_out=po,
        live_tokens_gating=True,
        benchmark_live_tokens=128,
    )
    assert op.live_tokens_gating is False
    assert "live_tokens_gating" not in seen["plan_kwargs"]


def test_compressed_mla_fixture_benchmark_live_tokens_and_fallback(monkeypatch) -> None:
    rows, heads = 96, 32
    q = torch.empty((rows, heads, 512), dtype=torch.bfloat16)
    swa = torch.empty((2, 128 * 528), dtype=torch.uint8)
    idx = torch.empty((4, 64 * 288), dtype=torch.uint8)
    binding = {
        "q": q,
        "swa_indices": torch.zeros((rows, 128), dtype=torch.int32),
        "swa_lengths": torch.full((rows,), 128, dtype=torch.int32),
        "indexed_indices": torch.zeros((rows, 512), dtype=torch.int32),
        "indexed_lengths": torch.full((rows,), 512, dtype=torch.int32),
        "indexed_page_table": torch.zeros((rows, 8), dtype=torch.int32),
    }
    inp = cmla_fixtures.Inputs(
        q, swa, idx, binding, "deepseek_v41", 128, 64, benchmark_live_tokens=42
    )
    assert inp.live_tokens is not None
    assert int(inp.live_tokens.item()) == 42
    assert (inp.binding["swa_lengths"][:42] == 128).all()
    assert (inp.binding["swa_lengths"][42:] == 0).all()
    assert (inp.binding["indexed_lengths"][:42] == 512).all()
    assert (inp.binding["indexed_lengths"][42:] == 0).all()

    monkeypatch.setattr(cmla_comp, "supports_mla_live_tokens", lambda: False)
    seen: dict[str, object] = {}

    class _FakePlan:
        handle = 1

        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

    def _fake_plan(caps, **kwargs):
        seen["plan_kwargs"] = kwargs
        return _FakePlan()

    monkeypatch.setattr(cmla_comp.mla, "plan", _fake_plan)
    monkeypatch.setattr(cmla_comp, "declare", lambda *_: None)
    monkeypatch.setattr(cmla_comp, "register_finalizer", lambda *_, **__: None)

    op = cmla_comp.PreparedCompressedMLA(
        q,
        swa,
        binding["swa_indices"],
        binding["swa_lengths"],
        torch.zeros((heads,), dtype=torch.float32),
        torch.empty_like(q),
        indexed=idx,
        indexed_indices=binding["indexed_indices"],
        indexed_lengths=binding["indexed_lengths"],
        page_table=binding["indexed_page_table"],
        mode="verify",
        session=SimpleNamespace(),
        name="mla",
        workspace=None,
        compute_mode="bf16",
        live_tokens_gating=True,
        benchmark_live_tokens=42,
    )
    assert op.live_tokens_gating is False
    assert "live_tokens_gating" not in seen["plan_kwargs"]


def test_prepared_mhc_live_tokens_sm120_e2e_parity() -> None:
    dev = _require_sm120()
    if not mhc_comp.supports_mhc_live_tokens():
        pytest.skip("installed b12x norm.mhc does not support live_tokens_gating")
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    tokens, hidden = 192, 5120
    gen = torch.Generator(device=dev).manual_seed(91)
    x = torch.randn((tokens, hidden), generator=gen, dtype=torch.bfloat16, device=dev) * 0.2
    res = torch.randn((tokens, 4, hidden), generator=gen, dtype=torch.bfloat16, device=dev) * 0.2
    pp = torch.ones((tokens, 4), dtype=torch.float32, device=dev) * 0.5
    pc = torch.eye(4, device=dev).expand(tokens, -1, -1).contiguous()
    pm = torch.full((tokens, 4), 0.25, dtype=torch.float32, device=dev)
    po = torch.empty_like(pm)
    w = mhc_comp.MHCWeights(
        fn=torch.randn((24, 4 * hidden), generator=gen, dtype=torch.float32, device=dev) * 0.05,
        scale=torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev),
        base=torch.zeros((24,), dtype=torch.float32, device=dev),
        norm=torch.ones((hidden,), dtype=torch.bfloat16, device=dev),
    )
    sc_base = mhc_comp.MHCScratch.allocate(tokens, hidden, dev)
    sc_live = mhc_comp.MHCScratch.allocate(tokens, hidden, dev)
    arena = ScratchArena(dev)

    with RecordedPreparationSession(
        device=dev,
        checkpoint="synthetic-mhc-live",
        workload_schema="mhc.live.v1",
        numerical_policy="fp32-weights",
    ) as sess:
        sess.register_scratch(arena)
        op_base = mhc_comp.PreparedMHC(
            (x, res, pp, pc), w, sc_base, session=sess, name="mhc_base", workspace=arena,
            rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20, norm_eps=1e-6,
            pre_mix=pm, pre_out=po,
        ).functional()
        op_live = mhc_comp.PreparedMHC(
            (x, res, pp, pc), w, sc_live, session=sess, name="mhc_live", workspace=arena,
            rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20, norm_eps=1e-6,
            pre_mix=pm, pre_out=po, live_tokens_gating=True, benchmark_live_tokens=82,
        ).functional()
        post_base = mhc_comp.PreparedMHCPost(
            x, res, pp, pc, torch.empty_like(res), session=sess, name="post_base",
        ).functional()
        post_live = mhc_comp.PreparedMHCPost(
            x, res, pp, pc, torch.empty_like(res), session=sess, name="post_live",
            live_tokens_gating=True,
        ).functional()
        assert op_live.live_tokens_gating is True
        assert post_live.live_tokens_gating is True
        sess.tune()

        po_ref = torch.empty_like(pm)
        ref = op_base(x, res, pp, pc, pre_mix=pm, pre_out=po_ref)
        live_t = torch.tensor([82], dtype=torch.int32, device=dev)
        x_p, res_p, pp_p, pc_p, pm_p = x.clone(), res.clone(), pp.clone(), pc.clone(), pm.clone()
        x_p[82:].fill_(float("nan"))
        res_p[82:].fill_(float("nan"))
        po_live = torch.full_like(pm, -77.0)
        got = op_live(x_p, res_p, pp_p, pc_p, pre_mix=pm_p, pre_out=po_live, live_tokens=live_t)
        post_ref = post_base(x, res, pp, pc)
        post_out = torch.full_like(res, -55.0)
        post_got = post_live(x_p, res_p, pp_p, pc_p, out=post_out, live_tokens=live_t)
        torch.cuda.synchronize()
        for actual, expected in zip(got, ref, strict=True):
            assert torch.equal(actual[:82], expected[:82])
        assert torch.equal(po_live[:82], po_ref[:82])
        assert (po_live[82:] == -77.0).all()
        assert torch.equal(post_got[:82], post_ref[:82])
        assert (post_got[82:] == -55.0).all()


def test_prepared_compressed_mla_live_tokens_sm120_selects_hg1_for_b16() -> None:
    dev = _require_sm120()
    if not cmla_comp.supports_mla_live_tokens():
        pytest.skip("installed b12x compressed_sparse_mla does not support live_tokens_gating")
    from b12x.preparation.types import require_prepared
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    rows, heads = 96, 32
    q = torch.randn((rows, heads, 512), dtype=torch.bfloat16, device=dev) * 0.2
    swa = torch.zeros((4, 128 * 528), dtype=torch.uint8, device=dev)
    idx = torch.zeros((8, 64 * 288), dtype=torch.uint8, device=dev)
    si = torch.zeros((rows, 128), dtype=torch.int32, device=dev)
    sl = torch.full((rows,), 128, dtype=torch.int32, device=dev)
    ii = torch.zeros((rows, 512), dtype=torch.int32, device=dev)
    il = torch.full((rows,), 512, dtype=torch.int32, device=dev)
    pt = torch.zeros((rows, 8), dtype=torch.int32, device=dev)
    sink = torch.zeros((heads,), dtype=torch.float32, device=dev)
    out = torch.empty_like(q)
    arena = ScratchArena(dev)

    with RecordedPreparationSession(
        device=dev,
        checkpoint="synthetic-mla-live",
        workload_schema="mla.live.v1",
        numerical_policy="bf16",
    ) as sess:
        sess.register_scratch(arena)
        op = cmla_comp.PreparedCompressedMLA(
            q, swa, si, sl, sink, out,
            indexed=idx, indexed_indices=ii, indexed_lengths=il, page_table=pt,
            mode="verify", session=sess, name="b16_mla", workspace=arena,
            compute_mode="bf16", live_tokens_gating=True, benchmark_live_tokens=42,
        ).functional(session=sess)
        assert op.live_tokens_gating is True
        sess.tune()
        st = require_prepared(op.plan, "attention.compressed_sparse_mla")
        assert st.config.v41_heads_per_block == 16

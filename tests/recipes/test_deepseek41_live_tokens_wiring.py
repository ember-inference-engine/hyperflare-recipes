# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU verification for live_tokens gating across QuantizedProjection, MLA norm+quant, DenseRope, and DeepSeek V4.1."""

from __future__ import annotations

from types import SimpleNamespace
from weakref import ref

import pytest
import torch
from b12x import gemm
from b12x.gemm import bf16_gemv, blockscaled
from b12x.quantization import mla_norm_mxfp8, mxfp8

from hyperflare_recipes.components import (
    dense_epilogues,
    linear,
    mla_norm_quant,
    projection_overlap,
    sm103_projection,
)
from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer


class _DummyPlan:
    def __init__(self, handle: int, *, component_id: str = "dummy", scratch_nbytes: int = 0):
        self.handle = handle
        self.component_id = component_id
        self._scratch_nbytes = scratch_nbytes

    def request(self, *, name, prepare_call, benchmark_call=None):
        return SimpleNamespace(name=name, prepare_call=prepare_call, benchmark_call=benchmark_call)

    def memory_requirements(self):
        return SimpleNamespace(scratch_nbytes=self._scratch_nbytes)


def _fake_mxfp8_weight(out_features: int, in_features: int):
    values = torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn)
    scale_rows = torch.full((1, out_features, in_features // 32), 127, dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    row_tiles = (out_features + 127) // 128
    k_tiles = (in_features + 127) // 128
    scale_mma_phys = torch.full((1, row_tiles, k_tiles, 32, 4, 4), 127, dtype=torch.uint8)
    scale_mma = scale_mma_phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    rows = mxfp8.MXFP8Rows(values=values, scale_rows=scale_rows, scale_mma=scale_mma)
    return blockscaled.MXFP8LinearWeight(
        weight=rows,
        out_features=out_features,
        in_features=in_features,
        padded_in_features=in_features,
    )


def _make_fake_session():
    return SimpleNamespace(
        requests=[],
        finalizers=[],
        native_dense_activations=False,
        benchmark_storage=None,
    )


def test_quantized_projection_wires_mxfp8_quantizer_live_tokens(monkeypatch):
    """QuantizedProjection forwards live_tokens_gating to mxfp8.plan and live_tokens to quantize_dense_rows."""
    plan_calls = []
    quant_calls = []
    mm_calls = []
    q_plan = _DummyPlan(701)
    mm_plan = _DummyPlan(702)

    monkeypatch.setattr(blockscaled, "validate_bias", lambda *a, **kw: None)
    monkeypatch.setattr(blockscaled, "overlap", lambda *a, **kw: False)
    monkeypatch.setattr(linear.sm103_projection, "is_sm103", lambda dev: False)
    monkeypatch.setattr(linear, "record_numeric_tensor", lambda *a, **kw: None)
    monkeypatch.setattr(linear, "declare", lambda session, reqs: session.requests.extend(reqs))
    monkeypatch.setattr(linear, "register_finalizer", lambda session, fn, **kw: session.finalizers.append(fn))
    monkeypatch.setattr(
        mxfp8,
        "dense_rows_from_bases",
        lambda v, sr, sm: mxfp8.MXFP8Rows(values=v, scale_rows=sr, scale_mma=sm),
    )
    monkeypatch.setattr(mxfp8, "dense_scale_storage", lambda t: t)
    monkeypatch.setattr(mxfp8, "query_from_call", lambda *a, **kw: SimpleNamespace(rows=a[0].shape[0]))

    def fake_mxfp8_plan(query, *, live_tokens_gating=False):
        plan_calls.append(live_tokens_gating)
        return q_plan

    def fake_quantize_dense_rows(source, v, sr, sm, *, plan, live_tokens=None):
        quant_calls.append((plan, live_tokens))

    def fake_blockscaled_plan(query, *, live_tokens_gating=False):
        return mm_plan

    def fake_mxfp8_mm_bases(v, sm, wv, ws, out, ws_buf, *, plan, live_tokens=None):
        mm_calls.append((plan, live_tokens))

    monkeypatch.setattr(mxfp8, "plan", fake_mxfp8_plan)
    monkeypatch.setattr(mxfp8, "quantize_dense_rows", fake_quantize_dense_rows)
    monkeypatch.setattr(blockscaled, "query_from_call", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(blockscaled, "plan", fake_blockscaled_plan)
    monkeypatch.setattr(gemm, "mxfp8_mm_bases", fake_mxfp8_mm_bases)
    linear._cached_accepts_kwarg.cache_clear()

    src = torch.zeros((256, 128), dtype=torch.bfloat16)
    out = torch.zeros((256, 128), dtype=torch.bfloat16)
    ws = torch.zeros((4096,), dtype=torch.uint8)
    weight = _fake_mxfp8_weight(128, 128)
    live = torch.tensor([160], dtype=torch.int32)

    proj_live = linear.QuantizedProjection(
        src,
        weight,
        out,
        session=_make_fake_session(),
        name="qkv_live",
        workspace=ws,
        mxfp8_min_amax=1e-4,
        live_tokens_gating=True,
    )
    assert proj_live.quantizer_live_tokens_gating is True
    assert plan_calls == [True]
    proj_live(src, live_tokens=live)
    assert quant_calls == [(q_plan, live)]
    assert mm_calls == [(mm_plan, live)]

    # Non-gated projection must not pass live_tokens_gating or forward live_tokens to quantizer.
    proj_plain = linear.QuantizedProjection(
        src,
        weight,
        out,
        session=_make_fake_session(),
        name="qkv_plain",
        workspace=ws,
        mxfp8_min_amax=1e-4,
        live_tokens_gating=False,
    )
    assert proj_plain.quantizer_live_tokens_gating is False
    assert plan_calls == [True, False]
    proj_plain(src, live_tokens=live)
    assert quant_calls[-1] == (q_plan, None)

    # Legacy b12x fallback when mxfp8.plan has no live_tokens_gating kwarg.
    legacy_calls = []

    def legacy_mxfp8_plan(query):
        legacy_calls.append(query)
        return q_plan

    monkeypatch.setattr(mxfp8, "plan", legacy_mxfp8_plan)
    linear._cached_accepts_kwarg.cache_clear()
    proj_legacy = linear.QuantizedProjection(
        src,
        weight,
        out,
        session=_make_fake_session(),
        name="qkv_legacy",
        workspace=ws,
        mxfp8_min_amax=1e-4,
        live_tokens_gating=True,
    )
    assert proj_legacy.quantizer_live_tokens_gating is False
    assert len(legacy_calls) == 1


def test_prepared_mla_norm_quant_wires_live_tokens_bound_and_functional(monkeypatch):
    """PreparedMLANormQuant wires live_tokens_gating into plan, benchmark_call, and bound/functional run."""
    plan_kwargs_seen = []
    run_calls = []
    dummy_plan = _DummyPlan(801)
    session = _make_fake_session()

    monkeypatch.setattr(mla_norm_quant, "record_numeric_tensor", lambda *a, **kw: None)
    monkeypatch.setattr(mla_norm_quant, "declare", lambda sess, reqs: sess.requests.extend(reqs))
    monkeypatch.setattr(mla_norm_quant, "register_finalizer", lambda sess, fn, **kw: sess.finalizers.append(fn))
    monkeypatch.setattr(
        mxfp8,
        "dense_rows_from_bases",
        lambda v, sr, sm: mxfp8.MXFP8Rows(values=v, scale_rows=sr, scale_mma=sm),
    )

    def fake_plan(query, *, live_tokens_gating=False):
        plan_kwargs_seen.append(live_tokens_gating)
        return dummy_plan

    def fake_run(projected, qw, kw, query, kv, vb, srb, smb, *, plan, cos=None, sin=None, live_tokens=None):
        run_calls.append((plan, query is not None, srb is not None, cos is not None, live_tokens))

    monkeypatch.setattr(mla_norm_mxfp8, "plan", fake_plan)
    monkeypatch.setattr(mla_norm_mxfp8, "run", fake_run)

    assert mla_norm_quant.PreparedMLANormQuant.supports_live_tokens() is True

    rows = 256
    projected = torch.zeros((rows, 1792), dtype=torch.bfloat16)
    qw = torch.ones((1280,), dtype=torch.bfloat16)
    kw = torch.ones((512,), dtype=torch.bfloat16)
    query = torch.zeros((rows, 1280), dtype=torch.bfloat16)
    kv = torch.zeros((rows, 512), dtype=torch.bfloat16)
    angles = torch.zeros((rows, 64), dtype=torch.float32)
    live = torch.tensor([180], dtype=torch.int32)

    op = mla_norm_quant.PreparedMLANormQuant(
        projected,
        (qw, kw),
        query,
        kv,
        eps=1e-20,
        session=session,
        name="layer0.qkv_norm",
        kv_rope_dim=64,
        angles=angles,
        write_qbf=False,
        write_scale_rows=False,
        live_tokens_gating=True,
        benchmark_live_tokens=170,
    )
    assert op.live_tokens_gating is True
    assert plan_kwargs_seen == [True]

    # prepare_call runs without live_tokens; benchmark_call passes benchmark_live_tokens=170.
    state_calls = []

    class _FakeState:
        def run(self, *args, cos=None, sin=None, live_tokens=None):
            state_calls.append(live_tokens)

    req = session.requests[0]
    req.prepare_call(_FakeState()).run()
    req.benchmark_call(_FakeState()).run()
    assert state_calls[0] is None
    assert state_calls[1] is not None and int(state_calls[1].item()) == 170

    # Bound call forwards live_tokens.
    op(projected, cos=angles[:, :32], sin=angles[:, 32:], live_tokens=live)
    assert run_calls[-1] == (dummy_plan, False, False, True, live)

    # Functional call also forwards live_tokens.
    op.functional(session=session)
    op._release_examples()
    q_out, kv_out, bases = op(projected, cos=angles[:, :32], sin=angles[:, 32:], live_tokens=live)
    assert q_out is None
    assert kv_out.shape == (rows, 512)
    assert bases[1] is None
    assert run_calls[-1] == (dummy_plan, False, False, True, live)

    # Legacy b12x without live_tokens_gating kwarg falls back gracefully.
    monkeypatch.setattr(mla_norm_mxfp8, "plan", lambda query: dummy_plan)
    assert mla_norm_quant.PreparedMLANormQuant.supports_live_tokens() is False
    op_legacy = mla_norm_quant.PreparedMLANormQuant(
        projected,
        (qw, kw),
        query,
        kv,
        eps=1e-20,
        session=_make_fake_session(),
        name="layer0.qkv_norm_legacy",
        live_tokens_gating=True,
    )
    assert op_legacy.live_tokens_gating is False
    op_legacy(projected, live_tokens=live)
    assert run_calls[-1][-1] is None


def test_dense_rope_live_tokens_dispatch_and_fallback(monkeypatch):
    """DenseRope helpers forward live_tokens when runner_live exists and fall back when runner_live is None."""
    encoded_calls = []
    quant_calls = []
    fallback_mm_calls = []
    fallback_rot_calls = []

    live = torch.tensor([144], dtype=torch.int32)
    v = torch.zeros((256, 1280), dtype=torch.float8_e4m3fn)
    sm = torch.zeros((1, 2, 10, 32, 4, 4), dtype=torch.uint8)
    wv = torch.zeros((512, 1280), dtype=torch.float8_e4m3fn)
    ws = torch.zeros((1, 4, 10, 32, 4, 4), dtype=torch.uint8)
    src = torch.zeros((256, 1280), dtype=torch.bfloat16)
    out = torch.zeros((256, 512), dtype=torch.bfloat16)
    workspace = torch.zeros((1024,), dtype=torch.uint8)
    angles = torch.zeros((256, 64), dtype=torch.float32)

    runner_with_live = SimpleNamespace(runner=object(), runner_live=object())
    runner_without_live = SimpleNamespace(runner=object(), runner_live=None)
    active_runner = {"obj": runner_with_live}

    monkeypatch.setattr(dense_epilogues, "_resolve_dense_rope_runner", lambda *a, **kw: active_runner["obj"])
    monkeypatch.setattr(dense_epilogues, "plan_from_handle", lambda h: _DummyPlan(h))
    monkeypatch.setattr(blockscaled, "SUPPORTS_DENSE_ROPE_LIVE_TOKENS", True, raising=False)

    def fake_bs_encoded(runner, vb, mb, w_v, w_s, o, ang, *, stream=None, live_tokens=None):
        encoded_calls.append((runner, live_tokens))
        return True

    def fake_bs_quant(runner, plan, s, w_v, w_s, o, ws_buf, ang, *, stream=None, live_tokens=None):
        quant_calls.append((runner, live_tokens))
        return True

    monkeypatch.setattr(blockscaled, "run_encoded_dense_rope", fake_bs_encoded)
    monkeypatch.setattr(blockscaled, "run_quantized_dense_rope", fake_bs_quant)

    assert dense_epilogues.supports_dense_rope_live_tokens() is True

    # Positive path: runner_live present -> forwards live_tokens.
    assert dense_epilogues.run_encoded_dense_rope(
        v, sm, wv, ws, out, 901, angles, 512, 64, live_tokens=live
    ) is True
    assert encoded_calls[-1] == (runner_with_live, live)

    assert dense_epilogues.run_quantized_dense_rope(
        src, wv, ws, out, workspace, 901, angles, 512, 64, live_tokens=live
    ) is True
    assert quant_calls[-1] == (runner_with_live, live)

    # Guard path: runner_live is None -> returns False without losing live_tokens gating.
    active_runner["obj"] = runner_without_live
    assert dense_epilogues.run_encoded_dense_rope(
        v, sm, wv, ws, out, 901, angles, 512, 64, live_tokens=live
    ) is False
    assert dense_epilogues.run_quantized_dense_rope(
        src, wv, ws, out, workspace, 901, angles, 512, 64, live_tokens=live
    ) is False
    assert len(encoded_calls) == 1
    assert len(quant_calls) == 1

    # Non-live call still succeeds when runner_live is None.
    assert dense_epilogues.run_encoded_dense_rope(
        v, sm, wv, ws, out, 901, angles, 512, 64, live_tokens=None
    ) is True
    assert encoded_calls[-1] == (runner_without_live, None)

    # _mxfp8_encoded_projection_rope_live tries fused DenseRope first and falls back when False.
    monkeypatch.setattr(
        gemm,
        "mxfp8_mm_bases",
        lambda *a, plan=None, live_tokens=None: fallback_mm_calls.append(live_tokens),
    )

    class _FakeRotate:
        def __getitem__(self, grid):
            return lambda *a, **kw: fallback_rot_calls.append(grid)

    monkeypatch.setattr(dense_epilogues, "_rotate_grouped", _FakeRotate())

    active_runner["obj"] = runner_with_live
    dense_epilogues._mxfp8_encoded_projection_rope_live(
        v, sm, wv, ws, out, workspace, 901, angles, live, 512, 64, True
    )
    assert len(fallback_mm_calls) == 0
    assert len(fallback_rot_calls) == 0

    active_runner["obj"] = runner_without_live
    dense_epilogues._mxfp8_encoded_projection_rope_live(
        v, sm, wv, ws, out, workspace, 901, angles, live, 512, 64, True
    )
    assert fallback_mm_calls == [live]
    assert len(fallback_rot_calls) == 1


def test_projection_overlap_rope_and_bf16_out_live_tokens(monkeypatch):
    """projection_overlap uses DenseRope with live_tokens, forwards live_tokens to bf16_out, and orders active_live."""
    live = torch.tensor([192], dtype=torch.int32)
    encoded_calls = []
    quant_calls = []

    monkeypatch.setattr(
        projection_overlap,
        "run_encoded_dense_rope",
        lambda *a, live_tokens=None, **kw: encoded_calls.append(live_tokens) or True,
    )
    monkeypatch.setattr(
        projection_overlap,
        "run_quantized_dense_rope",
        lambda *a, live_tokens=None, **kw: quant_calls.append(live_tokens) or True,
    )

    src = torch.zeros((256, 1280), dtype=torch.bfloat16)
    wv = torch.zeros((512, 1280), dtype=torch.float8_e4m3fn)
    ws = torch.zeros((1, 4, 10, 32, 4, 4), dtype=torch.uint8)
    out = torch.zeros((256, 512), dtype=torch.bfloat16)
    workspace = torch.zeros((512,), dtype=torch.uint8)
    angles = torch.zeros((256, 64), dtype=torch.float32)

    projection_overlap._run_encoded_with_rope(
        wv, ws, wv, ws, out, workspace, 11, angles, 512, 64, live_tokens=live
    )
    assert encoded_calls == [live]

    projection_overlap._run_mxfp8_with_rope(
        src, wv, ws, None, None, 0, out, workspace, 11, angles, 512, 64, None, live_tokens=live
    )
    assert quant_calls == [live]

    # sm103_projection.bf16_out forwards live_tokens to b12x bf16_gemv_small_n_out when supported.
    assert bf16_gemv.mm is not None
    gemv_calls = []
    monkeypatch.setattr(sm103_projection, "plan_from_handle", lambda h: _DummyPlan(h, component_id="gemm.bf16_gemv"))
    monkeypatch.setattr(sm103_projection, "_bf16_gemv_out_supports_live_tokens", lambda: True)
    monkeypatch.setattr(
        torch.ops.b12x,
        "bf16_gemv_small_n_out",
        lambda *args: gemv_calls.append(args),
    )
    sm103_projection.bf16_out(src, src, out, 55, live_tokens=live)
    assert len(gemv_calls[-1]) == 6 and gemv_calls[-1][5] is live
    sm103_projection.bf16_out(src, src, out, 55)
    assert len(gemv_calls[-1]) == 5

    # ConcurrentAttentionAux.start emits order_barrier on active_live on non-indexed path too.
    barriers = []
    monkeypatch.setattr(projection_overlap, "order_barrier", lambda dep, outs: barriers.append(dep))
    monkeypatch.setattr(projection_overlap, "_start_attn_preencoded_rope", lambda *a, **kw: None)

    aux = object.__new__(projection_overlap.ConcurrentAttentionAux)
    aux.has_indexer = False
    aux.q_live_tokens_gating = True
    aux.q_preencoded = True
    aux.q_layout = ((256, 512), (512, 1), torch.bfloat16)
    aux.workspace_nbytes = 64
    aux.q_weights = (wv, ws)
    aux.q_handle = 11
    aux.q_head_dim = 512
    aux.rope_dim = 64
    aux.stream_handle = 1

    aux.start(
        None,
        src,
        angles,
        encoded_bases=(wv, None, ws),
        live_tokens=live,
    )
    assert any(dep is live for dep in barriers)

    # _start_attn_aux_indexed forwards live_tokens to bf16_out for index_weight.
    bf16_calls = []

    class _NullStreamCtx:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _FakeExtStream:
        def __init__(self, stream, device=None):
            pass

        def wait_stream(self, other):
            pass

    monkeypatch.setattr(torch.cuda, "ExternalStream", _FakeExtStream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: object())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: _NullStreamCtx())
    monkeypatch.setattr(
        sm103_projection,
        "bf16_out",
        lambda s, w, o, p, *, live_tokens=None: bf16_calls.append((p, live_tokens)),
    )
    monkeypatch.setattr(
        projection_overlap,
        "_run_encoded_with_rope",
        lambda *a, **kw: None,
    )
    iq_out = torch.zeros((256, 32 * 128), dtype=torch.bfloat16)
    iw_out = torch.zeros((256, 32), dtype=torch.bfloat16)
    iw_w = torch.zeros((32, 1280), dtype=torch.bfloat16)
    projection_overlap._start_attn_aux_indexed(
        None,
        src,
        angles,
        angles,
        wv,
        ws,
        None,
        None,
        0,
        11,
        wv,
        ws,
        wv,
        ws,
        None,
        None,
        0,
        12,
        iw_w,
        13,
        out,
        iq_out,
        iw_out,
        [],
        [],
        [],
        [],
        [],
        workspace,
        512,
        128,
        64,
        1.0,
        1,
        999,
        live,
        True,
    )
    assert bf16_calls == [(13, live)]


def test_attention_run_and_rope_helpers_forward_live_tokens(monkeypatch):
    """PreparedAttention._run forwards live_tokens to norm_quant and index_weight; RoPE helpers gate quantize_dense_rows."""
    quant_calls = []
    rope_calls = []
    norm_calls = []
    iw_calls = []
    live = torch.tensor([200], dtype=torch.int32)

    monkeypatch.setattr(
        mxfp8,
        "quantize_dense_rows",
        lambda src, *bases, plan=None, live_tokens=None: quant_calls.append((plan, live_tokens)),
    )
    monkeypatch.setattr(
        "hyperflare_recipes.recipes.deepseek41.attention.run_encoded_projection_rope",
        lambda proj, vb, mb, ang, **kw: rope_calls.append(kw["live_tokens"])
        or torch.zeros((256, proj.out_cols), dtype=torch.bfloat16),
    )
    linear._cached_accepts_kwarg.cache_clear()

    attn = object.__new__(PreparedAttention)
    q_b_plan = _DummyPlan(1001)
    iq_plan = _DummyPlan(1002)
    q_b = SimpleNamespace(
        encoded_layout=(((256, 1280), torch.float8_e4m3fn), ((1, 256, 40), torch.uint8), ((1, 2, 10, 32, 4, 4), torch.uint8)),
        quantizer_plan=q_b_plan,
        quantizer_live_tokens_gating=True,
        out_cols=64 * 512,
    )
    iq = SimpleNamespace(
        encoded_layout=(((256, 1280), torch.float8_e4m3fn), ((1, 256, 40), torch.uint8), ((1, 2, 10, 32, 4, 4), torch.uint8)),
        quantizer_plan=iq_plan,
        quantizer_live_tokens_gating=True,
        out_cols=32 * 128,
    )
    attn.projections = {"q_b": q_b}
    attn.index_query = iq
    attn.q_b_fused_rope = False
    attn.q_b_dense_rope = True
    attn.index_query_fused_rope = False
    attn.index_query_dense_rope = True
    attn.query_shape = (256, 64, 512)

    q_low = torch.zeros((256, 1280), dtype=torch.bfloat16)
    angles = torch.zeros((256, 64), dtype=torch.float32)

    attn._project_q_b_with_rope(q_low, angles, live_tokens=live)
    attn._project_index_q_with_rope(q_low, angles, 256, live_tokens=live)
    assert quant_calls == [(q_b_plan, live), (iq_plan, live)]
    assert rope_calls == [live, live]

    # Verify PreparedAttention._run forwards live_tokens to norm_quant and index_weight.
    attn.owns_window_metadata = False
    attn.mode = "verify"
    attn.ratio = 2
    attn.dfly_indexed = False
    attn.use_compressed_rope = True
    attn.window_page_size = 128
    attn.window = torch.zeros((1, 128 * 528), dtype=torch.uint8)
    attn.live_tokens_gating = True
    attn.mla_live_tokens_gating = False
    attn.fused_qkv_norm_rope = False
    attn.norm_quant_fused_kv_rope = True
    attn.concurrent_query = None
    attn.global_kv = None
    attn.selectors = [object()]
    attn.token_offsets = torch.arange(256, dtype=torch.int32)
    attn.projections = {
        "qkv_a": lambda src, **kw: torch.zeros((256, 1792), dtype=torch.bfloat16),
        "q_b": q_b,
    }

    class _FakeNormQuant:
        live_tokens_gating = True

        def __call__(self, projected, *, cos=None, sin=None, live_tokens=None):
            norm_calls.append(live_tokens)
            return (
                torch.zeros((256, 1280), dtype=torch.bfloat16),
                torch.zeros((256, 512), dtype=torch.bfloat16),
                (torch.zeros((256, 1280), dtype=torch.float8_e4m3fn), None, torch.zeros((1, 2, 10, 32, 4, 4), dtype=torch.uint8)),
            )

    class _FakeIndexWeight:
        live_tokens_gating = True

        def __call__(self, src, *, live_tokens=None):
            iw_calls.append(live_tokens)
            return torch.zeros((256, 32), dtype=torch.bfloat16)

    attn.norm_quant = _FakeNormQuant()
    attn.index_weight = _FakeIndexWeight()
    attn.window_writer = lambda *a, **kw: None
    attn._project_q_b_with_rope = lambda *a, **kw: torch.zeros((256, 64, 512), dtype=torch.bfloat16)
    attn._project_index_q_with_rope = lambda *a, **kw: torch.zeros((256, 32, 128), dtype=torch.bfloat16)
    attn._run_selectors = lambda *a, **kw: (None, None, None)
    queries = []
    live_at_projection = []

    def attend(query, *args, **kwargs):
        queries.append(ref(query))
        return torch.zeros((256, 5120), dtype=torch.bfloat16)

    def project(attended, *, positions, cos_sin_cache):
        live_at_projection.append(queries[-1]() is not None)
        assert positions is attn.token_offsets
        assert cos_sin_cache is angles
        return attended

    attn.attention = attend
    attn.output_projection = project

    meta = SimpleNamespace(
        starts=torch.zeros((1,), dtype=torch.int32),
        state_rows=torch.zeros((1,), dtype=torch.int32),
        live_counts=torch.tensor([200, 200], dtype=torch.int32),
        token_page_table=torch.zeros((256, 1), dtype=torch.int32),
    )
    indices = SimpleNamespace(
        window_indices=torch.zeros((256, 128), dtype=torch.int32),
        window_lengths=torch.zeros((256,), dtype=torch.int32),
        window_slots=torch.full((256,), -1, dtype=torch.int64),
        angles={(True, 0): angles},
        compressed=lambda ratio: SimpleNamespace(
            lengths=torch.zeros((256,), dtype=torch.int32),
            index_lengths=torch.zeros((256,), dtype=torch.int32),
            active_width=torch.zeros((1,), dtype=torch.int32),
        ),
    )

    source = torch.zeros((256, 5120), dtype=torch.bfloat16)
    window_cache = torch.zeros((1, 128 * 528), dtype=torch.uint8)
    selection = (None, None, None)
    attn(source, meta, selection, indices=indices, window_cache=window_cache)
    output, _, _, observed = attn._run(source, meta, selection, indices=indices, window_cache=window_cache)
    assert live_at_projection == [False, True]
    assert observed["query"] is queries[-1]()
    assert observed["output"] is output
    assert [int(count.item()) for count in norm_calls] == [200, 200]
    assert [int(count.item()) for count in iw_calls] == [200, 200]


@pytest.mark.parametrize("split_mhc", [False, True])
@pytest.mark.parametrize("dp_ep", [False, True])
def test_decoder_layer_forwards_live_tokens_to_router_projection(dp_ep, split_mhc):
    """PreparedLayer.__call__ forwards live_tokens to router_projection on all 4 non-TBO gated paths."""
    router_proj_calls = []

    class _FakeRouterProj:
        live_tokens_gating = True

        def __call__(self, normalized, *, live_tokens=None):
            router_proj_calls.append(live_tokens)
            return torch.zeros((normalized.shape[0], 384), dtype=torch.float32)

    class _FakeSplitMHC:
        live_tokens_gating = False
        native_mxfp8_mma = False

        def pre_y_norm(self, *a, **kw):
            return (
                torch.zeros((256, 5120), dtype=torch.bfloat16),
                torch.zeros((256, 5120), dtype=torch.bfloat16),
                None,
                None,
            )

        def post_y_norm(self, *a, **kw):
            return (
                torch.zeros((256, 5120), dtype=torch.bfloat16),
                torch.zeros((256, 5120), dtype=torch.bfloat16),
                None,
                None,
            )

        def start_sinkhorn(self, *a, **kw):
            return SimpleNamespace(pre_out=torch.zeros((256, 4), dtype=torch.bfloat16))

        def finish_sinkhorn(self, pending, dep):
            return (
                torch.zeros((256, 4), dtype=torch.bfloat16),
                torch.zeros((256, 4, 4), dtype=torch.bfloat16),
                torch.zeros((256, 4), dtype=torch.bfloat16),
            )

    layer = object.__new__(PreparedLayer)
    layer.dp_ep_cp = False
    layer.row_shard_dma = False
    layer.row_shard_roce = False
    layer.pipelined_ffn = False
    layer.pipelined_attn = None
    layer.split_mhc = split_mhc
    layer.dp_ep = dp_ep
    layer.dp_ep_prefill_tbo = False
    layer.has_valid_tokens = True
    layer.has_image_mask = False
    if split_mhc:
        layer.attention_hc = _FakeSplitMHC()
        layer.ffn_hc = _FakeSplitMHC()
    else:
        layer.attention_hc = lambda *a, **kw: (
            torch.zeros((256, 5120), dtype=torch.bfloat16),
            torch.zeros((256, 4), dtype=torch.bfloat16),
            torch.zeros((256, 4, 4), dtype=torch.bfloat16),
            torch.zeros((256, 5120), dtype=torch.bfloat16),
        )
        layer.ffn_hc = lambda *a, **kw: (
            torch.zeros((256, 5120), dtype=torch.bfloat16),
            torch.zeros((256, 4), dtype=torch.bfloat16),
            torch.zeros((256, 4, 4), dtype=torch.bfloat16),
            torch.zeros((256, 5120), dtype=torch.bfloat16),
        )
    layer.attention = lambda *a, **kw: (
        torch.zeros((256, 5120), dtype=torch.bfloat16),
        None,
        (None, None, None),
    )
    layer.attention_reduce = lambda x, **kw: x
    layer.router_projection = _FakeRouterProj()
    layer.router = lambda logits, **kw: SimpleNamespace(
        ids=torch.zeros((256, 8), dtype=torch.int32),
        weights=torch.zeros((256, 8), dtype=torch.bfloat16),
        selected_logits=None,
    )
    layer._run_dp_ep_ffn = lambda *a, **kw: torch.zeros((256, 5120), dtype=torch.bfloat16)
    layer._ep_local_routes = lambda ids, weights: (ids, weights)
    layer.experts = lambda *a, **kw: torch.zeros((256, 5120), dtype=torch.bfloat16)
    class _FakeShared:
        accepts_live_tokens = False
        supports_residual = False

        def __call__(self, *a, **kw):
            return torch.zeros((256, 5120), dtype=torch.bfloat16)

    layer.shared = _FakeShared()
    layer.concurrent_shared = None
    layer.mlp_reduce = lambda x, **kw: x
    layer.post = None
    layer.engram = None
    layer.attn_fused_mhc = None

    x = torch.zeros((256, 5120), dtype=torch.bfloat16)
    pre_mix = torch.zeros((256, 4), dtype=torch.bfloat16)
    meta = SimpleNamespace(live_counts=torch.tensor([168, 168], dtype=torch.int32))
    layer((x,), pre_mix, meta, None, (None, None, None))

    assert len(router_proj_calls) == 1
    assert router_proj_calls[0] is not None
    assert int(router_proj_calls[0].item()) == 168

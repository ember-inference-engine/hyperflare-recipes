# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and storage-DAG tests for fused strided V+G compressor and optional MLA norm outputs."""

import gc
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from hyperflare_recipes.components import linear as linear_mod
from hyperflare_recipes.components import mla_norm_quant as norm_quant_mod
from hyperflare_recipes.components import projection_overlap as proj_overlap_mod
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attn
from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap


def _fake_pool(ratio: int):
    return SimpleNamespace(
        config=SimpleNamespace(text={"compress_ratios": {0: ratio}}),
        region=lambda name: torch.zeros((4, 512 if "position" not in name else 1),
                                      dtype=torch.float32 if "position" not in name else torch.int64),
    )


def _fake_metadata(tokens: int, rows: int, live_tokens: int | None = None):
    return SimpleNamespace(
        starts=torch.zeros((rows,), dtype=torch.int64),
        lengths=torch.full((rows,), tokens // rows, dtype=torch.int32),
        positions=torch.arange(tokens, dtype=torch.int64),
        query_start_loc=torch.arange(rows + 1, dtype=torch.int32) * (tokens // rows),
        state_rows=torch.arange(rows, dtype=torch.int64),
        live_counts=torch.tensor(
            [tokens if live_tokens is None else live_tokens, rows], dtype=torch.int32
        ),
    )


@pytest.mark.parametrize("row_shard", [False, True])
def test_prepared_compressor_fuses_strided_vg_and_single_gather(monkeypatch, row_shard):
    """Ratio-2 PreparedCompressor fuses V+G into one [T, 1024] GEMM + single gather when SUPPORTS_STRIDED_VG."""
    proj_calls = []
    gather_calls = []
    bind_args = {}
    run_calls = []

    class _FakeProj:
        def __init__(self, src, weight, out, *, session, name, **kwargs):
            proj_calls.append((name, tuple(src.shape), tuple(weight.shape), tuple(out.shape), kwargs))
            self.weight = weight
            self.plan = SimpleNamespace(name=name)
            self.live_tokens_gating = bool(kwargs.get("live_tokens_gating", False))
            self.seen_live = []

        def functional(self, **kwargs):
            return self

        def __call__(self, src, *, live_tokens=None):
            self.seen_live.append(None if live_tokens is None else live_tokens.tolist())
            return (src.float() @ self.weight.float().T).contiguous()

    class _FakeGather:
        def __init__(self, local_buf, full_buf, **kwargs):
            gather_calls.append((kwargs["name"], tuple(local_buf.shape), tuple(full_buf.shape)))
            self.single = False
            self.full_shape = tuple(full_buf.shape)

        def functional(self, **kwargs):
            return self

        def __call__(self, local_bf16):
            reps = self.full_shape[0] // local_bf16.shape[0]
            return local_bf16.repeat(reps, 1).contiguous()

    class _FakePlan:
        def __init__(self, caps):
            self.caps = caps
            self.handle = 17

        def request(self, *, name, prepare_call):
            class _State:
                def bind(self, **kw):
                    bind_args.clear()
                    bind_args.update(kw)
                    return kw

                def run(self, binding):
                    return binding

            prepare_call(_State())
            return SimpleNamespace(name=name)

    monkeypatch.setattr(ds_attn, "UnquantizedProjection", _FakeProj)
    monkeypatch.setattr(ds_attn, "PreparedGatherShards", _FakeGather)
    monkeypatch.setattr(ds_attn, "declare", lambda *a, **k: None)
    monkeypatch.setattr(ds_attn, "register_finalizer", lambda *a, **k: None)
    monkeypatch.setattr(ds_attn, "persistent_copy", lambda t: t)
    monkeypatch.setattr(ds_attn, "record_numeric_tensor", lambda t: None)
    monkeypatch.setattr(ds_attn, "gather_rows_three", lambda *a, **k: None)
    monkeypatch.setattr(ds_attn, "save_hidden", lambda *a, **k: None)
    monkeypatch.setattr(ds_attn.mla_compress, "SUPPORTS_STRIDED_VG", True, raising=False)
    monkeypatch.setattr(ds_attn.mla_compress, "supports_strided_vg", lambda: True, raising=False)
    monkeypatch.setattr(ds_attn.mla_compress, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(ds_attn.mla_compress, "plan", lambda caps: _FakePlan(caps))
    monkeypatch.setattr(
        ds_attn.mla_compress,
        "run_ratio2",
        lambda handle, values, gates, *rest: run_calls.append(
            (handle, tuple(values.shape), tuple(values.stride()), tuple(gates.shape), tuple(gates.stride()))
        ),
    )

    c_tokens, p_tokens, rows = 256, (128 if row_shard else 256), 4
    source = torch.randn((p_tokens, 64), dtype=torch.bfloat16)
    w_v = torch.randn((512, 64), dtype=torch.bfloat16)
    w_g = torch.randn((512, 64), dtype=torch.bfloat16)
    weights = {"values": w_v, "gates": w_g, "norm": torch.ones((512,), dtype=torch.float32)}
    meta = _fake_metadata(c_tokens, rows, live_tokens=160)
    slots = torch.arange(c_tokens, dtype=torch.int64)

    comp = ds_attn.PreparedCompressor(
        0, weights, source, meta, _fake_pool(2), slots,
        session=None, name="layer0.compress", row_shard=row_shard,
    )
    assert comp.fused_vg is True
    assert comp.project_values is comp.project_vg
    assert comp.project_gates is None
    assert comp.gates_gather is None
    assert comp.cr_gates_gather is None
    # Single fused projection instead of separate values + gates projections.
    assert len(proj_calls) == 1
    assert proj_calls[0][0] == "layer0.compress.vg"
    assert proj_calls[0][2] == (1024, 64)
    assert proj_calls[0][3] == (p_tokens, 1024)
    if row_shard:
        assert len(gather_calls) == 1
        assert gather_calls[0][0] == "layer0.compress.vg_gather"
        assert comp.vg_live_tokens_gating is False
        assert "live_tokens_gating" not in proj_calls[0][4]
    else:
        assert len(gather_calls) == 0
        assert comp.vg_live_tokens_gating is True
        assert proj_calls[0][4]["live_tokens_gating"] is True
        assert proj_calls[0][4]["benchmark_live_tokens"] == max(128, (p_tokens * 2) // 3)
    # Prepare callback exercises exact strided (1024, 1) V/G views.
    assert bind_args["values"].shape == (c_tokens, 512)
    assert bind_args["values"].stride() == (1024, 1)
    assert bind_args["gates"].shape == (c_tokens, 512)
    assert bind_args["gates"].stride() == (1024, 1)

    # Runtime call passes zero-copy strided V/G views into mla_compress.run_ratio2.
    _, _, (values_out, gates_out) = comp(source, meta, slots)
    assert run_calls == [(17, (c_tokens, 512), (1024, 1), (c_tokens, 512), (1024, 1))]
    assert values_out.stride() == (1024, 1)
    assert gates_out.stride() == (1024, 1)
    if not row_shard:
        assert comp.project_vg.seen_live == [[160]]
        expected_v = source.float() @ w_v.float().T
        expected_g = source.float() @ w_g.float().T
        torch.testing.assert_close(values_out, expected_v)
        torch.testing.assert_close(gates_out, expected_g)

    # project_shard_vg packed BF16 view matches 3-way concat of window_values + values_sh + gates_sh bit-for-bit.
    window_vals = torch.randn((p_tokens, 512), dtype=torch.bfloat16)
    vg_sh = comp.project_shard_vg(source)
    v_sh, g_sh = comp.project_shard(source)
    assert v_sh.is_contiguous() and g_sh.is_contiguous()
    packed_fused = torch.cat((window_vals, vg_sh.view(torch.bfloat16)), dim=1)
    packed_legacy = torch.cat((window_vals, v_sh.view(torch.bfloat16), g_sh.view(torch.bfloat16)), dim=1)
    assert torch.equal(packed_fused.view(torch.uint16), packed_legacy.view(torch.uint16))

    # commit() handles strided values/gates cleanly on CPU fallback.
    comp.commit(torch.full((rows,), 2, dtype=torch.int32), (values_out, gates_out), meta)
    comp.release_examples()
    assert comp.vg is None and comp.local_vg is None and comp.values is None and comp.gates is None


def test_prepared_compressor_legacy_fallback_when_strided_vg_unavailable(monkeypatch):
    """Older b12x builds without SUPPORTS_STRIDED_VG retain separate V and G projections."""
    proj_names = []

    class _FakeProj:
        def __init__(self, src, weight, out, *, session, name, **kwargs):
            proj_names.append(name)
            self.plan = SimpleNamespace(name=name)

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(ds_attn, "UnquantizedProjection", _FakeProj)
    monkeypatch.setattr(ds_attn, "declare", lambda *a, **k: None)
    monkeypatch.setattr(ds_attn, "register_finalizer", lambda *a, **k: None)
    monkeypatch.setattr(ds_attn, "persistent_copy", lambda t: t)
    monkeypatch.setattr(ds_attn, "record_numeric_tensor", lambda t: None)
    monkeypatch.setattr(ds_attn.mla_compress, "SUPPORTS_STRIDED_VG", False, raising=False)
    monkeypatch.setattr(ds_attn.mla_compress, "supports_strided_vg", lambda: False, raising=False)
    monkeypatch.setattr(ds_attn.mla_compress, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        ds_attn.mla_compress,
        "plan",
        lambda caps: SimpleNamespace(request=lambda **kw: SimpleNamespace()),
    )

    tokens, rows = 64, 4
    source = torch.randn((tokens, 64), dtype=torch.bfloat16)
    weights = {
        "values": torch.randn((512, 64), dtype=torch.bfloat16),
        "gates": torch.randn((512, 64), dtype=torch.bfloat16),
        "norm": torch.ones((512,), dtype=torch.float32),
    }
    comp = ds_attn.PreparedCompressor(
        0, weights, source, _fake_metadata(tokens, rows), _fake_pool(2),
        torch.arange(tokens, dtype=torch.int64), session=None, name="layer0.compress",
    )
    assert comp.fused_vg is False
    assert proj_names == ["layer0.compress.values", "layer0.compress.gates"]
    assert comp.project_gates is not None


def test_prepared_global_kv_plans_handles_fused_compressor():
    gkv = ds_attn.PreparedGlobalKV.__new__(ds_attn.PreparedGlobalKV)
    p_vg, p_comp, p_ik, p_w, p_in = object(), object(), object(), object(), object()
    gkv.compressor = SimpleNamespace(project_values=SimpleNamespace(plan=p_vg), project_gates=None, plan=p_comp)
    gkv.index_key = SimpleNamespace(plan=p_ik)
    gkv.writer = SimpleNamespace(plan=p_w)
    gkv.index_norm = SimpleNamespace(plan=p_in)
    assert gkv.plans() == (p_vg, p_comp, p_ik, p_w, p_in)


def test_prepared_attention_plans_handles_fused_compressor():
    """PreparedAttention.plans() handles fused ratio-2 compressor where project_gates is None."""
    attn = ds_attn.PreparedAttention.__new__(ds_attn.PreparedAttention)
    p_qkv, p_qb, p_nq, p_ww = object(), object(), object(), object()
    p_vg, p_comp, p_ik, p_gw, p_in = object(), object(), object(), object(), object()
    p_iq, p_iw, p_sel, p_mla, p_wo = object(), object(), object(), object(), object()
    attn.projections = {
        "qkv_a": SimpleNamespace(plan=p_qkv, quantizer_plan=None),
        "q_b": SimpleNamespace(plan=p_qb, quantizer_plan=None),
    }
    attn.norm_quant = SimpleNamespace(plan=p_nq)
    attn.query_norm = None
    attn.window_norm = None
    attn.window_writer = SimpleNamespace(plan=p_ww)
    attn.global_kv = SimpleNamespace(
        compressor=SimpleNamespace(
            project_values=SimpleNamespace(plan=p_vg),
            project_vg=SimpleNamespace(plan=p_vg),
            project_gates=None,
            plan=p_comp,
        ),
        index_key=SimpleNamespace(plan=p_ik),
        writer=SimpleNamespace(plan=p_gw),
        index_norm=SimpleNamespace(plan=p_in),
    )
    attn.selectors = [SimpleNamespace(plan=p_sel)]
    attn.index_query = SimpleNamespace(plan=p_iq, quantizer_plan=None)
    attn.index_weight = SimpleNamespace(plan=p_iw)
    attn.attention = SimpleNamespace(plan=p_mla)
    attn.output_projection = SimpleNamespace(plan=p_wo)
    assert attn.plans() == (p_qkv, p_qb, p_nq, p_ww, p_vg, p_comp, p_ik, p_gw, p_in, p_iq, p_iw, p_sel, p_mla, p_wo)


@pytest.mark.parametrize(
    ("write_qbf", "write_scale_rows"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_mla_norm_quant_optional_outputs_skip_dead_allocations(monkeypatch, write_qbf, write_scale_rows):
    seen_queries = []
    seen_prep = []
    seen_runs = []

    @dataclass(frozen=True, kw_only=True)
    class _ModernQuery:
        rows: int
        query_weight_dtype: str
        kv_weight_dtype: str
        query_features: int = 1280
        kv_features: int = 512
        epsilon: float = 1e-20
        min_amax: float = 1e-4
        affine_prefetch_ready: bool = False
        release_dependents: bool = False
        write_qbf: bool = True
        write_scale_rows: bool = True
        kv_rope_dim: int = 0

    def _fake_plan(query):
        seen_queries.append(query)

        class _State:
            def run(self, src, qw, kw, q, kv, v, r, m, **kw_args):
                seen_prep.append((q is not None, r is not None))

        def _req(*, name, prepare_call, benchmark_call):
            call = prepare_call(_State())
            call.run()
            return SimpleNamespace(name=name)

        return SimpleNamespace(request=_req)

    def _fake_run(projected, qw, kw, query, kv, v, sr, sm, *, plan, cos=None, sin=None):
        seen_runs.append((query is not None, kv is not None, v is not None, sr is not None, sm is not None))

    monkeypatch.setattr(norm_quant_mod.mla_norm_mxfp8, "Query", _ModernQuery)
    monkeypatch.setattr(norm_quant_mod.mla_norm_mxfp8, "plan", _fake_plan)
    monkeypatch.setattr(norm_quant_mod.mla_norm_mxfp8, "run", _fake_run)
    monkeypatch.setattr(norm_quant_mod, "declare", lambda *a, **k: None)
    monkeypatch.setattr(norm_quant_mod, "register_finalizer", lambda *a, **k: None)
    monkeypatch.setattr(norm_quant_mod, "input_factory", lambda *a, **k: (lambda: None))
    monkeypatch.setattr(norm_quant_mod, "record_numeric_tensor", lambda *a, **k: None)
    @dataclass(frozen=True)
    class _FakeMXFP8Rows:
        values: torch.Tensor
        scale_rows: torch.Tensor | None
        scale_mma: torch.Tensor

    monkeypatch.setattr(norm_quant_mod.mxfp8, "MXFP8Rows", _FakeMXFP8Rows, raising=False)
    monkeypatch.setattr(
        norm_quant_mod.mxfp8,
        "dense_rows_storage_shapes",
        lambda r, c: ((r, c), (1, r, c // 32), (1, 1, 1, 32, 4, 4)),
    )
    monkeypatch.setattr(
        norm_quant_mod.mxfp8,
        "dense_rows_from_bases",
        lambda v, sr, sm: _FakeMXFP8Rows(v, sr, sm.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)),
    )
    allocated_roles = []
    orig_decl = norm_quant_mod.declaration_tensor

    def _spy_decl(ex, role, shape, dtype, device):
        allocated_roles.append(role)
        return orig_decl(ex, role, shape, dtype, device)

    monkeypatch.setattr(norm_quant_mod, "declaration_tensor", _spy_decl)

    assert norm_quant_mod.PreparedMLANormQuant.supports_optional_outputs() is True
    rows = 64
    proj = torch.zeros((rows, 1792), dtype=torch.bfloat16)
    q_buf = torch.zeros((rows, 1280), dtype=torch.bfloat16)
    kv_buf = torch.zeros((rows, 512), dtype=torch.bfloat16)
    qw = torch.ones((1280,), dtype=torch.bfloat16)
    kw = torch.ones((512,), dtype=torch.bfloat16)

    examples = {}
    nq = norm_quant_mod.PreparedMLANormQuant(
        proj, (qw, kw), q_buf, kv_buf, eps=1e-20, session=None, name="nq",
        examples=examples, write_qbf=write_qbf, write_scale_rows=write_scale_rows,
    )
    assert seen_queries[-1].write_qbf is write_qbf
    assert seen_queries[-1].write_scale_rows is write_scale_rows
    assert seen_prep[-1] == (write_qbf, write_scale_rows)
    assert ("mla.query.scale_rows" in allocated_roles) is write_scale_rows
    assert (nq.encoded_bases[1] is not None) is write_scale_rows
    assert (nq.encoded.scale_rows is not None) is write_scale_rows

    nq.functional(session=None)
    nq._release_examples()
    q_out, kv_out, bases = nq(proj)
    assert (q_out is not None) is write_qbf
    assert kv_out is not None
    assert bases[0] is not None
    assert (bases[1] is not None) is write_scale_rows
    assert bases[2] is not None
    assert seen_runs[-1] == (write_qbf, True, True, write_scale_rows, True)


def test_quantized_projection_init_and_functional_with_none_scale_rows(monkeypatch):
    """QuantizedProjection.__init__ and functional() accept preencoded MXFP8Rows with scale_rows=None."""
    from b12x.gemm import blockscaled
    from b12x.quantization import mxfp8

    @dataclass(frozen=True)
    class _FakeMXFP8Rows:
        values: torch.Tensor
        scale_rows: torch.Tensor | None
        scale_mma: torch.Tensor

    class _FakeWeight:
        def __init__(self, out_features, in_features, packed):
            self.out_features = out_features
            self.in_features = in_features
            self.padded_in_features = in_features
            self.weight = packed

    rows, in_f, out_f = 16, 1280, 64
    v = torch.zeros((rows, in_f), dtype=torch.float8_e4m3fn)
    mma_base = torch.zeros((1, 1, 10, 32, 4, 4), dtype=torch.uint8)
    mma_view = mma_base.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    encoded = _FakeMXFP8Rows(v, None, mma_view)

    wv = torch.zeros((out_f, in_f), dtype=torch.float8_e4m3fn)
    wsr = torch.zeros((1, out_f, in_f // 32), dtype=torch.uint8)
    wmma_base = torch.zeros((1, 1, 10, 32, 4, 4), dtype=torch.uint8)
    wmma_view = wmma_base.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    weight = _FakeWeight(out_f, in_f, _FakeMXFP8Rows(wv, wsr, wmma_view))

    monkeypatch.setattr(mxfp8, "MXFP8Rows", _FakeMXFP8Rows, raising=False)
    monkeypatch.setattr(
        mxfp8,
        "dense_rows_storage_shapes",
        lambda r, c: ((r, c), (1, r, c // 32), (1, (r + 127) // 128, (c + 127) // 128, 32, 4, 4)),
    )
    monkeypatch.setattr(mxfp8, "dense_scale_storage", linear_mod.mxfp8_scale_mma_storage, raising=False)
    monkeypatch.setattr(blockscaled, "MXFP8LinearWeight", _FakeWeight)
    monkeypatch.setattr(linear_mod.sm103_projection, "is_sm103", lambda _dev: False)
    monkeypatch.setattr(linear_mod, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(linear_mod, "declare", lambda *a, **k: None)
    monkeypatch.setattr(linear_mod, "register_finalizer", lambda *a, **k: None)
    monkeypatch.setattr(blockscaled, "query_from_call", lambda *a, **k: SimpleNamespace())
    fake_plan = SimpleNamespace(
        request=lambda **kw: SimpleNamespace(**kw),
        memory_requirements=lambda: SimpleNamespace(scratch_nbytes=64),
    )
    monkeypatch.setattr(blockscaled, "plan", lambda *a, **k: fake_plan)

    src = torch.zeros((rows, in_f), dtype=torch.bfloat16)
    out = torch.zeros((rows, out_f), dtype=torch.bfloat16)
    ws = torch.zeros((64,), dtype=torch.uint8)
    proj = linear_mod.QuantizedProjection(
        src, weight, out, session=None, name="q_b", workspace=ws, activation_mode="auto", encoded=encoded,
    )
    assert proj.encoded_bases[1] is None
    assert proj.encoded.scale_rows is None
    proj.functional(session=None)
    assert proj.encoded_layout is not None
    assert proj.encoded_layout[0] == ((rows, in_f), torch.float8_e4m3fn)
    assert proj.encoded_layout[1] is None
    assert proj.encoded_layout[2] == ((1, 1, 10, 32, 4, 4), torch.uint8)


def test_quantized_projection_preencoded_accepts_none_source(monkeypatch):
    """QuantizedProjection.__call__ works with source=None and scale_rows=None when preencoded."""
    seen = []

    class _FakeGemm:
        @staticmethod
        def mxfp8_mm_bases(vals, scales, w_v, w_s, out, ws, *, plan, live_tokens=None):
            seen.append((vals.device, scales.device, tuple(out.shape)))
            out.zero_()

    import b12x

    monkeypatch.setattr(b12x, "gemm", _FakeGemm)
    proj = linear_mod.QuantizedProjection.__new__(linear_mod.QuantizedProjection)
    proj.output = None
    proj.output_layout = ((8, 32), (32, 1), torch.bfloat16)
    proj.workspace = None
    proj.workspace_nbytes = 64
    proj.bias = None
    proj.encoded = None
    proj.encoded_layout = (((8, 1280), torch.float8_e4m3fn), ((1, 8, 40), torch.uint8), ((1, 1, 1, 32, 4, 4), torch.uint8))
    proj.quantizer_plan = None
    proj.parts = (torch.zeros((32, 1280), dtype=torch.float8_e4m3fn), torch.zeros((1,), dtype=torch.uint8), None)
    proj.plan = SimpleNamespace()
    proj.sm103 = False

    v = torch.zeros((8, 1280), dtype=torch.float8_e4m3fn)
    m = torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    out = proj(None, encoded_bases=(v, None, m))
    assert tuple(out.shape) == (8, 32)
    assert seen == [(torch.device("cpu"), torch.device("cpu"), (8, 32))]


@pytest.mark.parametrize("has_indexer", [False, True])
def test_concurrent_attention_aux_storage_dag_with_none_query_low_and_scale_rows(has_indexer):
    """ConcurrentAttentionAux traces cleanly through make_fx + _lower_storage with query_low=None, row_base=None."""
    from ignition.preparation.compilation import _lower_storage

    rows = 16
    aux = proj_overlap_mod.ConcurrentAttentionAux.__new__(proj_overlap_mod.ConcurrentAttentionAux)
    aux.has_indexer = has_indexer
    aux.q_preencoded = True
    aux.iq_preencoded = has_indexer
    aux.q_live_tokens_gating = False
    aux.q_layout = ((rows, 64 * 512), (64 * 512, 1), torch.bfloat16)
    aux.workspace_nbytes = 256
    aux.q_weights = (torch.zeros((64 * 512, 1280), dtype=torch.float8_e4m3fn), torch.zeros((1,), dtype=torch.uint8))
    aux.q_gain = aux.q_act_scale = None
    aux.q_scale_kind = 0
    aux.q_handle = 1
    aux.q_head_dim = 512
    aux.iq_head_dim = 128
    aux.rope_dim = 64
    aux.stream_handle = 1234
    aux.handle = 7
    if has_indexer:
        aux.iq_layout = ((rows, 32 * 128), (32 * 128, 1), torch.bfloat16)
        aux.iw_layout = ((rows, 32), (32, 1), torch.float32)
        aux.quant_layouts = ((((rows, 64), (64, 1), torch.uint8), ((rows, 4), (4, 1), torch.uint8)),)
        aux.iq_weights = (torch.zeros((32 * 128, 1280), dtype=torch.float8_e4m3fn), torch.zeros((1,), dtype=torch.uint8))
        aux.iq_gain = aux.iq_act_scale = None
        aux.iq_scale_kind = 0
        aux.iq_handle = 2
        aux.iw_weight = torch.zeros((32, 64), dtype=torch.bfloat16)
        aux.iw_handle = 3
        aux.selector_handles = [4]
        aux.selector_starts = [0]
        aux.selector_ends = [rows]

    source = torch.zeros((rows, 64), dtype=torch.bfloat16)
    layer_angles = torch.zeros((rows, 64), dtype=torch.float32)
    index_angles = torch.zeros((rows, 64), dtype=torch.float32)
    vals = torch.zeros((rows, 1280), dtype=torch.float8_e4m3fn)
    mma = torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    dep = torch.zeros((rows, 512), dtype=torch.bfloat16)

    def _fn(src, la, ia, vb, mb, d):
        pending = aux.start(
            None, src, la, index_angles=ia if has_indexer else None,
            encoded_bases=(vb, None, mb), anchors=(d,),
        )
        if has_indexer:
            iq, iw, _ = aux.finish_indexer(pending, d)
            q = aux.finish(pending, iq)
            return q, iq, iw
        return aux.finish(pending, d)

    gm = make_fx(
        _fn, tracing_mode="fake", _allow_non_fake_inputs=True, _disable_torch_fn_metadata_mode=True,
    )(source, layer_angles, index_angles, vals, mma, dep)
    # Inspect the actual FX graph nodes BEFORE _lower_storage consumes them to verify
    # order_barrier explicitly anchors encoded_bases[0] (vb) and encoded_bases[2] (mb) onto q_out.
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    vb_node, mb_node = placeholders[3], placeholders[4]
    barrier_nodes = [
        n for n in gm.graph.nodes
        if n.op == "call_function" and n.target == torch.ops.flare.order_barrier.default
    ]
    assert barrier_nodes, gm.code
    barrier_anchors = [n.args[0] for n in barrier_nodes]
    assert vb_node in barrier_anchors, f"vb not anchored in {barrier_nodes}"
    assert mb_node in barrier_anchors, f"mb not anchored in {barrier_nodes}"
    assert all(arg is not None for arg in barrier_anchors)
    for n in barrier_nodes:
        assert len(n.args[1]) >= 1 and all(out is not None for out in n.args[1])
    calls = _lower_storage(gm)
    assert len(calls) >= (3 if has_indexer else 2)


def test_projection_overlap_custom_ops_torch214_schema_compatible(monkeypatch):
    """Re-inferring all projection_overlap custom ops under torch 2.14.1 SUPPORTED_PARAM_TYPES succeeds."""
    from torch._library import infer_schema

    # Strip the 8 optional-list Tensor types added after torch 2.14.1.
    stripped = {
        k: v
        for k, v in infer_schema.SUPPORTED_PARAM_TYPES.items()
        if "[]?" not in v
    }
    monkeypatch.setattr(infer_schema, "SUPPORTED_PARAM_TYPES", stripped)

    # Negative control: list[torch.Tensor] | None must be rejected under stripped torch 2.14.1 rules.
    def _forbidden_op(xs: list[torch.Tensor] | None) -> None:
        return None

    with pytest.raises(ValueError, match="unsupported type"):
        infer_schema.infer_schema(_forbidden_op, mutates_args=())

    for op_def in (
        proj_overlap_mod._start_attn_preencoded_rope,
        proj_overlap_mod._join_attn_preencoded_rope,
        proj_overlap_mod._start_attn_aux_indexed,
        proj_overlap_mod._join_attn_aux_indexer,
        proj_overlap_mod._join_attn_aux_indexed,
    ):
        mutated = tuple(
            arg.name
            for arg in op_def._opoverload._schema.arguments
            if arg.alias_info is not None and arg.alias_info.is_write
        )
        schema_str = infer_schema.infer_schema(op_def._init_fn, mutates_args=mutated)
        assert "Tensor[]?" not in schema_str, schema_str
        assert "Tensor?[]?" not in schema_str, schema_str


def test_bootstrap_collective_runtimes_uses_exported_speculative_widths(monkeypatch):
    """TP-only _collective_runtimes sizes SpeculativeAcceptance broadcast layout to exported SA width."""
    seen_widths = []
    from hyperflare_recipes.components import speculation as spec_mod

    orig_layout = spec_mod.SpeculativeAcceptance.broadcast_layout

    def _spy_layout(batch, width):
        seen_widths.append((batch, width))
        return orig_layout(batch, width)

    monkeypatch.setattr(spec_mod.SpeculativeAcceptance, "broadcast_layout", staticmethod(_spy_layout))
    monkeypatch.setattr(ds_bootstrap, "create_roce_runtime", lambda *a, **kw: SimpleNamespace(**kw))

    cfg = SimpleNamespace(
        devices=(0, 1, 2, 3),
        dp_ep=False,
        prefill_chunk_size=1024,
        decode_tokens=512,
        request_capacity=32,
        draft_block_size=4,
        dspark=True,
        batch_capacities=(1, 32),
        speculative_widths=(1, 6),
        exported_speculative_widths=(1, 6, 16),
        draft_tokens=5,
        packed_prefill_max_tokens=1024,
        all_reduce_tokens=512,
        roce_ring=False,
        roce_chain=False,
    )
    coordinator = SimpleNamespace(spans_hosts=True)
    ds_bootstrap._collective_runtimes(
        cfg, None, torch.device("cpu"), coordinator=coordinator, core_storage=SimpleNamespace(),
        verification_samples=512,
    )
    assert seen_widths == [(32, 16)]


@pytest.mark.parametrize(
    ("tokens", "index_q_kind", "expect_write_qbf", "expect_write_scale_rows"),
    [
        (64, None, False, False),
        (64, "mxfp8_4096", False, False),
        (32, "mxfp8_2048", True, False),
        (64, "mxfp8_2048", False, False),
    ],
)
def test_prepared_attention_norm_quant_optional_output_wiring(
    monkeypatch, tokens, index_q_kind, expect_write_qbf, expect_write_scale_rows
):
    from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
    from b12x.quantization import mxfp8
    from ignition.preparation.scratch import ScratchArena

    from hyperflare_recipes.components.paged_batch import Metadata

    def _mxfp8_w(out_f, in_f):
        vals = torch.zeros((out_f, in_f), dtype=torch.float8_e4m3fn)
        sr = torch.full((1, out_f, in_f // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        sm = torch.full((1, (out_f + 127) // 128, (in_f + 127) // 128, 32, 4, 4), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        ).permute(3, 4, 1, 5, 2, 0)
        return MXFP8LinearWeight(
            weight=mxfp8.MXFP8Rows(values=vals, scale_rows=sr, scale_mma=sm),
            out_features=out_f, in_features=in_f, padded_in_features=in_f,
        )

    class _Stub(SimpleNamespace):
        def functional(self, **kwargs):
            return self

    seen_nq_kwargs = []

    class _FakeNQ(_Stub):
        @staticmethod
        def supports_kv_rope():
            return True

        @staticmethod
        def supports_optional_outputs():
            return True

        def __init__(self, *args, **kwargs):
            seen_nq_kwargs.append(dict(kwargs))
            self.encoded = _mxfp8_w(tokens, 1280).weight
            self.plan = object()
            self.kv_rope_dim = int(kwargs.get("kv_rope_dim", 0))

    class _FakeQP(linear_mod.QuantizedProjection):
        def __init__(self, source, weight, output, **kwargs):
            self.weight = weight
            self.output = output
            self.plan = object()
            self.encoded = kwargs.get("encoded")
            self.encoded_layout = None
            self.quantizer_plan = object() if kwargs.get("mxfp8_min_amax") is not None else None
            self.bias = None
            self.activation_scale = None
            self.live_tokens_gating = bool(kwargs.get("live_tokens_gating", False))
            if self.encoded is not None:
                self.parts = (weight.weight.values, torch.zeros((1,), dtype=torch.uint8), None)

        def functional(self, **kwargs):
            return self

    class _FakeArena(ScratchArena):
        def __init__(self):
            self.overlap = False

        def register_parallel(self, *plans):
            pass

    monkeypatch.setattr(ds_attn.sm103_projection, "is_sm103", lambda device: False)
    monkeypatch.setattr(ds_attn.mla_norm_mxfp8, "is_supported", lambda device: True)
    monkeypatch.setattr(ds_attn, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(ds_attn, "PreparedMLANormQuant", _FakeNQ)
    monkeypatch.setattr(ds_attn, "QuantizedProjection", _FakeQP)
    monkeypatch.setattr(
        ds_attn, "UnquantizedProjection",
        lambda *a, **kw: _Stub(plan=object(), bias=None, weight=a[1], output=a[2]),
    )
    monkeypatch.setattr(
        ds_attn, "PreparedGlobalKV",
        lambda *a, **kw: _Stub(
            compressor=_Stub(project_values=_Stub(plan=object()), project_gates=None, plan=object()),
            index_key=_Stub(plan=object()), writer=_Stub(plan=object()), index_norm=_Stub(plan=object()),
        ),
    )
    for cls_name in (
        "PreparedRMSNorm", "PreparedGroupedOutputProjection",
        "PreparedCompressedCacheWriter", "PreparedCompressedMLA", "PreparedMXFP4Indexer",
    ):
        monkeypatch.setattr(ds_attn, cls_name, lambda *a, **kw: _Stub(plan=object()))

    metadata = Metadata.allocate(tokens, 1, 2, "cpu", max_query_tokens=tokens)
    scratch = ds_attn.AttentionScratch.allocate(tokens, 4, "cpu")
    config = SimpleNamespace(
        text={"compress_ratios": [0, 0, 2], "rms_norm_eps": 1e-20, "candidate_source_layer_id": 20},
        source=lambda layer: SimpleNamespace(layer=2),
    )
    pool = SimpleNamespace(
        config=config,
        window=lambda *a, **kw: torch.zeros((2, (128 + tokens) * 528), dtype=torch.uint8),
        pages={
            "layer2.index_page": torch.zeros((2, 64, 128), dtype=torch.uint8),
            "layer2.latent_page": torch.zeros((2, 64, 528), dtype=torch.uint8),
        },
    )
    rotary = SimpleNamespace(
        split=True,
        values=torch.zeros((max(tokens, 64), 64), dtype=torch.float32),
        for_positions=lambda *a, **kw: SimpleNamespace(
            split=True, values=torch.zeros((tokens, 64), dtype=torch.float32)
        ),
    )
    window_metadata = SimpleNamespace(
        metadata=metadata, mode="verify", window_page_size=128 + tokens,
        window_indices=torch.zeros((tokens, 128), dtype=torch.int32),
        window_lengths=torch.ones(tokens, dtype=torch.int32),
        window_slots=torch.arange(tokens, dtype=torch.int64),
        token_offsets=torch.arange(tokens, dtype=torch.int32),
        replay_start=None, visible=None,
        rotary_angles=lambda *a, **kw: SimpleNamespace(
            split=True, values=torch.zeros((tokens, 64), dtype=torch.float32)
        ),
        compressed=lambda ratio: SimpleNamespace(
            lengths=torch.ones(tokens, dtype=torch.int32),
            active_width=torch.tensor([1], dtype=torch.int32),
            index_lengths=torch.ones(tokens, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(ds_attn, "AttentionIndices", type(window_metadata))

    weights = {
        "qkv_a": _mxfp8_w(1792, 5120),
        "q_b": _mxfp8_w(8192, 1280),
        "q_norm": torch.ones(1280, dtype=torch.bfloat16),
        "kv_norm": torch.ones(512, dtype=torch.bfloat16),
        "output": object(),
        "sink": torch.zeros(16, dtype=torch.float32),
    }
    layer = 0
    if index_q_kind is not None:
        layer = 2
        weights["index_q"] = _mxfp8_w(4096 if index_q_kind == "mxfp8_4096" else 2048, 1280)
        weights["index_weights"] = torch.zeros((32, 5120), dtype=torch.bfloat16)
        weights["compressor"] = {}

    ds_attn.PreparedAttention(
        layer, weights, torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        scratch, metadata, pool, rotary, mode="verify", world=4,
        session=SimpleNamespace(native_dense_activations=False),
        name=f"layer{layer}.attn", workspace=_FakeArena(), window_metadata=window_metadata,
    )
    assert len(seen_nq_kwargs) == 1
    assert seen_nq_kwargs[0]["write_qbf"] is expect_write_qbf
    assert seen_nq_kwargs[0]["write_scale_rows"] is expect_write_scale_rows


def test_prepared_compressor_caches_vg_weight_across_catalog_graphs(monkeypatch):
    """Constructing 227 graphs over the same ratio-2 compressor weights allocates vg_weight once."""
    seen_weights = []

    class _FakeProj:
        def __init__(self, src, weight, out, *, session, name, **kwargs):
            seen_weights.append(weight)
            self.weight = weight
            self.plan = SimpleNamespace(name=name)

        def functional(self, **kwargs):
            return self

    class _FakePlan:
        def __init__(self, caps):
            self.caps = caps
            self.handle = 3

        def request(self, *, name, prepare_call):
            return SimpleNamespace(name=name)

    monkeypatch.setattr(ds_attn, "UnquantizedProjection", _FakeProj)
    monkeypatch.setattr(ds_attn, "declare", lambda *a, **k: None)
    monkeypatch.setattr(ds_attn, "register_finalizer", lambda *a, **k: None)
    monkeypatch.setattr(ds_attn, "persistent_copy", lambda t: t)
    monkeypatch.setattr(ds_attn, "record_numeric_tensor", lambda t: None)
    monkeypatch.setattr(ds_attn.mla_compress, "SUPPORTS_STRIDED_VG", True, raising=False)
    monkeypatch.setattr(ds_attn.mla_compress, "supports_strided_vg", lambda: True, raising=False)
    monkeypatch.setattr(ds_attn.mla_compress, "Caps", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(ds_attn.mla_compress, "plan", lambda caps: _FakePlan(caps))

    w_v = torch.randn((512, 64), dtype=torch.bfloat16)
    w_g = torch.randn((512, 64), dtype=torch.bfloat16)
    weights = {"values": w_v, "gates": w_g, "norm": torch.ones((512,), dtype=torch.float32)}
    original_keys = set(weights.keys())
    pool = _fake_pool(ratio=2)
    meta = _fake_metadata(64, 2, live_tokens=32)
    source = torch.randn((64, 64), dtype=torch.bfloat16)
    slots = torch.arange(64, dtype=torch.int64)
    examples = {}

    for g in range(227):
        ds_attn.PreparedCompressor(
            0, weights, source, meta, pool, slots,
            session=SimpleNamespace(), name=f"graph{g}.layer2.comp", examples=examples,
        )

    assert len(seen_weights) == 227
    first = seen_weights[0]
    assert all(w is first for w in seen_weights), "all 227 graphs must share one cached vg_weight tensor"
    assert torch.equal(first[:512], w_v) and torch.equal(first[512:], w_g)
    # Declared weight dict keys remain untouched so --reuse-weights layouts do not change.
    assert set(weights.keys()) == original_keys

    # In-place mutation of either source weight invalidates the cached concatenation.
    w_v.add_(1.0)
    refreshed = ds_attn._compressor_vg_weight(w_v, w_g)
    assert refreshed is not first
    assert torch.equal(refreshed[:512], w_v) and torch.equal(refreshed[512:], w_g)

    # Swapping gates_weight produces a fresh concatenation without returning stale data.
    w_g2 = torch.randn((512, 64), dtype=torch.bfloat16)
    swapped = ds_attn._compressor_vg_weight(w_v, w_g2)
    assert swapped is not refreshed
    assert torch.equal(swapped[512:], w_g2)

    # Releasing source weights automatically evicts the cache entry via weakref finalizer.
    v_id = id(w_v)
    assert v_id in ds_attn._COMPRESSOR_VG_WEIGHT_CACHE
    seen_weights.clear()
    del first, refreshed, swapped, weights, w_v, w_g, w_g2
    gc.collect()
    assert v_id not in ds_attn._COMPRESSOR_VG_WEIGHT_CACHE


def test_compressor_vg_weight_cache_works_with_fake_tensors():
    """FakeTensorMode weights are cached safely by identity without invoking Tensor.__eq__."""
    with FakeTensorMode():
        v = torch.empty((512, 64), dtype=torch.bfloat16, device="cuda")
        g = torch.empty((512, 64), dtype=torch.bfloat16, device="cuda")
        vg1 = ds_attn._compressor_vg_weight(v, g)
        vg2 = ds_attn._compressor_vg_weight(v, g)
        assert vg1 is vg2
        assert tuple(vg1.shape) == (1024, 64)
        assert vg1.dtype == torch.bfloat16
        assert vg1.device.type == "cuda"
        vid = id(v)
    del vg1, vg2, v, g
    gc.collect()
    assert vid not in ds_attn._COMPRESSOR_VG_WEIGHT_CACHE

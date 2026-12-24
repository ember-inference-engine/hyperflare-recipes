# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit, wiring, and TorchInductor DAG tests for index_query MXFP8 prequant reuse."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
from b12x.quantization import mxfp8
from ignition.preparation.scratch import ScratchArena

from hyperflare_recipes.components import dense_epilogues, projection_overlap
from hyperflare_recipes.components.linear import QuantizedProjection
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention
from hyperflare_recipes.recipes.deepseek41.attention import (
    AttentionScratch,
    PreparedAttention,
)


def _fake_mxfp8_linear_weight(
    out_features: int,
    in_features: int,
    *,
    padded_in_features: int | None = None,
) -> MXFP8LinearWeight:
    padded_k = in_features if padded_in_features is None else padded_in_features
    values = torch.zeros((out_features, padded_k), dtype=torch.float8_e4m3fn)
    scale_rows = torch.full(
        (1, out_features, padded_k // 32), 127, dtype=torch.uint8
    ).view(torch.float8_e8m0fnu)
    row_tiles = (out_features + 127) // 128
    k_tiles = (padded_k + 127) // 128
    scale_mma_phys = torch.full(
        (1, row_tiles, k_tiles, 32, 4, 4), 127, dtype=torch.uint8
    )
    scale_mma = scale_mma_phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    rows = mxfp8.MXFP8Rows(values=values, scale_rows=scale_rows, scale_mma=scale_mma)
    return MXFP8LinearWeight(
        weight=rows,
        out_features=out_features,
        in_features=in_features,
        padded_in_features=padded_k,
    )


def _mock_lowering(m: int, n: int, k: int):
    return SimpleNamespace(
        m=m,
        n=n,
        k=k,
        l=1,
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype="bfloat16",
        sf_vec_size=32,
        swap_ab=False,
        plain_fp8=False,
        block_fp8=False,
        is_mxfp6=False,
        policy=SimpleNamespace(split_k_slices=1),
        mma_tiler_mn=(64, 128),
    )


class _StubComponent(SimpleNamespace):
    def functional(self, **kwargs):
        return self


@pytest.mark.parametrize(
    ("tokens", "sm103", "index_q_kind", "native_dense", "expect_preencoded"),
    [
        pytest.param(32, False, "mxfp8_4096", False, True, id="sm120_m32_n4096"),
        pytest.param(128, False, "mxfp8_4096", False, True, id="sm120_m128_n4096"),
        pytest.param(28, False, "mxfp8_4096", False, False, id="sm120_m28_a16_cutoff"),
        pytest.param(32, True, "mxfp8_4096", False, False, id="sm103_disabled"),
        pytest.param(32, False, "non_mxfp8", False, False, id="non_mxfp8_weight"),
        pytest.param(32, False, "mxfp8_padded_mismatch", False, False, id="k_pad_mismatch"),
        pytest.param(32, False, "mxfp8_2048", False, False, id="sm120_m32_n2048_a16"),
        pytest.param(64, False, "mxfp8_2048", False, True, id="sm120_m64_n2048_quantized"),
        pytest.param(32, False, "mxfp8_2048", True, True, id="native_dense_overrides_a16"),
    ],
)
def test_prepared_attention_index_query_prequant_admission(
    monkeypatch,
    tokens: int,
    sm103: bool,
    index_q_kind: str,
    native_dense: bool,
    expect_preencoded: bool,
):
    monkeypatch.setattr(ds_attention.sm103_projection, "is_sm103", lambda device: sm103)
    monkeypatch.setattr(
        ds_attention.mla_norm_mxfp8, "is_supported", lambda device: not sm103
    )
    monkeypatch.setattr(ds_attention, "register_finalizer", lambda *a, **kw: None)

    proj_calls: dict[str, dict] = {}
    concurrent_calls: list[dict] = []

    class _FakeQuantizedProjection(QuantizedProjection):
        def __init__(self, source, weight, output, **kwargs):
            short = kwargs["name"].rsplit(".", 1)[-1]
            proj_calls[short] = dict(kwargs)
            self.weight = weight
            self.output = output
            self.plan = object()
            self.encoded = kwargs.get("encoded")
            self.encoded_layout = None
            self.quantizer_plan = (
                object() if kwargs.get("mxfp8_min_amax") is not None else None
            )
            self.bias = None
            self.activation_scale = None
            self.live_tokens_gating = bool(kwargs.get("live_tokens_gating", False))
            if self.encoded is not None:
                self.parts = (
                    weight.weight.values,
                    torch.zeros((1,), dtype=torch.uint8),
                    None,
                )

        def functional(self, **kwargs):
            return self

    class _FakeNormQuant(_StubComponent):
        def __init__(self, *args, **kwargs):
            self.encoded = _fake_mxfp8_linear_weight(tokens, 1280).weight
            self.plan = object()
            self.kv_rope_dim = int(kwargs.get("kv_rope_dim", 0))

    class _FakeConcurrent(_StubComponent):
        def __init__(self, q_b, **kwargs):
            concurrent_calls.append(dict(q_b=q_b, **kwargs))
            self.has_indexer = kwargs.get("index_query") is not None

    monkeypatch.setattr(ds_attention, "QuantizedProjection", _FakeQuantizedProjection)
    monkeypatch.setattr(ds_attention, "PreparedMLANormQuant", _FakeNormQuant)
    monkeypatch.setattr(ds_attention, "ConcurrentAttentionAux", _FakeConcurrent)
    monkeypatch.setattr(
        ds_attention,
        "UnquantizedProjection",
        lambda *a, **kw: _StubComponent(plan=object(), bias=None, weight=a[1], output=a[2]),
    )
    monkeypatch.setattr(
        ds_attention,
        "PreparedGlobalKV",
        lambda *a, **kw: _StubComponent(
            compressor=_StubComponent(
                project_values=_StubComponent(plan=object()),
                plan=object(),
            ),
            index_key=_StubComponent(plan=object()),
            writer=_StubComponent(plan=object()),
            index_norm=_StubComponent(plan=object()),
        ),
    )
    for cls_name in (
        "PreparedRMSNorm",
        "PreparedGroupedOutputProjection",
        "PreparedCompressedCacheWriter",
        "PreparedCompressedMLA",
        "PreparedMXFP4Indexer",
    ):
        monkeypatch.setattr(
            ds_attention, cls_name, lambda *a, **kw: _StubComponent(plan=object())
        )

    class _FakeArena(ScratchArena):
        def __init__(self):
            self.overlap = True
            self._stream = SimpleNamespace(cuda_stream=1234)

        @property
        def auxiliary_stream(self):
            return self._stream

        def register_parallel(self, *plans):
            pass

    if index_q_kind == "mxfp8_4096":
        index_q_weight = _fake_mxfp8_linear_weight(4096, 1280)
    elif index_q_kind == "mxfp8_2048":
        index_q_weight = _fake_mxfp8_linear_weight(2048, 1280)
    elif index_q_kind == "mxfp8_padded_mismatch":
        index_q_weight = _fake_mxfp8_linear_weight(4096, 1280, padded_in_features=1408)
    else:
        index_q_weight = SimpleNamespace(
            weight=object(), out_features=4096, in_features=1280, padded_in_features=1280
        )

    metadata = Metadata.allocate(tokens, 1, 2, "cpu", max_query_tokens=tokens)
    scratch = AttentionScratch.allocate(tokens, 4, "cpu")
    config = SimpleNamespace(
        text={
            "compress_ratios": [0, 0, 2],
            "rms_norm_eps": 1e-20,
            "candidate_source_layer_id": 20,
        },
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
        metadata=metadata,
        mode="verify",
        window_page_size=128 + tokens,
        window_indices=torch.zeros((tokens, 128), dtype=torch.int32),
        window_lengths=torch.ones(tokens, dtype=torch.int32),
        window_slots=torch.arange(tokens, dtype=torch.int64),
        token_offsets=torch.arange(tokens, dtype=torch.int32),
        replay_start=None,
        visible=None,
        rotary_angles=lambda *a, **kw: SimpleNamespace(
            split=True, values=torch.zeros((tokens, 64), dtype=torch.float32)
        ),
        compressed=lambda ratio: SimpleNamespace(
            lengths=torch.ones(tokens, dtype=torch.int32),
            active_width=torch.tensor([1], dtype=torch.int32),
            index_lengths=torch.ones(tokens, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(ds_attention, "AttentionIndices", type(window_metadata))

    weights = {
        "qkv_a": _fake_mxfp8_linear_weight(1792, 5120),
        "q_b": _fake_mxfp8_linear_weight(8192, 1280),
        "index_q": index_q_weight,
        "index_weights": torch.zeros((32, 5120), dtype=torch.bfloat16),
        "compressor": {},
        "q_norm": torch.ones(1280, dtype=torch.bfloat16),
        "kv_norm": torch.ones(512, dtype=torch.bfloat16),
        "output": object(),
        "sink": torch.zeros(16, dtype=torch.float32),
    }
    session = SimpleNamespace(native_dense_activations=native_dense)

    prepared = PreparedAttention(
        2,
        weights,
        torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        scratch,
        metadata,
        pool,
        rotary,
        mode="verify",
        world=4,
        session=session,
        name="layer2.attn",
        workspace=_FakeArena(),
        window_metadata=window_metadata,
    )

    if expect_preencoded:
        assert prepared.norm_quant is not None
        assert proj_calls["index_query"]["encoded"] is prepared.norm_quant.encoded
        assert proj_calls["q_b"]["encoded"] is prepared.norm_quant.encoded
    else:
        assert proj_calls["index_query"]["encoded"] is None

    # Critical: preencoding index_query must NEVER disable overlap_indexer!
    assert len(concurrent_calls) == 1
    assert concurrent_calls[0]["index_query"] is prepared.index_query
    assert prepared.concurrent_query.has_indexer is True


def test_concurrent_attention_aux_preencoded_index_query_init_finalize_and_guards(
    monkeypatch,
):
    registered_pairs: list[tuple] = []
    tc_calls: list[int] = []
    dense_calls: list[tuple[int, int, int, bool]] = []

    class _FakeArena(ScratchArena):
        def __init__(self):
            self._stream = SimpleNamespace(cuda_stream=888)

        @property
        def auxiliary_stream(self):
            return self._stream

        def register_parallel(self, *plans):
            registered_pairs.append(plans)

    monkeypatch.setattr(projection_overlap, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(
        projection_overlap,
        "register_tc_gemv_rope",
        lambda plan, **kw: tc_calls.append(plan.handle) or False,
    )
    monkeypatch.setattr(
        projection_overlap,
        "register_dense_gemm_rope",
        lambda plan, **kw: dense_calls.append(
            (plan.handle, kw["head_dim"], kw["rope_dim"], kw["rope_split"])
        )
        or True,
    )

    arena = _FakeArena()
    q_plan = SimpleNamespace(handle=11, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=64))
    iq_plan = SimpleNamespace(handle=22, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=32))
    iw_plan = SimpleNamespace(handle=33, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=16))
    main_plan = SimpleNamespace(handle=44, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=16))
    sel_plan = SimpleNamespace(handle=55, memory_requirements=lambda: SimpleNamespace(scratch_nbytes=64))

    q_parts = (torch.zeros((512, 128), dtype=torch.float8_e4m3fn), torch.zeros((64,), dtype=torch.uint8), None)
    iq_parts = (torch.zeros((128, 128), dtype=torch.float8_e4m3fn), torch.zeros((32,), dtype=torch.uint8), None)

    def _make_proj(plan, parts, out_shape, *, encoded=object(), quantizer_plan=None):
        obj = SimpleNamespace(
            bias=None,
            encoded=encoded,
            quantizer_plan=quantizer_plan,
            parts=parts,
            weight=_fake_mxfp8_linear_weight(out_shape[1], 128),
            activation_scale=None,
            plan=plan,
            output=torch.zeros(out_shape, dtype=torch.bfloat16),
        )
        obj.functional = lambda *, session=None: obj
        return obj

    q_b = _make_proj(q_plan, q_parts, (32, 512))
    iq = _make_proj(iq_plan, iq_parts, (32, 128))
    iw = SimpleNamespace(
        bias=None,
        weight=torch.zeros((32, 128), dtype=torch.bfloat16),
        plan=iw_plan,
        output=torch.zeros((32, 32), dtype=torch.float32),
        functional=lambda *, session=None: iw,
    )
    selector = SimpleNamespace(
        plan=sel_plan,
        layouts={
            "q_mxfp4": ((32, 32, 64), (32 * 64, 64, 1), torch.uint8),
            "q_scales": ((32, 32, 4), (32 * 4, 4, 1), torch.uint8),
        },
        functional=lambda *, session=None: selector,
    )

    aux = projection_overlap.ConcurrentAttentionAux(
        q_b,
        parallel_plans=(main_plan,),
        session=object(),
        workspace=arena,
        index_query=iq,
        index_weight=iw,
        selectors=(selector,),
        selector_rows=128,
    )
    assert aux.q_preencoded is True
    assert aux.iq_preencoded is True
    assert aux.iq_weights == iq_parts[:2]
    assert aux.iq_gain is None and aux.iq_act_scale is None and aux.iq_scale_kind == 0
    assert (sel_plan, q_plan) in registered_pairs

    aux.functional(session=object())
    aux._finalize_functional()
    assert tc_calls == []
    assert dense_calls == [(11, 512, 64, True), (22, 128, 64, True)]

    # start() must fail closed when encoded_bases is missing for preencoded overlap.
    with pytest.raises(ValueError, match="runtime encoded bases"):
        aux.start(
            torch.zeros((32, 128), dtype=torch.bfloat16),
            torch.zeros((32, 128), dtype=torch.bfloat16),
            torch.zeros((32, 64), dtype=torch.float32),
            index_angles=torch.zeros((32, 64), dtype=torch.float32),
            encoded_bases=None,
        )

    # Guard: self-quantizing index_query must fail closed.
    iq_self_quant = _make_proj(iq_plan, iq_parts, (32, 128), encoded=object(), quantizer_plan=object())
    with pytest.raises(ValueError, match="preencoded or a16"):
        projection_overlap.ConcurrentAttentionAux(
            q_b,
            parallel_plans=(main_plan,),
            session=object(),
            workspace=arena,
            index_query=iq_self_quant,
            index_weight=iw,
            selectors=(selector,),
        )

    # Guard: preencoded index_query with non-preencoded q_b must fail closed.
    q_b_a16 = _make_proj(q_plan, q_parts, (32, 512), encoded=None, quantizer_plan=None)
    with pytest.raises(ValueError, match="requires preencoded q_b"):
        projection_overlap.ConcurrentAttentionAux(
            q_b_a16,
            parallel_plans=(main_plan,),
            session=object(),
            workspace=arena,
            index_query=iq,
            index_weight=iw,
            selectors=(selector,),
        )


@pytest.mark.parametrize(
    ("q_preencoded", "iq_preencoded"),
    [
        pytest.param(False, False, id="a16_both"),
        pytest.param(True, False, id="qb_preencoded_iq_a16"),
        pytest.param(True, True, id="both_preencoded"),
    ],
)
def test_start_attn_aux_indexed_dispatches_encoded_or_mxfp8_per_projection(
    monkeypatch, q_preencoded: bool, iq_preencoded: bool
):
    events: list[str] = []

    class _FakeEvent:
        def record(self, stream):
            events.append(f"event.record:{stream.name}")

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_stream(self, other):
            events.append(f"{self.name}.wait_stream:{other.name}")

    main_stream = _FakeStream("main")
    aux_stream = _FakeStream("aux")

    @contextmanager
    def _stream_ctx(s):
        yield

    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda handle, device=None: aux_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: main_stream)
    monkeypatch.setattr(torch.cuda, "stream", _stream_ctx)
    monkeypatch.setattr(
        projection_overlap,
        "_run_mxfp8_with_rope",
        lambda *args, **kwargs: events.append(f"mxfp8_rope:plan={args[8]}"),
    )
    monkeypatch.setattr(
        projection_overlap,
        "_run_encoded_with_rope",
        lambda *args, **kwargs: events.append(f"encoded_rope:plan={args[6]}"),
    )

    from b12x.attention import dsa_indexer as dsa
    from b12x.preparation import types as b12x_types
    from hyperflare_recipes.components import sm103_projection

    monkeypatch.setattr(
        sm103_projection,
        "bf16_out",
        lambda src, w, out, plan: events.append(f"bf16_out:plan={plan}"),
    )
    monkeypatch.setattr(b12x_types, "plan_from_handle", lambda handle: f"sel-{handle}")
    monkeypatch.setattr(
        dsa,
        "quantize_q_mxfp4",
        lambda plan, q_slice, *, q_mxfp4, q_scales: events.append(f"quantize:{plan}"),
    )

    class _Owner:
        def __init__(self, event):
            self.index_ready_event = event

    owner = _Owner(_FakeEvent())
    handle = 999_102
    projection_overlap._AUX_INDEXED_OWNERS[handle] = owner
    try:
        rows = 4
        query_low = torch.zeros((rows, 128), dtype=torch.bfloat16)
        source = torch.zeros((rows, 128), dtype=torch.bfloat16)
        layer_angles = torch.zeros((rows, 64), dtype=torch.float32)
        index_angles = torch.zeros((rows, 64), dtype=torch.float32)
        w = torch.zeros((128, 128), dtype=torch.uint8)
        s = torch.zeros((128, 4), dtype=torch.uint8)
        q_out = torch.zeros((rows, 512), dtype=torch.bfloat16)
        iq_out = torch.zeros((rows, 32 * 128), dtype=torch.bfloat16)
        iw_out = torch.zeros((rows, 32), dtype=torch.float32)
        packed_list = [torch.zeros((rows, 32, 64), dtype=torch.uint8)]
        scales_list = [torch.zeros((rows, 32, 4), dtype=torch.uint8)]
        workspace = torch.zeros(64, dtype=torch.uint8)
        q_vb = torch.zeros((rows, 128), dtype=torch.float8_e4m3fn) if q_preencoded else None
        q_mb = torch.zeros((rows, 4), dtype=torch.uint8) if q_preencoded else None
        iw_scale = float(128**-0.5 * 32**-0.5)

        projection_overlap._start_attn_aux_indexed(
            query_low, source, layer_angles, index_angles,
            w, s, None, None, 0, 101, q_vb, q_mb,
            w, s, None, None, 0, 202,
            w, 303,
            q_out, iq_out, iw_out, packed_list, scales_list,
            [404], [0], [rows], workspace,
            512, 128, 64, iw_scale, 777, handle,
            None, iq_preencoded,
        )
        expected_iq = "encoded_rope:plan=202" if iq_preencoded else "mxfp8_rope:plan=202"
        expected_q = "encoded_rope:plan=101" if q_preencoded else "mxfp8_rope:plan=101"
        assert events == [
            "aux.wait_stream:main",
            expected_iq,
            "bf16_out:plan=303",
            "quantize:sel-404",
            "event.record:aux",
            expected_q,
        ]

        # Fail-closed when iq_preencoded=True but bases are missing.
        with pytest.raises(ValueError, match="MXFP8 encoded bases"):
            projection_overlap._start_attn_aux_indexed(
                query_low, source, layer_angles, index_angles,
                w, s, None, None, 0, 101, None, None,
                w, s, None, None, 0, 202,
                w, 303,
                q_out, iq_out, iw_out, packed_list, scales_list,
                [404], [0], [rows], workspace,
                512, 128, 64, iw_scale, 777, handle,
                None, True,
            )
    finally:
        projection_overlap._AUX_INDEXED_OWNERS.pop(handle, None)
        projection_overlap._PENDING_INDEX_EVENTS.pop(handle, None)


def test_standalone_preencoded_index_query_dense_rope_and_fallback(monkeypatch):
    from b12x.gemm.blockscaled import _epilogues as b12x_epilogues

    monkeypatch.setattr(dense_epilogues, "supports_dense_rope_epilogue", lambda: True)
    monkeypatch.setattr(
        b12x_epilogues,
        "_compile_dense_gemm_from_lowering",
        lambda *a, **kw: lambda **c: None,
    )

    # 1) _finalize_standalone_rope enables dense_rope at M=128 and disables at M=256 for preencoded index_query.
    def _build_preencoded_attn(rows: int, handle: int):
        attn = object.__new__(PreparedAttention)
        attn.row_shard_attention = False
        attn.shard_rows = None
        attn.concurrent_query = None
        attn.angles = SimpleNamespace(split=True)
        attn.index_angles = SimpleNamespace(split=True)
        attn.selectors = [object()]
        attn.q_b_fused_rope = False
        attn.q_b_dense_rope = False
        attn.index_query_fused_rope = False
        attn.index_query_dense_rope = False
        plan = SimpleNamespace(
            handle=handle,
            _prepared=SimpleNamespace(
                state=SimpleNamespace(
                    core=SimpleNamespace(
                        lowering=_mock_lowering(rows, 4096, 1280),
                        device=torch.device("cpu"),
                        alpha_one=torch.ones((1,), dtype=torch.float32),
                    )
                )
            ),
        )
        qb = object.__new__(QuantizedProjection)
        qb.plan = plan
        qb.encoded = None
        qb.encoded_layout = ()
        attn.projections = {"q_b": qb}
        iq = object.__new__(QuantizedProjection)
        iq.plan = plan
        iq.encoded = None
        iq.encoded_layout = (
            ((rows, 1280), torch.float8_e4m3fn),
            ((1, rows, 40), torch.uint8),
            ((1, 1, 10, 32, 4, 4), torch.uint8),
        )
        iq.quantizer_plan = None
        attn.index_query = iq
        attn._finalize_standalone_rope()
        return attn

    assert _build_preencoded_attn(128, 710).index_query_dense_rope is True
    assert _build_preencoded_attn(128, 710).index_query_fused_rope is False
    assert _build_preencoded_attn(256, 711).index_query_dense_rope is False

    # 2) make_fx traces flare.mxfp8_encoded_projection_rope.default with ZERO quantize_dense_rows.
    rows, heads, head_dim, rope_dim, k = 32, 32, 128, 64, 128
    n = heads * head_dim
    plan_handle = 712
    a_fp8 = torch.randn((rows, k), dtype=torch.float32).to(torch.float8_e4m3fn)
    w_fp8 = torch.randn((n, k), dtype=torch.float32).to(torch.float8_e4m3fn)
    mma_a = torch.full((1, 1, 1, 32, 4, 4), 127, dtype=torch.uint8)
    mma_w = torch.full((1, n // 128, 1, 32, 4, 4), 127, dtype=torch.uint8)
    angles = torch.randn((rows, rope_dim), dtype=torch.float32)

    quantize_calls: list[int] = []
    monkeypatch.setattr(
        ds_attention.mxfp8,
        "quantize_dense_rows",
        lambda *a, **kw: quantize_calls.append(1),
    )

    def _fake_encoded_dense_rope(
        values_base, mma_base, weight_values, weight_mma_base, output, handle, ang, hd, rd, **kw
    ):
        assert handle == plan_handle and hd == 128 and rd == 64
        out = (values_base.float() @ weight_values.float().T).to(torch.bfloat16)
        out[:, :64] += ang.to(torch.bfloat16)
        output.copy_(out)
        return True

    monkeypatch.setattr(dense_epilogues, "run_encoded_dense_rope", _fake_encoded_dense_rope)

    iq_proj = SimpleNamespace(
        output_layout=((rows, n), (n, 1), torch.bfloat16),
        workspace_nbytes=0,
        parts=(w_fp8, mma_w, None),
        plan=SimpleNamespace(handle=plan_handle),
        encoded=None,
        encoded_layout=(
            (a_fp8.shape, a_fp8.dtype),
            ((1, rows, k // 32), torch.uint8),
            (mma_a.shape, mma_a.dtype),
        ),
        quantizer_plan=None,
    )
    attn = object.__new__(PreparedAttention)
    attn.index_query = iq_proj
    attn.index_query_fused_rope = False
    attn.index_query_dense_rope = True
    attn.index_angles = SimpleNamespace(apply=lambda *a, **kw: pytest.fail("should fuse RoPE"))

    traced = make_fx(
        lambda q_low, vb, rb, mb, ang: attn._project_index_q_with_rope(
            q_low, ang, rows, encoded_bases=(vb, rb, mb)
        )
    )(
        torch.zeros((rows, k), dtype=torch.bfloat16),
        a_fp8,
        torch.zeros((1, rows, k // 32), dtype=torch.uint8),
        mma_a,
        angles,
    )
    op_names = [str(node.target) for node in traced.graph.nodes if node.op == "call_function"]
    assert "flare.mxfp8_encoded_projection_rope.default" in op_names
    out_traced = traced(
        torch.zeros((rows, k), dtype=torch.bfloat16),
        a_fp8,
        torch.zeros((1, rows, k // 32), dtype=torch.uint8),
        mma_a,
        angles,
    )
    assert quantize_calls == []
    expected = (a_fp8.float() @ w_fp8.float().T).to(torch.bfloat16)
    expected[:, :64] += angles.to(torch.bfloat16)
    assert torch.equal(out_traced.view(rows, n).view(torch.int16), expected.view(torch.int16))

    # 3) M > 128 fallback (index_query_dense_rope=False) forwards encoded_bases + live_tokens cleanly.
    seen_calls: list[dict] = []

    def _fake_iq_call(q_low, *, encoded_bases=None, live_tokens=None):
        seen_calls.append(dict(encoded_bases=encoded_bases, live_tokens=live_tokens))
        return torch.zeros((rows, n), dtype=torch.bfloat16)

    rope_applied: list[bool] = []
    attn2 = object.__new__(PreparedAttention)
    attn2.index_query = _fake_iq_call
    attn2.index_query.encoded = None
    attn2.index_query.encoded_layout = iq_proj.encoded_layout
    attn2.index_query_fused_rope = False
    attn2.index_query_dense_rope = False
    attn2.index_angles = SimpleNamespace(apply=lambda iq, ang: rope_applied.append(True))
    live = torch.tensor([16], dtype=torch.int32)
    bases = (a_fp8, torch.zeros((1, rows, k // 32), dtype=torch.uint8), mma_a)
    res = attn2._project_index_q_with_rope(
        torch.zeros((rows, k), dtype=torch.bfloat16),
        angles,
        rows,
        encoded_bases=bases,
        live_tokens=live,
    )
    assert res.shape == (rows, 32, 128)
    assert seen_calls == [{"encoded_bases": bases, "live_tokens": live}]
    assert rope_applied == [True]


def test_run_prefix_and_run_shard_mla_wo_local_forward_norm_quant_encoded_bases():
    rows = 4
    expected_bases = (
        torch.zeros((rows, 1280), dtype=torch.float8_e4m3fn),
        torch.zeros((1, rows, 40), dtype=torch.uint8),
        torch.zeros((1, 1, 10, 32, 4, 4), dtype=torch.uint8),
    )
    seen_prefix_bases: list[object] = []
    seen_shard_bases: list[object] = []

    def _make_base_attn(*, row_shard: bool):
        attn = object.__new__(PreparedAttention)
        attn.row_shard_attention = row_shard
        attn.shard_tokens = rows if row_shard else 0
        attn.mode = "prefill"
        attn.ratio = 2
        attn.layer = 2
        attn.candidate_source = 20
        attn.eps = 1e-20
        attn.fused_qkv_norm_rope = False
        attn.norm_quant_fused_kv_rope = True
        attn.norm_quant = lambda proj, *, cos, sin: (
            torch.zeros((rows, 1280), dtype=torch.bfloat16),
            torch.zeros((rows, 512), dtype=torch.bfloat16),
            expected_bases,
        )
        qkv = lambda src, encoded_bases=None: torch.zeros((rows, 1792), dtype=torch.bfloat16)  # noqa: E731
        qkv.encoded_layout = None
        attn.projections = {"qkv_a": qkv}
        attn._project_q_b_with_rope = lambda ql, ang, *, encoded_bases=None: torch.zeros(
            (rows, 16, 512), dtype=torch.bfloat16
        )
        attn.window_writer = lambda *a, **kw: None
        attn.global_kv = None
        attn.selectors = [object()]
        attn.index_weight = lambda src: torch.ones((rows, 32), dtype=torch.float32)
        attn._run_selectors = lambda *a, **kw: (torch.zeros((rows, 8), dtype=torch.int32), None, None)
        return attn

    indices = SimpleNamespace(
        angles={(True, 0): torch.zeros((rows, 64), dtype=torch.float32)},
        window_slots=torch.arange(rows, dtype=torch.int64),
        compressed=lambda ratio: SimpleNamespace(
            lengths=torch.ones(rows, dtype=torch.int32),
            active_width=torch.tensor([1], dtype=torch.int32),
        ),
    )
    metadata = SimpleNamespace(
        starts=torch.zeros(1, dtype=torch.int64),
        state_rows=torch.zeros(1, dtype=torch.int64),
        token_page_table=torch.zeros((rows, 1), dtype=torch.int32),
    )

    # 1) run_prefix
    attn_prefix = _make_base_attn(row_shard=False)
    attn_prefix._project_index_q_with_rope = lambda ql, ang, r, *, encoded_bases=None: (
        seen_prefix_bases.append(encoded_bases) or torch.zeros((r, 32, 128), dtype=torch.bfloat16)
    )
    attn_prefix.run_prefix(
        torch.zeros((rows, 5120), dtype=torch.bfloat16),
        metadata,
        (None, None, None),
        indices=indices,
        window_cache=torch.zeros((1, 528), dtype=torch.uint8),
    )
    assert seen_prefix_bases == [expected_bases]

    # 2) run_shard_mla_wo_local
    attn_shard = _make_base_attn(row_shard=True)
    attn_shard._project_index_q_with_rope = lambda ql, ang, r, *, encoded_bases=None: (
        seen_shard_bases.append(encoded_bases) or torch.zeros((r, 32, 128), dtype=torch.bfloat16)
    )
    attn_shard.run_shard_mla_wo_local(
        torch.zeros((rows, 5120), dtype=torch.bfloat16),
        indices=indices,
        shard_rows=torch.arange(rows, dtype=torch.int64),
    )
    assert seen_shard_bases == [expected_bases]


@torch.library.custom_op("flare::test_iq_prequant_stub", mutates_args=("out",))
def _iq_prequant_stub(vb: torch.Tensor, mb: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_iq_prequant_stub.register_fake
def _fake_iq_prequant_stub(vb, mb, out):
    pass


def test_index_only_layer_anchors_encoded_bases_for_preencoded_index_query():
    """On index-only layers (24/28/32/36), anchoring encoded_bases[0] keeps preencoded index_query overlapped with q_b."""
    from tests.components.test_dual_stream_overlap_ordering import (
        _has_dep_path,
        _trace_storage_dag,
    )

    aux = object.__new__(projection_overlap.ConcurrentAttentionAux)
    aux.has_indexer = False
    aux.q_preencoded = True
    aux.iq_preencoded = False
    aux.q_layout = ((2, 8), (8, 1), torch.bfloat16)
    aux.workspace_nbytes = 16
    aux.q_weights = (
        torch.zeros((8, 4), dtype=torch.float8_e4m3fn),
        torch.zeros((8, 1), dtype=torch.uint8),
    )
    aux.q_gain = None
    aux.q_act_scale = None
    aux.q_scale_kind = 0
    aux.q_handle = 5
    aux.q_head_dim = 8
    aux.iq_head_dim = 4
    aux.rope_dim = 2
    aux.stream_handle = 29
    aux.handle = 3

    query_low = torch.zeros((2, 4), dtype=torch.bfloat16)
    source = torch.zeros((2, 4), dtype=torch.bfloat16)
    window_buf = torch.zeros((2, 4), dtype=torch.bfloat16)
    angles = torch.zeros((2, 2), dtype=torch.float32)
    vb = torch.zeros((2, 4), dtype=torch.float8_e4m3fn)
    rb = torch.zeros((2, 1), dtype=torch.uint8)
    mb = torch.zeros((2, 1), dtype=torch.uint8)

    def _run(anchor_encoded: bool):
        def forward():
            anchors = (window_buf, vb) if anchor_encoded else (window_buf,)
            pending = aux.start(
                query_low,
                source,
                angles,
                encoded_bases=(vb, rb, mb),
                anchors=anchors,
            )
            iq_out = torch.empty((2, 4), dtype=torch.bfloat16)
            _iq_prequant_stub(vb, mb, iq_out)
            q_out = aux.finish(pending, iq_out)
            return q_out, iq_out

        return _trace_storage_dag(forward)

    lowered_ops, names, adj = _run(True)
    assert "flare::snapshot" not in lowered_ops
    start_h = names.index("flare::start_attention_preencoded_rope")
    iq_h = names.index("flare::test_iq_prequant_stub")
    join_h = names.index("flare::join_attention_preencoded_rope")
    assert _has_dep_path(adj, start_h, iq_h)
    assert _has_dep_path(adj, iq_h, join_h)

    # Negative control: without anchoring vb, preencoded index_query is not ordered after start.
    _, names_no, adj_no = _run(False)
    assert not _has_dep_path(
        adj_no,
        names_no.index("flare::start_attention_preencoded_rope"),
        names_no.index("flare::test_iq_prequant_stub"),
    )


def test_concurrent_attention_aux_indexed_preencoded_dag_has_no_snapshots():
    """has_indexer=True with both q_preencoded and iq_preencoded traces cleanly with zero snapshots."""
    from tests.components.test_dual_stream_overlap_ordering import (
        _attn_kvnorm_stub,
        _has_dep_path,
        _trace_storage_dag,
    )

    aux = object.__new__(projection_overlap.ConcurrentAttentionAux)
    aux.has_indexer = True
    aux.q_preencoded = True
    aux.iq_preencoded = True
    aux.q_layout = ((2, 8), (8, 1), torch.bfloat16)
    aux.iq_layout = ((2, 4), (4, 1), torch.bfloat16)
    aux.iw_layout = ((2, 2), (2, 1), torch.float32)
    aux.quant_layouts = (
        (((2, 2), (2, 1), torch.uint8), ((2, 1), (1, 1), torch.uint8)),
    )
    aux.workspace_nbytes = 16
    aux.q_weights = (
        torch.zeros((8, 4), dtype=torch.float8_e4m3fn),
        torch.zeros((8, 1), dtype=torch.uint8),
    )
    aux.q_gain = aux.q_act_scale = None
    aux.q_scale_kind = 0
    aux.q_handle = 5
    aux.iq_weights = (
        torch.zeros((4, 4), dtype=torch.float8_e4m3fn),
        torch.zeros((4, 1), dtype=torch.uint8),
    )
    aux.iq_gain = aux.iq_act_scale = None
    aux.iq_scale_kind = 0
    aux.iq_handle = 6
    aux.iw_weight = torch.zeros((2, 4), dtype=torch.bfloat16)
    aux.iw_handle = 7
    aux.selector_handles = [8]
    aux.selector_starts = [0]
    aux.selector_ends = [2]
    aux.q_head_dim = 8
    aux.iq_head_dim = 4
    aux.rope_dim = 2
    aux.stream_handle = 29
    aux.handle = 3

    query_low = torch.zeros((2, 4), dtype=torch.bfloat16)
    source = torch.zeros((2, 4), dtype=torch.bfloat16)
    window_buf = torch.zeros((2, 4), dtype=torch.bfloat16)
    win_dep = torch.zeros((2, 4), dtype=torch.bfloat16)
    angles = torch.zeros((2, 2), dtype=torch.float32)
    bases = (
        torch.zeros((2, 4), dtype=torch.float8_e4m3fn),
        torch.zeros((2, 1), dtype=torch.uint8),
        torch.zeros((2, 1), dtype=torch.uint8),
    )

    def forward():
        pending = aux.start(
            query_low,
            source,
            angles,
            index_angles=angles,
            encoded_bases=bases,
            anchors=(window_buf,),
        )
        _attn_kvnorm_stub(window_buf, win_dep)
        iq_out, iw_out, _ = aux.finish_indexer(pending, win_dep)
        q_out = aux.finish(pending, iq_out)
        return q_out, iq_out, iw_out

    lowered_ops, names, adj = _trace_storage_dag(forward)
    assert "flare::snapshot" not in lowered_ops
    start_h = names.index("flare::start_attention_aux_indexed")
    kv_h = names.index("flare::test_attn_kvnorm_stub")
    join_idx_h = names.index("flare::join_attention_aux_indexer")
    join_q_h = names.index("flare::join_attention_aux_indexed")
    assert _has_dep_path(adj, start_h, kv_h)
    assert _has_dep_path(adj, kv_h, join_idx_h)
    assert _has_dep_path(adj, join_idx_h, join_q_h)


def test_prepared_attention_run_index_only_layer_passes_encoded_anchor_and_bases():
    """PreparedAttention._run on index-only layers (24/28/32/36) anchors encoded_bases[0] and forwards bases."""
    tokens = 32
    expected_bases = (
        torch.zeros((tokens, 1280), dtype=torch.float8_e4m3fn),
        torch.zeros((1, tokens, 40), dtype=torch.uint8),
        torch.zeros((1, 1, 10, 32, 4, 4), dtype=torch.uint8),
    )
    start_calls: list[dict] = []
    iq_calls: list[object] = []

    class _ConcurrentNoIndexer:
        has_indexer = False

        def start(
            self,
            query_low,
            source,
            layer_angles,
            *,
            index_angles=None,
            encoded_bases=None,
            anchors=(),
        ):
            start_calls.append(
                dict(encoded_bases=encoded_bases, anchors=anchors)
            )
            return ("pending",)

        def finish(self, pending, dependency, *, global_dependency=None):
            return torch.zeros((tokens, 4, 4), dtype=torch.bfloat16)

    attn = object.__new__(PreparedAttention)
    attn.owns_window_metadata = False
    attn.mode = "verify"
    attn.dfly_indexed = False
    attn.use_compressed_rope = True
    attn.window_page_size = 128 + tokens
    attn.window = torch.zeros((2, attn.window_page_size * 528), dtype=torch.uint8)
    qkv = lambda src, encoded_bases=None: torch.zeros((tokens, 1792), dtype=torch.bfloat16)  # noqa: E731
    qkv.encoded_layout = None
    attn.projections = {"qkv_a": qkv}
    attn.fused_qkv_norm_rope = False
    attn.norm_quant_fused_kv_rope = True
    window_values = torch.zeros((tokens, 512), dtype=torch.bfloat16)
    attn.norm_quant = lambda proj, *, cos, sin: (
        torch.zeros((tokens, 1280), dtype=torch.bfloat16),
        window_values,
        expected_bases,
    )
    attn.concurrent_query = _ConcurrentNoIndexer()
    attn.window_writer = lambda *a, **kw: None
    attn.ratio = 2
    attn.layer = 24
    attn.candidate_source = 20
    attn.global_kv = None
    attn.selectors = [object()]
    attn.index_query = SimpleNamespace(encoded=None, encoded_layout=((), (), ()))
    attn._project_index_q_with_rope = lambda ql, ang, rows, *, encoded_bases=None: (
        iq_calls.append(encoded_bases) or torch.zeros((rows, 32, 128), dtype=torch.bfloat16)
    )
    attn.index_weight = lambda src: torch.ones((tokens, 32), dtype=torch.float32)
    attn._run_selectors = lambda *a, **kw: (
        torch.zeros((tokens, 8), dtype=torch.int32),
        torch.zeros((tokens, 8), dtype=torch.int32),
        torch.ones(tokens, dtype=torch.int32),
    )
    attn.query_shape = (tokens, 4, 4)
    attn.token_offsets = torch.arange(tokens, dtype=torch.int32)
    attn.attention = lambda q, wi, wl, **kw: q
    attn.output_projection = lambda att, **kw: att

    metadata = SimpleNamespace(
        starts=torch.zeros(1, dtype=torch.int64),
        state_rows=torch.zeros(1, dtype=torch.int64),
        token_page_table=torch.zeros((tokens, 2), dtype=torch.int32),
    )
    geometry = SimpleNamespace(
        lengths=torch.full((tokens,), 128, dtype=torch.int32),
        active_width=torch.tensor([128], dtype=torch.int32),
        index_lengths=torch.full((tokens,), 64, dtype=torch.int32),
    )
    indices = SimpleNamespace(
        angles={(True, 0): torch.zeros((tokens, 64), dtype=torch.float32)},
        window_slots=torch.arange(tokens, dtype=torch.int64),
        window_indices=torch.zeros((tokens, 4), dtype=torch.int32),
        window_lengths=torch.ones(tokens, dtype=torch.int32),
        compressed=lambda ratio: geometry,
    )

    attn._run(
        torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        metadata,
        (
            None,
            torch.zeros((tokens, 8), dtype=torch.int32),
            torch.ones(tokens, dtype=torch.int32),
        ),
        indices=indices,
    )
    assert len(start_calls) == 1
    assert start_calls[0]["encoded_bases"] is expected_bases
    assert start_calls[0]["anchors"] == (window_values, expected_bases[0])
    assert iq_calls == [expected_bases]

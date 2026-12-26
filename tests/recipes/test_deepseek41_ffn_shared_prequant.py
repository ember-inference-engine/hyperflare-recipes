# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and wiring tests for DeepSeek-V4.1 split-mHC FFN MXFP8 shared-expert reuse."""

from types import SimpleNamespace
import weakref

import pytest
import torch

from hyperflare_recipes.components import expert_overlap, mhc_overlap
from hyperflare_recipes.recipes.deepseek41 import decoder


def _make_fake_mxfp8_shared(monkeypatch, *, in_features=5120, out_features=3072, padded_in=5120):
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components import sm103_projection

    monkeypatch.setattr(sm103_projection, "is_sm103", lambda dev: False)
    monkeypatch.setattr(mxfp8, "MXFP8Rows", type("FakeMXFP8Rows", (), {}))
    monkeypatch.setattr(
        mxfp8,
        "dense_rows_storage_shapes",
        lambda m, k: ((m, k), (1, m, k // 32), (1, (m + 127) // 128, k // 128, 32, 4, 4)),
    )
    monkeypatch.setattr(mxfp8, "dense_rows_from_bases", lambda v, sr, sm: ("encoded", v, sr, sm))
    monkeypatch.setattr(decoder, "declaration_tensor", lambda ex, name, shape, dtype, dev: (name, shape, dtype))

    gate_up = MXFP8LinearWeight(
        weight=mxfp8.MXFP8Rows(),
        in_features=in_features,
        padded_in_features=padded_in,
        out_features=out_features,
    )
    return SimpleNamespace(experts=SimpleNamespace(shared=SimpleNamespace(gate_up=gate_up)))


def test_split_mhc_shared_encoded_admission_boundaries(monkeypatch):
    """_split_mhc_shared_encoded honors A16 TC-GEMV thresholds, device/dtype guards, and role names."""

    class _FakeCudaTensor:
        def __init__(self, shape, device_type="cuda"):
            self.shape = shape
            self.device = SimpleNamespace(type=device_type, index=0)

    # Wide DP4-EP4 shared expert: out_features=3072 (> 2560).
    wide_weights = _make_fake_mxfp8_shared(monkeypatch, out_features=3072)
    src = _FakeCudaTensor((32, 5120))
    auto_sess = SimpleNamespace(native_dense_activations=False)
    native_sess = SimpleNamespace(native_dense_activations=True)

    assert decoder._split_mhc_shared_encoded(wide_weights, src, 28, auto_sess, None) is None
    enc_29 = decoder._split_mhc_shared_encoded(wide_weights, src, 29, auto_sess, None)
    assert enc_29 is not None and enc_29[0] == "encoded"
    assert enc_29[1] == ("split_mhc.ffn_vals", (29, 5120), torch.float8_e4m3fn)
    assert enc_29[2] == ("split_mhc.ffn_srows", (1, 29, 160), torch.uint8)
    assert enc_29[3] == ("split_mhc.ffn_smma", (1, 1, 40, 32, 4, 4), torch.uint8)
    assert decoder._split_mhc_shared_encoded(wide_weights, src, 16, native_sess, None)[0] == "encoded"

    # Mid-width (out_features=2048 <= 2560): A16 up to 32 tokens, quantized at 33+.
    mid_weights = _make_fake_mxfp8_shared(monkeypatch, out_features=2048)
    assert decoder._split_mhc_shared_encoded(mid_weights, src, 32, auto_sess, None) is None
    assert decoder._split_mhc_shared_encoded(mid_weights, src, 33, auto_sess, None)[0] == "encoded"

    # Narrow TP4 shared expert: out_features=768 (<= 1024): A16 up to 48 tokens, quantized at 49+.
    narrow_weights = _make_fake_mxfp8_shared(monkeypatch, out_features=768)
    assert decoder._split_mhc_shared_encoded(narrow_weights, src, 32, auto_sess, None) is None
    assert decoder._split_mhc_shared_encoded(narrow_weights, src, 48, auto_sess, None) is None
    assert decoder._split_mhc_shared_encoded(narrow_weights, src, 49, auto_sess, None)[0] == "encoded"
    assert decoder._split_mhc_shared_encoded(narrow_weights, src, 32, native_sess, None)[0] == "encoded"

    # Non-CUDA, non-128 hidden, mismatched padded_in, and missing shared must return None.
    assert decoder._split_mhc_shared_encoded(wide_weights, _FakeCudaTensor((64, 5120), "cpu"), 64, auto_sess, None) is None
    assert decoder._split_mhc_shared_encoded(wide_weights, _FakeCudaTensor((64, 5184), "cuda"), 64, auto_sess, None) is None
    bad_pad = _make_fake_mxfp8_shared(monkeypatch, padded_in=5248)
    assert decoder._split_mhc_shared_encoded(bad_pad, src, 64, auto_sess, None) is None
    assert decoder._split_mhc_shared_encoded(SimpleNamespace(experts=None), src, 64, auto_sess, None) is None


def test_slice_encoded_bases_matches_strip_pack_bit_for_bit():
    """128-row-aligned slices of MXFP8 bases are zero-copy contiguous and bit-identical to per-strip packing."""
    tokens, strip, hidden = 256, 128, 512
    vals = torch.randint(0, 255, (tokens, hidden), dtype=torch.uint8).view(torch.float8_e4m3fn)
    scales = torch.randint(100, 140, (tokens, hidden // 32), dtype=torch.uint8)
    srows = scales.view(1, tokens, hidden // 32)
    smma = mhc_overlap.pack_mxfp8_scale_mma(scales, hidden)

    for idx in range(2):
        start, end = idx * strip, (idx + 1) * strip
        sv, sr, sm = decoder._slice_encoded_bases((vals, srows, smma), start, end)
        assert sv.is_contiguous() and sr.is_contiguous() and sm.is_contiguous()
        assert sv.shape == (strip, hidden)
        assert sr.shape == (1, strip, hidden // 32)
        assert sm.shape == (1, strip // 128, hidden // 128, 32, 4, 4)
        assert torch.equal(sv.view(torch.uint8), vals[start:end].view(torch.uint8))
        assert torch.equal(sr, srows[:, start:end])
        assert torch.equal(sm, mhc_overlap.pack_mxfp8_scale_mma(scales[start:end], hidden))

    assert decoder._slice_encoded_bases(None, 0, 128) is None
    with pytest.raises(ValueError, match="128-row aligned"):
        decoder._slice_encoded_bases((vals, srows, smma), 0, 64)


def test_shared_strip_encoded_bases_pads_partial_tail_bit_exact():
    """Partial 128-aligned tail strips reuse real MXFP8 bases and pad neutral zero rows."""
    tokens, strip, tail, hidden = 320, 256, 64, 512
    vals = torch.randint(0, 255, (tokens, hidden), dtype=torch.uint8).view(torch.float8_e4m3fn)
    scales = torch.randint(100, 140, (tokens, hidden // 32), dtype=torch.uint8)
    srows = scales.view(1, tokens, hidden // 32)
    smma = mhc_overlap.pack_mxfp8_scale_mma(scales, hidden)
    # Pin the producer packing contract: the partial source M-tile (rows 256..319
    # real, 320..383 padded) must carry neutral 127 scales on padded rows, matching
    # explicit 127-row padding before swizzle.
    padded_scales = torch.full((384, hidden // 32), 127, dtype=torch.uint8)
    padded_scales[:tokens] = scales
    assert torch.equal(smma, mhc_overlap.pack_mxfp8_scale_mma(padded_scales, hidden))
    bases = (vals, srows, smma)

    full = decoder._slice_dp_ep_shared_encoded_bases(bases, 0, strip, strip)
    ref_full = decoder._slice_encoded_bases(bases, 0, strip)
    for got, ref in zip(full, ref_full, strict=True):
        assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))

    padded = decoder._slice_dp_ep_shared_encoded_bases(bases, strip, tail, strip)
    pv, psr, psm = padded
    assert pv.shape == (strip, hidden) and pv.is_contiguous()
    assert psr.shape == (1, tail, hidden // 32) and psr.is_contiguous()
    assert psr.untyped_storage().data_ptr() == srows.untyped_storage().data_ptr()
    assert psm.shape == (1, strip // 128, hidden // 128, 32, 4, 4) and psm.is_contiguous()
    assert torch.equal(pv[:tail].view(torch.uint8), vals[strip:strip + tail].view(torch.uint8))
    assert torch.equal(pv[tail:].view(torch.uint8), torch.zeros_like(pv[tail:]).view(torch.uint8))
    assert torch.equal(psr, srows[:, strip:strip + tail])
    assert torch.equal(psm[:, :1], smma[:, strip // 128:strip // 128 + 1])
    assert torch.all(psm[:, 1:] == 127)

    # When the real tail already spans all required 128-row tiles, no MMA-scale
    # padding is needed and the padded base stays a zero-copy view.
    tokens_2, tail_2 = 456, 200
    vals_2 = torch.randint(0, 255, (tokens_2, hidden), dtype=torch.uint8).view(torch.float8_e4m3fn)
    scales_2 = torch.randint(100, 140, (tokens_2, hidden // 32), dtype=torch.uint8)
    srows_2 = scales_2.view(1, tokens_2, hidden // 32)
    smma_2 = mhc_overlap.pack_mxfp8_scale_mma(scales_2, hidden)
    padded_scales_2 = torch.full((512, hidden // 32), 127, dtype=torch.uint8)
    padded_scales_2[:tokens_2] = scales_2
    assert torch.equal(smma_2, mhc_overlap.pack_mxfp8_scale_mma(padded_scales_2, hidden))
    pv_2, psr_2, psm_2 = decoder._slice_dp_ep_shared_encoded_bases(
        (vals_2, srows_2, smma_2), strip, tail_2, strip
    )
    assert pv_2.shape == (strip, hidden) and pv_2.is_contiguous()
    assert psr_2.shape == (1, tail_2, hidden // 32)
    assert psm_2.shape == (1, 2, hidden // 128, 32, 4, 4) and psm_2.is_contiguous()
    assert psm_2.untyped_storage().data_ptr() == smma_2.untyped_storage().data_ptr()
    assert torch.equal(pv_2[:tail_2].view(torch.uint8), vals_2[strip:].view(torch.uint8))
    assert torch.all(pv_2[tail_2:].view(torch.uint8) == 0)
    assert torch.equal(psr_2, srows_2[:, strip:strip + tail_2])
    assert torch.equal(psm_2, smma_2[:, 2:4])

    with pytest.raises(ValueError, match="multiple of 128"):
        decoder._slice_dp_ep_shared_encoded_bases(bases, strip, tail, strip - 64)
    with pytest.raises(ValueError, match="must be 128-row aligned"):
        decoder._slice_dp_ep_shared_encoded_bases(bases, strip - 32, tail, strip)
    with pytest.raises(ValueError, match="do not cover tail slice"):
        decoder._slice_dp_ep_shared_encoded_bases(bases, strip, 100, strip)


def _build_prepared_layer_for_split_mhc(
    monkeypatch,
    *,
    rows: int,
    dp_ep: bool,
    shared_encoded_marker,
    use_fused_mhc: bool = False,
    ep_max_local_tokens: int | None = None,
    ep_tbo_alt: bool = False,
    mode: str = "verify",
):
    import inspect
    import b12x.norm.mhc as b12x_mhc

    hidden = 5120
    monkeypatch.setattr(
        b12x_mhc,
        "supports_split_lagged",
        lambda device, max_tokens, h, dtype: 1 <= int(max_tokens) <= 4096,
    )
    monkeypatch.setattr(decoder, "_split_mhc_qkv_encoded", lambda *a, **kw: None)
    monkeypatch.setattr(decoder, "_split_mhc_shared_encoded", lambda *a, **kw: shared_encoded_marker)

    captured = {
        "split_mhc": [],
        "fused_mhc": [],
        "mlp": [],
        "concurrent": [],
    }
    real_fused_sig = inspect.signature(decoder.PreparedFusedMhcAllReducePostYNorm.__init__)

    class _Comp:
        plan = object()
        accepts_live_tokens = True
        supports_residual = False
        fused_addend = False
        ep_values = torch.empty((rows, hidden), dtype=torch.bfloat16, device="meta")
        ep_scales = None
        ep_topk_ids = torch.empty((rows, 6), dtype=torch.int32, device="meta")
        ep_topk_weights = torch.empty((rows, 6), dtype=torch.float32, device="meta")
        uses_prequantized_scales = False
        world_size = 4
        max_local_tokens = ep_max_local_tokens or rows
        max_ep_tokens = (ep_max_local_tokens or rows) * 4

        def __init__(self, runtime=None, **kw):
            self.runtime = runtime
            self.kwargs = kw

        def functional(self, **kwargs):
            return self

        def live_count_tensor(self, n):
            return torch.tensor([n], dtype=torch.int32, device="meta")

    def fake_split(*args, **kwargs):
        captured["split_mhc"].append(kwargs)
        return _Comp(**kwargs)

    def fake_fused(*args, **kwargs):
        real_fused_sig.bind(object(), *args, **kwargs)
        captured["fused_mhc"].append(kwargs)
        return _Comp(**kwargs)

    def fake_mlp(*args, **kwargs):
        captured["mlp"].append(kwargs)
        return _Comp(**kwargs)

    def fake_concurrent(*args, **kwargs):
        captured["concurrent"].append((args, kwargs))
        return _Comp(**kwargs)

    class _FakeArena(decoder.ScratchArena):
        def __init__(self):
            self.overlap = True

    for name in (
        "PreparedMHC",
        "PreparedAttention",
        "UnquantizedProjection",
        "PreparedRouter",
        "PreparedRoutedExperts",
        "PreparedMHCPost",
        "PreparedAllReduce",
        "PreparedEpAllToAll",
    ):
        monkeypatch.setattr(decoder, name, lambda *a, **kw: _Comp(**kw))
    monkeypatch.setattr(decoder, "PreparedMLP", fake_mlp)
    monkeypatch.setattr(decoder, "ConcurrentSharedExpert", fake_concurrent)
    monkeypatch.setattr(decoder, "SplitLaggedMHC", fake_split)
    monkeypatch.setattr(
        decoder,
        "PreparedFusedMhcAllReducePostYNorm",
        type(
            "_FakeFusedMhc",
            (),
            {
                "fits": staticmethod(lambda runtime, tokens, h, dtype, device=None: use_fused_mhc),
                "__new__": staticmethod(lambda cls, *a, **kw: fake_fused(*a, **kw)),
            },
        ),
    )
    monkeypatch.setattr(decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(decoder.collectives, "_roce", lambda _r: False)

    text = dict(
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        swiglu_limit=10.0,
    )
    residual_weights = {
        "hc_attn_fn": torch.empty((24, 4 * hidden), dtype=torch.float32, device="meta"),
        "hc_attn_scale": torch.empty((3,), dtype=torch.float32, device="meta"),
        "hc_attn_base": torch.empty((24,), dtype=torch.float32, device="meta"),
        "attn_norm.weight": torch.empty((hidden,), dtype=torch.bfloat16, device="meta"),
        "hc_ffn_fn": torch.empty((24, 4 * hidden), dtype=torch.float32, device="meta"),
        "hc_ffn_scale": torch.empty((3,), dtype=torch.float32, device="meta"),
        "hc_ffn_base": torch.empty((24,), dtype=torch.float32, device="meta"),
        "ffn_norm.weight": torch.empty((hidden,), dtype=torch.bfloat16, device="meta"),
    }
    weights = SimpleNamespace(
        engram=None,
        attention=None,
        residual=residual_weights,
        experts=SimpleNamespace(
            vision_correction=None,
            router=None,
            correction=None,
            experts=SimpleNamespace(num_experts=96),
            shared=object(),
        ),
    )
    scratch = decoder.Scratch.allocate(rows, 1, 4, "meta")
    ep_rt = (
        SimpleNamespace(
            world_size=4,
            local_experts=96,
            layout=SimpleNamespace(max_local_tokens=ep_max_local_tokens or rows),
        )
        if dp_ep
        else None
    )
    ep_rt_alt = (
        SimpleNamespace(
            world_size=4,
            local_experts=96,
            layout=SimpleNamespace(max_local_tokens=ep_max_local_tokens or rows),
        )
        if (dp_ep and ep_tbo_alt)
        else None
    )
    layer = decoder.PreparedLayer(
        3,
        weights,
        None,
        scratch,
        SimpleNamespace(
            token_ids=torch.empty(rows, device="meta"),
            live_counts=torch.empty(2, dtype=torch.int32, device="meta"),
        ),
        SimpleNamespace(config=SimpleNamespace(text=text)),
        None,
        shard=SimpleNamespace(world_size=4, rank=0),
        mode=mode,
        runtime=None if dp_ep else SimpleNamespace(world_size=4, rank=0),
        coordinator=None,
        session=object(),
        name="layer3",
        workspace=_FakeArena(),
        carry=True,
        defer_post=True,
        dp_ep=dp_ep,
        ep_runtime=ep_rt,
        ep_runtime_alt=ep_rt_alt,
    )
    return layer, captured


def test_prepared_layer_wires_ffn_shared_prequant_for_wide_dp_ep_and_narrow_tp4(monkeypatch):
    """PreparedLayer wires emit_mxfp8/emit_mxfp8_mma and encoded= into shared MLP across DP-EP and Narrow TP4."""
    marker = object()

    # 1. Wide DP4-EP4 single-strip: ffn_hc emits inline MXFP8+MMA, shared receives encoded=marker.
    layer_dp, cap_dp = _build_prepared_layer_for_split_mhc(
        monkeypatch, rows=64, dp_ep=True, shared_encoded_marker=marker
    )
    assert layer_dp.split_mhc is True
    assert layer_dp.shared_uses_prequant is True
    assert len(cap_dp["split_mhc"]) == 2
    assert cap_dp["split_mhc"][1]["emit_mxfp8"] is True
    assert cap_dp["split_mhc"][1]["emit_mxfp8_mma"] is True
    assert cap_dp["mlp"][0]["encoded"] is marker

    # 2. Wide DP4-EP4 2-strip evenly aligned (256 = 2x128): enables shared prequant.
    layer_2s, cap_2s = _build_prepared_layer_for_split_mhc(
        monkeypatch, rows=256, dp_ep=True, shared_encoded_marker=marker, ep_max_local_tokens=128
    )
    assert layer_2s.ep_num_strips == 2
    assert layer_2s.shared_uses_prequant is True
    assert cap_2s["split_mhc"][1]["emit_mxfp8_mma"] is True
    assert cap_2s["mlp"][0]["encoded"] is marker

    # 3. Wide DP4-EP4 2-strip with padded tail (320, strip=256): enables shared prequant with padded tail slices.
    layer_tail, cap_tail = _build_prepared_layer_for_split_mhc(
        monkeypatch, rows=320, dp_ep=True, shared_encoded_marker=marker, ep_max_local_tokens=256
    )
    assert layer_tail.ep_num_strips == 2
    assert layer_tail.shared_uses_prequant is True
    assert cap_tail["split_mhc"][1]["emit_mxfp8_mma"] is True
    assert cap_tail["mlp"][0]["encoded"] is marker

    # 4. Narrow TP4 with fused mHC AR (use_fused_mhc=True): passes emit_mxfp8=True (no emit_mxfp8_mma) to fused mHC.
    layer_fused, cap_fused = _build_prepared_layer_for_split_mhc(
        monkeypatch, rows=64, dp_ep=False, shared_encoded_marker=marker, use_fused_mhc=True
    )
    assert layer_fused.shared_uses_prequant is True
    assert cap_fused["fused_mhc"][1]["emit_mxfp8"] is True
    assert "emit_mxfp8_mma" not in cap_fused["fused_mhc"][1]
    assert cap_fused["mlp"][0]["encoded"] is marker
    assert len(cap_fused["concurrent"]) == 1

    # 5. Narrow TP4 with SplitLaggedMHC (use_fused_mhc=False) and rows=192 (> 128, no concurrent_shared).
    layer_tp, cap_tp = _build_prepared_layer_for_split_mhc(
        monkeypatch, rows=192, dp_ep=False, shared_encoded_marker=marker, use_fused_mhc=False
    )
    assert layer_tp.shared_uses_prequant is True
    assert layer_tp.concurrent_shared is None
    assert cap_tp["split_mhc"][1]["emit_mxfp8"] is True
    assert cap_tp["split_mhc"][1]["emit_mxfp8_mma"] is True
    assert cap_tp["mlp"][0]["encoded"] is marker


@pytest.mark.parametrize("native_mma", [True, False])
def test_dp_ep_split_mhc_runtime_forwards_prequant_bases_single_and_tbo(native_mma):
    """Wide DP-EP __call__ forwards prequant bases into single-strip and dual-channel TBO shared calls."""
    tokens, hidden = 256, 256
    norm_out = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    res_out = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    post_out = torch.ones((tokens, 4), dtype=torch.float32)
    comb_out = torch.ones((tokens, 4, 4), dtype=torch.float32)
    pre_mix_out = torch.ones((tokens, 4), dtype=torch.float32)
    v_raw = torch.randint(0, 255, (tokens, hidden), dtype=torch.uint8)
    s_raw = torch.randint(110, 135, (tokens, hidden // 32), dtype=torch.uint8)
    smma_raw = mhc_overlap.pack_mxfp8_scale_mma(s_raw, hidden)

    attention_refs = {}

    def track(name, tensor):
        attention_refs[name] = weakref.ref(tensor)
        return tensor

    class _FakeFfnHc:
        native_mxfp8_mma = native_mma

        def post_y_norm(self, *args, pre_mix, return_mma=False):
            assert return_mma is native_mma
            if return_mma:
                return res_out, norm_out, v_raw, s_raw, smma_raw
            return res_out, norm_out, v_raw, s_raw

        def start_sinkhorn(self, res, *ys):
            assert not [name for name, ref in attention_refs.items() if ref() is not None]
            return SimpleNamespace(pre_out=pre_mix_out)

        def finish_sinkhorn(self, pending, out):
            return post_out, comb_out, pre_mix_out

    class _FakeAttnHc:
        native_mxfp8_mma = native_mma

        def post_y_norm(self, *args, pre_mix, return_mma=False):
            outputs = (track("residual", res_out.clone()), norm_out,
                       track("values", v_raw.clone()), track("scales", s_raw.clone()))
            return (*outputs, track("mma", smma_raw.clone())) if return_mma else outputs

        def start_sinkhorn(self, res, *ys):
            return SimpleNamespace(pre_out=pre_mix_out, residual_out=res,
                                   partials=track("partials", torch.empty_like(norm_out, dtype=torch.float32)))

        def finish_sinkhorn(self, pending, out):
            assert pending.partials is attention_refs["partials"]()
            return post_out, comb_out, pre_mix_out

    def attention(y, meta, sel, *, qkv_encoded_bases, **kw):
        for name, tensor in zip(("qkv", "rows", "packed"), qkv_encoded_bases, strict=True):
            track(name, tensor)
        return track("attended", y.clone()), None, sel

    class _FakeEp:
        supports_async_combine = True
        ep_valid_tokens = None

        def __init__(self):
            self._token = torch.zeros(1, dtype=torch.int32)

        def start_dispatch(self, x, ids, w, **kw):
            return (x, ids, w)

        def finish_dispatch(self, pending, **kw):
            x, ids, w = pending
            return x, None, ids, w

        def start_combine(self, ep_out, *, addend, **kw):
            return ep_out + addend

        def finish_combine(self, pending, **kw):
            return pending

        def combine(self, ep_out, *, addend, **kw):
            return ep_out + addend

    # Single-strip DP-EP path.
    seen_single = []
    layer = object.__new__(decoder.PreparedLayer)
    layer.dp_ep = True
    layer.dp_ep_cp = False
    layer.dp_ep_prefill_tbo = False
    layer.ep_num_strips = 1
    layer.ep_strip_tokens = tokens
    layer.split_mhc = True
    layer.shared_uses_prequant = True
    layer.has_valid_tokens = False
    layer.has_image_mask = False
    layer.engram = None
    layer.engram_overlap_deferred = False
    layer.pipelined_ffn = False
    layer.pipelined_attn = None
    layer.pipelined_attn_hc = False
    layer.row_shard_dma = False
    layer.row_shard_roce = False
    layer.boundary = None
    layer.attention_hc = _FakeAttnHc()
    layer.ffn_hc = _FakeFfnHc()
    layer.attention = attention
    layer.router_projection = lambda y: torch.zeros((y.shape[0], 8))
    layer.router = lambda logits, **kw: SimpleNamespace(
        ids=torch.zeros((logits.shape[0], 2), dtype=torch.int32),
        weights=torch.ones((logits.shape[0], 2), dtype=torch.float32),
    )
    layer.ep_a2a = _FakeEp()
    layer.ep_a2a_alt = None
    layer.experts = lambda x, ids, w, **kw: torch.zeros_like(x)
    layer.post = None

    def _rec_shared_single(x, **kw):
        seen_single.append(kw.get("encoded_bases"))
        return torch.zeros_like(x)

    _rec_shared_single.accepts_live_tokens = False
    layer.shared = _rec_shared_single
    meta = SimpleNamespace(live_counts=torch.tensor([tokens], dtype=torch.int32))
    layer((res_out,), pre_mix_out, meta, None, None)
    assert len(seen_single) == 1
    b0 = seen_single[0]
    assert b0 is not None and len(b0) == 3
    assert torch.equal(b0[0].view(torch.uint8), v_raw)
    assert torch.equal(b0[1], s_raw.view(1, tokens, hidden // 32))
    assert torch.equal(b0[2], smma_raw)

    # Dual-channel TBO 2-strip path (256 = 2 x 128).
    seen_tbo = []
    layer.dp_ep_prefill_tbo = True
    layer.ep_num_strips = 2
    layer.ep_strip_tokens = 128
    layer.ep_a2a_alt = _FakeEp()

    def _rec_shared_tbo(x, **kw):
        seen_tbo.append((x.shape[0], kw.get("encoded_bases")))
        return torch.zeros_like(x)

    _rec_shared_tbo.accepts_live_tokens = False
    layer.shared = _rec_shared_tbo
    layer((res_out,), pre_mix_out, meta, None, None)
    assert len(seen_tbo) == 2
    for strip_idx, (n_rows, bases) in enumerate(seen_tbo):
        assert n_rows == 128
        start, end = strip_idx * 128, (strip_idx + 1) * 128
        assert torch.equal(bases[0].view(torch.uint8), v_raw[start:end])
        assert torch.equal(bases[1], s_raw[start:end].view(1, 128, hidden // 32))
        assert torch.equal(bases[2], smma_raw[:, strip_idx : strip_idx + 1])


def test_dp_ep_ffn_padded_tail_forwards_padded_shared_encoded_bases():
    """Multi-strip DP-EP FFN forwards full slices and a 128-row-aligned padded tail base."""
    tokens, strip, tail, hidden = 320, 256, 64, 512
    norm = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    vals = torch.randint(0, 255, (tokens, hidden), dtype=torch.uint8).view(torch.float8_e4m3fn)
    scales = torch.randint(100, 140, (tokens, hidden // 32), dtype=torch.uint8)
    srows = scales.view(1, tokens, hidden // 32)
    smma = mhc_overlap.pack_mxfp8_scale_mma(scales, hidden)
    ids = torch.zeros((tokens, 4), dtype=torch.int32)
    weights = torch.ones((tokens, 4), dtype=torch.float32)
    seen = []

    class _FakeEp:
        ep_valid_tokens = None

        def start_dispatch(self, source, route_ids, route_weights, **kw):
            return (source, route_ids, route_weights)

        def finish_dispatch(self, pending, **kw):
            source, route_ids, route_weights = pending
            return source, None, route_ids, route_weights

        def combine(self, ep_out, *, addend=None, live_local=None):
            return addend

    layer = object.__new__(decoder.PreparedLayer)
    layer.ep_num_strips = 2
    layer.ep_strip_tokens = strip
    layer.ep_tail_live = torch.tensor([tail], dtype=torch.int32)
    layer.ep_a2a = _FakeEp()
    layer.experts = lambda v, i, w, **kw: torch.zeros((v.shape[0], hidden), dtype=torch.bfloat16)

    def _record_shared(x, **kw):
        seen.append((x.shape[0], kw.get("encoded_bases")))
        return torch.zeros((x.shape[0], hidden), dtype=torch.bfloat16)

    _record_shared.accepts_live_tokens = False
    layer.shared = _record_shared
    out = layer._run_dp_ep_ffn(norm, ids, weights, shared_encoded_bases=(vals, srows, smma))
    assert out.shape == (tokens, hidden)
    assert [rows for rows, _ in seen] == [strip, strip]
    assert torch.equal(seen[0][1][0].view(torch.uint8), vals[:strip].view(torch.uint8))
    tail_vals, tail_srows, tail_smma = seen[1][1]
    assert torch.equal(tail_vals[:tail].view(torch.uint8), vals[strip:].view(torch.uint8))
    assert torch.all(tail_vals[tail:].view(torch.uint8) == 0)
    assert tail_srows.shape == (1, tail, hidden // 32)
    assert torch.equal(tail_srows, srows[:, strip:])
    assert tail_srows.untyped_storage().data_ptr() == srows.untyped_storage().data_ptr()
    assert torch.equal(tail_smma[:, :1], smma[:, strip // 128:strip // 128 + 1])
    assert torch.all(tail_smma[:, 1:] == 127)


def test_dp_ep_tbo_padded_tail_forwards_padded_shared_encoded_bases():
    """Single- and dual-channel TBO tail strips also receive padded shared encoded bases."""
    tokens, strip, tail, hidden = 320, 256, 64, 512
    norm = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    vals = torch.randint(0, 255, (tokens, hidden), dtype=torch.uint8).view(torch.float8_e4m3fn)
    scales = torch.randint(100, 140, (tokens, hidden // 32), dtype=torch.uint8)
    srows = scales.view(1, tokens, hidden // 32)
    smma = mhc_overlap.pack_mxfp8_scale_mma(scales, hidden)

    class _FakeEp:
        supports_async_combine = True
        ep_valid_tokens = None

        def __init__(self):
            self._token = torch.zeros(1, dtype=torch.int32)

        def start_dispatch(self, source, route_ids, route_weights, **kw):
            return (source, route_ids, route_weights)

        def finish_dispatch(self, pending, **kw):
            source, route_ids, route_weights = pending
            return source, None, route_ids, route_weights

        def start_combine(self, ep_out, *, addend=None, **kw):
            return addend

        def finish_combine(self, pending, **kw):
            return pending

    for dual in (False, True):
        seen = []
        layer = object.__new__(decoder.PreparedLayer)
        layer.ep_num_strips = 2
        layer.ep_strip_tokens = strip
        layer.ep_tail_live = torch.tensor([tail], dtype=torch.int32)
        layer.ep_a2a = _FakeEp()
        layer.ep_a2a_alt = _FakeEp() if dual else None
        layer.router_projection = lambda x: torch.zeros((x.shape[0], 8), dtype=torch.float32)
        layer.router = lambda logits, **kw: SimpleNamespace(
            ids=torch.zeros((logits.shape[0], 2), dtype=torch.int32),
            weights=torch.ones((logits.shape[0], 2), dtype=torch.float32),
        )
        layer.experts = lambda v, i, w, **kw: torch.zeros(
            (v.shape[0], hidden), dtype=torch.bfloat16
        )

        def _record_shared(x, **kw):
            seen.append((x.shape[0], kw.get("encoded_bases")))
            return torch.zeros((x.shape[0], hidden), dtype=torch.bfloat16)

        _record_shared.accepts_live_tokens = False
        layer.shared = _record_shared
        out = layer._run_dp_ep_ffn_tbo(norm, shared_encoded_bases=(vals, srows, smma))
        assert out.shape == (tokens, hidden)
        assert [rows for rows, _ in seen] == [strip, strip]
        assert torch.equal(seen[0][1][0].view(torch.uint8), vals[:strip].view(torch.uint8))
        tv, tsr, tsm = seen[1][1]
        assert tv.shape == (strip, hidden)
        assert torch.equal(tv[:tail].view(torch.uint8), vals[strip:].view(torch.uint8))
        assert torch.all(tv[tail:].view(torch.uint8) == 0)
        assert tsr.shape == (1, tail, hidden // 32)
        assert torch.equal(tsr, srows[:, strip:])
        assert tsr.untyped_storage().data_ptr() == srows.untyped_storage().data_ptr()
        assert torch.equal(tsm[:, :1], smma[:, strip // 128:strip // 128 + 1])
        assert torch.all(tsm[:, 1:] == 127)


@pytest.mark.parametrize("shared_uses_prequant", [True, False])
def test_narrow_tp4_split_mhc_gates_shared_encoded_bases_cleanly(shared_uses_prequant):
    """Narrow TP4 forwards encoded_bases into concurrent_shared iff shared_uses_prequant is True."""
    tokens, hidden = 64, 256
    norm_out = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    res_out = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    post_out = torch.ones((tokens, 4), dtype=torch.float32)
    comb_out = torch.ones((tokens, 4, 4), dtype=torch.float32)
    pre_mix_out = torch.ones((tokens, 4), dtype=torch.float32)
    v_raw = torch.randint(0, 255, (tokens, hidden), dtype=torch.uint8)
    s_raw = torch.randint(110, 135, (tokens, hidden // 32), dtype=torch.uint8)

    class _FakeAttnHc:
        native_mxfp8_mma = False

        def post_y_norm(self, *args, pre_mix):
            return res_out, norm_out, None, None

        def start_sinkhorn(self, res, *ys):
            return SimpleNamespace(pre_out=pre_mix_out)

        def finish_sinkhorn(self, pending, out):
            return post_out, comb_out, pre_mix_out

    class _FakeFfnFused:
        def __call__(self, *args, **kw):
            return res_out, norm_out, v_raw, s_raw

    seen_start = []
    seen_experts = []

    class _FakeConcurrent:
        def start(self, x, **kw):
            seen_start.append(kw)
            return ("pending", x)

        def finish(self, pending, routed):
            return torch.zeros_like(routed)

    layer = object.__new__(decoder.PreparedLayer)
    layer.dp_ep = False
    layer.dp_ep_cp = False
    layer.split_mhc = True
    layer.shared_uses_prequant = shared_uses_prequant
    layer.defer_mlp_reduce = False
    layer.has_valid_tokens = False
    layer.has_image_mask = False
    layer.ep_local_only = False
    layer.engram = None
    layer.engram_overlap_deferred = False
    layer.pipelined_ffn = False
    layer.pipelined_attn = None
    layer.pipelined_attn_hc = False
    layer.row_shard_dma = False
    layer.row_shard_roce = False
    layer.boundary = None
    layer.attention_hc = _FakeAttnHc()
    layer.ffn_hc = _FakeAttnHc()
    layer.ffn_fused_mhc = _FakeFfnFused()
    layer.attention = lambda y, meta, sel, **kw: (y, None, sel)
    layer.router_projection = lambda y: torch.zeros((y.shape[0], 8))
    layer.router = lambda logits, **kw: SimpleNamespace(
        ids=torch.zeros((logits.shape[0], 2), dtype=torch.int32),
        weights=torch.ones((logits.shape[0], 2), dtype=torch.float32),
        selected_logits=None,
    )
    layer.concurrent_shared = _FakeConcurrent()
    layer.shared = None

    def _rec_experts(x, ids, w, **kw):
        seen_experts.append((kw["prequant_a_values"], kw["prequant_a_scales"]))
        return torch.zeros_like(x)

    layer.experts = _rec_experts
    layer.mlp_reduce = lambda x, **kw: x
    layer.post = None

    meta = SimpleNamespace(live_counts=torch.tensor([tokens], dtype=torch.int32))
    layer((res_out,), pre_mix_out, meta, None, None)
    # Routed experts always receive prequant_v/s from ffn_fused_mhc.
    assert seen_experts == [(v_raw, s_raw)]
    assert len(seen_start) == 1
    if shared_uses_prequant:
        bases = seen_start[0]["encoded_bases"]
        assert torch.equal(bases[0].view(torch.uint8), v_raw)
        assert torch.equal(bases[1], s_raw.view(1, tokens, hidden // 32))
        assert torch.equal(bases[2], mhc_overlap.pack_mxfp8_scale_mma(s_raw, hidden))
    else:
        assert "encoded_bases" not in seen_start[0]


def test_concurrent_shared_expert_preencoded_up_skips_quantizer(monkeypatch):
    """ConcurrentSharedExpert supports read-only preencoded up_projection bases without quantize_dense_rows."""
    owner = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
    owner.outputs = None
    owner.output_layouts = tuple(((2, 8), (8, 1), torch.bfloat16) for _ in range(3))
    owner.workspace_nbytes = 256
    owner.encoded_layouts = []
    owner.weights = [torch.empty((16, 8), dtype=torch.float8_e4m3fn), torch.empty((8, 8), dtype=torch.bfloat16)]
    owner.scales = [torch.empty((1, 1), dtype=torch.uint8), None]
    owner.gains = [None, None]
    owner.activation_scales = [None, None]
    owner.scale_kinds = [0, 0]
    owner.plans = [11, 22, 33]
    owner.encoding_offsets = [0, 0, 0]
    owner.quantizers = [0, 0]
    owner.external_encoded_index = 0
    owner.activation, owner.limit, owner.round_silu = "swiglu", float("inf"), False
    owner.stream_handle, owner.launch_order = 1, 0

    def record_operands(op, captured):
        names = [arg.name for arg in op.default._schema.arguments]
        return lambda *args: captured.update(zip(names, args, strict=True))

    start, join = {}, {}
    monkeypatch.setattr(expert_overlap, "_start_shared_expert", record_operands(torch.ops.flare.start_shared_expert, start))
    monkeypatch.setattr(expert_overlap, "_join_shared_expert", record_operands(torch.ops.flare.join_shared_expert, join))

    source = torch.ones((2, 8), dtype=torch.bfloat16)
    bases = (
        torch.zeros((2, 8), dtype=torch.float8_e4m3fn),
        torch.full((1, 2, 1), 127, dtype=torch.uint8),
        torch.full((1, 1, 1, 32, 4, 4), 127, dtype=torch.uint8),
    )
    # Fail closed on missing or malformed encoded_bases.
    with pytest.raises(ValueError, match="requires encoded_bases"):
        owner.start(source)
    with pytest.raises(ValueError, match="3 MXFP8 activation bases"):
        owner.start(source, encoded_bases=bases[:2])

    pending = owner.start(source, encoded_bases=bases)
    result = owner.finish(pending, torch.zeros_like(source))
    assert result is pending.outputs[2]
    assert start["encoded"] == []
    assert start["preencoded_up"] == list(bases)
    assert join["preencoded_up"] == list(bases)
    assert pending.preencoded_up == list(bases)

    # Reject encoded_bases when up_projection is not preencoded.
    owner.external_encoded_index = None
    with pytest.raises(ValueError, match="requires a preencoded shared expert"):
        owner.start(source, encoded_bases=bases)

    # Verify _run_shared_expert dispatches gemm.mxfp8_mm_bases directly and never calls quantize_dense_rows.
    import contextlib
    from b12x import gemm
    from b12x.preparation import types as prep_types
    from b12x.quantization import mxfp8

    mm_calls = []
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(prep_types, "plan_from_handle", lambda h: SimpleNamespace(handle=h, component_id=0))
    monkeypatch.setattr(
        mxfp8,
        "quantize_dense_rows",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("quantize_dense_rows must not be called")),
    )
    monkeypatch.setattr(gemm, "mxfp8_mm_bases", lambda *a, **kw: mm_calls.append((a, kw)))
    monkeypatch.setattr(expert_overlap, "is_fused_swiglu_down_plan", lambda _h: False)
    monkeypatch.setattr(torch.ops.b12x, "hyperconnection_swiglu", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(
        "hyperflare_recipes.components.sm103_projection.bf16_out",
        lambda *a, **kw: None,
    )

    outputs = [torch.empty((2, 16), dtype=torch.bfloat16), torch.empty((2, 8), dtype=torch.bfloat16), torch.empty((2, 8), dtype=torch.bfloat16)]
    workspace = torch.empty(256, dtype=torch.uint8)
    expert_overlap._run_shared_expert(
        source, owner.weights, owner.scales, owner.gains, owner.activation_scales, owner.scale_kinds,
        outputs, workspace, owner.plans, owner.activation, owner.limit, owner.round_silu, None,
        [], owner.encoding_offsets, [0, 0], list(bases),
    )
    assert len(mm_calls) == 1
    args, kwargs = mm_calls[0]
    assert args[0] is bases[0]
    assert args[1] is bases[2]
    assert args[2] is owner.weights[0]
    assert args[3] is owner.scales[0]
    assert args[4] is outputs[0]
    assert kwargs["plan"].handle == 11


def test_concurrent_shared_expert_finalize_functional_external_encoded():
    """_finalize_functional accepts quantizer_plan=None on index 0 and rejects it on index != 0."""
    w0 = torch.empty((16, 8), dtype=torch.float8_e4m3fn)
    s0 = torch.empty((1, 1), dtype=torch.uint8)

    class _FakePlan:
        def memory_requirements(self):
            return SimpleNamespace(scratch_nbytes=128)

    up_proj = SimpleNamespace(
        encoded_layout=(((2, 8), torch.float8_e4m3fn), ((1, 2, 1), torch.uint8), ((1, 1, 1, 32, 4, 4), torch.uint8)),
        quantizer_plan=None,
        parts=(w0, s0, None),
        plan=_FakePlan(),
        is_fused_swiglu_down=False,
        dense=False,
    )
    down_proj = SimpleNamespace(
        encoded_layout=None,
        quantizer_plan=None,
        parts=None,
        plan=_FakePlan(),
        is_fused_swiglu_down=False,
        dense=False,
    )
    owner = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
    owner.projections = (up_proj, down_proj)
    owner.weights = [None, None]
    owner.scales = [None, None]
    owner.quantizers = [0, 0]
    owner.external_encoded_index = None
    owner.workspace = owner.arena = owner.mlp = owner.parallel_plans = None
    owner._finalize_functional()
    assert owner.external_encoded_index == 0
    assert owner.quantizers == [0, 0]
    assert owner.encoded_layouts == []
    assert owner.encoding_offsets == [0, 0, 0]
    assert owner.weights[0] is w0 and owner.scales[0] is s0
    assert owner.workspace_nbytes == 128

    # Reject caller-encoded activation on down_projection (index 1).
    bad_owner = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
    bad_owner.projections = (down_proj, up_proj)
    bad_owner.weights = [None, None]
    bad_owner.scales = [None, None]
    bad_owner.quantizers = [0, 0]
    bad_owner.external_encoded_index = None
    with pytest.raises(ValueError, match="up_projection"):
        bad_owner._finalize_functional()


def test_concurrent_shared_expert_preencoded_up_compiles_under_unbacked_sources():
    """Preencoded shared-expert overlap must aot_compile cleanly under runtime #760 unbacked_sources."""
    from torch._dynamo.aot_compile_types import GraphModuleSerializableCallable

    unbacked_regex = r".*\.(?:[A-Za-z0-9_]*handle|launch_order|(?:plans|quantizers)\[\d+\])$"
    w0 = torch.empty((16, 8), dtype=torch.float8_e4m3fn)
    s0 = torch.empty((1, 1), dtype=torch.uint8)
    w1 = torch.empty((8, 8), dtype=torch.bfloat16)

    class _FakePlan:
        def memory_requirements(self):
            return SimpleNamespace(scratch_nbytes=256)

    up_proj = SimpleNamespace(
        encoded_layout=(((2, 8), torch.float8_e4m3fn), ((1, 2, 1), torch.uint8), ((1, 1, 1, 32, 4, 4), torch.uint8)),
        quantizer_plan=None,
        parts=(w0, s0, None),
        plan=_FakePlan(),
        is_fused_swiglu_down=False,
        dense=False,
    )
    down_proj = SimpleNamespace(
        encoded_layout=None,
        quantizer_plan=None,
        parts=None,
        plan=_FakePlan(),
        is_fused_swiglu_down=False,
        dense=False,
    )

    owner = expert_overlap.ConcurrentSharedExpert.__new__(expert_overlap.ConcurrentSharedExpert)
    owner.projections = (up_proj, down_proj)
    owner.outputs = None
    owner.output_layouts = tuple(((2, 8), (8, 1), torch.bfloat16) for _ in range(3))
    owner.weights = [None, w1]
    owner.scales = [None, None]
    owner.gains = [None, None]
    owner.activation_scales = [None, None]
    owner.scale_kinds = [0, 0]
    owner.plans = [11, 22, 33]
    owner.quantizers = [0, 0]
    owner.external_encoded_index = None
    owner.activation, owner.limit, owner.round_silu = "swiglu", float("inf"), False
    owner.stream_handle, owner.launch_order = 1, 0
    owner.workspace = owner.arena = owner.mlp = owner.parallel_plans = None
    # Populate quantizers and external_encoded_index via production _finalize_functional()
    # so reverting expert_overlap.py:301 back to -1 fails this test directly.
    owner._finalize_functional()
    assert owner.external_encoded_index == 0
    assert owner.quantizers == [0, 0]

    class _PreencodedForward:
        def __init__(self, shared):
            self.shared = shared
            self.source = torch.ones((2, 8), dtype=torch.bfloat16)
            self.routed = torch.zeros_like(self.source)
            self.bases = (
                torch.zeros((2, 8), dtype=torch.float8_e4m3fn),
                torch.full((1, 2, 1), 127, dtype=torch.uint8),
                torch.full((1, 1, 1, 32, 4, 4), 127, dtype=torch.uint8),
            )

        def __call__(self):
            pending = self.shared.start(self.source, encoded_bases=self.bases)
            return self.shared.finish(pending, self.routed)

    forward = _PreencodedForward(owner)
    captured = []

    def _capture_backend(graph, inputs):
        del inputs
        captured.append(graph)
        return GraphModuleSerializableCallable(graph)

    torch._dynamo.reset()
    with torch.compiler.config.patch(unbacked_sources=unbacked_regex):
        compiled = torch.compile(
            lambda fwd: fwd(),
            backend=_capture_backend,
            fullgraph=True,
            dynamic=False,
        ).aot_compile(((forward,), {}))
    assert compiled.guard_check(forward)
    assert len(captured) == 1
    assert "start_shared_expert" in captured[0].code
    assert "join_shared_expert" in captured[0].code

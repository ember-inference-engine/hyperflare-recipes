# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for opt-in DP-EP coexec_prefill (FullMainOnly 40-barrier non-terminal prefill)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.deepseek41 import decoder as ds41_decoder
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from qualify import deepseek41_dp_ep as dp_ep_qualify


def _make_dp_ep_params(**overrides):
    kwargs = dict(
        dp_ep=True,
        max_concurrency_per_rank=64,
        ep_hetero_recv_tokens=2048,
        prefill_chunk=4096,
        dp_ep_coexec_prefill=True,
    )
    kwargs.update(overrides)
    return DeepSeek41Parameters(**kwargs)


def test_coexec_prefill_parameter_validation_and_capacities():
    with pytest.raises(ValueError, match="--dp-ep-coexec-prefill requires --dp-ep"):
        DeepSeek41Parameters(dp_ep=False, dp_ep_coexec_prefill=True)

    with pytest.raises(ValueError, match="--ep-hetero-recv-tokens >= 512"):
        _make_dp_ep_params(ep_hetero_recv_tokens=0)

    with pytest.raises(ValueError, match="--ep-hetero-recv-tokens >= 512"):
        _make_dp_ep_params(ep_hetero_recv_tokens=256)

    params = _make_dp_ep_params(dp_ep_prefill_tbo=True, ep_hetero_recv_tokens=2048)
    terminal_caps = frozenset({512, 1024, 2048, 4096})
    assert params.effective_coexec_prefill_capacities(terminal_caps, world_size=4) == (512, 1024, 2048)
    assert params.effective_coexec_prefill_capacities(
        terminal_caps, world_size=4, ep_max_local_tokens=1024
    ) == (512, 1024)

    params_1k = _make_dp_ep_params(ep_hetero_recv_tokens=1024)
    assert params_1k.effective_coexec_prefill_capacities(terminal_caps, world_size=4) == (512, 1024)

    params_off = _make_dp_ep_params(dp_ep_coexec_prefill=False)
    assert params_off.effective_coexec_prefill_capacities(terminal_caps, world_size=4) == ()

    manifest = {k: v for k, _, v in params._active_dp_ep_parameters()}
    assert manifest["dp_ep_coexec_prefill"] is True
    assert manifest["ep_coexec_prefill_max_tokens"] == 2048


def test_prepared_ep_helper_layer_runs_zero_live_dispatch_experts_combine(monkeypatch):
    events = []

    class _FakeEpA2A:
        def __init__(self, runtime, **kw):
            events.append(("ep_a2a_init", kw))
            self.world_size = 4
            self.max_ep_tokens = kw["max_ep_tokens"]
            self.uses_prequantized_scales = kw["dispatch_codec"] in ("mxfp8", "mxfp4")
            self.ep_values = torch.zeros((self.max_ep_tokens, kw["hidden_size"]), dtype=torch.float8_e4m3fn)
            self.ep_scales = torch.full((self.max_ep_tokens, kw["hidden_size"] // 32), 127, dtype=torch.uint8)
            self.ep_topk_ids = torch.zeros((self.max_ep_tokens, kw["topk"]), dtype=torch.int32)
            self.ep_topk_weights = torch.zeros((self.max_ep_tokens, kw["topk"]), dtype=torch.float32)
            self.ep_valid_tokens = torch.tensor([12], dtype=torch.int32)

        def live_count_tensor(self, count: int):
            return torch.tensor([count], dtype=torch.int32)

        def start_dispatch(self, src, ids, weights, *, live_local=None, dependencies=()):
            events.append(("start_dispatch", tuple(src.shape), int(live_local.item()), len(dependencies)))
            assert torch.equal(ids, torch.full_like(ids, -1))
            assert torch.equal(weights, torch.zeros_like(weights))
            return ("pending", src)

        def finish_dispatch(self, pending, *, dependencies=()):
            events.append(("finish_dispatch", pending[0]))
            return self.ep_values, self.ep_scales, self.ep_topk_ids, self.ep_topk_weights

        def combine(self, ep_out, *, addend=None, live_local=None):
            events.append(("combine", addend is None, int(live_local.item())))
            return torch.zeros((1, ep_out.shape[-1]), dtype=ep_out.dtype)

    class _FakeExperts:
        def __init__(self, ep_source, weight_experts, ep_ids, ep_weights, ep_routed, **kw):
            events.append(("experts_init", kw["benchmark_live_tokens"], kw["benchmark_ep_world_size"]))
            self.out_shape = tuple(ep_routed.shape)

        def functional(self, *, session):
            return self

        def __call__(self, vals, ids, weights, *, a_scales=None, live_tokens=None):
            events.append(("experts_call", a_scales is not None, int(live_tokens.item())))
            return torch.zeros(self.out_shape, dtype=torch.bfloat16)

    monkeypatch.setattr(ds41_decoder, "PreparedEpAllToAll", _FakeEpA2A)
    monkeypatch.setattr(ds41_decoder, "PreparedRoutedExperts", _FakeExperts)

    layer_weights = SimpleNamespace(experts=SimpleNamespace(experts=SimpleNamespace(num_experts=96)))
    helper = ds41_decoder.PreparedEpHelperLayer(
        20,
        layer_weights,
        hidden_size=128,
        top_k=8,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        ep_runtime=object(),
        ep_dispatch_codec="mxfp8",
        ep_hetero_recv_tokens=2048,
        ep_expert_layout="interleaved",
        session=None,
        name="coexec_prefill1024.layer20",
        workspace=None,
    )

    dep = torch.zeros((4, 128), dtype=torch.bfloat16)
    out = helper(dep)
    assert out.shape == (1, 128)
    assert events[0][0] == "ep_a2a_init"
    assert events[0][1]["max_local_tokens"] == 1
    assert events[0][1]["has_addend"] is False
    assert events[0][1]["max_ep_tokens"] == 2048
    assert events[1] == ("experts_init", 256, 4)
    assert events[2:] == [
        ("start_dispatch", (1, 128), 0, 1),
        ("finish_dispatch", "pending"),
        ("experts_call", True, 12),
        ("combine", True, 0),
    ]


def test_prepared_decoder_coexec_ep_tail_forces_single_strip_base_codec_and_runs_40_barriers(monkeypatch):
    layer_init_kwargs = []
    helper_inits = []
    exec_order = []

    class _FakeTableRequests:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, metadata):
            return torch.zeros((1, 3), dtype=torch.int64)

        def commit(self, lengths, raw_history, metadata):
            exec_order.append("table_commit")

    class _FakeEmbedding:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, *, token_ids, num_rows):
            return torch.zeros((token_ids.numel(), 16), dtype=torch.bfloat16)

    class _FakeIndices:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, metadata):
            return SimpleNamespace(angles={}, ratios={})

    class _FakeLayer:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.has_image_mask = False
            self.boundary = None
            self.engram = None
            self.row_shard_dma = False
            self.row_shard_roce = False
            layer_init_kwargs.append((index, dict(kwargs)))

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
            exec_order.append(f"encoder_layer_{self.index}")
            return incoming, pre_mix, None, selection

    class _FakeBoundary:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, incoming, pre_mix, metadata, indices):
            exec_order.append("encoder_boundary")

    class _FakeHelper:
        def __init__(self, layer_index, *args, **kwargs):
            self.layer_index = layer_index
            helper_inits.append((layer_index, dict(kwargs)))

        def __call__(self, dep):
            exec_order.append(f"ep_helper_{self.layer_index}")
            return torch.zeros((1, 16), dtype=torch.bfloat16)

    monkeypatch.setattr(ds41_decoder, "PreparedTableRequests", _FakeTableRequests)
    monkeypatch.setattr(ds41_decoder, "PreparedEmbedding", _FakeEmbedding)
    monkeypatch.setattr(ds41_decoder, "Rotary", lambda *a, **kw: object())
    monkeypatch.setattr(ds41_decoder, "AttentionIndices", _FakeIndices)
    monkeypatch.setattr(ds41_decoder, "PreparedLayer", _FakeLayer)
    monkeypatch.setattr(ds41_decoder, "PreparedDecoderBoundary", _FakeBoundary)
    monkeypatch.setattr(ds41_decoder, "PreparedEpHelperLayer", _FakeHelper)
    monkeypatch.setattr(ds41_decoder, "_link_fused_mhc_layers", lambda layers: None)
    monkeypatch.setattr(ds41_decoder, "register_finalizer", lambda *a, **kw: None)
    monkeypatch.setattr(ds41_decoder, "order_barrier", lambda anchor, deps: exec_order.append("order_barrier"))

    tokens = 1024
    weights = SimpleNamespace(
        shard=SimpleNamespace(rank=0, world_size=4),
        config=SimpleNamespace(
            decoder_start=2,
            sources=(),
            draft=None,
            text={"compress_ratios": [0, 0, 0, 0]},
        ),
        embedding=torch.zeros((32, 16), dtype=torch.bfloat16),
        layers=[SimpleNamespace(engram=None, attention={}, experts=SimpleNamespace(experts=None)) for _ in range(4)],
        draft=None,
        replicated_attention=None,
        steering=None,
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, 16), dtype=torch.bfloat16),
        residual=torch.zeros((tokens, 4, 16), dtype=torch.bfloat16),
        attention=SimpleNamespace(output=torch.zeros((tokens, 16), dtype=torch.bfloat16)),
        local_logits=torch.zeros((1, 32), dtype=torch.float32),
        logits=torch.zeros((1, 32), dtype=torch.float32),
        router=SimpleNamespace(ids=torch.zeros((tokens, 8), dtype=torch.int32)),
    )
    metadata = SimpleNamespace(
        starts=torch.zeros(1, dtype=torch.int64),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        positions=torch.arange(tokens, dtype=torch.int64),
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        max_query_tokens=tokens,
    )
    base_ep_rt = SimpleNamespace(max_local_tokens=2048)
    prefill_alias_rt = SimpleNamespace(max_local_tokens=2048)

    # Validation guards.
    with pytest.raises(ValueError, match="encoder_only=True"):
        ds41_decoder.PreparedDecoder(
            weights, None, scratch, metadata, None,
            mode="prefill", runtime=None, vocabulary_runtime=None, coordinator=None,
            session=None, name="bad", workspace=None,
            encoder_only=False, dp_ep=True, ep_runtime=base_ep_rt,
            ep_hetero_recv_tokens=2048, coexec_ep_tail=True,
        )
    with pytest.raises(ValueError, match="ep_hetero_recv_tokens > 0"):
        ds41_decoder.PreparedDecoder(
            weights, None, scratch, metadata, None,
            mode="prefill", runtime=None, vocabulary_runtime=None, coordinator=None,
            session=None, name="bad", workspace=None,
            encoder_only=True, dp_ep=True, ep_runtime=base_ep_rt,
            ep_hetero_recv_tokens=0, coexec_ep_tail=True,
        )
    with pytest.raises(ValueError, match="exceed base ep_runtime max_local_tokens"):
        ds41_decoder.PreparedDecoder(
            weights, None, scratch, metadata, None,
            mode="prefill", runtime=None, vocabulary_runtime=None, coordinator=None,
            session=None, name="bad", workspace=None,
            encoder_only=True, dp_ep=True, ep_runtime=SimpleNamespace(max_local_tokens=512),
            ep_hetero_recv_tokens=2048, coexec_ep_tail=True,
        )

    dec = ds41_decoder.PreparedDecoder(
        weights, None, scratch, metadata, None,
        mode="prefill", runtime=None, vocabulary_runtime=None, coordinator=None,
        session=None, name="coexec_prefill1024", workspace=None,
        encoder_only=True, dp_ep=True, ep_runtime=base_ep_rt, ep_runtime_alt=prefill_alias_rt,
        prefill_ep_runtime=prefill_alias_rt, prefill_ep_runtime_alt=prefill_alias_rt,
        ep_dispatch_codec="mxfp8", prefill_ep_dispatch_codec="mxfp4",
        prefill_w4a4_mx=True, dp_ep_prefill_tbo=True,
        ep_hetero_recv_tokens=2048, coexec_ep_tail=True,
    )

    # Encoder layers 0..1 must stay single-strip on base ep_runtime & base mxfp8 codec.
    assert [idx for idx, _ in layer_init_kwargs] == [0, 1]
    for _, kw in layer_init_kwargs:
        assert kw["dp_ep_prefill_tbo"] is False
        assert kw["ep_runtime"] is base_ep_rt
        assert kw["ep_runtime_alt"] is None
        assert kw["prefill_ep_runtime"] is None
        assert kw["prefill_ep_runtime_alt"] is None
        assert kw["prefill_ep_dispatch_codec"] == "mxfp8"
        assert kw["prefill_w4a4_mx"] is False

    # Decoder tail layers 2..3 must be PreparedEpHelperLayer on base ep_runtime & base mxfp8 codec.
    assert [idx for idx, _ in helper_inits] == [2, 3]
    for _, kw in helper_inits:
        assert kw["ep_runtime"] is base_ep_rt
        assert kw["ep_dispatch_codec"] == "mxfp8"
        assert kw["ep_hetero_recv_tokens"] == 2048

    result = dec(metadata)
    assert result[:3] == (None, None, None)
    assert exec_order == [
        "encoder_layer_0",
        "encoder_layer_1",
        "encoder_boundary",
        "ep_helper_2",
        "ep_helper_3",
        "order_barrier",
        "table_commit",
    ]


def test_qualify_strips_dp_ep_coexec_prefill_on_reference_role(tmp_path: Path):
    argv = [
        "--dp-ep",
        "--max-concurrency-per-rank", "64",
        "--ep-hetero-recv-tokens", "2048",
        "--dp-ep-coexec-prefill",
        "--no-dp-ep-coexec-prefill",
    ]
    ref_argv = dp_ep_qualify.build_model_subprocess_argv(
        argv,
        role="reference",
        gpus=("0", "1", "2", "3"),
        output_path=tmp_path / "ref.pt",
        trace_path=tmp_path / "ref.json",
    )
    cand_argv = dp_ep_qualify.build_model_subprocess_argv(
        argv,
        role="candidate",
        gpus=("0", "1", "2", "3"),
        output_path=tmp_path / "cand.pt",
        trace_path=tmp_path / "cand.json",
    )
    assert "--dp-ep-coexec-prefill" not in ref_argv
    assert "--no-dp-ep-coexec-prefill" not in ref_argv
    assert "--dp-ep-coexec-prefill" in cand_argv

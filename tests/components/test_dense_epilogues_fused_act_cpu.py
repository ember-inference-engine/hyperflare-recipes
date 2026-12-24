# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU wiring tests for the fused-activation SwiGLU-down companion plan."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.quantization import mxfp8

from hyperflare_recipes.components import dense_epilogues


def _fake_mxfp8_linear_weight(out_features: int, in_features: int):
    values = torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn)
    scale_rows = torch.full(
        (1, out_features, in_features // 32), 127, dtype=torch.uint8
    ).view(torch.float8_e8m0fnu)
    row_tiles = (out_features + 127) // 128
    k_tiles = (in_features + 127) // 128
    scale_mma_phys = torch.full(
        (1, row_tiles, k_tiles, 32, 4, 4), 127, dtype=torch.uint8
    )
    scale_mma = scale_mma_phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    return MXFP8LinearWeight(
        weight=mxfp8.MXFP8Rows(
            values=values, scale_rows=scale_rows, scale_mma=scale_mma
        ),
        out_features=out_features,
        in_features=in_features,
        padded_in_features=in_features,
    )


def _declare_test_prepared(monkeypatch, query):
    recorded = []
    finalizers = []
    companion_requests = []
    fake_companion = SimpleNamespace(
        request=lambda **kwargs: companion_requests.append(kwargs) or ("companion", kwargs)
    )
    monkeypatch.setattr(
        dense_epilogues, "declare", lambda session, reqs: recorded.extend(reqs)
    )
    monkeypatch.setattr(
        dense_epilogues,
        "register_finalizer",
        lambda session, callback, **kwargs: finalizers.append(callback),
    )
    monkeypatch.setattr(
        dense_epilogues, "_fused_act_query", lambda *args, **kwargs: query
    )
    monkeypatch.setattr(
        dense_epilogues,
        "_fused_act_plan",
        lambda planned_query, device: fake_companion,
    )
    rows, width, out_features = 32, 2304, 64
    fused = dense_epilogues.PreparedFusedSwiGLUDown(
        torch.zeros((rows, 2 * width), dtype=torch.bfloat16),
        _fake_mxfp8_linear_weight(out_features, width),
        torch.zeros((rows, out_features), dtype=torch.bfloat16),
        session=object(),
        name="shared.down",
        limit=10.0,
        round_silu=False,
    )
    return fused, recorded, companion_requests, fake_companion, finalizers


def test_prepared_fused_swiglu_down_declares_companion_quant_plan(monkeypatch):
    query = dense_epilogues.FusedActMxfp8Query(
        32, 2304, "swigluoai", True, 10.0, 1.0, 0.0
    )
    fused, recorded, companion_requests, fake_companion, finalizers = (
        _declare_test_prepared(monkeypatch, query)
    )
    assert len(recorded) == 2
    assert recorded[0].name == "shared.down"
    assert recorded[1] == (
        "companion",
        {
            "name": "shared.down.fused_act_mxfp8",
            "prepare_call": companion_requests[0]["prepare_call"],
            "benchmark_call": companion_requests[0]["benchmark_call"],
        },
    )
    assert companion_requests[0]["benchmark_call"] is companion_requests[0]["prepare_call"]
    assert fused.fused_act_plan is fake_companion
    assert dense_epilogues._fused_act_companion(fused.plan) is fake_companion
    assert fused.live_tokens_gating is False
    plan = fused.plan
    fused.functional(session=object())
    for callback in finalizers:
        callback()
    assert dense_epilogues._fused_act_companion(plan) is fake_companion


def test_prepared_fused_swiglu_down_keeps_single_request_on_fallback(monkeypatch):
    fused, recorded, companion_requests, _, _ = _declare_test_prepared(monkeypatch, None)
    assert fused.fused_act_plan is None
    assert len(recorded) == 1
    assert recorded[0].name == "shared.down"
    assert companion_requests == []
    assert dense_epilogues._fused_act_companion(fused.plan) is None


def test_prepared_fused_swiglu_down_disables_companion_with_live_tokens(monkeypatch):
    query = dense_epilogues.FusedActMxfp8Query(
        32, 2304, "swigluoai", True, 10.0, 1.0, 0.0
    )
    recorded = []
    monkeypatch.setattr(
        dense_epilogues, "declare", lambda session, reqs: recorded.extend(reqs)
    )
    monkeypatch.setattr(
        dense_epilogues, "register_finalizer", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        dense_epilogues,
        "_fused_act_query",
        lambda *args, **kwargs: None if kwargs.get("live_tokens_gating") else query,
    )
    rows, width, out_features = 32, 2304, 64
    fused = dense_epilogues.PreparedFusedSwiGLUDown(
        torch.zeros((rows, 2 * width), dtype=torch.bfloat16),
        _fake_mxfp8_linear_weight(out_features, width),
        torch.zeros((rows, out_features), dtype=torch.bfloat16),
        session=object(),
        name="shared.down",
        limit=10.0,
        round_silu=False,
        live_tokens_gating=True,
    )
    assert fused.live_tokens_gating is True
    assert fused.fused_act_plan is None
    assert len(recorded) == 1

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for shared wo_projection benchmark fixture allocation via benchmark_resource."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import attention_output


def _fake_weights(*, groups=4, group_width=64, rank=32, hidden=128):
    packed = SimpleNamespace(
        values=torch.zeros((1, 1), dtype=torch.uint8),
        scale_rows=torch.zeros((1, 1), dtype=torch.uint8),
        scale_mma=torch.zeros((1, 1), dtype=torch.uint8),
    )
    return SimpleNamespace(
        wo_a=packed,
        wo_b=packed,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )


class _CachingSession:
    def __init__(self):
        self.resources = {}
        self.factory_calls = 0

    def benchmark_resource(self, key, factory):
        if key not in self.resources:
            self.factory_calls += 1
            self.resources[key] = factory()
        return self.resources[key]


@pytest.mark.parametrize("mode", ["prequantized", "inv_rope", "plain"])
def test_wo_projection_shares_benchmark_fixture_across_candidates_and_layers(monkeypatch, mode):
    declared = []
    session = _CachingSession()

    class _FakePlan:
        def request(self, **kw):
            return SimpleNamespace(**kw)

    def _input_storage_shapes(tokens, groups, group_width):
        return (tokens, group_width), (tokens, group_width // 32), (tokens, group_width // 32)

    def _input_rows_from_bases(vals, sr, sm, *, groups):
        return SimpleNamespace(values=vals, scale_rows=sr, scale_mma=sm, groups=groups)

    fake_wo = SimpleNamespace(
        Caps=lambda **kw: SimpleNamespace(**kw),
        plan=lambda caps, invocation=None, live_tokens_gating=False: _FakePlan(),
        input_storage_shapes=_input_storage_shapes,
        input_rows_from_bases=_input_rows_from_bases,
        run_prequantized_out=lambda *a, **kw: None,
        run_inv_rope_out=lambda *a, **kw: None,
    )
    monkeypatch.setattr(attention_output, "wo_projection", fake_wo)
    monkeypatch.setattr(attention_output, "record_numeric_tensor", lambda t: None)
    monkeypatch.setattr(attention_output, "declare", lambda sess, reqs: declared.extend(reqs))
    monkeypatch.setattr(attention_output, "register_finalizer", lambda sess, cb, **kw: None)
    monkeypatch.setattr(attention_output, "planned_scratch", lambda specs, ws: torch.empty(16, dtype=torch.uint8))
    monkeypatch.setattr(
        attention_output,
        "benchmark_resource",
        lambda sess, key, factory: sess.benchmark_resource(key, factory),
    )

    weights = _fake_weights(groups=4, group_width=64, rank=32, hidden=128)
    output = torch.zeros((8, 128), dtype=torch.bfloat16)

    def _build(layer_name: str, *, bench_live: int | None):
        if mode == "prequantized":
            vals = torch.zeros((8, 64), dtype=torch.float8_e4m3fn)
            sr = torch.zeros((8, 2), dtype=torch.uint8)
            sm = torch.zeros((8, 2), dtype=torch.uint8)
            return attention_output.PreparedGroupedOutputProjection(
                (vals, sr, sm),
                weights,
                output,
                session=session,
                name=layer_name,
                workspace=None,
                prequantized=True,
                live_tokens_gating=bench_live is not None,
                benchmark_live_tokens=bench_live,
            )
        if mode == "inv_rope":
            src = torch.zeros((8, 4, 64), dtype=torch.bfloat16)
            pos = torch.arange(8, dtype=torch.int64)
            cs = torch.zeros((16, 16), dtype=torch.float32)
            return attention_output.PreparedGroupedOutputProjection(
                src,
                weights,
                output,
                session=session,
                name=layer_name,
                workspace=None,
                inv_rope=True,
                heads_per_group=1,
                nope_dim=48,
                rope_dim=16,
                positions=pos,
                cos_sin_cache=cs,
                live_tokens_gating=bench_live is not None,
                benchmark_live_tokens=bench_live,
            )
        src = torch.zeros((8, 4, 64), dtype=torch.bfloat16)
        return attention_output.PreparedGroupedOutputProjection(
            src,
            weights,
            output,
            session=session,
            name=layer_name,
            workspace=None,
            live_tokens_gating=bench_live is not None,
            benchmark_live_tokens=bench_live,
        )

    _build("layer0.wo", bench_live=6)
    _build("layer1.wo", bench_live=6)
    _build("layer2.wo", bench_live=4)

    state = SimpleNamespace(
        scratch_specs=lambda: (),
        run_prequantized=lambda x_q, weights, scratch, out, live_tokens=None: None,
        bind_inv_rope=lambda **kw: SimpleNamespace(**kw),
        run_inv_rope=lambda binding, live_tokens=None: None,
        bind=lambda **kw: SimpleNamespace(**kw),
        run=lambda binding, live_tokens=None: None,
    )

    call_l0_c0 = declared[0].benchmark_call(state)
    call_l0_c1 = declared[0].benchmark_call(state)
    call_l1_c0 = declared[1].benchmark_call(state)
    call_l2_c0 = declared[2].benchmark_call(state)

    # Identical geometry across candidates (l0_c0 vs l0_c1) and across layers (l0 vs l1) shares ONE fixture.
    assert session.factory_calls == 2
    assert call_l0_c0.owners[0] is call_l0_c1.owners[0]
    assert call_l0_c0.owners[0] is call_l1_c0.owners[0]
    assert call_l0_c0.output is call_l1_c0.output
    # Different benchmark_live_tokens gets a distinct cached fixture.
    assert call_l2_c0.owners[0] is not call_l0_c0.owners[0]

    shared_inputs = call_l0_c0.owners[0]
    assert shared_inputs.nbytes > 0
    # Mutating values and invoking produce() deterministically restores seed contents.
    shared_inputs.values.zero_()
    call_l0_c0.produce()
    assert torch.equal(shared_inputs.values.view(torch.uint8), shared_inputs.seed.view(torch.uint8))

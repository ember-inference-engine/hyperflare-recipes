# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 GPU parity and graph-capture tests for the FusedActMxfp8Kernel adapter.

Run with ``FLARE_RUN_CUDA_TESTS=1`` on an SM120/SM121 device. These tests
compare the wrapper's SwiGLU output and MXFP8 scales against the independent
BF16-rounding reference and the b12x row quantizer, and verify that a compiled
bundle can be replayed inside a CUDA graph without runtime compilation.
"""

from __future__ import annotations

import os

import pytest
import torch

from hyperflare_recipes.components import fused_act_mxfp8 as adapter

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="set FLARE_RUN_CUDA_TESTS=1 on a CUDA host",
)


def _requires_sm120():
    if not torch.cuda.is_available():
        return pytest.mark.skip(reason="requires CUDA")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) not in ((12, 0), (12, 1)):
        return pytest.mark.skip(reason="FusedActMxfp8Kernel requires SM120/SM121")
    return pytest.mark.skipif(False, reason="runs on SM120/SM121")


SM120 = _requires_sm120()


def _reference_swiglu_bf16(x, *, limit, alpha=1.0, beta=0.0):
    inter = x.shape[1] // 2
    g = x[:, :inter].float()
    u = x[:, inter:].float()
    gc = torch.where(torch.isnan(g), g, g.clamp(max=limit)) if limit is not None else g
    uc = (
        torch.where(torch.isnan(u), u, u.clamp(min=-limit, max=limit))
        if limit is not None
        else u
    )
    return (((gc * torch.sigmoid(alpha * gc)) * (uc + beta)).to(torch.bfloat16), inter)


@SM120
@pytest.mark.parametrize("m", [1, 2, 6, 16, 128, 129])
@pytest.mark.parametrize("limit", [10.0, float("inf")])
def test_swiglu_adapter_parity_and_scales(m, limit):
    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute

    device = torch.device("cuda")
    inter = 2304
    gen = torch.Generator(device=device).manual_seed(1234 + m + int(limit == 10.0))
    x = (torch.randn((m, 2 * inter), dtype=torch.float32, device=device, generator=gen) * 4).to(
        torch.bfloat16
    )
    ref_act, _ = _reference_swiglu_bf16(x, limit=limit)
    values_shape, rows_shape, mma_shape = adapter.fused_act_storage_shapes(m, inter)
    values = torch.empty(values_shape, dtype=torch.float8_e4m3fn, device=device)
    scale_rows = torch.full(rows_shape, 0x55, dtype=torch.uint8, device=device)
    scale_mma = torch.full(mma_shape, 0x66, dtype=torch.uint8, device=device)
    assert adapter.launch_swiglu_mxfp8(
        x,
        values,
        scale_mma,
        scale_rows=scale_rows,
        limit=limit,
        compiled=adapter.compile_fused_act_bundle(
            device_ordinal=torch.cuda.current_device(),
            max_m=m,
            intermediate_size=inter,
            activation="swigluoai" if limit == 10.0 else "silu_and_mul",
            fast_math=True,
        ),
    )
    torch.cuda.synchronize()
    q_ref = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
    sr_ref = torch.empty((m, inter // 32), dtype=torch.uint8, device=device)
    sf_ref = torch.empty((128 * ((m + 127) // 128), ((inter // 32 + 3) // 4) * 4), dtype=torch.uint8, device=device)
    quantize_mxfp8_rows_cute(ref_act, q_ref, sr_ref, sf_ref.reshape(-1))
    torch.cuda.synchronize()
    assert torch.equal(scale_rows.reshape(m, inter // 32), sr_ref)
    assert torch.equal(scale_mma.reshape(-1), sf_ref.reshape(-1))
    # The fused activation uses the same BF16-rounded SwiGLU formula as the
    # reference; allow at most the b12x parity threshold for individual FP8
    # rounding-boundary bytes across the random test matrix.
    fp8_match = (values.view(torch.uint8) == q_ref.view(torch.uint8)).float().mean().item()
    assert fp8_match >= 0.995
    # Dequantized (values * UE8M0 scale) must match the reference to cosine >= 0.9999.
    def _dequant(q, sf):
        sf_lin = sf[:m, : inter // 32] if sf.shape[0] >= m else sf
        return q.float().reshape(m, inter) * torch.pow(
            2.0, (sf_lin.reshape(m, inter // 32).to(torch.int32) - 127).repeat_interleave(32, dim=1).float()
        )

    got = _dequant(values, sf_ref)
    ref = _dequant(q_ref, sf_ref)
    cos = torch.nn.functional.cosine_similarity(got.reshape(1, -1), ref.reshape(1, -1)).item()
    assert cos >= 0.9999


@SM120
def test_compiled_bundle_replays_in_cuda_graph_without_recapture_compile():
    device = torch.device("cuda")
    m, inter = 6, 2304
    gen = torch.Generator(device=device).manual_seed(7)
    x = torch.randn((m, 2 * inter), dtype=torch.bfloat16, device=device, generator=gen)
    values_shape, rows_shape, mma_shape = adapter.fused_act_storage_shapes(m, inter)
    values = torch.empty(values_shape, dtype=torch.float8_e4m3fn, device=device)
    scale_rows = torch.empty(rows_shape, dtype=torch.uint8, device=device)
    scale_mma = torch.empty(mma_shape, dtype=torch.uint8, device=device)
    bundle = adapter.compile_fused_act_bundle(
        device_ordinal=torch.cuda.current_device(),
        max_m=16,
        intermediate_size=inter,
        activation="swigluoai",
        use_pdl=True,
    )
    # Warm the deferred kernel before capture.
    adapter.launch_swiglu_mxfp8(
        x, values, scale_mma, scale_rows=scale_rows, limit=10.0, compiled=bundle, max_m=16
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        adapter.launch_swiglu_mxfp8(
            x, values, scale_mma, scale_rows=scale_rows, limit=10.0, compiled=bundle, max_m=16
        )
    x.zero_()
    values.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert values.view(torch.uint8).sum().item() == 0
    x.copy_(torch.randn_like(x))
    graph.replay()
    torch.cuda.synchronize()
    assert values.view(torch.uint8).sum().item() != 0

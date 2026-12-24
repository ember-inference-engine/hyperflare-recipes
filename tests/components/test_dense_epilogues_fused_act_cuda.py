# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 parity checks for the fused-activation SwiGLU-down storage contract.

Run with ``FLARE_RUN_CUDA_TESTS=1`` on an SM120/SM121 device. The tests compare
``dense_epilogues._PreparedFusedActMxfp8`` output values and MXFP8 scales in the
exact dense-row storage bases used by ``PreparedFusedSwiGLUDown`` against the
reference BF16-rounded activation followed by the b12x MXFP8 row quantizer.
"""

from __future__ import annotations

import os

import pytest
import torch

from hyperflare_recipes.components import dense_epilogues


def _requires_sm120():
    if not torch.cuda.is_available():
        return pytest.mark.skip(reason="requires CUDA")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) not in ((12, 0), (12, 1)):
        return pytest.mark.skip(reason="FusedActMxfp8Kernel requires SM120/SM121")
    return pytest.mark.skipif(False, reason="runs on SM120/SM121")


SM120 = _requires_sm120()
pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned SM120/SM121 GPU",
)


def _reference_swiglu_bf16(x, *, limit):
    inter = x.shape[1] // 2
    gate = x[:, :inter].float()
    up = x[:, inter:].float()
    clamped_gate = (
        torch.where(torch.isnan(gate), gate, gate.clamp(max=limit))
        if limit is not None
        else gate
    )
    clamped_up = (
        torch.where(torch.isnan(up), up, up.clamp(min=-limit, max=limit))
        if limit is not None
        else up
    )
    return (clamped_gate * torch.sigmoid(clamped_gate) * clamped_up).to(torch.bfloat16)


@SM120
@pytest.mark.parametrize(
    ("rows", "width", "k_alignment"),
    [(1, 2304, 128), (6, 2304, 128), (129, 2304, 128), (32, 576, 64)],
)
@pytest.mark.parametrize("limit", [10.0, float("inf")])
def test_fused_act_quant_storage_matches_staged_reference(
    rows, width, k_alignment, limit
):
    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute

    device = torch.device("cuda")
    query = dense_epilogues._fused_act_query(
        rows,
        width,
        width,
        device,
        limit=limit,
        round_silu=False,
        clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
    )
    assert query is not None
    payload = {
        "rows": query.rows,
        "width": query.width,
        "activation": query.activation,
        "limit_finite": query.limit_finite,
        "limit": query.limit,
        "swiglu_alpha": query.swiglu_alpha,
        "swiglu_beta": query.swiglu_beta,
    }
    bundle = dense_epilogues._compile_fused_act_job(
        payload, torch.cuda.current_device()
    )
    state = dense_epilogues._PreparedFusedActMxfp8(query=query, bundle=bundle)

    value_shape, rows_shape, mma_shape = (
        dense_epilogues.dense_rows_storage_shapes_aligned(
            rows, width, k_alignment=k_alignment
        )
    )
    gen = torch.Generator(device=device).manual_seed(
        1000 + rows * 7 + width + k_alignment + int(limit == 10.0)
    )
    x = (
        torch.randn(
            (rows, 2 * width),
            dtype=torch.float32,
            device=device,
            generator=gen,
        )
        * 4.0
    ).to(torch.bfloat16)
    values = torch.empty(value_shape, dtype=torch.float8_e4m3fn, device=device)
    scale_rows = torch.full(rows_shape, 0x55, dtype=torch.uint8, device=device)
    # The fused kernel writes active rows and fills padded M-tail scale rows with
    # UE8M0 1.0 (0x7F) regardless of the host _needs_host_mtail_127_fill path;
    # use a distinct sentinel here and assert the tail explicitly below.
    scale_mma = torch.full(mma_shape, 0x66, dtype=torch.uint8, device=device)
    state.run(x, values, scale_rows, scale_mma)
    torch.cuda.synchronize()

    reference_act = _reference_swiglu_bf16(x, limit=limit if limit != float("inf") else None)
    q_ref = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=device)
    rows_ref = torch.full(
        (rows, width // 32), 0x66, dtype=torch.uint8, device=device
    )
    row_tiles, k_tiles = int(mma_shape[1]), int(mma_shape[2])
    mma_ref = torch.full(
        (128 * row_tiles, k_tiles * 4),
        0x7F,
        dtype=torch.uint8,
        device=device,
    )
    quantize_mxfp8_rows_cute(
        reference_act, q_ref, rows_ref, mma_ref.reshape(-1)
    )
    torch.cuda.synchronize()

    mma_flat = scale_mma.reshape(-1)
    if rows % 128 != 0:
        tail_offsets = []
        for row in range(rows, row_tiles * 128):
            row_tile, row_in_tile = row // 128, row % 128
            lane32, quarter = row_in_tile % 32, row_in_tile // 32
            for tile in range(k_tiles):
                base = (
                    row_tile * (k_tiles * 512)
                    + tile * 512
                    + lane32 * 16
                    + quarter * 4
                )
                tail_offsets.extend((base, base + 1, base + 2, base + 3))
        tail_index = torch.tensor(
            tail_offsets, dtype=torch.long, device=device
        )
        assert torch.all(mma_flat.index_select(0, tail_index) == 0x7F).item()

    assert torch.equal(scale_rows.reshape(rows, width // 32), rows_ref)
    assert torch.equal(mma_flat, mma_ref.reshape(-1))
    # Scale bytes must match exactly; fast-math sigmoid vs the reference
    # torch.sigmoid can differ only at individual FP8 rounding boundaries.
    match = (values.view(torch.uint8) == q_ref.view(torch.uint8)).float().mean()
    assert match.item() >= 0.995

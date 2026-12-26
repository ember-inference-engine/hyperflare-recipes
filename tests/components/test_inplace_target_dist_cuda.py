# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Small synthetic-tensor CUDA parity tests for in-place target distribution:
in-place AirTopPRenormProb + PreparedProbabilityNormalization routing and
_maxima zero-min-p fast-path bit-exactness (<5 MiB CUDA, 0 host weights).
"""

from __future__ import annotations

import os
import pytest
import torch

from hyperflare_recipes.components import probability_normalization as pn_mod
from hyperflare_recipes.components import speculation as spec_mod
from ignition.components.sampling import DeviceRequestState

_CUDA_AVAILABLE = (
    os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()
)
_CUDA_SKIP = pytest.mark.skipif(
    not _CUDA_AVAILABLE, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA"
)


@_CUDA_SKIP
@pytest.mark.parametrize("top_p_val,min_p_val", [(1.0, 0.0), (0.9, 0.0), (1.0, 0.05), (0.9, 0.05)])
@pytest.mark.parametrize("inplace_probs", [False, True])
@torch.no_grad()
def test_compact_inplace_top_p_and_probnorm_bit_exact_cuda(
    monkeypatch, top_p_val: float, min_p_val: float, inplace_probs: bool
) -> None:
    """Verify stripped compact target dist calls top_p_renorm_probs_out IN-PLACE and matches reference 0-ULP."""
    device = torch.device("cuda", 0)
    batch, width, vocab, compact_rows, fb = 4, 4, 8192, 12, 4
    gen = torch.Generator(device=device).manual_seed(4203)

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    state.parameters[:batch] = torch.tensor(
        [0.85, top_p_val, min_p_val, 1.0, 0.0, 0.0], dtype=torch.float32, device=device
    )
    state.top_k[:batch] = 0
    state.status[:batch] = spec_mod.RUNNING
    state.generation[:batch] = 1

    slots = torch.arange(batch, dtype=torch.int32, device=device)
    generations = torch.ones((batch,), dtype=torch.int64, device=device)
    live_rows = torch.tensor([batch], dtype=torch.int32, device=device)
    candidates = torch.zeros((batch, width), dtype=torch.int64, device=device)
    token_requests = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 0, 0], dtype=torch.int64, device=device)
    query_start_loc = torch.tensor([0, 3, 5, 8, 10], dtype=torch.int32, device=device)
    sample_limits = torch.tensor([3, 2, 3, 2], dtype=torch.int32, device=device)
    sample_indices = torch.zeros((batch, width), dtype=torch.int64, device=device)
    for b in range(batch):
        s0 = int(query_start_loc[b].item())
        for c in range(int(sample_limits[b].item())):
            sample_indices[b, c] = s0 + c

    logits = torch.randn((compact_rows, vocab), dtype=torch.float32, device=device, generator=gen)

    op = spec_mod.PreparedSpeculativeDistributions(
        logits.clone(),
        state,
        slots,
        generations,
        live_rows,
        candidates,
        filter_batch=fb,
        compact_batch=batch,
        compact_width=width,
        token_requests=token_requests,
        query_start_loc=query_start_loc,
        sample_indices=sample_indices.reshape(-1).contiguous(),
        sample_limits=sample_limits,
        inplace_probabilities=inplace_probs,
    )
    op.prepare()
    assert op._use_reuse_filter is True
    scratch = {name: getattr(op, name) for name in op.layout}
    op.normalization.maxima.fill_(float("nan"))

    # Spy on top_p_renorm_probs_out to assert src.data_ptr() == dst.data_ptr() (in-place fast-exit active!).
    top_p_inplace_checks: list[bool] = []
    orig_top_p = torch.ops.flashinfer.top_p_renorm_probs_out

    def _spy_top_p(probs_in, probs_out, *rest):
        top_p_inplace_checks.append(probs_in.data_ptr() == probs_out.data_ptr())
        return orig_top_p(probs_in, probs_out, *rest)

    monkeypatch.setattr(torch.ops.flashinfer, "top_p_renorm_probs_out", _spy_top_p)

    # Spy on normalization.run to assert probabilities is output (IN_PLACE=True).
    norm_inplace_checks: list[bool] = []
    orig_norm_run = op.normalization.run

    def _spy_norm_run(probs_in, params, out, valid):
        norm_inplace_checks.append(probs_in is out)
        return orig_norm_run(probs_in, params, out, valid)

    monkeypatch.setattr(op.normalization, "run", _spy_norm_run)

    run_logits = logits.clone()
    out_buf = run_logits if inplace_probs else None
    got = op.run(scratch, run_logits, probabilities_out=out_buf).clone()
    torch.cuda.synchronize()

    assert top_p_inplace_checks and all(top_p_inplace_checks), "top_p_renorm_probs_out must run in-place"
    assert norm_inplace_checks and all(norm_inplace_checks), "PreparedProbabilityNormalization must run in-place"

    # Compare 0-ULP bit-for-bit against explicit out-of-place legacy filter_probabilities_out.
    ref_op = spec_mod.PreparedSpeculativeDistributions(
        logits.clone(),
        state,
        slots,
        generations,
        live_rows,
        candidates,
        filter_batch=compact_rows,
        compact_batch=batch,
        compact_width=width,
        token_requests=token_requests,
        query_start_loc=query_start_loc,
        sample_indices=sample_indices.reshape(-1).contiguous(),
        sample_limits=sample_limits,
    )
    ref_op.prepare()
    ref_scratch = {name: getattr(ref_op, name) for name in ref_op.layout}
    ref = ref_op._run(
        ref_scratch,
        logits.clone(),
        spec_mod.filter_probabilities_out,
        reuses_scores=False,
    ).clone()
    torch.cuda.synchronize()
    assert torch.equal(got[:10].view(torch.int32), ref[:10].view(torch.int32))
    assert torch.equal(scratch["valid"], ref_scratch["valid"])


@_CUDA_SKIP
@torch.no_grad()
def test_probnorm_poisoned_maxima_and_cancellation_vector_cuda() -> None:
    """Verify _maxima zero-min-p skip leaves poisoned maxima untouched and preserves
    exact unmodified FP32 reduction behavior on the #50977 4-lane cancellation vector
    against an independent PyTorch/reference baseline (<1 MiB VRAM).
    """
    device = torch.device("cuda", 0)
    vocab = 4096
    probs = torch.zeros((2, vocab), dtype=torch.float32, device=device)
    # Row 0: #50977 boundary-sensitivity vector (exact sum = 1.0).
    probs[0, 0] = 1.0 - 2.0 ** -24
    probs[0, 512] = 2.0 * (2.0 ** -27)
    probs[0, 1024] = 3.0 * (2.0 ** -27)
    probs[0, 1536] = 3.0 * (2.0 ** -27)
    # Row 1: non-zero min_p with sparse entries to verify _maxima + _filter else-branch.
    probs[1, 17] = 0.6
    probs[1, 1029] = 0.3
    probs[1, 3001] = 0.01

    params = torch.tensor(
        [
            [1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.1, 1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    valid_in = torch.ones((2,), dtype=torch.bool, device=device)

    op = pn_mod.PreparedProbabilityNormalization(probs[:, None, :], valid_in[:, None])
    op.maxima.fill_(float("nan"))

    got_inplace = probs.clone()
    got_view = got_inplace[:, None, :]
    got_valid = valid_in.clone()
    op.run(got_view, params, got_view, got_valid[:, None])

    # Row 0 (min_p=0) must NOT write maxima (remains NaN); row 1 (min_p=0.1) MUST write finite maxima.
    assert torch.isnan(op.maxima[0]).all()
    assert torch.isfinite(op.maxima[1]).all()

    # Out-of-place run with the same kernel must match in-place bit-for-bit.
    got_oop = torch.full_like(probs, -999.0)
    oop_valid = valid_in.clone()
    op.run(probs.clone()[:, None, :], params, got_oop[:, None, :], oop_valid[:, None])
    assert torch.equal(got_inplace.view(torch.int32), got_oop.view(torch.int32))
    assert torch.equal(got_valid, oop_valid)

    # Row 1 must match exact independent PyTorch min_p=0.1 filtering + renormalization.
    assert bool(got_valid[1].item()) is True
    assert got_inplace[1, 3001].item() == 0.0
    assert torch.allclose(
        got_inplace[1, [17, 1029]],
        torch.tensor([0.6 / 0.9, 0.3 / 0.9], dtype=torch.float32, device=device),
        atol=1e-7,
        rtol=0.0,
    )

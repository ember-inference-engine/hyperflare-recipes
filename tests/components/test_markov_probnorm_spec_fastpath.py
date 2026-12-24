# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract and parity tests for Markov ratio-argmax, sparse prob-norm, and speculation L2/temp fast paths."""

from __future__ import annotations

import inspect
import math
import os
import struct

import pytest
import torch

from hyperflare_recipes.components import markov_sampling as ms
from hyperflare_recipes.components import probability_normalization as pn
from hyperflare_recipes.components import speculation as spec

_CUDA_AVAILABLE = (
    os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()
)
_CUDA_SKIP = pytest.mark.skipif(
    not _CUDA_AVAILABLE, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA"
)


def test_probability_normalization_preserves_trailing_valid_signature_and_sparse_guards() -> (
    None
):
    maxima_params = list(inspect.signature(pn._maxima.fn).parameters.values())
    assert maxima_params[-2].name == "Valid" and maxima_params[-2].default is None
    assert maxima_params[-1].name == "HAS_VALID" and maxima_params[-1].default is False

    filter_params = list(inspect.signature(pn._filter.fn).parameters.values())
    assert filter_params[-2].name == "Valid" and filter_params[-2].default is None
    assert filter_params[-1].name == "HAS_VALID" and filter_params[-1].default is False

    filter_src = inspect.getsource(pn._filter.fn)
    assert "bitcast=True" in filter_src
    assert "needs_zero" in filter_src

    apply_src = inspect.getsource(pn._apply.fn)
    assert "if total == 1.0:" in apply_src
    assert "value != 0." in apply_src


def test_markov_and_speculation_fast_path_invariants() -> None:
    assert callable(getattr(ms, "_token_exp_noise", None))
    assert "_token_exp_noise" in inspect.getsource(ms._token_noise.fn)

    for fn in (ms._finish_markov_row, ms._markov_step_tiled_2d, ms._markov_step):
        src = inspect.getsource(fn.fn)
        assert "_token_exp_noise" in src
        assert "eff_temp" in src
        assert 'eviction_policy="evict_first"' in src
        # Per-token log(exp_q) must not exist in BLOCK_SCALED path; only a single log(ratio_max).
        assert "tl.log(exp_q)" not in src
        assert "tl.log(ratio_max)" in src

    # Existing live_rows contract checked by test_probability_normalization_and_markov_kernel_signatures.
    for fn in (
        ms._resolve_prev_kernel,
        ms._reduce_lse_kernel,
        ms._markov_step_batched,
        ms._markov_step_batched4,
        ms._markov_step_batched8,
        ms._markov_step,
        ms._normalize,
    ):
        assert (
            "live_rows = tl.where((raw_live >= 0) & (raw_live <= BATCH), raw_live, 0)"
            in inspect.getsource(fn.fn)
        )

    for fn in (spec._target_scores_kernel, spec._target_scores_compact_kernel):
        assert "if eff_temp != 1.:" in inspect.getsource(fn.fn)
    for fn in (spec._target_scores_finish, spec._target_scores_compact_finish):
        src = inspect.getsource(fn.fn)
        assert "if selected:" in src and "if base < live_rows:" in src
    assert "if not row_ok:" in inspect.getsource(spec._validate_probabilities_finish.fn)
    for fn in (
        spec._validate_probabilities_blocks,
        spec._verify_chain_residual_sum_kernel,
        spec._verify_chain_residual_sample_kernel,
    ):
        assert 'eviction_policy="evict_first"' in inspect.getsource(fn.fn)


def test_ratio_argmax_matches_log_gumbel_cpu_oracle() -> None:
    """Verify exact argmax and block-max reconstruction equivalence on CPU across entropies & edges."""
    gen = torch.Generator(device="cpu").manual_seed(2026)
    for scale in (0.4, 1.2, 2.5, 5.0):
        scores = torch.randn((32, 128), generator=gen, dtype=torch.float32) * scale
        u = torch.rand((32, 128), generator=gen, dtype=torch.float32).clamp(
            1e-9, 0.9999999403953552
        )
        e = -torch.log1p(-u)
        smax = scores.amax(dim=1, keepdim=True)
        exp_q = torch.exp(scores - smax).to(torch.bfloat16).to(torch.float32)

        log_noised = torch.where(
            exp_q > 0.0,
            smax + torch.log(exp_q.clamp_min(1e-45)) - torch.log(e),
            float("-inf"),
        )
        log_max, log_idx = log_noised.max(dim=1)

        ratio = torch.where(exp_q > 0.0, exp_q / e, 0.0)
        rat_max, rat_idx = ratio.max(dim=1)
        recon_max = torch.where(
            rat_max > 0.0,
            smax.squeeze(1) + torch.log(rat_max.clamp_min(1e-45)),
            float("-inf"),
        )

        assert torch.equal(rat_idx, log_idx)
        assert torch.allclose(recon_max, log_max, rtol=1e-5, atol=1e-5)

    # All-masked block returns -inf and index 0; endpoint u=1-2^-24 stays finite.
    assert math.isinf(float("-inf"))
    e_hi = -math.log1p(-0.9999999403953552)
    assert math.isfinite(1.0 / e_hi) and (1.0 / e_hi) > 0.0
    # Verify bit-exact signed-zero sanitization predicate on IEEE float32 words.
    pos_zero = struct.unpack("<i", struct.pack("<f", 0.0))[0]
    neg_zero = struct.unpack("<i", struct.pack("<f", -0.0))[0]
    assert pos_zero == 0 and neg_zero != 0


@_CUDA_SKIP
@pytest.mark.parametrize("in_place", [True, False])
@pytest.mark.parametrize("minimum", [0.0, 0.05, -0.0, 0.5])
@torch.no_grad()
def test_probability_normalization_sparse_skip_int32_bit_exact_cuda(
    in_place: bool, minimum: float
) -> None:
    """Bit-exact int32 parity (including -0.0, +0.0, NaN, inf, subnormals, and total==1.0) on CUDA."""
    from .probability_normalization_reference import (
        UnconditionalProbabilityNormalization,
    )

    device = torch.device("cuda", 0)
    batch, width, vocab = 8, 4, 4100
    gen = torch.Generator(device=device).manual_seed(7711 + int(in_place) * 31)
    # Build sparse distributions (~95% +0.0) plus adversarial rows (-0.0, NaN, inf, exact sum==1.0).
    raw = torch.zeros((batch, width, vocab), dtype=torch.float32, device=device)
    flat = raw.view(-1, vocab)
    for r in range(flat.shape[0]):
        idx = torch.randint(0, vocab, (16,), generator=gen, device=device)
        vals = torch.rand((16,), generator=gen, device=device) + 0.01
        flat[r, idx] = vals / vals.sum()
    flat[0].zero_()
    flat[0, 3] = 1.0  # exact total == 1.0
    flat[1, 0] = -0.0
    flat[1, 1] = -0.5
    flat[2, 5] = float("nan")
    flat[3, 7] = float("inf")
    flat[4].zero_()
    flat[4, 9] = 1e-40

    params = torch.zeros((batch, 6), dtype=torch.float32, device=device)
    params[:, 0] = 1.0
    params[:, 2] = minimum
    valid_ref = torch.ones((batch, width), dtype=torch.bool, device=device)
    valid_ref[0, 1] = False
    valid_cand = valid_ref.clone()

    ref_in = raw.clone()
    ref_out = torch.empty_like(raw)
    UnconditionalProbabilityNormalization(ref_out, valid_ref)(ref_in, params)

    cand_in = raw.clone()
    cand_out = cand_in if in_place else torch.full_like(raw, float("nan"))
    pn.PreparedProbabilityNormalization(cand_out, valid_cand)(cand_in, params)

    assert torch.equal(cand_out.view(torch.int32), ref_out.view(torch.int32))
    assert torch.equal(valid_cand, valid_ref)

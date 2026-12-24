# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for speculation memory-profile knobs and draft_sampling NaN rejection."""

import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch

from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.speculation import (
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from hyperflare_recipes.components.vocabulary_sampling import PreparedVocabularyBlockVerification
from ignition.components.sampling import DeviceRequestState


def test_speculative_distribution_chunk_width_bounds_scratch_footprint():
    full = PreparedSpeculativeDistributions.scratch_layout(batch=1, width=8, vocab=131072)
    chunked = PreparedSpeculativeDistributions.scratch_layout(batch=1, width=8, vocab=131072, chunk_width=1)
    assert full["scores"][0] == (1, 8, 131072)
    assert chunked["scores"][0] == (1, 1, 131072)
    assert chunked["probabilities"][0] == (1, 8, 131072)
    assert chunked["packed_top_k"][0] == (1,)
    assert chunked["packed_top_p"][0] == (1,)
    with pytest.raises(ValueError, match="chunk_width"):
        PreparedSpeculativeDistributions.scratch_layout(batch=1, width=8, vocab=131072, chunk_width=0)


def test_stochastic_verification_inplace_mask_omits_safe_prob_copies():
    copied = PreparedStochasticVerification.scratch_layout(batch=2, width=4, vocab=64)
    inplace = PreparedStochasticVerification.scratch_layout(batch=2, width=4, vocab=64, inplace_mask=True)
    assert "safe_draft_probs" in copied and "safe_target_probs" in copied
    assert "safe_draft_probs" not in inplace and "safe_target_probs" not in inplace

    requests = DeviceRequestState.allocate("cpu", vocab_size=32, capacity=4)
    rng = SpeculativeRngState.allocate("cpu", capacity=4)
    verification = PreparedStochasticVerification(
        torch.full((2, 2, 32), 1.0 / 32),
        torch.zeros((2, 2), dtype=torch.int64),
        torch.full((2, 3, 32), 1.0 / 32),
        requests,
        torch.zeros(2, dtype=torch.int32),
        torch.zeros(2, dtype=torch.int64),
        torch.tensor([2], dtype=torch.int32),
        rng=rng,
        inplace_mask=True,
    )
    assert verification.probability_masks == ()
    assert verification.dummy is None


@pytest.mark.parametrize("vocab", [64, 70])
def test_stochastic_verification_cpu_block_scaled_reconstruction_is_non_aliasing(monkeypatch, vocab):
    """CPU block-scaled draft reconstruction matches reference and never aliases caller draft_probs."""
    from hyperflare_recipes.components import speculation as speculation_mod

    batch, width, scale_block = 2, 3, 32
    scale_blocks = (vocab + scale_block - 1) // scale_block
    torch.manual_seed(4100 + vocab)

    requests = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=4)
    requests.status[:batch] = 1
    requests.generation[:batch] = 1
    rng = SpeculativeRngState.allocate("cpu", capacity=4)
    rng.generation[:batch] = 1

    # Construct normalized block-scaled BF16 draft probabilities and FP32 block scales.
    raw = torch.rand((batch, width - 1, vocab), dtype=torch.float32) + 0.05
    raw = raw / raw.sum(dim=-1, keepdim=True)
    scales = torch.empty((batch, width - 1, scale_blocks), dtype=torch.float32)
    scaled_bf16 = torch.empty((batch, width - 1, vocab), dtype=torch.bfloat16)
    for blk in range(scale_blocks):
        lo = blk * scale_block
        hi = min(vocab, lo + scale_block)
        block_max = raw[..., lo:hi].amax(dim=-1, keepdim=True).clamp_min(1e-6)
        scales[..., blk] = block_max.squeeze(-1)
        scaled_bf16[..., lo:hi] = (raw[..., lo:hi] / block_max).to(torch.bfloat16)
    # Renormalize scales so reconstructed mass == 1.0 within tolerance.
    recon_ref = scaled_bf16.float() * scales.repeat_interleave(scale_block, dim=-1)[..., :vocab]
    scales = scales / recon_ref.sum(dim=-1, keepdim=True)
    recon_ref = scaled_bf16.float() * scales.repeat_interleave(scale_block, dim=-1)[..., :vocab]

    draft_ids = torch.zeros((batch, width - 1), dtype=torch.int64)
    target_probs = recon_ref.new_full((batch, width, vocab), 1.0 / vocab)
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.ones(batch, dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)

    captured_draft_probs: list[torch.Tensor] = []

    def _stub_verify_chain(draft_p, ids, target_p, indep, emitted, *, seed, offset):
        captured_draft_probs.append(draft_p.clone())
        emitted.fill_(width - 1)
        return torch.zeros((batch, width), dtype=torch.int64), indep, emitted

    monkeypatch.setattr(speculation_mod, "verify_chain", _stub_verify_chain)

    verification = PreparedStochasticVerification(
        scaled_bf16,
        draft_ids,
        target_probs,
        requests,
        slots,
        generations,
        live_rows,
        rng=rng,
        draft_block_scales=scales,
        draft_scale_block=scale_block,
    )
    verification._prepared = True
    bf16_before = scaled_bf16.clone()
    out_bf16 = verification()
    assert out_bf16.valid.all()
    assert torch.equal(scaled_bf16, bf16_before), "BF16 draft_probs mutated in place"
    assert torch.equal(captured_draft_probs[-1], recon_ref)

    # Even if a caller/future invariant changes draft_prob_dtype to FP32, the
    # in-place `.mul_` must copy first and leave caller storage untouched.
    fp32_caller = scaled_bf16.float().contiguous()
    fp32_before = fp32_caller.clone()
    assert not torch.equal(fp32_before, recon_ref), "scales must alter values so aliasing is observable"

    verification.draft_prob_dtype = torch.float32
    verification.draft_probs = fp32_caller
    out_fp32 = verification()
    assert out_fp32.valid.all()
    assert torch.equal(fp32_caller, fp32_before), (
        "FP32 draft_probs aliased and mutated in place"
    )
    assert torch.equal(captured_draft_probs[-1], recon_ref)


def test_stochastic_verification_cpu_block_scaled_guard_handles_meta_fake_and_aliasing(monkeypatch):
    """Block-scaled reconstruction guard survives meta/FakeTensor tracing and fails closed on aliasing."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components import speculation as speculation_mod

    batch, width, vocab, scale_block = 2, 3, 64, 32
    scale_blocks = vocab // scale_block

    def _stub_verify_chain(draft_p, ids, target_p, indep, emitted, *, seed, offset):
        return torch.zeros((batch, width), dtype=torch.int64, device=draft_p.device), indep, emitted

    monkeypatch.setattr(speculation_mod, "verify_chain", _stub_verify_chain)

    def _build_verification(device: str) -> PreparedStochasticVerification:
        requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=4)
        rng = SpeculativeRngState.allocate(device, capacity=4)
        return PreparedStochasticVerification(
            torch.empty((batch, width - 1, vocab), dtype=torch.bfloat16, device=device),
            torch.zeros((batch, width - 1), dtype=torch.int64, device=device),
            torch.empty((batch, width, vocab), dtype=torch.float32, device=device),
            requests,
            torch.zeros(batch, dtype=torch.int32, device=device),
            torch.ones(batch, dtype=torch.int64, device=device),
            torch.ones((1,), dtype=torch.int32, device=device),
            rng=rng,
            draft_block_scales=torch.ones((batch, width - 1, scale_blocks), dtype=torch.float32, device=device),
            draft_scale_block=scale_block,
        )

    # 1. Meta-device dry run must not false-positive on data_ptr() == 0.
    meta_ver = _build_verification("meta")
    meta_ver._prepared = True
    meta_out = meta_ver()
    assert meta_out.valid.device.type == "meta"

    # 2. FakeTensorMode dry run must neither warn on data_ptr() nor raise
    # (both with torch._subclasses.fake_tensor.is_fake and with FakeTensor fallback).
    with FakeTensorMode():
        fake_ver = _build_verification("cpu")
        fake_ver._prepared = True
        fake_out = fake_ver()
        assert fake_out.valid.shape == (batch,)

    from types import SimpleNamespace
    from torch._subclasses.fake_tensor import FakeTensor

    with monkeypatch.context() as mp:
        mp.setattr(speculation_mod, "_fake_tensor_mod", SimpleNamespace(FakeTensor=FakeTensor))
        with FakeTensorMode():
            fallback_ver = _build_verification("cpu")
            fallback_ver._prepared = True
            fallback_out = fallback_ver()
            assert fallback_out.valid.shape == (batch,)

    # 3. Real eager CPU tensors are not skipped and forced aliasing raises RuntimeError
    # (not stripped under python -O), including when _fake_tensor_mod is unavailable
    # (ImportError fallback).
    assert not speculation_mod._is_trace_or_fake_tensor(torch.zeros((1,), dtype=torch.float32))

    class _AliasingTensor(torch.Tensor):
        def to(self, *args, **kwargs):
            return self

    real_ver = _build_verification("cpu")
    real_ver._prepared = True
    real_ver.draft_prob_dtype = torch.float32
    real_ver.draft_probs = torch.full((batch, width - 1, vocab), 1.0 / vocab).as_subclass(_AliasingTensor)
    with pytest.raises(RuntimeError, match="aliased caller storage"):
        real_ver()

    with monkeypatch.context() as mp:
        mp.setattr(speculation_mod, "_fake_tensor_mod", None)
        assert not speculation_mod._is_trace_or_fake_tensor(torch.zeros((1,), dtype=torch.float32))
        meta_no_fake_ver = _build_verification("meta")
        meta_no_fake_ver._prepared = True
        assert meta_no_fake_ver().valid.device.type == "meta"
        with pytest.raises(RuntimeError, match="aliased caller storage"):
            real_ver()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA",
)
def test_draft_distribution_rejects_nan_logits():
    device = torch.device("cuda")
    vocab = 8192
    requests = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=4)
    requests.status[0] = 1
    requests.generation[0] = 1
    requests.top_k[0] = 16
    requests.parameters[0] = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0], device=device)

    logits = torch.zeros((1, 1, vocab), dtype=torch.float32, device=device)
    logits[0, 0, 5] = 2.0
    logits[0, 0, 5000] = float("nan")
    slots = torch.tensor([0], dtype=torch.int32, device=device)
    generations = torch.tensor([1], dtype=torch.int64, device=device)
    live_rows = torch.tensor([1], dtype=torch.int32, device=device)
    prefix = torch.zeros((1, 1), dtype=torch.int64, device=device)
    seed = torch.tensor([123], dtype=torch.int64, device=device)
    offset = torch.tensor([0], dtype=torch.int64, device=device)
    sampled = torch.zeros((1,), dtype=torch.int64, device=device)

    dist = PreparedDraftDistribution(
        logits, requests, slots, generations, live_rows, prefix,
        seed=seed, offset=offset, sampled=sampled,
    )
    dist.prepare()
    dist()
    assert not bool(dist.valid[0, 0].item()), "NaN draft logit must mark row invalid"

    dist_bound = PreparedDraftDistribution(
        torch.zeros_like(logits), requests, slots, generations, live_rows, prefix,
        seed=seed, offset=offset, sampled=sampled,
    )
    dist_bound.bind_logits(logits[:, 0].contiguous())
    dist_bound.prepare()
    dist_bound()
    assert not bool(dist_bound.valid[0, 0].item()), "NaN bound draft logit must mark row invalid"


def test_vocabulary_block_verification_scratch_allocates_five_partial_slots():
    batch, width, local, vocab = 2, 6, 512, 500
    requests = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=4)
    rng = SpeculativeRngState.allocate("cpu", capacity=4)
    bv = PreparedVocabularyBlockVerification(
        torch.zeros((batch, width - 1, local), dtype=torch.float32),
        torch.zeros((batch, width - 1), dtype=torch.int64),
        torch.full((batch, width, local), 1.0 / vocab, dtype=torch.float32),
        requests,
        torch.arange(batch, dtype=torch.int32),
        torch.ones(batch, dtype=torch.int64),
        torch.tensor([batch], dtype=torch.int32),
        start=0,
        runtime=None,
        session=None,
        coordinator=None,
        name="bv_partials",
        rng=rng,
        draft_valid=torch.ones((batch, width - 1), dtype=torch.bool),
        target_valid=torch.ones((batch, width), dtype=torch.bool),
    )
    assert tuple(bv.scratch["partials"].shape) == (batch, width, 5, 2)
    assert tuple(bv.scratch["residual_summary"].shape) == (batch * width, bv.summary_words)


_ZERO_RESIDUAL_INTERPRET_SCRIPT = r"""
import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.runtime.interpreter import TensorHandle

import hyperflare_recipes.components.markov_sampling as _ms
from hyperflare_recipes.components import vocabulary_sampling as vs
from hyperflare_recipes.components.speculation import TARGET_RNG_DOMAIN


def _interp_log1p(x, _semantic=None):
    return tl.tensor(TensorHandle(np.log1p(x.handle.data.astype(np.float32)), tl.float32), tl.float32)


libdevice.log1p = _interp_log1p
_ms.libdevice.log1p = _interp_log1p
vs._TARGET_DOMAIN = TARGET_RNG_DOMAIN


@triton.jit
def _probe_philox_draws(SeedPtr, BasePtr, OutDraws, DOMAIN: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    seed = tl.load(SeedPtr).to(tl.int64) ^ DOMAIN
    base = tl.load(BasePtr).to(tl.int64)
    counter = (base + idx.to(tl.int64)).to(tl.uint64)
    zero = tl.zeros((BLOCK,), dtype=tl.uint32)
    bits, _, _, _ = tl.philox(seed, counter.to(tl.uint32), (counter >> 32).to(tl.uint32), zero, zero)
    draw = (bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    tl.store(OutDraws + idx, draw)


def find_high_draw_offsets(seed_value: int, threshold: float, count: int) -> list[int]:
    block = 1024
    total = 256 * block
    seed_t = torch.tensor([seed_value], dtype=torch.int64)
    base_t = torch.empty((1,), dtype=torch.int64)
    draws = torch.empty((total,), dtype=torch.float32)
    found: list[int] = []
    base = 16
    for _ in range(8):
        base_t[0] = base
        _probe_philox_draws[(total // block,)](
            seed_t, base_t, draws, DOMAIN=TARGET_RNG_DOMAIN, BLOCK=block
        )
        hits = torch.nonzero(draws > threshold, as_tuple=False).view(-1).tolist()
        for h in hits:
            found.append(base + int(h))
            if len(found) >= count:
                return found
        base += total
    raise AssertionError(f"failed to find {count} draws above {threshold}; found {len(found)}")


def run_vp_block(
    p_full: torch.Tensor,
    q_full: torch.Tensor,
    drafts: torch.Tensor,
    *,
    world: int = 4,
    local: int = 32,
    block: int = 16,
    prob_d: int = -1,
    limits: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
    rng_offsets: torch.Tensor | None = None,
    partial_slots: int = 5,
    draft_valid: torch.Tensor | None = None,
    target_valid: torch.Tensor | None = None,
):
    batch, width, vocab = p_full.shape
    num_spec = width - 1
    prob_d_eff = num_spec if prob_d < 0 else prob_d
    blocks = triton.cdiv(local, block)
    pad_blocks = max(1, triton.next_power_of_2(blocks))
    words = max(vs.SUMMARY_WORDS, 4 * triton.next_power_of_2(width))
    positions_pad = triton.next_power_of_2(width)
    rank_pad = triton.next_power_of_2(world)
    pos_tile = min(width, 2)
    padded_vocab = world * local
    pad_cols = padded_vocab - vocab
    p_pad = torch.nn.functional.pad(p_full, (0, pad_cols), value=0.0) if pad_cols > 0 else p_full
    q_pad = torch.nn.functional.pad(q_full, (0, pad_cols), value=0.0) if pad_cols > 0 else q_full
    p_shards = [p_pad[:, :, r * local:(r + 1) * local].contiguous() for r in range(world)]
    q_shards = [q_pad[:, :, r * local:(r + 1) * local].contiguous() for r in range(world)]

    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.ones((batch,), dtype=torch.int64)
    live_rows = torch.tensor([batch], dtype=torch.int32)
    req_gen = torch.ones((batch,), dtype=torch.int64)
    status = torch.ones((batch,), dtype=torch.int32)
    seeds_t = torch.full((batch,), 1337, dtype=torch.int64) if seeds is None else seeds
    rng_gen = torch.ones((batch,), dtype=torch.int64)
    rng_off = torch.zeros((batch,), dtype=torch.int64) if rng_offsets is None else rng_offsets
    d_valid = torch.ones((batch, num_spec), dtype=torch.bool) if draft_valid is None else draft_valid
    t_valid = torch.ones((batch, width), dtype=torch.bool) if target_valid is None else target_valid
    has_limits = limits is not None
    dummy_i32 = torch.zeros((1,), dtype=torch.int32)
    dummy_f32 = torch.zeros((1,), dtype=torch.float32)
    lim_arg = limits if has_limits else dummy_i32

    sel_summaries = []
    for r in range(world):
        v_off = torch.tensor([r * local], dtype=torch.int32)
        partials = torch.full((batch, width, partial_slots, blocks), float("nan"), dtype=torch.float32)
        q_arg = p_shards[r] if prob_d_eff == 0 else q_shards[r]
        vs._distribution_masses[(blocks, batch * width)](
            p_shards[r], q_arg, partials, lim_arg,
            LOCAL=local, WIDTH=width, BLOCKS=blocks, BLOCK=block,
            HAS_LIMITS=has_limits, PROBABILISTIC_DRAFTS=prob_d_eff, PARTIAL_SLOTS=partial_slots,
        )
        sel_sum = torch.full((batch, words), float("nan"), dtype=torch.float32)
        vs._selected_records[(batch,)](
            v_off, p_shards[r], q_arg, drafts, partials, dummy_f32, dummy_f32, sel_sum,
            lim_arg, dummy_i32, dummy_i32,
            LOCAL=local, WIDTH=width, BLOCKS=blocks, PAD=pad_blocks, WORDS=words,
            PRECOMPUTED_MASSES=False, HAS_LIMITS=has_limits, HAS_INDICES=False,
            PROBABILISTIC_DRAFTS=prob_d_eff, VOCAB=vocab, PARTIAL_SLOTS=partial_slots,
        )
        sel_summaries.append(sel_sum)
    selected_gathered = torch.stack(sel_summaries, dim=1).contiguous()

    res_summaries = []
    for r in range(world):
        v_off = torch.tensor([r * local], dtype=torch.int32)
        corr_partials = torch.full((batch * width, partial_slots, blocks), float("nan"), dtype=torch.float32)
        q_arg = p_shards[r] if prob_d_eff == 0 else q_shards[r]
        vs._correction_tiles[(blocks, batch, triton.cdiv(width, pos_tile))](
            v_off, p_shards[r], q_arg, selected_gathered, corr_partials, lim_arg,
            seeds_t, rng_gen, rng_off, slots, generations, dummy_i32, dummy_i32, drafts,
            CAPACITY=batch, LOCAL=local, VOCAB=vocab, WIDTH=width, POS_PAD=pos_tile,
            WORLD=world, RANK_PAD=rank_pad, BLOCKS=blocks, BLOCK=block,
            HAS_LIMITS=has_limits, WORDS=words, HAS_INDICES=False,
            PROBABILISTIC_DRAFTS=prob_d_eff, PARTIAL_SLOTS=partial_slots,
        )
        res_sum = torch.full((batch * width, words), float("nan"), dtype=torch.float32)
        vs._correction_records[(batch * width,)](
            corr_partials, res_sum,
            BLOCKS=blocks, PAD=pad_blocks, WORDS=words, PARTIAL_SLOTS=partial_slots,
        )
        res_summaries.append(res_sum)
    residual_gathered = torch.stack(res_summaries, dim=1).contiguous()

    out_tokens = torch.full((batch, width), -1, dtype=torch.int64)
    out_count = torch.zeros((batch,), dtype=torch.int32)
    out_accepted = torch.zeros((batch,), dtype=torch.int32)
    out_offered = torch.zeros((batch,), dtype=torch.int32)
    out_valid = torch.zeros((batch,), dtype=torch.bool)
    out_inc = torch.zeros((batch,), dtype=torch.int64)
    out_surv = torch.full((batch, num_spec), -1.0, dtype=torch.float32)
    draw_res = 4 * ((width + 1 + 3) // 4)
    vs._complete_block[(batch,)](
        selected_gathered, residual_gathered, drafts, d_valid, t_valid, lim_arg,
        slots, generations, live_rows, req_gen, status, seeds_t, rng_gen, rng_off,
        out_tokens, out_count, out_accepted, out_offered, out_valid, out_inc, out_surv,
        WIDTH=width, WORLD=world, RANK_PAD=rank_pad, CAPACITY=batch, BATCH=batch,
        VOCAB=vocab, RUNNING=1, RESERVATION=draw_res, HAS_LIMITS=has_limits,
        WORDS=words, SURVIVAL=num_spec, POSITIONS=positions_pad,
    )
    return out_tokens, out_count, out_accepted, out_offered, out_valid, out_surv, residual_gathered


VOCAB = 125  # Non-divisible across WORLD=4, LOCAL=32, BLOCK=16 (2 tiles/rank).
hi_offsets = find_high_draw_offsets(1337, 1.0 - 5e-5, count=16)

# Case 1: Sharp FP32 zero-residual rejection at step == limit - 2 (both dense Q and point-mass SA tail).
for prob_d in (1, 0):
    p = torch.zeros((1, 2, VOCAB), dtype=torch.float32)
    p[0, 0, 99] = 1.0 - 8e-5  # Rank 3, valid within 1e-4 mass tolerance
    p[0, 1, 7] = 1.0
    q = torch.zeros((1, max(prob_d, 1), VOCAB), dtype=torch.float32)
    if prob_d > 0:
        q[0, 0, 99] = 1.0
    drafts = torch.tensor([[99]], dtype=torch.int64)
    off = torch.tensor([hi_offsets[0]], dtype=torch.int64)
    tok5, cnt5, acc5, _, val5, _, res5 = run_vp_block(p, q, drafts, prob_d=prob_d, rng_offsets=off, partial_slots=5)
    assert val5.tolist() == [True], f"case 1 (prob_d={prob_d}) must stay valid"
    assert acc5.tolist() == [0], f"case 1 (prob_d={prob_d}) expected rejecting draw"
    assert cnt5.tolist() == [1]
    assert tok5[0, 0].item() == 99 and tok5[0, 1].item() == -1
    assert torch.isfinite(res5[:, :, 0]).all()
    # Contrast: legacy 3-slot partials without target fallback fail closed on the exact same draw.
    _, _, _, _, val3, _, _ = run_vp_block(p, q, drafts, prob_d=prob_d, rng_offsets=off, partial_slots=3)
    assert val3.tolist() == [False], "legacy 3-slot control must reproduce pre-fix invalidation"

# Case 2: Consecutive sharp steps (WIDTH=6) where Residual[s+1].mass == 0 forces h_0..h_3 == 0.0
# and step 4 rejects, landing accepted == 0 with Residual[0].mass == 0.
p2 = torch.zeros((1, 6, VOCAB), dtype=torch.float32)
q2 = torch.zeros((1, 5, VOCAB), dtype=torch.float32)
sharp_tokens = [17, 51, 88, 120, 42, 9]
for s in range(5):
    p2[0, s, sharp_tokens[s]] = 1.0 - 1.5e-5
    q2[0, s, sharp_tokens[s]] = 1.0
p2[0, 5, sharp_tokens[5]] = 1.0
drafts2 = torch.tensor([sharp_tokens[:5]], dtype=torch.int64)
off2 = torch.tensor([hi_offsets[0] - 4], dtype=torch.int64)
tok2, cnt2, acc2, _, val2, _, _ = run_vp_block(p2, q2, drafts2, rng_offsets=off2, partial_slots=5)
assert val2.tolist() == [True], "case 2 consecutive sharp steps must stay valid"
assert acc2.tolist() == [0], f"case 2 expected accepted=0, got {acc2.tolist()}"
assert cnt2.tolist() == [1]
assert tok2[0, 0].item() == sharp_tokens[0]

# Case 3: Grammar-safety counterexample — draft proposes forbidden token B (p(B) == 0)
# while p(A) == q(A) == 1 - 1e-5 so residual is identically zero everywhere.
p3 = torch.zeros((1, 2, VOCAB), dtype=torch.float32)
q3 = torch.zeros((1, 1, VOCAB), dtype=torch.float32)
token_a, token_b = 73, 5  # A on rank 2, B on rank 0
p3[0, 0, token_a] = 1.0 - 1e-5
p3[0, 1, 11] = 1.0
q3[0, 0, token_a] = 1.0 - 1e-5
q3[0, 0, token_b] = 1e-5
drafts3 = torch.tensor([[token_b]], dtype=torch.int64)
tok3, cnt3, acc3, _, val3, _, _ = run_vp_block(p3, q3, drafts3, partial_slots=5)
assert val3.tolist() == [True], "case 3 forbidden-draft zero-residual must stay valid"
assert acc3.tolist() == [0], "forbidden draft token B must be rejected"
assert cnt3.tolist() == [1]
assert tok3[0, 0].item() == token_a, f"must emit allowed token {token_a}, never forbidden {token_b}"

# Case 4: Multi-token cross-rank target distribution with zero residual (p(A)=0.5-4e-5 on rank 0,
# p(B)=0.5 on rank 3; q(A)=q(B)=0.5) draws across shards strictly from {A, B}.
batch4 = len(hi_offsets)
p4 = torch.zeros((batch4, 2, VOCAB), dtype=torch.float32)
q4 = torch.zeros((batch4, 1, VOCAB), dtype=torch.float32)
tok_left, tok_right = 12, 118  # rank 0 and rank 3
p4[:, 0, tok_left] = 0.5 - 4e-5
p4[:, 0, tok_right] = 0.5
p4[:, 1, 3] = 1.0
q4[:, 0, tok_left] = 0.5
q4[:, 0, tok_right] = 0.5
drafts4 = torch.full((batch4, 1), tok_left, dtype=torch.int64)
off4 = torch.tensor(hi_offsets, dtype=torch.int64)
tok4, cnt4, acc4, _, val4, _, _ = run_vp_block(p4, q4, drafts4, rng_offsets=off4, partial_slots=5)
assert val4.all(), "case 4 multi-token zero-residual must stay valid"
assert (acc4 == 0).all() and (cnt4 == 1).all()
emitted4 = set(tok4[:, 0].tolist())
assert emitted4.issubset({tok_left, tok_right}), f"unexpected tokens: {emitted4}"
assert emitted4 == {tok_left, tok_right}, f"cross-rank fallback must sample both shards, got {emitted4}"

# Case 5: Normal positive-residual path is bit-for-bit identical between PARTIAL_SLOTS=5 and 3,
# including truncated HAS_LIMITS=True rows with NaN-poisoned partials.
torch.manual_seed(2516)
p5 = torch.rand((4, 6, VOCAB), dtype=torch.float32) + 0.05
p5 = p5 / p5.sum(dim=-1, keepdim=True)
q5 = torch.rand((4, 5, VOCAB), dtype=torch.float32) + 0.05
q5 = q5 / q5.sum(dim=-1, keepdim=True)
drafts5 = torch.randint(0, VOCAB, (4, 5), dtype=torch.int64)
limits5 = torch.tensor([6, 2, 4, 1], dtype=torch.int32)
out5_new = run_vp_block(p5, q5, drafts5, limits=limits5, partial_slots=5)
out5_old = run_vp_block(p5, q5, drafts5, limits=limits5, partial_slots=3)
for idx in range(6):
    assert torch.equal(out5_new[idx], out5_old[idx]), f"positive-residual output {idx} diverged"
assert torch.isfinite(out5_new[6][:, :, 0]).all()

# Case 6: Fail-closed controls — all-zero target distribution and synthetic zero-initialized residual.
p6 = torch.zeros((1, 2, VOCAB), dtype=torch.float32)
q6 = torch.zeros((1, 1, VOCAB), dtype=torch.float32)
q6[0, 0, 10] = 1.0
drafts6 = torch.tensor([[10]], dtype=torch.int64)
tok6, _, _, _, val6, _, _ = run_vp_block(p6, q6, drafts6, partial_slots=5)
assert val6.tolist() == [False] and (tok6 == -1).all()

words = vs.SUMMARY_WORDS
sel_syn = torch.zeros((1, 1, words), dtype=torch.float32)
sel_syn[0, 0, 0] = 1.0 - 8e-5
sel_syn[0, 0, words // 4] = 1.0
sel_syn[0, 0, 2 * (words // 4)] = 1.0 - 8e-5
sel_syn[0, 0, 2 * (words // 4) + 1] = 1.0
sel_syn[0, 0, 3 * (words // 4)] = 1.0
res_syn = torch.zeros((1, 2, 1, words), dtype=torch.float32)
res_syn[0, 0, 0, 1] = -float("inf")  # words 3..5 left zero (has_target == 0)
res_syn[0, 1, 0, 1] = 0.0
res_syn[0, 1, 0, 2] = 7.0
out_tok = torch.full((1, 2), -1, dtype=torch.int64)
out_cnt = torch.zeros((1,), dtype=torch.int32)
out_acc = torch.zeros((1,), dtype=torch.int32)
out_off = torch.zeros((1,), dtype=torch.int32)
out_val = torch.zeros((1,), dtype=torch.bool)
out_inc = torch.zeros((1,), dtype=torch.int64)
out_sur = torch.full((1, 1), -1.0, dtype=torch.float32)
vs._complete_block[(1,)](
    sel_syn, res_syn.view(2, 1, words), torch.tensor([[10]], dtype=torch.int64),
    torch.ones((1, 1), dtype=torch.bool), torch.ones((1, 2), dtype=torch.bool),
    torch.tensor([2], dtype=torch.int32), torch.tensor([0], dtype=torch.int32),
    torch.tensor([1], dtype=torch.int64), torch.tensor([1], dtype=torch.int32),
    torch.tensor([1], dtype=torch.int64), torch.tensor([1], dtype=torch.int32),
    torch.tensor([1337], dtype=torch.int64), torch.tensor([1], dtype=torch.int64),
    torch.tensor([hi_offsets[0]], dtype=torch.int64),
    out_tok, out_cnt, out_acc, out_off, out_val, out_inc, out_sur,
    WIDTH=2, WORLD=1, RANK_PAD=1, CAPACITY=1, BATCH=1, VOCAB=VOCAB,
    RUNNING=1, RESERVATION=4, HAS_LIMITS=True, WORDS=words, SURVIVAL=1, POSITIONS=2,
)
assert out_val.tolist() == [False] and (out_tok == -1).all()

print("ALL ZERO-RESIDUAL FALLBACK TESTS PASSED")
"""


def test_vocabulary_block_verification_zero_residual_target_fallback():
    """Verify FP32 zero-residual rejection falls back to target Gumbel-Max without invalidation."""
    repo_root = str(Path(__file__).resolve().parents[2])
    existing_pp = os.environ.get("PYTHONPATH", "")
    py_path = f"{repo_root}:{existing_pp}" if existing_pp else repo_root
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": py_path}
    res = subprocess.run(
        [sys.executable, "-c", _ZERO_RESIDUAL_INTERPRET_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "ALL ZERO-RESIDUAL FALLBACK TESTS PASSED" in res.stdout

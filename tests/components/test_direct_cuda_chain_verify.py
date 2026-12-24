# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Contracts and CUDA parity tests for direct Triton speculative chain verification."""

from __future__ import annotations

import importlib.util
import os
import struct

import pytest
import torch

from hyperflare_recipes.components.speculation import (
    PreparedStochasticVerification,
    SpeculativeRngState,
    TARGET_RNG_DOMAIN,
    _curand_philox_uniform_at,
)
from ignition.components.sampling import DeviceRequestState, RequestAdmission

_REQUIRES_CUDA = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned CUDA device",
)
_REQUIRES_FLASHINFER_ORACLE = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or importlib.util.find_spec("tvm_ffi") is None,
    reason="requires FLARE_RUN_CUDA_TESTS=1, CUDA device, and tvm_ffi for FlashInfer verify_chain",
)


def _philox4x32_10_cpu(seed: int, offset: int, draw_idx: int) -> float:
    import struct

    mask32 = 0xFFFFFFFF
    mask64 = 0xFFFFFFFFFFFFFFFF
    seed_u64 = seed & mask64
    off_u64 = offset & mask64
    total = (off_u64 + draw_idx) & mask64
    carry = 1 if total < off_u64 else 0
    block = total >> 2
    c0 = block & mask32
    c1 = ((block >> 32) & mask32) | (carry << 30)
    c2 = 0
    c3 = 0
    k0 = seed_u64 & mask32
    k1 = (seed_u64 >> 32) & mask32
    for _ in range(10):
        p0 = 0xD2511F53 * c0
        p1 = 0xCD9E8D57 * c2
        c0 = ((p1 >> 32) ^ c1 ^ k0) & mask32
        c1 = p1 & mask32
        c2 = ((p0 >> 32) ^ c3 ^ k1) & mask32
        c3 = p0 & mask32
        k0 = (k0 + 0x9E3779B9) & mask32
        k1 = (k1 + 0xBB67AE85) & mask32
    word = (c0, c1, c2, c3)[total & 3]
    wf = struct.unpack("<f", struct.pack("<f", float(word)))[0]
    val = wf * (2.0**-32) + (2.0**-33)
    return struct.unpack("<f", struct.pack("<f", val))[0]


def _make_state(device: torch.device, batch: int, vocab: int, seeds: list[int], gen: int = 7):
    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=batch)
    for row, seed in enumerate(seeds):
        state.admit(
            row,
            RequestAdmission(generation=gen, seed=seed, max_new_tokens=32, eos_token_ids=(), top_k=-1),
            [0],
        )
    return state


def test_scratch_layout_direct_cuda_omits_safe_probability_buffers():
    batch, width, vocab = 128, 8, 129280
    direct = PreparedStochasticVerification.scratch_layout(
        batch, width, vocab, compact_target=True, direct_cuda=True, compact_rows=256
    )
    assert "safe_draft_probs" not in direct
    assert "safe_target_probs" not in direct
    assert set(direct) == {
        "safe_ids",
        "seed_bits",
        "offset",
        "independent_accepted",
        "emitted_drafts",
        "pos_buf",
        "u_buf",
        "tile_sums",
        "tile_last",
        "compact_used",
    }
    direct_dense = PreparedStochasticVerification.scratch_layout(
        batch, width, vocab, compact_target=False, direct_cuda=True
    )
    assert "compact_used" not in direct_dense
    assert {"pos_buf", "u_buf", "tile_sums", "tile_last"} <= set(direct_dense)
    legacy_compact = PreparedStochasticVerification.scratch_layout(
        batch, width, vocab, consume_inputs=True, compact_target=True
    )
    assert "safe_draft_probs" not in legacy_compact
    assert legacy_compact["safe_target_probs"] == ((batch, width, vocab), torch.float32)


@_REQUIRES_CUDA
def test_direct_cuda_layout_readonly_and_subclass_opt_out():
    class _Subclass(PreparedStochasticVerification):
        pass

    dev = torch.device("cuda:0")
    batch, width, vocab, compact_rows = 4, 4, 64, 9
    state = _make_state(dev, batch, vocab, [11, 22, 33, 44])
    rng = SpeculativeRngState.allocate(dev, capacity=batch)
    draft = torch.full((batch, width - 1, vocab), 1.0 / vocab, device=dev)
    target = torch.full((compact_rows, vocab), 1.0 / vocab, device=dev)
    ids = torch.zeros((batch, width - 1), dtype=torch.int64, device=dev)
    slots = torch.arange(batch, dtype=torch.int32, device=dev)
    gens = torch.full((batch,), 7, dtype=torch.int64, device=dev)
    live = torch.tensor([batch], dtype=torch.int32, device=dev)
    limits = torch.tensor([4, 2, 2, 1], dtype=torch.int32, device=dev)
    sample_indices = torch.full((batch, width), -1, dtype=torch.int64, device=dev)
    cursor = 0
    for r in range(batch):
        for c in range(int(limits[r])):
            sample_indices[r, c] = cursor
            cursor += 1
    draft_orig = draft.clone()
    target_orig = target.clone()
    op = PreparedStochasticVerification(
        draft, ids, target, state, slots, gens, live, rng=rng,
        token_limits=limits, sample_indices=sample_indices.view(-1), sample_limits=limits,
    )
    assert op._direct_cuda is True
    assert op.probability_masks == ()
    assert op.dummy is None
    assert "safe_draft_probs" not in op.layout
    assert "safe_target_probs" not in op.layout
    op.prepare()
    # Strictly read-only even when consume_inputs=True.
    scratch = {k: torch.empty(s, dtype=dt, device=dev) for k, (s, dt) in op.layout.items()}
    op.run(
        scratch, draft, target, torch.ones((batch, width), dtype=torch.bool, device=dev),
        consume_inputs=True,
    )
    assert torch.equal(draft, draft_orig)
    assert torch.equal(target, target_orig)

    sub = _Subclass(
        draft, ids, target, state, slots, gens, live, rng=rng,
        token_limits=limits, sample_indices=sample_indices.view(-1), sample_limits=limits,
    )
    assert sub._direct_cuda is False
    assert "safe_draft_probs" in sub.layout
    assert "safe_target_probs" in sub.layout


@_REQUIRES_CUDA
@pytest.mark.parametrize("width", [1, 2, 4, 8])
@pytest.mark.parametrize("vocab", [1, 17, 256, 4096, 4097, 8200])
@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("functional", [False, True])
@pytest.mark.parametrize("custom_dummy", [False, True])
@torch.no_grad()
def test_direct_cuda_compact_matches_dense(
    width: int, vocab: int, limited: bool, functional: bool, custom_dummy: bool
):
    if functional and custom_dummy:
        pytest.skip("functional() clears custom dummy to default one-hot token 0")
    dev = torch.device("cuda:0")
    batch = 6
    seeds = [0, 1, 101, 2**61 + 7, 2**62 + 99, 777]
    state = _make_state(dev, batch, vocab, seeds)
    rng = SpeculativeRngState.allocate(dev, capacity=batch)
    rng.generation.copy_(torch.tensor([7, 7, 7, 7, 9, 7], dtype=torch.int64, device=dev))
    rng.target_offset.copy_(torch.tensor([0, 1, 2, 3, 19, 12], dtype=torch.int64, device=dev))

    g = torch.Generator(device=dev).manual_seed(1000 + width * 31 + vocab)
    draft = torch.zeros((batch, width - 1, vocab), dtype=torch.float32, device=dev)
    dense_target = torch.zeros((batch, width, vocab), dtype=torch.float32, device=dev)
    support = min(vocab, 5)
    for b in range(batch):
        for c in range(width - 1):
            idx = torch.randperm(vocab, generator=g, device=dev)[:support]
            vals = torch.rand((support,), generator=g, device=dev) + 0.05
            draft[b, c, idx] = vals / vals.sum()
        for c in range(width):
            idx = torch.randperm(vocab, generator=g, device=dev)[:support]
            vals = torch.rand((support,), generator=g, device=dev) + 0.05
            dense_target[b, c, idx] = vals / vals.sum()
    if width > 1 and vocab >= 2:
        # Row 0: exact acceptance across all draft columns; row 1: guaranteed reject at col 0.
        draft[0].zero_()
        draft[0, :, 1 % vocab] = 1.0
        dense_target[0].zero_()
        dense_target[0, :, 1 % vocab] = 1.0
        draft[1, 0].zero_()
        draft[1, 0, 0] = 1.0
        dense_target[1, 0].zero_()
        dense_target[1, 0, vocab - 1] = 1.0
    # Row 2: invalid active target probability (NaN).
    dense_target[2, 0, 0] = float("nan")

    if limited:
        limits = torch.tensor(
            [width, max(1, min(width, 2)), width, 1, width, max(1, width - 1)],
            dtype=torch.int32,
            device=dev,
        )
        for b in range(batch):
            lim = int(limits[b])
            if lim - 1 < width - 1:
                draft[b, lim - 1 :, 0] = float("nan")
            if lim < width:
                dense_target[b, lim:, 0] = float("inf")
    else:
        limits = None

    # Pack active target rows in reversed order to verify indirect gather indexing.
    active_coords = []
    for b in range(batch):
        lim = int(limits[b]) if limited else width
        for c in range(lim):
            active_coords.append((b, c))
    active_coords.reverse()
    compact_rows = max(1, len(active_coords))
    compact_target = torch.full((compact_rows, vocab), float("nan"), dtype=torch.float32, device=dev)
    sample_indices = torch.full((batch, width), -1, dtype=torch.int64, device=dev)
    sample_limits = torch.full((batch,), width, dtype=torch.int32, device=dev)
    if limited:
        sample_limits.copy_(limits)
    for slot_idx, (b, c) in enumerate(active_coords):
        compact_target[slot_idx].copy_(dense_target[b, c])
        sample_indices[b, c] = slot_idx

    ids = torch.zeros((batch, width - 1), dtype=torch.int64, device=dev)
    if width > 1:
        ids.copy_(torch.randint(0, vocab, (batch, width - 1), generator=g, device=dev))
        ids[0].fill_(1 % vocab)
        ids[1, 0] = 0
    slots = torch.arange(batch, dtype=torch.int32, device=dev)
    gens = torch.tensor([7, 7, 7, 7, 7, 7], dtype=torch.int64, device=dev)
    live = torch.tensor([batch - 1], dtype=torch.int32, device=dev)  # row 5 inactive
    dummy = None
    if custom_dummy:
        dummy = torch.zeros((vocab,), dtype=torch.float32, device=dev)
        dummy[vocab - 1] = 1.0  # dummy[0] == 0 whenever vocab > 1

    dense_op = PreparedStochasticVerification(
        draft.clone(), ids.clone(), dense_target.clone(), state, slots, gens, live,
        rng=rng, token_limits=limits, dummy=dummy,
    )
    compact_op = PreparedStochasticVerification(
        draft.clone(), ids.clone(), compact_target.clone(), state, slots, gens, live,
        rng=rng, token_limits=limits, dummy=dummy,
        sample_indices=sample_indices.view(-1), sample_limits=sample_limits,
    )
    dense_op.prepare()
    compact_op.prepare()

    d_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=dev)
    t_valid = torch.ones((batch, width), dtype=torch.bool, device=dev)
    if functional:
        dense_op.functional()
        compact_op.functional()
        d_scratch = {k: torch.empty(s, dtype=dt, device=dev) for k, (s, dt) in dense_op.layout.items()}
        c_scratch = {k: torch.empty(s, dtype=dt, device=dev) for k, (s, dt) in compact_op.layout.items()}
        d_out = dense_op.run(d_scratch, draft, dense_target, t_valid, drafts=ids, draft_valid=d_valid, consume_inputs=True)
        c_out = compact_op.run(c_scratch, draft, compact_target, t_valid, drafts=ids, draft_valid=d_valid, consume_inputs=True,
                               sample_indices=sample_indices.view(-1), sample_limits=sample_limits)
        d_ind, c_ind = d_scratch["independent_accepted"], c_scratch["independent_accepted"]
        d_emit, c_emit = d_scratch["emitted_drafts"], c_scratch["emitted_drafts"]
    else:
        d_out = dense_op()
        c_out = compact_op()
        d_ind, c_ind = dense_op.independent_accepted, compact_op.independent_accepted
        d_emit, c_emit = dense_op.emitted_drafts, compact_op.emitted_drafts

    for field in ("token_ids", "proposed_count", "accepted_drafts", "offered_drafts", "valid", "rng_increment", "survival"):
        assert torch.equal(getattr(d_out, field), getattr(c_out, field)), f"mismatch on {field}"
    assert torch.equal(d_ind, c_ind)
    assert torch.equal(d_emit, c_emit)
    assert d_out.valid.cpu().tolist() == [True, True, False, True, True, False]
    assert d_out.token_ids[2].eq(-1).all()
    assert d_out.token_ids[5].eq(-1).all()
    assert d_out.survival[2].eq(-1.0).all()
    assert d_out.proposed_count[2].item() == 0
    assert d_out.rng_increment[2].item() == 0
    if width > 1 and vocab >= 2:
        assert d_out.accepted_drafts[0].item() == width - 1
        assert d_out.token_ids[0].cpu().tolist() == [1] * width
        assert d_out.accepted_drafts[1].item() == 0
        assert d_out.token_ids[1, 0].item() == vocab - 1
        assert d_out.token_ids[1, 1:].eq(-1).all()
        assert d_out.survival[0].eq(1.0).all()
        assert d_out.survival[1].eq(0.0).all()
        expected_invalid_acc = 0 if (custom_dummy and vocab > 1) else (width - 1)
        assert d_ind[2].item() == expected_invalid_acc
        assert d_emit[2].item() == expected_invalid_acc


@_REQUIRES_CUDA
@torch.no_grad()
def test_direct_cuda_philox_wraparound_and_all_zero_residual():
    import triton
    import triton.language as tl

    @triton.jit
    def _sample_u(Seeds, Offsets, Out, COUNT: tl.constexpr):
        bx = tl.program_id(0)
        s = tl.load(Seeds + bx).to(tl.uint64)
        o = tl.load(Offsets + bx).to(tl.uint64)
        for i in range(COUNT):
            tl.store(Out + bx * COUNT + i, _curand_philox_uniform_at(s, o, i))

    dev = torch.device("cuda:0")
    seed_vals = [0, 1, -1, -(1 << 63), (1 << 63) - 1, 0x123456789ABCDEF]
    off_vals = [0, 1, 2, 3, -1, -2]
    seeds = torch.tensor(seed_vals, dtype=torch.int64, device=dev)
    offs = torch.tensor(off_vals, dtype=torch.int64, device=dev)
    out = torch.empty((len(seed_vals), 12), dtype=torch.float32, device=dev)
    _sample_u[(len(seed_vals),)](seeds, offs, out, COUNT=12, enable_fp_fusion=False)
    for r, (s, o) in enumerate(zip(seed_vals, off_vals)):
        for c in range(12):
            assert out[r, c].item() == _philox4x32_10_cpu(s, o, c)

    # Identical draft/target with p[draft_id] == q[draft_id] == 0 yields all-zero residual -> token -1.
    vocab, width = 32, 3
    state = _make_state(dev, 1, vocab, [42])
    rng = SpeculativeRngState.allocate(dev, capacity=1)
    draft = torch.zeros((1, width - 1, vocab), dtype=torch.float32, device=dev)
    target = torch.zeros((1, width, vocab), dtype=torch.float32, device=dev)
    draft[0, :, 5] = 1.0
    target[0, :, 5] = 1.0
    ids = torch.zeros((1, width - 1), dtype=torch.int64, device=dev)
    slots = torch.zeros((1,), dtype=torch.int32, device=dev)
    gens = torch.tensor([7], dtype=torch.int64, device=dev)
    live = torch.tensor([1], dtype=torch.int32, device=dev)
    op = PreparedStochasticVerification(draft, ids, target, state, slots, gens, live, rng=rng)
    op.prepare()
    assert op.output.valid.item() is True
    assert op.output.token_ids[0].cpu().tolist() == [-1, -1, -1]


@_REQUIRES_CUDA
@torch.no_grad()
def test_direct_cuda_slot_invariance_cudagraph_and_compile():
    dev = torch.device("cuda:0")
    batch, width, vocab, compact_rows = 4, 8, 5000, 20
    seeds = [101, 202, 303, 404]
    state = _make_state(dev, batch, vocab, seeds)
    rng = SpeculativeRngState.allocate(dev, capacity=batch)
    rng.generation.fill_(7)
    rng.target_offset.fill_(20)
    g = torch.Generator(device=dev).manual_seed(99)
    draft = torch.softmax(torch.randn((batch, width - 1, vocab), generator=g, device=dev) * 4.0, dim=-1)
    compact = torch.softmax(torch.randn((compact_rows, vocab), generator=g, device=dev) * 4.0, dim=-1)
    limits = torch.tensor([6, 4, 5, 5], dtype=torch.int32, device=dev)
    si = torch.full((batch, width), -1, dtype=torch.int64, device=dev)
    cur = 0
    for b in range(batch):
        for c in range(int(limits[b])):
            si[b, c] = cur
            cur += 1
    ids = draft.argmax(dim=-1)
    slots = torch.arange(batch, dtype=torch.int32, device=dev)
    gens = torch.full((batch,), 7, dtype=torch.int64, device=dev)
    live = torch.tensor([batch], dtype=torch.int32, device=dev)

    op = PreparedStochasticVerification(
        draft, ids, compact, state, slots, gens, live, rng=rng,
        token_limits=limits, sample_indices=si.view(-1), sample_limits=limits,
    )
    op.prepare()
    eager_tokens = op.output.token_ids.clone()
    eager_seed = op.seed_bits.clone()
    assert torch.equal(eager_seed, state.seed.view(torch.int64)[slots.long()] ^ TARGET_RNG_DOMAIN)

    # Single-row slot invariance for lane 2.
    lane_si = torch.full((width,), -1, dtype=torch.int64, device=dev)
    lane_si[: int(limits[2])] = torch.arange(int(limits[2]), device=dev, dtype=torch.int64)
    one_compact = compact[si[2, : int(limits[2])]].contiguous()
    one_op = PreparedStochasticVerification(
        draft[2:3].contiguous(), ids[2:3].contiguous(), one_compact, state,
        slots[2:3].contiguous(), gens[2:3].contiguous(), torch.ones((1,), dtype=torch.int32, device=dev),
        rng=rng, token_limits=limits[2:3].contiguous(), sample_indices=lane_si, sample_limits=limits[2:3].contiguous(),
    )
    one_op.prepare()
    assert torch.equal(one_op.output.token_ids[0], eager_tokens[2])
    assert one_op.independent_accepted[0].item() == op.independent_accepted[2].item()
    assert torch.equal(one_op.output.survival[0], op.output.survival[2])

    # Non-contiguous draft rejection.
    scratch = {k: torch.empty(s, dtype=dt, device=dev) for k, (s, dt) in op.layout.items()}
    with pytest.raises(ValueError, match="draft_probs"):
        op.run(scratch, draft.transpose(1, 2), compact, torch.ones((batch, width), dtype=torch.bool, device=dev))

    # CUDA graph replay + torch.compile functional parity.
    op.functional()
    t_valid = torch.ones((batch, width), dtype=torch.bool, device=dev)
    d_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=dev)
    out_tok = torch.empty_like(eager_tokens)

    def _fn():
        res = op.run(
            scratch, draft, compact, t_valid, drafts=ids, draft_valid=d_valid,
            consume_inputs=True, sample_indices=si.view(-1), sample_limits=limits,
        )
        out_tok.copy_(res.token_ids)

    torch._dynamo.reset()
    compiled = torch.compile(_fn, backend="inductor", dynamic=False)
    compiled()
    torch.cuda.synchronize()
    assert torch.equal(out_tok, eager_tokens)

    out_tok.fill_(-9)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _fn()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_tok, eager_tokens)


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _make_sparse_rejection_case(dev: torch.device, width: int, vocab: int = 257):
    batch = 4
    seeds = [17, 4099, 2**48 + 31, 999]
    offsets = [0, 5, 13, 2]
    state = _make_state(dev, batch, vocab, seeds, gen=7)
    rng = SpeculativeRngState.allocate(dev, capacity=batch)
    rng.generation.fill_(7)
    rng.target_offset.copy_(torch.tensor(offsets, dtype=torch.int64, device=dev))
    draft = torch.zeros((batch, width - 1, vocab), dtype=torch.float32, device=dev)
    target = torch.zeros((batch, width, vocab), dtype=torch.float32, device=dev)
    ids = torch.zeros((batch, width - 1), dtype=torch.int64, device=dev)
    # Sparse 3-token supports constructed with exact powers of two so rejection
    # decisions and CDF boundaries stay far from floating-point rounding edges.
    for c in range(width - 1):
        ids[0, c] = 3 + c
        draft[0, c, [3 + c, 40 + c, 120 + c]] = torch.tensor([0.5, 0.25, 0.25], device=dev)
        if c == 1:
            # Force rejection at column 1 while column 2 stays strongly accepted to exercise independent_accepted.
            target[0, c, [40 + c, 120 + c, 200 + c]] = torch.tensor([0.25, 0.25, 0.5], device=dev)
        else:
            target[0, c, [3 + c, 40 + c, 120 + c]] = torch.tensor([0.75, 0.125, 0.125], device=dev)
    target[0, width - 1, [9, 77]] = torch.tensor([0.25, 0.75], device=dev)
    for b in (1, 2, 3):
        for c in range(width - 1):
            ids[b, c] = (b * 19 + c * 7) % vocab
            a0 = int(ids[b, c].item())
            a1 = (a0 + 11) % vocab
            a2 = (a0 + 53) % vocab
            draft[b, c, [a0, a1, a2]] = torch.tensor([0.5, 0.375, 0.125], device=dev)
            target[b, c, [a0, a1, a2]] = (
                torch.tensor([0.25, 0.5, 0.25], device=dev)
                if (b + c) % 2 == 0
                else torch.tensor([0.625, 0.25, 0.125], device=dev)
            )
        target[b, width - 1, [5, 88, 199]] = torch.tensor([0.125, 0.375, 0.5], device=dev)
    slots = torch.arange(batch, dtype=torch.int32, device=dev)
    gens = torch.full((batch,), 7, dtype=torch.int64, device=dev)
    live = torch.tensor([batch - 1], dtype=torch.int32, device=dev)
    return batch, seeds, offsets, state, rng, draft, ids, target, slots, gens, live


@_REQUIRES_CUDA
@pytest.mark.parametrize("width", [4, 8])
@torch.no_grad()
def test_direct_cuda_sparse_rejection_matches_cpu_philox_reference(width: int):
    dev = torch.device("cuda:0")
    vocab = 257
    batch, seeds, offsets, state, rng, draft, ids, target, slots, gens, live = (
        _make_sparse_rejection_case(dev, width, vocab)
    )
    compact = target.view(batch * width, vocab).contiguous()
    sample_indices = torch.arange(batch * width, dtype=torch.int64, device=dev)
    sample_limits = torch.full((batch,), width, dtype=torch.int32, device=dev)

    dense_op = PreparedStochasticVerification(
        draft.clone(), ids.clone(), target.clone(), state, slots, gens, live, rng=rng,
    )
    compact_op = PreparedStochasticVerification(
        draft.clone(), ids.clone(), compact.clone(), state, slots, gens, live, rng=rng,
        sample_indices=sample_indices, sample_limits=sample_limits,
    )
    dense_op.prepare()
    compact_op.prepare()
    dense_out = dense_op()
    compact_out = compact_op()

    d_cpu = draft.cpu().tolist()
    t_cpu = target.cpu().tolist()
    ids_cpu = ids.cpu().tolist()
    num_spec = width - 1
    saw_rejection = False
    saw_post_reject_accept = False
    for b in range(batch - 1):
        seed_bits = (seeds[b] ^ TARGET_RNG_DOMAIN) & 0xFFFFFFFFFFFFFFFF
        draw = 0
        pos = num_spec
        rejected = False
        ind_acc = 0
        surv = 1.0
        exp_tokens = [-1] * width
        exp_surv = []
        for i in range(num_spec):
            did = ids_cpu[b][i]
            p = _f32(d_cpu[b][i][did])
            q = _f32(t_cpu[b][i][did])
            ratio = min(_f32(q / p), 1.0) if p > 0.0 else (1.0 if q > 0.0 else 0.0)
            surv = _f32(surv * ratio)
            exp_surv.append(surv)
            u = _philox4x32_10_cpu(seed_bits, offsets[b], draw)
            draw += 1
            acc = (p > 0.0 and q >= p) or (_f32(u * p) < q)
            if acc:
                ind_acc += 1
                if not rejected:
                    exp_tokens[i] = did
                else:
                    saw_post_reject_accept = True
            elif not rejected:
                pos = i
                rejected = True
                saw_rejection = True
                draw += 1
        u_corr = _philox4x32_10_cpu(seed_bits, offsets[b], draw)
        if pos < num_spec:
            weights = [max(_f32(t_cpu[b][pos][v] - d_cpu[b][pos][v]), 0.0) for v in range(vocab)]
        else:
            weights = [t_cpu[b][num_spec][v] for v in range(vocab)]
        total = sum(weights)
        threshold = u_corr * total
        running = 0.0
        sampled = -1
        for v, w in enumerate(weights):
            if w > 0.0:
                sampled = v
            running += w
            if running > threshold and w > 0.0:
                sampled = v
                break
        exp_tokens[pos] = sampled
        for op, out in ((dense_op, dense_out), (compact_op, compact_out)):
            assert out.valid[b].item() is True
            assert out.accepted_drafts[b].item() == pos
            assert out.proposed_count[b].item() == pos + 1
            assert op.emitted_drafts[b].item() == pos
            assert op.independent_accepted[b].item() == ind_acc
            assert out.token_ids[b].cpu().tolist() == exp_tokens
            torch.testing.assert_close(
                out.survival[b].cpu(), torch.tensor(exp_surv, dtype=torch.float32), rtol=1e-6, atol=0.0
            )
    assert saw_rejection and saw_post_reject_accept


@_REQUIRES_FLASHINFER_ORACLE
@pytest.mark.parametrize("width", [4, 8])
@torch.no_grad()
def test_direct_cuda_sparse_rejection_matches_functional_reference(width: int):
    from tests.components.probability_mask_reference import FunctionalVerificationReference

    dev = torch.device("cuda:0")
    batch, _, _, state, rng, draft, ids, target, slots, gens, live = (
        _make_sparse_rejection_case(dev, width)
    )
    compact = target.view(batch * width, target.shape[-1]).contiguous()
    sample_indices = torch.arange(batch * width, dtype=torch.int64, device=dev)
    sample_limits = torch.full((batch,), width, dtype=torch.int32, device=dev)

    ref_op = FunctionalVerificationReference(
        draft.clone(), ids.clone(), target.clone(), state, slots, gens, live, rng=rng,
    )
    dense_op = PreparedStochasticVerification(
        draft.clone(), ids.clone(), target.clone(), state, slots, gens, live, rng=rng,
    )
    compact_op = PreparedStochasticVerification(
        draft.clone(), ids.clone(), compact.clone(), state, slots, gens, live, rng=rng,
        sample_indices=sample_indices, sample_limits=sample_limits,
    )
    for op in (ref_op, dense_op, compact_op):
        op.prepare()
    ref_out, dense_out, compact_out = ref_op(), dense_op(), compact_op()
    for op, out in ((dense_op, dense_out), (compact_op, compact_out)):
        for field in ("token_ids", "proposed_count", "accepted_drafts", "offered_drafts", "valid", "rng_increment", "survival"):
            assert torch.equal(getattr(out, field), getattr(ref_out, field)), field
        for name in ("safe_ids", "independent_accepted", "emitted_drafts"):
            assert torch.equal(getattr(op, name), getattr(ref_op, name)), name


def test_supports_flashinfer_reuse_out_fail_closed_and_warns_once(monkeypatch):
    import sys
    import types
    import warnings
    import hyperflare_recipes.components.speculation as spec_mod

    monkeypatch.setattr(spec_mod, "_WARNED_REUSE_OUT_FALLBACK", False)
    fake_sampling = types.SimpleNamespace(get_sampling_module=lambda: None)
    fake_fi = types.SimpleNamespace(sampling=fake_sampling)
    monkeypatch.setitem(sys.modules, "flashinfer", fake_fi)
    monkeypatch.setitem(sys.modules, "flashinfer.sampling", fake_sampling)

    # Simulate missing torch.ops.flashinfer namespace: must fail closed and warn once (not AttributeError).
    fake_ops = types.SimpleNamespace()
    monkeypatch.setattr(spec_mod.torch, "ops", fake_ops)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert spec_mod._supports_flashinfer_reuse_out(torch.device("cuda", 0)) is False
        assert spec_mod._supports_flashinfer_reuse_out(torch.device("cuda", 0)) is False
    assert len(caught) == 1
    assert issubclass(caught[0].category, RuntimeWarning)
    assert "missing ops" in str(caught[0].message)


def test_filter_probabilities_reuse_out_loads_sampling_module_first(monkeypatch):
    """Spawned AOT compile workers must load FlashInfer sampling ops before calling torch.ops.flashinfer.*."""
    import types
    import hyperflare_recipes.components.speculation as spec_mod

    events = []
    fake_ops = types.SimpleNamespace()

    def _register_ops():
        events.append("get_sampling_module")
        fake_ops.flashinfer = types.SimpleNamespace(
            top_k_mask_logits_out=lambda *a: events.append("top_k_mask_logits_out"),
            softmax_out=lambda *a: events.append("softmax_out"),
            top_p_renorm_probs_out=lambda *a: events.append("top_p_renorm_probs_out"),
        )
        return object()

    monkeypatch.setattr(
        spec_mod._flashinfer_sampling,
        "_sampling",
        lambda: types.SimpleNamespace(get_sampling_module=_register_ops),
    )
    monkeypatch.setattr(spec_mod._flashinfer_sampling, "device_support_pdl", lambda _d: False)
    monkeypatch.setattr(spec_mod.torch, "ops", fake_ops)

    buf = torch.empty(1)
    spec_mod._filter_probabilities_reuse_out(buf, buf, buf, buf, buf, buf, buf)
    assert events == [
        "get_sampling_module",
        "top_k_mask_logits_out",
        "softmax_out",
        "top_p_renorm_probs_out",
    ]


def test_direct_cuda_verify_and_compact_validation_non_aliasing_runtime(monkeypatch):
    """Verify runtime wrap_triton launches never alias mutated emitted_drafts or valid as read-only limits."""
    import hyperflare_recipes.components.speculation as spec_mod

    calls = []

    class _Recorder:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, _grid):
            def _invoke(*args, **kwargs):
                calls.append((self.fn.__name__, args, kwargs))
            return _invoke

    monkeypatch.setattr(spec_mod.torch.library, "wrap_triton", _Recorder)

    # 1. _run_direct_cuda_verify with width=1, compact_target=False, token_limits=None
    batch, width, vocab = 2, 1, 64
    dev = torch.device("cpu")
    state = _make_state(dev, batch, vocab, [1, 2])
    rng = SpeculativeRngState.allocate(dev, capacity=batch)
    op = object.__new__(PreparedStochasticVerification)
    op.batch_size = batch
    op.verify_width = width
    op.vocab_size = vocab
    op.state = state
    op.rng = rng
    op.has_draft_block_scales = False
    op.draft_scale_block = spec_mod.MARKOV_SCALE_BLOCK
    op.draft_scale_blocks = 1
    op.compact_target = False
    op.compact_rows = None
    op.draw_reservation = 4
    layout = PreparedStochasticVerification.scratch_layout(batch, width, vocab, direct_cuda=True)
    scratch = {k: torch.zeros(shape, dtype=dtype) for k, (shape, dtype) in layout.items()}
    target = torch.full((batch, width, vocab), 1.0 / vocab)
    valid = torch.ones((batch,), dtype=torch.bool)
    slots = torch.arange(batch, dtype=torch.int32)
    gens = torch.full((batch,), 7, dtype=torch.int64)
    out = spec_mod.SpeculativeAcceptance.allocate(batch, width, dev)
    op._run_direct_cuda_verify(
        scratch, target, target, torch.zeros((batch, 0), dtype=torch.int64),
        valid, slots.long(), gens, None, None, None, None, out, slots=slots,
    )
    prefix_calls = [args for name, args, _ in calls if name == "_verify_chain_prefix_kernel"]
    assert len(prefix_calls) == 1
    p_args = prefix_calls[0]
    # ids_arg (3), sl_arg (6), tl_arg (7) must be read-only slots, NOT mutated scratch["emitted_drafts"] (14).
    assert p_args[3] is slots and p_args[6] is slots and p_args[7] is slots
    assert p_args[3] is not scratch["emitted_drafts"]
    assert p_args[6] is not scratch["emitted_drafts"]
    assert p_args[7] is not scratch["emitted_drafts"]

    # 2. Compact target validation path with token_limits=None passes read-only sample_limits, NOT mutated valid.
    calls.clear()
    width2, compact_rows = 3, 6
    op2 = object.__new__(PreparedStochasticVerification)
    op2._prepared = True
    op2._functional = False
    op2._direct_cuda = True
    op2.batch_size = batch
    op2.verify_width = width2
    op2.vocab_size = vocab
    op2.compact_target = True
    op2.compact_rows = compact_rows
    op2.sample_indices = torch.arange(batch * width2, dtype=torch.int64)
    op2.sample_limits = torch.full((batch,), width2, dtype=torch.int32)
    op2.slots = slots
    op2.generations = gens
    op2.live_rows = torch.tensor([batch], dtype=torch.int32)
    op2.token_limits = None
    op2._has_token_limits = False
    op2.draft_block_scales = None
    op2.has_draft_block_scales = False
    op2.draft_prob_dtype = torch.float32
    op2.draft_scale_block = spec_mod.MARKOV_SCALE_BLOCK
    op2.draft_scale_blocks = 1
    op2.state = state
    op2.rng = rng
    op2.output = spec_mod.SpeculativeAcceptance.allocate(batch, width2, dev)
    op2.drafts = torch.zeros((batch, width2 - 1), dtype=torch.int64)
    op2.draft_valid = torch.ones((batch, width2 - 1), dtype=torch.bool)
    op2.rows = torch.arange(batch)
    op2.columns = torch.arange(width2)
    op2.dummy = None
    op2.broadcast = None
    op2.draw_reservation = 8

    # Exercise the CUDA branch by faking device.type == "cuda" on lightweight tensor subclass?
    # Simpler: directly verify _validate_compact_target_finish receives sample_limits by simulating cuda device tag
    # through _tensor bypass only for this dispatch test — instead verify _mark_compact_target_used and
    # _validate_compact_target_finish by stubbing a fake CUDA-tagged tensor wrapper is messy;
    # run via TRITON_INTERPRET or verify compact_limits_arg via mocked device.type.
    class _FakeCudaDevice:
        type = "cuda"

    class _CudaView:
        def __init__(self, t):
            self._t = t
            self.device = _FakeCudaDevice()

        def __getattr__(self, name):
            return getattr(self._t, name)

        def __getitem__(self, item):
            return self._t[item]

    # Validate directly that PreparedStochasticVerification.run uses sample_limits when token_limits is None:
    monkeypatch.setattr(spec_mod, "_tensor", lambda *a, **kw: None)
    monkeypatch.setattr(spec_mod, "_live", lambda *a, **kw: (slots.long(), torch.ones((batch,), dtype=torch.bool)))
    monkeypatch.setattr(spec_mod.torch, "empty", lambda shape, **kw: torch.zeros(shape, dtype=kw.get("dtype", torch.float32)))
    layout2 = PreparedStochasticVerification.scratch_layout(
        batch, width2, vocab, compact_target=True, direct_cuda=True, compact_rows=compact_rows
    )
    scratch2 = {k: torch.zeros(shape, dtype=dtype) for k, (shape, dtype) in layout2.items()}
    draft2 = _CudaView(torch.full((batch, width2 - 1, vocab), 1.0 / vocab))
    target2 = _CudaView(torch.full((compact_rows, vocab), 1.0 / vocab))
    tvalid2 = torch.ones((batch, width2), dtype=torch.bool)
    op2.run(scratch2, draft2, target2, tvalid2)
    mark_calls = [args for name, args, _ in calls if name == "_mark_compact_target_used"]
    fin_calls = [args for name, args, _ in calls if name == "_validate_compact_target_finish"]
    assert len(mark_calls) == 1 and mark_calls[0][2] is op2.sample_limits
    assert len(fin_calls) == 1 and fin_calls[0][4] is op2.sample_limits and fin_calls[0][4] is not fin_calls[0][5]

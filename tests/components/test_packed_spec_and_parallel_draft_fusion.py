# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract and bit-exact parity tests for large-batch fused speculative prologues."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import packed_speculation as ps
from hyperflare_recipes.components import parallel_draft as pd


def test_split_round_fuse_decode_prologue_defaults_and_policy_inheritance(monkeypatch):
    assert ps.PreparedSplitProposalRound.fuse_decode_prologue is False
    assert ps.PreparedSplitVerifyRound.fuse_decode_prologue is False
    assert (
        inspect.signature(ps.PreparedSplitProposalRound.__init__)
        .parameters["fuse_decode_prologue"]
        .default
        is None
    )
    assert (
        inspect.signature(ps.PreparedSplitVerifyRound.__init__)
        .parameters["fuse_decode_prologue"]
        .default
        is None
    )

    class _StubCollective:
        def __init__(self, *_args, **_kwargs):
            self.single = True

        def functional(self, **_kwargs):
            return self

    monkeypatch.setattr(ps, "PreparedAllReduce", _StubCollective)
    monkeypatch.setattr(ps, "PreparedCausalPrefixAllocation", _StubCollective)

    policy_on = SimpleNamespace(decode=SimpleNamespace(fuse_decode_prologue=True))
    policy_off = SimpleNamespace(decode=SimpleNamespace(fuse_decode_prologue=False))

    def _make_owner(policy):
        b, w, cap = 4, 4, 8
        return (
            SimpleNamespace(
                policy=policy,
                inputs=SimpleNamespace(
                    query_lengths=torch.zeros(cap, dtype=torch.int32, device="cpu")
                ),
                requests=SimpleNamespace(capacity=cap, vocab_size=64),
                pool=SimpleNamespace(backing=torch.empty(0, device="cpu")),
                weights=SimpleNamespace(
                    shard=SimpleNamespace(world_size=1),
                    draft=SimpleNamespace(confidence_head=None),
                ),
                collectives=dict(
                    runtime=None, vocabulary_runtime=None, coordinator=None
                ),
                session=None,
            ),
            b,
            w,
            cap,
        )

    for policy, expected in ((policy_on, True), (policy_off, False), (None, False)):
        owner, b, w, cap = _make_owner(policy)
        storage = ps.SplitProposalStorage.allocate(cap, w, 16, device="cpu")
        source = SimpleNamespace(
            batch=b, width=w, owner=owner, distribution_confidence=True
        )
        target = SimpleNamespace(
            batch=b, width=w, owner=owner, target_token_capacity=b * w
        )
        limits = torch.full((cap,), w, dtype=torch.int32, device="cpu")
        conf_out = torch.zeros((2, cap, w - 1), dtype=torch.float32, device="cpu")

        prop = ps.PreparedSplitProposalRound(
            source, limits, conf_out, storage, name="prop"
        )
        ver = ps.PreparedSplitVerifyRound(
            target, limits, storage, proposal_width=w, name="ver"
        )
        assert prop.fuse_decode_prologue is expected
        assert ver.fuse_decode_prologue is expected

        prop_override = ps.PreparedSplitProposalRound(
            source,
            limits,
            conf_out,
            storage,
            name="prop_ov",
            fuse_decode_prologue=not expected,
        )
        ver_override = ps.PreparedSplitVerifyRound(
            target,
            limits,
            storage,
            proposal_width=w,
            name="ver_ov",
            fuse_decode_prologue=not expected,
        )
        assert prop_override.fuse_decode_prologue is (not expected)
        assert ver_override.fuse_decode_prologue is (not expected)


def test_reduction_num_warps_schedule():
    assert ps._reduction_num_warps(16) == 1
    assert ps._reduction_num_warps(64) == 1
    assert ps._reduction_num_warps(128) == 2
    assert ps._reduction_num_warps(256) == 2
    assert ps._reduction_num_warps(512) == 4
    assert ps._reduction_num_warps(1024) == 4


def _dispatch_triton_capture(monkeypatch):
    """Capture ``torch.library.wrap_triton(kernel)[grid](*args, **kwargs)`` invocations."""
    recorded: list[tuple[object, tuple, tuple, dict]] = []

    def _fake_wrap(kernel):
        class _Launcher:
            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    recorded.append((kernel, grid, args, kwargs))

                return _call

        return _Launcher()

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap)
    return recorded


@pytest.mark.parametrize(
    "batch,width", [(4, 8), (64, 8), (128, 8), (256, 16), (512, 16), (1024, 16)]
)
def test_parallel_draft_fused_dispatch_scales_to_1024x16(
    monkeypatch, batch: int, width: int
):
    cap = max(batch, 1024)
    recorded = _dispatch_triton_capture(monkeypatch)

    class _StubCudaTensor:
        is_cuda = True
        device = SimpleNamespace(type="cuda")

        def is_contiguous(self) -> bool:
            return True

        def __getitem__(self, _key):
            return self

    # Verify commit_draft_rng dispatches to multi-CTA _commit_draft_rng_kernel up to B=1024.
    owner = SimpleNamespace(
        inputs=SimpleNamespace(row_slot_ids=_StubCudaTensor()),
        requests=SimpleNamespace(capacity=cap, generation=_StubCudaTensor()),
        offset=_StubCudaTensor(),
        generation=_StubCudaTensor(),
    )
    round_op = object.__new__(pd.PreparedParallelDraftRound)
    round_op.owner = owner
    round_op.batch = batch
    round_op.width = width
    round_op.fuse_decode_prologue = True
    proposal = SimpleNamespace(
        active=_StubCudaTensor(),
        base_offset=_StubCudaTensor(),
    )

    monkeypatch.setattr(
        "hyperflare_recipes.components.sm103_inkling2_seams_kernel.loaded_if_ready",
        lambda _dev: None,
    )
    round_op.commit_draft_rng(proposal=proposal)
    assert len(recorded) == 1
    kernel, grid, _args, kwargs = recorded[0]
    assert kernel is pd._commit_draft_rng_kernel
    expected_block = min(64, max(16, 1 << (batch - 1).bit_length()))
    assert grid == ((batch + expected_block - 1) // expected_block,)
    assert kwargs["B"] == batch
    assert kwargs["BLOCK_B"] == expected_block
    assert kwargs["num_warps"] == 1


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA for Triton execution"
)
@pytest.mark.parametrize(
    "batch,cap,sa_ext_d", [(4, 8, 0), (65, 128, 0), (128, 256, 8), (512, 1024, 8)]
)
def test_split_proposal_and_verify_triton_bit_exact_cuda(
    batch: int, cap: int, sa_ext_d: int
):
    """End-to-end CUDA bit-exact parity of all fused Triton kernels vs PyTorch reference."""
    import triton

    device = torch.device("cuda")
    prop_w = 8
    prop_d = prop_w - 1
    target_w = prop_w + sa_ext_d
    vocab_size = 128
    out_d = prop_d + 1
    gen = torch.Generator(device="cpu").manual_seed(2026 + batch * 17 + sa_ext_d)

    row_slots = torch.randint(
        -2, cap + 3, (batch,), generator=gen, dtype=torch.int32
    ).to(device)
    row_gens = torch.randint(0, 4, (batch,), generator=gen, dtype=torch.int64).to(
        device
    )
    req_gen = torch.randint(0, 4, (cap,), generator=gen, dtype=torch.int64).to(device)
    req_status = torch.randint(0, 4, (cap,), generator=gen, dtype=torch.int32).to(
        device
    )
    live_rows = torch.tensor([max(1, batch - 3)], dtype=torch.int32, device=device)
    prefix_limits = torch.randint(
        1, target_w + 2, (batch,), generator=gen, dtype=torch.int32
    ).to(device)

    # 1. _packed_round_prologue_kernel parity
    block_b = min(64, max(16, triton.next_power_of_2(batch)))
    slots_tri = torch.empty((batch,), dtype=torch.int64, device=device)
    sub_tri = torch.empty((batch,), dtype=torch.bool, device=device)
    ql_tri = torch.empty((batch,), dtype=torch.int32, device=device)
    ps._packed_round_prologue_kernel[(triton.cdiv(batch, block_b),)](
        row_slots,
        row_gens,
        live_rows,
        req_gen,
        req_status,
        prefix_limits,
        slots_tri,
        sub_tri,
        ql_tri,
        B=batch,
        CAPACITY=cap,
        BLOCK_B=block_b,
        num_warps=1,
    )
    slots_ref = row_slots.long()
    safe_ref = slots_ref.clamp(0, cap - 1)
    fin_ref = (
        (slots_ref >= 0)
        & (slots_ref < cap)
        & (row_gens == req_gen[safe_ref])
        & ((req_status[safe_ref] == 2) | (req_status[safe_ref] == 3))
    )
    sub_ref = (torch.arange(batch, device=device) < live_rows) & ~fin_ref
    assert torch.equal(slots_tri, slots_ref)
    assert torch.equal(sub_tri, sub_ref)
    assert torch.equal(ql_tri, prefix_limits)

    # 1b. _exclude_errored_submitted_kernel parity when a slot transitions to ERROR (3)
    req_status_post = req_status.clone()
    req_status_post[0] = 3
    post_sub_tri = torch.empty_like(sub_tri)
    ps._exclude_errored_submitted_kernel[(triton.cdiv(batch, block_b),)](
        sub_tri,
        row_slots,
        row_gens,
        req_gen,
        req_status_post,
        post_sub_tri,
        B=batch,
        CAPACITY=cap,
        BLOCK_B=block_b,
        num_warps=1,
    )
    errored_ref = (
        (slots_ref >= 0)
        & (slots_ref < cap)
        & (row_gens == req_gen[safe_ref])
        & (req_status_post[safe_ref] == 3)
    )
    assert torch.equal(post_sub_tri, sub_ref & ~errored_ref)

    # 2. _mask_and_publish_confidence_kernel parity (with NaN / out-of-range values)
    conf_in = torch.rand((batch, prop_d), generator=gen, dtype=torch.float32).to(device)
    conf_in[0, 0] = float("nan")
    if batch > 2:
        conf_in[2, 0] = 1.25
    active = torch.randint(0, 2, (batch,), generator=gen, dtype=torch.bool).to(device)
    frame = torch.tensor([1], dtype=torch.int32, device=device)
    conf_frame_tri = torch.full(
        (2, cap, out_d), -9.0, dtype=torch.float32, device=device
    )
    conf_frame_ref = conf_frame_tri.clone()
    masked_tri = torch.empty_like(conf_in)
    sv_tri = torch.empty((batch,), dtype=torch.bool, device=device)
    conf_block_cap = min(64, max(16, triton.next_power_of_2(cap)))
    ps._mask_and_publish_confidence_kernel[(triton.cdiv(cap, conf_block_cap),)](
        conf_in,
        active,
        sub_ref,
        frame,
        masked_tri,
        sv_tri,
        conf_frame_tri,
        conf_in.stride(0),
        B=batch,
        D=prop_d,
        CAP=cap,
        OUT_D=out_d,
        BLOCK_CAP=conf_block_cap,
        COMPUTE_VALID=True,
        num_warps=4,
    )
    sv_ref = (
        active
        & torch.isfinite(conf_in).all(1)
        & (conf_in >= 0).all(1)
        & (conf_in <= 1).all(1)
    )
    masked_ref = conf_in.masked_fill(~sub_ref[:, None], 0.0)
    conf_frame_ref.index_copy_(
        0,
        frame.to(torch.int64),
        torch.nn.functional.pad(
            masked_ref, (0, out_d - prop_d, 0, cap - batch)
        ).unsqueeze(0),
    )
    assert torch.equal(sv_tri, sv_ref)
    assert torch.equal(masked_tri.nan_to_num(0.0), masked_ref.nan_to_num(0.0))
    assert torch.equal(torch.isnan(masked_tri), torch.isnan(masked_ref))
    assert torch.equal(conf_frame_tri.nan_to_num(0.0), conf_frame_ref.nan_to_num(0.0))

    # 3. _publish_split_proposal_cohort_kernel + _split_verify_cohort_prologue_kernel parity
    before = torch.randint(0, 1000, (batch,), generator=gen, dtype=torch.int64).to(
        device
    )
    st_before = torch.zeros((cap,), dtype=torch.int64, device=device)
    st_active = torch.zeros((cap,), dtype=torch.bool, device=device)
    st_slots = torch.zeros((cap,), dtype=torch.int64, device=device)
    st_gens = torch.zeros((cap,), dtype=torch.int64, device=device)
    st_sub = torch.zeros((cap,), dtype=torch.bool, device=device)
    st_sv = torch.zeros((cap,), dtype=torch.bool, device=device)
    st_live = torch.zeros((1,), dtype=torch.int32, device=device)
    st_pbatch = torch.zeros((1,), dtype=torch.int32, device=device)
    st_conf = torch.zeros((cap, prop_d), dtype=torch.float32, device=device)
    candidates = torch.randint(
        0, 4096, (batch, prop_w), generator=gen, dtype=torch.int64
    ).to(device)
    drafts = torch.randint(
        0, 4096, (batch, prop_d), generator=gen, dtype=torch.int64
    ).to(device)
    valid = torch.randint(
        0, 2, (batch, prop_d), generator=gen, dtype=torch.bool
    ).to(device)
    st_candidates = torch.zeros((cap, prop_w + 2), dtype=torch.int64, device=device)
    st_drafts = torch.zeros((cap, prop_d + 2), dtype=torch.int64, device=device)
    st_valid = torch.zeros((cap, prop_d + 2), dtype=torch.bool, device=device)
    ps._publish_split_proposal_cohort_kernel[(triton.cdiv(batch, block_b),)](
        before,
        active,
        slots_ref,
        row_gens,
        sub_ref,
        sv_ref,
        live_rows,
        slots_ref,
        masked_ref,
        st_before,
        st_active,
        st_slots,
        st_gens,
        st_sub,
        st_sv,
        st_live,
        st_pbatch,
        st_slots,
        st_conf,
        candidates,
        drafts,
        valid,
        st_candidates,
        st_drafts,
        st_valid,
        st_conf.stride(0),
        st_candidates.stride(0),
        st_drafts.stride(0),
        st_valid.stride(0),
        B=batch,
        D=prop_d,
        W=prop_w,
        BLOCK_B=block_b,
        HAS_ROTARY_DST=False,
        HAS_ROTARY_SRC=False,
        COPY_CONF=True,
        COPY_DRAFTS=True,
        num_warps=1,
    )
    assert int(st_pbatch.item()) == batch
    assert int(st_live.item()) == int(live_rows.item())
    assert torch.equal(st_before[:batch], before)
    assert torch.equal(st_slots[:batch], slots_ref)
    assert torch.equal(st_gens[:batch], row_gens)
    assert torch.equal(st_sub[:batch], sub_ref)
    assert torch.equal(st_sv[:batch], sv_ref)
    assert torch.equal(st_candidates[:batch, :prop_w], candidates)
    assert torch.equal(st_drafts[:batch, :prop_d], drafts)
    assert torch.equal(st_valid[:batch, :prop_d], valid)
    assert not st_candidates[:batch, prop_w:].any()
    assert not st_drafts[:batch, prop_d:].any()
    assert not st_valid[:batch, prop_d:].any()

    # Grammar-active path: COPY_DRAFTS=False leaves draft storage to the separate
    # host-mapped grammar kernel while still publishing candidates and valid in
    # the cohort kernel.
    st_candidates_grammar = torch.zeros(
        (cap, prop_w + 2), dtype=torch.int64, device=device
    )
    st_drafts_grammar = torch.full(
        (cap, prop_d + 2), -7, dtype=torch.int64, device=device
    )
    st_valid_grammar = torch.zeros(
        (cap, prop_d + 2), dtype=torch.bool, device=device
    )
    st_conf_grammar = torch.full(
        (cap, prop_d + 2), -3.5, dtype=torch.float32, device=device
    )
    ps._publish_split_proposal_cohort_kernel[(triton.cdiv(batch, block_b),)](
        before,
        active,
        slots_ref,
        row_gens,
        sub_ref,
        sv_ref,
        live_rows,
        slots_ref,
        masked_ref,
        st_before,
        st_active,
        st_slots,
        st_gens,
        st_sub,
        st_sv,
        st_live,
        st_pbatch,
        st_slots,
        st_conf_grammar,
        candidates,
        drafts,
        valid,
        st_candidates_grammar,
        st_drafts_grammar,
        st_valid_grammar,
        st_conf_grammar.stride(0),
        st_candidates_grammar.stride(0),
        st_drafts_grammar.stride(0),
        st_valid_grammar.stride(0),
        B=batch,
        D=prop_d,
        W=prop_w,
        BLOCK_B=block_b,
        HAS_ROTARY_DST=False,
        HAS_ROTARY_SRC=False,
        COPY_CONF=False,
        COPY_DRAFTS=False,
        num_warps=1,
    )
    assert torch.equal(st_candidates_grammar[:batch, :prop_w], candidates)
    assert torch.equal(st_valid_grammar[:batch, :prop_d], valid)
    assert bool((st_drafts_grammar == -7).all())
    assert bool((st_conf_grammar == -3.5).all())

    red_block_b = max(16, triton.next_power_of_2(batch))
    v_slots = torch.empty((batch,), dtype=torch.int64, device=device)
    v_sub = torch.empty((batch,), dtype=torch.bool, device=device)
    v_sv = torch.empty((batch,), dtype=torch.bool, device=device)
    clamp_limits = sa_ext_d > 0
    v_alloc = torch.empty_like(prefix_limits) if clamp_limits else st_pbatch
    ps._split_verify_cohort_prologue_kernel[(1,)](
        row_slots,
        row_gens,
        live_rows,
        req_gen,
        req_status,
        st_pbatch,
        st_live,
        st_sub,
        st_slots,
        st_gens,
        st_sv,
        prefix_limits,
        v_slots,
        v_sub,
        v_sv,
        v_alloc,
        B=batch,
        CAPACITY=cap,
        PROPOSAL_WIDTH=prop_w,
        TARGET_WIDTH=target_w,
        BLOCK_B=red_block_b,
        CLAMP_LIMITS=clamp_limits,
        num_warps=ps._reduction_num_warps(red_block_b),
    )
    assert int(st_pbatch.item()) == 0
    assert torch.equal(v_slots, slots_ref)
    assert torch.equal(v_sub, sub_ref)
    expected_v_sv = sv_ref & (prefix_limits <= target_w) if clamp_limits else sv_ref
    assert torch.equal(v_sv, expected_v_sv)
    if clamp_limits:
        expected_alloc = torch.where(prefix_limits > prop_w, prop_w, prefix_limits)
        assert torch.equal(v_alloc, expected_alloc)

    # 4. _build_validation_buf_kernel + _apply_validation_agreement_kernel parity
    admitted_in = sv_ref.clone()
    val_block_cap = min(256, max(16, triton.next_power_of_2(cap)))
    val_buf = torch.empty((2, cap), dtype=torch.bfloat16, device=device)
    ps._build_validation_buf_kernel[(triton.cdiv(cap, val_block_cap),)](
        admitted_in,
        val_buf,
        B=batch,
        CAP=cap,
        BLOCK_CAP=val_block_cap,
        num_warps=1 if val_block_cap <= 64 else 4,
    )
    val_ref = torch.zeros((2, cap), dtype=torch.bfloat16, device=device)
    val_ref[0, :batch].copy_(admitted_in)
    assert torch.equal(val_buf, val_ref)

    agr = torch.full((batch,), 4.0, dtype=torch.bfloat16, device=device)
    ql_in = torch.where(
        admitted_in, torch.full((batch,), prop_w, dtype=torch.int32, device=device), 0
    )
    ql_agr = ql_in.clone()
    adm_out = torch.empty_like(admitted_in)
    ps._apply_validation_agreement_kernel[(1,)](
        admitted_in,
        sub_ref,
        agr,
        ql_agr,
        adm_out,
        B=batch,
        WORLD=4,
        BLOCK_B=red_block_b,
        num_warps=ps._reduction_num_warps(red_block_b),
    )
    assert torch.equal(adm_out, admitted_in)
    assert torch.equal(ql_agr, ql_in)

    # 5. _split_verify_sa_grant_kernel parity
    if sa_ext_d > 0:
        target_cap = batch * prop_w + 17
        target_w = prop_w + sa_ext_d
        sa_drafts = torch.randint(
            -2, vocab_size + 4, (batch, sa_ext_d), generator=gen, dtype=torch.int32
        ).to(device)
        sa_lens = torch.randint(
            -1, sa_ext_d + 2, (batch,), generator=gen, dtype=torch.int32
        ).to(device)
        src_candidates = torch.randint(
            -2, vocab_size + 4, (batch, prop_w + 2), generator=gen, dtype=torch.int64
        ).to(device)
        src_drafts = torch.randint(
            -2, vocab_size + 4, (batch, prop_w - 1 + 3), generator=gen, dtype=torch.int64
        ).to(device)
        src_valid = torch.randint(0, 2, (batch, prop_w - 1 + 1), generator=gen, dtype=torch.bool).to(device)
        ql_sa_tri = ql_in.clone()
        out_candidates_tri = torch.empty((batch, target_w), dtype=torch.int64, device=device)
        out_drafts_tri = torch.empty((batch, target_w - 1), dtype=torch.int64, device=device)
        out_valid_tri = torch.empty((batch, target_w - 1), dtype=torch.bool, device=device)
        ps._split_verify_sa_grant_kernel[(1,)](
            admitted_in,
            prefix_limits,
            ql_sa_tri,
            sa_drafts,
            sa_lens,
            src_candidates,
            src_drafts,
            src_valid,
            out_candidates_tri,
            out_drafts_tri,
            out_valid_tri,
            B=batch,
            SA_EXT_D=sa_ext_d,
            SA_EXT_STRIDE=sa_ext_d,
            PROP_W=prop_w,
            PROP_D=prop_w - 1,
            TARGET_W=target_w,
            TARGET_D=target_w - 1,
            CAND_STRIDE=int(src_candidates.stride(0)),
            DRAFT_STRIDE=int(src_drafts.stride(0)),
            VALID_STRIDE=int(src_valid.stride(0)),
            TARGET_CAP=target_cap,
            VOCAB_SIZE=vocab_size,
            BLOCK_B=red_block_b,
            num_warps=ps._reduction_num_warps(red_block_b),
        )
        sa_drafts_i64 = sa_drafts.to(torch.int64)
        sa_lens_c = sa_lens.clamp(0, sa_ext_d)
        sa_used = torch.arange(sa_ext_d, device=device)[None, :] < sa_lens_c[:, None]
        sa_ok_ref = (~sa_used) | ((sa_drafts_i64 >= 0) & (sa_drafts_i64 < vocab_size))
        safe_sa_ref = torch.where(sa_used, sa_drafts_i64.clamp(0, vocab_size - 1), 0)
        want = torch.where(
            admitted_in & (ql_in == prop_w),
            torch.minimum((prefix_limits - prop_w).clamp(0, sa_ext_d), sa_lens_c),
            0,
        )
        rem = (target_cap - ql_in.sum()).clamp(min=0)
        cum = want.cumsum(0)
        grant = torch.minimum(want, (rem - (cum - want)).clamp(min=0)).to(ql_in.dtype)
        assert torch.equal(ql_sa_tri, ql_in + grant)
        assert torch.equal(out_candidates_tri[:, :prop_w], src_candidates[:, :prop_w])
        assert torch.equal(out_candidates_tri[:, prop_w:], safe_sa_ref)
        assert torch.equal(out_drafts_tri[:, : prop_w - 1], src_drafts[:, : prop_w - 1])
        assert torch.equal(out_drafts_tri[:, prop_w - 1 :], safe_sa_ref)
        assert torch.equal(out_valid_tri[:, : prop_w - 1], src_valid[:, : prop_w - 1])
        assert torch.equal(out_valid_tri[:, prop_w - 1 :], sa_ok_ref)

        # A target-trimmed verify graph reads the first SA_EXT_D columns from
        # the shared sa_extension_drafts buffer using its full row stride.
        padded_stride = sa_ext_d + 3
        padded_drafts = torch.empty((batch, padded_stride), dtype=torch.int32, device=device)
        padded_drafts[:, :sa_ext_d].copy_(sa_drafts)
        padded_drafts[:, sa_ext_d:] = 1234567
        ql_pad = ql_in.clone()
        out_candidates_pad = torch.empty((batch, target_w), dtype=torch.int64, device=device)
        out_drafts_pad = torch.empty((batch, target_w - 1), dtype=torch.int64, device=device)
        out_valid_pad = torch.empty((batch, target_w - 1), dtype=torch.bool, device=device)
        ps._split_verify_sa_grant_kernel[(1,)](
            admitted_in,
            prefix_limits,
            ql_pad,
            padded_drafts,
            sa_lens,
            src_candidates,
            src_drafts,
            src_valid,
            out_candidates_pad,
            out_drafts_pad,
            out_valid_pad,
            B=batch,
            SA_EXT_D=sa_ext_d,
            SA_EXT_STRIDE=padded_stride,
            PROP_W=prop_w,
            PROP_D=prop_w - 1,
            TARGET_W=target_w,
            TARGET_D=target_w - 1,
            CAND_STRIDE=int(src_candidates.stride(0)),
            DRAFT_STRIDE=int(src_drafts.stride(0)),
            VALID_STRIDE=int(src_valid.stride(0)),
            TARGET_CAP=target_cap,
            VOCAB_SIZE=vocab_size,
            BLOCK_B=red_block_b,
            num_warps=ps._reduction_num_warps(red_block_b),
        )
        assert torch.equal(ql_pad, ql_in + grant)
        assert torch.equal(out_candidates_pad, out_candidates_tri)
        assert torch.equal(out_drafts_pad, out_drafts_tri)
        assert torch.equal(out_valid_pad, out_valid_tri)

        # Two-row target-trimmed case (P=7, logical=6, published=16): row 0 is
        # inactive, row 1 is active, and the shared SA buffer has stride 10. Row 1
        # must read flat index 10, not the adjacent row-0 column at flat index 1.
        two_row_drafts = torch.full(
            (2, 10), -1, dtype=torch.int32, device=device
        )
        two_row_drafts[0, 0] = 3
        two_row_drafts[0, 1] = 4
        two_row_drafts[1, 0] = 9
        two_row_prop_w = 6
        two_row_target = 7
        two_row_lens = torch.ones((2,), dtype=torch.int32, device=device)
        two_row_admitted = torch.tensor([False, True], dtype=torch.bool, device=device)
        two_row_prefix = torch.tensor([0, 16], dtype=torch.int32, device=device)
        two_row_ql = torch.tensor([0, two_row_prop_w], dtype=torch.int32, device=device)
        two_row_candidates = torch.tensor([[11, 12, 13, 14, 15, 16], [21, 22, 23, 24, 25, 26]],
                                          dtype=torch.int64, device=device)
        two_row_src_drafts = torch.tensor([[11, 12, 13, 14, 15], [21, 22, 23, 24, 25]],
                                          dtype=torch.int64, device=device)
        two_row_src_valid = torch.ones((2, 5), dtype=torch.bool, device=device)
        two_row_candidates_out = torch.empty((2, two_row_target), dtype=torch.int64, device=device)
        two_row_drafts_out = torch.empty((2, two_row_target - 1), dtype=torch.int64, device=device)
        two_row_valid_out = torch.empty((2, two_row_target - 1), dtype=torch.bool, device=device)
        ps._split_verify_sa_grant_kernel[(1,)](
            two_row_admitted,
            two_row_prefix,
            two_row_ql,
            two_row_drafts,
            two_row_lens,
            two_row_candidates,
            two_row_src_drafts,
            two_row_src_valid,
            two_row_candidates_out,
            two_row_drafts_out,
            two_row_valid_out,
            B=2,
            SA_EXT_D=1,
            SA_EXT_STRIDE=10,
            PROP_W=two_row_prop_w,
            PROP_D=two_row_prop_w - 1,
            TARGET_W=two_row_target,
            TARGET_D=two_row_target - 1,
            CAND_STRIDE=int(two_row_candidates.stride(0)),
            DRAFT_STRIDE=int(two_row_src_drafts.stride(0)),
            VALID_STRIDE=int(two_row_src_valid.stride(0)),
            TARGET_CAP=two_row_target,
            VOCAB_SIZE=vocab_size,
            BLOCK_B=red_block_b,
            num_warps=ps._reduction_num_warps(red_block_b),
        )
        assert two_row_ql.tolist() == [0, two_row_target]
        assert torch.equal(two_row_candidates_out[:, :two_row_prop_w], two_row_candidates)
        assert two_row_candidates_out[:, two_row_prop_w].tolist() == [3, 9]
        assert torch.equal(two_row_drafts_out[:, : two_row_prop_w - 1], two_row_src_drafts)
        assert two_row_drafts_out[:, two_row_prop_w - 1].tolist() == [3, 9]
        assert torch.equal(two_row_valid_out[:, : two_row_prop_w - 1], two_row_src_valid)
        assert two_row_valid_out[:, two_row_prop_w - 1].tolist() == [True, True]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA for Triton execution"
)
def test_split_verify_no_tail_published_limit_clamp_cuda():
    """No-tail P=W=6 graph clamps published limits 7..16 and rejects 17."""
    import triton

    device = torch.device("cuda")
    batch = 4
    cap = 8
    block_b = max(16, triton.next_power_of_2(batch))
    slots = torch.arange(batch, dtype=torch.int32, device=device)
    gens = torch.ones((batch,), dtype=torch.int64, device=device)
    live_rows = torch.tensor([batch], dtype=torch.int32, device=device)
    req_gen = torch.ones((cap,), dtype=torch.int64, device=device)
    req_status = torch.zeros((cap,), dtype=torch.int32, device=device)
    st_proposal_batch = torch.tensor([batch], dtype=torch.int32, device=device)
    st_live = torch.tensor([batch], dtype=torch.int32, device=device)
    st_submitted = torch.ones((cap,), dtype=torch.bool, device=device)
    st_slots = torch.zeros((cap,), dtype=torch.int64, device=device)
    st_slots[:batch] = slots.to(torch.int64)
    st_gens = torch.ones((cap,), dtype=torch.int64, device=device)
    st_source_valid = torch.ones((cap,), dtype=torch.bool, device=device)
    raw_limits = torch.tensor([6, 7, 16, 17], dtype=torch.int32, device=device)
    out_slots = torch.empty((batch,), dtype=torch.int64, device=device)
    out_submitted = torch.empty((batch,), dtype=torch.bool, device=device)
    out_source_valid = torch.empty((batch,), dtype=torch.bool, device=device)
    out_alloc_limits = torch.empty((batch,), dtype=torch.int32, device=device)

    ps._split_verify_cohort_prologue_kernel[(1,)](
        slots,
        gens,
        live_rows,
        req_gen,
        req_status,
        st_proposal_batch,
        st_live,
        st_submitted,
        st_slots,
        st_gens,
        st_source_valid,
        raw_limits,
        out_slots,
        out_submitted,
        out_source_valid,
        out_alloc_limits,
        B=batch,
        CAPACITY=cap,
        PROPOSAL_WIDTH=6,
        TARGET_WIDTH=16,
        BLOCK_B=block_b,
        CLAMP_LIMITS=True,
        num_warps=ps._reduction_num_warps(block_b),
    )
    assert int(st_proposal_batch.item()) == 0
    assert torch.equal(out_slots, slots.to(torch.int64))
    assert torch.equal(
        out_submitted, torch.ones((batch,), dtype=torch.bool, device=device)
    )
    assert torch.equal(
        out_source_valid,
        torch.tensor([True, True, True, False], dtype=torch.bool, device=device),
    )
    assert torch.equal(
        out_alloc_limits,
        torch.tensor([6, 6, 6, 6], dtype=torch.int32, device=device),
    )

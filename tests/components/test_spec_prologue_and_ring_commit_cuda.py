# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tiny synthetic-tensor CUDA parity tests (<5 MiB) for speculative prologue and ring commit."""

from __future__ import annotations

import math
import os
from types import SimpleNamespace

import pytest
import torch


_CUDA_AVAILABLE = (
    os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()
)
_CUDA_SKIP = pytest.mark.skipif(
    not _CUDA_AVAILABLE, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA"
)


@_CUDA_SKIP
@pytest.mark.parametrize(
    ("mode", "tokens", "rows", "capacity", "ratios"),
    [
        ("decode", 8, 8, 1, (1, 2)),
        ("verify", 24, 4, 6, (1, 2)),
        ("draft", 15, 3, 5, ()),
        ("prefill", 64, 2, 64, (1, 2)),
    ],
)
@torch.no_grad()
def test_fused_attention_prologue_and_dedup_angles_bit_exact_cuda(
    mode: str,
    tokens: int,
    rows: int,
    capacity: int,
    ratios: tuple[int, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 1-launch AttentionIndices prologue + (True,1)==(True,0) alias actually
    triggers and matches unfused reference 0-ULP bit-for-bit under eager and default
    Inductor torch.compile(fullgraph=True), plus distinct-rotary fallback (<2 MiB VRAM).
    """
    from hyperflare_recipes.components.attention_prologue import (
        can_fuse_attention_prologue,
    )
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.rotary import CompressedRotary, PreparedRotaryAngles
    from hyperflare_recipes.components.window_indices import PreparedWindowIndices
    from hyperflare_recipes.recipes.deepseek41 import attention as ds_attn
    from hyperflare_recipes.recipes.deepseek41.attention import AttentionIndices

    device = torch.device("cuda", 0)
    metadata = Metadata.allocate(tokens, rows, 16, device, max_query_tokens=capacity)
    page_size = 128 if mode == "decode" else 128 + capacity
    width = page_size if mode == "draft" else 128
    config = SimpleNamespace(
        text={
            "rope_theta": 10000.0,
            "compress_rope_theta": 160000.0,
            "rope_scaling": {
                "original_max_position_embeddings": 4096,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "factor": 16.0,
            },
        }
    )
    rotary = CompressedRotary(config, device)

    indices = AttentionIndices(
        metadata, mode=mode, tokens=tokens, page_size=page_size, width=width, ratios=ratios
    )
    indices.rotary_angles(rotary, compressed=False, ratio=0)
    if ratios:
        indices.rotary_angles(rotary, compressed=True, ratio=0)
        indices.rotary_angles(rotary, compressed=True, ratio=1)
        indices.rotary_angles(rotary, compressed=True, ratio=2)
        assert indices.angles[(True, 1)] is indices.angles[(True, 0)]
    indices.functional()

    # Unfused reference components
    ref_win = PreparedWindowIndices(
        metadata, mode=mode, tokens=tokens, page_size=page_size, width=width
    ).functional()
    ref_ang_u0 = PreparedRotaryAngles(metadata.positions, rotary.frequencies[False], split=True).functional()
    ref_ang_c0 = PreparedRotaryAngles(metadata.positions, rotary.frequencies[True], split=True).functional()
    ref_ang_c2 = PreparedRotaryAngles(metadata.positions, rotary.frequencies[True], split=True).functional()

    starts = torch.tensor([0, 127, 128, 511, 4095, 1, 255, 1024][:rows], dtype=torch.int64, device=device)
    lengths = torch.tensor([min(capacity, tokens // rows)] * rows, dtype=torch.int32, device=device)
    if rows >= 2:
        lengths[-1] = 0  # exercise dead tokens alongside live tokens
    pages = torch.arange(rows * 16, dtype=torch.int32, device=device).view(rows, 16)
    tok_ids = torch.arange(rows * capacity, dtype=torch.int64, device=device).view(rows, capacity)
    metadata.set(starts, lengths, torch.arange(1, rows + 1, device=device), pages, tok_ids,
                 torch.tensor([int((lengths > 0).sum().item())], dtype=torch.int32, device=device))

    # Prove fused prologue is actually selected (test cannot pass if can_fuse returned False).
    assert can_fuse_attention_prologue(
        metadata,
        mode=indices.mode,
        width=indices.width,
        ratio_ids=indices.ratio_ids,
        dcp_world_size=indices.dcp_world_size,
        angles=indices.angles,
    ) is True
    fused_calls = 0
    orig_run = ds_attn.run_attention_prologue

    def _spy_run(*args, **kwargs):
        nonlocal fused_calls
        fused_calls += 1
        return orig_run(*args, **kwargs)

    monkeypatch.setattr(ds_attn, "run_attention_prologue", _spy_run)
    got = indices(metadata)
    assert fused_calls == 1, "expected fused single-launch prologue to execute"
    monkeypatch.setattr(ds_attn, "run_attention_prologue", orig_run)

    w_ref = ref_win(metadata)
    live, pos_ref = metadata.positions >= 0, metadata.positions.clamp_min(0)
    assert torch.equal(got.window_slots, w_ref.window_slots)
    assert torch.equal(got.window_indices, w_ref.window_indices)
    assert torch.equal(got.window_lengths, w_ref.window_lengths)
    assert torch.equal(got.position, pos_ref)
    assert torch.equal(got.angles[(False, 0)].view(torch.int32), ref_ang_u0(pos_ref).view(torch.int32))

    if ratios:
        pg = metadata.page_table[metadata.requests, (pos_ref // 128).clamp(max=15)]
        for r in ratios:
            ln = torch.where(live, (pos_ref + 1) // r, 0).to(torch.int32)
            sl = torch.where(live, pg.long() * (128 // r) + (pos_ref % 128) // r, -1)
            rp = (pos_ref + 1) // r * r - r
            g_r = got.ratios[r]
            assert torch.equal(g_r.lengths, ln)
            assert torch.equal(g_r.index_lengths, ln.clamp(max=512))
            assert torch.equal(g_r.active_width, ln.amax().view(1))
            assert torch.equal(g_r.slots, sl)
            assert torch.equal(g_r.position, rp)
        assert got.angles[(True, 1)] is got.angles[(True, 0)]
        assert torch.equal(got.angles[(True, 0)].view(torch.int32), ref_ang_c0(pos_ref).view(torch.int32))
        assert torch.equal(
            got.angles[(True, 2)].view(torch.int32),
            ref_ang_c2(got.ratios[2].position).view(torch.int32),
        )

        # Distinct rotary instances with different frequencies[True] MUST NOT alias
        # and MUST fall back cleanly to distinct ops.
        rotary_alt = CompressedRotary(
            SimpleNamespace(
                text={
                    **config.text,
                    "compress_rope_theta": 500000.0,
                }
            ),
            device,
        )
        indices_diff = AttentionIndices(
            metadata, mode=mode, tokens=tokens, page_size=page_size, width=width, ratios=ratios
        )
        indices_diff.rotary_angles(rotary, compressed=True, ratio=0)
        indices_diff.rotary_angles(rotary_alt, compressed=True, ratio=1)
        assert indices_diff.angles[(True, 1)] is not indices_diff.angles[(True, 0)]
        assert can_fuse_attention_prologue(
            metadata,
            mode=indices_diff.mode,
            width=indices_diff.width,
            ratio_ids=indices_diff.ratio_ids,
            dcp_world_size=indices_diff.dcp_world_size,
            angles=indices_diff.angles,
        ) is False
        indices_diff.functional()
        got_diff = indices_diff(metadata)
        ref_alt_c1 = PreparedRotaryAngles(
            metadata.positions, rotary_alt.frequencies[True], split=True
        ).functional()
        assert torch.equal(
            got_diff.angles[(True, 0)].view(torch.int32), ref_ang_c0(pos_ref).view(torch.int32)
        )
        assert torch.equal(
            got_diff.angles[(True, 1)].view(torch.int32), ref_alt_c1(pos_ref).view(torch.int32)
        )

    # Verify real production Inductor fullgraph=True lowering matches EVERY output bit-for-bit.
    torch._dynamo.reset()
    compiled = torch.compile(indices, fullgraph=True)
    got_compiled = compiled(metadata)
    assert torch.equal(got_compiled.window_slots, got.window_slots)
    assert torch.equal(got_compiled.window_indices, got.window_indices)
    assert torch.equal(got_compiled.window_lengths, got.window_lengths)
    assert torch.equal(got_compiled.position, got.position)
    assert torch.equal(
        got_compiled.angles[(False, 0)].view(torch.int32),
        got.angles[(False, 0)].view(torch.int32),
    )
    if ratios:
        for r in ratios:
            assert torch.equal(got_compiled.ratios[r].slots, got.ratios[r].slots)
            assert torch.equal(got_compiled.ratios[r].lengths, got.ratios[r].lengths)
            assert torch.equal(got_compiled.ratios[r].index_lengths, got.ratios[r].index_lengths)
            assert torch.equal(got_compiled.ratios[r].active_width, got.ratios[r].active_width)
            assert torch.equal(got_compiled.ratios[r].position, got.ratios[r].position)
        assert got_compiled.angles[(True, 1)] is got_compiled.angles[(True, 0)]
        assert torch.equal(
            got_compiled.angles[(True, 0)].view(torch.int32),
            got.angles[(True, 0)].view(torch.int32),
        )
        assert torch.equal(
            got_compiled.angles[(True, 2)].view(torch.int32),
            got.angles[(True, 2)].view(torch.int32),
        )


@_CUDA_SKIP
@pytest.mark.parametrize("compact_staging", [False, True])
@torch.no_grad()
def test_ring_commit_vectorized_i64_bit_exact_cuda(
    compact_staging: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CAN_VEC8 int64 PreparedRingCommit actually triggers on aligned buffers and
    safely falls back to bytes on post-functional() storage_offset=1 staging under BOTH
    eager and default Inductor torch.compile(fullgraph=True), plus non-8B record fallback
    (<2 MiB VRAM).
    """
    from hyperflare_recipes.components import ring_commit as rc_mod
    from hyperflare_recipes.components.ring_commit import PreparedRingCommit

    device = torch.device("cuda", 0)
    torch.manual_seed(4204 + int(compact_staging))
    regions, batch, width, window, record = 4, 4, 6, 128, 528
    offsets = tuple(256 + layer * (window * record + 256) for layer in range(regions))
    backing_init = torch.full(
        (batch + 2, offsets[-1] + window * record + 256),
        0xA5,
        dtype=torch.uint8,
        device=device,
    )
    rows = torch.tensor([3, 1, 0, 4], dtype=torch.int64, device=device)
    starts = torch.tensor([127, 0, 99, 4095], dtype=torch.int64, device=device)
    counts = torch.tensor([6, 2, 5, 0], dtype=torch.int32, device=device)

    def _expected(base_backing: torch.Tensor, src_staging: torch.Tensor) -> torch.Tensor:
        expected = base_backing.cpu().clone()
        staged_cpu = src_staging.cpu().reshape(regions, batch, -1, record)
        staged_off = 0 if compact_staging else window
        for reg, dst_off in enumerate(offsets):
            for req, (row, start, ln) in enumerate(
                zip(rows.tolist(), starts.tolist(), counts.tolist())
            ):
                if row <= 0:
                    continue
                for tok in range(max(0, ln - window), ln):
                    pos_off = dst_off + ((start + tok) % window) * record
                    expected[row, pos_off : pos_off + record] = staged_cpu[
                        reg, req, staged_off + tok
                    ]
        return expected

    # 1. Aligned case: prove CAN_VEC8=True, BLOCK_I64=128, num_warps=2 actually trigger.
    backing = backing_init.clone()
    op = PreparedRingCommit(
        backing,
        offsets,
        rows,
        starts,
        token_capacity=width,
        window_tokens=window,
        record_bytes=record,
        compact_staging=compact_staging,
    )
    assert op._offsets_i64_aligned is True
    src = torch.randint(0, 256, op.staging.shape, dtype=torch.uint8, device=device)
    op.staging.copy_(src)
    expected = _expected(backing, src)

    seen_kwargs: list[dict[str, object]] = []
    orig_wrap = torch.library.wrap_triton

    def _spy_wrap(kernel):
        wrapped = orig_wrap(kernel)

        class _GridSpy:
            def __getitem__(self, grid):
                launcher = wrapped[grid]

                def _call(*args, **kwargs):
                    seen_kwargs.append(dict(kwargs))
                    return launcher(*args, **kwargs)

                return _call

        return _GridSpy()

    monkeypatch.setattr(rc_mod.torch.library, "wrap_triton", _spy_wrap)
    op(counts, staging=op.staging, rows=rows, starts=starts)
    torch.cuda.synchronize()
    monkeypatch.setattr(rc_mod.torch.library, "wrap_triton", orig_wrap)
    assert len(seen_kwargs) == 1
    assert seen_kwargs[0]["CAN_VEC8"] is True
    assert seen_kwargs[0]["BLOCK_I64"] == 128
    assert seen_kwargs[0]["num_warps"] == 2
    assert torch.equal(backing.cpu(), expected)

    # 2. Post-functional() compiled Inductor path on BOTH aligned and storage_offset=1 staging!
    op.functional()
    shape = op.staging_shape
    torch._dynamo.reset()

    def _run_commit(c, s, r, st):
        op(c, staging=s, rows=r, starts=st)

    compiled_commit = torch.compile(_run_commit, fullgraph=True)

    # 2a. Compiled aligned staging -> fast 8-byte int64 GPU path, 0-ULP.
    backing.copy_(backing_init)
    aligned_rt = src.clone()
    compiled_commit(counts, aligned_rt, rows, starts)
    torch.cuda.synchronize()
    assert torch.equal(backing.cpu(), expected)

    # 2b. Compiled unaligned runtime staging (storage_offset=1, contiguous, strides % 8 == 0)
    #     -> safe on-device byte fallback with ZERO view/misalignment error, 0-ULP!
    backing.copy_(backing_init)
    unaligned_rt = torch.empty(
        math.prod(shape) + 1, device=device, dtype=torch.uint8
    )[1:].view(shape)
    unaligned_rt.copy_(src)
    assert unaligned_rt.storage_offset() == 1
    compiled_commit(counts, unaligned_rt, rows, starts)
    torch.cuda.synchronize()
    assert torch.equal(backing.cpu(), expected)

    # 2c. Eager unaligned runtime staging -> 0-ULP.
    backing.copy_(backing_init)
    op(counts, staging=unaligned_rt, rows=rows, starts=starts)
    torch.cuda.synchronize()
    assert torch.equal(backing.cpu(), expected)

    # 3. Non-8B-multiple record_bytes (524B) -> CAN_VEC8=False byte path, 0-ULP.
    odd_rec = 524
    odd_offsets = tuple(256 + layer * (window * odd_rec + 256) for layer in range(2))
    odd_backing = torch.full(
        (batch + 2, odd_offsets[-1] + window * odd_rec + 256),
        0x5A,
        dtype=torch.uint8,
        device=device,
    )
    op_odd = PreparedRingCommit(
        odd_backing,
        odd_offsets,
        rows,
        starts,
        token_capacity=width,
        window_tokens=window,
        record_bytes=odd_rec,
        compact_staging=compact_staging,
    )
    assert op_odd._offsets_i64_aligned is False
    odd_src = torch.randint(0, 256, op_odd.staging.shape, dtype=torch.uint8, device=device)
    op_odd.staging.copy_(odd_src)
    odd_exp = odd_backing.cpu().clone()
    odd_staged_cpu = odd_src.cpu().reshape(2, batch, -1, odd_rec)
    staged_off = 0 if compact_staging else window
    for reg, dst_off in enumerate(odd_offsets):
        for req, (row, start, ln) in enumerate(
            zip(rows.tolist(), starts.tolist(), counts.tolist())
        ):
            if row <= 0:
                continue
            for tok in range(max(0, ln - window), ln):
                pos_off = dst_off + ((start + tok) % window) * odd_rec
                odd_exp[row, pos_off : pos_off + odd_rec] = odd_staged_cpu[
                    reg, req, staged_off + tok
                ]
    op_odd(counts, staging=op_odd.staging, rows=rows, starts=starts)
    torch.cuda.synchronize()
    assert torch.equal(odd_backing.cpu(), odd_exp)

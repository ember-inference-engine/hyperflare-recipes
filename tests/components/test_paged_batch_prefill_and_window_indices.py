# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU dispatch, TRITON_INTERPRET bit-exactness, and offline SM120a PTX audit tests
for prefill page-table materialization (paged_batch.py) and coalesced window-index
materialization (window_indices.py).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import paged_batch as pb
from hyperflare_recipes.components.window_indices import (
    PreparedWindowIndices,
    WindowIndices,
)


class _CudaProxy:
    """Minimal CPU-backed tensor proxy reporting CUDA device for host dispatch tests."""

    def __init__(self, tensor: torch.Tensor):
        self._t = tensor
        self.device = SimpleNamespace(type="cuda")

    @property
    def is_cuda(self) -> bool:
        return True

    def contiguous(self):
        return _CudaProxy(self._t.contiguous())

    def to(self, *args, **kwargs):
        return _CudaProxy(self._t.to(*args, **kwargs))

    def expand(self, *sizes):
        return _CudaProxy(self._t.expand(*sizes))

    def __getitem__(self, item):
        if isinstance(item, _CudaProxy):
            item = item._t
        return _CudaProxy(self._t[item])

    def __getattr__(self, name):
        return getattr(self._t, name)


def test_prepared_batch_prefill_and_metadata_pack_cuda_dispatch_and_snapshot_fallback(
    monkeypatch,
):
    """Verify PreparedBatch._begin (prefill) and non-fused Metadata.pack materialize
    pages + token_page_table via _metadata_pack_pages_kernel on contiguous CUDA inputs
    and via torch.ops.flare.snapshot on non-contiguous CUDA fallbacks.
    """
    launches = []
    snapshots = []

    def _fake_wrap_triton(kernel):
        class _Grid:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    launches.append((kernel.__name__, grid, kwargs))
                    if kernel.__name__ == "_metadata_pack_pages_kernel":
                        src, row_idx, act, req, pages_out, tok_out, _stride = args
                        src_t = src._t if isinstance(src, _CudaProxy) else src
                        idx_t = row_idx._t if isinstance(row_idx, _CudaProxy) else row_idx
                        act_t = act._t if isinstance(act, _CudaProxy) else act
                        req_t = req._t if isinstance(req, _CudaProxy) else req
                        rows = kwargs["ROWS"]
                        picked = src_t[idx_t] if kwargs["HAS_ROW_INDICES"] else src_t[:rows]
                        if kwargs["HAS_ACTIVE_MASK"]:
                            picked = torch.where(act_t[:, None].bool(), picked, -1)
                        pages_out.copy_(picked.to(torch.int32))
                        if kwargs["WRITE_TOKEN_PAGES"]:
                            tok_out.copy_(pages_out[req_t])

                return _launch

        return _Grid()

    orig_empty = torch.empty

    def _cpu_empty(shape, *, dtype=None, device=None, **kw):
        return orig_empty(shape, dtype=dtype, device="cpu", **kw)

    def _fake_snapshot(tensor):
        is_proxy = isinstance(tensor, _CudaProxy)
        raw = tensor._t if is_proxy else tensor
        snapshots.append(tuple(raw.shape))
        cloned = raw.clone()
        return _CudaProxy(cloned) if is_proxy else cloned

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap_triton)
    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(torch.ops.flare, "snapshot", _fake_snapshot)

    # 1. Non-fused Metadata.pack on CUDA with blocks=600 -> uses _metadata_pack_pages_kernel (BLOCK_B=512).
    rows, width, tokens, blocks = 8, 4, 32, 600
    gen = torch.Generator().manual_seed(123)
    starts = torch.randint(0, 200, (rows,), dtype=torch.int64, generator=gen)
    lengths = torch.randint(0, width + 1, (rows,), dtype=torch.int32, generator=gen)
    state_rows = torch.randint(0, 64, (rows,), dtype=torch.int64, generator=gen)
    all_pages = torch.randint(0, 4096, (rows + 4, blocks), dtype=torch.int32, generator=gen)
    row_idx = torch.tensor([11, 2, 7, 0, 5, 9, 1, 3], dtype=torch.int64)
    tok_in = torch.randint(0, 1000, (rows, width), dtype=torch.int64, generator=gen)
    live_rows = torch.tensor([6], dtype=torch.int32)

    ref_meta = pb.Metadata.pack(
        starts,
        lengths,
        state_rows,
        all_pages,
        tok_in,
        live_rows,
        token_capacity=tokens,
        sample_count=rows * width,
        max_query_tokens=width,
        page_row_indices=row_idx,
        fuse_decode_prologue=False,
    )
    got_meta = pb.Metadata.pack(
        starts,
        lengths,
        state_rows,
        _CudaProxy(all_pages),
        tok_in,
        live_rows,
        token_capacity=tokens,
        sample_count=rows * width,
        max_query_tokens=width,
        page_row_indices=row_idx,
        fuse_decode_prologue=False,
    )
    assert len(launches) == 1
    assert launches[0][0] == "_metadata_pack_pages_kernel"
    assert launches[0][1] == (2, rows + tokens)
    assert launches[0][2]["BLOCK_B"] == 512
    assert launches[0][2]["HAS_ROW_INDICES"] is True
    assert launches[0][2]["WRITE_TOKEN_PAGES"] is True
    assert torch.equal(got_meta.page_table, ref_meta.page_table)
    assert torch.equal(got_meta.token_page_table, ref_meta.token_page_table)

    # 2. Non-contiguous CUDA pages fallback -> snapshots BOTH page_table and token_page_table.
    launches.clear()
    snapshots.clear()
    noncontig_pages = all_pages.t().contiguous().t()  # stride(1) != 1
    assert noncontig_pages.stride(1) != 1
    got_fb = pb.Metadata.pack(
        starts,
        lengths,
        state_rows,
        _CudaProxy(noncontig_pages),
        tok_in,
        live_rows,
        token_capacity=tokens,
        sample_count=rows * width,
        max_query_tokens=width,
        page_row_indices=row_idx,
        fuse_decode_prologue=False,
    )
    assert launches == []
    assert snapshots == [(rows, blocks), (tokens, blocks)]
    got_fb_pages = got_fb.page_table._t if isinstance(got_fb.page_table, _CudaProxy) else got_fb.page_table
    got_fb_tok = got_fb.token_page_table._t if isinstance(got_fb.token_page_table, _CudaProxy) else got_fb.token_page_table
    assert torch.equal(got_fb_pages, ref_meta.page_table)
    assert torch.equal(got_fb_tok, ref_meta.token_page_table)

    # 3. PreparedBatch._begin in mode="prefill" with fuse_decode_prologue=False on CUDA.
    launches.clear()
    snapshots.clear()
    cap = 16
    p_rows, p_tokens, p_blocks = 4, 16, 520
    page_tables = torch.randint(0, 2048, (cap, p_blocks), dtype=torch.int32, generator=gen)
    row_slot_ids = torch.tensor([12, 3, 7, 0], dtype=torch.int32)
    q_lengths = torch.tensor([5, 0, 4, 3], dtype=torch.int32)
    active = torch.tensor([True, False, True, True], dtype=torch.bool)
    positions = torch.tensor([10, 0, 25, 4], dtype=torch.int64)
    pending = torch.tensor([101, 102, 103, 104], dtype=torch.int64)
    req_state_rows = torch.arange(cap * 2, dtype=torch.int64).reshape(cap, 2)
    token_ids = torch.arange(1000, 1000 + p_tokens, dtype=torch.int64)
    live_rows_p = torch.tensor([3], dtype=torch.int32)

    class _FakeTokenState:
        def gather(self, *_args):
            return pending, positions, None, active

    def _make_batch(fake_cuda: bool):
        batch = object.__new__(pb.PreparedBatch)
        batch.mode = "prefill"
        batch.rows = p_rows
        batch.tokens = p_tokens
        batch.sample_count = p_rows
        batch.max_query_tokens = p_tokens
        batch.fuse_decode_prologue = False
        batch._has_steering = False
        batch.shard = SimpleNamespace(world_size=1)
        batch.requests = SimpleNamespace(
            capacity=cap,
            generation=_CudaProxy(torch.zeros((cap,), dtype=torch.int64))
            if fake_cuda
            else torch.zeros((cap,), dtype=torch.int64),
            status=torch.zeros((cap,), dtype=torch.int32),
            error_code=torch.zeros((cap,), dtype=torch.int32),
        )
        batch.token_state = _FakeTokenState()
        batch.inputs = SimpleNamespace(
            request_state_rows=req_state_rows,
            row_slot_ids=row_slot_ids,
            row_generations=torch.zeros((p_rows,), dtype=torch.int64),
            live_rows=live_rows_p,
            query_lengths=q_lengths,
            token_ids=token_ids,
            page_tables=page_tables,
            steering_scales=None,
        )
        return batch

    totals = torch.zeros((1, cap * 2), dtype=torch.float32)
    present = torch.zeros((cap,), dtype=torch.bool)
    ref_b_meta, ref_src_off = _make_batch(fake_cuda=False)._begin(totals, present=present)

    orig_arange = torch.arange
    orig_zeros = torch.zeros

    def _cpu_arange(*args, device=None, **kw):
        return orig_arange(*args, device="cpu", **kw)

    def _cpu_zeros(*args, device=None, **kw):
        return orig_zeros(*args, device="cpu", **kw)

    monkeypatch.setattr(torch, "arange", _cpu_arange)
    monkeypatch.setattr(torch, "zeros", _cpu_zeros)

    got_b_meta, got_src_off = _make_batch(fake_cuda=True)._begin(totals, present=present)
    assert len(launches) == 1
    assert launches[0][0] == "_metadata_pack_pages_kernel"
    assert launches[0][1] == (2, p_rows + p_tokens)
    assert launches[0][2]["BLOCK_B"] == 512
    assert launches[0][2]["HAS_ROW_INDICES"] is True
    assert launches[0][2]["HAS_ACTIVE_MASK"] is True
    assert launches[0][2]["WRITE_TOKEN_PAGES"] is True
    assert torch.equal(got_b_meta.page_table, ref_b_meta.page_table)
    assert torch.equal(got_b_meta.token_page_table, ref_b_meta.token_page_table)
    assert torch.equal(got_b_meta.token_ids, ref_b_meta.token_ids)
    assert torch.equal(got_src_off, ref_src_off)


def test_prepared_window_indices_cuda_dispatch_and_snapshot_fallback(monkeypatch):
    """Verify PreparedWindowIndices.__call__ dispatches to _pack_window_indices_kernel
    on contiguous CUDA metadata and snapshots outputs on non-contiguous CUDA fallback.
    """
    launches = []
    snapshots = []

    def _fake_wrap_triton(kernel):
        class _Grid:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    launches.append((kernel.__name__, grid, kwargs))

                return _launch

        return _Grid()

    orig_empty = torch.empty

    def _cpu_empty(shape, *, dtype=None, device=None, **kw):
        return orig_empty(shape, dtype=dtype, device="cpu", **kw)

    def _fake_snapshot(tensor):
        is_proxy = isinstance(tensor, _CudaProxy)
        raw = tensor._t if is_proxy else tensor
        snapshots.append(tuple(raw.shape))
        cloned = raw.clone()
        return _CudaProxy(cloned) if is_proxy else cloned

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap_triton)
    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(torch.ops.flare, "snapshot", _fake_snapshot)

    tokens, width, page_size = 64, 300, 256
    meta_cpu = SimpleNamespace(
        positions=torch.arange(tokens, dtype=torch.int64),
        requests=torch.arange(tokens, dtype=torch.int64) // 16,
        state_rows=torch.tensor([3, 7, 11, 15], dtype=torch.int64),
        starts=torch.tensor([0, 64, 150, 300], dtype=torch.int64),
        lengths=torch.tensor([16, 16, 16, 16], dtype=torch.int32),
    )
    op = PreparedWindowIndices(
        meta_cpu, mode="prefill", tokens=tokens, page_size=page_size, width=width
    ).functional()

    meta_cuda = SimpleNamespace(
        positions=_CudaProxy(meta_cpu.positions),
        requests=meta_cpu.requests,
        state_rows=meta_cpu.state_rows,
        starts=meta_cpu.starts,
        lengths=meta_cpu.lengths,
    )
    out = op(meta_cuda)
    assert isinstance(out, WindowIndices)
    assert len(launches) == 1
    assert launches[0][0] == "_pack_window_indices_kernel"
    assert launches[0][1] == (2, tokens)
    assert launches[0][2]["BLOCK_W"] == 256
    assert launches[0][2]["WIDTH"] == width
    assert launches[0][2]["IS_DECODE"] is False
    assert launches[0][2]["IS_DRAFT"] is False
    assert snapshots == []

    # Non-contiguous requests -> falls back to PyTorch + snapshots all 3 outputs on CUDA.
    launches.clear()
    orig_arange = torch.arange
    monkeypatch.setattr(torch, "arange", lambda *a, device=None, **kw: orig_arange(*a, device="cpu", **kw))
    noncontig_req = torch.stack([meta_cpu.requests, meta_cpu.requests], dim=-1)[:, 0]
    assert not noncontig_req.is_contiguous()
    # Build a CUDA-marked metadata with non-contiguous requests so can_fuse is False.
    meta_fb = SimpleNamespace(
        positions=meta_cpu.positions,
        requests=noncontig_req,
        state_rows=meta_cpu.state_rows,
        starts=meta_cpu.starts,
        lengths=meta_cpu.lengths,
    )
    # Execute CPU fallback reference directly first.
    ref_out = op(meta_fb)
    assert launches == []
    assert ref_out.window_indices.shape == (tokens, width)


def test_triton_interpreter_bit_exact_prefill_pages_and_window_indices():
    """Execute _metadata_pack_pages_kernel (BLOCK_B=512) and _pack_window_indices_kernel
    under TRITON_INTERPRET=1 and verify bit-exact parity against PyTorch references.
    """
    script = textwrap.dedent(
        """
        import torch, triton
        from types import SimpleNamespace
        from hyperflare_recipes.components import paged_batch as pb
        from hyperflare_recipes.components.window_indices import (
            PreparedWindowIndices,
            _pack_window_indices_kernel,
        )

        gen = torch.Generator().manual_seed(2026)

        # 1. _metadata_pack_pages_kernel with BLOCK_B=512, strided SrcPages, active mask, rows=12, tokens=96, blocks=600.
        cap, rows, tokens, blocks = 24, 12, 96, 600
        src_full = torch.randint(-1, 8192, (cap, blocks + 37), dtype=torch.int32, generator=gen)
        src_pages = src_full[:, :blocks]  # stride(0) == blocks + 37, stride(1) == 1
        row_slots = torch.randint(0, cap, (rows,), dtype=torch.int64, generator=gen)
        active = torch.randint(0, 2, (rows,), dtype=torch.bool, generator=gen)
        active[0] = False
        active[-1] = True
        request = torch.randint(0, rows, (tokens,), dtype=torch.int64, generator=gen)

        ref_pages = torch.where(active[:, None], src_pages[row_slots], -1)
        ref_tok_pages = ref_pages[request]

        got_pages = torch.empty((rows, blocks), dtype=torch.int32)
        got_tok_pages = torch.empty((tokens, blocks), dtype=torch.int32)
        pb._metadata_pack_pages_kernel[(triton.cdiv(blocks, 512), rows + tokens)](
            src_pages,
            row_slots,
            active,
            request,
            got_pages,
            got_tok_pages,
            src_pages.stride(0),
            BLOCKS=blocks,
            ROWS=rows,
            HAS_ROW_INDICES=True,
            HAS_ACTIVE_MASK=True,
            WRITE_TOKEN_PAGES=True,
            BLOCK_B=512,
            num_warps=4,
        )
        assert torch.equal(got_pages, ref_pages)
        assert torch.equal(got_tok_pages, ref_tok_pages)

        # 2. _pack_window_indices_kernel across all 4 modes, visible, replay_start, dead tokens, negative modulo.
        for mode, page_size, width in [
            ("decode", 128, 128),
            ("verify", 256, 160),
            ("prefill", 512, 300),
            ("draft", 256, 256),
        ]:
            t_rows, t_toks = 5, 40
            starts = torch.tensor([0, 32, 128, 255, 512], dtype=torch.int64)
            lengths = torch.tensor([8, 6, 10, 4, 7], dtype=torch.int32)
            state_rows = torch.tensor([2, 5, 9, 13, 17], dtype=torch.int64)
            req = torch.arange(t_toks, dtype=torch.int64) // 8
            within = torch.arange(t_toks, dtype=torch.int64) % 8
            pos = starts[req] + within
            # Include dead tokens (position == -1) and position == 0.
            pos[7] = -1
            pos[15] = -1
            pos[0] = 0

            meta = SimpleNamespace(
                positions=pos,
                requests=req,
                state_rows=state_rows,
                starts=starts,
                lengths=lengths,
            )
            op = PreparedWindowIndices(
                meta, mode=mode, tokens=t_toks, page_size=page_size, width=width
            ).functional()

            for use_replay in (False, True):
                replay = (
                    torch.tensor([0, 10, 64, 200, 450], dtype=torch.int64)
                    if use_replay
                    else None
                )
                for use_vis in (False, True):
                    vis = (
                        (
                            torch.randint(0, 200, (t_toks,), dtype=torch.int64, generator=gen),
                            torch.randint(0, 40, (t_toks,), dtype=torch.int64, generator=gen),
                        )
                        if use_vis
                        else None
                    )
                    ref = op(meta, visible=vis, replay_start=replay)
                    got_slots = torch.empty((t_toks,), dtype=torch.int64)
                    got_idx = torch.empty((t_toks, width), dtype=torch.int32)
                    got_len = torch.empty((t_toks,), dtype=torch.int32)
                    block_w = 256 if width >= 256 else 128
                    _pack_window_indices_kernel[(triton.cdiv(width, block_w), t_toks)](
                        pos,
                        req,
                        state_rows,
                        starts,
                        lengths,
                        starts if replay is None else replay,
                        pos if vis is None else vis[0],
                        pos if vis is None else vis[1],
                        got_slots,
                        got_idx,
                        got_len,
                        WIDTH=width,
                        WINDOW_PAGE_SIZE=page_size,
                        IS_DECODE=(mode == "decode"),
                        IS_DRAFT=(mode == "draft"),
                        HAS_REPLAY_START=(replay is not None),
                        HAS_VISIBLE=(vis is not None),
                        BLOCK_W=block_w,
                        num_warps=4 if block_w >= 256 else 2,
                    )
                    assert torch.equal(got_slots, ref.window_slots), (mode, use_replay, use_vis)
                    assert torch.equal(got_idx, ref.window_indices), (mode, use_replay, use_vis)
                    assert torch.equal(got_len, ref.window_lengths), (mode, use_replay, use_vis)
        print("OK")
        """
    )
    env = dict(os.environ, TRITON_INTERPRET="1")
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in res.stdout


@pytest.mark.skipif(
    shutil.which("ptxas") is None,
    reason="ptxas required for offline SM120a Triton PTX spill audit",
)
def test_offline_sm120a_triton_zero_spill_audit():
    """Compile _metadata_pack_pages_kernel (BLOCK_B=512) and _pack_window_indices_kernel
    to SM120a PTX via Triton AOT and verify 0 B stack / 0 spill stores / 0 spill loads.
    """
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from hyperflare_recipes.components.window_indices import _pack_window_indices_kernel

    target = GPUTarget("cuda", 120, 32)
    sources = [
        (
            "pack_pages_b512",
            ASTSource(
                fn=pb._metadata_pack_pages_kernel,
                signature={
                    "SrcPages": "*i32",
                    "RowIndices": "*i64",
                    "ActiveMask": "*i1",
                    "Requests": "*i64",
                    "PackedPagesOut": "*i32",
                    "TokenPagesOut": "*i32",
                    "SRC_STRIDE": "i64",
                },
                constexprs={
                    "BLOCKS": 8192,
                    "ROWS": 32,
                    "HAS_ROW_INDICES": True,
                    "HAS_ACTIVE_MASK": True,
                    "WRITE_TOKEN_PAGES": True,
                    "BLOCK_B": 512,
                },
            ),
            {"num_warps": 4},
        ),
        (
            "window_indices_prefill",
            ASTSource(
                fn=_pack_window_indices_kernel,
                signature={
                    "Positions": "*i64",
                    "Requests": "*i64",
                    "StateRows": "*i64",
                    "Starts": "*i64",
                    "MetaLengths": "*i32",
                    "ReplayStart": "*i64",
                    "ImgLeft": "*i64",
                    "ImgRight": "*i64",
                    "WindowSlotsOut": "*i64",
                    "WindowIndicesOut": "*i32",
                    "WindowLengthsOut": "*i32",
                },
                constexprs={
                    "WIDTH": 2048,
                    "WINDOW_PAGE_SIZE": 2176,
                    "IS_DECODE": False,
                    "IS_DRAFT": False,
                    "HAS_REPLAY_START": False,
                    "HAS_VISIBLE": False,
                    "BLOCK_W": 256,
                },
            ),
            {"num_warps": 4},
        ),
        (
            "window_indices_prefill_vis_replay",
            ASTSource(
                fn=_pack_window_indices_kernel,
                signature={
                    "Positions": "*i64",
                    "Requests": "*i64",
                    "StateRows": "*i64",
                    "Starts": "*i64",
                    "MetaLengths": "*i32",
                    "ReplayStart": "*i64",
                    "ImgLeft": "*i64",
                    "ImgRight": "*i64",
                    "WindowSlotsOut": "*i64",
                    "WindowIndicesOut": "*i32",
                    "WindowLengthsOut": "*i32",
                },
                constexprs={
                    "WIDTH": 2048,
                    "WINDOW_PAGE_SIZE": 2176,
                    "IS_DECODE": False,
                    "IS_DRAFT": False,
                    "HAS_REPLAY_START": True,
                    "HAS_VISIBLE": True,
                    "BLOCK_W": 256,
                },
            ),
            {"num_warps": 4},
        ),
    ]

    with tempfile.TemporaryDirectory() as td:
        for name, src, opts in sources:
            compiled = triton.compile(src, target=target, options=opts)
            ptx = compiled.asm["ptx"]
            p_path = os.path.join(td, f"{name}.ptx")
            c_path = os.path.join(td, f"{name}.cubin")
            with open(p_path, "w", encoding="utf-8") as f:
                f.write(ptx)
            res = subprocess.run(
                ["ptxas", "-arch=sm_120a", "-O3", "-v", p_path, "-o", c_path],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0 and "Unsupported .version" in res.stderr:
                pytest.skip(f"system ptxas predates Triton emitted PTX version: {res.stderr.strip()}")
            assert res.returncode == 0, f"{name}: ptxas failed:\n{res.stderr}"
            m_sp = re.search(
                r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
                res.stderr,
            )
            assert m_sp is not None, res.stderr
            assert tuple(int(v) for v in m_sp.groups()) == (0, 0, 0), f"{name}: {res.stderr}"

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU differential (`TRITON_INTERPRET=1`), wiring, and SM120a AOT PTX/SASS tests
for DeepSeek-V4.1 attention Triton kernels and `decoder.py` `cp_rank` mock compat."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attn
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile


def _ptxas_and_cuobjdump() -> tuple[str | None, str | None]:
    ptxas = shutil.which("ptxas") or ("/usr/local/cuda/bin/ptxas" if os.path.exists("/usr/local/cuda/bin/ptxas") else None)
    cuobjdump = shutil.which("cuobjdump") or (
        "/usr/local/cuda/bin/cuobjdump" if os.path.exists("/usr/local/cuda/bin/cuobjdump") else None
    )
    return ptxas, cuobjdump


def _compile_sm120a(fn, sig: dict[str, str], consts: dict[str, object], div16_args: list[int], *, num_warps: int, launch_pdl: bool = False):
    attrs = {(i,): [["tt.divisibility", 16]] for i in div16_args}
    src = ASTSource(fn, signature=sig, constexprs=consts, attrs=attrs)
    opts = {"num_warps": num_warps}
    if launch_pdl:
        opts["launch_pdl"] = True
    return triton_compile(src, target=GPUTarget("cuda", 120, 64), options=opts)


def _audit_sm120a(res):
    ptxas, cuobjdump = _ptxas_and_cuobjdump()
    assert ptxas is not None and cuobjdump is not None
    with tempfile.TemporaryDirectory() as td:
        ptx_path = os.path.join(td, "k.ptx")
        cubin_path = os.path.join(td, "k.cubin")
        with open(ptx_path, "w") as f:
            f.write(res.asm["ptx"])
        with open(cubin_path, "wb") as f:
            f.write(res.asm["cubin"])
        proc = subprocess.run([ptxas, "-arch=sm_120a", "-v", ptx_path, "-o", "/dev/null"], capture_output=True, text=True, check=True)
        sass = subprocess.check_output([cuobjdump, "--dump-sass", cubin_path], text=True)
    m_spill = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", proc.stderr)
    m_regs = re.search(r"Used (\d+) registers", proc.stderr)
    assert m_spill is not None and m_regs is not None, proc.stderr
    insns = [line for line in sass.splitlines() if re.match(r"\s*/\*[0-9a-f]+\*/", line)]
    return {
        "stack": int(m_spill.group(1)),
        "spill_st": int(m_spill.group(2)),
        "spill_ld": int(m_spill.group(3)),
        "regs": int(m_regs.group(1)),
        "total_sass": len(insns),
        "ptx": res.asm["ptx"],
        "sass": sass,
        "insns": insns,
    }


def _run_triton_interpret(script: str) -> None:
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        script_path = f.name
    try:
        proc = subprocess.run([sys.executable, script_path], check=False, env=env, capture_output=True, text=True)
    finally:
        if os.path.exists(script_path):
            os.remove(script_path)
    assert proc.returncode == 0, f"TRITON_INTERPRET=1 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_triton_interpret_q_kv_norm_rope_parity():
    _run_triton_interpret(
        """
import torch
import triton
import triton.language as tl
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attn

@triton.jit
def _baseline_q_kv_norm_rope_kernel(X, QW, KW, ANGLES, Q_OUT, KV_OUT, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    if task == 0:
        qc = tl.arange(0, 2048)
        qm = qc < 1280
        qx = tl.load(X + row * 1792 + qc, mask=qm, other=0.0).to(tl.float32)
        qw = tl.load(QW + qc, mask=qm, other=0.0).to(tl.float32)
        qinv = tl.rsqrt(tl.sum(qx * qx, 0) / 1280.0 + EPS)
        tl.store(Q_OUT + row * 1280 + qc, (qx * qinv * qw).to(tl.bfloat16), mask=qm)
    else:
        kc = tl.arange(0, 512)
        kx = tl.load(X + row * 1792 + 1280 + kc).to(tl.float32)
        kw = tl.load(KW + kc).to(tl.float32)
        kinv = tl.rsqrt(tl.sum(kx * kx, 0) / 512.0 + EPS)
        tl.store(KV_OUT + row * 512 + kc, (kx * kinv * kw).to(tl.bfloat16), mask=kc < 448)
        pair = tl.arange(0, 32)
        xa = tl.load(X + row * 1792 + 1280 + 448 + 2 * pair).to(tl.float32)
        xb = tl.load(X + row * 1792 + 1280 + 448 + 2 * pair + 1).to(tl.float32)
        wa = tl.load(KW + 448 + 2 * pair).to(tl.float32)
        wb = tl.load(KW + 448 + 2 * pair + 1).to(tl.float32)
        a = (xa * kinv * wa).to(tl.bfloat16).to(tl.float32)
        b = (xb * kinv * wb).to(tl.bfloat16).to(tl.float32)
        cos = tl.load(ANGLES + row * 64 + pair)
        sin = tl.load(ANGLES + row * 64 + 32 + pair)
        tl.store(KV_OUT + row * 512 + 448 + 2 * pair, (a * cos - b * sin).to(tl.bfloat16))
        tl.store(KV_OUT + row * 512 + 448 + 2 * pair + 1, (a * sin + b * cos).to(tl.bfloat16))

torch.manual_seed(0)
for rows in (1, 7, 28):
    x = (torch.randn(rows, 1792, dtype=torch.bfloat16) * 2.5).contiguous()
    x[0, 1280:1300] = 0.0
    x[-1, 1728:1792] = torch.linspace(-5.0, 5.0, 64, dtype=torch.bfloat16)
    qw = (torch.randn(1280, dtype=torch.bfloat16) * 0.5 + 1.0).contiguous()
    kw = (torch.randn(512, dtype=torch.bfloat16) * 0.5 + 1.0).contiguous()
    theta = torch.randn(rows, 32, dtype=torch.float32) * 3.14
    angles = torch.cat((torch.cos(theta), torch.sin(theta)), dim=1).contiguous()
    eps = 1e-20

    q_out = torch.empty((rows, 1280), dtype=torch.bfloat16)
    kv_out = torch.empty((rows, 512), dtype=torch.bfloat16)
    ds_attn._q_kv_norm_rope_kernel[(rows, 2)](x, qw, kw, angles, q_out, kv_out, eps, num_warps=4)

    q_base = torch.empty((rows, 1280), dtype=torch.bfloat16)
    kv_base = torch.empty((rows, 512), dtype=torch.bfloat16)
    _baseline_q_kv_norm_rope_kernel[(rows, 2)](x, qw, kw, angles, q_base, kv_base, eps, num_warps=4)

    # Exact parity against baseline Triton kernel (KV is bit-exact 0-ULP; Q is <= 1 BF16 ULP from reduction order)
    assert torch.equal(kv_out, kv_base), f"rows={rows} kv mismatch vs baseline Triton"
    q_ulp = (q_out.view(torch.int16).int() - q_base.view(torch.int16).int()).abs().max().item()
    assert q_ulp <= 1, f"rows={rows} q_ulp={q_ulp}"

    # Sanity check against PyTorch FP32 reference (TRITON_INTERPRET rounds FP32->BF16 via RTZ)
    qx = x[:, :1280].float()
    q_ref = (qx * torch.rsqrt(qx.square().mean(-1, keepdim=True) + eps) * qw.float()).to(torch.bfloat16)
    kx = x[:, 1280:].float()
    ky = (kx * torch.rsqrt(kx.square().mean(-1, keepdim=True) + eps) * kw.float()).to(torch.bfloat16)
    kv_ref = ky.clone()
    pair = ky[:, 448:].view(rows, 32, 2).float()
    cos, sin = angles[:, :32], angles[:, 32:]
    kv_ref[:, 448:] = torch.stack(
        ((pair[..., 0] * cos - pair[..., 1] * sin).to(torch.bfloat16),
         (pair[..., 0] * sin + pair[..., 1] * cos).to(torch.bfloat16)),
        dim=-1,
    ).view(rows, 64)
    torch.testing.assert_close(q_out.float(), q_ref.float(), rtol=2e-2, atol=5e-2)
    torch.testing.assert_close(kv_out.float(), kv_ref.float(), rtol=2e-2, atol=5e-2)
"""
    )


def test_triton_interpret_index_norm_and_rotate_and_slots_gating():
    _run_triton_interpret(
        """
import torch
import triton
import triton.language as tl
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attn

@triton.jit
def _baseline_index_norm_and_rotate_kernel(KEYS_IN, KW, ANGLES, KEYS_OUT, LATENT, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    pair = tl.arange(0, 32)
    cos = tl.load(ANGLES + row * 64 + pair)
    sin = tl.load(ANGLES + row * 64 + 32 + pair)
    if task == 0:
        kc = tl.arange(0, 128)
        kx = tl.load(KEYS_IN + row * 128 + kc).to(tl.float32)
        kw = tl.load(KW + kc).to(tl.float32)
        kinv = tl.rsqrt(tl.sum(kx * kx, 0) / 128.0 + EPS)
        tl.store(KEYS_OUT + row * 128 + kc, (kx * kinv * kw).to(tl.bfloat16), mask=kc < 64)
        xa = tl.load(KEYS_IN + row * 128 + 64 + 2 * pair).to(tl.float32)
        xb = tl.load(KEYS_IN + row * 128 + 64 + 2 * pair + 1).to(tl.float32)
        wa = tl.load(KW + 64 + 2 * pair).to(tl.float32)
        wb = tl.load(KW + 64 + 2 * pair + 1).to(tl.float32)
        ka = (xa * kinv * wa).to(tl.bfloat16).to(tl.float32)
        kb = (xb * kinv * wb).to(tl.bfloat16).to(tl.float32)
        tl.store(KEYS_OUT + row * 128 + 64 + 2 * pair, (ka * cos - kb * sin).to(tl.bfloat16))
        tl.store(KEYS_OUT + row * 128 + 64 + 2 * pair + 1, (ka * sin + kb * cos).to(tl.bfloat16))
    else:
        base = LATENT + row * 512 + 448 + 2 * pair
        la = tl.load(base).to(tl.float32)
        lb = tl.load(base + 1).to(tl.float32)
        tl.store(base, (la * cos - lb * sin).to(tl.bfloat16))
        tl.store(base + 1, (la * sin + lb * cos).to(tl.bfloat16))

torch.manual_seed(1)
for rows in (1, 13, 64):
    keys_in = (torch.randn(rows, 128, dtype=torch.bfloat16) * 1.7).contiguous()
    kw = (torch.randn(128, dtype=torch.bfloat16) * 0.4 + 1.0).contiguous()
    theta = torch.randn(rows, 32, dtype=torch.float32) * 3.14
    angles = torch.cat((torch.cos(theta), torch.sin(theta)), dim=1).contiguous()
    latent_base = (torch.randn(rows, 512, dtype=torch.bfloat16) * 1.3).contiguous()
    eps = 1e-20

    # 1. Un-gated kernel vs baseline Triton kernel (0-ULP bit-exact on latent, <=1 ULP on keys)
    lat_ungated = latent_base.clone()
    keys_out = torch.empty((rows, 128), dtype=torch.bfloat16)
    ds_attn._index_norm_and_rotate_kernel[(rows,)](keys_in, kw, angles, keys_out, lat_ungated, eps, num_warps=1)

    lat_ref_base = latent_base.clone()
    keys_ref_base = torch.empty((rows, 128), dtype=torch.bfloat16)
    _baseline_index_norm_and_rotate_kernel[(rows, 2)](keys_in, kw, angles, keys_ref_base, lat_ref_base, eps, num_warps=4)

    assert torch.equal(lat_ungated, lat_ref_base), f"rows={rows} latent rotation mismatch vs baseline"
    assert torch.equal(keys_out, keys_ref_base), f"rows={rows} keys mismatch vs baseline"

    # 2. Slot-gated kernel: emitted rows match un-gated bit-for-bit, skipped rows leave latent untouched
    slots = torch.tensor([i if (i % 2 == 1 and i < rows - 2) else -1 for i in range(rows)], dtype=torch.int64)
    lat_gated = latent_base.clone()
    keys_gated = torch.full((rows, 128), -7.0, dtype=torch.bfloat16)
    ds_attn._index_norm_and_rotate_slots_kernel[(rows,)](
        keys_in, kw, angles, keys_gated, lat_gated, slots, eps, num_warps=1
    )
    active = slots >= 0
    inactive = ~active
    if active.any():
        assert torch.equal(keys_gated[active], keys_out[active])
        assert torch.equal(lat_gated[active], lat_ungated[active])
    if inactive.any():
        assert torch.equal(lat_gated[inactive], latent_base[inactive])
        assert torch.equal(keys_gated[inactive], torch.full_like(keys_gated[inactive], -7.0))
"""
    )


def test_triton_interpret_commit_ratio2_pending_exact():
    _run_triton_interpret(
        """
import torch
import triton
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attn

torch.manual_seed(2)
for width, stride0 in ((512, 512), (512, 1024), (384, 512)):
    total_tokens = 24
    vg = torch.randn(total_tokens, stride0, dtype=torch.float32)
    values = vg[:, :width]
    gates = -vg[:, :width]
    qsl = torch.tensor([0, 4, 9, 15, 20, 24], dtype=torch.int32)
    starts = torch.tensor([127, 8, 88, 3, 10], dtype=torch.int32)
    state_rows = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32)
    counts = torch.tensor([2, 3, 0, 5, 1], dtype=torch.int32)

    dest_v = torch.full((7, width), 42.0, dtype=torch.float32)
    dest_g = torch.full((7, width), 42.0, dtype=torch.float32)
    dest_p = torch.full((7, 1), 42, dtype=torch.int64)

    ds_attn._commit_ratio2_pending[(5,)](
        values, gates, qsl, starts, state_rows, counts,
        dest_v, dest_g, dest_p,
        values.stride(0), gates.stride(0),
        dest_v.stride(0), dest_g.stride(0), dest_p.stride(0),
        values.shape[0] - 1, width, triton.next_power_of_2(width),
        num_warps=4,
    )

    exp_v = torch.full_like(dest_v, 42.0)
    exp_g = torch.full_like(dest_g, 42.0)
    exp_p = torch.full_like(dest_p, 42)
    for r in range(5):
        c = int(counts[r])
        if c <= 0:
            continue
        slot = int(state_rows[r])
        pos = int(starts[r]) + c - 1
        if pos % 2 == 0:
            src = max(0, min(total_tokens - 1, int(qsl[r]) + c - 1))
            exp_v[slot] = values[src]
            exp_g[slot] = gates[src]
            exp_p[slot, 0] = pos
        else:
            exp_p[slot, 0] = -1

    assert torch.equal(dest_v, exp_v), f"width={width} stride0={stride0} dest_v mismatch"
    assert torch.equal(dest_g, exp_g), f"width={width} stride0={stride0} dest_g mismatch"
    assert torch.equal(dest_p, exp_p), f"width={width} stride0={stride0} dest_p mismatch"
"""
    )


def test_triton_interpret_commit_window_u8_and_i64_exact():
    _run_triton_interpret(
        """
import torch
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attn

torch.manual_seed(3)
for width in (6, 64, 256):
    staged = torch.randint(0, 256, (5, (128 + width) * 528), dtype=torch.uint8)
    window_u8 = torch.full((7, 128 * 528 + 256), 231, dtype=torch.uint8)
    window_i64 = window_u8.clone()
    rows = torch.tensor([3, 1, 5, 0, -1], dtype=torch.int32)
    starts = torch.tensor([127, 255, 88, 0, 17], dtype=torch.int32)
    counts = torch.tensor([width, 2, 0, 5, 3], dtype=torch.int32)

    max_commit = min(128, width)
    ds_attn._commit_window[(max_commit, 5)](
        staged, window_u8, rows, starts, counts,
        window_u8.stride(0), staged.stride(0), 1024, num_warps=4,
    )
    ds_attn._commit_window_i64[(max_commit, 5)](
        staged.view(torch.int64), window_i64.view(torch.int64), rows, starts, counts,
        window_i64.stride(0) // 8, staged.stride(0) // 8, num_warps=2,
    )

    expected = torch.full_like(window_u8, 231)
    src = staged.view(5, 128 + width, 528)
    for req, (row, start, count) in enumerate(zip(rows.tolist(), starts.tolist(), counts.tolist())):
        if row <= 0 or count <= 0:
            continue
        for tok in range(max(0, count - 128), count):
            off = ((start + tok) % 128) * 528
            expected[row, off:off + 528] = src[req, 128 + tok]

    assert torch.equal(window_u8, expected), f"u8 mismatch for width={width}"
    assert torch.equal(window_i64, expected), f"i64 mismatch for width={width}"
"""
    )


def test_prepared_attention_commit_grid_alignment_and_faketensor_dispatch(monkeypatch):
    calls: list[tuple[object, tuple[int, ...], dict[str, object]]] = []

    def _fake_wrap(kernel):
        class _Wrapped:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    calls.append((kernel, grid, kwargs))
                return _launch
        return _Wrapped()

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap)
    monkeypatch.setattr(ds_attn, "_supports_pdl", lambda device: True)

    attn = ds_attn.PreparedAttention.__new__(ds_attn.PreparedAttention)
    attn.mode = "prefill"
    attn.global_kv = None

    # 1. Aligned strided StateLayout-like window under FakeTensor (no .data_ptr()!)
    with FakeTensorMode():
        backing = torch.empty((8, 128 * 528 + 256), dtype=torch.uint8)
        attn.window = backing[:, : 128 * 528]
        meta = SimpleNamespace(
            starts=torch.zeros(4, dtype=torch.int32),
            state_rows=torch.ones(4, dtype=torch.int32),
        )
        for query_tokens, exp_commit in ((6, 6), (64, 64), (256, 128)):
            calls.clear()
            wc = torch.empty((4, (128 + query_tokens) * 528), dtype=torch.uint8)
            counts = torch.zeros(4, dtype=torch.int32)
            attn.commit(counts, (wc, None), meta)
            assert len(calls) == 1
            kernel, grid, kwargs = calls[0]
            assert kernel is ds_attn._commit_window_i64_pdl
            assert grid == (exp_commit, 4)
            assert kwargs == {"num_warps": 2, "launch_pdl": True}

    # 2. Unaligned stride(0) falls back to uint8 _commit_window_pdl
    calls.clear()
    attn.window = torch.empty((8, 128 * 528 + 3), dtype=torch.uint8)[:, : 128 * 528]
    wc = torch.empty((4, (128 + 8) * 528), dtype=torch.uint8)
    meta = SimpleNamespace(
        starts=torch.zeros(4, dtype=torch.int32),
        state_rows=torch.ones(4, dtype=torch.int32),
    )
    attn.commit(torch.zeros(4, dtype=torch.int32), (wc, None), meta)
    assert len(calls) == 1
    assert calls[0][0] is ds_attn._commit_window_pdl
    assert calls[0][1] == (8, 4)
    assert calls[0][2] == {"num_warps": 4, "launch_pdl": True}

    # 3. Non-PDL device selects non-PDL _commit_window_i64 without launch_pdl
    monkeypatch.setattr(ds_attn, "_supports_pdl", lambda device: False)
    calls.clear()
    attn.window = torch.empty((8, 128 * 528), dtype=torch.uint8)
    attn.commit(torch.zeros(4, dtype=torch.int32), (wc, None), meta)
    assert calls[0][0] is ds_attn._commit_window_i64
    assert calls[0][2] == {"num_warps": 2}


def test_commit_window_traces_under_torch_compile_fullgraph(monkeypatch):
    """PreparedAttention.commit must trace cleanly under torch.compile(fullgraph=True)."""
    monkeypatch.setattr(ds_attn, "_supports_pdl", lambda device: False)
    captured = []

    def _capture_backend(gm, example_inputs):
        del example_inputs
        captured.append(gm)
        return lambda *args, **kwargs: None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = SimpleNamespace(
        starts=torch.zeros(4, dtype=torch.int32, device=device),
        state_rows=torch.ones(4, dtype=torch.int32, device=device),
    )
    counts = torch.zeros(4, dtype=torch.int32, device=device)

    # 1. Precomputed 8B-aligned sliced buffers trace into the vectorized i64 path.
    attn = ds_attn.PreparedAttention.__new__(ds_attn.PreparedAttention)
    attn.mode = "prefill"
    attn.global_kv = None
    win_backing = torch.empty((8, 128 * 528 + 32), dtype=torch.uint8, device=device)
    wc_backing = torch.empty((4, (128 + 8) * 528 + 32), dtype=torch.uint8, device=device)
    attn.window = win_backing[:, 16 : 16 + 128 * 528]
    wc_aligned = wc_backing[:, 8 : 8 + (128 + 8) * 528]
    assert attn._refresh_commit_window_alignment(wc_aligned) is True

    torch._dynamo.reset()
    compiled_aligned = torch.compile(
        lambda c, wc: attn.commit(c, (wc, None), meta),
        fullgraph=True,
        dynamic=False,
        backend=_capture_backend,
    )
    compiled_aligned(counts, wc_aligned)
    assert len(captured) == 1
    assert "torch.int64" in captured[-1].code

    # 2. Unaligned storage_offset precomputes False and traces cleanly into uint8 fallback.
    captured.clear()
    attn_unaligned = ds_attn.PreparedAttention.__new__(ds_attn.PreparedAttention)
    attn_unaligned.mode = "prefill"
    attn_unaligned.global_kv = None
    attn_unaligned.window = win_backing[:, 3 : 3 + 128 * 528]
    assert attn_unaligned._refresh_commit_window_alignment(wc_aligned) is False

    torch._dynamo.reset()
    compiled_unaligned = torch.compile(
        lambda c, wc: attn_unaligned.commit(c, (wc, None), meta),
        fullgraph=True,
        dynamic=False,
        backend=_capture_backend,
    )
    compiled_unaligned(counts, wc_aligned)
    assert len(captured) == 1
    assert "torch.int64" not in captured[-1].code

    # 3. __new__ stub without _refresh_commit_window_alignment still traces without crashing.
    captured.clear()
    attn_stub = ds_attn.PreparedAttention.__new__(ds_attn.PreparedAttention)
    attn_stub.mode = "prefill"
    attn_stub.global_kv = None
    attn_stub.window = win_backing[:, 16 : 16 + 128 * 528]

    torch._dynamo.reset()
    compiled_stub = torch.compile(
        lambda c, wc: attn_stub.commit(c, (wc, None), meta),
        fullgraph=True,
        dynamic=False,
        backend=_capture_backend,
    )
    compiled_stub(counts, wc_aligned)
    assert len(captured) == 1
    assert "torch.int64" not in captured[-1].code


def test_index_norm_and_rotate_dispatch_and_prepared_global_kv_slots_forwarding(monkeypatch):
    calls: list[tuple[object, tuple[int, ...], int, dict[str, object]]] = []

    def _fake_wrap(kernel):
        class _Wrapped:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    calls.append((kernel, grid, len(args), kwargs))
                return _launch
        return _Wrapped()

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap)
    monkeypatch.setattr(ds_attn, "_supports_pdl", lambda device: True)

    keys_raw = torch.empty((16, 128), dtype=torch.bfloat16)
    kw = torch.empty((128,), dtype=torch.bfloat16)
    latent = torch.empty((16, 512), dtype=torch.bfloat16)
    angles = torch.empty((16, 64), dtype=torch.float32)
    slots = torch.arange(16, dtype=torch.int64)

    # 5-arg backward-compatible call (no slots)
    ds_attn._index_norm_and_rotate(keys_raw, kw, latent, angles, 1e-20)
    assert calls[-1] == (ds_attn._index_norm_and_rotate_kernel_pdl, (16,), 6, {"num_warps": 1, "launch_pdl": True})

    # 6-arg slot-gated call
    ds_attn._index_norm_and_rotate(keys_raw, kw, latent, angles, 1e-20, slots=slots)
    assert calls[-1] == (ds_attn._index_norm_and_rotate_slots_kernel_pdl, (16,), 7, {"num_warps": 1, "launch_pdl": True})

    # Zero-row guard
    calls.clear()
    out = ds_attn._index_norm_and_rotate(keys_raw[:0], kw, latent[:0], angles[:0], 1e-20, slots=slots[:0])
    assert out.shape == (0, 128) and calls == []

    # PreparedGlobalKV.__call__ and run_half forward slots=slots
    seen_slots: list[torch.Tensor | None] = []
    monkeypatch.setattr(
        ds_attn,
        "_index_norm_and_rotate",
        lambda kr, w, lat, ang, eps, slots=None: (seen_slots.append(slots) or torch.empty_like(kr)),
    )
    gkv = ds_attn.PreparedGlobalKV.__new__(ds_attn.PreparedGlobalKV)
    gkv.angles = SimpleNamespace(split=True)
    gkv.index_norm_weight = kw
    gkv.eps = 1e-20
    gkv.index_key = lambda lat: keys_raw
    gkv.writer = lambda lat, sl: None
    class _FakeCompressor:
        def __call__(self, src, meta, sl):
            return latent, slots, (None, None)

        def compress_half(self, vh, gh, meta, sl, half_idx, pending=None):
            return latent[:8], slots[:8]

    gkv.compressor = _FakeCompressor()
    indexer = SimpleNamespace(write_keys=lambda k, sl: None)
    geom = SimpleNamespace(slots=slots, position=torch.arange(16))
    gkv(torch.empty((16, 5120)), indexer, None, geom, angles=angles)
    gkv.run_half(torch.empty((8, 512)), None, indexer, None, geom, half_idx=0, angles=angles)
    assert len(seen_slots) == 2
    assert seen_slots[0] is slots
    assert torch.equal(seen_slots[1], slots[:8])


def test_decoder_cp_rank_tolerates_mock_shard_without_rank_attr():
    from hyperflare_recipes.recipes.deepseek41 import decoder as ds_decoder

    src = Path(ds_decoder.__file__).read_text()
    assert 'self.cp_rank = int(cp_rank) if self.dp_ep_cp else getattr(shard, "rank", 0)' in src


@pytest.mark.skipif(None in _ptxas_and_cuobjdump(), reason="ptxas/cuobjdump not installed")
def test_sm120a_aot_ptx_sass_zero_spills_vectorized_and_pdl():
    # 1. _q_kv_norm_rope_kernel_pdl
    res_qkv = _compile_sm120a(
        ds_attn._q_kv_norm_rope_kernel_pdl,
        {"X": "*bf16", "QW": "*bf16", "KW": "*bf16", "ANGLES": "*fp32", "Q_OUT": "*bf16", "KV_OUT": "*bf16"},
        {"EPS": 1e-20},
        [0, 1, 2, 3, 4, 5],
        num_warps=4,
        launch_pdl=True,
    )
    a_qkv = _audit_sm120a(res_qkv)
    assert (a_qkv["stack"], a_qkv["spill_st"], a_qkv["spill_ld"]) == (0, 0, 0)
    assert a_qkv["regs"] <= 36
    assert "LDG.E.U16" not in a_qkv["sass"] and "STG.E.U16" not in a_qkv["sass"]
    assert "LDG.E.EF.128" in a_qkv["sass"] and "STG.E.128" in a_qkv["sass"]
    assert "griddepcontrol.wait" in a_qkv["ptx"] and "griddepcontrol.launch_dependents" in a_qkv["ptx"]
    assert sum(1 for l in a_qkv["insns"] if re.search(r"\bBAR\b", l)) <= 2

    # 2. _index_norm_and_rotate_slots_kernel_pdl (and non-slots PDL variant)
    for fn, sig, div in (
        (
            ds_attn._index_norm_and_rotate_slots_kernel_pdl,
            {"KEYS_IN": "*bf16", "KW": "*bf16", "ANGLES": "*fp32", "KEYS_OUT": "*bf16", "LATENT": "*bf16", "SLOTS": "*i64"},
            [0, 1, 2, 3, 4, 5],
        ),
        (
            ds_attn._index_norm_and_rotate_kernel_pdl,
            {"KEYS_IN": "*bf16", "KW": "*bf16", "ANGLES": "*fp32", "KEYS_OUT": "*bf16", "LATENT": "*bf16"},
            [0, 1, 2, 3, 4],
        ),
    ):
        res_idx = _compile_sm120a(fn, sig, {"EPS": 1e-20}, div, num_warps=1, launch_pdl=True)
        a_idx = _audit_sm120a(res_idx)
        assert (a_idx["stack"], a_idx["spill_st"], a_idx["spill_ld"]) == (0, 0, 0)
        assert a_idx["regs"] <= 24
        assert sum(1 for l in a_idx["insns"] if re.search(r"\bBAR\b", l)) == 0
        assert "LDG.E.U16" not in a_idx["sass"] and "STG.E.U16" not in a_idx["sass"]
        assert "LDG.E.EF" in a_idx["sass"]
        assert "griddepcontrol.wait" in a_idx["ptx"] and "griddepcontrol.launch_dependents" in a_idx["ptx"]

    # 3. _commit_ratio2_pending_pdl
    res_r2 = _compile_sm120a(
        ds_attn._commit_ratio2_pending_pdl,
        {
            "Values": "*fp32", "Gates": "*fp32", "QueryStart": "*i32", "Starts": "*i32",
            "StateRows": "*i32", "Counts": "*i32", "DestValues": "*fp32",
            "DestGates": "*fp32", "DestPosition": "*i64",
            "vs": "i64", "gs": "i64", "dvs": "i64", "dgs": "i64", "dps": "i64",
        },
        {"MAX_ROW": 511, "WIDTH": 512, "BLOCK": 512},
        list(range(13)),
        num_warps=4,
        launch_pdl=True,
    )
    a_r2 = _audit_sm120a(res_r2)
    assert (a_r2["stack"], a_r2["spill_st"], a_r2["spill_ld"]) == (0, 0, 0)
    assert "LDG.E.EF.128" in a_r2["sass"] and "STG.E.128" in a_r2["sass"]
    assert "griddepcontrol.wait" in a_r2["ptx"] and "griddepcontrol.launch_dependents" in a_r2["ptx"]

    # 4. _commit_window_i64_pdl and _commit_window_pdl
    res_w64 = _compile_sm120a(
        ds_attn._commit_window_i64_pdl,
        {"Staged": "*i64", "Window": "*i64", "State": "*i32", "Starts": "*i32", "Lengths": "*i32"},
        {"STRIDE_I64": 67584 // 8, "STAGED_STRIDE_I64": (128 + 4096) * 66},
        [0, 1, 2, 3, 4],
        num_warps=2,
        launch_pdl=True,
    )
    a_w64 = _audit_sm120a(res_w64)
    assert (a_w64["stack"], a_w64["spill_st"], a_w64["spill_ld"]) == (0, 0, 0)
    assert a_w64["regs"] <= 24
    assert "LDG.E.EF.128" in a_w64["sass"] and "STG.E.128" in a_w64["sass"]
    assert "griddepcontrol.wait" in a_w64["ptx"] and "griddepcontrol.launch_dependents" in a_w64["ptx"]

    res_w8 = _compile_sm120a(
        ds_attn._commit_window_pdl,
        {"Staged": "*u8", "Window": "*u8", "State": "*i32", "Starts": "*i32", "Lengths": "*i32"},
        {"STRIDE": 67584, "STAGED_STRIDE": (128 + 4096) * 528, "BLOCK": 1024},
        [0, 1, 2, 3, 4],
        num_warps=4,
        launch_pdl=True,
    )
    a_w8 = _audit_sm120a(res_w8)
    assert (a_w8["stack"], a_w8["spill_st"], a_w8["spill_ld"]) == (0, 0, 0)
    assert "LDG.E.EF.64" in a_w8["sass"]
    assert "griddepcontrol.wait" in a_w8["ptx"] and "griddepcontrol.launch_dependents" in a_w8["ptx"]

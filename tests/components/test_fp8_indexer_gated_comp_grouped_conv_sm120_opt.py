# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only verification for SM120 optimizations in fp8_indexer, gated_compression, and grouped_convolution."""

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
import triton
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from hyperflare_recipes.components import fp8_indexer as fi
from hyperflare_recipes.components import gated_compression as gc_mod
from hyperflare_recipes.components import grouped_convolution as gconv

REPO_ROOT = Path(__file__).resolve().parents[2]
CUOBJDUMP = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
HAS_CUOBJDUMP = os.path.isfile(CUOBJDUMP)


def _run_triton_interpret(script: str) -> None:
    """Execute a Triton interpreter script in an isolated subprocess with TRITON_INTERPRET=1."""
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    env.setdefault("PYTHONPATH", str(REPO_ROOT))
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"TRITON_INTERPRET subprocess failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


_INTERP_PRELUDE = """
import numpy as np
import torch
import triton
import triton.language as tl
from triton.runtime import interpreter as _interp

_orig_convert_float = _interp._convert_float


def _rn_convert_float(input_arr, input_dtype, output_dtype, rounding_mode):
    if input_dtype == tl.float32 and output_dtype == tl.bfloat16 and rounding_mode is None:
        t = torch.from_numpy(np.ascontiguousarray(input_arr, dtype=np.float32)).to(torch.bfloat16)
        return t.view(torch.uint16).numpy().copy()
    if output_dtype == tl.float8e4nv and input_dtype in (tl.float32, tl.bfloat16):
        if input_dtype == tl.bfloat16:
            t = torch.from_numpy(np.ascontiguousarray(input_arr, dtype=np.uint16)).view(torch.bfloat16).float()
        else:
            t = torch.from_numpy(np.ascontiguousarray(input_arr, dtype=np.float32))
        return t.to(torch.float8_e4m3fn).view(torch.uint8).numpy().copy()
    return _orig_convert_float(input_arr, input_dtype, output_dtype, rounding_mode)


_interp._convert_float = _rn_convert_float

_LOAD_WATCH_RANGES = []
_orig_load = _interp._interpreter.load
_orig_store = _interp._interpreter.store


def _watched_load(ptr, mask, other, *args, **kwargs):
    if mask is not None:
        mask = np.asarray(mask, dtype=np.bool_)
    if _LOAD_WATCH_RANGES:
        ptrs = np.asarray(ptr, dtype=np.uint64)
        active = ptrs if mask is None else ptrs[np.broadcast_to(mask, ptrs.shape)]
        if active.size:
            for label, lo, hi, hits in _LOAD_WATCH_RANGES:
                cnt = int(np.count_nonzero((active >= lo) & (active < hi)))
                if cnt:
                    hits[0] += cnt
    return _orig_load(ptr, mask, other, *args, **kwargs)


def _wrapped_store(ptr, val, mask, *args, **kwargs):
    if mask is not None:
        mask = np.asarray(mask, dtype=np.bool_)
    return _orig_store(ptr, val, mask, *args, **kwargs)


_interp._interpreter.load = _watched_load
_interp._interpreter.store = _wrapped_store
"""


def _compile_sm120(fn, sig, constexprs, *, num_warps=4, enable_fp_fusion=True, div16_args=None):
    target = GPUTarget("cuda", 120, 32)
    attrs = {}
    for idx, (k, v) in enumerate(sig.items()):
        if v.startswith("*") or (div16_args and k in div16_args):
            attrs[(idx,)] = [["tt.divisibility", 16]]
    src = ASTSource(fn=fn, signature=sig, constexprs=constexprs, attrs=attrs)
    compiled = triton_compile(
        src,
        target=target,
        options={"num_warps": num_warps, "num_stages": 3, "enable_fp_fusion": enable_fp_fusion},
    )
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(compiled.asm["cubin"])
        path = f.name
    try:
        res = subprocess.check_output([CUOBJDUMP, "--dump-resource-usage", path], text=True)
        sass = subprocess.check_output([CUOBJDUMP, "--dump-sass", path], text=True)
    finally:
        os.unlink(path)
    regs = int(re.search(r"REG:(\d+)", res).group(1))
    stack = int(re.search(r"STACK:(\d+)", res).group(1))
    insns = [line for line in sass.splitlines() if re.search(r"/\*[0-9a-f]+\*/", line)]
    return SimpleNamespace(
        ptx=compiled.asm["ptx"],
        regs=regs,
        stack=stack,
        shared=compiled.metadata.shared,
        sass_count=len(insns),
        bars=sum(1 for line in insns if "BAR.SYNC" in line),
        lds=sum(1 for line in insns if re.search(r"\bLDS\b|\bLDSM\b", line)),
        sts=sum(1 for line in insns if re.search(r"\bSTS\b|\bSTSM\b", line)),
        ldl=sum(1 for line in insns if re.search(r"\bLDL\b", line)),
        stl=sum(1 for line in insns if re.search(r"\bSTL\b", line)),
        mufu=sum(1 for line in insns if "MUFU." in line),
        ldg128=sum(1 for line in insns if "LDG.E.128" in line),
        ldg16=sum(1 for line in insns if "LDG.E.U16" in line),
        stg128=sum(1 for line in insns if "STG.E.128" in line),
        stg64=sum(1 for line in insns if "STG.E.64" in line),
    )


def test_offline_sm120_triton_mutated_tensors_and_exact_arg_names():
    """Real Inductor triton_mutated_tensors verifies exact mutation sets and preserved arg_names."""
    from tests.components._triton_test_support import triton_mutated_tensors

    class _OfflineSM120Driver:
        def get_current_target(self):
            return GPUTarget("cuda", 120, 32)

        def get_current_device(self):
            return 0

        def get_device_capability(self, *_a, **_kw):
            return (12, 0)

    assert len(gconv._convolve.arg_names) == 12
    assert len(gconv._convolve_2d.arg_names) == 13
    assert len(gconv._convolve_residual_norm.arg_names) == 22
    assert len(gconv._qwen3_rmsnorm.arg_names) == 11
    assert len(fi._write_keys.arg_names) == 7
    assert len(fi._norm_and_write_keys.arg_names) == 14
    assert len(fi._quantize_queries_and_weights_kernel.arg_names) == 12
    assert len(gc_mod._pool.arg_names) == 17
    assert len(gc_mod._commit.arg_names) == 13

    prev_driver = triton.runtime.driver._active
    triton.runtime.driver.set_active(_OfflineSM120Driver())
    try:
        with FakeTensorMode():
            # grouped_convolution exact mutation checks (non-PDL + PDL)
            rows, hidden, group, width, taps = 8, 256, 16, 8, 2
            x = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
            delta = torch.empty((rows, 2 * taps * (hidden // group)), dtype=torch.bfloat16, device="cuda")
            base = torch.empty((2, taps, hidden), dtype=torch.bfloat16, device="cuda")
            res = torch.empty_like(x)
            w = torch.empty((hidden,), dtype=torch.bfloat16, device="cuda")
            out_r = torch.empty_like(x)
            empty_r = torch.empty((0,), dtype=torch.bfloat16, device="cuda")
            out_n = torch.empty_like(x)
            idx = torch.empty((rows,), dtype=torch.int64, device="cuda")

            for k2d in (gconv._convolve_2d, gconv._convolve_2d_pdl):
                assert triton_mutated_tensors(
                    k2d, (x, delta, base, out_r, hidden, group, width, taps, hidden, delta.stride(0), hidden, 0, 256)
                ) == {"Y"}
            for kcrn in (gconv._convolve_residual_norm, gconv._convolve_residual_norm_pdl):
                assert triton_mutated_tensors(
                    kcrn,
                    (x, delta, base, res, w, x, out_r, out_n, 0, hidden, group, width, taps,
                     hidden, delta.stride(0), hidden, hidden, hidden, 1, 1e-6, 256, False),
                ) == {"OutResidual", "OutNorm"}
                assert triton_mutated_tensors(
                    kcrn,
                    (x, delta, base, res, w, idx, empty_r, out_n, rows, hidden, group, width, taps,
                     hidden, delta.stride(0), hidden, 0, hidden, 1, 1e-6, 256, True),
                ) == {"OutNorm"}
            for krms in (gconv._qwen3_rmsnorm, gconv._qwen3_rmsnorm_pdl):
                assert triton_mutated_tensors(
                    krms, (x, w, x, out_n, 0, hidden, hidden, hidden, 1e-6, 256, False)
                ) == {"Out"}
                assert triton_mutated_tensors(
                    krms, (x, w, idx, out_n, rows, hidden, hidden, hidden, 1e-6, 256, True)
                ) == {"Out"}

            # fp8_indexer exact mutation checks (non-PDL + PDL)
            keys = torch.empty((16, 128), dtype=torch.bfloat16, device="cuda")
            norm_out = torch.empty_like(keys)
            kw = torch.empty((128,), dtype=torch.bfloat16, device="cuda")
            kb = torch.empty((128,), dtype=torch.bfloat16, device="cuda")
            cache_fp8 = torch.empty((4, 64 * 132), dtype=torch.float8_e4m3fn, device="cuda")
            cache_f32 = torch.empty((4, 64 * 33), dtype=torch.float32, device="cuda")
            slots = torch.empty((16,), dtype=torch.int64, device="cuda")
            for kwk in (fi._write_keys, fi._write_keys_pdl):
                assert triton_mutated_tensors(
                    kwk, (keys, cache_fp8, cache_f32, slots, 64 * 132, True, True)
                ) == {"Cache", "ScaleCache"}
            for knwk in (fi._norm_and_write_keys, fi._norm_and_write_keys_pdl):
                assert triton_mutated_tensors(
                    knwk, (keys, kw, kb, keys, cache_fp8, cache_f32, slots, 128, 128, 64 * 132, 1e-6, True, True, False)
                ) == {"Cache", "ScaleCache"}
                assert triton_mutated_tensors(
                    knwk,
                    (keys, kw, kb, norm_out, cache_fp8, cache_f32, slots, 128, 128, 64 * 132, 1e-6, True, True, True),
                ) == {"NormOut", "Cache", "ScaleCache"}
            q = torch.empty((16, 128), dtype=torch.bfloat16, device="cuda")
            rw = torch.empty((16,), dtype=torch.bfloat16, device="cuda")
            q_out = torch.empty((16, 128), dtype=torch.float8_e4m3fn, device="cuda")
            s_out = torch.empty((16,), dtype=torch.float32, device="cuda")
            w_out = torch.empty((16,), dtype=torch.float32, device="cuda")
            for kq in (fi._quantize_queries_and_weights_kernel, fi._quantize_queries_and_weights_kernel_pdl):
                assert triton_mutated_tensors(
                    kq, (q, rw, q_out, s_out, w_out, 16, 1.0, 0.5, 128, 448.0, 4, False)
                ) == {"q_out", "scale_out", "weights_out"}

            # gated_compression exact mutation checks (non-PDL + PDL)
            vals = torch.empty((16, 256), dtype=torch.float32, device="cuda")
            scrs = torch.empty((16, 256), dtype=torch.float32, device="cuda")
            ape = torch.empty((4, 256), dtype=torch.float32, device="cuda")
            sv = torch.empty((4, 8, 256), dtype=torch.float32, device="cuda")
            ss = torch.empty((4, 8, 256), dtype=torch.float32, device="cuda")
            reqs = torch.empty((16,), dtype=torch.int32, device="cuda")
            pos = torch.empty((16,), dtype=torch.int64, device="cuda")
            starts = torch.empty((4,), dtype=torch.int64, device="cuda")
            begins = torch.empty((4,), dtype=torch.int32, device="cuda")
            srows = torch.empty((4,), dtype=torch.int64, device="cuda")
            counts = torch.empty((4,), dtype=torch.int32, device="cuda")
            pout = torch.empty((16, 128), dtype=torch.bfloat16, device="cuda")
            for kp in (gc_mod._pool, gc_mod._pool_pdl):
                assert triton_mutated_tensors(
                    kp, (vals, scrs, ape, sv, ss, reqs, pos, starts, begins, srows, pout, 2048, 256, 128, 4, True, 64)
                ) == {"Output"}
            for kc in (gc_mod._commit, gc_mod._commit_pdl):
                assert triton_mutated_tensors(
                    kc, (vals, scrs, sv, ss, starts, begins, counts, srows, 2048, 256, 256, 8, 256)
                ) == {"StateValues", "StateScores"}
    finally:
        triton.runtime.driver._active = prev_driver


def test_fp8_indexer_interpret_parity_and_zero_load_early_exits():
    """Verify fp8_indexer kernels bit-exact/differential parity and 0-load early slot<0 exits."""
    script = _INTERP_PRELUDE + """
from b12x.attention.dsa_indexer.reference import unpack_index_k_cache_reference
from hyperflare_recipes.components import fp8_indexer as fi

torch.manual_seed(2026)

def ref_fwht128(x):
    rot = x.float()
    stride = 1
    while stride < 128:
        pairs = rot.reshape(*rot.shape[:-1], -1, 2, stride)
        rot = torch.stack((pairs[..., 0, :] + pairs[..., 1, :],
                           pairs[..., 0, :] - pairs[..., 1, :]), dim=-2).reshape_as(rot)
        stride *= 2
    return (rot * (128 ** -0.5)).to(torch.bfloat16).float()

def ref_quant(x, hadamard, power_of_two):
    v = ref_fwht128(x) if hadamard else x.to(torch.bfloat16).float()
    absmax = v.abs().amax(-1).clamp_min(1e-4)
    if power_of_two:
        scale = torch.exp2(torch.ceil(torch.log2(absmax / 448.0)))
        q = (v / scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    else:
        scale = absmax / 448.0
        q = (v * (1.0 / scale)[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.float() * scale[:, None], scale

# 1. _write_keys differential parity across all 4 (hadamard, power_of_two) combos + mixed -1 slots
for had in (True, False):
    for p2 in (True, False):
        keys = torch.randn((10, 128), dtype=torch.bfloat16)
        slots = torch.tensor([0, -1, 63, 64, -1, 127, 5, -1, 70, 1], dtype=torch.int64)
        cache = torch.zeros((2, 64 * 132), dtype=torch.uint8)
        sentinel = cache.clone()
        fi._write_keys[(10,)](
            keys, cache.view(torch.float8_e4m3fn), cache.view(torch.float32),
            slots, cache.stride(0), HADAMARD=had, POWER_OF_TWO_SCALE=p2,
        )
        unpacked = unpack_index_k_cache_reference(cache, num_tokens=128)
        ref_vals, _ = ref_quant(keys, had, p2)
        written_slots = set()
        for r, s in enumerate(slots.tolist()):
            if s >= 0:
                written_slots.add(s)
                torch.testing.assert_close(unpacked[s].float(), ref_vals[r], rtol=0, atol=0)
        for s in range(128):
            if s not in written_slots:
                assert (unpacked[s] == 0).all()

# 2. _write_keys zero-load proof when all slots == -1
keys = torch.randn((8, 128), dtype=torch.bfloat16)
slots = torch.full((8,), -1, dtype=torch.int64)
cache = torch.full((1, 64 * 132), 77, dtype=torch.uint8)
before = cache.clone()
hits = [0]
_LOAD_WATCH_RANGES.clear()
_LOAD_WATCH_RANGES.append(("Keys", keys.data_ptr(), keys.data_ptr() + keys.nbytes, hits))
fi._write_keys[(8,)](keys, cache.view(torch.float8_e4m3fn), cache.view(torch.float32),
                     slots, cache.stride(0), HADAMARD=True, POWER_OF_TWO_SCALE=True)
_LOAD_WATCH_RANGES.clear()
assert hits[0] == 0, f"Expected 0 Keys loads on slot<0, got {hits[0]}"
torch.testing.assert_close(cache, before, rtol=0, atol=0)

# 3. _norm_and_write_keys parity for WRITE_OUT=False and WRITE_OUT=True (including slot==-1!)
raw = torch.randn((8, 128), dtype=torch.bfloat16) * 2.5 + 1.3
weight = torch.randn((128,), dtype=torch.bfloat16) * 0.5 + 1.0
bias = torch.randn((128,), dtype=torch.bfloat16) * 0.25
eps = 1e-5
slots = torch.tensor([2, -1, 65, -1, 0, 127, -1, 33], dtype=torch.int64)
raw_f = raw.float()
mean = raw_f.mean(-1, keepdim=True)
var = ((raw_f - mean) ** 2).mean(-1, keepdim=True)
ref_norm = ((raw_f - mean) * torch.rsqrt(var + eps) * weight.float() + bias.float()).to(torch.bfloat16)

for write_out in (False, True):
    cache = torch.zeros((2, 64 * 132), dtype=torch.uint8)
    norm_out = torch.full_like(raw, -9.0)
    fi._norm_and_write_keys[(8,)](
        raw, weight, bias, norm_out, cache.view(torch.float8_e4m3fn), cache.view(torch.float32),
        slots, raw.stride(0), norm_out.stride(0), cache.stride(0), eps,
        HADAMARD=True, POWER_OF_TWO_SCALE=True, WRITE_OUT=write_out,
    )
    if write_out:
        torch.testing.assert_close(norm_out, ref_norm, rtol=1e-2, atol=2e-2)
    else:
        assert (norm_out == -9.0).all()
    unpacked = unpack_index_k_cache_reference(cache, num_tokens=128)
    ref_vals, _ = ref_quant(ref_norm, True, True)
    for r, s in enumerate(slots.tolist()):
        if s >= 0:
            torch.testing.assert_close(unpacked[s].float(), ref_vals[r], rtol=2e-2, atol=2e-2)

# 4. _norm_and_write_keys zero-load proof when WRITE_OUT=False and all slots == -1
slots_neg = torch.full((6,), -1, dtype=torch.int64)
raw_sub = raw[:6].contiguous()
cache = torch.zeros((1, 64 * 132), dtype=torch.uint8)
hits_r, hits_w, hits_b = [0], [0], [0]
_LOAD_WATCH_RANGES.clear()
_LOAD_WATCH_RANGES.extend([
    ("RawKeys", raw_sub.data_ptr(), raw_sub.data_ptr() + raw_sub.nbytes, hits_r),
    ("Weight", weight.data_ptr(), weight.data_ptr() + weight.nbytes, hits_w),
    ("Bias", bias.data_ptr(), bias.data_ptr() + bias.nbytes, hits_b),
])
fi._norm_and_write_keys[(6,)](
    raw_sub, weight, bias, raw_sub, cache.view(torch.float8_e4m3fn), cache.view(torch.float32),
    slots_neg, raw_sub.stride(0), raw_sub.stride(0), cache.stride(0), eps,
    HADAMARD=True, POWER_OF_TWO_SCALE=True, WRITE_OUT=False,
)
_LOAD_WATCH_RANGES.clear()
assert hits_r[0] == 0 and hits_w[0] == 0 and hits_b[0] == 0

# 5. _quantize_queries_and_weights_kernel bit-exact parity (exp2(-e) mul vs / scale)
for apply_pre in (False, True):
    rows = 13
    q = torch.randn((rows, 128), dtype=torch.bfloat16) * 5.0
    q[0] = 0.0
    q[1] = 1e-6
    q[2] = 600.0
    rw = torch.randn((rows,), dtype=torch.bfloat16)
    q_out = torch.empty((rows, 128), dtype=torch.float8_e4m3fn)
    s_out = torch.empty((rows,), dtype=torch.float32)
    w_out = torch.empty((rows,), dtype=torch.float32)
    pre_scale = 0.375
    wnorm = (32 / 64) ** 0.5
    fi._quantize_queries_and_weights_kernel[(triton.cdiv(rows, 4),)](
        q, rw, q_out, s_out, w_out, rows, pre_scale, wnorm,
        HEAD_DIM=128, FP8_MAX=448.0, BLOCK_R=4, APPLY_PRE_SCALE=apply_pre,
    )
    qf = q.float()
    absmax = qf.abs().amax(dim=1).clamp_min(1e-4)
    ref_scale = torch.exp2(torch.ceil(torch.log2(absmax / 448.0)))
    ref_q = (qf / ref_scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    wf = rw.float()
    if apply_pre:
        wf = (wf * pre_scale).to(torch.bfloat16).float()
    ref_w = wf * wnorm * ref_scale * (1.0 / 64.0)
    torch.testing.assert_close(s_out, ref_scale, rtol=0, atol=0)
    assert torch.equal(q_out.view(torch.uint8), ref_q.view(torch.uint8))
    torch.testing.assert_close(w_out, ref_w, rtol=0, atol=0)
"""
    _run_triton_interpret(script)


def test_gated_compression_interpret_parity_and_zero_load_early_exits():
    """Verify gated_compression _pool (online softmax + all-local + pos-first) and _commit parity + 0-load probes."""
    script = _INTERP_PRELUDE + """
from types import SimpleNamespace
from hyperflare_recipes.components import gated_compression as gc_mod

torch.manual_seed(4104)

def ref_pool(values, scores, ape, ratio, head, stop):
    result = torch.zeros((stop, head), dtype=torch.bfloat16)
    for end in range(ratio, stop + 1, ratio):
        if ratio == 4:
            prev = max(0, end - 2 * ratio)
            v = torch.cat((values[prev:end - ratio, :head], values[end - ratio:end, head:]))
            s = torch.cat((
                scores[prev:end - ratio, :head] + ape[:end - ratio - prev, :head],
                scores[end - ratio:end, head:] + ape[:, head:],
            ))
        else:
            v, s = values[end - ratio:end], scores[end - ratio:end] + ape
        result[end - 1] = (v * s.softmax(0)).sum(0).to(torch.bfloat16)
    return result

# 1. Full multi-chunk + rejection + restored continuation parity for C4(H=128), C4(H=96 non-pow2), C128(H=512)
for ratio, head, total in ((4, 128, 32), (4, 96, 20), (128, 512, 260)):
    extent = 2 * ratio if ratio == 4 else ratio
    width = 2 * head if ratio == 4 else head
    values = torch.randn((total, width), dtype=torch.float32)
    scores = torch.randn((total, width), dtype=torch.float32)
    ape = torch.randn((ratio, width), dtype=torch.float32)
    expected = ref_pool(values, scores, ape, ratio, head, total)
    state = torch.full((4, extent * width * 2 + 16), 99.0, dtype=torch.float32)
    sv = state[:, :extent * width].view(4, extent, width)
    ss = state[:, extent * width:2 * extent * width].view(4, extent, width)

    def run_step(start, size, accepted, row=1, inactive=False):
        meta = SimpleNamespace(
            requests=torch.zeros((size,), dtype=torch.int32),
            positions=(torch.arange(start, start + size, dtype=torch.int64)
                       if not inactive else torch.full((size,), -1, dtype=torch.int64)),
            starts=torch.tensor([start], dtype=torch.int64),
            query_start_loc=torch.tensor([0, 0 if inactive else size], dtype=torch.int32),
            state_rows=torch.tensor([0 if inactive else row], dtype=torch.int64),
        )
        out = torch.full((size, head), -7.0, dtype=torch.bfloat16)
        before = state.clone()
        gc_mod.pool_gated(values[start:start + size], scores[start:start + size], ape, sv, ss, meta, out, ratio=ratio)
        torch.testing.assert_close(state, before, rtol=0, atol=0)
        exp = torch.zeros_like(out) if inactive else expected[start:start + size]
        torch.testing.assert_close(out, exp, atol=0.003, rtol=0.01)
        counts = torch.tensor([0 if inactive else accepted], dtype=torch.int32)
        gc_mod.commit_gated(values[start:start + size], scores[start:start + size], sv, ss, meta, counts)
        actual = before.clone()
        for p in range(start, start + (0 if inactive else accepted)):
            actual[row, (p % extent) * width:(p % extent + 1) * width] = values[p]
            off = extent * width + (p % extent) * width
            actual[row, off:off + width] = scores[p]
        torch.testing.assert_close(state, actual, rtol=0, atol=0)

    run_step(0, ratio - 1, ratio - 1)
    ckpt = state[1].clone()
    run_step(ratio - 1, 5, 1)
    run_step(ratio, 6, 3)
    run_step(ratio + 3, 4, 0)
    run_step(ratio + 3, 4, 2, inactive=True)
    # Restore into row 2 and run full remaining window (exercises BOTH history-straddling AND all-local fast path!)
    state[2].copy_(ckpt)
    run_step(ratio - 1, total - (ratio - 1), total - (ratio - 1), row=2)

# 2. Packed multi-request _commit parity
for ratio in (4, 128):
    head, extent = 128, ratio * (2 if ratio == 4 else 1)
    width = head * (2 if ratio == 4 else 1)
    values = torch.randn((16, width), dtype=torch.float32)
    scores = torch.randn_like(values)
    sv = torch.randn((5, extent, width), dtype=torch.float32)
    ss = torch.randn_like(sv)
    before_v, before_s = sv.clone(), ss.clone()
    meta = SimpleNamespace(
        starts=torch.tensor([3, 127, 16], dtype=torch.int64),
        query_start_loc=torch.tensor([0, 5, 11, 16], dtype=torch.int32),
        state_rows=torch.tensor([3, 1, 0], dtype=torch.int64),
    )
    counts = torch.tensor([2, 4, 0], dtype=torch.int32)
    gc_mod.commit_gated(values, scores, sv, ss, meta, counts)
    for req_i, cnt in enumerate((2, 4, 0)):
        for off in range(cnt):
            ring = (int(meta.starts[req_i]) + off) % extent
            src = int(meta.query_start_loc[req_i]) + off
            row = int(meta.state_rows[req_i])
            before_v[row, ring] = values[src]
            before_s[row, ring] = scores[src]
    torch.testing.assert_close(sv, before_v, rtol=0, atol=0)
    torch.testing.assert_close(ss, before_s, rtol=0, atol=0)

# 3. Observable zero-load probes:
# (a) _pool non-boundary tokens issue 0 loads to Requests/Starts/Begins/StateRows/Values/Scores/StateValues/StateScores/Ape
values = torch.randn((6, 256), dtype=torch.float32)
scores = torch.randn_like(values)
ape = torch.randn((4, 256), dtype=torch.float32)
sv = torch.randn((2, 8, 256), dtype=torch.float32)
ss = torch.randn_like(sv)
meta = SimpleNamespace(
    requests=torch.zeros((6,), dtype=torch.int32),
    positions=torch.tensor([0, 1, 2, -1, 4, 5], dtype=torch.int64),
    starts=torch.tensor([0], dtype=torch.int64),
    query_start_loc=torch.tensor([0, 6], dtype=torch.int32),
    state_rows=torch.tensor([1], dtype=torch.int64),
)
out = torch.full((6, 128), 3.0, dtype=torch.bfloat16)
hits = [0]
_LOAD_WATCH_RANGES.clear()
for t in (meta.requests, meta.starts, meta.query_start_loc, meta.state_rows, values, scores, sv, ss, ape):
    _LOAD_WATCH_RANGES.append(("skip", t.data_ptr(), t.data_ptr() + t.nbytes, hits))
gc_mod.pool_gated(values, scores, ape, sv, ss, meta, out, ratio=4)
_LOAD_WATCH_RANGES.clear()
assert hits[0] == 0, f"Expected 0 dependent loads on non-boundary tokens, got {hits[0]}"
assert (out == 0).all()

# (b) _pool all-local fast path (first_abs >= start) issues 0 loads to StateValues/StateScores
values16 = torch.randn((16, 256), dtype=torch.float32)
scores16 = torch.randn_like(values16)
meta_loc = SimpleNamespace(
    requests=torch.zeros((16,), dtype=torch.int32),
    positions=torch.arange(0, 16, dtype=torch.int64),
    starts=torch.tensor([0], dtype=torch.int64),
    query_start_loc=torch.tensor([0, 16], dtype=torch.int32),
    state_rows=torch.tensor([1], dtype=torch.int64),
)
# Token index 7 has position=7 -> first_abs=0 == start=0; index 15 has position=15 -> first_abs=8 >= 0.
# Only run positions 7..15 (first_abs >= 0) by passing positions with -1 on 0..6:
meta_loc.positions[:7] = -1
out16 = torch.empty((16, 128), dtype=torch.bfloat16)
hist_hits = [0]
_LOAD_WATCH_RANGES.clear()
_LOAD_WATCH_RANGES.extend([
    ("sv", sv.data_ptr(), sv.data_ptr() + sv.nbytes, hist_hits),
    ("ss", ss.data_ptr(), ss.data_ptr() + ss.nbytes, hist_hits),
])
gc_mod.pool_gated(values16, scores16, ape, sv, ss, meta_loc, out16, ratio=4)
_LOAD_WATCH_RANGES.clear()
assert hist_hits[0] == 0, f"Expected 0 StateValues/StateScores loads on all-local path, got {hist_hits[0]}"

# (c) _commit with counts==0 issues 0 loads to Starts/Begins/StateRows/Values/Scores
counts_zero = torch.zeros((3,), dtype=torch.int32)
meta_c = SimpleNamespace(
    starts=torch.tensor([0, 5, 10], dtype=torch.int64),
    query_start_loc=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
    state_rows=torch.tensor([1, 1, 1], dtype=torch.int64),
)
commit_hits = [0]
_LOAD_WATCH_RANGES.clear()
for t in (meta_c.starts, meta_c.query_start_loc, meta_c.state_rows, values, scores):
    _LOAD_WATCH_RANGES.append(("cskip", t.data_ptr(), t.data_ptr() + t.nbytes, commit_hits))
gc_mod.commit_gated(values, scores, sv, ss, meta_c, counts_zero)
_LOAD_WATCH_RANGES.clear()
assert commit_hits[0] == 0, f"Expected 0 loads on dead _commit CTAs, got {commit_hits[0]}"
"""
    _run_triton_interpret(script)


def test_grouped_convolution_interpret_parity_and_dead_tap_zero_loads():
    """Verify _convolve, _convolve_2d, _convolve_residual_norm, and _qwen3_rmsnorm parity + 0 dead-tap loads."""
    script = _INTERP_PRELUDE + """
from hyperflare_recipes.components import grouped_convolution as gconv

# Replace PTX inline_asm _round and CUDA libdevice.rsqrt for CPU interpreter execution.
@triton.jit
def _interp_round(value):
    return value.to(tl.bfloat16)

gconv._round = _interp_round
gconv.libdevice = tl

torch.manual_seed(4200)

def ref_conv(x, delta, base, *, group, width, taps, side):
    rows, hidden = x.shape
    groups = hidden // group
    d = delta.view(rows, 2, taps, groups)[:, side]
    b = base[side].view(1, taps, groups, group)
    x_blk = x.view(-1, width, groups, group)
    total = torch.zeros_like(x_blk)
    for tap in range(taps):
        shifted = torch.zeros_like(x_blk)
        if tap == 0:
            shifted.copy_(x_blk)
        else:
            shifted[:, tap:] = x_blk[:, :-tap]
        coeff = b[:, tap] + d[:, tap].view(-1, width, groups, 1)
        prod = coeff * shifted
        total = prod if tap == 0 else total + prod
    return total.reshape(rows, hidden)

def ref_qwen3_rmsnorm(x, weight, eps):
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    normed = (xf * torch.rsqrt(var + eps)).to(torch.bfloat16)
    return normed * weight

# 1. Differential parity across pow2 & non-pow2 H, pow2 & non-pow2 GROUP, TAPS in (1, 2, 3), WIDTH in (4, 6, 8)
shapes = [
    (8, 256, 16, 8, 2),
    (8, 512, 16, 8, 2),
    (8, 2560, 16, 8, 2),
    (12, 300, 10, 6, 3),
    (8, 384, 12, 4, 1),
]
for rows, hidden, group, width, taps in shapes:
    eps = 1e-6
    x = torch.randn((rows, hidden), dtype=torch.bfloat16)
    residual = torch.randn((rows, hidden), dtype=torch.bfloat16)
    channels = 2 * taps * (hidden // group)
    delta = torch.randn((rows, channels), dtype=torch.bfloat16)
    base = torch.randn((2, taps, hidden), dtype=torch.bfloat16)
    weight = (torch.randn((hidden,), dtype=torch.bfloat16) * 1.5 + 0.5).contiguous()

    # _convolve and _convolve_2d bit-exact match on both sides
    for side in (0, 1):
        expected = ref_conv(x, delta, base, group=group, width=width, taps=taps, side=side)
        out1 = torch.empty_like(x)
        gconv._convolve[(triton.cdiv(x.numel(), 256),)](
            x, delta, base, out1, rows, hidden, group, width, taps, delta.stride(0), side, 256,
        )
        torch.testing.assert_close(out1, expected, atol=0, rtol=0)

        out2 = torch.empty_like(x)
        block_h = 256
        gconv._convolve_2d[(rows, triton.cdiv(hidden, block_h))](
            x, delta, base, out2, hidden, group, width, taps,
            x.stride(0), delta.stride(0), out2.stride(0), side, block_h,
        )
        torch.testing.assert_close(out2, expected, atol=0, rtol=0)

    # _convolve_residual_norm (unindexed + indexed with negative/duplicate indices)
    expected_conv1 = ref_conv(x, delta, base, group=group, width=width, taps=taps, side=1)
    expected_res = residual + expected_conv1
    expected_norm = ref_qwen3_rmsnorm(expected_res, weight, eps)
    block_h, _ = gconv._row_norm_launch_config(hidden)

    out_res = torch.empty_like(x)
    out_norm = torch.empty_like(x)
    gconv._convolve_residual_norm[(rows,)](
        x, delta, base, residual, weight, x, out_res, out_norm,
        0, hidden, group, width, taps,
        x.stride(0), delta.stride(0), residual.stride(0), out_res.stride(0), out_norm.stride(0),
        1, eps, block_h, False,
    )
    torch.testing.assert_close(out_res, expected_res, atol=0, rtol=0)
    rel_l2 = (out_norm.float() - expected_norm.float()).norm() / expected_norm.float().norm().clamp_min(1e-8)
    assert rel_l2 < 1e-3, f"rel_l2={rel_l2} for {(rows, hidden, group, width, taps)}"

    indices = torch.tensor([0, 1, 1, rows - 1, -1], dtype=torch.int64)
    expected_idx = ref_qwen3_rmsnorm(expected_res[indices], weight, eps)
    empty_res = torch.empty((0,), dtype=torch.bfloat16)
    out_idx = torch.empty((indices.numel(), hidden), dtype=torch.bfloat16)
    gconv._convolve_residual_norm[(indices.numel(),)](
        x, delta, base, residual, weight, indices, empty_res, out_idx,
        rows, hidden, group, width, taps,
        x.stride(0), delta.stride(0), residual.stride(0), 0, out_idx.stride(0),
        1, eps, block_h, True,
    )
    idx_l2 = (out_idx.float() - expected_idx.float()).norm() / expected_idx.float().norm().clamp_min(1e-8)
    assert idx_l2 < 1e-3

    # _qwen3_rmsnorm (unindexed + indexed)
    out_rms = torch.empty_like(x)
    gconv._qwen3_rmsnorm[(rows,)](
        x, weight, x, out_rms, 0, hidden, x.stride(0), out_rms.stride(0), eps, block_h, False,
    )
    exp_rms = ref_qwen3_rmsnorm(x, weight, eps)
    rms_l2 = (out_rms.float() - exp_rms.float()).norm() / exp_rms.float().norm().clamp_min(1e-8)
    assert rms_l2 < 1e-3

    out_rms_idx = torch.empty((indices.numel(), hidden), dtype=torch.bfloat16)
    gconv._qwen3_rmsnorm[(indices.numel(),)](
        x, weight, indices, out_rms_idx, rows, hidden, x.stride(0), out_rms_idx.stride(0), eps, block_h, True,
    )
    exp_rms_idx = ref_qwen3_rmsnorm(x[indices], weight, eps)
    rms_idx_l2 = (out_rms_idx.float() - exp_rms_idx.float()).norm() / exp_rms_idx.float().norm().clamp_min(1e-8)
    assert rms_idx_l2 < 1e-3

# 2. Observable zero-load probe: row_in_block == 0 skips tap>=1 loads on Delta & Base!
hidden, group, width, taps = 256, 16, 8, 3
rows = 1  # only row 0 (row_in_block == 0 -> tap 1 and tap 2 are dead!)
x = torch.randn((rows, hidden), dtype=torch.bfloat16)
residual = torch.randn((rows, hidden), dtype=torch.bfloat16)
delta = torch.randn((rows, 2, taps, hidden // group), dtype=torch.bfloat16)
base = torch.randn((2, taps, hidden), dtype=torch.bfloat16)
weight = torch.ones((hidden,), dtype=torch.bfloat16)
out_y = torch.empty_like(x)
out_r = torch.empty_like(x)
out_n = torch.empty_like(x)

# Watch side=1 tap 1..2 slices in delta and base:
d_dead = delta[0, 1, 1:]
b_dead = base[1, 1:]
hits_d, hits_b = [0], [0]
_LOAD_WATCH_RANGES.clear()
_LOAD_WATCH_RANGES.extend([
    ("delta_dead", d_dead.data_ptr(), d_dead.data_ptr() + d_dead.nbytes, hits_d),
    ("base_dead", b_dead.data_ptr(), b_dead.data_ptr() + b_dead.nbytes, hits_b),
])
gconv._convolve_2d[(1, 1)](
    x, delta.view(rows, -1), base, out_y, hidden, group, width, taps,
    x.stride(0), delta.view(rows, -1).stride(0), out_y.stride(0), 1, 256,
)
gconv._convolve_residual_norm[(1,)](
    x, delta.view(rows, -1), base, residual, weight, x, out_r, out_n,
    0, hidden, group, width, taps,
    x.stride(0), delta.view(rows, -1).stride(0), residual.stride(0), out_r.stride(0), out_n.stride(0),
    1, 1e-6, 256, False,
)
_LOAD_WATCH_RANGES.clear()
assert hits_d[0] == 0 and hits_b[0] == 0, f"Dead tap loaded! delta={hits_d[0]} base={hits_b[0]}"
"""
    _run_triton_interpret(script)


def test_host_dispatch_pdl_routing_and_empty_pooled_allocation(monkeypatch):
    """Verify SM90+ PDL dispatch flags, num_warps=1 selection, and torch.empty in PreparedGatedCompressor."""
    assert gconv._row_norm_launch_config(64) == (64, 1)
    assert gconv._row_norm_launch_config(256) == (256, 1)
    assert gconv._row_norm_launch_config(1024) == (1024, 4)
    assert gconv._row_norm_launch_config(2048) == (2048, 8)
    assert gconv._row_norm_launch_config(2560) == (4096, 16)
    assert gconv._row_norm_launch_config(8192) == (8192, 16)

    calls = []

    class _FakeWrapped:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                calls.append((self.kernel, grid, kwargs))
            return _launch

    monkeypatch.setattr(torch.library, "wrap_triton", _FakeWrapped)

    # fp8_indexer PDL=True vs PDL=False routing + num_warps=1
    keys = torch.empty((8, 128), dtype=torch.bfloat16)
    w = torch.empty((128,), dtype=torch.bfloat16)
    b = torch.empty((128,), dtype=torch.bfloat16)
    slots = torch.zeros((8,), dtype=torch.int64)
    cache = torch.empty((1, 64 * 132), dtype=torch.uint8)

    for pdl in (False, True):
        calls.clear()
        monkeypatch.setattr(fi, "_supports_pdl", lambda _dev, _pdl=pdl: _pdl)
        fi.write_fp8_index_keys(keys, slots, cache, hadamard=True, power_of_two=True)
        fi.norm_and_write_fp8_index_keys(keys, w, b, 1e-6, slots, cache, hadamard=True, power_of_two=True)
        assert calls[0][0] is (fi._write_keys_pdl if pdl else fi._write_keys)
        assert calls[0][2]["num_warps"] == 1
        assert calls[0][2].get("launch_pdl", False) is pdl
        assert calls[1][0] is (fi._norm_and_write_keys_pdl if pdl else fi._norm_and_write_keys)
        assert calls[1][2]["num_warps"] == 1
        assert calls[1][2].get("launch_pdl", False) is pdl

    # gated_compression PDL=True vs PDL=False + num_warps=1 + BLOCK selection
    vals = torch.empty((8, 512), dtype=torch.float32)
    scrs = torch.empty_like(vals)
    ape = torch.empty((128, 512), dtype=torch.float32)
    sv = torch.empty((2, 128, 512), dtype=torch.float32)
    ss = torch.empty_like(sv)
    meta = SimpleNamespace(
        requests=torch.zeros((8,), dtype=torch.int32),
        positions=torch.zeros((8,), dtype=torch.int64),
        starts=torch.zeros((1,), dtype=torch.int64),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
        state_rows=torch.ones((1,), dtype=torch.int64),
    )
    out = torch.empty((8, 512), dtype=torch.bfloat16)
    counts = torch.tensor([1], dtype=torch.int32)
    for pdl in (False, True):
        calls.clear()
        monkeypatch.setattr(gc_mod, "_supports_pdl", lambda _dev, _pdl=pdl: _pdl)
        gc_mod.pool_gated(vals, scrs, ape, sv, ss, meta, out, ratio=128)
        gc_mod.commit_gated(vals, scrs, sv, ss, meta, counts)
        assert calls[0][0] is (gc_mod._pool_pdl if pdl else gc_mod._pool)
        assert calls[0][1] == (8, 4)  # head=512, block=128
        assert calls[0][2]["num_warps"] == 1
        assert calls[0][2]["enable_fp_fusion"] is False
        assert calls[0][2].get("launch_pdl", False) is pdl
        assert calls[1][0] is (gc_mod._commit_pdl if pdl else gc_mod._commit)
        assert calls[1][2].get("launch_pdl", False) is pdl

    # Verify PreparedGatedCompressor.__call__ in functional mode allocates pooled via torch.empty (no torch.zeros)
    src_in = torch.empty((8, 512), dtype=torch.bfloat16)
    slots_in = torch.zeros((8,), dtype=torch.int64)
    emitted_in = torch.zeros((8,), dtype=torch.bool)
    emitted_slots_in = torch.full((8,), -1, dtype=torch.int64)
    zeros_called = []
    orig_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: (zeros_called.append((a, kw)), orig_zeros(*a, **kw))[1])
    comp = object.__new__(gc_mod.PreparedGatedCompressor)
    comp.metadata = None
    comp.projected = True
    comp.output_shape = (8, 512)
    comp.ape = ape
    comp.state_values = sv
    comp.state_scores = ss
    comp.spec = SimpleNamespace(ratio=128)
    comp.deferred = True
    comp.normalize = lambda t: t
    calls.clear()
    comp(
        src_in,
        metadata=meta,
        slots=slots_in,
        projected=(vals, scrs),
        emitted=emitted_in,
        emitted_slots=emitted_slots_in,
    )
    assert zeros_called == []


@pytest.mark.skipif(not HAS_CUOBJDUMP, reason="cuobjdump not available")
def test_sm120_aot_sass_contracts_and_zero_spills():
    """Compile all 3 components AOT for sm_120a and assert 0 spills, barrier/SMEM/MUFU cuts, and PDL PTX."""
    # 1. fp8_indexer
    wk_pdl = _compile_sm120(
        fi._write_keys_pdl,
        {"Keys": "*bf16", "Cache": "*fp8e4nv", "ScaleCache": "*fp32", "Slots": "*i64", "stride": "i32"},
        {"HADAMARD": True, "POWER_OF_TWO_SCALE": True},
        num_warps=1,
        div16_args={"stride"},
    )
    assert (wk_pdl.stack, wk_pdl.ldl, wk_pdl.stl) == (0, 0, 0)
    assert wk_pdl.bars <= 1
    assert wk_pdl.ldg16 == 0
    assert "griddepcontrol.wait" in wk_pdl.ptx and "griddepcontrol.launch_dependents" in wk_pdl.ptx

    wk_nohad = _compile_sm120(
        fi._write_keys,
        {"Keys": "*bf16", "Cache": "*fp8e4nv", "ScaleCache": "*fp32", "Slots": "*i64", "stride": "i32"},
        {"HADAMARD": False, "POWER_OF_TWO_SCALE": False},
        num_warps=1,
        div16_args={"stride"},
    )
    assert (wk_nohad.stack, wk_nohad.ldl, wk_nohad.stl) == (0, 0, 0)
    assert wk_nohad.bars == 0 and wk_nohad.shared == 0
    assert "griddepcontrol" not in wk_nohad.ptx

    nwk = _compile_sm120(
        fi._norm_and_write_keys_pdl,
        {"RawKeys": "*bf16", "Weight": "*bf16", "Bias": "*bf16", "NormOut": "*bf16",
         "Cache": "*fp8e4nv", "ScaleCache": "*fp32", "Slots": "*i64",
         "raw_stride": "i32", "out_stride": "i32", "cache_stride": "i32", "eps": "fp32"},
        {"HADAMARD": True, "POWER_OF_TWO_SCALE": True, "WRITE_OUT": False},
        num_warps=1,
        div16_args={"raw_stride", "out_stride", "cache_stride"},
    )
    assert (nwk.stack, nwk.ldl, nwk.stl) == (0, 0, 0)
    assert nwk.bars <= 1 and nwk.ldg16 == 0
    assert "griddepcontrol.wait" in nwk.ptx and "griddepcontrol.launch_dependents" in nwk.ptx

    qqw = _compile_sm120(
        fi._quantize_queries_and_weights_kernel_pdl,
        {"q": "*bf16", "raw_weights": "*bf16", "q_out": "*fp8e4nv", "scale_out": "*fp32", "weights_out": "*fp32",
         "rows": "i32", "pre_scale": "fp32", "weight_norm": "fp32"},
        {"HEAD_DIM": 128, "FP8_MAX": 448.0, "BLOCK_R": 4, "APPLY_PRE_SCALE": False},
        num_warps=1,
    )
    assert (qqw.stack, qqw.ldl, qqw.stl) == (0, 0, 0)
    assert qqw.bars == 0 and qqw.shared == 0 and qqw.sass_count <= 220
    assert "griddepcontrol.wait" in qqw.ptx and "griddepcontrol.launch_dependents" in qqw.ptx

    # 2. gated_compression
    pool_sig = {
        "Values": "*fp32", "Scores": "*fp32", "Ape": "*fp32", "StateValues": "*fp32", "StateScores": "*fp32",
        "Requests": "*i32", "Positions": "*i64", "Starts": "*i64", "Begins": "*i32", "StateRows": "*i64",
        "Output": "*bf16",
    }
    p_c4 = _compile_sm120(
        gc_mod._pool_pdl, pool_sig,
        {"SS": 2048, "TS": 256, "HEAD": 128, "RATIO": 4, "OVERLAP": True, "BLOCK": 64},
        num_warps=1, enable_fp_fusion=False,
    )
    assert (p_c4.stack, p_c4.ldl, p_c4.stl) == (0, 0, 0)
    assert p_c4.bars == 0 and p_c4.shared == 0 and p_c4.regs <= 48
    assert "griddepcontrol.wait" in p_c4.ptx and "griddepcontrol.launch_dependents" in p_c4.ptx

    p_c128 = _compile_sm120(
        gc_mod._pool_pdl, pool_sig,
        {"SS": 65536, "TS": 512, "HEAD": 512, "RATIO": 128, "OVERLAP": False, "BLOCK": 128},
        num_warps=1, enable_fp_fusion=False,
    )
    assert (p_c128.stack, p_c128.ldl, p_c128.stl) == (0, 0, 0)
    assert p_c128.bars == 0 and p_c128.shared == 0 and p_c128.regs <= 56 and p_c128.ldg128 >= 8
    assert "griddepcontrol.wait" in p_c128.ptx and "griddepcontrol.launch_dependents" in p_c128.ptx

    cm = _compile_sm120(
        gc_mod._commit_pdl,
        {"Values": "*fp32", "Scores": "*fp32", "StateValues": "*fp32", "StateScores": "*fp32",
         "Starts": "*i64", "Begins": "*i32", "Counts": "*i32", "StateRows": "*i64"},
        {"SS": 65536, "TS": 512, "WIDTH": 512, "EXTENT": 128, "BLOCK": 256},
        num_warps=4,
    )
    assert (cm.stack, cm.ldl, cm.stl) == (0, 0, 0)
    assert cm.bars == 0 and cm.shared == 0
    assert "griddepcontrol.wait" in cm.ptx and "griddepcontrol.launch_dependents" in cm.ptx

    # 3. grouped_convolution
    c2d = _compile_sm120(
        gconv._convolve_2d_pdl,
        {"X": "*bf16", "Delta": "*bf16", "Base": "*bf16", "Y": "*bf16"},
        {"H": 7168, "GROUP": 16, "WIDTH": 8, "TAPS": 2, "XS": 7168, "DS": 1792, "YS": 7168, "SIDE": 1, "BLOCK_H": 512},
        num_warps=4,
    )
    assert (c2d.stack, c2d.ldl, c2d.stl) == (0, 0, 0)
    assert c2d.bars == 0 and c2d.shared == 0 and c2d.ldg16 <= 2 and c2d.regs <= 24
    assert "griddepcontrol.wait" in c2d.ptx and "griddepcontrol.launch_dependents" in c2d.ptx

    crn_sig = {
        "X": "*bf16", "Delta": "*bf16", "Base": "*bf16", "Residual": "*bf16", "Weight": "*bf16",
        "Indices": "*i64", "OutResidual": "*bf16", "OutNorm": "*bf16",
    }
    crn_2560 = _compile_sm120(
        gconv._convolve_residual_norm_pdl, crn_sig,
        {"N": 0, "H": 2560, "GROUP": 16, "WIDTH": 8, "TAPS": 2, "XS": 2560, "DS": 640, "RS": 2560,
         "ORS": 2560, "ONS": 2560, "SIDE": 1, "EPS": 1e-6, "BLOCK_H": 4096, "INDEXED": False},
        num_warps=16,
    )
    assert (crn_2560.stack, crn_2560.ldl, crn_2560.stl) == (0, 0, 0)
    assert crn_2560.bars == 1 and crn_2560.shared <= 64 and crn_2560.ldg16 <= 2

    crn_8192 = _compile_sm120(
        gconv._convolve_residual_norm_pdl, crn_sig,
        {"N": 0, "H": 8192, "GROUP": 16, "WIDTH": 8, "TAPS": 2, "XS": 8192, "DS": 2048, "RS": 8192,
         "ORS": 8192, "ONS": 8192, "SIDE": 1, "EPS": 1e-6, "BLOCK_H": 8192, "INDEXED": False},
        num_warps=16,
    )
    assert (crn_8192.stack, crn_8192.ldl, crn_8192.stl) == (0, 0, 0)
    assert crn_8192.bars == 1 and crn_8192.shared <= 64 and crn_8192.mufu == 1

    rms_sig = {"X": "*bf16", "Weight": "*bf16", "Indices": "*i64", "Out": "*bf16"}
    rms_256 = _compile_sm120(
        gconv._qwen3_rmsnorm_pdl, rms_sig,
        {"N": 0, "H": 256, "XS": 256, "OS": 256, "EPS": 1e-6, "BLOCK_H": 256, "INDEXED": False},
        num_warps=1,
    )
    assert (rms_256.stack, rms_256.ldl, rms_256.stl) == (0, 0, 0)
    assert rms_256.bars == 0 and rms_256.shared == 0 and rms_256.mufu == 1
    assert rms_256.ldg128 >= 2 and rms_256.stg128 >= 1

    rms_8192 = _compile_sm120(
        gconv._qwen3_rmsnorm_pdl, rms_sig,
        {"N": 0, "H": 8192, "XS": 8192, "OS": 8192, "EPS": 1e-6, "BLOCK_H": 8192, "INDEXED": False},
        num_warps=16,
    )
    assert (rms_8192.stack, rms_8192.ldl, rms_8192.stl) == (0, 0, 0)
    assert rms_8192.bars == 1 and rms_8192.mufu == 1 and rms_8192.sass_count <= 240

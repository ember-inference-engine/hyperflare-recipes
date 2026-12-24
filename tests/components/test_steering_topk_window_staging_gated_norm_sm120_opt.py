# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only verification for SM120 optimizations in steering, ordered_row_topk, window_staging, and gated_norm."""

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

from hyperflare_recipes.components import gated_norm as gn
from hyperflare_recipes.components import ordered_row_topk as ortk
from hyperflare_recipes.components import steering as st
from hyperflare_recipes.components import window_staging as ws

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
        timeout=240,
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


def _compile_sm120(fn, sig, constexprs, *, num_warps=4, div16_args=None):
    target = GPUTarget("cuda", 120, 32)
    attrs = {}
    for idx, (k, v) in enumerate(sig.items()):
        if v.startswith("*") or (div16_args and k in div16_args):
            attrs[(idx,)] = [["tt.divisibility", 16]]
    src = ASTSource(fn=fn, signature=sig, constexprs=constexprs, attrs=attrs)
    compiled = triton_compile(src, target=target, options={"num_warps": num_warps, "num_stages": 3})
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

    assert len(st._project_subspace_steering_kernel.arg_names) == 15
    assert len(ortk._radix_cutoff_counts.arg_names) == 14
    assert len(ortk._cutoff.arg_names) == 5
    assert len(ortk._counts.arg_names) == 9
    assert len(ortk._emit.arg_names) == 13
    assert len(ws._window_stage_kernel.arg_names) == 38
    assert len(gn._gated_rms_norm.arg_names) == 15
    assert len(gn._gated_rms_norm_mxfp8.arg_names) == 18

    prev_driver = triton.runtime.driver._active
    triton.runtime.driver.set_active(_OfflineSM120Driver())
    try:
        with FakeTensorMode():
            # 1. steering
            x = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda")
            out = torch.empty_like(x)
            basis = torch.empty((2, 256), dtype=torch.float32, device="cuda")
            gain = torch.empty((256,), dtype=torch.float32, device="cuda")
            scale = torch.empty((4, 1), dtype=torch.float32, device="cuda")
            for kst in (st._project_subspace_steering_kernel, st._project_subspace_steering_kernel_pdl):
                assert triton_mutated_tensors(
                    kst, (x, out, basis, gain, scale, 1.0, 256, 256, 256, 1, 256, 2, True, True, 256)
                ) == {"OutPtr"}

            # 2. ordered_row_topk
            scores = torch.empty((2, 1024), dtype=torch.float32, device="cuda")
            scores_i32 = torch.empty((2, 1024), dtype=torch.int32, device="cuda")
            indices = torch.empty((2, 1024), dtype=torch.int32, device="cuda")
            lengths = torch.empty((2,), dtype=torch.int32, device="cuda")
            cutoffs = torch.empty((2,), dtype=torch.int32, device="cuda")
            greater = torch.empty((2, 2), dtype=torch.int32, device="cuda")
            ties = torch.empty((2, 2), dtype=torch.int32, device="cuda")
            out_s = torch.empty((2, 512), dtype=torch.float32, device="cuda")
            out_si32 = torch.empty((2, 512), dtype=torch.int32, device="cuda")
            out_i = torch.empty((2, 512), dtype=torch.int32, device="cuda")
            for kr in (ortk._radix_cutoff_counts, ortk._radix_cutoff_counts_pdl):
                assert triton_mutated_tensors(
                    kr, (scores, indices, lengths, cutoffs, greater, ties, out_s, out_i, 1024, 512, 2, 512, 1024, 8)
                ) == {"Cutoffs", "Greater", "Ties", "OutScores", "OutIndices"}
            for kc in (ortk._cutoff, ortk._cutoff_pdl):
                assert triton_mutated_tensors(kc, (out_si32, lengths, cutoffs, 512, 512)) == {"Cutoffs"}
            for kcnt in (ortk._counts, ortk._counts_pdl):
                assert triton_mutated_tensors(
                    kcnt, (scores_i32, lengths, cutoffs, greater, ties, 1024, 512, 2, 512)
                ) == {"Greater", "Ties"}
            for ke in (ortk._emit, ortk._emit_pdl):
                assert triton_mutated_tensors(
                    ke, (scores_i32, indices, lengths, cutoffs, greater, ties, out_si32, out_i, 1024, 512, 2, 512, 2)
                ) == {"OutScores", "OutIndices"}

            # 3. window_staging
            rows, heads, dim, cap, win = 2, 4, 128, 128, 64
            hk = torch.empty((rows + 1, win, heads, dim), dtype=torch.float8_e4m3fn, device="cuda")
            hv = torch.empty_like(hk)
            key = torch.empty((rows * 8, heads, dim), dtype=torch.bfloat16, device="cuda")
            val = torch.empty_like(key)
            ok = torch.empty((rows, cap, heads, dim), dtype=torch.float8_e4m3fn, device="cuda")
            ov = torch.empty_like(ok)
            starts = torch.empty((rows,), dtype=torch.int64, device="cuda")
            states = torch.empty((rows,), dtype=torch.int64, device="cuda")
            offsets = torch.empty((rows + 1,), dtype=torch.int32, device="cuda")
            wlen = torch.empty((rows,), dtype=torch.int32, device="cuda")
            ws_args = (
                hk, hv, key, val, ok, ov, starts, states, offsets, wlen, wlen,
                hk.stride(0), hk.stride(1), hk.stride(2),
                hv.stride(0), hv.stride(1), hv.stride(2),
                key.stride(0), key.stride(1), val.stride(0), val.stride(1),
                ok.stride(0), ok.stride(1), ok.stride(2),
                ov.stride(0), ov.stride(1), ov.stride(2),
                hk.shape[0], key.shape[0], cap, win, 0, heads, dim, 128, 32, True, False,
            )
            for kws in (ws._window_stage_kernel, ws._window_stage_kernel_pdl):
                assert triton_mutated_tensors(kws, ws_args) == {"OK", "OV"}

            # 4. gated_norm
            gh = torch.empty((4, 8, 128), dtype=torch.bfloat16, device="cuda")
            gg = torch.empty_like(gh)
            gw = torch.empty((128,), dtype=torch.bfloat16, device="cuda")
            go = torch.empty_like(gh)
            glive = torch.empty((1,), dtype=torch.int32, device="cuda")
            gvals = torch.empty((4, 8 * 128), dtype=torch.float8_e4m3fn, device="cuda")
            gsr = torch.empty((4, 32), dtype=torch.uint8, device="cuda")
            gsm = torch.empty((128, 32), dtype=torch.uint8, device="cuda")
            assert triton_mutated_tensors(
                gn._gated_rms_norm,
                (gh, gg, gw, go, glive, gg.stride(0), 1e-6, 8, 128, 8, True, True, True, True, False),
            ) == {"Output"}
            assert triton_mutated_tensors(
                gn._gated_rms_norm_mxfp8,
                (gh, gg, gw, go, glive, gg.stride(0), gvals, gsr, gsm, 1e-6, 8, 128, 8, True, True, True, True, False),
            ) == {"Output", "Values", "ScaleRows", "ScaleMma"}
    finally:
        triton.runtime.driver._active = prev_driver


def test_steering_interpret_parity_and_zero_scale_zero_loads():
    """Verify steering single-pass & multi-chunk paths, bit-exact s==0 copy, and 0 Basis/Gain loads."""
    script = _INTERP_PRELUDE + """
from hyperflare_recipes.components import steering as st

torch.manual_seed(777)

# 1. Both single-pass (HIDDEN <= BLOCK_D) and multi-chunk accumulated (HIDDEN > BLOCK_D) parity
cases = [
    (256, 1, 1.35, True, 256),
    (256, 2, 1.35, True, 256),
    (256, 1, 0.0, True, 256),
    (1536, 2, 1.25, True, 2048),   # single-pass masked tail (H < BLOCK_D)
    (1536, 2, 1.25, True, 512),    # multi-chunk accumulated (3 chunks, unmasked)
    (1300, 2, 1.25, False, 512),   # multi-chunk accumulated with masked last chunk
]
for hidden, rank, strength, has_gain, block_d in cases:
    backing = torch.randn((12, hidden), dtype=torch.bfloat16)
    x = backing[::2]  # non-contiguous row stride
    x[0] = torch.tensor(-0.0, dtype=torch.bfloat16)
    x[1, 0] = torch.tensor(0x7FC1, dtype=torch.uint16).view(torch.bfloat16)
    raw_b = torch.randn((rank, hidden), dtype=torch.float32)
    basis, _ = torch.linalg.qr(raw_b.t(), mode="reduced")
    basis = basis.t().contiguous()
    gain = torch.randn((hidden,), dtype=torch.float32) * 0.05 if has_gain else None
    scales = torch.tensor([[0.0], [-0.0], [0.25], [1.0], [0.0], [0.75]], dtype=torch.float32)
    out = torch.empty((x.shape[0], hidden), dtype=torch.bfloat16)
    gain_ptr = basis if gain is None else gain
    st._project_subspace_steering_kernel[(x.shape[0],)](
        x, out, basis, gain_ptr, scales, float(strength),
        x.stride(0), out.stride(0), basis.stride(0), scales.stride(0),
        HIDDEN=hidden, RANK=rank, HAS_STRENGTH=strength != 0.0, HAS_GAIN=has_gain, BLOCK_D=block_d,
    )
    ref = st._project_subspace_steering_torch(x, basis, strength, scales, gain_delta=gain)
    # Rows with scale == 0.0 (and -0.0) retain exact raw BF16 bits (including -0.0 and 0x7FC1 NaN).
    for r in (0, 1, 4):
        assert torch.equal(out[r].view(torch.uint16), x[r].view(torch.uint16))
    for r in (2, 3, 5):
        torch.testing.assert_close(out[r].float(), ref[r].float(), atol=2e-2, rtol=2e-2)

# 2. Observable zero-load proof: all s == 0.0 rows perform 0 loads on BasisPtr & GainPtr
x = torch.randn((4, 512), dtype=torch.bfloat16)
out = torch.empty_like(x)
basis = torch.randn((2, 512), dtype=torch.float32)
gain = torch.randn((512,), dtype=torch.float32)
scales = torch.zeros((4, 1), dtype=torch.float32)
hits = [0]
_LOAD_WATCH_RANGES.clear()
_LOAD_WATCH_RANGES.extend([
    ("basis", basis.data_ptr(), basis.data_ptr() + basis.nbytes, hits),
    ("gain", gain.data_ptr(), gain.data_ptr() + gain.nbytes, hits),
])
st._project_subspace_steering_kernel[(4,)](
    x, out, basis, gain, scales, 1.0,
    x.stride(0), out.stride(0), basis.stride(0), scales.stride(0),
    HIDDEN=512, RANK=2, HAS_STRENGTH=True, HAS_GAIN=True, BLOCK_D=512,
)
_LOAD_WATCH_RANGES.clear()
assert hits[0] == 0, f"Expected 0 Basis/Gain loads on s==0, got {hits[0]}"
assert torch.equal(out.view(torch.uint16), x.view(torch.uint16))
"""
    _run_triton_interpret(script)


def test_ordered_row_topk_interpret_parity_chunked_and_zero_loads():
    """Verify ordered_row_topk in-reg, chunked (>16384), non-radix pipelines, and dead-tile 0-load probes."""
    script = _INTERP_PRELUDE + """
from hyperflare_recipes.components import ordered_row_topk as ortk

torch.manual_seed(9001)

def ordered_key_np(vals_f32):
    bits = vals_f32.view(torch.int32).numpy().astype(np.uint32)
    return np.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)

def ref_ordered_topk(scores, indices, lengths, k):
    rows, width = scores.shape
    out_s = torch.full((rows, k), -float("inf"), dtype=torch.float32)
    out_i = torch.full((rows, k), -1, dtype=torch.int32)
    for r in range(rows):
        n = min(int(lengths[r].item()), width)
        if n <= k:
            if n > 0:
                out_s[r, :n] = scores[r, :n]
                out_i[r, :n] = torch.clamp(indices[r, :n], min=-1)
            continue
        keys = ordered_key_np(scores[r, :n])
        # Stable descending sort by ordered key, ties broken by smaller input position
        order = np.argsort(-keys.astype(np.int64), kind="mergesort")[:k]
        selected_pos = np.sort(order)
        sel_t = torch.from_numpy(selected_pos).long()
        out_s[r] = scores[r, sel_t]
        out_i[r] = torch.where(indices[r, sel_t] >= 0, indices[r, sel_t], -1)
    return out_s, out_i

# 1. Radix + emit parity on BOTH in-register (ROW_BLOCK=2048) AND chunked spill-free (ROW_BLOCK=32768) paths!
for width, row_block, k in ((1200, 2048, 512), (17000, 32768, 512)):
    rows = 4
    tiles = triton.cdiv(width, 512)
    scores = torch.randn((rows, width), dtype=torch.float32)
    # Row 0: heavy cutoff ties + negative IDs + signed zeros
    scores[0, ::3] = 0.5
    scores[0, 1::7] = -0.0
    scores[0, 2::7] = 0.0
    indices = torch.arange(width, dtype=torch.int32).unsqueeze(0).expand(rows, -1).contiguous()
    indices[0, ::5] = -7
    # Row 0: full >K; Row 1: partial >K (only 700 live); Row 2: underfull (200 <= K); Row 3: empty (0)
    lengths = torch.tensor([width, 700, 200, 0], dtype=torch.int32)

    cutoffs = torch.full((rows,), -999, dtype=torch.int32)
    greater = torch.full((rows, tiles), -999, dtype=torch.int32)
    ties = torch.full((rows, tiles), -999, dtype=torch.int32)
    out_s = torch.full((rows, k), 123.0, dtype=torch.float32)
    out_i = torch.full((rows, k), 123, dtype=torch.int32)

    ortk._radix_cutoff_counts[(rows,)](
        scores, indices, lengths, cutoffs, greater, ties, out_s, out_i,
        WIDTH=width, K=k, TILES=tiles, BLOCK=512, ROW_BLOCK=row_block, BITS=8,
    )
    ortk._emit[(rows, tiles)](
        scores.view(torch.int32), indices, lengths, cutoffs, greater, ties,
        out_s.view(torch.int32), out_i,
        WIDTH=width, K=k, TILES=tiles, BLOCK=512, COUNT_BLOCK=triton.next_power_of_2(tiles),
    )
    ref_s, ref_i = ref_ordered_topk(scores, indices, lengths, k)
    assert torch.equal(out_s.view(torch.int32), ref_s.view(torch.int32))
    assert torch.equal(out_i, ref_i)

# 2. Non-radix (_cutoff + _counts + _emit) parity
width, k = 1200, 512
tiles = triton.cdiv(width, 512)
scores = torch.randn((3, width), dtype=torch.float32)
scores[0, ::4] = 0.25
indices = torch.arange(width, dtype=torch.int32).unsqueeze(0).expand(3, -1).contiguous()
lengths = torch.tensor([width, 650, 100], dtype=torch.int32)
ref_s, ref_i = ref_ordered_topk(scores, indices, lengths, k)
# Simulate PreparedRowTopK output_scores (for length <= K, already filled; for >K, unsorted top-K scores)
sel_scores = ref_s.clone()
out_s = torch.where(lengths[:, None] <= k, ref_s, torch.tensor(0.0))
out_i = torch.where(lengths[:, None] <= k, ref_i, torch.tensor(0, dtype=torch.int32))
cutoffs = torch.full((3,), -999, dtype=torch.int32)
greater = torch.full((3, tiles), -999, dtype=torch.int32)
ties = torch.full((3, tiles), -999, dtype=torch.int32)
ortk._cutoff[(3,)](sel_scores.view(torch.int32), lengths, cutoffs, K=k, BLOCK=k)
ortk._counts[(3, tiles)](scores.view(torch.int32), lengths, cutoffs, greater, ties, WIDTH=width, K=k, TILES=tiles, BLOCK=512)
ortk._emit[(3, tiles)](
    scores.view(torch.int32), indices, lengths, cutoffs, greater, ties,
    out_s.view(torch.int32), out_i, WIDTH=width, K=k, TILES=tiles, BLOCK=512, COUNT_BLOCK=triton.next_power_of_2(tiles),
)
assert torch.equal(out_s.view(torch.int32), ref_s.view(torch.int32))
assert torch.equal(out_i, ref_i)

# 3. Observable zero-load proofs:
# (a) _radix_cutoff_counts with length==0 performs 0 loads on Scores & Indices
s_z = torch.randn((2, 1024), dtype=torch.float32)
i_z = torch.arange(1024, dtype=torch.int32).unsqueeze(0).expand(2, -1).contiguous()
l_z = torch.zeros((2,), dtype=torch.int32)
hits = [0]
_LOAD_WATCH_RANGES.clear()
_LOAD_WATCH_RANGES.extend([
    ("Scores", s_z.data_ptr(), s_z.data_ptr() + s_z.nbytes, hits),
    ("Indices", i_z.data_ptr(), i_z.data_ptr() + i_z.nbytes, hits),
])
ortk._radix_cutoff_counts[(2,)](
    s_z, i_z, l_z, torch.empty((2,), dtype=torch.int32), torch.empty((2, 2), dtype=torch.int32),
    torch.empty((2, 2), dtype=torch.int32), torch.empty((2, 512), dtype=torch.float32),
    torch.empty((2, 512), dtype=torch.int32),
    WIDTH=1024, K=512, TILES=2, BLOCK=512, ROW_BLOCK=1024, BITS=8,
)
_LOAD_WATCH_RANGES.clear()
assert hits[0] == 0, f"Expected 0 loads on length==0 radix row, got {hits[0]}"

# (b) _counts on underfull row performs 0 loads on Scores & Cutoffs and writes 0 to Greater/Ties
g_out = torch.full((2, 2), 99, dtype=torch.int32)
t_out = torch.full((2, 2), 99, dtype=torch.int32)
cut_z = torch.zeros((2,), dtype=torch.int32)
hits = [0]
_LOAD_WATCH_RANGES.clear()
_LOAD_WATCH_RANGES.extend([
    ("Scores", s_z.data_ptr(), s_z.data_ptr() + s_z.nbytes, hits),
    ("Cutoffs", cut_z.data_ptr(), cut_z.data_ptr() + cut_z.nbytes, hits),
])
ortk._counts[(2, 2)](s_z.view(torch.int32), torch.tensor([100, 512], dtype=torch.int32),
                     cut_z, g_out, t_out, WIDTH=1024, K=512, TILES=2, BLOCK=512)
_LOAD_WATCH_RANGES.clear()
assert hits[0] == 0 and (g_out == 0).all() and (t_out == 0).all()

# (c) _emit on zero-count & ties-exhausted tiles performs 0 loads on Scores & Indices
g_em = torch.tensor([[500, 0, 0, 0]], dtype=torch.int32)
t_em = torch.tensor([[12, 0, 20, 0]], dtype=torch.int32)  # needed=12 -> tile 0 exhausts ties, tile 2 has tile_gt=0 & ties_before=12>=12
s_em = torch.randn((1, 2048), dtype=torch.float32)
i_em = torch.arange(2048, dtype=torch.int32).unsqueeze(0).contiguous()
# Watch tiles 1, 2, 3 slices of Scores and Indices:
s_dead = s_em[0, 512:]
i_dead = i_em[0, 512:]
hits = [0]
_LOAD_WATCH_RANGES.clear()
_LOAD_WATCH_RANGES.extend([
    ("Scores_dead", s_dead.data_ptr(), s_dead.data_ptr() + s_dead.nbytes, hits),
    ("Indices_dead", i_dead.data_ptr(), i_dead.data_ptr() + i_dead.nbytes, hits),
])
ortk._emit[(1, 4)](
    s_em.view(torch.int32), i_em, torch.tensor([2048], dtype=torch.int32),
    torch.zeros((1,), dtype=torch.int32), g_em, t_em,
    torch.empty((1, 512), dtype=torch.int32), torch.empty((1, 512), dtype=torch.int32),
    WIDTH=2048, K=512, TILES=4, BLOCK=512, COUNT_BLOCK=4,
)
_LOAD_WATCH_RANGES.clear()
assert hits[0] == 0, f"Expected 0 Scores/Indices loads on dead/ties-exhausted _emit tiles, got {hits[0]}"
"""
    _run_triton_interpret(script)


def test_window_staging_interpret_parity_and_zero_loads():
    """Verify window_staging across pow2/non-pow2 WINDOW & HEADS, FP8/BF16, pure-candidate & length<=0 0-load probes."""
    script = _INTERP_PRELUDE + """
from hyperflare_recipes.components import window_staging as ws

torch.manual_seed(3141)

def ref_stage(hk, hv, key, val, starts, states, offsets, lengths, counts, *, capacity, window, first_pos, zero_pad):
    rows = starts.numel()
    heads, dim = key.shape[1], key.shape[2]
    hist_rows = hk.shape[0]
    key_rows = key.shape[0]
    ok = torch.full((rows, capacity, heads, dim), 0x5A, dtype=torch.uint8)
    ov = torch.full((rows, capacity, heads, dim), 0x5A, dtype=torch.uint8)
    for r in range(rows):
        length = int(lengths[r].item())
        start = int(starts[r].item())
        count = int(counts[r].item())
        first = max(start - window, first_pos)
        live_len = min(max(start + count - first, 0), capacity) if length > 0 else 0
        state = int(states[r].item())
        if state < 0:
            state += hist_rows
        state_valid = 0 <= state < hist_rows
        q_off = int(offsets[r].item())
        for p in range(capacity):
            if p >= live_len:
                if zero_pad:
                    ok[r, p] = 0
                    ov[r, p] = 0
                continue
            abs_p = first + p
            if abs_p < start:
                if state_valid:
                    ring = abs_p % window
                    for src, dst in ((hk, ok), (hv, ov)):
                        if src.dtype == torch.float8_e4m3fn:
                            u = src[state, ring].view(torch.uint8)
                            dst[r, p] = torch.where(u == 255, 127, u)
                        else:
                            dst[r, p] = src[state, ring].float().to(torch.float8_e4m3fn).view(torch.uint8)
                else:
                    ok[r, p] = 0
                    ov[r, p] = 0
            else:
                cr = min(max(q_off + abs_p - start, 0), key_rows - 1)
                ok[r, p] = key[cr].float().to(torch.float8_e4m3fn).view(torch.uint8)
                ov[r, p] = val[cr].float().to(torch.float8_e4m3fn).view(torch.uint8)
    return ok, ov

# 1. Parity across pow2 & non-pow2 (heads, window, dim), FP8 (with 0xFF->0x7F NaN) & BF16, zero_pad T/F
for heads, dim, cap, win in ((4, 64, 96, 64), (3, 48, 80, 48)):
    rows = 4
    dim_block, block_p, _ = ws._stage_config(rows, heads, cap, dim)
    key = torch.randn((rows * 20, heads, dim), dtype=torch.bfloat16)
    val = torch.randn_like(key)
    starts = torch.tensor([80, 0, 12, 50], dtype=torch.int64)      # row 0: hist+cand; row 1: pure cand; row 2: short hist+cand; row 3: inactive
    states = torch.tensor([0, 1, -1, 2], dtype=torch.int64)        # includes negative state wrap
    offsets = torch.tensor([0, 20, 40, 60, 80], dtype=torch.int32)
    lengths = torch.tensor([16, 40, 10, 0], dtype=torch.int32)
    counts = torch.tensor([16, 40, 10, 0], dtype=torch.int32)
    for hist_fp8 in (True, False):
        if hist_fp8:
            hk = torch.randn((rows + 1, win, heads, dim), dtype=torch.float32).to(torch.float8_e4m3fn)
            hv = torch.randn((rows + 1, win, heads, dim), dtype=torch.float32).to(torch.float8_e4m3fn)
            # Inject negative FP8 NaN (0xFF) to test canonicalization -> 0x7F
            hk.view(torch.uint8)[0, 0, 0, 0] = 0xFF
            hv.view(torch.uint8)[rows, 0, 0, 0] = 0xFF
        else:
            hk = torch.randn((rows + 1, win, heads, dim), dtype=torch.bfloat16)
            hv = torch.randn((rows + 1, win, heads, dim), dtype=torch.bfloat16)
        for zero_pad in (False, True):
            ok = torch.full((rows, cap, heads, dim), 0x5A, dtype=torch.uint8).view(torch.float8_e4m3fn)
            ov = torch.full((rows, cap, heads, dim), 0x5A, dtype=torch.uint8).view(torch.float8_e4m3fn)
            grid = (triton.cdiv(cap, block_p), rows * heads, 2)
            ws._window_stage_kernel[grid](
                hk, hv, key, val, ok, ov, starts, states, offsets, lengths, counts,
                hk.stride(0), hk.stride(1), hk.stride(2),
                hv.stride(0), hv.stride(1), hv.stride(2),
                key.stride(0), key.stride(1), val.stride(0), val.stride(1),
                ok.stride(0), ok.stride(1), ok.stride(2),
                ov.stride(0), ov.stride(1), ov.stride(2),
                hk.shape[0], key.shape[0], cap, win, 0, heads, dim, dim_block, block_p, hist_fp8, zero_pad,
            )
            ref_k, ref_v = ref_stage(hk, hv, key, val, starts, states, offsets, lengths, counts,
                                     capacity=cap, window=win, first_pos=0, zero_pad=zero_pad)
            assert torch.equal(ok.view(torch.uint8), ref_k)
            assert torch.equal(ov.view(torch.uint8), ref_v)

# 2. Observable zero-load proofs:
# (a) ZERO_PAD=False and length==0 skips Starts/Counts/States/Offsets/HK/HV/Key/Value completely
heads, dim, cap, win = 2, 64, 64, 64
hk = torch.zeros((2, win, heads, dim), dtype=torch.float8_e4m3fn)
hv = torch.zeros_like(hk)
key = torch.zeros((16, heads, dim), dtype=torch.bfloat16)
val = torch.zeros_like(key)
ok = torch.full((2, cap, heads, dim), 0x5A, dtype=torch.uint8).view(torch.float8_e4m3fn)
ov = torch.full_like(ok, 0x5A)
starts = torch.tensor([10, 20], dtype=torch.int64)
states = torch.tensor([0, 1], dtype=torch.int64)
offsets = torch.tensor([0, 8, 16], dtype=torch.int32)
lengths = torch.zeros((2,), dtype=torch.int32)
counts = torch.tensor([8, 8], dtype=torch.int32)
hits = [0]
_LOAD_WATCH_RANGES.clear()
for t in (starts, states, offsets, counts, hk, hv, key, val):
    _LOAD_WATCH_RANGES.append(("skip", t.data_ptr(), t.data_ptr() + t.nbytes, hits))
ws._window_stage_kernel[(2, 4, 2)](
    hk, hv, key, val, ok, ov, starts, states, offsets, lengths, counts,
    hk.stride(0), hk.stride(1), hk.stride(2), hv.stride(0), hv.stride(1), hv.stride(2),
    key.stride(0), key.stride(1), val.stride(0), val.stride(1),
    ok.stride(0), ok.stride(1), ok.stride(2), ov.stride(0), ov.stride(1), ov.stride(2),
    hk.shape[0], key.shape[0], cap, win, 0, heads, dim, 64, 32, True, False,
)
_LOAD_WATCH_RANGES.clear()
assert hits[0] == 0, f"Expected 0 loads on length==0 (ZERO_PAD=False), got {hits[0]}"

# (b) Pure-candidate row (start==0 -> hist_len==0 -> p0 >= hist_len on ALL tiles) skips States/HK/HV completely
starts_pc = torch.tensor([0, 0], dtype=torch.int64)
lengths_pc = torch.tensor([8, 8], dtype=torch.int32)
hits = [0]
_LOAD_WATCH_RANGES.clear()
for t in (states, hk, hv):
    _LOAD_WATCH_RANGES.append(("hist_skip", t.data_ptr(), t.data_ptr() + t.nbytes, hits))
ws._window_stage_kernel[(2, 4, 2)](
    hk, hv, key, val, ok, ov, starts_pc, states, offsets, lengths_pc, counts,
    hk.stride(0), hk.stride(1), hk.stride(2), hv.stride(0), hv.stride(1), hv.stride(2),
    key.stride(0), key.stride(1), val.stride(0), val.stride(1),
    ok.stride(0), ok.stride(1), ok.stride(2), ov.stride(0), ov.stride(1), ov.stride(2),
    hk.shape[0], key.shape[0], cap, win, 0, heads, dim, 64, 32, True, True,
)
_LOAD_WATCH_RANGES.clear()
assert hits[0] == 0, f"Expected 0 States/HK/HV loads on pure-candidate tiles, got {hits[0]}"
"""
    _run_triton_interpret(script)


def test_gated_norm_interpret_parity_and_inactive_row_zero_loads():
    """Verify _gated_rms_norm and _gated_rms_norm_mxfp8 parity, NaN safety, and 0 loads on row >= live."""
    script = _INTERP_PRELUDE + """
from b12x.gemm.blockscaled import mxfp8_scale_offset
from hyperflare_recipes.components import gated_norm as gn

torch.manual_seed(5511)

def ref_gated_norm(hidden, gate, weight, live_n, *, eps, round_norm, bf16_w, silu, norm_before, w_per_head):
    rows, heads, dim = hidden.shape
    out = torch.zeros_like(hidden)
    if live_n == 0:
        return out
    h = hidden[:live_n].float()
    g = gate[:live_n].float()
    g = g * torch.sigmoid(g) if silu else torch.sigmoid(g)
    if not norm_before:
        h = h * g
    w = weight.float().unsqueeze(0) if w_per_head else weight.float().view(1, 1, dim)
    var = (h * h).mean(-1, keepdim=True)
    h = h * torch.rsqrt(var + eps)
    if round_norm:
        h = h.to(torch.bfloat16)
        if bf16_w:
            h = (h * weight.to(torch.bfloat16)).to(torch.bfloat16).float()
        else:
            h = w * h.float()
    else:
        h = w * h
    v = h * g if norm_before else h
    out[:live_n] = v.to(torch.bfloat16)
    return out

rows, heads, dim, hb = 6, 6, 64, 4  # non-pow2 heads=6 exercises head < HEADS mask!
live_n = 4
eps = 1e-6
hidden = torch.randn((rows, heads, dim), dtype=torch.bfloat16)
gate_backing = torch.randn((rows, heads + 2, dim), dtype=torch.bfloat16)
gate = gate_backing[:, :heads, :]
# Inject NaNs into inactive rows (>= live_n) to prove they never poison outputs!
hidden[live_n:] = float("nan")
gate[live_n:] = float("nan")
live = torch.tensor([live_n], dtype=torch.int32)

for silu, round_norm, bf16_w, norm_before, w_per_head in (
    (True, True, True, True, False),
    (False, False, False, True, False),
    (True, False, False, False, True),
    (False, True, False, True, True),
):
    w_shape = (heads, dim) if w_per_head else (dim,)
    weight = torch.randn(w_shape, dtype=torch.bfloat16 if bf16_w else torch.float32)
    out = torch.full_like(hidden, -9.0)
    grid = (rows, triton.cdiv(heads, hb))
    gn._gated_rms_norm[grid](
        hidden, gate, weight, out, live, gate.stride(0),
        EPS=eps, HEADS=heads, DIM=dim, HEAD_BLOCK=hb,
        ROUND_NORMALIZED=round_norm, BF16_WEIGHT=bf16_w, SILU_GATE=silu,
        NORM_BEFORE_GATE=norm_before, WEIGHT_PER_HEAD=w_per_head,
    )
    ref = ref_gated_norm(hidden, gate, weight, live_n, eps=eps, round_norm=round_norm,
                         bf16_w=bf16_w, silu=silu, norm_before=norm_before, w_per_head=w_per_head)
    torch.testing.assert_close(out[:live_n].float(), ref[:live_n].float(), atol=2e-2, rtol=2e-2)
    assert (out[live_n:] == 0).all()

# Test _gated_rms_norm_mxfp8 (both Output non-None and Output=None)
weight = torch.randn((dim,), dtype=torch.bfloat16)
groups = heads * dim // 32
for write_out in (True, False):
    out_bf16 = torch.full_like(hidden, -9.0) if write_out else None
    vals = torch.full((rows, heads * dim), 99, dtype=torch.uint8).view(torch.float8_e4m3fn)
    scale_rows = torch.zeros((rows, groups), dtype=torch.uint8)
    # Allocate enough room for swizzled MMA scales (padded to 128 rows x 4-aligned groups)
    pad_rows = ((rows + 127) // 128) * 128
    pad_groups = ((groups + 3) // 4) * 4
    scale_mma = torch.zeros((pad_rows * pad_groups,), dtype=torch.uint8)
    gn._gated_rms_norm_mxfp8[(rows, triton.cdiv(heads, hb))](
        hidden, gate, weight, out_bf16, live, gate.stride(0), vals, scale_rows, scale_mma,
        EPS=eps, HEADS=heads, DIM=dim, HEAD_BLOCK=hb,
        ROUND_NORMALIZED=True, BF16_WEIGHT=True, SILU_GATE=True,
        NORM_BEFORE_GATE=True, WEIGHT_PER_HEAD=False,
    )
    ref = ref_gated_norm(hidden, gate, weight, live_n, eps=eps, round_norm=True,
                         bf16_w=True, silu=True, norm_before=True, w_per_head=False)
    if write_out:
        torch.testing.assert_close(out_bf16[:live_n].float(), ref[:live_n].float(), atol=2e-2, rtol=2e-2)
        assert (out_bf16[live_n:] == 0).all()
    # Inactive rows must be exact 0 FP8 values and exact 127 (scale=1.0) UE8M0 bytes!
    assert (vals[live_n:].view(torch.uint8) == 0).all()
    assert (scale_rows[live_n:] == 127).all()
    # Active rows dequantize accurately back to ref
    x_live = ref[:live_n].reshape(live_n, groups, 32).float()
    amax = x_live.abs().amax(-1)
    ratio = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    exp = torch.ceil(torch.log2(ratio)).clamp(-127.0, 127.0)
    ref_bytes = (exp + 127).to(torch.uint8)
    ref_q = (x_live / torch.exp2(exp).unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(live_n, heads * dim)
    # Match scale bytes and dequantized values within BF16/FP8 tolerance
    deq = vals[:live_n].float().reshape(live_n, groups, 32) * torch.exp2(scale_rows[:live_n].float() - 127.0).unsqueeze(-1)
    ref_deq = ref_q.float().reshape(live_n, groups, 32) * torch.exp2(exp).unsqueeze(-1)
    torch.testing.assert_close(deq, ref_deq, atol=5e-2, rtol=5e-2)

# Observable zero-load proof: live == 0 performs 0 loads on Hidden, Gate, Weight for BOTH kernels!
live_zero = torch.zeros((1,), dtype=torch.int32)
hits = [0]
_LOAD_WATCH_RANGES.clear()
for t in (hidden, gate_backing, weight):
    _LOAD_WATCH_RANGES.append(("gn_skip", t.data_ptr(), t.data_ptr() + t.nbytes, hits))
gn._gated_rms_norm[(rows, triton.cdiv(heads, hb))](
    hidden, gate, weight, torch.empty_like(hidden), live_zero, gate.stride(0),
    EPS=eps, HEADS=heads, DIM=dim, HEAD_BLOCK=hb,
    ROUND_NORMALIZED=True, BF16_WEIGHT=True, SILU_GATE=True,
    NORM_BEFORE_GATE=True, WEIGHT_PER_HEAD=False,
)
gn._gated_rms_norm_mxfp8[(rows, triton.cdiv(heads, hb))](
    hidden, gate, weight, torch.empty_like(hidden), live_zero, gate.stride(0),
    vals, scale_rows, scale_mma,
    EPS=eps, HEADS=heads, DIM=dim, HEAD_BLOCK=hb,
    ROUND_NORMALIZED=True, BF16_WEIGHT=True, SILU_GATE=True,
    NORM_BEFORE_GATE=True, WEIGHT_PER_HEAD=False,
)
_LOAD_WATCH_RANGES.clear()
assert hits[0] == 0, f"Expected 0 Hidden/Gate/Weight loads on row>=live, got {hits[0]}"
"""
    _run_triton_interpret(script)


def test_host_dispatch_pdl_and_launch_configs(monkeypatch):
    """Verify steering launch configs and SM90+ PDL dispatch routing across steering, ordered_row_topk, window_staging."""
    assert st._steering_launch_config(256) == (256, 1)
    assert st._steering_launch_config(1024) == (1024, 4)
    assert st._steering_launch_config(2560) == (4096, 8)
    assert st._steering_launch_config(5120) == (8192, 16)
    assert st._steering_launch_config(8192) == (8192, 16)
    assert st._steering_launch_config(12288) == (1024, 8)

    calls = []

    class _FakeWrapped:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                calls.append((self.kernel, grid, kwargs))
            return _launch

    monkeypatch.setattr(torch.library, "wrap_triton", _FakeWrapped)

    # window_staging PDL routing
    hk = torch.empty((2, 64, 4, 128), dtype=torch.float8_e4m3fn)
    hv = torch.empty_like(hk)
    key = torch.empty((8, 4, 128), dtype=torch.bfloat16)
    val = torch.empty_like(key)
    ok = torch.empty((2, 64, 4, 128), dtype=torch.float8_e4m3fn)
    ov = torch.empty_like(ok)
    starts = torch.zeros((2,), dtype=torch.int64)
    states = torch.zeros((2,), dtype=torch.int64)
    offsets = torch.zeros((3,), dtype=torch.int32)
    lengths = torch.ones((2,), dtype=torch.int32)
    for pdl in (False, True):
        calls.clear()
        monkeypatch.setattr(ws, "_supports_pdl", lambda _d, _p=pdl: _p)
        ws._launch_window_stage(
            hk, hv, key, val, ok, ov, starts, states, offsets, lengths, lengths,
            rows=2, capacity=64, window=64, first_position=0, zero_pad=False,
            ok_strides=ok.stride()[:3], ov_strides=ov.stride()[:3],
        )
        assert calls[0][0] is (ws._window_stage_kernel_pdl if pdl else ws._window_stage_kernel)
        assert calls[0][2].get("launch_pdl", False) is pdl

    # ordered_row_topk PDL routing (radix and non-radix)
    op = object.__new__(ortk.PreparedOrderedRowTopK)
    op.rows, op.width, op.topk, op.tiles = 2, 1024, 512, 2
    op.scores = torch.empty((2, 1024), dtype=torch.float32)
    op.lengths = torch.full((2,), 1024, dtype=torch.int32)
    op.indices = torch.zeros((2, 1024), dtype=torch.int32)
    op.output_scores = torch.empty((2, 512), dtype=torch.float32)
    op.output = torch.empty((2, 512), dtype=torch.int32)
    op.cutoffs = torch.empty((2,), dtype=torch.int32)
    op.greater = torch.empty((2, 2), dtype=torch.int32)
    op.ties = torch.empty((2, 2), dtype=torch.int32)
    op.selection = lambda *a: None
    for pdl in (False, True):
        monkeypatch.setattr(ortk, "_supports_pdl", lambda _d, _p=pdl: _p)
        calls.clear()
        op.radix = True
        op._run()
        assert calls[0][0] is (ortk._radix_cutoff_counts_pdl if pdl else ortk._radix_cutoff_counts)
        assert calls[1][0] is (ortk._emit_pdl if pdl else ortk._emit)
        assert all(c[2].get("launch_pdl", False) is pdl for c in calls)
        calls.clear()
        op.radix = False
        op._run()
        assert calls[0][0] is (ortk._cutoff_pdl if pdl else ortk._cutoff)
        assert calls[1][0] is (ortk._counts_pdl if pdl else ortk._counts)
        assert calls[2][0] is (ortk._emit_pdl if pdl else ortk._emit)
        assert all(c[2].get("launch_pdl", False) is pdl for c in calls)


@pytest.mark.skipif(not HAS_CUOBJDUMP, reason="cuobjdump not available")
def test_sm120_aot_sass_contracts_and_zero_spills():
    """Compile all 4 components AOT for sm_120a and assert 0 LDL/STL spills, barrier cuts, and PDL PTX."""
    # 1. steering: single-pass 5120 R2/R1 and 2-pass 5120 R2
    st_sig = {
        "InPtr": "*bf16", "OutPtr": "*bf16", "BasisPtr": "*fp32", "GainPtr": "*fp32", "ScalePtr": "*fp32",
        "strength": "fp64", "in_row_stride": "i32", "out_row_stride": "i32",
        "basis_row_stride": "i32", "scale_row_stride": "i32",
    }
    st_div = {"in_row_stride", "out_row_stride", "basis_row_stride"}
    st_r2 = _compile_sm120(
        st._project_subspace_steering_kernel_pdl, st_sig,
        {"HIDDEN": 5120, "RANK": 2, "HAS_STRENGTH": True, "HAS_GAIN": True, "BLOCK_D": 8192},
        num_warps=16, div16_args=st_div,
    )
    assert (st_r2.stack, st_r2.ldl, st_r2.stl) == (0, 0, 0)
    assert st_r2.bars <= 3 and st_r2.regs <= 64 and st_r2.sass_count <= 360
    assert "griddepcontrol.wait" in st_r2.ptx and "griddepcontrol.launch_dependents" in st_r2.ptx

    st_r1 = _compile_sm120(
        st._project_subspace_steering_kernel_pdl, st_sig,
        {"HIDDEN": 5120, "RANK": 1, "HAS_STRENGTH": True, "HAS_GAIN": True, "BLOCK_D": 8192},
        num_warps=16, div16_args=st_div,
    )
    assert (st_r1.stack, st_r1.ldl, st_r1.stl) == (0, 0, 0)
    assert st_r1.bars <= 1 and st_r1.regs <= 60

    st_2p = _compile_sm120(
        st._project_subspace_steering_kernel, st_sig,
        {"HIDDEN": 5120, "RANK": 2, "HAS_STRENGTH": True, "HAS_GAIN": True, "BLOCK_D": 1024},
        num_warps=8, div16_args=st_div,
    )
    assert (st_2p.stack, st_2p.ldl, st_2p.stl) == (0, 0, 0)
    assert st_2p.bars <= 3 and "griddepcontrol" not in st_2p.ptx

    # 2. ordered_row_topk: W=32768 chunked eliminates 1,008B / 1,132 LDL+STL spills!
    rad_32k = _compile_sm120(
        ortk._radix_cutoff_counts_pdl,
        {"Scores": "*fp32", "Indices": "*i32", "Lengths": "*i32", "Cutoffs": "*i32",
         "Greater": "*i32", "Ties": "*i32", "OutScores": "*fp32", "OutIndices": "*i32"},
        {"WIDTH": 32768, "K": 2048, "TILES": 64, "BLOCK": 512, "ROW_BLOCK": 32768, "BITS": 8},
        num_warps=16,
    )
    assert (rad_32k.ldl, rad_32k.stl) == (0, 0) and rad_32k.stack <= 16 and rad_32k.regs <= 64
    assert "griddepcontrol.wait" in rad_32k.ptx and "griddepcontrol.launch_dependents" in rad_32k.ptx

    # 3. window_staging: 0 spills + exact PDL PTX
    ws_sig = {
        "HK": "*fp8e4nv", "HV": "*fp8e4nv", "Key": "*bf16", "Value": "*bf16", "OK": "*fp8e4nv", "OV": "*fp8e4nv",
        "Starts": "*i64", "States": "*i64", "Offsets": "*i32", "Lengths": "*i32", "Counts": "*i32",
        "HK_SR": "i32", "HK_SP": "i32", "HK_SH": "i32", "HV_SR": "i32", "HV_SP": "i32", "HV_SH": "i32",
        "K_ST": "i32", "K_SH": "i32", "V_ST": "i32", "V_SH": "i32",
        "OK_SR": "i32", "OK_SP": "i32", "OK_SH": "i32", "OV_SR": "i32", "OV_SP": "i32", "OV_SH": "i32",
        "HIST_ROWS": "i32", "KEY_ROWS": "i32",
    }
    ws_div = {"HK_SR", "HK_SP", "HK_SH", "HV_SR", "HV_SP", "HV_SH",
              "K_ST", "K_SH", "V_ST", "V_SH", "OK_SR", "OK_SP", "OK_SH", "OV_SR", "OV_SP", "OV_SH"}
    ws_c = _compile_sm120(
        ws._window_stage_kernel_pdl, ws_sig,
        {"CAPACITY": 2176, "WINDOW": 2048, "FIRST_POS": 0, "HEADS": 8, "DIM": 128,
         "DIM_BLOCK": 128, "BLOCK_P": 64, "HIST_IS_FP8": True, "ZERO_PAD": False},
        num_warps=8, div16_args=ws_div,
    )
    assert (ws_c.stack, ws_c.ldl, ws_c.stl) == (0, 0, 0) and ws_c.bars == 0 and ws_c.shared == 0
    assert "griddepcontrol.wait" in ws_c.ptx and "griddepcontrol.launch_dependents" in ws_c.ptx

    # 4. gated_norm: 0 SMEM / 0 BAR on _gated_rms_norm, <=32B / 1 BAR / 18 MUFU on _gated_rms_norm_mxfp8
    gn_bf = _compile_sm120(
        gn._gated_rms_norm,
        {"Hidden": "*bf16", "Gate": "*bf16", "Weight": "*bf16", "Output": "*bf16",
         "Live": "*i32", "gate_row_stride": "i32"},
        {"EPS": 1e-6, "HEADS": 32, "DIM": 128, "HEAD_BLOCK": 8, "ROUND_NORMALIZED": True,
         "BF16_WEIGHT": True, "SILU_GATE": True, "NORM_BEFORE_GATE": True, "WEIGHT_PER_HEAD": False},
        num_warps=4, div16_args={"gate_row_stride"},
    )
    assert (gn_bf.stack, gn_bf.ldl, gn_bf.stl) == (0, 0, 0) and gn_bf.bars == 0 and gn_bf.shared == 0

    gn_fp8 = _compile_sm120(
        gn._gated_rms_norm_mxfp8,
        {"Hidden": "*bf16", "Gate": "*bf16", "Weight": "*bf16", "Output": "*bf16",
         "Live": "*i32", "gate_row_stride": "i32", "Values": "*fp8e4nv", "ScaleRows": "*u8", "ScaleMma": "*u8"},
        {"EPS": 1e-6, "HEADS": 32, "DIM": 128, "HEAD_BLOCK": 8, "ROUND_NORMALIZED": True,
         "BF16_WEIGHT": True, "SILU_GATE": True, "NORM_BEFORE_GATE": True, "WEIGHT_PER_HEAD": False},
        num_warps=4, div16_args={"gate_row_stride"},
    )
    assert (gn_fp8.stack, gn_fp8.ldl, gn_fp8.stl) == (0, 0, 0)
    assert gn_fp8.bars <= 1 and gn_fp8.shared <= 32 and gn_fp8.mufu <= 18

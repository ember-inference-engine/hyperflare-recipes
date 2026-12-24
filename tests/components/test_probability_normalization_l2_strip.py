# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""L2 batch-row striping in PreparedProbabilityNormalization preserves exact bits."""

import os

import pytest
import torch
import triton

from hyperflare_recipes.components.probability_normalization import (
    PreparedProbabilityNormalization,
    _BLOCK,
    _apply,
    _device_l2_bytes,
    _filter,
    _l2_row_strip,
    _maxima,
    _totals,
)

_CUDA_AVAILABLE = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()
_CUDA_SKIP = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA")
_L2_96_MIB = 96 * 1024 * 1024
_VOCAB = 129280


def _unstriped_reference(probabilities: torch.Tensor, params: torch.Tensor,
                         valid: torch.Tensor, *, in_place: bool):
    batch, width, vocabulary = probabilities.shape
    rows = batch * width
    blocks = triton.cdiv(vocabulary, _BLOCK)
    reduce = triton.next_power_of_2(blocks)
    out = probabilities.clone() if in_place else torch.empty_like(probabilities)
    src = out if in_place else probabilities
    out_valid = valid.clone()
    maxima = torch.full((rows, blocks), float("nan"), dtype=torch.float32, device=probabilities.device)
    masses = torch.full_like(maxima, float("nan"))
    totals = torch.full((rows,), float("nan"), dtype=torch.float32, device=probabilities.device)
    grid = (rows, blocks)
    _maxima[grid](src, params, maxima, 0, vocabulary, width, params.stride(0), blocks, _BLOCK)
    _filter[grid](
        src, params, maxima, masses, out, 0,
        vocabulary, width, params.stride(0), blocks, reduce, _BLOCK,
        in_place,
        enable_fp_fusion=False,
    )
    _totals[(rows,)](masses, totals, out_valid, 0, blocks, reduce)
    _apply[grid](out, out_valid, totals, 0, vocabulary, _BLOCK)
    return out, out_valid


def _make_inputs(batch: int, width: int, vocabulary: int, seed: int, device: torch.device):
    gen = torch.Generator(device=device).manual_seed(seed)
    probs = torch.rand((batch, width, vocabulary), generator=gen, dtype=torch.float32, device=device)
    flat = probs.view(-1, vocabulary)
    rows = flat.shape[0]
    special_indices = (0, 1, 2, 3, 4, 63, 64, 65, rows - 1)
    for kind, row in enumerate(special_indices):
        if row >= rows:
            continue
        if kind % 6 == 0:
            flat[row, vocabulary // 2] = float("nan")
        elif kind % 6 == 1:
            flat[row, 0] = float("inf")
        elif kind % 6 == 2:
            flat[row, 0] = -float("inf")
        elif kind % 6 == 3:
            flat[row].zero_()
            flat[row, 0] = -0.0
        elif kind % 6 == 4:
            flat[row].fill_(-1.0)
        else:
            flat[row, :4] = torch.tensor([-1.0, -0.0, 0.0, 0.25], device=device)
    params = torch.zeros((batch, 12), dtype=torch.float32, device=device)[:, :6]
    params[:, 0] = 1.0
    min_pattern = torch.tensor([0.0, 0.05, -0.0, 0.5, 1.1, float("nan")], device=device)
    params[:, 2] = min_pattern[torch.arange(batch, device=device) % min_pattern.numel()]
    valid = torch.ones((batch, width), dtype=torch.bool, device=device)
    if rows > 1:
        valid.view(-1)[1] = False
    if rows > 64:
        valid.view(-1)[64] = False
    valid.view(-1)[-1] = (batch % 2 == 1)
    return probs, params, valid


def test_l2_row_strip_sizing(monkeypatch):
    assert _device_l2_bytes(torch.device("cpu")) == 0
    # Partial device stubs without L2_cache_size degrade safely to 0.
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: object())
    assert _device_l2_bytes(torch.device("cuda", 0)) == 0
    assert _l2_row_strip(128, _VOCAB, 4, 0) == 128
    assert _l2_row_strip(0, _VOCAB, 4, _L2_96_MIB) == 0
    assert _l2_row_strip(1, _VOCAB, 4, _L2_96_MIB) == 1
    # 128 rows in-place is 63.125 MiB <= 64 MiB (2/3 of 96 MiB L2): stay unstriped.
    assert _l2_row_strip(128, _VOCAB, 4, _L2_96_MIB, in_place=True) == 128
    # Out-of-place doubles live footprint (126.25 MiB > 64 MiB): strip to 64 rows.
    assert _l2_row_strip(128, _VOCAB, 4, _L2_96_MIB, in_place=False) == 64
    assert _l2_row_strip(256, _VOCAB, 4, _L2_96_MIB, in_place=True) == 64
    assert _l2_row_strip(512, _VOCAB, 4, _L2_96_MIB, in_place=True) == 64
    assert _l2_row_strip(48, _VOCAB, 4, _L2_96_MIB) == 48
    # 1024 rows hits _MAX_STRIPS=8 cap -> 128 rows -> 63.125 MiB <= 64 MiB in-place,
    # but out-of-place (126.25 MiB > 64 MiB) falls back to unstriped 1024.
    assert _l2_row_strip(1024, _VOCAB, 4, _L2_96_MIB, in_place=True) == 128
    assert _l2_row_strip(1024, _VOCAB, 4, _L2_96_MIB, in_place=False) == 1024
    # 24 MiB L2 (SM121): 64 rows @ V=154880 out-of-place exceeds 16 MiB at _MIN_STRIP_ROWS=16 -> unstriped.
    l2_24_mib = 24 * 1024 * 1024
    assert _l2_row_strip(64, 154880, 4, l2_24_mib, in_place=False) == 64
    # 128 rows @ _VOCAB out-of-place fits 16 rows/strip within 16 MiB on 24 MiB L2 and strips through 128 MiB L2.
    assert _l2_row_strip(128, _VOCAB, 4, l2_24_mib, in_place=False) == 16
    assert _l2_row_strip(128, _VOCAB, 4, 128 * 1024 * 1024, in_place=False) == 86
    assert _l2_row_strip(193, _VOCAB, 4, l2_24_mib, in_place=True) == 25
    assert _l2_row_strip(193, _VOCAB, 4, 128 * 1024 * 1024, in_place=True) == 86
    assert _l2_row_strip(512, 17, 4, _L2_96_MIB) == 512
    assert _l2_row_strip(16, 64 * 1024 * 1024, 4, _L2_96_MIB) == 16


def test_prepared_scratch_sized_to_rows_and_zero_realloc_on_fallback(monkeypatch):
    # Reusable scratch is sized to self.rows so out-of-place fallback never reallocates in run().
    output = torch.empty((193, 1, 256), dtype=torch.float32)
    valid = torch.ones((193, 1), dtype=torch.bool)
    op = PreparedProbabilityNormalization(output, valid)
    assert op.rows == 193
    assert not hasattr(op, "strip_rows")
    assert op.maxima.shape == (193, op.blocks)
    assert op.masses.shape == (193, op.blocks)
    assert op.totals.shape == (193,)

    # Simulate a CUDA-like L2 budget where in-place strips and out-of-place falls back to full rows,
    # verifying run() issues zero torch.empty allocations.
    op._l2_bytes = 24 * 1024 * 1024
    launched = []
    class _StubLauncher:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, _grid):
            return lambda *args, **kwargs: launched.append(self.name)

    monkeypatch.setattr(
        "hyperflare_recipes.components.probability_normalization.torch.library.wrap_triton",
        lambda fn: _StubLauncher(fn.__name__),
    )
    orig_empty = torch.empty

    def _forbid_empty(*args, **kwargs):
        raise AssertionError("PreparedProbabilityNormalization.run() unexpectedly called torch.empty")

    monkeypatch.setattr(torch, "empty", _forbid_empty)
    src = orig_empty((193, 1, 256), dtype=torch.float32)
    params = orig_empty((193, 6), dtype=torch.float32)
    op.run(src, params, output, valid)
    assert len(launched) >= 4


@_CUDA_SKIP
def test_scratch_sized_to_rows_on_cuda():
    device = torch.device("cuda", 0)
    l2_bytes = _device_l2_bytes(device)
    expected_strip = _l2_row_strip(193, _VOCAB, 4, l2_bytes, in_place=True)
    output = torch.empty((193, 1, _VOCAB), dtype=torch.float32, device=device)
    valid = torch.ones((193, 1), dtype=torch.bool, device=device)
    op = PreparedProbabilityNormalization(output, valid)
    assert op.rows == 193
    assert op.maxima.shape == (193, op.blocks)
    assert op.masses.shape == (193, op.blocks)
    assert op.totals.shape == (193,)
    assert expected_strip < 193 or l2_bytes == 0


@_CUDA_SKIP
@pytest.mark.parametrize(
    ("batch", "width"),
    [(1, 1), (64, 1), (65, 1), (96, 1), (128, 1), (193, 1), (32, 3), (1, 8), (8, 8), (11, 8), (16, 8)],
)
@pytest.mark.parametrize("in_place", [True, False])
@torch.no_grad()
def test_striped_matches_unstriped_bitwise(batch, width, in_place):
    device = torch.device("cuda", 0)
    probs, params, valid = _make_inputs(batch, width, _VOCAB, seed=1000 + batch * 17 + width, device=device)
    ref_out, ref_valid = _unstriped_reference(probs, params, valid, in_place=in_place)
    cand_in = probs.clone()
    cand_out = cand_in if in_place else torch.full_like(probs, float("nan"))
    cand_valid = valid.clone()
    op = PreparedProbabilityNormalization(cand_out, cand_valid)
    op.maxima.fill_(float("nan"))
    op.masses.fill_(float("nan"))
    op.totals.fill_(float("nan"))
    returned = op(cand_in, params)
    assert returned is cand_out
    assert torch.equal(cand_out.view(torch.int32), ref_out.view(torch.int32))
    assert torch.equal(cand_valid, ref_valid)
    if not in_place:
        assert torch.equal(cand_in.view(torch.int32), probs.view(torch.int32))


@_CUDA_SKIP
@pytest.mark.parametrize("functional_mode", [False, True])
@pytest.mark.parametrize("valid_1d", [False, True])
@torch.no_grad()
def test_striped_functional_1d_valid_and_smaller_batch(functional_mode, valid_1d):
    device = torch.device("cuda", 0)
    l2_bytes = _device_l2_bytes(device)
    # 193 rows (~95.2 MiB FP32) exceeds 2/3 L2 on 96-128 MiB GPUs so multi-strip stays active.
    rows = 193
    assert _l2_row_strip(rows, _VOCAB, 4, l2_bytes, in_place=True) < rows or l2_bytes == 0
    probs, params, valid_2d = _make_inputs(rows, 1, _VOCAB, seed=2026, device=device)
    valid = valid_2d.view(-1) if valid_1d else valid_2d
    ref_out, ref_valid = _unstriped_reference(probs, params, valid, in_place=True)
    cand = probs.clone()
    cand_valid = valid.clone()
    op = PreparedProbabilityNormalization(cand, cand_valid)
    if functional_mode:
        op.functional()
        assert op.maxima is None and op.masses is None and op.totals is None
    op.run(cand, params, cand, cand_valid)
    assert torch.equal(cand.view(torch.int32), ref_out.view(torch.int32))
    assert torch.equal(cand_valid, ref_valid)

    small_probs, small_params, small_valid_2d = _make_inputs(33, 1, _VOCAB, seed=2027, device=device)
    small_valid = small_valid_2d.view(-1) if valid_1d else small_valid_2d
    ref_s_out, ref_s_valid = _unstriped_reference(small_probs, small_params, small_valid, in_place=False)
    got_s_out = torch.full_like(small_probs, float("nan"))
    got_s_valid = small_valid.clone()
    op.run(small_probs, small_params, got_s_out, got_s_valid)
    assert torch.equal(got_s_out.view(torch.int32), ref_s_out.view(torch.int32))
    assert torch.equal(got_s_valid, ref_s_valid)


@_CUDA_SKIP
@pytest.mark.parametrize("in_place", [True, False])
@torch.no_grad()
def test_striped_cuda_graph_and_inductor_compile(in_place):
    device = torch.device("cuda", 0)
    l2_bytes = _device_l2_bytes(device)
    # 193 rows in-place and 128 rows out-of-place both strip across every L2 size from 24 MiB (SM121) to 128 MiB.
    rows = 193 if in_place else 128
    assert _l2_row_strip(rows, _VOCAB, 4, l2_bytes, in_place=in_place) < rows or l2_bytes == 0
    probs, params, valid = _make_inputs(rows, 1, _VOCAB, seed=3031, device=device)
    ref_out, ref_valid = _unstriped_reference(probs, params, valid, in_place=in_place)

    def run_compiled(fn):
        work_in = probs.clone()
        work_out = work_in if in_place else torch.full_like(probs, float("nan"))
        work_valid = valid.clone()
        fn(work_in, params, work_out, work_valid)
        assert torch.equal(work_out.view(torch.int32), ref_out.view(torch.int32))
        assert torch.equal(work_valid, ref_valid)

    buf_out = torch.empty_like(probs)
    buf_valid = torch.empty_like(valid)
    op = PreparedProbabilityNormalization(buf_out, buf_valid)
    compiled = torch.compile(op.run, backend="inductor", dynamic=False, fullgraph=True)
    run_compiled(compiled)

    buf_in = probs.clone()
    graph_out = buf_in if in_place else buf_out
    buf_valid.copy_(valid)
    op.run(buf_in, params, graph_out, buf_valid)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.run(buf_in, params, graph_out, buf_valid)
    buf_in.copy_(probs)
    if not in_place:
        graph_out.fill_(float("nan"))
    buf_valid.copy_(valid)
    op.maxima.fill_(float("nan"))
    op.masses.fill_(float("nan"))
    op.totals.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out.view(torch.int32), ref_out.view(torch.int32))
    assert torch.equal(buf_valid, ref_valid)
    graph.reset()


def test_apply_skips_division_when_total_is_exact_one_in_interpreter():
    """_apply early-return on total == 1.0 preserves exact bits for normalized rows and still handles invalid rows."""
    import subprocess
    import sys

    script = """
import torch
import triton
from hyperflare_recipes.components.probability_normalization import _BLOCK, _apply, _filter, _maxima, _totals

vocab = 32
rows = 4
blocks = triton.cdiv(vocab, _BLOCK)
reduce = triton.next_power_of_2(blocks)
probs = torch.zeros((rows, 1, vocab), dtype=torch.float32)
# Row 0: exact total == 1.0 with a negative zero that _filter must scrub to +0.0 before _apply returns early.
probs[0, 0, 0] = 0.5
probs[0, 0, 1] = 0.25
probs[0, 0, 2] = 0.25
probs[0, 0, 3] = -0.0
# Row 1: total == 2.0 (must divide by 2.0).
probs[1, 0, 4] = 1.0
probs[1, 0, 5] = 1.0
# Row 2: pre-marked invalid even though mass would be 1.0 (must overwrite with one-hot token 0).
probs[2, 0, 6] = 1.0
# Row 3: +inf entry (invalidated by _totals, overwritten with one-hot token 0).
probs[3, 0, 7] = float("inf")

params = torch.zeros((rows, 6), dtype=torch.float32)
params[:, 0] = 1.0
valid = torch.tensor([[True], [True], [False], [True]], dtype=torch.bool)
maxima = torch.zeros((rows, blocks), dtype=torch.float32)
masses = torch.zeros((rows, blocks), dtype=torch.float32)
totals = torch.zeros((rows,), dtype=torch.float32)

out = probs.clone()
_maxima[(rows, blocks)](out, params, maxima, 0, vocab, 1, params.stride(0), blocks, _BLOCK, valid, True)
_filter[(rows, blocks)](out, params, maxima, masses, out, 0, vocab, 1, params.stride(0), blocks, reduce, _BLOCK, True, valid, True)
_totals[(rows,)](masses, totals, valid, 0, blocks, reduce)
assert totals[0].item() == 1.0
assert totals[1].item() == 2.0
_apply[(rows, blocks)](out, valid, totals, 0, vocab, _BLOCK)

assert valid.view(-1).tolist() == [True, True, False, False]
# Row 0 exact float bits (including +0.0 sign bit on token 3).
expected0 = torch.zeros((vocab,), dtype=torch.float32)
expected0[0], expected0[1], expected0[2] = 0.5, 0.25, 0.25
assert torch.equal(out[0, 0].view(torch.int32), expected0.view(torch.int32))
# Row 1 normalized by 2.0.
expected1 = torch.zeros((vocab,), dtype=torch.float32)
expected1[4], expected1[5] = 0.5, 0.5
assert torch.equal(out[1, 0].view(torch.int32), expected1.view(torch.int32))
# Rows 2 and 3 forced to one-hot token 0.
one_hot = torch.zeros((vocab,), dtype=torch.float32)
one_hot[0] = 1.0
assert torch.equal(out[2, 0].view(torch.int32), one_hot.view(torch.int32))
assert torch.equal(out[3, 0].view(torch.int32), one_hot.view(torch.int32))
"""
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    subprocess.run([sys.executable, "-c", script], env=env, check=True)

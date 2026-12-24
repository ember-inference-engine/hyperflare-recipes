# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ReadOnlyFnFusedM18 bucket routing and arrive_counter wiring in mhc_overlap."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import mhc_overlap
from hyperflare_recipes.components.mhc import MHCWeights


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor subclass presenting a CUDA device without requiring a GPU."""

    _fake_device = torch.device("cuda", 0)

    @staticmethod
    def __new__(cls, data: torch.Tensor, *, device: str = "cuda:0"):
        obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
        obj._fake_device = torch.device(device)
        return obj

    @property
    def device(self) -> torch.device:  # type: ignore[override]
        return self._fake_device


@pytest.mark.parametrize(
    ("fused_supported", "fused_max", "expected"),
    [
        (True, 16, {1: 8, 8: 8, 9: 16, 12: 16, 16: 16, 17: 4096, 512: 4096}),
        (True, 8, {1: 8, 8: 8, 9: 4096, 16: 4096}),
        (False, 16, {1: 8, 8: 8, 9: 4096, 16: 4096}),
    ],
)
def test_fn_sinkhorn_bucket_respects_fused_max_tokens(
    monkeypatch: pytest.MonkeyPatch,
    fused_supported: bool,
    fused_max: int,
    expected: dict[int, int],
) -> None:
    import b12x.norm.mhc as b12x_mhc

    monkeypatch.setattr(b12x_mhc, "SPLIT_LAGGED_MAX_TOKENS", 4096, raising=False)
    monkeypatch.setattr(
        b12x_mhc, "MHC_SPLIT_LAGGED_SUPPORTS_FUSED_M18", fused_supported, raising=False
    )
    monkeypatch.setattr(
        b12x_mhc, "SPLIT_LAGGED_FUSED_MAX_TOKENS", fused_max, raising=False
    )
    for tokens, want in expected.items():
        assert mhc_overlap._fn_sinkhorn_bucket(tokens) == want


def test_split_lagged_mhc_preallocates_and_passes_arrive_counter_capture_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.norm.mhc as b12x_mhc
    import b12x.preparation as b12x_prep

    monkeypatch.setattr(b12x_mhc, "SPLIT_LAGGED_MAX_TOKENS", 4096, raising=False)
    monkeypatch.setattr(
        b12x_mhc, "MHC_SPLIT_LAGGED_SUPPORTS_FUSED_M18", True, raising=False
    )
    monkeypatch.setattr(b12x_mhc, "SPLIT_LAGGED_FUSED_MAX_TOKENS", 16, raising=False)
    monkeypatch.setattr(b12x_mhc, "supports_split_lagged", lambda *a, **kw: True)
    monkeypatch.setattr(
        b12x_mhc, "split_lagged_partials_shape", lambda t, h: (t, h // 32, 32)
    )
    monkeypatch.setattr(mhc_overlap, "record_numeric_tensor", lambda *a, **kw: None)
    monkeypatch.setattr(b12x_prep, "load_programs", lambda r: None)

    counters: dict[tuple[int, int], torch.Tensor] = {}
    runners: dict[tuple, object] = {}
    monkeypatch.setattr(mhc_overlap, "_SPLIT_MHC_ARRIVE_COUNTERS", counters)
    monkeypatch.setattr(mhc_overlap, "_SPLIT_MHC_RUNNERS", runners)

    alloc_log: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []
    real_zeros = torch.zeros

    def fake_zeros(shape, *, dtype=None, device=None):
        if isinstance(device, torch.device) and device.type == "cuda":
            alloc_log.append((tuple(shape), dtype, device))
            return _FakeCudaTensor(
                real_zeros(shape, dtype=dtype), device=f"cuda:{device.index or 0}"
            )
        return real_zeros(shape, dtype=dtype, device=device)

    monkeypatch.setattr(torch, "zeros", fake_zeros)

    runner_calls: list[dict[str, object]] = []

    def fused_runner(
        residual_out,
        fn,
        scale,
        bias,
        partials,
        pre_out,
        post_out,
        comb_out,
        stream=None,
        *,
        arrive_counter=None,
        live_tokens=None,
    ):
        runner_calls.append(
            {
                "tokens": int(residual_out.shape[0]),
                "arrive_counter": arrive_counter,
                "live_tokens": live_tokens,
            }
        )

    def legacy_runner(
        residual_out,
        fn,
        scale,
        bias,
        partials,
        pre_out,
        post_out,
        comb_out,
        stream=None,
    ):
        runner_calls.append(
            {
                "tokens": int(residual_out.shape[0]),
                "arrive_counter": None,
                "legacy": True,
            }
        )

    compiled_max_tokens: list[int | None] = []

    def fake_compile_ro(
        ordinal, hidden, rms_eps, hc_eps, iters, *, max_tokens=None, **kw
    ):
        compiled_max_tokens.append(max_tokens)
        return fused_runner

    monkeypatch.setattr(b12x_mhc, "compile_readonly_fn_sinkhorn", fake_compile_ro)
    monkeypatch.setattr(
        b12x_mhc, "compile_cluster_post_y_norm", lambda *a, **kw: object()
    )

    # 1. SplitLaggedMHC._finalize at M=16 compiles bucket=16 and pre-allocates counter.
    finalizers = []
    monkeypatch.setattr(
        mhc_overlap, "register_finalizer", lambda session, fn: finalizers.append(fn)
    )

    class _FakeArena(mhc_overlap.ScratchArena):
        overlap = True
        auxiliary_stream = SimpleNamespace(cuda_stream=101)

    residual_16 = _FakeCudaTensor(real_zeros((16, 4, 256), dtype=torch.bfloat16))
    weights = MHCWeights(
        fn=real_zeros((24, 4 * 256), dtype=torch.float32),
        scale=torch.ones((3,), dtype=torch.float32),
        base=real_zeros((24,), dtype=torch.float32),
        norm=torch.ones((256,), dtype=torch.bfloat16),
    )
    mhc_overlap.SplitLaggedMHC(
        (residual_16,),
        weights,
        session=object(),
        workspace=_FakeArena.__new__(_FakeArena),
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-6,
        compile_post_y=False,
    )
    finalizers[0]()
    assert compiled_max_tokens == [16]
    assert (0, 101) in counters
    assert len(alloc_log) == 1
    assert alloc_log[0][:2] == ((1,), torch.int32)
    prealloc_counter = counters[(0, 101)]

    # 2. _start_mhc_fn_sinkhorn passes pre-allocated counter during CUDA graph capture
    #    with ZERO new allocations.
    class _FakeStream:
        def __init__(self, handle=0, device=None):
            self.cuda_stream = handle
            self.device = device

        def wait_stream(self, _other):
            pass

    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda dev=None: _FakeStream(0, dev)
    )
    monkeypatch.setattr(
        torch.cuda,
        "ExternalStream",
        lambda handle, device=None: _FakeStream(handle, device),
    )
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())

    capturing_state = {"capturing": True}
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: capturing_state["capturing"]
    )

    def _call_start(tokens: int, stream_handle: int):
        res = _FakeCudaTensor(real_zeros((tokens, 4, 256), dtype=torch.bfloat16))
        trig = _FakeCudaTensor(real_zeros((tokens, 256), dtype=torch.bfloat16))
        partials = _FakeCudaTensor(real_zeros((tokens, 8, 32), dtype=torch.float32))
        pre = _FakeCudaTensor(real_zeros((tokens, 4), dtype=torch.float32))
        post = _FakeCudaTensor(real_zeros((tokens, 4), dtype=torch.float32))
        comb = _FakeCudaTensor(real_zeros((tokens, 4, 4), dtype=torch.float32))
        mhc_overlap._start_mhc_fn_sinkhorn(
            res,
            trig,
            None,
            weights.fn,
            weights.scale,
            weights.base,
            partials,
            pre,
            post,
            comb,
            1e-20,
            1e-6,
            20,
            stream_handle,
        )

    _call_start(16, 101)
    assert len(alloc_log) == 1  # zero allocations during capture
    assert runner_calls[-1]["arrive_counter"] is prealloc_counter

    # Unseen stream during capture fails open (no allocation, arrive_counter omitted).
    _call_start(16, 202)
    assert len(alloc_log) == 1
    assert runner_calls[-1]["arrive_counter"] is None
    assert (0, 202) not in counters

    # Unseen stream outside capture allocates and caches a dedicated counter.
    capturing_state["capturing"] = False
    _call_start(8, 202)
    assert len(alloc_log) == 2
    assert (0, 202) in counters
    assert counters[(0, 202)] is not prealloc_counter
    assert runner_calls[-1]["arrive_counter"] is counters[(0, 202)]

    # M > fused_limit (e.g. M=32) never passes arrive_counter.
    _call_start(32, 101)
    assert runner_calls[-1]["arrive_counter"] is None

    # Legacy runner without arrive_counter parameter is called cleanly without it.
    monkeypatch.setattr(
        b12x_mhc, "compile_readonly_fn_sinkhorn", lambda *a, **kw: legacy_runner
    )
    _call_start(8, 101)
    assert runner_calls[-1].get("legacy") is True

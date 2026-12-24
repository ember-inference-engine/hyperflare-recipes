# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gated pooling with read-only history and explicit accepted-prefix commit."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.tuning import register_finalizer

from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm


@lru_cache(maxsize=16)
def _device_supports_pdl(device_index: int) -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device_index)
    return major >= 9


def _supports_pdl(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    return _device_supports_pdl(index)


@triton.jit
def _pool_impl(
    Values,
    Scores,
    Ape,
    StateValues,
    StateScores,
    Requests,
    Positions,
    Starts,
    Begins,
    StateRows,
    Output,
    SS: tl.constexpr,
    TS: tl.constexpr,
    HEAD: tl.constexpr,
    RATIO: tl.constexpr,
    OVERLAP: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0).to(tl.int64)
    dim = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    MASK_DIM: tl.constexpr = (HEAD % BLOCK) != 0
    POW2_RATIO: tl.constexpr = (RATIO & (RATIO - 1)) == 0
    dim_mask = dim < HEAD

    position = tl.load(Positions + token).to(tl.int64)
    rem = ((position + 1) & (RATIO - 1)) if POW2_RATIO else ((position + 1) % RATIO)
    if (position < 0) | (rem != 0):
        zero = tl.zeros((BLOCK,), dtype=tl.bfloat16)
        if MASK_DIM:
            tl.store(Output + token * HEAD + dim, zero, mask=dim_mask)
        else:
            tl.store(Output + token * HEAD + dim, zero)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    request = tl.load(Requests + token).to(tl.int64)
    state = tl.load(StateRows + request).to(tl.int64)
    if state <= 0:
        zero = tl.zeros((BLOCK,), dtype=tl.bfloat16)
        if MASK_DIM:
            tl.store(Output + token * HEAD + dim, zero, mask=dim_mask)
        else:
            tl.store(Output + token * HEAD + dim, zero)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    start = tl.load(Starts + request).to(tl.int64)
    begin = tl.load(Begins + request).to(tl.int64)
    EXTENT: tl.constexpr = RATIO * (2 if OVERLAP else 1)
    WIDTH: tl.constexpr = HEAD * (2 if OVERLAP else 1)
    POW2_EXTENT: tl.constexpr = (EXTENT & (EXTENT - 1)) == 0
    first_abs = position + 1 - EXTENT

    if (first_abs >= start) & (first_abs >= 0):
        # All EXTENT positions reside in local Values/Scores: skip ring-buffer state loads
        # and peel t = 0 so the online softmax loop needs no m == -inf guard.
        local_base = (begin + first_abs - start) * TS
        if MASK_DIM:
            acc = tl.load(Values + local_base + dim, mask=dim_mask, other=0.0)
            m = tl.load(Scores + local_base + dim, mask=dim_mask, other=0.0) + tl.load(
                Ape + dim, mask=dim_mask, other=0.0
            )
        else:
            acc = tl.load(Values + local_base + dim)
            m = tl.load(Scores + local_base + dim) + tl.load(Ape + dim)
        denom = tl.full((BLOCK,), 1.0, dtype=tl.float32)
        for t in tl.range(1, EXTENT):
            chan = dim + (0 if (not OVERLAP) else (0 if t < RATIO else HEAD))
            ape_row = (t & (RATIO - 1)) if POW2_RATIO else (t % RATIO)
            src_off = local_base + t * TS + chan
            ape_off = ape_row * WIDTH + chan
            if MASK_DIM:
                v = tl.load(Values + src_off, mask=dim_mask, other=0.0)
                s = tl.load(Scores + src_off, mask=dim_mask, other=0.0) + tl.load(
                    Ape + ape_off, mask=dim_mask, other=0.0
                )
            else:
                v = tl.load(Values + src_off)
                s = tl.load(Scores + src_off) + tl.load(Ape + ape_off)
            new_m = tl.maximum(m, s)
            alpha = tl.exp(m - new_m)
            p = tl.exp(s - new_m)
            denom = denom * alpha + p
            acc = acc * alpha + v * p
            m = new_m
    else:
        state_base = state * SS
        m = tl.full((BLOCK,), -float("inf"), dtype=tl.float32)
        denom = tl.zeros((BLOCK,), dtype=tl.float32)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for t in tl.range(0, EXTENT):
            abs_pos = first_abs + t
            if abs_pos >= 0:
                chan = dim + (0 if (not OVERLAP) else (0 if t < RATIO else HEAD))
                ape_row = (abs_pos & (RATIO - 1)) if POW2_RATIO else (abs_pos % RATIO)
                ape_off = ape_row * WIDTH + chan
                if abs_pos >= start:
                    src_off = (begin + abs_pos - start) * TS + chan
                    if MASK_DIM:
                        v = tl.load(Values + src_off, mask=dim_mask, other=0.0)
                        s = tl.load(Scores + src_off, mask=dim_mask, other=0.0) + tl.load(
                            Ape + ape_off, mask=dim_mask, other=0.0
                        )
                    else:
                        v = tl.load(Values + src_off)
                        s = tl.load(Scores + src_off) + tl.load(Ape + ape_off)
                else:
                    ring_row = (abs_pos & (EXTENT - 1)) if POW2_EXTENT else (abs_pos % EXTENT)
                    hist_off = state_base + ring_row * WIDTH + chan
                    if MASK_DIM:
                        v = tl.load(StateValues + hist_off, mask=dim_mask, other=0.0)
                        s = tl.load(StateScores + hist_off, mask=dim_mask, other=0.0) + tl.load(
                            Ape + ape_off, mask=dim_mask, other=0.0
                        )
                    else:
                        v = tl.load(StateValues + hist_off)
                        s = tl.load(StateScores + hist_off) + tl.load(Ape + ape_off)
                new_m = tl.maximum(m, s)
                alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - new_m))
                p = tl.exp(s - new_m)
                denom = denom * alpha + p
                acc = acc * alpha + v * p
                m = new_m

    pooled = (acc / denom).to(tl.bfloat16)
    if MASK_DIM:
        tl.store(Output + token * HEAD + dim, pooled, mask=dim_mask)
    else:
        tl.store(Output + token * HEAD + dim, pooled)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _pool(
    Values,
    Scores,
    Ape,
    StateValues,
    StateScores,
    Requests,
    Positions,
    Starts,
    Begins,
    StateRows,
    Output,
    SS: tl.constexpr,
    TS: tl.constexpr,
    HEAD: tl.constexpr,
    RATIO: tl.constexpr,
    OVERLAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _pool_impl(
        Values,
        Scores,
        Ape,
        StateValues,
        StateScores,
        Requests,
        Positions,
        Starts,
        Begins,
        StateRows,
        Output,
        SS,
        TS,
        HEAD,
        RATIO,
        OVERLAP,
        BLOCK,
        USE_PDL=False,
    )


@triton.jit
def _pool_pdl(
    Values,
    Scores,
    Ape,
    StateValues,
    StateScores,
    Requests,
    Positions,
    Starts,
    Begins,
    StateRows,
    Output,
    SS: tl.constexpr,
    TS: tl.constexpr,
    HEAD: tl.constexpr,
    RATIO: tl.constexpr,
    OVERLAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _pool_impl(
        Values,
        Scores,
        Ape,
        StateValues,
        StateScores,
        Requests,
        Positions,
        Starts,
        Begins,
        StateRows,
        Output,
        SS,
        TS,
        HEAD,
        RATIO,
        OVERLAP,
        BLOCK,
        USE_PDL=True,
    )


@triton.jit
def _commit_impl(
    Values,
    Scores,
    StateValues,
    StateScores,
    Starts,
    Begins,
    Counts,
    StateRows,
    SS: tl.constexpr,
    TS: tl.constexpr,
    WIDTH: tl.constexpr,
    EXTENT: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    request = tl.program_id(0).to(tl.int64)
    distance = tl.program_id(1).to(tl.int64)
    count = tl.load(Counts + request).to(tl.int64)
    if distance >= count:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    state = tl.load(StateRows + request).to(tl.int64)
    if state <= 0:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    start = tl.load(Starts + request).to(tl.int64)
    begin = tl.load(Begins + request).to(tl.int64)
    absolute = start + count - 1 - distance
    POW2_EXTENT: tl.constexpr = (EXTENT & (EXTENT - 1)) == 0
    ring_row = (absolute & (EXTENT - 1)) if POW2_EXTENT else (absolute % EXTENT)
    dim = (tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    MASK_DIM: tl.constexpr = (WIDTH % BLOCK) != 0
    source = (begin + count - 1 - distance) * TS + dim
    destination = state * SS + ring_row * WIDTH + dim
    if MASK_DIM:
        valid = dim < WIDTH
        values = tl.load(Values + source, valid, other=0.0)
        scores = tl.load(Scores + source, valid, other=0.0)
        tl.store(StateValues + destination, values, valid)
        tl.store(StateScores + destination, scores, valid)
    else:
        values = tl.load(Values + source)
        scores = tl.load(Scores + source)
        tl.store(StateValues + destination, values)
        tl.store(StateScores + destination, scores)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _commit(
    Values,
    Scores,
    StateValues,
    StateScores,
    Starts,
    Begins,
    Counts,
    StateRows,
    SS: tl.constexpr,
    TS: tl.constexpr,
    WIDTH: tl.constexpr,
    EXTENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _commit_impl(
        Values,
        Scores,
        StateValues,
        StateScores,
        Starts,
        Begins,
        Counts,
        StateRows,
        SS,
        TS,
        WIDTH,
        EXTENT,
        BLOCK,
        USE_PDL=False,
    )


@triton.jit
def _commit_pdl(
    Values,
    Scores,
    StateValues,
    StateScores,
    Starts,
    Begins,
    Counts,
    StateRows,
    SS: tl.constexpr,
    TS: tl.constexpr,
    WIDTH: tl.constexpr,
    EXTENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _commit_impl(
        Values,
        Scores,
        StateValues,
        StateScores,
        Starts,
        Begins,
        Counts,
        StateRows,
        SS,
        TS,
        WIDTH,
        EXTENT,
        BLOCK,
        USE_PDL=True,
    )


def pool_gated(values, scores, ape, state_values, state_scores, metadata, output, *, ratio):
    """Emit each complete group without changing committed compressor history."""
    if values.shape[0] == 0:
        return
    head = output.shape[1]
    target_block = 128 if (head >= 512 and ratio >= 128) else 64
    block = min(target_block, max(32, triton.next_power_of_2(head)))
    use_pdl = _supports_pdl(values.device)
    kernel = _pool_pdl if use_pdl else _pool
    launch_kwargs = {"num_warps": 1, "enable_fp_fusion": False}
    if use_pdl:
        launch_kwargs["launch_pdl"] = True
    torch.library.wrap_triton(kernel)[(values.shape[0], triton.cdiv(head, block))](
        values,
        scores,
        ape,
        state_values,
        state_scores,
        metadata.requests,
        metadata.positions,
        metadata.starts,
        metadata.query_start_loc,
        metadata.state_rows,
        output,
        state_values.stride(0),
        values.stride(0),
        head,
        ratio,
        ratio == 4,
        block,
        **launch_kwargs,
    )


def commit_gated(values, scores, state_values, state_scores, metadata, counts):
    """Update ring slots touched by the accepted prefix, preserving inactive rows."""
    depth = min(state_values.shape[1], values.shape[0])
    if counts.numel() == 0 or depth == 0:
        return
    use_pdl = _supports_pdl(values.device)
    kernel = _commit_pdl if use_pdl else _commit
    launch_kwargs = {"num_warps": 4}
    if use_pdl:
        launch_kwargs["launch_pdl"] = True
    torch.library.wrap_triton(kernel)[
        (counts.numel(), depth, triton.cdiv(values.shape[1], 256))
    ](
        values,
        scores,
        state_values,
        state_scores,
        metadata.starts,
        metadata.query_start_loc,
        counts,
        metadata.state_rows,
        state_values.stride(0),
        values.stride(0),
        values.shape[1],
        state_values.shape[1],
        256,
        **launch_kwargs,
    )


class PreparedGatedCompressor:
    """Gate and pool C4/C128 compression windows with explicit runtime intermediates."""

    def __init__(self, spec, weights, source, metadata, pool, slots, *, session, name, deferred=False,
                 buffers=None, emitted=None, emitted_slots=None, projected=None, examples=None, example_role=None):
        if spec.ratio not in (4, 128) or spec.head_dim not in (128, 512):
            raise ValueError("gated compression requires C4/C128 and a 128/512-dimensional head")
        self.spec, self.metadata, self.deferred = spec, metadata, deferred
        self.state_values = pool.reserved_region(f"{spec.prefix}.values")
        self.state_scores = pool.reserved_region(f"{spec.prefix}.scores")
        self.ape = weights["ape"]
        tokens, device = source.shape[0], source.device

        if examples is not None and (not isinstance(example_role, str) or not example_role):
            raise ValueError("shared compressor declarations require an explicit operand role")

        def zeros(role, shape, dtype):
            if examples is not None:
                return declaration_tensor(examples, example_role + "." + role, shape, dtype, device)
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)

        # A caller projecting several compressors' values and gates in one GEMM passes their outputs.
        self.projected = projected is not None
        if self.projected:
            self.values, self.scores = projected
            if any(t.shape != (tokens, spec.state_shape[1]) or t.dtype != torch.float32
                   or t.device != source.device or t.stride(1) != 1 for t in projected):
                raise ValueError("projected compressor values and scores require FP32 rows on the input device")
            if self.values.stride() != self.scores.stride():
                raise ValueError("projected compressor values and scores require matching strides")
        else:
            self.values = zeros("values", (tokens, spec.state_shape[1]), torch.float32)
            self.scores = zeros("scores", (tokens, spec.state_shape[1]), torch.float32)
        self.pooled = zeros("pooled", (tokens, spec.head_dim), torch.bfloat16)
        self.output = zeros("output", (tokens, spec.head_dim), torch.bfloat16)
        # A caller computing emission flags and slots once for several compressors passes them in.
        self.shared_slots = emitted is not None
        if self.shared_slots:
            if emitted_slots is None or emitted.shape != (tokens,) or emitted_slots.shape != slots.shape:
                raise ValueError("shared emission flags and slots must cover every source row")
            self.emitted, self.slots = emitted, emitted_slots
        else:
            self.emitted = zeros("emitted", (tokens,), torch.bool)
            self.slots = (zeros("slots", slots.shape, slots.dtype).fill_(-1) if examples is not None
                          else torch.full_like(slots, -1) if buffers is None
                          else buffers.full(slots.shape, -1, slots.dtype))
        self.destinations = slots
        self.project_values = self.project_scores = None
        if not self.projected:
            self.project_values = UnquantizedProjection(
                source, weights["values"], self.values, session=session, name=name + ".values"
            )
            self.project_scores = UnquantizedProjection(
                source, weights["gates"], self.scores, session=session, name=name + ".gates"
            )
        self.normalize = PreparedRMSNorm(
            self.pooled,
            weights["norm"],
            self.output,
            eps=pool.config.text["rms_norm_eps"],
            session=session,
            name=name + ".norm",
        )

    def functional(self, *, session):
        self.output_shape = tuple(self.output.shape)
        if not self.projected:
            self.project_values.functional(session=session)
            self.project_scores.functional(session=session)
        self.normalize = self.normalize.functional()
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.metadata = self.values = self.scores = self.pooled = self.output = None
        self.emitted = self.slots = self.destinations = None

    def __call__(self, source, metadata=None, slots=None, *, projected=None, emitted=None, emitted_slots=None):
        if self.metadata is None:
            values, scores = (projected if self.projected else
                              (self.project_values(source), self.project_scores(source)))
            pooled = torch.empty(self.output_shape, dtype=torch.bfloat16, device=source.device)
            pool_gated(values, scores, self.ape, self.state_values, self.state_scores,
                       metadata, pooled, ratio=self.spec.ratio)
            output = self.normalize(pooled)
            if emitted is None:
                positions = metadata.positions
                emitted = (positions >= 0) & ((positions + 1) % self.spec.ratio == 0)
                emitted_slots = torch.where(emitted, slots, -1)
            if not self.deferred:
                self.commit(metadata.lengths, (values, scores), metadata)
            return output, values, scores, emitted, emitted_slots
        if not self.projected:
            self.project_values(source)
            self.project_scores(source)
        pool_gated(
            self.values,
            self.scores,
            self.ape,
            self.state_values,
            self.state_scores,
            self.metadata,
            self.pooled,
            ratio=self.spec.ratio,
        )
        self.normalize(self.pooled)
        if not self.shared_slots:
            positions = self.metadata.positions
            self.emitted.copy_((positions >= 0) & ((positions + 1) % self.spec.ratio == 0))
            self.slots.copy_(torch.where(self.emitted, self.destinations, -1))
        if not self.deferred:
            self.commit(self.metadata.lengths)
        return self.output

    def commit(self, counts, records=None, metadata=None):
        values, scores = (self.values, self.scores) if records is None else records
        commit_gated(values, scores, self.state_values, self.state_scores,
                     self.metadata if metadata is None else metadata, counts)

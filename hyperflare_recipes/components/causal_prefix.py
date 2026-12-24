# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocate a fixed token budget among causal speculative prefixes.

Each submitted row starts with its pending token. Further tokens are admitted
one at a time by descending cumulative survival, then shorter prefix, then
original request slot. Confidence is FP32; sequential products and ordering use
FP64, including the distinction between positive and negative zero.
"""

import torch
import triton
import triton.language as tl


MAX_CAUSAL_PREFIX_CAPACITY = 512


@triton.jit
def _allocate(Confidence, Slots, Submitted, SourceValid, Limits, Lengths, Valid,
              ROW_STRIDE: tl.constexpr, COLUMN_STRIDE: tl.constexpr,
              B: tl.constexpr, D: tl.constexpr, P: tl.constexpr,
              CAPACITY: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.arange(0, BLOCK)
    inside = row < B
    submitted = tl.load(Submitted + row, inside, other=False) != 0
    source_valid = tl.load(SourceValid + row, inside, other=False) != 0
    slot = tl.load(Slots + row, inside, other=-1)
    limit = tl.load(Limits + row, inside, other=0)
    if BLOCK <= 64:
        duplicates = tl.sum((submitted[:, None] & submitted[None, :]
                             & (slot[:, None] == slot[None, :])).to(tl.int32), 1)
    else:
        TILE: tl.constexpr = 32 if BLOCK <= 128 else (16 if BLOCK <= 256 else (8 if BLOCK <= 512 else 4))
        TILES: tl.constexpr = BLOCK // TILE
        tile_col = tl.arange(0, TILE)
        duplicates = tl.zeros((BLOCK,), dtype=tl.int32)
        for t in tl.static_range(TILES):
            j = t * TILE + tile_col
            j_in = j < B
            sub_j = tl.load(Submitted + j, j_in, other=False) != 0
            slot_j = tl.load(Slots + j, j_in, other=-1)
            duplicates += tl.sum((submitted[:, None] & sub_j[None, :]
                                  & (slot[:, None] == slot_j[None, :])).to(tl.int32), 1)
    bad = submitted & (~source_valid | (slot < 0) | (slot >= CAPACITY)
                       | (limit < 1) | (limit > D + 1) | (duplicates != 1))
    if D <= 8:
        D_PAD: tl.constexpr = 2 if D <= 2 else (4 if D <= 4 else 8)
        col = tl.arange(0, D_PAD)
        running = tl.full((BLOCK,), 1.0, tl.float64)
        surv_ord = tl.zeros((BLOCK, D_PAD), dtype=tl.int64)
        neg_zero = tl.zeros((BLOCK,), dtype=tl.int32)
        for position in tl.static_range(D):
            value = tl.load(Confidence + row * ROW_STRIDE + position * COLUMN_STRIDE,
                            submitted & inside, other=0.0)
            bad |= submitted & (~(value >= 0.0) | ~(value <= 1.0))
            val_bits = value.to(tl.int32, bitcast=True)
            neg_zero |= (submitted & (val_bits < 0)).to(tl.int32)
            running = running * value.to(tl.float64)
            bits = running.to(tl.int64, bitcast=True)
            ord_k = tl.where(bits < 0, bits ^ 0x7fffffffffffffff, bits)
            surv_ord = tl.where(col[None, :] == position, ord_k[:, None], surv_ord)
        count = tl.sum(submitted.to(tl.int32), 0)
        good = (tl.sum(bad.to(tl.int32), 0) == 0) & (count <= P)
        length = submitted.to(tl.int32)
        if good:
            if tl.sum(neg_zero, 0) == 0:
                # Without -0.0, every valid row's sequential FP64 survival is
                # monotonically non-increasing along depth, so immediate-frontier
                # greedy admission is bit-identical to taking the top extra_budget
                # eligible cells by (surv_ord DESC, depth ASC, slot ASC).
                elig = submitted[:, None] & (col[None, :] < (limit[:, None] - 1))
                extra_budget = tl.maximum(P - count, 0)
                total_elig = tl.sum(tl.sum(elig.to(tl.int32), 1), 0)
                if extra_budget >= total_elig:
                    length = tl.where(submitted, limit, 0)
                else:
                    if extra_budget > 0:
                        max_ord = tl.full((), 0x3ff0000000000000, tl.int64)
                        zero_ord = tl.full((), 0, tl.int64)
                        lo = tl.min(tl.min(tl.where(elig, surv_ord, max_ord), 1), 0)
                        hi = tl.max(tl.max(tl.where(elig, surv_ord, zero_ord), 1), 0)
                        while lo < hi:
                            mid = lo + ((hi - lo + 1) >> 1)
                            ge = elig & (surv_ord >= mid)
                            cnt = tl.sum(tl.sum(ge.to(tl.int32), 1), 0)
                            if cnt == extra_budget:
                                # surv_ord > (mid - 1) selects exact ge; rem == 0 skips tie-breaking.
                                lo = mid - 1
                                hi = mid - 1
                            elif cnt > extra_budget:
                                lo = tl.min(tl.min(tl.where(ge, surv_ord, hi), 1), 0)
                            else:
                                hi = tl.max(tl.max(tl.where(elig & ~ge, surv_ord, lo), 1), 0)
                        gt_mask = elig & (surv_ord > lo)
                        admitted = tl.sum(gt_mask.to(tl.int32), 1)
                        rem = extra_budget - tl.sum(admitted, 0)
                        if rem > 0:
                            eq_mask = elig & (surv_ord == lo)
                            max_slot = tl.full((), CAPACITY - 1, tl.int64)
                            zero_slot = tl.full((), 0, tl.int64)
                            for k in tl.static_range(D):
                                if rem > 0:
                                    eq_k = tl.sum(tl.where(col[None, :] == k, eq_mask.to(tl.int32), 0), 1) != 0
                                    cnt_k = tl.sum(eq_k.to(tl.int32), 0)
                                    if cnt_k <= rem:
                                        admitted += eq_k.to(tl.int32)
                                        rem = rem - cnt_k
                                    else:
                                        s_lo = tl.min(tl.where(eq_k, slot, max_slot), 0)
                                        s_hi = tl.max(tl.where(eq_k, slot, zero_slot), 0)
                                        while s_lo < s_hi:
                                            s_mid = s_lo + ((s_hi - s_lo) >> 1)
                                            le = eq_k & (slot <= s_mid)
                                            c = tl.sum(le.to(tl.int32), 0)
                                            if c == rem:
                                                s_lo = s_mid
                                                s_hi = s_mid
                                            elif c > rem:
                                                s_hi = tl.max(tl.where(le, slot, s_lo), 0)
                                            else:
                                                s_lo = tl.min(tl.where(eq_k & ~le, slot, s_hi), 0)
                                        admitted += (eq_k & (slot <= s_lo)).to(tl.int32)
                                        rem = tl.full((), 0, tl.int32)
                        length = length + admitted
            else:
                survival = tl.full((BLOCK,), 1.0, tl.float64)
                # Negative zero breaks row monotonicity ((-0.0) * (-0.0) == +0.0 > -0.0);
                # fall back to the exact causal frontier loop.
                for _ in range(tl.minimum(tl.maximum(P - count, 0), B * D)):
                    eligible = submitted & (length < limit)
                    confidence = tl.load(Confidence + row * ROW_STRIDE + (length - 1) * COLUMN_STRIDE,
                                         eligible, other=0.0).to(tl.float64)
                    probability = survival * confidence
                    bits = probability.to(tl.int64, bitcast=True)
                    ordered = tl.where(bits < 0, bits ^ 0x7fffffffffffffff, bits)
                    maximum = tl.max(tl.where(eligible, ordered, -9223372036854775808), 0)
                    tied = eligible & (ordered == maximum)
                    shortest = tl.min(tl.where(tied, length, 2147483647), 0)
                    tied &= length == shortest
                    first_slot = tl.min(tl.where(tied, slot, 9223372036854775807), 0)
                    winner = tied & (slot == first_slot)
                    survival = tl.where(winner, probability, survival)
                    length += winner.to(tl.int32)
    else:
        for position in tl.static_range(D):
            value = tl.load(Confidence + row * ROW_STRIDE + position * COLUMN_STRIDE,
                            submitted & inside, other=0.0)
            bad |= submitted & (~(value >= 0.0) | ~(value <= 1.0))
        count = tl.sum(submitted.to(tl.int32), 0)
        good = (tl.sum(bad.to(tl.int32), 0) == 0) & (count <= P)
        length = submitted.to(tl.int32)
        if good:
            survival = tl.full((BLOCK,), 1.0, tl.float64)
            # Only the winner's immediate frontier advances. A global sort of all
            # cumulative products would not preserve the required causal tie order.
            for _ in range(tl.minimum(tl.maximum(P - count, 0), B * D)):
                eligible = submitted & (length < limit)
                confidence = tl.load(Confidence + row * ROW_STRIDE + (length - 1) * COLUMN_STRIDE,
                                     eligible, other=0.0).to(tl.float64)
                probability = survival * confidence
                bits = probability.to(tl.int64, bitcast=True)
                ordered = tl.where(bits < 0, bits ^ 0x7fffffffffffffff, bits)
                maximum = tl.max(tl.where(eligible, ordered, -9223372036854775808), 0)
                tied = eligible & (ordered == maximum)
                shortest = tl.min(tl.where(tied, length, 2147483647), 0)
                tied &= length == shortest
                first_slot = tl.min(tl.where(tied, slot, 9223372036854775807), 0)
                winner = tied & (slot == first_slot)
                survival = tl.where(winner, probability, survival)
                length += winner.to(tl.int32)
    tl.store(Lengths + row, tl.where(good, length, 0), inside)
    tl.store(Valid + row, submitted & good, inside)


class PreparedCausalPrefixAllocation:
    """Graph-safe prefix allocation over explicit caller-owned tensors.

    ``submitted`` is the expected cohort, independent of proposal validation.
    Every submitted row must have ``source_valid`` set, a unique slot in
    ``[0, request_capacity)`` (with ``request_capacity <= MAX_CAUSAL_PREFIX_CAPACITY``,
    currently ``512``), a limit in ``[1, D + 1]``, and finite confidence
    in ``[0, 1]`` at all D positions. Padding is ignored. Any invalid submitted
    row, or more pending tokens than ``token_capacity``, clears both outputs
    for the entire cohort. Successful lengths include the pending token.

    The outputs must have disjoint live storage from the inputs and each other. The component mutates
    only the two outputs and allocates no GPU scratch. TP callers must supply
    identical confidence and cohort inputs on every participating rank.
    """

    def __init__(self, confidence, slots, submitted, source_valid, prefix_limits,
                 output_lengths, valid_output, *, token_capacity, request_capacity):
        if confidence.device.type != "cuda":
            raise ValueError("prefix allocation requires CUDA tensors")
        if confidence.ndim != 2 or confidence.dtype != torch.float32:
            raise ValueError("prefix confidence requires a two-dimensional FP32 tensor")
        batch, depth = confidence.shape
        if (type(request_capacity) is not int
                or not 1 <= batch <= request_capacity <= MAX_CAUSAL_PREFIX_CAPACITY
                or not 1 <= depth < (1 << 31) - 1):
            raise ValueError(
                f"prefix allocation requires 1 <= batch <= request_capacity <= {MAX_CAUSAL_PREFIX_CAPACITY} "
                "and positive depth within Int32 token lengths"
            )
        if type(token_capacity) is not int or not 0 <= token_capacity <= 2147483647:
            raise ValueError("prefix token capacity must be a nonnegative Int32 value")
        if confidence.stride(0) <= 0 or confidence.stride(1) <= 0:
            raise ValueError("prefix confidence requires positive strides")
        for tensor, dtype in ((slots, torch.int64), (submitted, torch.bool),
                              (source_valid, torch.bool), (prefix_limits, torch.int32),
                              (output_lengths, torch.int32), (valid_output, torch.bool)):
            if (tensor.shape != (batch,) or tensor.dtype != dtype
                    or tensor.device != confidence.device or not tensor.is_contiguous()):
                raise ValueError("prefix allocation vectors require matching contiguous shapes, dtypes, and devices")
        self.args = (confidence, slots, submitted, source_valid, prefix_limits, output_lengths, valid_output,
                     confidence.stride(0), confidence.stride(1), batch, depth, token_capacity,
                     request_capacity, triton.next_power_of_2(batch))

    def functional(self):
        self.geometry = self.args[7:]
        self.args = None
        return self

    def __call__(self, confidence, slots, submitted, source_valid, prefix_limits, output_lengths):
        valid = torch.empty_like(submitted)
        torch.library.wrap_triton(_allocate)[(1,)](confidence, slots, submitted, source_valid,
            prefix_limits, output_lengths, valid, *self.geometry, num_warps=4, enable_fp_fusion=False)
        return valid

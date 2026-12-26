# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Causal confidence heads and prefix budget selection."""

import math
import heapq

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - pure-stdlib CPU test cells
    triton = None
    tl = None

from .linear import UnquantizedProjection


if triton is not None and tl is not None:

    @triton.jit(do_not_specialize=("CandidateStride", "DraftStride", "ActiveStride"))
    def _pack_confidence_predecessors_kernel(
        Candidates,
        Drafts,
        Active,
        Out,
        CandidateStride,
        DraftStride,
        ActiveStride,
        DEPTH: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        batch = tl.program_id(0).to(tl.int64)
        offsets = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offsets < DEPTH
        first = tl.load(Candidates + batch * CandidateStride)
        live = tl.load(Active + batch * ActiveStride) != 0
        zero = first - first
        token = tl.where(live, first, zero)
        prior = tl.load(
            Drafts + batch * DraftStride + tl.maximum(offsets - 1, 0),
            mask=mask & (offsets > 0),
            other=zero,
        )
        packed = tl.where(offsets == 0, token, prior)
        tl.store(Out + batch * DEPTH + offsets, packed, mask=mask)

    @triton.jit(do_not_specialize=(
        "HiddenStrideBatch",
        "HiddenStridePosition",
        "EmbeddedStrideBatch",
        "EmbeddedStridePosition",
    ))
    def _pack_confidence_features_kernel(
        Hidden,
        Embedded,
        Out,
        HiddenStrideBatch,
        HiddenStridePosition,
        EmbeddedStrideBatch,
        EmbeddedStridePosition,
        DEPTH: tl.constexpr,
        HIDDEN: tl.constexpr,
        EMBEDDED: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        block = tl.program_id(1).to(tl.int64)
        batch = row // DEPTH
        position = row - batch * DEPTH
        offsets = block * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        hidden_mask = offsets < HIDDEN
        hidden = tl.load(
            Hidden + batch * HiddenStrideBatch + position * HiddenStridePosition + offsets,
            mask=hidden_mask,
            other=0.0,
        )
        row_base = Out + row * (HIDDEN + EMBEDDED)
        tl.store(row_base + offsets, hidden, mask=hidden_mask)
        embedded_mask = offsets < EMBEDDED
        embedded = tl.load(
            Embedded + batch * EmbeddedStrideBatch + position * EmbeddedStridePosition + offsets,
            mask=embedded_mask,
            other=0.0,
        )
        tl.store(row_base + HIDDEN + offsets, embedded, mask=embedded_mask)


def causal_prefix(confidences, threshold):
    """Admit position i using only confidence through i and stop at the first failure.

    Confidence i must depend only on history and proposals preceding i. Looking
    ahead to a later confidence when deciding whether to admit i biases sampling.
    """
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("confidence threshold must be finite and in (0, 1]")
    product, count = 1., 0
    for confidence in confidences:
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be finite and in [0, 1]")
        product *= confidence
        if product < threshold:
            break
        count += 1
    return count


def lagged_budget(confidences, costs):
    """Choose a width from a completed previous round's confidence snapshot.

    Costs cover widths one through len(confidences)+1 and include the entire
    proposal, verification and feedback step. Current sampled drafts must not
    influence this decision.
    """
    if len(costs) != len(confidences) + 1 or any(not math.isfinite(c) or c <= 0 for c in costs):
        raise ValueError("positive complete-step costs must cover every verification width")
    expected, survival = 1., 1.
    utilities = [expected / costs[0]]
    for confidence, cost in zip(confidences, costs[1:], strict=True):
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be finite and in [0, 1]")
        survival *= confidence
        expected += survival
        utilities.append(expected / cost)
    return max(range(len(utilities)), key=utilities.__getitem__) + 1


def allocate_draft_budget(confidences, budget):
    """Allocate a fixed draft count across causal request prefixes.

    The caller chooses the budget independently of these sampled proposals.
    A request's next confidence enters the frontier only after its preceding
    position has been admitted. Ties prefer the earlier position, then request.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("draft budget must be a nonnegative integer")
    rows = [tuple(row) for row in confidences]
    if any(not math.isfinite(p) or not 0 <= p <= 1 for row in rows for p in row):
        raise ValueError("confidence must be finite and in [0, 1]")
    frontier = [(-row[0], 0, slot) for slot, row in enumerate(rows) if row]
    heapq.heapify(frontier)
    counts = [0] * len(rows)
    for _ in range(min(budget, sum(map(len, rows)))):
        probability, position, slot = heapq.heappop(frontier)
        counts[slot] += 1
        if position + 1 < len(rows[slot]):
            heapq.heappush(frontier, (probability * rows[slot][position + 1], position + 1, slot))
    return tuple(counts)


class PreparedDraftConfidence:
    """Compute FP32 confidence from proposal hidden and predecessor Markov features."""

    def __init__(self, source, weight, output, *, name, bias=None):
        from .embedding import PreparedEmbedding

        owner, batch, width = source.owner, source.batch, source.width
        hidden_width = source.draft.head_hidden_shape[-1]
        embedding = (
            owner.weights.draft.markov_embedding
            if source.markov is None
            else source.markov.embed.weight
        )
        if weight.shape != (1, hidden_width + embedding.shape[1]):
            raise ValueError("confidence weight must cover hidden and preceding-token Markov features")
        tokens = torch.empty((batch * (width - 1),), dtype=torch.int64, device=embedding.device)
        markov = torch.empty((tokens.numel(), embedding.shape[1]), dtype=embedding.dtype, device=embedding.device)
        features = torch.empty((tokens.numel(), weight.shape[1]), dtype=weight.dtype, device=embedding.device)
        logits = torch.empty((tokens.numel(), 1), dtype=torch.float32, device=embedding.device)
        self.hidden_width = hidden_width
        self.embedding_width = embedding.shape[1]
        self.feature_width = weight.shape[1]
        self.embedding = PreparedEmbedding(embedding, tokens, markov, session=owner.session,
            name=name + ".canonical_predecessors").functional(session=owner.session, dynamic_inputs=True)
        self.projection = UnquantizedProjection(features, weight, logits,
            session=owner.session, name=name, bias=bias).functional(session=owner.session)
        head_hidden_pre_sliced = bool(getattr(source.draft, "head_hidden_pre_sliced", False))
        if head_hidden_pre_sliced:
            expected_slice = (owner.logit_offset, owner.logit_offset + width - 1)
            actual_slice = getattr(source.draft, "logit_slice", None)
            if actual_slice != expected_slice:
                raise ValueError(
                    f"pre-sliced draft head_hidden slice {actual_slice} does not match expected {expected_slice}"
                )
            offset = 0
        else:
            offset = owner.logit_offset
        self.batch, self.depth, self.offset = batch, width - 1, offset
        self.feature_dtype = weight.dtype

    def _fused_predecessors(self, proposal):
        candidates, drafts, active = proposal.candidates, proposal.drafts, proposal.active
        if (
            triton is None
            or tl is None
            or self.batch <= 0
            or self.depth <= 0
            or not candidates.is_cuda
            or candidates.dtype != torch.int64
            or candidates.ndim != 2
            or candidates.shape[0] != self.batch
            or candidates.shape[1] < 1
            or candidates.stride(0) < 1
            or drafts.dtype != torch.int64
            or drafts.shape != (self.batch, self.depth)
            or drafts.stride(0) < 1
            or drafts.stride(1) != 1
            or active.dtype != torch.bool
            or active.shape != (self.batch,)
            or not active.is_contiguous()
            or active.device != candidates.device
            or drafts.device != candidates.device
        ):
            return None
        preceding = torch.empty((self.batch, self.depth), dtype=torch.int64, device=candidates.device)
        torch.library.wrap_triton(_pack_confidence_predecessors_kernel)[(self.batch,)](
            candidates,
            drafts,
            active,
            preceding,
            candidates.stride(0),
            drafts.stride(0),
            active.stride(0),
            DEPTH=self.depth,
            BLOCK_D=max(16, triton.next_power_of_2(self.depth)),
        )
        return preceding

    def _fused_features(self, hidden, embedded):
        if (
            triton is None
            or tl is None
            or self.batch <= 0
            or self.depth <= 0
            or not hidden.is_cuda
            or self.feature_width != self.hidden_width + self.embedding_width
            or hidden.dtype != embedded.dtype
            or hidden.dtype != self.feature_dtype
            or hidden.shape != (self.batch, self.depth, self.hidden_width)
            or embedded.shape != (self.batch, self.depth, self.embedding_width)
            or hidden.stride(-1) != 1
            or embedded.stride(-1) != 1
            or hidden.device != embedded.device
        ):
            return None
        features = torch.empty(
            (self.batch, self.depth, self.feature_width),
            dtype=self.feature_dtype,
            device=hidden.device,
        )
        torch.library.wrap_triton(_pack_confidence_features_kernel)[
            (self.batch * self.depth, triton.cdiv(max(self.hidden_width, self.embedding_width), 512))
        ](
            hidden,
            embedded,
            features,
            hidden.stride(0),
            hidden.stride(1),
            embedded.stride(0),
            embedded.stride(1),
            DEPTH=self.depth,
            HIDDEN=self.hidden_width,
            EMBEDDED=self.embedding_width,
            BLOCK_K=512,
        )
        return features

    def __call__(self, proposal):
        hidden = proposal.features["head_hidden"][:, self.offset:self.offset + self.depth]
        preceding = self._fused_predecessors(proposal)
        if preceding is None:
            preceding = torch.cat((torch.where(proposal.active[:, None], proposal.candidates[:, :1], 0),
                                   proposal.drafts[:, :self.depth - 1]), dim=1)
        embedded = self.embedding(token_ids=preceding.reshape(-1)).view(self.batch, self.depth, -1)
        features = self._fused_features(hidden, embedded)
        if features is None:
            features = torch.cat((hidden, embedded), dim=-1).to(self.feature_dtype)
        return self.projection(features.view(self.batch * self.depth, -1)).view(self.batch, self.depth).sigmoid()

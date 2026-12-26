# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact lossless multi-branch tree verification for Narrow low-C speculation.

Supports mixed probabilistic (DSpark) and deterministic point-mass (DSpark
runner-up forks and host-staged Prompt+Self Suffix Automaton branches) sibling
proposals with zero extra `DraftProbs` storage for point-mass nodes.

Mathematical invariant (sequential residual conditioning):
At any visited tree node `cur`, at most one child (slot 0) is a probabilistic
proposal `Q` and all remaining sibling children are point-mass proposals
`e_{t_1}, e_{t_2}, ...`.
1. Testing probabilistic child 0 against `P_cur` accepts with probability
   `min(1, P_cur(d) / Q(d))`; on rejection the unnormalized residual is
   `u_1(v) = max(P_cur(v) - Q(v), 0)` with total mass `Z_1 = sum_v u_1(v)`.
2. Testing each subsequent point-mass sibling `t_k` against `u_k / Z_k` accepts
   with probability `u_k(t_k) / Z_k` (zero if `t_k` was already rejected at
   `cur`); on rejection `u_{k+1}(t_k) = 0` and `Z_{k+1} = Z_k - u_k(t_k)` in
   O(1) scalar arithmetic without another vocabulary scan.
3. If all children reject (or `cur` is a leaf), one final correction/bonus
   token is sampled from `u_final / Z_final`.
The resulting emitted token sequence matches exact autoregressive sampling from
the target distribution `P` at every temperature (greedy and stochastic).
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .speculation import _curand_philox_uniform_at

MAX_TREE_NODES = 32
MAX_TREE_CHILDREN = 4
_TREE_VERIFY_BLOCK = 1024


@dataclass(frozen=True)
class TreeSpeculationTopology:
    """Validated static topological tree for Narrow multi-branch verification."""

    parents: tuple[int, ...]
    is_probabilistic: tuple[bool, ...]
    depths: tuple[int, ...]
    ancestor_masks: tuple[int, ...]
    prob_slots: tuple[int, ...]
    children: tuple[tuple[int, ...], ...]
    num_probabilistic_nodes: int
    max_depth: int

    @classmethod
    def from_parents(
        cls,
        parents: tuple[int, ...] | list[int],
        is_probabilistic: tuple[bool, ...] | list[bool],
    ) -> "TreeSpeculationTopology":
        p_tup = tuple(parents)
        prob_tup = tuple(is_probabilistic)
        if any(type(parent) is not int for parent in p_tup):
            raise TypeError("tree parents must be exact integers")
        if any(type(flag) is not bool for flag in prob_tup):
            raise TypeError("tree is_probabilistic entries must be exact booleans")
        n = len(p_tup)
        if not 1 <= n <= MAX_TREE_NODES:
            raise ValueError(f"tree width must be in [1, {MAX_TREE_NODES}], got {n}")
        if len(prob_tup) != n:
            raise ValueError("is_probabilistic length must match parents length")
        if p_tup[0] != -1 or prob_tup[0]:
            raise ValueError("root node 0 must have parent -1 and is_probabilistic=False")

        depths = [0] * n
        masks = [0] * n
        masks[0] = 1
        children_lists: list[list[int]] = [[] for _ in range(n)]
        prob_slots = [-1] * n
        next_prob_slot = 0

        for idx in range(1, n):
            parent = p_tup[idx]
            if not 0 <= parent < idx:
                raise ValueError(
                    f"tree must be topologically ordered: node {idx} has invalid parent {parent}"
                )
            depths[idx] = depths[parent] + 1
            masks[idx] = masks[parent] | (1 << idx)
            if len(children_lists[parent]) >= MAX_TREE_CHILDREN:
                raise ValueError(
                    f"node {parent} exceeds MAX_TREE_CHILDREN={MAX_TREE_CHILDREN}"
                )
            if prob_tup[idx]:
                if children_lists[parent]:
                    raise ValueError(
                        f"probabilistic child {idx} must be the first child of parent {parent}"
                    )
                prob_slots[idx] = next_prob_slot
                next_prob_slot += 1
            children_lists[parent].append(idx)

        return cls(
            parents=p_tup,
            is_probabilistic=prob_tup,
            depths=tuple(depths),
            ancestor_masks=tuple(masks),
            prob_slots=tuple(prob_slots),
            children=tuple(tuple(c) for c in children_lists),
            num_probabilistic_nodes=next_prob_slot,
            max_depth=max(depths),
        )

    @property
    def width(self) -> int:
        return len(self.parents)

    @classmethod
    def wide_root_straggler_tree(
        cls,
        *,
        dspark_depth: int = 4,
        root_sa: int = 4,
        max_width: int = 16,
    ) -> "TreeSpeculationTopology":
        """Canonical Narrow straggler tree (`W <= 16`): primary DSpark chain +
        top-2/3 deterministic runner-up forks + parallel Prompt+Self SA root branch.
        """
        parents: list[int] = [-1]
        is_prob: list[bool] = [False]

        def add(parent: int, prob: bool) -> int | None:
            if len(parents) >= max_width:
                return None
            idx = len(parents)
            parents.append(parent)
            is_prob.append(prob)
            return idx

        chain = [0]
        for _ in range(dspark_depth):
            idx = add(chain[-1], True)
            if idx is None:
                break
            chain.append(idx)

        r2 = add(0, False)
        if r2 is not None:
            r2_c1 = add(r2, False)
            if r2_c1 is not None:
                add(r2_c1, False)

        r3 = add(0, False)
        if r3 is not None:
            add(r3, False)

        if len(chain) > 1:
            p1_r2 = add(chain[1], False)
            if p1_r2 is not None:
                add(p1_r2, False)

        sa_parent = 0
        for _ in range(root_sa):
            idx = add(sa_parent, False)
            if idx is None:
                break
            sa_parent = idx

        return cls.from_parents(parents, is_prob)

    @classmethod
    def deep_hybrid_chain(
        cls,
        *,
        dspark_depth: int = 5,
        sa_tail: int = 7,
        include_runner_up: bool = True,
        root_sa: int = 2,
        max_width: int = 16,
    ) -> "TreeSpeculationTopology":
        """High-confidence Narrow tree (`W <= 16`): DSpark[1..D] + SA tail +
        optional depth-1 runner-up fork and short root SA branch.
        """
        parents: list[int] = [-1]
        is_prob: list[bool] = [False]

        def add(parent: int, prob: bool) -> int | None:
            if len(parents) >= max_width:
                return None
            idx = len(parents)
            parents.append(parent)
            is_prob.append(prob)
            return idx

        cur = 0
        for _ in range(dspark_depth):
            idx = add(cur, True)
            if idx is None:
                break
            cur = idx
        for _ in range(sa_tail):
            idx = add(cur, False)
            if idx is None:
                break
            cur = idx
        if include_runner_up:
            add(0, False)
        sa_parent = 0
        for _ in range(root_sa):
            idx = add(sa_parent, False)
            if idx is None:
                break
            sa_parent = idx
        return cls.from_parents(parents, is_prob)

    def to_device_tables(self, device: torch.device | str) -> dict[str, torch.Tensor]:
        """Build contiguous int32 lookup tables for Triton tree verification."""
        w = self.width
        child_nodes = torch.full((w, MAX_TREE_CHILDREN), -1, dtype=torch.int32, device=device)
        child_prob_slots = torch.full((w, MAX_TREE_CHILDREN), -1, dtype=torch.int32, device=device)
        prob_parents = torch.zeros((max(self.num_probabilistic_nodes, 1),), dtype=torch.int32, device=device)
        for u in range(w):
            for ci, c in enumerate(self.children[u]):
                child_nodes[u, ci] = c
                child_prob_slots[u, ci] = self.prob_slots[c]
                if self.prob_slots[c] >= 0:
                    prob_parents[self.prob_slots[c]] = u
        return {
            "parents": torch.tensor(self.parents, dtype=torch.int32, device=device),
            "depths": torch.tensor(self.depths, dtype=torch.int32, device=device),
            "ancestor_masks": torch.tensor(self.ancestor_masks, dtype=torch.int64, device=device),
            "child_nodes": child_nodes,
            "child_prob_slots": child_prob_slots,
            "prob_parents": prob_parents,
        }


@triton.jit
def _tree_prob_residual_chunks_kernel(
    DraftProbs,
    TargetProbs,
    ProbParents,
    ChunkSums,
    WIDTH: tl.constexpr,
    NUM_PROB: tl.constexpr,
    VOCAB: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    b = bs // NUM_PROB
    s = bs % NUM_PROB
    parent = tl.load(ProbParents + s).to(tl.int64)
    tok = c * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    inside = tok < VOCAB
    p = tl.load(DraftProbs + (b * NUM_PROB + s) * VOCAB + tok, mask=inside, other=0.0).to(tl.float32)
    q = tl.load(TargetProbs + (b * WIDTH + parent) * VOCAB + tok, mask=inside, other=0.0).to(tl.float32)
    diff = tl.where(inside, tl.maximum(q - p, 0.0), 0.0)
    tl.store(ChunkSums + (b * NUM_PROB + s) * CHUNKS + c, tl.sum(diff, axis=0))


@triton.jit
def _tree_prob_residual_reduce_kernel(
    ChunkSums,
    ProbResZ,
    NUM_PROB: tl.constexpr,
    CHUNKS: tl.constexpr,
    CHUNKS_PAD: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    ci = tl.arange(0, CHUNKS_PAD)
    cm = ci < CHUNKS
    vals = tl.load(ChunkSums + bs * CHUNKS + ci, mask=cm, other=0.0)
    tl.store(ProbResZ + bs, tl.sum(vals, axis=0))


@triton.jit
def _verify_tree_walk_kernel(
    DraftProbs,
    TargetProbs,
    NodeTokenIds,
    NodeValid,
    ChildNodes,
    ChildProbSlots,
    ProbResZ,
    RowValid,
    Seeds,
    Offsets,
    OutTokens,
    OutPathNodes,
    OutAccepted,
    StopNode,
    StopProbSlot,
    StopRej0,
    StopRej1,
    StopRej2,
    StopRej3,
    StopU,
    WIDTH: tl.constexpr,
    NUM_PROB: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    MAX_CHILDREN: tl.constexpr,
    VOCAB: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    row_ok = tl.load(RowValid + b) != 0
    for d in tl.static_range(MAX_DEPTH + 1):
        tl.store(OutTokens + b * (MAX_DEPTH + 1) + d, tl.full((), -1, tl.int64))
        tl.store(OutPathNodes + b * (MAX_DEPTH + 1) + d, tl.full((), -1, tl.int32))
    if not row_ok:
        tl.store(OutAccepted + b, tl.full((), 0, tl.int32))
        tl.store(StopNode + b, tl.full((), -1, tl.int32))
        tl.store(StopProbSlot + b, tl.full((), -1, tl.int32))
        tl.store(StopRej0 + b, tl.full((), -1, tl.int64))
        tl.store(StopRej1 + b, tl.full((), -1, tl.int64))
        tl.store(StopRej2 + b, tl.full((), -1, tl.int64))
        tl.store(StopRej3 + b, tl.full((), -1, tl.int64))
        tl.store(StopU + b, tl.full((), 0.0, tl.float32))
        return

    seed = tl.load(Seeds + b).to(tl.uint64)
    off = tl.load(Offsets + b).to(tl.uint64)
    draw = tl.full((), 0, tl.int32)
    cur = tl.full((), 0, tl.int32)
    accepted = tl.full((), 0, tl.int32)
    stopped = tl.full((), 0, tl.int32)

    stop_node = tl.full((), 0, tl.int32)
    stop_prob_slot = tl.full((), -1, tl.int32)
    stop_rej0 = tl.full((), -1, tl.int64)
    stop_rej1 = tl.full((), -1, tl.int64)
    stop_rej2 = tl.full((), -1, tl.int64)
    stop_rej3 = tl.full((), -1, tl.int64)
    tl.store(OutPathNodes + b * (MAX_DEPTH + 1), tl.full((), 0, tl.int32))

    for depth in tl.static_range(MAX_DEPTH):
        if stopped == 0:
            has_prob_rej = tl.full((), 0, tl.int32)
            prob_slot_rej = tl.full((), -1, tl.int32)
            z_cur = tl.full((), 1.0, tl.float32)
            r0 = tl.full((), -1, tl.int64)
            r1 = tl.full((), -1, tl.int64)
            r2 = tl.full((), -1, tl.int64)
            r3 = tl.full((), -1, tl.int64)
            descended = tl.full((), 0, tl.int32)
            next_cur = cur

            for ci in tl.static_range(MAX_CHILDREN):
                if descended == 0:
                    child = tl.load(ChildNodes + cur.to(tl.int64) * MAX_CHILDREN + ci)
                    child_ok = child >= 0
                    safe_child = tl.where(child_ok, child, 0).to(tl.int64)
                    c_valid = child_ok & (tl.load(NodeValid + b * WIDTH + safe_child) != 0)
                    if c_valid:
                        pslot = tl.load(ChildProbSlots + cur.to(tl.int64) * MAX_CHILDREN + ci)
                        raw_did = tl.load(NodeTokenIds + b * WIDTH + safe_child).to(tl.int64)
                        did = tl.minimum(tl.maximum(raw_did, 0), VOCAB - 1)
                        u = _curand_philox_uniform_at(seed, off, draw)
                        draw = draw + 1

                        if pslot >= 0:
                            q_val = tl.load(TargetProbs + (b * WIDTH + cur.to(tl.int64)) * VOCAB + did)
                            p_val = tl.load(
                                DraftProbs + (b * NUM_PROB + pslot.to(tl.int64)) * VOCAB + did
                            ).to(tl.float32)
                            acc = ((p_val > 0.0) & (q_val >= p_val)) | (u * p_val < q_val)
                            if acc:
                                tl.store(OutTokens + b * (MAX_DEPTH + 1) + depth, did)
                                tl.store(OutPathNodes + b * (MAX_DEPTH + 1) + depth + 1, child)
                                next_cur = child
                                accepted = accepted + 1
                                descended = tl.full((), 1, tl.int32)
                            else:
                                has_prob_rej = tl.full((), 1, tl.int32)
                                prob_slot_rej = pslot
                                z_cur = tl.load(ProbResZ + b * NUM_PROB + pslot.to(tl.int64))
                        else:
                            dup = (did == r0) | (did == r1) | (did == r2) | (did == r3)
                            q_val = tl.load(TargetProbs + (b * WIDTH + cur.to(tl.int64)) * VOCAB + did)
                            if has_prob_rej != 0:
                                p_rej = tl.load(
                                    DraftProbs + (b * NUM_PROB + prob_slot_rej.to(tl.int64)) * VOCAB + did
                                ).to(tl.float32)
                                w = tl.maximum(q_val - p_rej, 0.0)
                            else:
                                w = q_val
                            w = tl.where(dup, 0.0, w)
                            acc = (z_cur > 0.0) & (((w > 0.0) & (w >= z_cur)) | (u * z_cur < w))
                            if acc:
                                tl.store(OutTokens + b * (MAX_DEPTH + 1) + depth, did)
                                tl.store(OutPathNodes + b * (MAX_DEPTH + 1) + depth + 1, child)
                                next_cur = child
                                accepted = accepted + 1
                                descended = tl.full((), 1, tl.int32)
                            else:
                                z_cur = tl.maximum(z_cur - w, 0.0)
                                if ci == 0:
                                    r0 = did
                                elif ci == 1:
                                    r1 = did
                                elif ci == 2:
                                    r2 = did
                                else:
                                    r3 = did

            if descended != 0:
                cur = next_cur
            else:
                stop_node = cur
                stop_prob_slot = prob_slot_rej
                stop_rej0 = r0
                stop_rej1 = r1
                stop_rej2 = r2
                stop_rej3 = r3
                stopped = tl.full((), 1, tl.int32)

    if stopped == 0:
        stop_node = cur
        stop_prob_slot = tl.full((), -1, tl.int32)
        stop_rej0 = tl.full((), -1, tl.int64)
        stop_rej1 = tl.full((), -1, tl.int64)
        stop_rej2 = tl.full((), -1, tl.int64)
        stop_rej3 = tl.full((), -1, tl.int64)

    u_final = _curand_philox_uniform_at(seed, off, draw)
    tl.store(OutAccepted + b, accepted)
    tl.store(StopNode + b, stop_node)
    tl.store(StopProbSlot + b, stop_prob_slot)
    tl.store(StopRej0 + b, stop_rej0)
    tl.store(StopRej1 + b, stop_rej1)
    tl.store(StopRej2 + b, stop_rej2)
    tl.store(StopRej3 + b, stop_rej3)
    tl.store(StopU + b, u_final)


@triton.jit
def _verify_tree_residual_sum_kernel(
    DraftProbs,
    TargetProbs,
    StopNode,
    StopProbSlot,
    StopRej0,
    StopRej1,
    StopRej2,
    StopRej3,
    TileSums,
    TileLast,
    WIDTH: tl.constexpr,
    NUM_PROB: tl.constexpr,
    VOCAB: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    node = tl.load(StopNode + b).to(tl.int64)
    if node < 0:
        return
    pslot = tl.load(StopProbSlot + b).to(tl.int64)
    r0 = tl.load(StopRej0 + b)
    r1 = tl.load(StopRej1 + b)
    r2 = tl.load(StopRej2 + b)
    r3 = tl.load(StopRej3 + b)
    tok = c * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    inside = tok < VOCAB
    q = tl.load(TargetProbs + (b * WIDTH + node) * VOCAB + tok, mask=inside, other=0.0).to(tl.float32)
    if pslot >= 0:
        p = tl.load(DraftProbs + (b * NUM_PROB + pslot) * VOCAB + tok, mask=inside, other=0.0).to(tl.float32)
        diff = tl.maximum(q - p, 0.0)
    else:
        diff = tl.maximum(q, 0.0)
    excluded = (tok == r0) | (tok == r1) | (tok == r2) | (tok == r3)
    diff = tl.where(inside & (~excluded), diff, 0.0)
    tl.store(TileSums + b * CHUNKS + c, tl.sum(diff, axis=0))
    tl.store(TileLast + b * CHUNKS + c, tl.max(tl.where(diff > 0.0, tok.to(tl.int32), -1), axis=0))


@triton.jit
def _verify_tree_residual_sample_kernel(
    DraftProbs,
    TargetProbs,
    StopNode,
    StopProbSlot,
    StopRej0,
    StopRej1,
    StopRej2,
    StopRej3,
    StopU,
    OutAccepted,
    TileSums,
    TileLast,
    OutTokens,
    WIDTH: tl.constexpr,
    NUM_PROB: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    VOCAB: tl.constexpr,
    CHUNKS: tl.constexpr,
    CHUNKS_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    node = tl.load(StopNode + b).to(tl.int64)
    if node < 0:
        return
    accepted = tl.load(OutAccepted + b).to(tl.int64)
    pslot = tl.load(StopProbSlot + b).to(tl.int64)
    r0 = tl.load(StopRej0 + b)
    r1 = tl.load(StopRej1 + b)
    r2 = tl.load(StopRej2 + b)
    r3 = tl.load(StopRej3 + b)
    ci = tl.arange(0, CHUNKS_PAD)
    cm = ci < CHUNKS
    ts = tl.load(TileSums + b * CHUNKS + ci, mask=cm, other=0.0)
    tlast = tl.load(TileLast + b * CHUNKS + ci, mask=cm, other=-1)
    csum = tl.cumsum(ts, axis=0)
    total = tl.sum(ts, axis=0)
    u = tl.load(StopU + b) * total
    gt = cm & (csum > u) & (ts > 0.0)
    chosen_c = tl.min(tl.where(gt, ci, CHUNKS), axis=0)
    if chosen_c >= CHUNKS:
        tl.store(OutTokens + b * (MAX_DEPTH + 1) + accepted, tl.max(tlast, axis=0).to(tl.int64))
        return
    prefix_before = tl.sum(tl.where(ci < chosen_c, ts, 0.0), axis=0)
    tok = chosen_c.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    inside = tok < VOCAB
    q = tl.load(TargetProbs + (b * WIDTH + node) * VOCAB + tok, mask=inside, other=0.0).to(tl.float32)
    if pslot >= 0:
        p = tl.load(DraftProbs + (b * NUM_PROB + pslot) * VOCAB + tok, mask=inside, other=0.0).to(tl.float32)
        diff = tl.maximum(q - p, 0.0)
    else:
        diff = tl.maximum(q, 0.0)
    excluded = (tok == r0) | (tok == r1) | (tok == r2) | (tok == r3)
    diff = tl.where(inside & (~excluded), diff, 0.0)
    local_csum = prefix_before + tl.cumsum(diff, axis=0)
    hit = inside & (diff > 0.0) & (local_csum > u)
    sampled = tl.min(tl.where(hit, tok.to(tl.int32), VOCAB), axis=0)
    if sampled >= VOCAB:
        chunk_last = tl.max(tl.where(inside & (diff > 0.0), tok.to(tl.int32), -1), axis=0)
        sampled = tl.where(chunk_last >= 0, chunk_last, tl.max(tlast, axis=0))
    tl.store(OutTokens + b * (MAX_DEPTH + 1) + accepted, sampled.to(tl.int64))


def verify_tree_triton(
    topology: TreeSpeculationTopology,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    node_token_ids: torch.Tensor,
    *,
    node_valid: torch.Tensor | None = None,
    row_valid: torch.Tensor | None = None,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    block_size: int = _TREE_VERIFY_BLOCK,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run exact lossless multi-branch tree verification via Triton kernels.

    Args:
        topology: Static topological tree (probabilistic child first per parent).
        draft_probs: FP32/BF16 `[B, num_probabilistic_nodes, V]` (0 columns for
            pure point-mass trees; zero VRAM allocated for point-mass branches!).
        target_probs: FP32 `[B, W, V]`.
        node_token_ids: int64 `[B, W]` (`node_token_ids[:, 0]` is root input;
            `node_token_ids[:, i]` is proposed token at non-root node `i`).
        node_valid: Optional bool `[B, W]` masking out inactive branches per row
            (e.g., when a lane has no Prompt+Self SA match on that step).
        row_valid: Optional bool `[B]`.
        seeds: int64 `[B]` Philox seeds.
        offsets: int64 `[B]` Philox offsets.

    Returns:
        `(out_tokens[B, max_depth + 1], out_path_nodes[B, max_depth + 1], out_accepted[B])`
    """
    if target_probs.ndim != 3 or target_probs.dtype != torch.float32 or not target_probs.is_contiguous():
        raise ValueError("target_probs must be a contiguous float32 [B, W, V] tensor")
    batch, width, vocab = target_probs.shape
    if batch < 1 or vocab < 1:
        raise ValueError(f"target_probs batch ({batch}) and vocab ({vocab}) must be positive")
    if width != topology.width:
        raise ValueError(f"target_probs width {width} != topology.width {topology.width}")
    device = target_probs.device
    num_prob = topology.num_probabilistic_nodes
    if (
        tuple(draft_probs.shape) != (batch, num_prob, vocab)
        or draft_probs.dtype not in (torch.float32, torch.bfloat16)
        or draft_probs.device != device
        or not draft_probs.is_contiguous()
    ):
        raise ValueError(
            f"draft_probs must be contiguous float32/bfloat16 {(batch, num_prob, vocab)} on {device}, "
            f"got shape={tuple(draft_probs.shape)} dtype={draft_probs.dtype} device={draft_probs.device}"
        )
    if (
        tuple(node_token_ids.shape) != (batch, width)
        or node_token_ids.dtype != torch.int64
        or node_token_ids.device != device
        or not node_token_ids.is_contiguous()
    ):
        raise ValueError(
            f"node_token_ids must be contiguous int64 {(batch, width)} on {device}"
        )
    if node_valid is None:
        node_valid = torch.ones((batch, width), dtype=torch.bool, device=device)
    elif (
        tuple(node_valid.shape) != (batch, width)
        or node_valid.dtype != torch.bool
        or node_valid.device != device
        or not node_valid.is_contiguous()
    ):
        raise ValueError(f"node_valid must be contiguous bool {(batch, width)} on {device}")
    if row_valid is None:
        row_valid = torch.ones((batch,), dtype=torch.bool, device=device)
    elif (
        tuple(row_valid.shape) != (batch,)
        or row_valid.dtype != torch.bool
        or row_valid.device != device
        or not row_valid.is_contiguous()
    ):
        raise ValueError(f"row_valid must be contiguous bool {(batch,)} on {device}")
    for name, tensor in (("seeds", seeds), ("offsets", offsets)):
        if (
            tuple(tensor.shape) != (batch,)
            or tensor.dtype != torch.int64
            or tensor.device != device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} must be contiguous int64 {(batch,)} on {device}")

    # Fail closed per row on inactive root, out-of-range active draft token IDs,
    # or malformed probability distributions on active tree nodes.
    effective_row_valid = row_valid & node_valid[:, 0]
    if width > 1:
        active_drafts = node_valid[:, 1:]
        draft_ids_ok = ((node_token_ids[:, 1:] >= 0) & (node_token_ids[:, 1:] < vocab)) | ~active_drafts
        effective_row_valid = effective_row_valid & draft_ids_ok.all(dim=-1)
    t_entries_ok = (torch.isfinite(target_probs) & (target_probs >= 0.0)).all(dim=-1)
    t_mass = target_probs.sum(dim=-1)
    t_ok = (t_entries_ok & torch.isfinite(t_mass) & ((t_mass - 1.0).abs() <= 1e-4)) | ~node_valid
    effective_row_valid = effective_row_valid & t_ok.all(dim=-1)
    if num_prob > 0:
        prob_node_indices = [idx for idx, is_p in enumerate(topology.is_probabilistic) if is_p]
        prob_valid = node_valid[:, prob_node_indices]
        dp_f32 = draft_probs.float()
        d_entries_ok = (torch.isfinite(dp_f32) & (dp_f32 >= 0.0)).all(dim=-1)
        d_mass = dp_f32.sum(dim=-1)
        # BF16 probability rows quantize each entry to 7 mantissa bits (~0.4% worst-case
        # uniform-row mass drift across large vocabularies); keep strict 1e-4 for FP32.
        d_tol = 1e-2 if draft_probs.dtype == torch.bfloat16 else 1e-4
        d_ok = (d_entries_ok & torch.isfinite(d_mass) & ((d_mass - 1.0).abs() <= d_tol)) | ~prob_valid
        effective_row_valid = effective_row_valid & d_ok.all(dim=-1)
    safe_node_ids = node_token_ids.clamp(0, vocab - 1).contiguous()
    tables = topology.to_device_tables(device)

    chunks = triton.cdiv(vocab, block_size)
    chunks_pad = max(16, triton.next_power_of_2(chunks))
    max_depth = max(topology.max_depth, 1)

    if num_prob > 0:
        chunk_sums = torch.empty((batch, num_prob, chunks), dtype=torch.float32, device=device)
        prob_res_z = torch.empty((batch, num_prob), dtype=torch.float32, device=device)
        _tree_prob_residual_chunks_kernel[(batch * num_prob, chunks)](
            draft_probs,
            target_probs,
            tables["prob_parents"],
            chunk_sums,
            WIDTH=width,
            NUM_PROB=num_prob,
            VOCAB=vocab,
            CHUNKS=chunks,
            BLOCK=block_size,
        )
        _tree_prob_residual_reduce_kernel[(batch * num_prob,)](
            chunk_sums,
            prob_res_z,
            NUM_PROB=num_prob,
            CHUNKS=chunks,
            CHUNKS_PAD=chunks_pad,
        )
        draft_arg = draft_probs
        eff_num_prob = num_prob
    else:
        prob_res_z = torch.ones((batch, 1), dtype=torch.float32, device=device)
        draft_arg = target_probs
        eff_num_prob = 1

    out_tokens = torch.full((batch, max_depth + 1), -1, dtype=torch.int64, device=device)
    out_path = torch.full((batch, max_depth + 1), -1, dtype=torch.int32, device=device)
    out_accepted = torch.zeros((batch,), dtype=torch.int32, device=device)
    stop_node = torch.full((batch,), -1, dtype=torch.int32, device=device)
    stop_prob_slot = torch.full((batch,), -1, dtype=torch.int32, device=device)
    stop_r0 = torch.full((batch,), -1, dtype=torch.int64, device=device)
    stop_r1 = torch.full((batch,), -1, dtype=torch.int64, device=device)
    stop_r2 = torch.full((batch,), -1, dtype=torch.int64, device=device)
    stop_r3 = torch.full((batch,), -1, dtype=torch.int64, device=device)
    stop_u = torch.zeros((batch,), dtype=torch.float32, device=device)
    tile_sums = torch.empty((batch, chunks), dtype=torch.float32, device=device)
    tile_last = torch.empty((batch, chunks), dtype=torch.int32, device=device)

    _verify_tree_walk_kernel[(batch,)](
        draft_arg,
        target_probs,
        safe_node_ids,
        node_valid,
        tables["child_nodes"],
        tables["child_prob_slots"],
        prob_res_z,
        effective_row_valid,
        seeds,
        offsets,
        out_tokens,
        out_path,
        out_accepted,
        stop_node,
        stop_prob_slot,
        stop_r0,
        stop_r1,
        stop_r2,
        stop_r3,
        stop_u,
        WIDTH=width,
        NUM_PROB=eff_num_prob,
        MAX_DEPTH=max_depth,
        MAX_CHILDREN=MAX_TREE_CHILDREN,
        VOCAB=vocab,
    )
    _verify_tree_residual_sum_kernel[(batch, chunks)](
        draft_arg,
        target_probs,
        stop_node,
        stop_prob_slot,
        stop_r0,
        stop_r1,
        stop_r2,
        stop_r3,
        tile_sums,
        tile_last,
        WIDTH=width,
        NUM_PROB=eff_num_prob,
        VOCAB=vocab,
        CHUNKS=chunks,
        BLOCK=block_size,
    )
    _verify_tree_residual_sample_kernel[(batch,)](
        draft_arg,
        target_probs,
        stop_node,
        stop_prob_slot,
        stop_r0,
        stop_r1,
        stop_r2,
        stop_r3,
        stop_u,
        out_accepted,
        tile_sums,
        tile_last,
        out_tokens,
        WIDTH=width,
        NUM_PROB=eff_num_prob,
        MAX_DEPTH=max_depth,
        VOCAB=vocab,
        CHUNKS=chunks,
        CHUNKS_PAD=chunks_pad,
        BLOCK=block_size,
    )
    return out_tokens, out_path, out_accepted

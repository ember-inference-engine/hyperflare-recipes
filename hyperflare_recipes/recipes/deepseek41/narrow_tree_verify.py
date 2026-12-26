# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib Narrow Tree-Verify (``W_tree <= 16``) recipe contract & oracle.

Mirrors Ember's Rust tree-verify ABI (``crates/ember-core/src/suffix_draft.rs::build_tree_ancestor_masks``
and ``crates/ember-cli/src/dp_ep_spec_policy/hybrid.rs::NarrowTreePlan``) bit-for-bit
so Wave 2 Narrow TP4 exports (``C=1..8``, ``W_tree <= 16``) can wire branching
DSpark top-k runner-up forks + parallel Prompt+Self SA branches through
FlashMLA/DSA attention and ``PreparedVocabularyBlockVerification`` with:

- **Zero extra ``DraftProbs`` VRAM** for point-mass runner-up and SA branches,
- **Exact shared RoPE position offsets** for sibling branches (critical for MLA ``k_pe``),
- **Conflict-free in-place KV-slot compaction** (topological order guarantees
  ``dst_linear_slot <= src_tree_slot`` for every accepted path!),
- **100% lossless target distribution** via sequential-residual sibling conditioning.

Uses only the Python standard library (zero torch / CUDA / Ignition imports).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

MAX_NARROW_TREE_WIDTH = 16
MAX_NARROW_TREE_BATCH = 8
NUM_SWA_LAYERS = 40
WINDOW_PAGE_TOKENS = 128
WINDOW_RECORD_BYTES = 528
MLA_COMPRESSED_PAGE_BYTES = 113_920


@dataclass(frozen=True)
class TreeVerifyGeometry:
    """Validated topological tree geometry with bit-exact ancestor masks and RoPE depths."""

    parents: tuple[int, ...]
    depths: tuple[int, ...]
    ancestor_masks: tuple[int, ...]

    @property
    def width(self) -> int:
        return len(self.parents)

    @property
    def max_depth(self) -> int:
        return max(self.depths)


@dataclass(frozen=True)
class TreeVerifyNodeSpec:
    """One node in a mixed probabilistic + point-mass speculation tree."""

    token_id: int
    parent: int | None  # None strictly for root node 0
    draft_probs: tuple[float, ...] | None = None  # None => point-mass (SA or top-k fork)


@dataclass(frozen=True)
class NarrowTreeCatalogEntry:
    """Signed Wave 2 narrow tree-verify graph descriptor."""

    graph_name: str
    batch: int
    tree_width: int
    probabilistic_drafts: int
    h2d_metadata_bytes: int
    per_layer_window_staging_bytes: int
    window_staging_bytes: int


def build_tree_ancestor_masks(parents: Sequence[int]) -> tuple[int, ...]:
    """Bit-for-bit parity with ``ember_core::build_tree_ancestor_masks``.

    Requires topological ordering: ``1 <= len(parents) <= 32``, ``parents[0] == -1``,
    and ``0 <= parents[i] < i`` for every ``i >= 1``.
    """
    n = len(parents)
    if n < 1 or n > 32:
        raise ValueError(f"tree must contain 1..=32 nodes, got {n}")
    if parents[0] != -1:
        raise ValueError(f"root node 0 must have parent -1, got {parents[0]!r}")
    masks = [0] * n
    masks[0] = 1
    for i in range(1, n):
        p = parents[i]
        if isinstance(p, bool) or not isinstance(p, int) or p < 0 or p >= i:
            raise ValueError(
                f"tree must be topologically ordered: node {i} has invalid parent {p!r}"
            )
        masks[i] = masks[p] | (1 << i)
    return tuple(masks)


def build_tree_geometry(
    parents: Sequence[int],
    *,
    max_width: int = MAX_NARROW_TREE_WIDTH,
) -> TreeVerifyGeometry:
    """Validate ``parents`` and derive exact ancestor masks and RoPE position depths."""
    if len(parents) > max_width:
        raise ValueError(
            f"narrow tree width {len(parents)} exceeds max_width={max_width}"
        )
    masks = build_tree_ancestor_masks(parents)
    depths = [0] * len(parents)
    for i in range(1, len(parents)):
        depths[i] = depths[parents[i]] + 1
    return TreeVerifyGeometry(
        parents=tuple(int(p) for p in parents),
        depths=tuple(depths),
        ancestor_masks=masks,
    )


def expand_tree_attention_mask(geometry: TreeVerifyGeometry) -> tuple[tuple[bool, ...], ...]:
    """Expand compact ``uint32[W]`` ancestor masks into a ``(W, W)`` intra-tree bool mask.

    Entry ``(q, k)`` is ``True`` iff query tree node ``q`` attends to key tree node ``k``
    (i.e. ``k`` is on the root-to-``q`` path, inclusive of ``q`` itself).
    """
    w = geometry.width
    return tuple(
        tuple(bool((geometry.ancestor_masks[q] >> k) & 1) for k in range(w))
        for q in range(w)
    )


def compact_accepted_tree_path(
    geometry: TreeVerifyGeometry,
    accepted_nodes: Sequence[int],
) -> tuple[tuple[int, int], ...]:
    """Build an in-place, race-free KV compaction schedule ``(src_slot -> dst_slot)``.

    Given accepted node indices starting from root ``0`` along a valid tree path,
    returns the exact minimal list of ``(src_slot, dst_slot)`` copies required to
    compact accepted KV rows into contiguous positions ``0..len(accepted_nodes)``.

    Because ``geometry.parents`` is strictly topologically ordered, every valid
    root-to-node path satisfies ``accepted_nodes[pos] >= pos`` and strictly
    increasing indices, so executing the returned copies in order is **100%
    overwrite-safe in-place with zero scratch KV buffer**.
    """
    if not accepted_nodes:
        raise ValueError("accepted_nodes must start at root node 0")
    if accepted_nodes[0] != 0:
        raise ValueError(f"accepted path must start at root 0, got {accepted_nodes[0]}")
    w = geometry.width
    prev = 0
    copies: list[tuple[int, int]] = []
    for dst_slot, node in enumerate(accepted_nodes):
        if isinstance(node, bool) or not isinstance(node, int) or not (0 <= node < w):
            raise ValueError(f"accepted node {node!r} out of range [0, {w})")
        if dst_slot > 0:
            if geometry.parents[node] != prev:
                raise ValueError(
                    f"node {node} has parent {geometry.parents[node]}, expected {prev}"
                )
            if node < dst_slot:
                raise AssertionError(
                    f"topological invariant violated: src={node} < dst={dst_slot}"
                )
            if node != dst_slot:
                copies.append((node, dst_slot))
            prev = node
    return tuple(copies)


def tree_verify_buffer_contract(
    batch: int,
    tree_width: int,
) -> dict[str, dict[str, object]]:
    """Canonical H2D staging buffer contract for signed narrow tree-verify graphs."""
    if not (1 <= batch <= MAX_NARROW_TREE_BATCH):
        raise ValueError(f"narrow tree batch {batch} must be in 1..={MAX_NARROW_TREE_BATCH}")
    if not (2 <= tree_width <= MAX_NARROW_TREE_WIDTH):
        raise ValueError(f"narrow tree width {tree_width} must be in 2..={MAX_NARROW_TREE_WIDTH}")
    elem_bytes = 4
    total_elems = batch * tree_width
    return {
        "tree_parent_ids": {
            "dtype": "int32",
            "shape": (batch, tree_width),
            "bytes": total_elems * elem_bytes,
        },
        "tree_position_offsets": {
            "dtype": "int32",
            "shape": (batch, tree_width),
            "bytes": total_elems * elem_bytes,
        },
        "tree_ancestor_masks": {
            "dtype": "uint32",
            "shape": (batch, tree_width),
            "bytes": total_elems * elem_bytes,
        },
        "tree_draft_tokens": {
            "dtype": "int32",
            "shape": (batch, tree_width),
            "bytes": total_elems * elem_bytes,
        },
    }


def plan_narrow_tree_verify_catalog(
    *,
    batches: Sequence[int] = (1, 2, 4, 8),
    widths: Sequence[int] = (8, 12, 16),
    probabilistic_drafts: int = 5,
    num_swa_layers: int = NUM_SWA_LAYERS,
) -> tuple[NarrowTreeCatalogEntry, ...]:
    """Generate canonical Wave 2 signed narrow tree-verify graph descriptors.

    ``window_staging_bytes`` accounts for all ``num_swa_layers`` (40 on DeepSeek-V4.1)
    sliding-window layers (`b * (128 + w) * 528 * num_swa_layers`), matching
    ``deepseek41/pool.py::continuation_layout``.
    """
    if isinstance(probabilistic_drafts, bool) or not isinstance(probabilistic_drafts, int) or probabilistic_drafts < 1:
        raise ValueError("probabilistic_drafts must be >= 1")
    if isinstance(num_swa_layers, bool) or not isinstance(num_swa_layers, int) or num_swa_layers < 1:
        raise ValueError(f"num_swa_layers must be a positive integer, got {num_swa_layers!r}")
    entries: list[NarrowTreeCatalogEntry] = []
    for b in batches:
        for w in widths:
            contract = tree_verify_buffer_contract(b, w)
            h2d_bytes = sum(int(spec["bytes"]) for spec in contract.values())
            per_layer_bytes = b * (WINDOW_PAGE_TOKENS + w) * WINDOW_RECORD_BYTES
            window_bytes = per_layer_bytes * num_swa_layers
            entries.append(
                NarrowTreeCatalogEntry(
                    graph_name=f"narrow-tree-verify{b}x{w}-drafts{probabilistic_drafts}",
                    batch=b,
                    tree_width=w,
                    probabilistic_drafts=probabilistic_drafts,
                    h2d_metadata_bytes=h2d_bytes,
                    per_layer_window_staging_bytes=per_layer_bytes,
                    window_staging_bytes=window_bytes,
                )
            )
    return tuple(entries)


def _validate_unit_uniform(u: float, label: str) -> float:
    if isinstance(u, bool) or not isinstance(u, (int, float)):
        raise ValueError(f"{label} must be a real number in [0, 1), got {u!r}")
    uf = float(u)
    if not math.isfinite(uf) or not (0.0 <= uf < 1.0):
        raise ValueError(f"{label} must be finite and in [0.0, 1.0), got {u!r}")
    return uf


def _validate_prob_vector(probs: Sequence[float], label: str, *, expected_len: int | None = None) -> list[float]:
    if not probs:
        raise ValueError(f"{label} must be non-empty")
    if expected_len is not None and len(probs) != expected_len:
        raise ValueError(f"{label} length {len(probs)} != expected vocab size {expected_len}")
    out: list[float] = []
    for idx, val in enumerate(probs):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{label}[{idx}] must be a finite non-negative float, got {val!r}")
        vf = float(val)
        if not math.isfinite(vf) or vf < 0.0:
            raise ValueError(f"{label}[{idx}] must be finite and >= 0.0, got {val!r}")
        out.append(vf)
    return out


def _sample_categorical(probs: Sequence[float], u: float) -> int:
    uf = _validate_unit_uniform(u, "u")
    total = sum(probs)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"cannot sample categorical token from zero-mass distribution (total={total!r})")
    threshold = uf * total
    acc = 0.0
    last_positive = -1
    for idx, p in enumerate(probs):
        if p > 0.0:
            last_positive = idx
            acc += p
            if threshold < acc:
                return idx
    if last_positive < 0:
        raise ValueError("cannot sample categorical token: no positive-probability support")
    return last_positive


def verify_tree_speculation_step_ref(
    nodes: Sequence[TreeVerifyNodeSpec],
    target_probs: Sequence[Sequence[float]],
    u_nodes: Sequence[float],
    u_final: float,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Exact lossless sequential-residual tree verification oracle.

    Direct Python reference mirror of ``ember_core::verify_tree_speculation_step``.
    Returns ``(accepted_node_indices, emitted_token_ids)`` where
    ``accepted_node_indices`` begins with root ``0`` and ``emitted_token_ids``
    contains all accepted child tokens plus the final bonus/residual token.

    Fails closed on invalid uniforms outside ``[0, 1)``, out-of-range token IDs,
    mismatched draft/target vocabulary lengths, or zero-mass residual distributions.
    """
    n = len(nodes)
    if n < 1 or len(target_probs) != n or len(u_nodes) != n:
        raise ValueError("nodes, target_probs, and u_nodes must share positive length")
    if nodes[0].parent is not None:
        raise ValueError("root node 0 must have parent=None")
    uf_final = _validate_unit_uniform(u_final, "u_final")
    uf_nodes = [_validate_unit_uniform(u, f"u_nodes[{idx}]") for idx, u in enumerate(u_nodes)]
    children: list[list[int]] = [[] for _ in range(n)]
    for idx in range(1, n):
        p = nodes[idx].parent
        if isinstance(p, bool) or not isinstance(p, int) or not (0 <= p < idx):
            raise ValueError(f"node {idx} has invalid parent {p!r}")
        children[p].append(idx)

    accepted_nodes = [0]
    emitted_tokens: list[int] = []
    cur = 0
    while True:
        p_cur = _validate_prob_vector(target_probs[cur], f"target_probs[{cur}]")
        vocab_size = len(p_cur)
        if sum(p_cur) <= 0.0:
            raise ValueError(f"target_probs[{cur}] has zero total probability mass")
        descended = False
        for c in children[cur]:
            tok = nodes[c].token_id
            if isinstance(tok, bool) or not isinstance(tok, int) or not (0 <= tok < vocab_size):
                raise ValueError(f"node {c} token_id {tok!r} out of range [0, {vocab_size})")
            q_dist = nodes[c].draft_probs
            if q_dist is None:
                # Point-mass draft (SA branch or deterministic top-k runner-up):
                # accepts with probability p_cur[tok]; on reject zeroes p_cur[tok].
                accept_prob = min(1.0, max(0.0, p_cur[tok]))
                if uf_nodes[c] < accept_prob:
                    accepted_nodes.append(c)
                    emitted_tokens.append(tok)
                    cur = c
                    descended = True
                    break
                p_cur[tok] = 0.0
                rem = sum(p_cur)
                if rem <= 0.0:
                    raise ValueError(
                        f"residual target distribution exhausted after rejecting point-mass child {c} (tok={tok})"
                    )
                inv = 1.0 / rem
                p_cur = [x * inv for x in p_cur]
            else:
                q_vec = _validate_prob_vector(
                    q_dist, f"nodes[{c}].draft_probs", expected_len=vocab_size
                )
                q_tok = q_vec[tok]
                accept_prob = (
                    0.0
                    if p_cur[tok] <= 0.0
                    else (1.0 if q_tok <= 0.0 else min(1.0, p_cur[tok] / q_tok))
                )
                if uf_nodes[c] < accept_prob:
                    accepted_nodes.append(c)
                    emitted_tokens.append(tok)
                    cur = c
                    descended = True
                    break
                residual = [max(0.0, pv - qv) for pv, qv in zip(p_cur, q_vec)]
                rem = sum(residual)
                if rem <= 0.0:
                    raise ValueError(
                        f"residual target distribution exhausted after rejecting probabilistic child {c} (tok={tok})"
                    )
                inv = 1.0 / rem
                p_cur = [x * inv for x in residual]
        if not descended:
            emitted_tokens.append(_sample_categorical(p_cur, uf_final))
            break
    return tuple(accepted_nodes), tuple(emitted_tokens)

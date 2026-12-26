# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib geometry for pre-seeding compact verification window staging.

Every compact ``mode == "verify"`` decoder graph declares a
``verify.window_layer_staging`` uint8 view sized
``(batch, (128 + width) * 528)`` and passes it to all layers.  Each layer's
``PreparedAttention`` keeps that view as ``window_cache`` until the preparation
finalizers run after tuning.  When the verification catalog later declares a
larger ``(batch, 128 + width)`` geometry, ``declaration_tensor`` replaces the
examples entry and the earlier graph still pins the smaller slab through
preparation and tuning.  Pre-seeding the exact catalog maximum before graph
build shares one slab across every compact verification graph.

This module deliberately has no torch or ignition imports so the geometry can be
tested with the standard library alone.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

MAX_COMPACT_VERIFY_QUERY_TOKENS = 128
WINDOW_RECORD_BYTES = 528
WINDOW_PAGE_TOKENS = 128


def _fused_width(batch: int, packed_tokens: int, draft_tokens: int, is_dfly2: bool) -> int:
    if batch < 1 or packed_tokens <= batch or draft_tokens < 1:
        raise ValueError(
            "packed verification geometry requires batch >= 1, "
            "packed_tokens > batch, and draft_tokens >= 1"
        )
    effective_drafts = draft_tokens if is_dfly2 else min(draft_tokens, packed_tokens - 1)
    return effective_drafts + 1


def _split_width(
    batch: int,
    packed_tokens: int,
    *,
    split_drafts: int,
    sa_extension_depth: int,
    is_dfly2: bool,
    can_reuse_fused: bool,
) -> int:
    if batch < 1 or packed_tokens <= batch or split_drafts < 1:
        raise ValueError(
            "split verification geometry requires batch >= 1, "
            "packed_tokens > batch, and split_drafts >= 1"
        )
    logical_width = split_drafts + 1
    effective_sa = (
        min(sa_extension_depth, packed_tokens - logical_width)
        if sa_extension_depth > 0 and packed_tokens > logical_width
        else 0
    )
    if effective_sa > 0:
        return logical_width + effective_sa
    if not can_reuse_fused and batch > 1:
        return logical_width
    effective_drafts = split_drafts if is_dfly2 else min(split_drafts, packed_tokens - 1)
    return effective_drafts + 1


def plan_verify_layer_staging(
    fused_packed_shapes: Iterable[tuple[int, int]] = (),
    split_packed_shapes: Iterable[tuple[int, int]] = (),
    *,
    draft_tokens: int = 0,
    is_dfly2: bool = False,
    split_drafts: int = 0,
    sa_extension_depth: int = 0,
    schedule: str = "fused",
    packed_grammar_mask: bool = False,
) -> tuple[int, int, int] | None:
    """Return the shared-mapping catalog maximum ``(batch, verify_width, bytes)``.

    ``fused_packed_shapes`` are the emitted fused verification ``(batch,
    packed_tokens)`` shapes (before depth derivation), and
    ``split_packed_shapes`` are the emitted split verification shapes.  Dense
    ``(batch, width=1)`` speculative rounds are constructed in ``mode="decode"``
    by ``PreparedParallelDraftRound`` and therefore do not declare
    ``verify.window_layer_staging``; they are intentionally not inputs here.
    ``bytes`` is the exact largest ``batch * (128 + width) * 528`` declaration
    byte capacity across the supplied catalog (not a max-batch x max-width cross
    product, which could over-allocate when those maxima occur in different
    graphs).  Wide, narrow, and DCP graphs share one ``examples`` mapping and
    one ``verify.window_layer_staging`` role key, so callers pass the union of
    their catalogs to seed that single shared slab exactly once.  Returns
    ``None`` when no verification target declares compact staging or if any
    derived width exceeds the compact staging limit.
    """
    if schedule not in ("fused", "split", "both"):
        raise ValueError("schedule must be 'fused', 'split', or 'both'")
    emit_fused = schedule in ("fused", "both")
    emit_split = schedule in ("split", "both")
    can_reuse_fused = (
        emit_fused
        and not packed_grammar_mask
        and sa_extension_depth == 0
        and split_drafts == draft_tokens
    )
    batches: set[int] = set()
    max_width = 0
    max_bytes = 0

    def record(batch: int, width: int) -> None:
        nonlocal max_width, max_bytes
        batches.add(batch)
        max_width = max(max_width, width)
        max_bytes = max(max_bytes, batch * (WINDOW_PAGE_TOKENS + width) * WINDOW_RECORD_BYTES)

    if emit_fused:
        for batch, packed_tokens in fused_packed_shapes:
            record(batch, _fused_width(batch, packed_tokens, draft_tokens, is_dfly2))
    if emit_split:
        for batch, packed_tokens in split_packed_shapes:
            record(
                batch,
                _split_width(
                    batch,
                    packed_tokens,
                    split_drafts=split_drafts,
                    sa_extension_depth=sa_extension_depth,
                    is_dfly2=is_dfly2,
                    can_reuse_fused=can_reuse_fused,
                ),
            )
    if not batches or max_width <= 0:
        return None
    if max_width > MAX_COMPACT_VERIFY_QUERY_TOKENS:
        return None
    return max(batches), max_width, max_bytes


def verify_layer_staging_shape(batch: int, width: int) -> tuple[int, int]:
    """Return the exact ``verify.window_layer_staging`` tensor shape for geometry."""
    if type(batch) is not int or batch < 1:
        raise ValueError("batch must be a positive integer")
    if type(width) is not int or not 0 < width <= MAX_COMPACT_VERIFY_QUERY_TOKENS:
        raise ValueError("width must be a positive integer within the compact verify limit")
    return batch, (WINDOW_PAGE_TOKENS + width) * WINDOW_RECORD_BYTES

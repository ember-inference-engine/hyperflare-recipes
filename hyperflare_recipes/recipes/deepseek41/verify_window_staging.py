# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib geometry for pre-seeding shared verification window staging.

Every ``mode == "verify"`` decoder graph declares one shared
``verify.window_staging`` uint8 tensor of shape
``(layers, state_rows, staged_tokens * 528)`` and passes it to
``PreparedRingCommit`` (``decoder.py:5837-5872``). ``state_rows`` is the
verification target batch, ``staged_tokens`` is the target query width for
compact staging (width <= 128) or ``128 + width`` otherwise, and ``layers`` is
the decoder layer count. ``declaration_tensor`` keys on the role/dtype/device
and reuses the backing only when it is already large enough, so declaring the
exact union maximum once before any verification graph is built prevents every
earlier smaller slab from being retained until preparation finalizes.

This module deliberately has no torch or ignition imports so the arithmetic
can be tested with the standard library alone.
"""

from __future__ import annotations

from collections.abc import Iterable

WINDOW_RECORD_BYTES = 528
WINDOW_PAGE_TOKENS = 128
MAX_COMPACT_VERIFY_QUERY_TOKENS = 128


def staged_window_tokens(max_query_tokens: int) -> int:
    """Return the third-axis token count used by ``verify.window_staging``."""
    if type(max_query_tokens) is not int or max_query_tokens < 1:
        raise ValueError(
            f"verify window staging requires positive integer query tokens, got {max_query_tokens!r}"
        )
    if max_query_tokens <= MAX_COMPACT_VERIFY_QUERY_TOKENS:
        return max_query_tokens
    return WINDOW_PAGE_TOKENS + max_query_tokens


def plan_verify_window_staging(
    target_queries: Iterable[tuple[int, int]],
    *,
    layers: int,
) -> tuple[int, int] | None:
    """Return the exact shared ``(1, bytes)`` preseed shape for target geometries.

    ``target_queries`` contains the exact ``(batch, query_tokens)`` pair for each
    verification target graph that will be constructed. The result is sized by
    the maximum of ``layers * batch * staged_tokens(query_tokens) * 528``, never
    by a max-batch x max-width cross product. Returns ``None`` when no target
    graph exists, so callers do not allocate an unused slab.
    """
    if type(layers) is not int or layers < 1:
        raise ValueError(f"verify window staging requires positive integer layers, got {layers!r}")
    max_bytes = 0
    for pair in target_queries:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"verification target geometry must be a (batch, width) pair, got {pair!r}")
        batch, query_tokens = pair
        if type(batch) is not int or batch < 1:
            raise ValueError(f"verification target batch must be a positive integer, got {batch!r}")
        staged_tokens = staged_window_tokens(query_tokens)
        needed = layers * batch * staged_tokens * WINDOW_RECORD_BYTES
        if needed > max_bytes:
            max_bytes = needed
    if max_bytes == 0:
        return None
    return 1, max_bytes

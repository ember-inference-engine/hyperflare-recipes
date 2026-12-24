# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python lifetime-overlay planner for DeepSeek V4.1 attention and logits scratch.

DeepSeek V4.1 decoder layers consume attention working buffers during the layer stack,
whereas the vocabulary projection writes ``local_logits`` and ``logits`` only after the
final decoder layer completes. Placing the ten zero-initialized attention working
declarations in phase A and the vocabulary logits declarations in phase B over one
256-byte-aligned byte slab sizes the backing to ``max(phase_a_bytes, phase_b_bytes)``
instead of their sum without changing tensor shapes, dtypes, strides, or arithmetic.

Selector and candidate declarations (``attn.selected``, ``attn.candidates``, and
``attn.candidate_counts``) remain excluded from the overlay so ``-1`` int32 sentinel
bytes (``0xffffffff``, an IEEE-754 quiet NaN in FP32) never alias logits storage and
preseeded candidate declarations remain addressable by their original role keys.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

OVERLAY_ALIGNMENT = 256
DEDICATED_ATTENTION_ROLES = frozenset(
    {
        "attn.selected",
        "attn.candidates",
        "attn.candidate_counts",
    }
)
DTYPE_ITEMSIZE = {
    "bfloat16": 2,
    "float32": 4,
    "int32": 4,
}


def align_up(value: int, alignment: int = OVERLAY_ALIGNMENT) -> int:
    """Round a nonnegative byte count up to the next multiple of ``alignment``."""
    if type(value) is not int or value < 0:
        raise ValueError(f"byte count must be a nonnegative integer, got {value!r}")
    if type(alignment) is not int or alignment <= 0:
        raise ValueError(f"alignment must be a positive integer, got {alignment!r}")
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class RegionLayout:
    """Disjoint, aligned byte offsets for declarations live during the same phase."""

    offsets: dict[str, int]
    total_bytes: int
    sizes: dict[str, int] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class OverlayLayout:
    """Two time-disjoint phases overlaid from offset zero of one byte slab."""

    attention: RegionLayout
    logits: RegionLayout
    slab_bytes: int
    saved_bytes: int


def pack_region(
    entries: tuple[tuple[str, int], ...],
    alignment: int = OVERLAY_ALIGNMENT,
) -> RegionLayout:
    """Pack ``(role, byte_count)`` entries at disjoint aligned offsets."""
    offsets: dict[str, int] = {}
    sizes: dict[str, int] = {}
    cursor = 0
    for role, nbytes in entries:
        if not isinstance(role, str) or not role:
            raise ValueError("overlay role names must be nonempty strings")
        if role in offsets:
            raise ValueError(f"duplicate scratch role in overlay region: {role}")
        if type(nbytes) is not int or nbytes < 0:
            raise ValueError(f"scratch role {role} requires a nonnegative byte count")
        offset = align_up(cursor, alignment)
        offsets[role] = offset
        sizes[role] = nbytes
        cursor = offset + nbytes
    return RegionLayout(
        offsets=offsets,
        total_bytes=align_up(cursor, alignment),
        sizes=sizes,
    )


def plan_overlay(
    attention_entries: tuple[tuple[str, int], ...],
    logits_entries: tuple[tuple[str, int], ...],
    alignment: int = OVERLAY_ALIGNMENT,
) -> OverlayLayout:
    """Overlay phase-B logits storage over phase-A attention working storage."""
    attention = pack_region(attention_entries, alignment)
    logits = pack_region(logits_entries, alignment)
    slab_bytes = max(attention.total_bytes, logits.total_bytes)
    return OverlayLayout(
        attention=attention,
        logits=logits,
        slab_bytes=slab_bytes,
        saved_bytes=attention.total_bytes + logits.total_bytes - slab_bytes,
    )


def ranges_overlap(
    left_start: int,
    left_bytes: int,
    right_start: int,
    right_bytes: int,
) -> bool:
    """True when two half-open byte intervals intersect."""
    if left_bytes == 0 or right_bytes == 0:
        return False
    return max(left_start, right_start) < min(
        left_start + left_bytes, right_start + right_bytes
    )


def region_is_disjoint(layout: RegionLayout, sizes: dict[str, int] | None = None) -> bool:
    """True when every pair of nonempty roles in ``layout`` occupies disjoint bytes."""
    role_sizes = layout.sizes if sizes is None else sizes
    names = list(layout.offsets)
    for index, left in enumerate(names):
        left_start = layout.offsets[left]
        left_size = role_sizes.get(left, 0)
        if left_start + left_size > layout.total_bytes:
            return False
        for right in names[index + 1:]:
            if ranges_overlap(
                left_start,
                left_size,
                layout.offsets[right],
                role_sizes.get(right, 0),
            ):
                return False
    return True


def deepseek41_attention_working_specs(
    tokens: int,
    heads: int,
    *,
    shard_rows: int | None = None,
) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    """Return ``(role, shape, dtype_name)`` for the ten zero-initialized attention roles.

    Matches the non-selector roles of ``AttentionScratch.declaration_specs``, including
    BF16 ``attn.index_weights``.
    """
    if type(tokens) is not int or tokens <= 0:
        raise ValueError(f"tokens must be a positive integer, got {tokens!r}")
    if type(heads) is not int or heads <= 0:
        raise ValueError(f"heads must be a positive integer, got {heads!r}")
    rows = tokens if shard_rows is None else shard_rows
    if type(rows) is not int or rows <= 0:
        raise ValueError(f"shard_rows must be a positive integer, got {shard_rows!r}")
    return (
        ("attn.projected", (rows, 1792), "bfloat16"),
        ("attn.query_low", (rows, 1280), "bfloat16"),
        ("attn.query", (rows, heads, 512), "bfloat16"),
        ("attn.window_values", (rows, 512), "bfloat16"),
        ("attn.attended", (rows, heads, 512), "bfloat16"),
        ("attn.output", (rows, 5120), "bfloat16"),
        ("attn.index_query", (rows, 32, 128), "bfloat16"),
        ("attn.index_weights", (rows, 32), "bfloat16"),
        ("attn.index_keys", (tokens, 128), "bfloat16"),
        ("attn.normalized_keys", (tokens, 128), "bfloat16"),
    )


def deepseek41_attention_working_entries(
    tokens: int,
    heads: int,
    *,
    shard_rows: int | None = None,
) -> tuple[tuple[str, int], ...]:
    """Return ``(role, nbytes)`` pairs for DeepSeek V4.1 attention working declarations."""
    return tuple(
        (role, math.prod(shape) * DTYPE_ITEMSIZE[dtype_name])
        for role, shape, dtype_name in deepseek41_attention_working_specs(
            tokens, heads, shard_rows=shard_rows
        )
    )


def deepseek41_logits_entries(
    local_logits_rows: int,
    vocabulary: int,
    *,
    full_logits_rows: int = 0,
    full_vocabulary: int = 129280,
    logits_dtype: str = "float32",
) -> tuple[tuple[str, int], ...]:
    """Return ``(role, nbytes)`` pairs for DeepSeek V4.1 decoder logits declarations."""
    if type(local_logits_rows) is not int or local_logits_rows <= 0:
        raise ValueError(
            f"local_logits_rows must be a positive integer, got {local_logits_rows!r}"
        )
    if type(vocabulary) is not int or vocabulary <= 0:
        raise ValueError(f"vocabulary must be a positive integer, got {vocabulary!r}")
    if type(full_logits_rows) is not int or full_logits_rows < 0:
        raise ValueError(
            f"full_logits_rows must be a nonnegative integer, got {full_logits_rows!r}"
        )
    if type(full_vocabulary) is not int or full_vocabulary <= 0:
        raise ValueError(
            f"full_vocabulary must be a positive integer, got {full_vocabulary!r}"
        )
    if logits_dtype not in ("bfloat16", "float32"):
        raise ValueError(
            f"logits_dtype must be 'bfloat16' or 'float32', got {logits_dtype!r}"
        )
    itemsize = DTYPE_ITEMSIZE[logits_dtype]
    entries = [("scratch.local_logits", local_logits_rows * vocabulary * itemsize)]
    if full_logits_rows > 0:
        entries.append(("scratch.logits", full_logits_rows * full_vocabulary * itemsize))
    return tuple(entries)

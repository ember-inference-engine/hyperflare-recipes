# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch-free policy helpers for DeepSeek V4.1 context-parallel terminal prefill."""

from __future__ import annotations

from collections.abc import Mapping

#: Bounded decoder-suffix window replayed by ``terminal_prefill`` graphs.
CP_TERMINAL_SUFFIX_TOKENS = 128

#: BF16 columns per suffix-token state row packed by ``PreparedDecoderBoundary``:
#: 4x5120 residual streams + 5120 normalized hidden states + 24 FP32
#: hyperconnection state values (48 BF16 words).
CP_SUFFIX_STATE_BF16_COLS = 25648

#: Suffix-state transport rows are column strips matching the DcpAllToAll
#: all-gather channel width (512 BF16 columns per rank slice).
CP_SUFFIX_STATE_TRANSPORT_COLS = 512

#: Number of 512-column transport rows occupied by one packed suffix state row.
CP_SUFFIX_STATE_STRIPS_PER_TOKEN = (
    CP_SUFFIX_STATE_BF16_COLS + CP_SUFFIX_STATE_TRANSPORT_COLS - 1
) // CP_SUFFIX_STATE_TRANSPORT_COLS

#: Full-world CP4 terminal prefill capacities admitted by Helios/Ember Payload2
#: (``cp4_terminal_prefill{2048,4096}[-no-mtp]``, ``kind = "terminal_prefill"``).
CP4_TERMINAL_PREFILL_CAPACITIES = (2048, 4096)


def cp_terminal_suffix_gather_rows(suffix_tokens: int = CP_TERMINAL_SUFFIX_TOKENS) -> int:
    """Return transport rows required to gather ``suffix_tokens`` packed suffix states."""
    if type(suffix_tokens) is not int or suffix_tokens <= 0:
        raise ValueError("suffix_tokens must be a positive integer")
    return suffix_tokens * CP_SUFFIX_STATE_STRIPS_PER_TOKEN


def cp_terminal_prefill_capacities(
    cp_prefill_catalog: Mapping[int, tuple[int, ...]],
    prefill_chunk_size: int,
    *,
    world_size: int | None = None,
    suffix_tokens: int = CP_TERMINAL_SUFFIX_TOKENS,
) -> dict[int, tuple[int, ...]]:
    """Return full-world CP4 terminal-prefill capacities bounded by ``prefill_chunk_size``.

    A CP4 terminal graph runs the CP encoder path over all prompt tokens across all
    four ranks, gathers the bounded ``suffix_tokens`` decoder-suffix boundary states
    over the existing ``DcpAllToAll`` KV gather channel, and runs the standard
    bounded decoder suffix + sampling in lockstep. Restricting emission to
    full-world CP4 capacities in ``CP4_TERMINAL_PREFILL_CAPACITIES`` ensures every
    exported graph matches Ember's signed ``Payload2`` served-graph contract.
    """
    if type(prefill_chunk_size) is not int or prefill_chunk_size <= 0:
        raise ValueError("prefill_chunk_size must be a positive integer")
    if type(suffix_tokens) is not int or suffix_tokens <= 0:
        raise ValueError("suffix_tokens must be a positive integer")
    if world_size is not None and (type(world_size) is not int or world_size != 4):
        return {}
    capacities = cp_prefill_catalog.get(4, ())
    if not capacities:
        return {}
    chosen = tuple(
        cap
        for cap in capacities
        if type(cap) is int
        and cap in CP4_TERMINAL_PREFILL_CAPACITIES
        and cap > suffix_tokens
        and cap <= prefill_chunk_size
        and cap % 8 == 0
    )
    return {4: chosen} if chosen else {}


def cp_terminal_suffix_bounds(
    total_tokens: int,
    *,
    suffix_tokens: int = CP_TERMINAL_SUFFIX_TOKENS,
) -> tuple[int, int]:
    """Return ``(start, end)`` of the replayed terminal suffix in absolute positions."""
    if type(total_tokens) is not int or total_tokens <= 0:
        raise ValueError("total_tokens must be a positive integer")
    if total_tokens <= suffix_tokens:
        return 0, total_tokens
    return total_tokens - suffix_tokens, total_tokens


def cp_suffix_owner_rank(
    token_index: int,
    *,
    half_tokens: int,
    shard_tokens: int,
    cp_world_size: int,
    zigzag: bool = True,
) -> int:
    """Return the CP rank owning ``token_index`` under linear or zig-zag half-chunking."""
    if token_index < half_tokens:
        raw = token_index // shard_tokens
    elif zigzag:
        raw = (cp_world_size - 1) - ((token_index - half_tokens) // shard_tokens)
    else:
        raw = (token_index - half_tokens) // shard_tokens
    return max(0, min(cp_world_size - 1, raw))

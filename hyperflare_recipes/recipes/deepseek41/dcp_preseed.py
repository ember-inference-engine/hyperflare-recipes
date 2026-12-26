# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib preseed planning for DCP sharded-KV decode declarations.

The DCP decode catalog constructs compact decode graphs before the larger DCP
speculation graphs.  Every DCP role is shared through the caller's ``examples``
declaration cache, so declaring each role at the largest possible token row
count before either catalog runs prevents earlier smaller allocations from
being shadowed while still referenced by the compact decode graphs.
"""

from dataclasses import dataclass


DCP_TOPK = 512
DCP_CANDIDATE_HEADS_PER_RANK = 16
DCP_CANDIDATE_HEAD_DIM = 128
DCP_CANDIDATE_BF16_COLS = DCP_CANDIDATE_HEADS_PER_RANK * DCP_CANDIDATE_HEAD_DIM

_DTYPE_ITEMSIZE = {"bfloat16": 2, "float32": 4}


@dataclass(frozen=True)
class DcpDecodeDeclarationPlan:
    """One shared DCP decode declaration role and its exact byte extent."""

    role: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int


def _positive_int(name: str, value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def plan_dcp_decode_preseed(
    *,
    max_tokens: int,
    world_size: int,
    total_heads: int = 64,
    head_dim: int = 512,
    max_indexer_rows: int = 512,
) -> tuple[DcpDecodeDeclarationPlan, ...]:
    """Return exact role/shape/dtype plans for DCP decode preseed declarations.

    ``max_tokens`` is ``cp_sharded_kv_decode_max_tokens`` and
    ``max_indexer_rows`` is the largest selector query-row cap among
    ratio-positive target layers (2048/512 for dense or hierarchical selectors).
    """
    tokens = _positive_int("max_tokens", max_tokens)
    world = _positive_int("world_size", world_size)
    if world not in (2, 4):
        raise ValueError(f"world_size must be in (2, 4), got {world!r}")
    heads = _positive_int("total_heads", total_heads)
    head_width = _positive_int("head_dim", head_dim)
    index_rows = min(tokens, _positive_int("max_indexer_rows", max_indexer_rows))

    specs = (
        ("dcp_decode.query_full", (tokens, heads, head_width), "bfloat16"),
        ("dcp_decode.attended_full", (tokens, heads, head_width), "bfloat16"),
        ("dcp_decode.lse_full", (tokens, heads), "float32"),
        ("dcp_decode.cand_send", (tokens, DCP_CANDIDATE_BF16_COLS), "bfloat16"),
        (
            "dcp_decode.cand_recv",
            (tokens, DCP_CANDIDATE_BF16_COLS * world),
            "bfloat16",
        ),
        ("dcp_decode.index_scores", (index_rows, DCP_TOPK), "float32"),
    )
    plans = []
    for role, shape, dtype in specs:
        numel = 1
        for extent in shape:
            numel *= extent
        plans.append(
            DcpDecodeDeclarationPlan(
                role=role,
                shape=shape,
                dtype=dtype,
                nbytes=numel * _DTYPE_ITEMSIZE[dtype],
            )
        )
    return tuple(plans)

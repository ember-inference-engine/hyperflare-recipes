# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Page-striped Sharded-KV Decode Context Parallelism (CP4 / DCP4) for DeepSeek V4.1 Flash.

Each logical KV page (`PAGE_TOKENS = 128`) lives on one owner rank ``owner = lp % W`` at
local page-table column ``local_lp = lp // W``. Because ``PAGE_TOKENS = 128`` is divisible
by both the encoder compression ratio (2) and the layer-20 hierarchical candidate block
size (8), every ratio-2 token pair and every 8-token candidate block stays intact on one
rank while RoPE uses exact global token positions.

Across attention layers 2..39:
- Rank ``r`` projects its local 16-head TP query shard, gathers all 64 query heads via
  ``DcpAllToAll.all_gather_heads``, and attends over its ``1 / W`` KV shard with
  ``return_lse=True, lse_scale="natural"``.
- On index source layers ``{2, 8, 14, 20, 24, 28, 32, 36}``, each rank scans only its
  ``1 / W`` local MXFP4 index pages with ``output_scores=True``, gathers bit-exact
  ``(score_f32, global_rec_i32)`` top-512 candidates across the CP group, selects the
  exact global top-512, and filters/compacts each rank's local winners plus exact per-row
  ``selected_lengths`` (propagated to consumer layers).
- The 128-token SWA ring is counted once on Rank 0 (via a bound 1-element device rank
  tensor so all ranks share one compiled forward), and every rank uses the uniform shifted
  attention sink ``attn_sink - ln(W)`` so ``DcpAllToAll.lse_reduce_scatter`` reproduces
  unsharded softmax+sink attention identically while preserving 4-way sharded P5 tuning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import PreparedAllGather
from ignition.preparation.examples import declaration_tensor

from .pool import PAGE_TOKENS


DCP_TOPK = 512
DCP_CANDIDATE_HEADS_PER_RANK = 16
DCP_CANDIDATE_HEAD_DIM = 128
DCP_CANDIDATE_BF16_COLS = DCP_CANDIDATE_HEADS_PER_RANK * DCP_CANDIDATE_HEAD_DIM  # 2048 BF16 = 512 * 8 B


@dataclass(frozen=True)
class DcpDecodeContext:
    """Shared per-rank collectives, rank tensor, and shifted attention sinks for DCP decode."""

    world_size: int
    rank: int
    rank_index: torch.Tensor
    head_exchange: object
    candidate_exchange: object
    coordinator: object
    layer_sinks: tuple[torch.Tensor, ...]
    max_tokens: int
    total_heads: int = 64
    head_dim: int = 512

    def __post_init__(self) -> None:
        if type(self.world_size) is not int or self.world_size not in (2, 4):
            raise ValueError(f"DCP sharded-KV decode requires world_size in (2, 4), got {self.world_size!r}")
        if type(self.rank) is not int or not 0 <= self.rank < self.world_size:
            raise ValueError(f"DCP rank {self.rank!r} out of range for world_size={self.world_size}")
        if (
            not isinstance(self.rank_index, torch.Tensor)
            or tuple(self.rank_index.shape) != (1,)
            or self.rank_index.dtype != torch.int64
        ):
            raise ValueError("DCP sharded-KV decode requires rank_index as a 1-element int64 tensor")
        if self.head_exchange is None or self.candidate_exchange is None:
            raise ValueError("DCP sharded-KV decode requires head_exchange and candidate_exchange runtimes")
        if type(self.max_tokens) is not int or self.max_tokens <= 0:
            raise ValueError(f"DCP max_tokens must be positive, got {self.max_tokens!r}")
        if self.total_heads % self.world_size != 0 or self.head_dim % 8 != 0:
            raise ValueError("DCP total_heads must be divisible by world_size and head_dim by 8")

    @property
    def heads_per_rank(self) -> int:
        return self.total_heads // self.world_size

    def layer_sink(self, layer: int) -> torch.Tensor:
        return self.layer_sinks[layer]


def shifted_attention_sink(sink: torch.Tensor, world_size: int) -> torch.Tensor:
    """Return ``sink - ln(world_size)`` in FP32 so summing ``W`` shards folds ``exp(sink)`` once."""
    if type(world_size) is not int or world_size < 1:
        raise ValueError(f"world_size must be a positive integer, got {world_size!r}")
    if world_size == 1:
        return sink.float().contiguous()
    return (sink.float() - math.log(float(world_size))).contiguous()


def sharded_local_geometry(
    positions: torch.Tensor,
    live: torch.Tensor,
    *,
    ratio: int,
    rank_index: torch.Tensor,
    world_size: int,
    page_tokens: int = PAGE_TOKENS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute rank-local record count, local page-table column, and page ownership mask.

    Global page ``lp = pos // page_tokens`` belongs to ``owner = lp % world_size`` at
    local page-table column ``local_lp = lp // world_size``.
    """
    if ratio not in (1, 2):
        raise ValueError(f"DeepSeek V4.1 compression ratio must be 1 or 2, got {ratio!r}")
    if page_tokens <= 0 or page_tokens % ratio != 0:
        raise ValueError(f"page_tokens ({page_tokens}) must be a positive multiple of ratio ({ratio})")
    page_records = page_tokens // ratio
    global_page = positions // page_tokens
    is_owner = live & ((global_page % world_size) == rank_index)
    local_page_col = global_page // world_size

    total_tokens = positions + 1
    num_full_pages = total_tokens // page_tokens
    rem_tokens = total_tokens % page_tokens
    owned_full_pages = (num_full_pages // world_size) + ((num_full_pages % world_size) > rank_index).long()
    tail_tokens = torch.where((num_full_pages % world_size) == rank_index, rem_tokens, 0)
    local_lengths = torch.where(
        live,
        owned_full_pages * page_records + tail_tokens // ratio,
        0,
    ).to(torch.int32)
    return local_lengths, local_page_col, is_owner


def sharded_swa_lengths(window_lengths: torch.Tensor, rank_index: torch.Tensor) -> torch.Tensor:
    """Keep SWA window tokens active only on Rank 0 so SWA is counted exactly once across DCP ranks."""
    return torch.where(rank_index == 0, window_lengths, 0).to(window_lengths.dtype)


@triton.jit
def _orderable(scores):
    bits = scores.to(tl.int32, bitcast=True)
    bits = tl.where(bits == -2147483648, 0, bits)
    return tl.where(bits < 0, bits ^ 2147483647, bits)


@triton.jit
def _pack_top512_kernel(
    Indices, Scores, Packed, Rank,
    WORLD: tl.constexpr, PAGE_RECORDS: tl.constexpr, TOPK: tl.constexpr,
):
    """Pack bit-exact ``(fp32_score_bits, int32_global_rec)`` pairs for PCIe AllGather."""
    row = tl.program_id(0).to(tl.int64)
    rank = tl.load(Rank).to(tl.int64)
    idx = tl.arange(0, TOPK).to(tl.int64)
    local_rec = tl.load(Indices + row * TOPK + idx).to(tl.int64)
    score = tl.load(Scores + row * TOPK + idx).to(tl.float32)
    valid = (local_rec >= 0) & (score == score)
    local_page = local_rec // PAGE_RECORDS
    off = local_rec % PAGE_RECORDS
    global_rec = tl.where(valid, (local_page * WORLD + rank) * PAGE_RECORDS + off, -1).to(tl.int32)
    score_clean = tl.where(valid, score, -float("inf")).to(tl.float32)
    score_bits = score_clean.to(tl.int32, bitcast=True)
    dst = Packed + row * (TOPK * 2) + idx * 2
    tl.store(dst, score_bits)
    tl.store(dst + 1, global_rec)


@triton.jit
def _merge_filter_local_top512_kernel(
    Gathered, Selected, Counts, Rank,
    WORLD: tl.constexpr, PAGE_RECORDS: tl.constexpr,
    CANDIDATES: tl.constexpr, TOPK: tl.constexpr,
):
    """Merge ``W * TOPK`` global candidates, keep global top-``TOPK``, filter and compact this rank's winners."""
    row = tl.program_id(0).to(tl.int64)
    rank = tl.load(Rank).to(tl.int64)
    idx = tl.arange(0, CANDIDATES).to(tl.int64)
    base = row * (CANDIDATES * 2)
    score = tl.load(Gathered + base + idx * 2).to(tl.float32, bitcast=True)
    global_rec = tl.load(Gathered + base + idx * 2 + 1).to(tl.int64)
    valid_in = (global_rec >= 0) & (score == score)
    keys = tl.where(
        valid_in,
        (_orderable(score).to(tl.int64) << 32) | (2147483647 - global_rec),
        -9223372036854775808,
    )
    keys = tl.sort(keys, descending=True)
    pos = tl.arange(0, CANDIDATES)
    in_topk = (pos < TOPK) & (keys != -9223372036854775808)
    win_global = 2147483647 - (keys & 4294967295)
    win_page = win_global // PAGE_RECORDS
    win_off = win_global % PAGE_RECORDS
    is_local = in_topk & ((win_page % WORLD) == rank)
    local_rec = (win_page // WORLD) * PAGE_RECORDS + win_off
    dst_slot = tl.cumsum(is_local.to(tl.int32), 0) - 1
    local_count = tl.sum(is_local.to(tl.int32), 0)
    safe_slot = tl.where(is_local, dst_slot, 0)
    tl.store(Selected + row * TOPK + safe_slot, local_rec.to(tl.int32), mask=is_local & (dst_slot < TOPK))
    tl.store(Selected + row * TOPK + pos, tl.full(keys.shape, -1, tl.int32), mask=(pos >= local_count) & (pos < TOPK))
    tl.store(Counts + row, local_count)


def pack_top512_candidates(
    indices: torch.Tensor,
    scores: torch.Tensor,
    rank_index: torch.Tensor,
    *,
    world_size: int,
    page_records: int,
) -> torch.Tensor:
    """Pack ``[rows, 512]`` local indices and FP32 scores into ``[rows, 2048]`` BF16 for PCIe AllGather."""
    rows, topk = int(indices.shape[0]), int(indices.shape[1])
    if topk != DCP_TOPK:
        raise ValueError(f"DCP candidate packing expects topk={DCP_TOPK}, got {topk}")
    packed_i32 = torch.empty((rows, topk * 2), dtype=torch.int32, device=indices.device)
    if indices.is_cuda:
        torch.library.wrap_triton(_pack_top512_kernel)[(rows,)](
            indices,
            scores,
            packed_i32,
            rank_index,
            WORLD=world_size,
            PAGE_RECORDS=page_records,
            TOPK=topk,
            num_warps=4,
        )
    else:
        rank = int(rank_index.item())
        local_rec = indices.to(torch.int64)
        valid = (local_rec >= 0) & (~torch.isnan(scores))
        local_page = local_rec // page_records
        off = local_rec % page_records
        global_rec = torch.where(valid, (local_page * world_size + rank) * page_records + off, -1).to(torch.int32)
        score_clean = torch.where(valid, scores.to(torch.float32), float("-inf"))
        packed_i32[:, 0::2] = score_clean.view(torch.int32)
        packed_i32[:, 1::2] = global_rec
    return packed_i32.view(torch.bfloat16)


def merge_filter_local_top512(
    gathered_bf16: torch.Tensor,
    rank_index: torch.Tensor,
    *,
    world_size: int,
    page_records: int,
    topk: int = DCP_TOPK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select global top-``topk`` across gathered ranks and compact this rank's local record IDs."""
    rows = int(gathered_bf16.shape[0])
    candidates = world_size * topk
    gathered_i32 = gathered_bf16.view(torch.int32).view(rows, candidates * 2)
    selected = torch.empty((rows, topk), dtype=torch.int32, device=gathered_bf16.device)
    counts = torch.empty((rows,), dtype=torch.int32, device=gathered_bf16.device)
    if gathered_bf16.is_cuda:
        torch.library.wrap_triton(_merge_filter_local_top512_kernel)[(rows,)](
            gathered_i32,
            selected,
            counts,
            rank_index,
            WORLD=world_size,
            PAGE_RECORDS=page_records,
            CANDIDATES=candidates,
            TOPK=topk,
            num_warps=16 if candidates >= 2048 else 8,
        )
        return selected, counts

    rank = int(rank_index.item())
    selected.fill_(-1)
    counts.zero_()
    scores_all = gathered_i32[:, 0::2].view(torch.float32)
    ids_all = gathered_i32[:, 1::2].to(torch.int64)
    for r in range(rows):
        sc_row = scores_all[r]
        id_row = ids_all[r]
        valid = (id_row >= 0) & (~torch.isnan(sc_row))
        valid_ids = id_row[valid].tolist()
        valid_scores = sc_row[valid].tolist()
        pairs = sorted(zip(valid_scores, valid_ids), key=lambda item: (-item[0], item[1]))[:topk]
        local_hits = []
        for _, gid in pairs:
            gpage = gid // page_records
            if gpage % world_size == rank:
                local_hits.append((gpage // world_size) * page_records + (gid % page_records))
        if local_hits:
            selected[r, : len(local_hits)] = torch.tensor(local_hits, dtype=torch.int32)
            counts[r] = len(local_hits)
    return selected, counts


class PreparedDcpTopKMerge:
    """Prepared global top-512 candidate gather and rank-local filter for DCP sharded-KV decode."""

    def __init__(
        self,
        rows: int,
        *,
        dcp_decode: DcpDecodeContext,
        page_records: int,
        session,
        name: str,
        device: torch.device,
        examples=None,
    ) -> None:
        if rows <= 0 or rows > dcp_decode.max_tokens:
            raise ValueError(
                f"PreparedDcpTopKMerge rows ({rows}) must be in 1..={dcp_decode.max_tokens}"
            )
        self.world_size = int(dcp_decode.world_size)
        self.page_records = int(page_records)
        self.rank_index = dcp_decode.rank_index
        send_buf = declaration_tensor(
            examples,
            "dcp_decode.cand_send",
            (rows, DCP_CANDIDATE_BF16_COLS),
            torch.bfloat16,
            device,
        )
        recv_buf = declaration_tensor(
            examples,
            "dcp_decode.cand_recv",
            (rows, DCP_CANDIDATE_BF16_COLS * self.world_size),
            torch.bfloat16,
            device,
        )
        self.gather = PreparedAllGather(
            send_buf,
            recv_buf,
            runtime=dcp_decode.candidate_exchange,
            session=session,
            coordinator=dcp_decode.coordinator,
            name=f"{name}.dcp_topk_gather",
        )

    def functional(self, *, session):
        self.gather.functional(session=session)
        return self

    def __call__(self, local_indices: torch.Tensor, local_scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        packed = pack_top512_candidates(
            local_indices,
            local_scores,
            self.rank_index,
            world_size=self.world_size,
            page_records=self.page_records,
        )
        gathered = self.gather(packed)
        return merge_filter_local_top512(
            gathered,
            self.rank_index,
            world_size=self.world_size,
            page_records=self.page_records,
        )

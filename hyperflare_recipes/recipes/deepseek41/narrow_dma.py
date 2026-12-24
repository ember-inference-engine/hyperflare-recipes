# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Block-scaled narrow TP prefill reduction over the existing PCIe DMA channel."""

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import (
    ConcurrentAllToAll,
    ConcurrentGatherShards,
    PreparedAllToAll,
    PreparedGatherShards,
)


@triton.jit
def _store_blocks(Wire, row, tile, x, H: tl.constexpr, BLOCK: tl.constexpr):
    # One row: H native E4M3 bytes followed by H/32 UE8M0 bytes.
    groups: tl.constexpr = BLOCK // 32
    maximum = tl.max(tl.abs(x), axis=1)
    ratio = tl.where(maximum > 0, maximum / 448.0, 1.0)
    exponent = tl.clamp(tl.ceil(tl.log2(ratio)), -126.0, 127.0)
    # Keep the multiplier normal even at the top UE8M0 exponent.
    inv = tl.exp2(tl.maximum(-exponent, -126.0))
    scaled = x * inv[:, None] * tl.where(exponent == 127.0, 0.5, 1.0)[:, None]
    q = tl.clamp(scaled, -448.0, 448.0).to(tl.float8e4nv)
    base = Wire + row * (H + H // 32)
    tl.store(
        base + tile * BLOCK + tl.arange(0, BLOCK),
        tl.reshape(q.to(tl.uint8, bitcast=True), (BLOCK,)),
    )
    tl.store(base + H + tile * groups + tl.arange(0, groups), (exponent + 127).to(tl.uint8))


@triton.jit
def _load_blocks(Wire, row, tile, H: tl.constexpr, BLOCK: tl.constexpr):
    groups: tl.constexpr = BLOCK // 32
    base = Wire + row * (H + H // 32)
    raw = tl.load(base + tile * BLOCK + tl.arange(0, BLOCK))
    scales = tl.load(base + H + tile * groups + tl.arange(0, groups))
    values = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    return tl.reshape(values, (groups, 32)) * tl.exp2(scales.to(tl.float32) - 127.0)[:, None]


@triton.jit
def _pack(Source, Wire, H: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    x = tl.load(Source + row * H + tile * BLOCK + tl.arange(0, BLOCK)).to(tl.float32)
    _store_blocks(Wire, row, tile, tl.reshape(x, (BLOCK // 32, 32)), H, BLOCK)


@triton.jit
def _reduce_pack(
    Received,
    Shard,
    ROWS: tl.constexpr,
    WORLD: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    total = tl.zeros((BLOCK // 32, 32), tl.float32)
    for peer in tl.static_range(WORLD):
        total += _load_blocks(Received, peer * ROWS + row, tile, H, BLOCK)
    _store_blocks(Shard, row, tile, total, H, BLOCK)


@triton.jit
def _unpack(Wire, Output, H: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    x = _load_blocks(Wire, row, tile, H, BLOCK)
    tl.store(Output + row * H + tile * BLOCK + tl.arange(0, BLOCK), tl.reshape(x, (BLOCK,)))


class PreparedMXFP8Reduce:
    """Exchange contiguous row shards, reduce at the owner, then replicate its packed sum."""

    def __init__(self, source, output, *, runtime, session, coordinator, name):
        rows, hidden = source.shape
        world = runtime.world_size
        if rows % world != 0:
            raise ValueError(f"PreparedMXFP8Reduce requires rows ({rows}) divisible by world_size ({world})")
        if hidden % 512 != 0:
            raise ValueError(f"PreparedMXFP8Reduce requires hidden ({hidden}) divisible by 512")
        # Use BF16 only as an opaque aligned carrier for the gather surface.
        # The declaration views borrow existing scratch; functional replay owns its tensors.
        self.rows = rows // world
        self.hidden = hidden
        self.world = world
        self.words = (hidden + hidden // 32) // 2
        shape = (world, self.rows, self.words)
        send = source.view(-1)[: rows * self.words].view(shape)
        receive = output.view(-1)[: rows * self.words].view(shape)
        self.exchange = PreparedAllToAll(
            send,
            receive,
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".exchange",
        )
        self.gather = PreparedGatherShards(
            send[0],
            receive.view(rows, self.words),
            runtime=runtime,
            session=session,
            coordinator=coordinator,
            name=name + ".gather",
        )


@torch.library.custom_op("flare::narrow_dma_owner_sum", mutates_args=("shard",))
def _enqueue_owner_sum(received: torch.Tensor, shard: torch.Tensor, hidden: int, stream: int) -> None:
    # The preceding exchange already runs on this auxiliary stream. The main-stream
    # handoff protects prior uses of the newly allocated shard storage.
    aux = torch.cuda.ExternalStream(stream, device=received.device)
    aux.wait_stream(torch.cuda.current_stream(received.device))
    with torch.cuda.stream(aux):
        world, rows, _ = received.shape
        _reduce_pack[(rows, hidden // 512)](
            received.view(torch.uint8),
            shard.view(torch.uint8),
            rows,
            world,
            hidden,
            512,
            num_warps=4,
        )


@_enqueue_owner_sum.register_fake
def _fake_enqueue_owner_sum(received, shard, hidden, stream):
    pass


class ConcurrentMXFP8Reduce:
    """Queue exchange, owner sum, and gather on one auxiliary stream with one final join."""

    def __init__(self, prepared, *, workspace, session, parallel_plans):
        self.prepared = prepared
        self.reduce = prepared.exchange
        plans = tuple(parallel_plans)
        self.exchange = ConcurrentAllToAll(
            self.reduce,
            workspace=workspace,
            session=session,
            parallel_plans=plans,
        )
        self.gather = ConcurrentGatherShards(
            prepared.gather,
            workspace=workspace,
            session=session,
            parallel_plans=plans,
        )

    def functional(self, *, session):
        self.exchange.functional(session=session)
        self.gather.functional(session=session)
        return self

    def start(self, source, *, dependencies=()):
        p = self.prepared
        wire = torch.empty((p.world, p.rows, p.words), dtype=torch.bfloat16, device=source.device)
        torch.library.wrap_triton(_pack)[(p.world * p.rows, p.hidden // 512)](
            source, wire.view(torch.uint8), p.hidden, 512, num_warps=4
        )
        exchange = self.exchange.start(wire, dependencies=dependencies, clone=False)
        shard = torch.empty((p.rows, p.words), dtype=torch.bfloat16, device=source.device)
        _enqueue_owner_sum(exchange.output, shard, p.hidden, self.exchange.stream_handle)
        # The gather's join retains both exchange buffers as well as the
        # gather input/output. No main-stream read or clone before that join.
        return self.gather.start(
            shard,
            clone=False,
            dependencies=(*exchange.dependencies, exchange.source, exchange.output),
        )

    def finish(self, pending, dependency):
        p = self.prepared
        gathered = self.gather.finish(pending, dependency)
        output = torch.empty((p.world * p.rows, p.hidden), dtype=torch.bfloat16, device=gathered.device)
        torch.library.wrap_triton(_unpack)[(p.world * p.rows, p.hidden // 512)](
            gathered.view(torch.uint8), output, p.hidden, 512, num_warps=4
        )
        return output

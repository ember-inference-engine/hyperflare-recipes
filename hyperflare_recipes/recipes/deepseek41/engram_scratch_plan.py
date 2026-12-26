# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA Corporation
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib planning for the Engram scratch ``gathered`` declaration.

``PreparedEngram`` only needs the full 6144-column staging buffer when its lookup
is not compact or when it chooses the full-vocabulary all-gather projection.  The
decoder scratch allocates that buffer eagerly for every graph, so this planner
matches the production consumer decision without importing torch/triton.

When the full-width buffer is not needed, the Engram scratch still declares a
zero-width ``(tokens, 0)`` ``gathered`` role through ``buffers.zeros`` so the
shared declaration examples retain the positional keys ``.0/.1/.2/.3/.4`` for
mask, gathered, local, partial, and projected.  Only the bytes are saved, not the
declaration role.
"""


def tables_compact_lookup(tables, world: int) -> bool:
    """Return whether every staged Engram layer uses the rank-local compact lookup."""
    if type(world) is not int or world <= 1 or 24 % world:
        return False
    shard = getattr(tables, "shard", None)
    table_world = getattr(shard, "world_size", 1)
    if type(table_world) is not int or table_world != world:
        return False
    inputs = getattr(tables, "inputs", None)
    if not inputs:
        return False
    expected = 24 // world
    widths = []
    for inputs_for_layer in inputs.values():
        hashes = getattr(inputs_for_layer, "hashes", None)
        shape = getattr(hashes, "shape", None)
        if shape is None or len(shape) < 2:
            return False
        widths.append(int(shape[1]))
    return bool(widths) and all(width == expected for width in widths)


def engram_scratch_needs_gathered(
    *,
    world: int,
    compact_lookup: bool,
    has_projection_full: bool,
    max_tokens: int,
    runtime_is_dma: bool,
    row_shard_prefill: bool,
    row_shard_surfaces: bool,
) -> bool:
    """Mirror ``PreparedEngram``'s decision to allocate the full-width buffer.

    ``EngramScratch.allocate(..., needs_gathered=False)`` declares a zero-width
    ``gathered`` buffer only for sharded graphs to preserve key alignment while
    avoiding the 6144-column allocation.  ``PreparedEngram`` computes
    ``needs_gathered = (not compact_lookup) or use_all_gather`` where
    ``use_all_gather`` requires a sharded compact lookup, ``projection_full``,
    at least 512 tokens, and either a DMA runtime or a row-sharded RoCE surface.
    """
    if type(world) is not int or world <= 1 or not compact_lookup:
        return True
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    use_all_gather = bool(
        has_projection_full
        and max_tokens >= 512
        and (runtime_is_dma or (row_shard_prefill and row_shard_surfaces))
    )
    return use_all_gather


def engram_scratch_needs_gathered_for(
    *,
    weights,
    tables,
    world: int,
    max_tokens: int,
    runtime_is_dma: bool,
    row_shard_prefill: bool,
    row_shard_surfaces: bool,
) -> bool:
    """Compose weight/table inspection with :func:`engram_scratch_needs_gathered`.

    The planner is intentionally conservative when a graph can choose between
    multiple runtimes: the caller passes the union of their DMA/RoCE properties,
    so a ``False`` plan always implies the consumer's condition is also ``False``.
    """
    engram_layers = tuple(
        layer.engram for layer in getattr(weights, "layers", ())
        if getattr(layer, "engram", None) is not None
    )
    has_projection_full = any("projection_full" in layer for layer in engram_layers)
    return engram_scratch_needs_gathered(
        world=world,
        compact_lookup=tables_compact_lookup(tables, world),
        has_projection_full=has_projection_full,
        max_tokens=max_tokens,
        runtime_is_dma=runtime_is_dma,
        row_shard_prefill=row_shard_prefill,
        row_shard_surfaces=row_shard_surfaces,
    )

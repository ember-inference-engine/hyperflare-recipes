# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-initialized main-path speculative stream buffers for export zero ranges.

``prepare_rank`` allocates the shared ``SpeculativeRngState`` (two ``int64[slots]``
zero tensors: ``generation`` and ``target_offset``) plus the proposal
``generation`` and ``offset`` zero tensors alongside the wide
``SpeculativePreparation``. Narrow and DCP catalogs reuse those same four tensors
via ``rng=speculation.rng``, ``generation=speculation.generation`` and
``offset=speculation.offset``. They are initialized to zero and remain part of
the prepared snapshot resources, so they belong in ``disposable`` for
``storage_ranges(disposable) -> export_zero_ranges`` just like the reference-rank
path.
"""


def main_speculation_zero_initialized_tensors(rng, generation, offset):
    """Return the four main-path speculative zero buffers (fail closed if partial)."""
    if rng is None and generation is None and offset is None:
        return ()
    if rng is None or generation is None or offset is None:
        raise ValueError(
            "main speculative RNG generation, target_offset, generation and offset "
            "must be allocated together"
        )
    rng_generation = getattr(rng, "generation", None)
    rng_target_offset = getattr(rng, "target_offset", None)
    if rng_generation is None or rng_target_offset is None:
        raise ValueError(
            "main speculative RNG state must expose generation and target_offset tensors"
        )
    return (rng.generation, rng.target_offset, generation, offset)


def main_speculation_zero_bytes(capacity: int) -> int:
    """Exact stored-zero bytes for the four ``int64[capacity]`` main-path buffers."""
    if type(capacity) is not int or capacity < 1:
        raise ValueError(f"speculative capacity must be a positive integer, got {capacity!r}")
    return 4 * capacity * 8

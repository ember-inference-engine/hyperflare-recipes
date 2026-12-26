# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Select main-rank Engram export buffers that are safe to mark zero-initialized.

``Tables.buffers()`` exposes, for each Engram layer, FP8 weights, E8M0 scales,
``-1`` hash-id sentinels, host-mapped request/prefetch mailboxes, and readiness
timestamps. Only ``engram_<layer>_hashes`` is initialized with a nonzero
sentinel. Export zero ranges may omit the zero-initialized buffers, but keeping
the sentinel hash-id buffers stored preserves the ``-1`` invalid-row marker.
"""

from __future__ import annotations


def main_engram_hash_sentinel_buffers(layer_ids):
    """Return the exact ``engram_<layer>_hashes`` sentinel buffer names."""
    names = set()
    for layer in layer_ids:
        names.add(f"engram_{layer}_hashes")
    return frozenset(names)


def main_engram_zero_buffers(buffers, layer_ids):
    """Copy ``buffers`` without the persistent ``-1`` hash sentinel entries.

    The filter requires every expected hash sentinel entry to be present, so a
    missing or renamed buffer fails closed instead of silently zero-ranging the
    sentinel. All other entries retain the existing zero-range treatment.
    """
    if not hasattr(buffers, "items"):
        raise TypeError("main Engram buffers must be a mapping")
    sentinels = main_engram_hash_sentinel_buffers(layer_ids)
    missing = sentinels.difference(buffers)
    if missing:
        raise ValueError(f"missing main Engram hash sentinel buffers: {sorted(missing)}")
    return {name: tensor for name, tensor in buffers.items() if name not in sentinels}

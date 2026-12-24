# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Lifetime-backed decoder scratch declarations for DeepSeek V4.1.

Five identically shaped decoder scratch declaration roles are reused in strictly
sequential phases of every decoder layer:

* ``scratch.embedding`` is written and copied into the layer-0 residual before
  any decoder layer runs; it is never read again (head and prompt-scoring
  setup only read its shape/dtype/device).
* ``attention_hc.normalized`` is written by the attention mHC pre/post-pre and
  read by attention; it is dead before attention finishes and writes
  ``scratch.attention_output``.
* ``ffn_hc.normalized`` is written by the FFN mHC after attention and read by
  the router/shared/routed MLP; it is dead before MLP/post writes
  ``scratch.mlp_output``.
* ``scratch.mlp_output`` is consumed by the next layer's pre/mHC (or post)
  before that next layer writes ``scratch.attention_output`` again.

Consequently two physical declarations are sufficient instead of five:
``scratch.embedding`` backs ``{scratch.embedding, attention_hc.normalized,
ffn_hc.normalized}`` and ``scratch.attention_output`` backs
``{scratch.attention_output, scratch.mlp_output}``. Shapes, dtypes, strides,
row slicing, and arithmetic are unchanged. This module is pure stdlib so the
byte plan and declaration-key rehoming can be tested without torch.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

# Backing declaration role -> additional decoder scratch fields that alias it.
LIFETIME_SLAB_GROUPS = (
    ("scratch.embedding", ("attention_hc.normalized", "ffn_hc.normalized")),
    ("scratch.attention_output", ("scratch.mlp_output",)),
)

# v0.4.0 C=1024 DP4-EP4 interleaved-KV page geometry (pool.page_bytes(4096, 5120)).
INTERLEAVED_KV_PAGE_BYTES = 113_920


@dataclass(frozen=True)
class LifetimeSlabPlan:
    tokens: int
    hidden_size: int
    dtype_itemsize: int
    role_count: int
    slab_count: int
    role_bytes: int
    separate_bytes: int
    slab_bytes: int
    saved_bytes: int

    def kv_page_equivalents(self, page_bytes: int = INTERLEAVED_KV_PAGE_BYTES) -> int:
        return kv_page_equivalents(self.saved_bytes, page_bytes)


def _positive_int(name: str, value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def plan_scratch_lifetime(
    tokens: int,
    *,
    hidden_size: int = 5120,
    dtype_itemsize: int = 2,
) -> LifetimeSlabPlan:
    """Return exact separate-vs-slab declaration bytes for `tokens` rows."""
    tokens = _positive_int("tokens", tokens)
    hidden_size = _positive_int("hidden_size", hidden_size)
    dtype_itemsize = _positive_int("dtype_itemsize", dtype_itemsize)
    role_count = len(LIFETIME_SLAB_GROUPS) + sum(len(extra) for _, extra in LIFETIME_SLAB_GROUPS)
    slab_count = len(LIFETIME_SLAB_GROUPS)
    role_bytes = tokens * hidden_size * dtype_itemsize
    return LifetimeSlabPlan(
        tokens=tokens,
        hidden_size=hidden_size,
        dtype_itemsize=dtype_itemsize,
        role_count=role_count,
        slab_count=slab_count,
        role_bytes=role_bytes,
        separate_bytes=role_count * role_bytes,
        slab_bytes=slab_count * role_bytes,
        saved_bytes=(role_count - slab_count) * role_bytes,
    )


def kv_page_equivalents(saved_bytes: int, page_bytes: int = INTERLEAVED_KV_PAGE_BYTES) -> int:
    """Return full `page_bytes` KV-page arithmetic equivalents for a byte saving."""
    if type(saved_bytes) is not int or saved_bytes < 0:
        raise ValueError(f"saved_bytes must be a nonnegative integer, got {saved_bytes!r}")
    page_bytes = _positive_int("page_bytes", page_bytes)
    return saved_bytes // page_bytes


def _tensor_like(value) -> bool:
    return (
        hasattr(value, "shape")
        and hasattr(value, "dtype")
        and hasattr(value, "device")
        and callable(getattr(value, "untyped_storage", None))
        and callable(getattr(value, "data_ptr", None))
    )


def _storage_identity(tensor):
    storage = tensor.untyped_storage()
    key = getattr(storage, "_cdata", None)
    if key is None:
        key = getattr(storage, "data_ptr", None)
        key = key() if callable(key) else key
    return key, tensor.data_ptr()


def alias_scratch_lifetime_slabs(
    *,
    tokens: int,
    hidden_size: int,
    examples,
    embedding,
    attention_output,
    mlp_output,
    attention_hc,
    ffn_hc,
):
    """Rehome normalized/mlp-output declaration roles onto the two backing roles.

    Returns ``(embedding, attention_output, mlp_output, attention_hc, ffn_hc)``.
    Non-tensor declaration placeholders (for example in lightweight unit tests
    that stub ``declaration_tensor``) are returned unchanged. Real tensors with
    a mismatched shape, dtype, or device fail closed.
    """
    values = (embedding, attention_output, mlp_output, attention_hc.normalized, ffn_hc.normalized)
    if not all(_tensor_like(value) for value in values):
        return embedding, attention_output, mlp_output, attention_hc, ffn_hc
    expected_shape = (tokens, hidden_size)
    if any(tuple(value.shape) != expected_shape for value in values):
        raise ValueError(
            f"lifetime-slab scratch roles require identical shape {expected_shape}, "
            f"got {[tuple(value.shape) for value in values]}"
        )
    if any(value.dtype != embedding.dtype for value in values):
        raise ValueError("lifetime-slab scratch roles require identical dtypes")
    if any(value.device != embedding.device for value in values):
        raise ValueError("lifetime-slab scratch roles require identical devices")
    if examples is not None and not isinstance(examples, Mapping):
        raise TypeError("scratch declaration examples must be a mapping or None")

    old_roles = (attention_hc.normalized, ffn_hc.normalized, mlp_output)
    protected = {_storage_identity(embedding), _storage_identity(attention_output)}
    stale = {_storage_identity(value) for value in old_roles} - protected
    if examples is not None and stale:
        for key in list(examples):
            value = examples[key]
            if _tensor_like(value) and _storage_identity(value) in stale:
                del examples[key]

    attention_hc = replace(attention_hc, normalized=embedding)
    ffn_hc = replace(ffn_hc, normalized=embedding)
    mlp_output = attention_output
    return embedding, attention_output, mlp_output, attention_hc, ffn_hc

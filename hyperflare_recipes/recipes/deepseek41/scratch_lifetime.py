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
``{scratch.attention_output, scratch.mlp_output}``. Separately,
``scratch.hidden`` is a declaration-only role (runtime forwards pass fresh
hidden tensors) that reuses ``scratch.embedding[:samples]`` whenever
``samples <= tokens``. ``scratch.embedding`` is disjoint from
``scratch.attention_output``, which the draft head template may also reuse as
its output template. Shapes, dtypes, strides, row slicing, and arithmetic are
unchanged. This module is pure stdlib so the byte plan and declaration-key
rehoming can be tested without torch.

DP-EP decoder catalogs disable pipelined FFN and row-sharded collectives for
every layer, write routed-expert output through ``dp_ep.routed``, and set
``mlp_reduce = None``. Their plain ``scratch.routed`` and
``scratch.mlp_partial`` declarations are therefore graph-unreferenced and can
share the existing ``scratch.embedding`` backing slab without adding storage.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

# Backing declaration role -> additional decoder scratch fields that alias it.
LIFETIME_SLAB_GROUPS = (
    ("scratch.embedding", ("attention_hc.normalized", "ffn_hc.normalized")),
    ("scratch.attention_output", ("scratch.mlp_output",)),
)

# Decoder declaration roles with no DP-EP graph readers or writers.
DP_EP_DEAD_SCRATCH_ROLES = ("scratch.routed", "scratch.mlp_partial")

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


@dataclass(frozen=True)
class DpEpDeadScratchPlan:
    tokens: int
    hidden_size: int
    dtype_itemsize: int
    role_count: int
    role_bytes: int
    saved_bytes: int

    def kv_page_equivalents(self, page_bytes: int = INTERLEAVED_KV_PAGE_BYTES) -> int:
        return kv_page_equivalents(self.saved_bytes, page_bytes)


@dataclass(frozen=True)
class HiddenDeclarationPlan:
    """Exact separate-vs-aliased declaration bytes for ``scratch.hidden``."""

    tokens: int
    samples: int
    hidden_size: int
    dtype_itemsize: int
    aliased: bool
    role_bytes: int
    saved_bytes: int

    def kv_page_equivalents(self, page_bytes: int = INTERLEAVED_KV_PAGE_BYTES) -> int:
        return kv_page_equivalents(self.saved_bytes, page_bytes)


def _positive_int(name: str, value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _nonnegative_int(name: str, value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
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


def plan_dp_ep_dead_scratch(
    tokens: int,
    *,
    hidden_size: int = 5120,
    dtype_itemsize: int = 2,
) -> DpEpDeadScratchPlan:
    """Return exact declaration bytes removed by DP-EP dead-role aliasing."""
    tokens = _positive_int("tokens", tokens)
    hidden_size = _positive_int("hidden_size", hidden_size)
    dtype_itemsize = _positive_int("dtype_itemsize", dtype_itemsize)
    role_bytes = tokens * hidden_size * dtype_itemsize
    role_count = len(DP_EP_DEAD_SCRATCH_ROLES)
    return DpEpDeadScratchPlan(
        tokens=tokens,
        hidden_size=hidden_size,
        dtype_itemsize=dtype_itemsize,
        role_count=role_count,
        role_bytes=role_bytes,
        saved_bytes=role_count * role_bytes,
    )


def plan_decoder_hidden_declaration(
    tokens: int,
    samples: int,
    *,
    hidden_size: int = 5120,
    dtype_itemsize: int = 2,
) -> HiddenDeclarationPlan:
    """Return exact declaration bytes for ``scratch.hidden`` at ``(samples, hidden_size)``.

    ``scratch.hidden`` is declaration-only at runtime: ``_prepare_head`` reads its row
    capacity to choose ``compact_head`` and slices ``[:head_rows]``, and the draft/DFly2
    norm/projection declarations use it as a planning source. When ``samples <= tokens``
    the declaration is an alias view of ``scratch.embedding[:samples]`` (the existing
    ``(tokens, hidden_size)`` BF16 lifetime slab already shared with the mHC normalized
    declarations), so it adds zero bytes. ``scratch.embedding`` is deliberately disjoint
    from ``scratch.attention_output`` so the draft head's output template can reuse
    ``attention_output`` without overlapping the normalization source in eager prepare.
    When ``samples > tokens`` (packed verification expands logical sample rows beyond
    physical tokens) it keeps a separate declaration.
    """
    tokens = _positive_int("tokens", tokens)
    samples = _nonnegative_int("samples", samples)
    hidden_size = _positive_int("hidden_size", hidden_size)
    dtype_itemsize = _positive_int("dtype_itemsize", dtype_itemsize)
    role_bytes = samples * hidden_size * dtype_itemsize
    aliased = samples <= tokens
    return HiddenDeclarationPlan(
        tokens=tokens,
        samples=samples,
        hidden_size=hidden_size,
        dtype_itemsize=dtype_itemsize,
        aliased=aliased,
        role_bytes=role_bytes,
        saved_bytes=role_bytes if aliased else 0,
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


def alias_dp_ep_dead_scratch_slabs(
    *,
    tokens: int,
    hidden_size: int,
    examples,
    embedding,
    routed,
    mlp_partial,
):
    """Rehome DP-EP-dead routed and MLP-partial declarations onto ``embedding``.

    Returns ``(embedding, routed, mlp_partial)`` with all three roles sharing
    the ``embedding`` storage. Call only for DP-EP catalogs, where every layer
    uses ``dp_ep.routed`` and sets ``mlp_reduce = None``; narrow/DCP
    ``ep_local_only`` layers still read and write these roles. Production
    callers pass ``embedding`` for ``routed``/``mlp_partial`` as well, so no
    dedicated declaration slab is ever allocated; any stale
    ``scratch.routed``/``scratch.mlp_partial`` keys already in ``examples`` are
    removed by role name. Non-tensor declaration placeholders are returned
    unchanged, and real tensors with a mismatched shape, dtype, or device fail
    closed before stale keys are deleted.
    """
    values = (embedding, routed, mlp_partial)
    if not all(_tensor_like(value) for value in values):
        return embedding, routed, mlp_partial
    expected_shape = (tokens, hidden_size)
    if any(tuple(value.shape) != expected_shape for value in values):
        raise ValueError(
            f"DP-EP dead scratch roles require identical shape {expected_shape}, "
            f"got {[tuple(value.shape) for value in values]}"
        )
    if any(value.dtype != embedding.dtype for value in values):
        raise ValueError("DP-EP dead scratch roles require identical dtypes")
    if any(value.device != embedding.device for value in values):
        raise ValueError("DP-EP dead scratch roles require identical devices")
    if examples is not None and not isinstance(examples, Mapping):
        raise TypeError("scratch declaration examples must be a mapping or None")

    if examples is not None:
        for key in list(examples):
            if (
                isinstance(key, tuple)
                and key
                and key[0] in DP_EP_DEAD_SCRATCH_ROLES
            ):
                del examples[key]
    return embedding, embedding, embedding


def alias_decoder_hidden_declaration(
    *,
    tokens: int,
    hidden_size: int,
    samples: int,
    examples,
    embedding,
    dtype,
    allocate_hidden,
):
    """Return ``scratch.hidden`` as a declaration view over ``scratch.embedding``.

    ``scratch.hidden`` is never a runtime decoder buffer: the forward computes a fresh
    ``hidden`` tensor from ``_normalized_head`` and passes that dynamic tensor to the
    vocabulary projection; declaration consumers only inspect shape/dtype/device and
    slice ``[:head_rows]``. ``scratch.embedding`` already supplies a
    ``(tokens, hidden_size)`` BF16 lifetime slab disjoint from ``attention_output``
    (which the draft head output template may also reuse), so when ``samples <= tokens``
    the hidden declaration is the contiguous row slice ``embedding[:samples]``: same
    shape, dtype, device, strides and arithmetic, zero additional bytes. Keeping
    source ``scratch.hidden`` and draft output ``head_hidden`` on disjoint slabs avoids
    the eager grouped-RMSNorm overlap rejection. When ``samples > tokens`` fall back to
    ``allocate_hidden()``. Non-tensor declaration placeholders also fall back for
    lightweight unit tests. Stale ``scratch.hidden`` declaration keys not backed by the
    live embedding slab are removed so a previous separate backing cannot be pinned by
    the examples mapping.
    """
    if examples is not None and not isinstance(examples, Mapping):
        raise TypeError("scratch declaration examples must be a mapping or None")
    if not callable(allocate_hidden):
        raise TypeError("allocate_hidden must be callable")
    plan_decoder_hidden_declaration(tokens, samples, hidden_size=hidden_size)
    if samples > tokens:
        return allocate_hidden()
    if not _tensor_like(embedding):
        return allocate_hidden()
    expected_shape = (tokens, hidden_size)
    if tuple(embedding.shape) != expected_shape:
        raise ValueError(
            f"scratch.embedding must have shape {expected_shape}, "
            f"got {tuple(embedding.shape)}"
        )
    if dtype is not None and embedding.dtype != dtype:
        raise ValueError("scratch.embedding dtype does not match scratch.hidden")
    alias = embedding[:samples]
    if (
        not _tensor_like(alias)
        or tuple(alias.shape) != (samples, hidden_size)
        or alias.dtype != embedding.dtype
        or alias.device != embedding.device
    ):
        raise ValueError("scratch.hidden alias must preserve shape, dtype and device")
    if examples is not None:
        live_storage = _storage_identity(embedding)[0]
        for key in list(examples):
            if not (isinstance(key, tuple) and key and key[0] == "scratch.hidden"):
                continue
            value = examples.get(key)
            if not _tensor_like(value) or _storage_identity(value)[0] != live_storage:
                del examples[key]
    return alias

SHARED_MLP_DECLARATION_ROLES = (
    "scratch.shared.gate_up",
    "scratch.shared.intermediate",
    "scratch.shared.output",
)
SHARED_MLP_DECLARATION_PREFIX = "scratch.shared."


def _is_bfloat16_dtype(dtype) -> bool:
    name = getattr(dtype, "name", None)
    if name in ("bf16", "bfloat16"):
        return True
    text = str(dtype).lower()
    return text in ("bf16", "bfloat16") or text.endswith(".bf16") or text.endswith(".bfloat16")


def _shared_role_key(key) -> bool:
    role = key
    if isinstance(key, (tuple, list)):
        role = key[0] if key else None
    return isinstance(role, str) and role.startswith(SHARED_MLP_DECLARATION_PREFIX)


def alias_shared_mlp_declaration(
    *,
    tokens: int,
    hidden_size: int,
    intermediate_size: int,
    query,
    attended,
    output,
    examples=None,
):
    """Return zero-allocation MLP declaration views into attention scratch, or ``None``.

    DeepSeek V4.1 uses the three ``scratch.shared`` MLP declarations only as
    tuning templates: ``PreparedMLP.functional`` records their layout and drops
    the template references, and no captured graph reads them. Reuse the same
    domain's attention declaration storage instead of allocating fresh buffers:

    * ``gate_up`` <- leading ``tokens * 2 * intermediate_size`` elements of
      the contiguous ``attention.query`` view.
    * ``intermediate`` <- leading ``tokens * intermediate_size`` elements of
      the contiguous ``attention.attended`` view.
    * ``output`` <- ``attention.output``.

    The three attention roles are disjoint and scale their per-token head
    capacity inversely with world size, so ``query``/``attended`` always hold
    at least ``2 * intermediate``/``intermediate`` elements per token for every
    supported DeepSeek V4.1 shard. Views start at offset zero within each
    attention role, preserving row slicing and pre-seeded capacity pointer
    sharing. Any non-tensor placeholder, missing view capability, dtype/device
    mismatch, wrong shape, or insufficient capacity returns ``None`` so the
    caller retains the ordinary ``MLPScratch.allocate`` fallback. On success,
    stale ``scratch.shared.*`` declaration keys are removed from ``examples``.
    """
    for name, value in (("tokens", tokens), ("hidden_size", hidden_size), ("intermediate_size", intermediate_size)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if examples is not None and not isinstance(examples, Mapping):
        raise TypeError("scratch declaration examples must be a mapping or None")

    values = (query, attended, output)
    if not all(
        _tensor_like(value)
        and callable(getattr(value, "view", None))
        and callable(getattr(value, "is_contiguous", None))
        for value in values
    ):
        return None
    if any(tuple(value.shape)[:1] != (tokens,) for value in values):
        return None
    if tuple(output.shape) != (tokens, hidden_size):
        return None
    if not all(_is_bfloat16_dtype(value.dtype) for value in values):
        return None
    if any(value.dtype != query.dtype for value in (attended, output)):
        return None
    if any(value.device != query.device for value in (attended, output)):
        return None
    if not all(value.is_contiguous() for value in values):
        return None

    gate_up_width = 2 * intermediate_size
    if query.numel() < tokens * gate_up_width:
        return None
    if attended.numel() < tokens * intermediate_size:
        return None
    if output.numel() != tokens * hidden_size:
        return None

    # Confirm the three backing attention views are non-overlapping before
    # reusing them as the simultaneously live MLP tuning templates.
    ranges = []
    for value in values:
        nbytes = getattr(value, "nbytes", None)
        start = value.data_ptr()
        if (
            isinstance(nbytes, bool)
            or not isinstance(nbytes, int)
            or nbytes < 0
            or isinstance(start, bool)
            or not isinstance(start, int)
        ):
            return None
        ranges.append((start, start + nbytes))
    for index, (left_start, left_end) in enumerate(ranges):
        for right_start, right_end in ranges[index + 1:]:
            if max(left_start, right_start) < min(left_end, right_end):
                return None

    try:
        gate_up = query.view(-1)[: tokens * gate_up_width].view(tokens, gate_up_width)
        intermediate = attended.view(-1)[: tokens * intermediate_size].view(tokens, intermediate_size)
    except Exception:
        return None
    if (
        tuple(gate_up.shape) != (tokens, gate_up_width)
        or tuple(intermediate.shape) != (tokens, intermediate_size)
        or not gate_up.is_contiguous()
        or not intermediate.is_contiguous()
        or gate_up.data_ptr() != query.data_ptr()
        or intermediate.data_ptr() != attended.data_ptr()
        or _storage_identity(gate_up) != _storage_identity(query)
        or _storage_identity(intermediate) != _storage_identity(attended)
    ):
        return None
    aliases = (gate_up, intermediate, output)
    if not all(_is_bfloat16_dtype(value.dtype) for value in aliases):
        return None
    if examples is not None:
        for key in list(examples):
            if _shared_role_key(key):
                del examples[key]
    return gate_up, intermediate, output

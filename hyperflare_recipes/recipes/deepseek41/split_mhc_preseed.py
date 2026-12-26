# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib planner for pre-seeding split mHC MXFP8 declaration slabs.

``PreparedLayer`` binds the six ``split_mhc.{attn,ffn}_{vals,srows,smma}``
roles from ``_split_mhc_qkv_encoded`` and ``_split_mhc_shared_encoded`` while
building DP-EP overlap decode, draft, and verification graphs.  The roles live
in the decoder's shared ``examples`` declaration map, and
``declaration_tensor`` only reuses storage when the largest shape is declared
first.  This module computes the exact ``mxfp8.dense_rows_storage_shapes``
sizes and the maximum token capacity across the wide, narrow, DCP, and
speculative catalogs so preparation can declare each eligible family once at
its largest graph shape.
"""

from __future__ import annotations

from collections.abc import Sequence

K_ALIGNMENT = 128
DEFAULT_HIDDEN_SIZE = 5120
SPLIT_LAGGED_MAX_TOKENS = 4096
SUPPORTED_HIDDEN_SIZES = (4096, 5120, 7168)
SPLIT_LAGGED_PREFILL_TBO_MIN_TOKENS = 1024
DEFAULT_DP_EP_VERIFY_TBO_MIN_TOKENS = 627

Spec = tuple[str, tuple[int, ...], str]


def _positive_int(name: str, value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} requires a positive integer, got {value!r}")
    return value


def _nonnegative_int(name: str, value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} requires a nonnegative integer, got {value!r}")
    return value


def _boolean(name: str, value: bool) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} requires a boolean, got {value!r}")
    return value


def _dense_rows_storage_shapes(rows: int, columns: int) -> tuple[tuple[int, ...], ...]:
    """Mirror ``b12x.quantization.mxfp8.dense_rows_storage_shapes`` for dense rows."""
    rows = _positive_int("rows", rows)
    columns = _positive_int("hidden_size", columns)
    if columns % K_ALIGNMENT:
        raise ValueError(f"hidden_size must be divisible by {K_ALIGNMENT}, got {columns!r}")
    return (
        (rows, columns),
        (1, rows, columns // 32),
        (1, (rows + 127) // 128, columns // 128, 32, 4, 4),
    )


def _family_declaration_specs(
    prefix: str, rows: int, *, hidden_size: int = DEFAULT_HIDDEN_SIZE
) -> tuple[Spec, ...]:
    shapes = _dense_rows_storage_shapes(rows, hidden_size)
    return (
        (f"split_mhc.{prefix}_vals", shapes[0], "float8_e4m3fn"),
        (f"split_mhc.{prefix}_srows", shapes[1], "uint8"),
        (f"split_mhc.{prefix}_smma", shapes[2], "uint8"),
    )


def split_mhc_declaration_specs(
    rows: int, *, hidden_size: int = DEFAULT_HIDDEN_SIZE
) -> tuple[Spec, ...]:
    """Return ordered ``(role, shape, dtype_name)`` specs for all six split mHC roles."""
    return (
        *_family_declaration_specs("attn", rows, hidden_size=hidden_size),
        *_family_declaration_specs("ffn", rows, hidden_size=hidden_size),
    )


def split_mhc_declaration_bytes(
    rows: int, *, hidden_size: int = DEFAULT_HIDDEN_SIZE
) -> int:
    """Total bytes for both split mHC families at ``rows`` rows (all elements are one byte)."""
    shapes = _dense_rows_storage_shapes(rows, hidden_size)
    per_family = sum(
        # Every element is one byte; shape[0] may be a leading 1 for scales.
        _product(shape) for shape in shapes
    )
    return 2 * per_family


def _product(shape: Sequence[int]) -> int:
    result = 1
    for dimension in shape:
        result *= dimension
    return result


def split_mhc_shared_graph_rows(
    tokens: int,
    *,
    mode: str,
    dp_ep: bool,
    ep_cap: int = 0,
    stream_overlap: bool = False,
    dp_ep_prefill_tbo: bool = False,
    dp_ep_verify_tbo: bool = False,
    dp_ep_verify_tbo_min_tokens: int = DEFAULT_DP_EP_VERIFY_TBO_MIN_TOKENS,
    prefill_tbo_min_tokens: int = SPLIT_LAGGED_PREFILL_TBO_MIN_TOKENS,
) -> int | None:
    """Return the exact shared-expert strip row count for one graph, or ``None``.

    Mirrors ``_dp_ep_tbo_strip_plan`` / ``_choose_ep_strip_tokens`` and
    ``can_slice_shared_prequant`` in ``decoder.py``.  DP-EP multi-strip graphs
    pass only the first ``ep_strip_tokens`` rows to
    ``_split_mhc_shared_encoded`` when the strip is 128-row aligned and divides
    the graph tokens evenly; otherwise the shared helper is skipped.  Narrow and
    DCP graphs are not DP-EP and always pass the full graph token count.
    """
    tokens = _positive_int("tokens", tokens)
    if type(mode) is not str or mode not in ("decode", "verify", "draft", "prefill"):
        raise ValueError(f"unsupported decoder mode, got {mode!r}")
    dp_ep = _boolean("dp_ep", dp_ep)
    stream_overlap = _boolean("stream_overlap", stream_overlap)
    dp_ep_prefill_tbo = _boolean("dp_ep_prefill_tbo", dp_ep_prefill_tbo)
    dp_ep_verify_tbo = _boolean("dp_ep_verify_tbo", dp_ep_verify_tbo)
    dp_ep_verify_tbo_min_tokens = _positive_int(
        "dp_ep_verify_tbo_min_tokens", dp_ep_verify_tbo_min_tokens
    )
    prefill_tbo_min_tokens = _positive_int("prefill_tbo_min_tokens", prefill_tbo_min_tokens)
    if not dp_ep:
        return tokens
    ep_cap = _positive_int("ep_cap", ep_cap)
    prefill_tbo_eligible = bool(
        dp_ep_prefill_tbo
        and mode == "prefill"
        and tokens >= prefill_tbo_min_tokens
        and tokens % 2 == 0
        and stream_overlap
    )
    verify_tbo_eligible = bool(
        dp_ep_verify_tbo
        and mode in ("decode", "verify")
        and tokens >= dp_ep_verify_tbo_min_tokens
        and stream_overlap
    )
    tbo_eligible = prefill_tbo_eligible or verify_tbo_eligible
    cap = ep_cap
    tbo_min = dp_ep_verify_tbo_min_tokens if verify_tbo_eligible else prefill_tbo_min_tokens
    if tbo_eligible and tokens >= tbo_min and (verify_tbo_eligible or tokens % 2 == 0):
        cap = min(cap, (tokens + 1) // 2)
    if tokens <= cap:
        strip = tokens
    else:
        min_strips = (tokens + cap - 1) // cap
        strip = tokens // min_strips if tokens % min_strips == 0 else cap
    num_strips = (tokens + strip - 1) // strip
    if num_strips <= 1:
        return tokens
    if strip % K_ALIGNMENT == 0 and tokens % strip == 0:
        return strip
    return None


def split_mhc_attention_a16_max_tokens(
    *, paired_mxfp8: bool, native_dense_activations: bool
) -> int:
    """Largest token count where paired-``q_b`` attention keeps its A16 GEMV path."""
    paired_mxfp8 = _boolean("paired_mxfp8", paired_mxfp8)
    native_dense_activations = _boolean("native_dense_activations", native_dense_activations)
    if native_dense_activations or not paired_mxfp8:
        return 0
    return 28


def split_mhc_shared_a16_max_tokens(
    *, out_features: int, native_dense_activations: bool
) -> int:
    """Largest token count where a shared-expert projection keeps its A16 path."""
    out_features = _positive_int("out_features", out_features)
    native_dense_activations = _boolean("native_dense_activations", native_dense_activations)
    if native_dense_activations:
        return 0
    if out_features <= 1024:
        return 48
    if out_features <= 2560:
        return 32
    return 28


def _capacity_sequence(name: str, values: Sequence[int]) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} requires a sequence of nonnegative integers, got {values!r}")
    try:
        items = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} requires a sequence of nonnegative integers, got {values!r}") from exc
    for index, value in enumerate(items):
        _nonnegative_int(f"{name}[{index}]", value)
    return items


def plan_split_mhc_declarations(
    *,
    attention_token_capacities: Sequence[int] = (),
    shared_token_capacities: Sequence[int] = (),
    dp_ep: bool = False,
    world_size: int = 1,
    stream_overlap: bool = False,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    attention_mxfp8: bool = False,
    shared_mxfp8: bool = False,
    sm103: bool = False,
    split_lagged_supported: bool = False,
) -> tuple[Spec, ...]:
    """Return the split mHC declarations to pre-seed, or ``()`` when inactive.

    The caller passes the exact token capacities of every decode, draft, and
    verification graph whose weights contain an eligible MXFP8 projection for
    that family (already filtered against the per-layer A16 thresholds and the
    narrow/DCP RoCE token cap).  The planner mirrors the production support
    gate: DP-EP overlap graphs on world size greater than one, non-SM103,
    ``supports_split_lagged`` satisfied, a supported hidden size, and at least
    one eligible family graph with a positive capacity at or below
    ``SPLIT_LAGGED_MAX_TOKENS``.  The maximum actual capacity is selected per
    family; a larger capacity above the hard 4096-token limit is discarded
    rather than clamped.
    """
    dp_ep = _boolean("dp_ep", dp_ep)
    world_size = _positive_int("world_size", world_size)
    stream_overlap = _boolean("stream_overlap", stream_overlap)
    attention_mxfp8 = _boolean("attention_mxfp8", attention_mxfp8)
    shared_mxfp8 = _boolean("shared_mxfp8", shared_mxfp8)
    sm103 = _boolean("sm103", sm103)
    split_lagged_supported = _boolean("split_lagged_supported", split_lagged_supported)
    attention_token_capacities = _capacity_sequence(
        "attention_token_capacities", attention_token_capacities
    )
    shared_token_capacities = _capacity_sequence(
        "shared_token_capacities", shared_token_capacities
    )
    if (
        type(hidden_size) is not int
        or hidden_size <= 0
        or hidden_size % K_ALIGNMENT
        or hidden_size not in SUPPORTED_HIDDEN_SIZES
    ):
        return ()
    if not (
        dp_ep
        and world_size > 1
        and stream_overlap
        and not sm103
        and split_lagged_supported
        and (attention_mxfp8 or shared_mxfp8)
    ):
        return ()
    attention_rows = (
        max(
            (
                capacity
                for capacity in attention_token_capacities
                if 0 < capacity <= SPLIT_LAGGED_MAX_TOKENS
            ),
            default=0,
        )
        if attention_mxfp8
        else 0
    )
    shared_rows = (
        max(
            (
                capacity
                for capacity in shared_token_capacities
                if 0 < capacity <= SPLIT_LAGGED_MAX_TOKENS
            ),
            default=0,
        )
        if shared_mxfp8
        else 0
    )
    specs: list[Spec] = []
    if attention_rows:
        specs.extend(_family_declaration_specs("attn", attention_rows, hidden_size=hidden_size))
    if shared_rows:
        specs.extend(_family_declaration_specs("ffn", shared_rows, hidden_size=hidden_size))
    return tuple(specs)

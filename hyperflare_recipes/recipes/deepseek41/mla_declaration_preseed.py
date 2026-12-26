# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib planner for pre-seeding MLA/QKV MXFP8 declaration slabs.

The declaration map in ``examples`` is shared by every catalog graph built during
preparation.  Declaring the largest slab first lets all smaller graphs share the
same storage instead of retaining a chain of earlier (smaller) slabs until the
preparation session is frozen.  This module computes the exact storage shapes
used by ``b12x.quantization.mxfp8.dense_rows_storage_shapes`` and the maximum
decoder-graph token capacity across the wide, narrow, packed, CP, DCP, and
speculative catalogs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

QKV_A_COLUMNS = 5120
MLA_QUERY_COLUMNS = 1280
K_ALIGNMENT = 128

Spec = tuple[str, tuple[int, ...], str]


def dense_rows_storage_shapes(rows: int, columns: int) -> tuple[tuple[int, ...], ...]:
    """Mirror ``b12x.quantization.mxfp8.dense_rows_storage_shapes`` for dense rows."""
    if type(rows) is not int or rows <= 0:
        raise ValueError(f"dense MXFP8 rows require a positive M, got {rows!r}")
    if type(columns) is not int or columns <= 0 or columns % K_ALIGNMENT:
        raise ValueError(
            f"dense MXFP8 rows require positive K divisible by {K_ALIGNMENT}, got {columns!r}"
        )
    return (
        (rows, columns),
        (1, rows, columns // 32),
        (1, (rows + 127) // 128, (columns + 127) // 128, 32, 4, 4),
    )


def mla_declaration_specs(
    rows: int, *, write_scale_rows: bool = True
) -> tuple[Spec, ...]:
    """Return the ``(example_role, shape, dtype_name)`` declarations for ``rows``.

    ``PreparedMLANormQuant`` omits ``mla.query.scale_rows`` when the installed
    b12x exposes optional outputs (``write_scale_rows=False`` is passed by
    ``PreparedAttention``); callers pass ``write_scale_rows`` accordingly.
    """
    if type(write_scale_rows) is not bool:
        raise TypeError("write_scale_rows must be boolean")
    qkv = dense_rows_storage_shapes(rows, QKV_A_COLUMNS)
    query = dense_rows_storage_shapes(rows, MLA_QUERY_COLUMNS)
    specs: list[Spec] = [
        ("attention.qkv_a.values", qkv[0], "float8_e4m3fn"),
        ("attention.qkv_a.scale_rows", qkv[1], "uint8"),
        ("attention.qkv_a.scale_mma", qkv[2], "uint8"),
        ("mla.query.values", query[0], "float8_e4m3fn"),
    ]
    if write_scale_rows:
        specs.append(("mla.query.scale_rows", query[1], "uint8"))
    specs.append(("mla.query.scale_mma", query[2], "uint8"))
    return tuple(specs)


def decoder_suffix_capacity(
    batch_rows: int, req_tokens: int, packed_tokens: int, *, window: int = 128
) -> int:
    """Mirror ``decoder_prefill.decoder_suffix_capacity`` for suffix-replay rows."""
    if type(batch_rows) is not int or type(req_tokens) is not int or type(packed_tokens) is not int:
        raise TypeError("decoder suffix geometry entries must be integers")
    if window <= 0 or batch_rows < 1 or packed_tokens <= window:
        return 0
    if batch_rows == 1:
        return window
    if req_tokens > window:
        return min(packed_tokens, batch_rows * window)
    return 0


def plan_mla_declaration_preseed(
    *,
    prefill_capacities: Sequence[int] = (),
    packed_prefill_shapes: Sequence[tuple[int, int, int]] = (),
    packed_encoder_prefill_shapes: Sequence[tuple[int, int, int]] = (),
    cp_prefill_catalog: Mapping[int, Sequence[int]] | None = None,
    cp_terminal_prefill_catalog: Mapping[int, Sequence[int]] | None = None,
    coexec_capacities: Sequence[int] = (),
    decode_tokens: int = 0,
    verification_samples: int = 0,
    speculative_shapes: Sequence[tuple[int, int]] = (),
    packed_speculative_shapes: Sequence[tuple[int, int]] = (),
    narrow_prefill_capacities: Sequence[int] = (),
    narrow_packed_prefill_shapes: Sequence[tuple[int, int, int]] = (),
    narrow_decode_tokens: int = 0,
    narrow_verification_samples: int = 0,
    narrow_speculative_shapes: Sequence[tuple[int, int]] = (),
    narrow_packed_speculative_shapes: Sequence[tuple[int, int]] = (),
    dcp_decode_capacities: Sequence[int] = (),
    dcp_packed_speculative_shapes: Sequence[tuple[int, int]] = (),
    speculative_draft_rows: int = 0,
    narrow_speculative_draft_rows: int = 0,
    dcp_speculative_draft_rows: int = 0,
    row_shard_prefill: bool = False,
    row_shard_attention: bool = False,
    row_shard_dma: bool = False,
    row_shard_roce: bool = False,
    world_size: int = 1,
    roce_overlap_min_tokens: int = 1024,
    decoder_start: int | None = None,
    prefill_pipeline: bool = False,
    pipeline_full_rows: bool = True,
    write_scale_rows: bool = True,
    scoring: bool = False,
) -> tuple[Spec, ...]:
    """Plan the exact max-row declaration slabs for all decoder attention catalogs.

    ``attention.qkv_a.*`` and ``mla.query.*`` are declared at each graph's
    ``PreparedAttention`` ``prefix_tokens`` row count, not at the logical
    verification-sample count: ``verification_samples`` is only the logits/sample
    dimension and is accepted here for API clarity but never contributes rows.
    Packed shapes contribute their emitted ``packed_tokens``; CP graphs contribute
    their row-sharded ``capacity // (2 * group_size)`` rows; row-sharded prefill
    graphs contribute their DMA/RoCE per-rank shard rows (DMA ``capacity // (2 *
    world_size)``; RoCE ``capacity // world_size``; on RoCE overlap runtimes the
    device-dependent RoCE overlap threshold can force the RoCE row count below
    the DMA threshold) plus suffix-replay rows.  When ``scoring`` is true,
    ``scored_prefill`` graphs are added for the wide prefill catalog; those
    graphs disable suffix packing and row-sharding (``PreparedDecoder`` requires
    ``scoring is None`` for suffix and row-shard paths), so their largest graph
    declares full ``max(prefill_capacities)`` attention rows.
    Graph build order does not affect the result.  Returns an empty tuple when
    every attention-row catalog is empty/zero.
    """
    if type(world_size) is not int or world_size <= 0:
        raise ValueError(f"world_size must be a positive integer, got {world_size!r}")
    if decoder_start is not None and (type(decoder_start) is not int or decoder_start < 0):
        raise ValueError(f"decoder_start must be None or a non-negative integer, got {decoder_start!r}")
    if type(roce_overlap_min_tokens) is not int or roce_overlap_min_tokens <= 0:
        raise ValueError(
            f"roce_overlap_min_tokens must be a positive integer, got {roce_overlap_min_tokens!r}"
        )
    for flag, name in (
        (row_shard_prefill, "row_shard_prefill"),
        (row_shard_attention, "row_shard_attention"),
        (row_shard_dma, "row_shard_dma"),
        (row_shard_roce, "row_shard_roce"),
        (prefill_pipeline, "prefill_pipeline"),
        (pipeline_full_rows, "pipeline_full_rows"),
        (scoring, "scoring"),
    ):
        if type(flag) is not bool:
            raise TypeError(f"{name} must be boolean")

    max_rows = 0

    def add(value, label: str) -> None:
        nonlocal max_rows
        if type(value) is not int or value < 0:
            raise ValueError(f"{label} must be a non-negative integer, got {value!r}")
        if value > max_rows:
            max_rows = value

    def add_draft_rows(value: int, label: str) -> None:
        add(value, label)

    def dma_shard_rows(tokens: int) -> int:
        if (
            row_shard_prefill
            and row_shard_dma
            and tokens >= 1024
            and tokens % (2 * world_size) == 0
            and (tokens // (2 * world_size)) % 128 == 0
            and (not row_shard_roce or tokens >= roce_overlap_min_tokens)
        ):
            return tokens // (2 * world_size)
        return 0

    def roce_shard_rows(tokens: int) -> int:
        if (
            row_shard_prefill
            and row_shard_roce
            and tokens >= 512
            and tokens % world_size == 0
            and (tokens // world_size) % 128 == 0
        ):
            return tokens // world_size
        return 0

    def add_prefill_attention_rows(
        tokens: int,
        *,
        label: str,
        single_request: bool = True,
        encoder_only: bool = False,
        suffix_capacity: int = 0,
    ) -> None:
        if type(tokens) is not int or tokens < 0:
            add(tokens, label)
            return
        if tokens == 0:
            return
        suffix_rows = 0 if encoder_only else max(0, suffix_capacity)
        if (
            row_shard_attention
            and decoder_start is not None
            and single_request
            and (encoder_only or suffix_capacity > 0)
        ):
            shard_rows = dma_shard_rows(tokens) or roce_shard_rows(tokens)
            if shard_rows > 0:
                add(max(shard_rows, suffix_rows), f"{label} row-shard rows")
                return
        if prefill_pipeline and tokens >= 1024 and tokens % 2 == 0:
            prefix_rows = tokens if pipeline_full_rows else tokens // 2
        else:
            prefix_rows = tokens
        add(max(prefix_rows, suffix_rows), label)

    if scoring:
        # Scored prefill graphs disable suffix packing and row-sharding, and their
        # full-row MLA/QKV layers declare `max(prefill_capacities)` rows (even
        # pipelined `mla_wo` layers keep full `prefix_tokens` for qkv_a).
        add(max(prefill_capacities, default=0), "scored prefill capacity")

    for capacity in prefill_capacities:
        if type(capacity) is not int or capacity < 0:
            raise ValueError(f"prefill capacity must be a non-negative integer, got {capacity!r}")
        if capacity <= 0:
            continue
        suffix = (
            decoder_suffix_capacity(1, capacity, capacity)
            if decoder_start is not None else 0
        )
        # Terminal capacities emit both an encoder-only graph and a packed-suffix
        # graph; taking both prefix/suffix row counts covers their max without
        # needing the terminal-capacity membership set here.
        add_prefill_attention_rows(
            capacity, label="prefill capacity", single_request=True,
            encoder_only=True, suffix_capacity=0,
        )
        add_prefill_attention_rows(
            capacity, label="prefill capacity", single_request=True,
            encoder_only=False, suffix_capacity=suffix,
        )

    def validate_packed_prefill(shapes, label: str) -> None:
        for shape in shapes:
            if len(shape) != 3:
                raise ValueError(f"{label} must have three entries, got {shape!r}")
            if any(type(entry) is not int or entry < 0 for entry in shape):
                raise ValueError(f"{label} entries must be non-negative integers, got {shape!r}")

    validate_packed_prefill(packed_prefill_shapes, "packed prefill shape")
    for batch_rows, req_tokens, packed_tokens in packed_prefill_shapes:
        suffix = (
            decoder_suffix_capacity(batch_rows, req_tokens, packed_tokens)
            if decoder_start is not None else 0
        )
        add_prefill_attention_rows(
            packed_tokens,
            label="packed prefill tokens",
            single_request=batch_rows == 1,
            encoder_only=False,
            suffix_capacity=suffix,
        )
    validate_packed_prefill(packed_encoder_prefill_shapes, "packed encoder prefill shape")
    for batch_rows, req_tokens, packed_tokens in packed_encoder_prefill_shapes:
        add_prefill_attention_rows(
            packed_tokens,
            label="packed encoder prefill tokens",
            single_request=batch_rows == 1,
            encoder_only=True,
            suffix_capacity=0,
        )
    for label, catalog, terminal in (
        ("CP prefill", cp_prefill_catalog, False),
        ("CP terminal prefill", cp_terminal_prefill_catalog, True),
    ):
        if not catalog:
            continue
        for group_size, capacities in catalog.items():
            if type(group_size) is not int or group_size <= 0:
                raise ValueError(f"{label} group size must be a positive integer, got {group_size!r}")
            for capacity in capacities:
                if type(capacity) is not int or capacity < 0:
                    raise ValueError(f"{label} capacity must be a non-negative integer, got {capacity!r}")
                # dp_ep_cp sets shard_tokens = encoder_tokens // (2 * cp_world_size)
                # and every encoder layer uses row-sharded attention at that size.
                shard_rows = capacity // (2 * group_size)
                suffix = (
                    decoder_suffix_capacity(1, capacity, capacity)
                    if terminal and decoder_start is not None else 0
                )
                add(max(shard_rows, suffix), f"{label} per-rank rows")
    for capacity in coexec_capacities:
        if type(capacity) is not int or capacity < 0:
            raise ValueError(f"coexec capacity must be a non-negative integer, got {capacity!r}")
        if capacity > 0:
            add_prefill_attention_rows(
                capacity, label="coexec capacity", single_request=True,
                encoder_only=True, suffix_capacity=0,
            )
    add(decode_tokens, "decode tokens")
    # verification_samples is the logical logits/sample dimension; it is NOT an
    # attention row catalog and must never inflate the preseed row count.
    for value, label in (
        (verification_samples, "verification samples"),
        (narrow_verification_samples, "narrow verification samples"),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{label} must be a non-negative integer, got {value!r}")
    for batch, width in speculative_shapes:
        if type(batch) is not int or batch < 0 or type(width) is not int or width < 0:
            raise ValueError(f"speculative shape must be non-negative integers, got {(batch, width)!r}")
        add(batch * width, "speculative tokens")
    for label, shapes in (
        ("packed speculative shape", packed_speculative_shapes),
        ("dcp packed speculative shape", dcp_packed_speculative_shapes),
    ):
        for shape in shapes:
            if len(shape) != 2:
                raise ValueError(f"{label} must have two entries, got {shape!r}")
            if any(type(entry) is not int or entry < 0 for entry in shape):
                raise ValueError(f"{label} entries must be non-negative integers, got {shape!r}")
            add(shape[1], "packed speculative tokens")
    add_draft_rows(speculative_draft_rows, "speculative draft rows")
    add_draft_rows(narrow_speculative_draft_rows, "narrow speculative draft rows")
    add_draft_rows(dcp_speculative_draft_rows, "DCP speculative draft rows")

    for capacity in narrow_prefill_capacities:
        if type(capacity) is not int or capacity < 0:
            raise ValueError(f"narrow prefill capacity must be a non-negative integer, got {capacity!r}")
        if capacity <= 0:
            continue
        suffix = (
            decoder_suffix_capacity(1, capacity, capacity)
            if decoder_start is not None else 0
        )
        add_prefill_attention_rows(
            capacity, label="narrow prefill capacity", single_request=True,
            encoder_only=True, suffix_capacity=0,
        )
        add_prefill_attention_rows(
            capacity, label="narrow prefill capacity", single_request=True,
            encoder_only=False, suffix_capacity=suffix,
        )
    validate_packed_prefill(narrow_packed_prefill_shapes, "narrow packed prefill shape")
    for batch_rows, req_tokens, packed_tokens in narrow_packed_prefill_shapes:
        suffix = (
            decoder_suffix_capacity(batch_rows, req_tokens, packed_tokens)
            if decoder_start is not None else 0
        )
        add_prefill_attention_rows(
            packed_tokens,
            label="narrow packed prefill tokens",
            single_request=batch_rows == 1,
            encoder_only=False,
            suffix_capacity=suffix,
        )
    add(narrow_decode_tokens, "narrow decode tokens")
    for batch, width in narrow_speculative_shapes:
        if type(batch) is not int or batch < 0 or type(width) is not int or width < 0:
            raise ValueError(f"narrow speculative shape must be non-negative integers, got {(batch, width)!r}")
        add(batch * width, "narrow speculative tokens")
    for shape in narrow_packed_speculative_shapes:
        if len(shape) != 2:
            raise ValueError(f"narrow packed speculative shape must have two entries, got {shape!r}")
        if any(type(entry) is not int or entry < 0 for entry in shape):
            raise ValueError(f"narrow packed speculative shape entries must be non-negative integers, got {shape!r}")
        add(shape[1], "narrow packed speculative tokens")
    for capacity in dcp_decode_capacities:
        add(capacity, "DCP decode capacity")

    if max_rows == 0:
        return ()
    return mla_declaration_specs(max_rows, write_scale_rows=write_scale_rows)

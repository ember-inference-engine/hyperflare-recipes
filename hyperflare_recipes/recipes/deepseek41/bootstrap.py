# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare DeepSeek text weights, file-backed Engram tables, and native graph catalogs."""

import contextlib
import ctypes
import hashlib
import inspect
import json
import math
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.prefill_capacity import (
    aligned_prefill_capacities,
    row_shard_prefill_alignment,
)
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill, PromptScoring, prefill_graph_count, prefill_modes,
    terminal_prefill_capacities,
)

from ignition.components.capacity import (
    MAX_CONCURRENCY,
    speculative_token_capacity, batch_capacities,
    request_capacity, serving_modes,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import (
    transient_storage_context,
    transient_tuning_context,
)
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.parameters import (
    PromptLogprobsParameters,
    SpeculationParameters,
    VisionParameters,
)
from ignition.preparation.capture import capture_forwards
from ignition.preparation.rebuild_manifest import declare_weights
from .contract import prepare as prepare_contract, PATCH_CAPACITIES, INPUT_VOCABULARY
from .reference_engram_zero import reference_engram_zero_buffers
from .state_zero_roles import state_zero_initialized_tensors
from .completion_zero import completion_zero_ranges
from hyperflare_recipes.components.deepseek_vision import (PreparedVision, VisionInputs, VisionScratch,
    PrefillVisionInputs, PreparedVisionGeneration, VisionState)
from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.collectives import (
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
    create_ep_all_to_all_runtime,
    create_result_broadcast_runtime,
    ep_all_to_all_supports_alias,
    ep_all_to_all_supports_streaming_bar1,
    ep_runtime_zero_tensors,
    row_shard_surfaces,
)
from ignition.preparation.disposable import storage_ranges
from ignition.preparation import core_snapshot
from ignition.preparation.execution import GraphSignature, TunedBinding, TuningGraph
from ignition.preparation.host_memory import virtual_device_memory, release_unused
from hyperflare_recipes.components.image_specs import DEEPSEEK41_IMAGE_SPEC
from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.frontend import PromptEncoder, prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.runtime_core import record_export_graph
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_recipes.components.packed_prefill import (
    has_terminal_prefill_op,
    packed_encoder_prefill_graph_name,
    packed_encoder_prefill_shapes as _packed_encoder_prefill_shapes,
    packed_prefill_graph_name,
    packed_prefill_max_batch,
    packed_prefill_max_tokens,
    packed_prefill_shapes as _packed_prefill_shapes,
)
from hyperflare_recipes.components.head_exchange import create_head_exchange
from hyperflare_recipes.components.megamoe_staging_zero import expert_stage_zero_ranges
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from .recipe import DeepSeek41Parameters, EP_MAX_LOCAL_TOKENS, RECIPE
from .verify_staging import plan_verify_layer_staging
from .prefill_dma import prefill_dma_wire_mode
from .plan_owner_audit import check_declaration_release, check_plan_owners, declaration_storages
from .mla_declaration_preseed import plan_mla_declaration_preseed
from .dcp_decode import (
    DCP_CANDIDATE_HEAD_DIM,
    DCP_CANDIDATE_HEADS_PER_RANK,
    DcpDecodeContext,
    shifted_attention_sink,
)
from .dcp_preseed import plan_dcp_decode_preseed
from .attention import (
    HIERARCHICAL_INDEXER_QUERY_ROWS,
    INDEXER_QUERY_ROWS,
    PreparedCompressor,
    indexer_query_rows,
    indexer_query_rows_for_layer,
)
from .config import (
    DFly2Config,
    DP_EP_VERIFY_TBO_MIN_TOKENS,
    EP_NUM_BANKS,
    NarrowCatalogSizing,
    TEXT_GEOMETRY,
    _split_packed_shapes,
    block_scaled_proposal_probabilities_enabled,
    can_alias_draft_ep_collective,
    draft_ep_max_local_tokens,
    narrow_batch_capacities,
    narrow_catalog_sizing,
    narrow_packed_speculative_shapes,
    narrow_prefill_capacities,
    row_shard_attention_encoder_layers,
    MAX_ELASTIC_EP_SHADOW_EXPERTS,
    MAX_EP_SHADOW_EXPERTS,
    ep_shadow_profile_is_budget_only_profile,
    read_ep_shadow_layer_budgets,
    sa_extended_split_packed_shapes as _sa_extended_split_packed_shapes,
    sa_demand_aligned_split_packed_shapes as _sa_demand_aligned_split_packed_shapes,
    vocabulary_verification_summary_columns,
)
from .decoder import (
    DraftScratch,
    PreparedDecoder,
    Scratch,
    _boundary_suffix_gather_tensors,
    _decoder_auxiliary_tensor,
    _dp_ep_tbo_strip_plan,
    _is_dma_runtime,
    _is_roce_overlap_runtime,
    _min_roce_overlap_tokens,
    _roce_split_mhc_max_tokens,
    _suffix_output_scratch,
    decoder_auxiliary_spec,
)
from .decoder_prefill import decoder_suffix_capacity
from .ep_zero_live import ep_helper_zero_live_tensors
from .prefill_policy import (
    CP_TERMINAL_SUFFIX_TOKENS,
    cp_terminal_prefill_capacities,
    cp_terminal_suffix_gather_rows,
)
from .shadow_presets import preset_layer_budgets, preset_profile_sha256
from .split_mhc_preseed import (
    SPLIT_LAGGED_MAX_TOKENS,
    SUPPORTED_HIDDEN_SIZES,
    plan_split_mhc_declarations,
    split_mhc_attention_a16_max_tokens,
    split_mhc_shared_a16_max_tokens,
    split_mhc_shared_graph_rows,
)
from .dfly2 import PreparedDFly2Context, PreparedDFly2Draft
from .dfly2_weights import DFly2Weights
from hyperflare_recipes.components.dspark import (
    PreparedContext,
    PreparedMarkov,
    routed_scratch_elements,
)
from hyperflare_recipes.components.dspark_context_layout import context_scratch_reuses_routed
from hyperflare_recipes.components.dspark_scratch_layout import (
    CONTEXT_SLOTS_ROLE,
    preseed_context_scratch_declarations,
)
from .dspark import PreparedDraft
from .draft_dp_ep_scratch import draft_dp_ep_enabled
from .engram import LookaheadInputs, Tables
from .engram_scratch_plan import engram_scratch_needs_gathered_for
from .engram_zero import main_engram_zero_buffers
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from .pool import ContinuationPool, PAGE_TOKENS, continuation_layout, page_bytes
from hyperflare_recipes.components.paged_resume import PreparedResume
from .weights import ModelWeights, annotate_deepseek41_weights
from .sm103 import SM103Config, packed_speculative_depth_shapes as _packed_speculative_depth_shapes
from .speculation_zero_roles import main_speculation_zero_initialized_tensors
from .verify_window_staging import plan_verify_window_staging
from ignition.preparation.bootstrap import BasePreparationConfig


_CONTEXT = partial(PreparedContext, compact_prefill=True)
_CONTEXT_DFLY2 = partial(PreparedDFly2Context, compact_prefill=True)


MAX_BOOTSTRAP_JSON_BYTES = 128 << 20
MAX_BOOTSTRAP_JSON_DEPTH = 128


def _unique_bootstrap_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON field {name}")
        result[name] = value
    return result


def _reject_bootstrap_constant(token):
    raise ValueError(f"non-finite JSON number {token}")


def _finite_bootstrap_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number {token}")
    return value


def _check_bootstrap_json_depth(text: str, path, label: str) -> None:
    depth = 0
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > MAX_BOOTSTRAP_JSON_DEPTH:
                raise ValueError(f"invalid {label} JSON at {path}: nested too deeply")
        elif char in "]}":
            depth -= 1


def _bootstrap_identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _read_bootstrap_snapshot(path, *, label: str) -> bytes:
    try:
        link_before = os.lstat(path)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"{label} file cannot be read at {path}: {exc}") from exc
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"{label} file cannot be read at {path}: {exc}") from exc
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{label} file must be a regular file at {path}")
        if before.st_size > MAX_BOOTSTRAP_JSON_BYTES:
            raise ValueError(f"{label} file at {path} exceeds 128 MiB")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw_bytes = stream.read(before.st_size + 1)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    identity = _bootstrap_identity(before)
    if len(raw_bytes) != before.st_size or _bootstrap_identity(after) != identity:
        raise ValueError(f"{label} file changed while reading at {path}")
    try:
        current = os.stat(path)
        current_link = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{label} file changed while reading at {path}: {exc}") from exc
    if not stat.S_ISREG(current.st_mode) or _bootstrap_identity(current) != identity:
        raise ValueError(f"{label} file changed while reading at {path}")
    if not stat.S_ISLNK(link_before.st_mode):
        if (
            not stat.S_ISREG(current_link.st_mode)
            or _bootstrap_identity(current_link) != identity
        ):
            raise ValueError(f"{label} file changed while reading at {path}")
    else:
        if (
            not stat.S_ISLNK(current_link.st_mode)
            or _bootstrap_identity(current_link) != _bootstrap_identity(link_before)
        ):
            raise ValueError(f"{label} file changed while reading at {path}")
        try:
            current_final = os.stat(path)
        except OSError as exc:
            raise ValueError(f"{label} file changed while reading at {path}: {exc}") from exc
        if (
            not stat.S_ISREG(current_final.st_mode)
            or _bootstrap_identity(current_final) != identity
        ):
            raise ValueError(f"{label} file changed while reading at {path}")
    return raw_bytes


def _load_bootstrap_json(path, *, label: str):
    raw_bytes = _read_bootstrap_snapshot(path, label=label)
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid {label} JSON at {path}: {exc}") from exc
    _check_bootstrap_json_depth(text, path, label)
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_bootstrap_fields,
            parse_constant=_reject_bootstrap_constant,
            parse_float=_finite_bootstrap_float,
        )
    except RecursionError as exc:
        raise ValueError(f"invalid {label} JSON at {path}: nested too deeply") from exc
    except ValueError as exc:
        raise ValueError(f"invalid {label} JSON at {path}: {exc}") from exc


def _has_terminal_prefill_op() -> bool:
    return has_terminal_prefill_op()


def _prefill_candidate_tokens(
    prefill_chunk_size: int,
    packed_prefill_shapes: tuple[tuple[int, int, int], ...],
    *,
    decoder_start: int | None,
    candidate_source_layer_id: int,
    window: int = 128,
) -> int:
    """Largest row count that `prefill_storage.attention.candidates` serves directly.

    When candidate selection begins at or after `decoder_start`, prefill shapes with
    `PreparedDecoderSuffix` run layers `>= decoder_start` on `output_scratch` rather than
    `prefill_storage`, so only non-suffix-packed shapes read `prefill_storage.attention.candidates`.
    """
    if decoder_start is None or candidate_source_layer_id < decoder_start:
        return prefill_chunk_size
    unpacked_packed_tokens = max(
        (
            packed_tokens
            for batch_rows, req_tokens, packed_tokens in packed_prefill_shapes
            if decoder_suffix_capacity(batch_rows, req_tokens, packed_tokens, window=window) == 0
        ),
        default=0,
    )
    return max(min(prefill_chunk_size, window), unpacked_packed_tokens)


def _max_decoder_suffix_capacity(
    prefill_capacities: tuple[int, ...],
    packed_prefill_shapes: tuple[tuple[int, int, int], ...],
    *,
    decoder_start: int | None,
    window: int = 128,
) -> int:
    """Largest `PreparedDecoderSuffix.capacity` constructed for a prefill catalog."""
    if decoder_start is None:
        return 0
    cap = max(
        (decoder_suffix_capacity(1, c, c, window=window) for c in prefill_capacities),
        default=0,
    )
    for batch_rows, req_tokens, packed_tokens in packed_prefill_shapes:
        cap = max(cap, decoder_suffix_capacity(batch_rows, req_tokens, packed_tokens, window=window))
    return cap


def _max_boundary_suffix_capacity(
    prefill_capacities: tuple[int, ...],
    packed_prefill_shapes: tuple[tuple[int, int, int], ...],
    *,
    decoder_start: int | None,
    world_size: int,
    window: int = 128,
) -> int:
    """Largest suffix capacity whose encoder chunk can take the DMA row-shard boundary path."""
    if decoder_start is None or world_size <= 1:
        return 0

    def _row_shard_dma_tokens_eligible(tokens: int) -> bool:
        return tokens >= 1024 and tokens % (2 * world_size) == 0 and (tokens // (2 * world_size)) % 128 == 0

    cap = window if any(c > window and _row_shard_dma_tokens_eligible(c) for c in prefill_capacities) else 0
    for batch_rows, req_tokens, packed_tokens in packed_prefill_shapes:
        suffix_cap = decoder_suffix_capacity(batch_rows, req_tokens, packed_tokens, window=window)
        if suffix_cap > 0 and _row_shard_dma_tokens_eligible(packed_tokens):
            cap = max(cap, suffix_cap)
    return cap


def _max_decoder_auxiliary_rows(
    prefill_capacities: tuple[int, ...],
    packed_prefill_shapes: tuple[tuple[int, int, int], ...],
    *,
    decoder_start: int | None,
    speculative_shapes: tuple[tuple[int, int], ...] = (),
    packed_speculative_shapes: tuple[tuple[int, int], ...] = (),
    scoring: bool = False,
    window: int = 128,
) -> int:
    """Largest `PreparedDecoder.auxiliary` row count constructed with speculation enabled."""
    rows = 0
    for capacity in prefill_capacities:
        suffix_cap = (
            0
            if (scoring or decoder_start is None)
            else decoder_suffix_capacity(1, capacity, capacity, window=window)
        )
        rows = max(rows, suffix_cap if suffix_cap > 0 else capacity)
    for batch_rows, req_tokens, packed_tokens in packed_prefill_shapes:
        suffix_cap = (
            0
            if decoder_start is None
            else decoder_suffix_capacity(batch_rows, req_tokens, packed_tokens, window=window)
        )
        rows = max(rows, suffix_cap if suffix_cap > 0 else packed_tokens)
    for batch, width in speculative_shapes:
        rows = max(rows, batch * width)
    for _, packed in packed_speculative_shapes:
        rows = max(rows, packed)
    return rows


def _uses_fused_compressor_vg() -> bool:
    """Whether ``PreparedCompressor`` fuses ratio-2 values+gates into ``compressor.vg.r2``."""
    if not hasattr(PreparedCompressor, "project_shard_vg"):
        return False
    from . import attention as _attention

    supports = getattr(_attention, "_supports_strided_vg", None)
    if callable(supports):
        return bool(supports())
    from b12x.attention import mla_compress

    fn = getattr(mla_compress, "supports_strided_vg", None)
    if callable(fn):
        return bool(fn())
    return bool(getattr(mla_compress, "SUPPORTS_STRIDED_VG", False))


def _max_metadata_token_page_table_rows(
    *,
    packed_prefill_max_tokens: int,
    packed_encoder_prefill_shapes: tuple[tuple[int, int, int], ...],
    decode_tokens: int,
    verification_samples: int,
    dp_ep_narrow_enabled: bool = False,
    narrow_decode_tokens: int = 0,
    narrow_verification_samples: int = 0,
    max_narrow_packed_prefill_tokens: int = 0,
) -> int:
    """Largest row count ever requested for ``metadata.token_page_table``.

    ``Metadata.allocate`` only declares ``metadata.token_page_table`` when ``rows > 1``;
    single-row prefill graphs (including ``cp*_prefill*`` up to 16384 tokens) expand
    ``metadata.page_table`` without allocating a per-token table.
    """
    max_packed_encoder_tokens = max(
        (packed for _, _, packed in packed_encoder_prefill_shapes),
        default=0,
    )
    return max(
        1,
        packed_prefill_max_tokens,
        max_packed_encoder_tokens,
        decode_tokens,
        verification_samples,
        narrow_decode_tokens if dp_ep_narrow_enabled else 0,
        narrow_verification_samples if dp_ep_narrow_enabled else 0,
        max_narrow_packed_prefill_tokens if dp_ep_narrow_enabled else 0,
    )


def _max_speculative_metadata_tokens(
    *,
    speculative_shapes: tuple[tuple[int, int], ...],
    packed_speculative_shapes: tuple[tuple[int, int], ...],
    split_packed_speculative_shapes: tuple[tuple[int, int], ...] | None = None,
    draft_tokens: int = 0,
    draft_block_size: int = 0,
    is_dfly2: bool = False,
    speculative_schedule: str = "fused",
    split_speculative_drafts: int = 0,
) -> int:
    """Largest ``tokens`` row count requested from ``Metadata.allocate`` across speculation rounds.

    ``Metadata.allocate`` sizes ``metadata.token_page_table`` by physical ``tokens`` (not logical
    ``samples``). Under packed/SA-16 verification (where ``verification_samples = 256 * 16 = 4096``),
    speculative rounds allocate at most ``max(batch, packed_tokens, proposal_batch * (widest + 1),
    proposal_batch * draft_block_size)`` token rows (1536 on SA-16 instead of 4096).
    """
    max_tokens = max((batch for batch, _ in speculative_shapes), default=0)
    if not draft_tokens or not packed_speculative_shapes:
        return max_tokens
    plan = _plan_speculative_packed_schedule(
        tuple(packed_speculative_shapes),
        speculative_schedule,
        draft_tokens=draft_tokens,
        is_dfly2=is_dfly2,
        split_draft_tokens=split_speculative_drafts,
        split_shapes=(
            None
            if split_packed_speculative_shapes is None
            else tuple(split_packed_speculative_shapes)
        ),
    )
    if plan.emit_fused:
        max_tokens = max(
            max_tokens,
            max((tokens for _, tokens in plan.sorted_packed), default=0),
        )
    if plan.emit_split:
        max_tokens = max(
            max_tokens,
            max((tokens for _, tokens in plan.split_packed), default=0),
        )
    block = (
        draft_block_size
        if draft_block_size > 0
        else (draft_tokens + 1 if is_dfly2 else draft_tokens)
    )
    for batch in plan.proposal_batches:
        depths = plan.proposal_depths_by_batch.get(batch, ())
        widest = depths[0] if depths else draft_tokens
        if is_dfly2 and not split_speculative_drafts:
            widest = max(widest, draft_tokens)
        max_tokens = max(max_tokens, batch * (widest + 1), batch * block)
    return max_tokens


def _max_dp_ep_routed_tokens(
    *,
    world_size: int,
    ep_slab_max_local: int,
    ep_tbo_slab_max_local: int = 0,
    ep_max_local_tokens: int = 0,
    ep_hetero_recv_tokens: int = 0,
    prefill_capacities: tuple[int, ...] = (),
    packed_prefill_shapes: tuple[tuple[int, int, int], ...] = (),
    packed_encoder_prefill_shapes: tuple[tuple[int, int, int], ...] = (),
    cp_prefill_catalog: Mapping[int, tuple[int, ...]] | None = None,
    coexec_capacities: tuple[int, ...] = (),
    batch_capacities: tuple[int, ...] = (),
    verification_samples: int = 0,
    speculative_shapes: tuple[tuple[int, int], ...] = (),
    packed_speculative_shapes: tuple[tuple[int, int], ...] = (),
    decoder_start: int | None = None,
    dp_ep_prefill_tbo: bool = False,
    dp_ep_verify_tbo: bool = False,
    overlap_enabled: bool = False,
    dp_ep_verify_tbo_min_tokens: int = DP_EP_VERIFY_TBO_MIN_TOKENS,
) -> int:
    """Exact maximum ``PreparedEpAllToAll.max_ep_tokens`` across the wide DP-EP catalog.

    When ``ep_max_local_tokens`` is positive (passing the coexec-safe single-strip peer cap),
    single-strip graphs within that cap bound their heterogeneous receive envelope at
    ``world_size * ep_max_local_tokens``. Graphs above the cap, multi-strip waves, and CP
    waves retain the existing runtime-slab bound.
    """
    if world_size <= 1 or ep_slab_max_local <= 0:
        return 0
    max_ep = 0

    def record_strip(
        strip_tokens: int,
        *,
        num_strips: int,
        use_dual_tbo: bool,
        single_strip_cap: bool = False,
    ) -> None:
        nonlocal max_ep
        if strip_tokens <= 0:
            return
        strip_cap = (
            min(ep_slab_max_local, ep_tbo_slab_max_local)
            if (use_dual_tbo and ep_tbo_slab_max_local > 0)
            else ep_slab_max_local
        )
        runtime_cap = world_size * strip_cap
        default_ep = world_size * min(strip_tokens, strip_cap)
        if ep_hetero_recv_tokens > 0:
            if num_strips == 1:
                resolved_hetero = ep_hetero_recv_tokens
                if (
                    single_strip_cap
                    and ep_max_local_tokens > 0
                    and strip_tokens <= ep_max_local_tokens
                ):
                    resolved_hetero = min(
                        resolved_hetero,
                        world_size * ep_max_local_tokens,
                    )
            else:
                resolved_hetero = min(ep_hetero_recv_tokens, runtime_cap)
            resolved = max(default_ep, min(resolved_hetero, runtime_cap))
        else:
            resolved = default_ep
        if resolved > max_ep:
            max_ep = resolved

    def record_mode(mode: str, tokens: int) -> None:
        if tokens <= 0:
            return
        st, num_strips, tbo_active = _dp_ep_tbo_strip_plan(
            mode,
            tokens,
            ep_slab_max_local,
            dp_ep_prefill_tbo=dp_ep_prefill_tbo,
            dp_ep_verify_tbo=dp_ep_verify_tbo,
            overlap_enabled=overlap_enabled,
            dp_ep_verify_tbo_min_tokens=dp_ep_verify_tbo_min_tokens,
        )
        use_dual_tbo = bool(tbo_active and ep_tbo_slab_max_local > 0 and st <= ep_tbo_slab_max_local)
        record_strip(st, num_strips=num_strips, use_dual_tbo=use_dual_tbo, single_strip_cap=True)

    for cap in prefill_capacities:
        record_mode("prefill", cap)
        if decoder_start is not None and cap > 128:
            suffix = decoder_suffix_capacity(1, cap, cap)
            if suffix > 0:
                record_mode("prefill", suffix)
    for batch_rows, req_tokens, packed in packed_prefill_shapes:
        record_mode("prefill", packed)
        if decoder_start is not None and packed > 128:
            suffix = decoder_suffix_capacity(batch_rows, req_tokens, packed)
            if suffix > 0:
                record_mode("prefill", suffix)
    for _, _, packed in packed_encoder_prefill_shapes:
        record_mode("prefill", packed)
    if cp_prefill_catalog:
        for cp_ws, caps in cp_prefill_catalog.items():
            if cp_ws <= 0:
                continue
            for cap in caps:
                st = cap // (2 * cp_ws)
                use_dual_tbo = bool(
                    dp_ep_prefill_tbo
                    and overlap_enabled
                    and ep_tbo_slab_max_local > 0
                    and st <= ep_tbo_slab_max_local
                )
                record_strip(st, num_strips=1, use_dual_tbo=use_dual_tbo)
    if coexec_capacities and ep_hetero_recv_tokens > 0:
        record_strip(1, num_strips=1, use_dual_tbo=False)
    for cap in batch_capacities:
        record_mode("decode", cap)
    verify_caps = [batch * width for batch, width in speculative_shapes]
    verify_caps.extend(packed for _, packed in packed_speculative_shapes)
    if not verify_caps and verification_samples > 0:
        verify_caps.append(verification_samples)
    for cap in verify_caps:
        record_mode("verify", cap)
    return max_ep


def _preseed_scored_candidates(examples, device, *, prefill, decode, narrow, dcp):
    """Declare the largest candidate backing before any graph retains a smaller view."""
    from hyperflare_recipes.components.mxfp4_indexer import (
        mxfp4_candidate_buffer_width,
    )

    rows = max(prefill, decode, narrow, dcp)
    declaration_tensor(
        examples,
        "attn.candidates",
        (rows, mxfp4_candidate_buffer_width()),
        torch.int32,
        device,
    )
    declaration_tensor(examples, "attn.candidate_counts", (rows,), torch.int32, device)


def _mla_norm_writes_scale_rows() -> bool:
    """Whether the installed b12x MLA norm still allocates ``mla.query.scale_rows``."""
    from hyperflare_recipes.components.mla_norm_quant import PreparedMLANormQuant

    return not PreparedMLANormQuant.supports_optional_outputs()


def _attention_has_mla_wo_layers(layers) -> bool:
    """True when any active layer uses pipelined ``mla_wo`` attention rows."""
    return any(
        isinstance(getattr(layer, "attention", None), Mapping)
        and ("compressor" in layer.attention or "index_q" in layer.attention)
        for layer in layers
    )


def _preseed_mla_declarations(
    examples,
    device,
    *,
    weights,
    config,
    specs,
    native_dense_activations: bool = False,
) -> int:
    """Declare MLA/QKV quantized-seam slabs at the catalog maximum before graph build.

    Mirrors the per-layer ``paired_mxfp8``/``use_norm_quant`` gate in
    ``PreparedAttention``: skip SM103 devices, non-1e-20 eps, unsupported MLA norm,
    non-MXFP8 weights, and the <=28-row A16 QKV fast path.  Returns the number of
    attention layers checked when declarations were written, else 0.
    """
    if not specs:
        return 0
    from b12x.quantization import mla_norm_mxfp8, mxfp8
    from hyperflare_recipes.components import sm103_projection

    if sm103_projection.is_sm103(device):
        return 0
    if getattr(weights.config, "text", {}).get("rms_norm_eps") != 1e-20:
        return 0
    if not mla_norm_mxfp8.is_supported(device):
        return 0
    max_rows = specs[0][1][0]
    if max_rows <= 28 and not native_dense_activations:
        return 0
    row_shard_attention = bool(getattr(config, "row_shard_attention", False))
    row_shard_layers = (
        frozenset(row_shard_attention_encoder_layers(config))
        if row_shard_attention else frozenset()
    )
    replicated = getattr(weights, "replicated_attention", None) or {}
    checked = 0
    for index, layer in enumerate(getattr(weights, "layers", ())):
        attention = getattr(layer, "attention", None)
        if not isinstance(attention, Mapping) or "qkv_a" not in attention:
            continue
        if index in row_shard_layers:
            replicated_layer = replicated.get(index) if isinstance(replicated, Mapping) else None
            q_b = replicated_layer.get("q_b_full") if isinstance(replicated_layer, Mapping) else None
        else:
            q_b = attention.get("q_b")
        if not (
            isinstance(getattr(attention["qkv_a"], "weight", None), mxfp8.MXFP8Rows)
            and isinstance(getattr(q_b, "weight", None), mxfp8.MXFP8Rows)
        ):
            return 0
        checked += 1
    if checked == 0:
        return 0
    dtypes = {"float8_e4m3fn": torch.float8_e4m3fn, "uint8": torch.uint8}
    for role, shape, dtype_name in specs:
        declaration_tensor(examples, role, shape, dtypes[dtype_name], device)
    return checked


def _preseed_decoder_suffix_examples(
    examples: dict,
    *,
    prefill_capacities: tuple[int, ...],
    packed_prefill_shapes: tuple[tuple[int, int, int], ...],
    decoder_start: int | None,
    output_world: int,
    world_size: int = 1,
    device,
    draft_config=None,
    speculative_shapes: tuple[tuple[int, int], ...] = (),
    packed_speculative_shapes: tuple[tuple[int, int], ...] = (),
    scoring: bool = False,
    preseed_boundary_suffix: bool = False,
    hidden_size: int = 5120,
    index_n_heads: int = 0,
    max_indexer_rows: int = 0,
    cp_prefill_catalog: Mapping[int, tuple[int, ...]] | None = None,
    cp_terminal_prefill_catalog: Mapping[int, tuple[int, ...]] | None = None,
    packed_encoder_prefill_shapes: tuple[tuple[int, int, int], ...] = (),
    compress_ratios: tuple[int, ...] | None = None,
    has_engram: bool = False,
    direct_engram_lookup: bool = False,
    max_ep_routed_tokens: int = 0,
    row_shard_attention: bool = False,
    preseed_window_cache: bool = False,
    dp_ep: bool = False,
    verify_layer_width: int = 0,
    verify_layer_bytes: int = 0,
) -> tuple[int, int]:
    """Pre-seed suffix scratch, DMA/CP gather, auxiliary, indexer, compressor, EP, verify, and context declarations.

    `declaration_tensor` only reuses an existing storage when the largest shape is declared
    first. Solo `terminal_prefill` (suffix capacity 128), `packed_prefill_shapes` (wide
    suffix capacities 256, 512, 1024, 2048), and `cp_prefill_catalog` (ascending CP2/CP4
    capacities) are constructed after or in ascending order, so pre-seeding at the exact
    catalog maximum gives single-slab sharing without changing graph order. Compact
    `verify.window_layer_staging` declarations are likewise seeded once at the packed
    verification catalog maximum because earlier graphs pin their slab in
    `PreparedAttention.window_cache` until preparation finalizers release examples.
    """
    max_suffix_cap = _max_decoder_suffix_capacity(
        prefill_capacities, packed_prefill_shapes, decoder_start=decoder_start
    )
    if max_suffix_cap > 0:
        _suffix_output_scratch(examples, max_suffix_cap, output_world, device, dp_ep=dp_ep)
        if preseed_boundary_suffix:
            max_boundary_cap = _max_boundary_suffix_capacity(
                prefill_capacities,
                packed_prefill_shapes,
                decoder_start=decoder_start,
                world_size=world_size,
            )
            if max_boundary_cap > 0:
                _boundary_suffix_gather_tensors(examples, max_boundary_cap, world_size, device)

    if max_indexer_rows > 0 and index_n_heads > 0:
        declaration_tensor(
            examples, "mxfp4_indexer.packed", (max_indexer_rows, index_n_heads, 64), torch.uint8, device
        )
        declaration_tensor(
            examples, "mxfp4_indexer.scales", (max_indexer_rows, index_n_heads, 4), torch.uint8, device
        ).fill_(127)

    if max_ep_routed_tokens > 0:
        declaration_tensor(
            examples, "dp_ep.routed", (max_ep_routed_tokens, hidden_size), torch.bfloat16, device
        )

    cp_entries = (
        tuple(
            (cp_ws, cap)
            for cp_ws, caps in cp_prefill_catalog.items()
            for cap in caps
            if cp_ws > 0 and cap > 0
        )
        if cp_prefill_catalog
        else ()
    )
    ratios = (1, 2) if compress_ratios is None else tuple(compress_ratios)
    has_r1 = 1 in ratios
    has_r2 = 2 in ratios
    max_cp_half = 0
    if cp_entries:
        max_cp_tokens = max(cap for _, cap in cp_entries)
        max_cp_half = max_cp_tokens // 2
        max_cp_st = max(cap // (2 * cp_ws) for cp_ws, cap in cp_entries)
        max_out_ws, max_out_cap = max(cp_entries, key=lambda item: (item[1], item[0]))
        max_out_st = max_out_cap // (2 * max_out_ws)
        max_kv_factor = 5 if has_r2 else (2 if has_r1 else 1)
        if max_kv_factor > 1 and max_cp_st > 0:
            declaration_tensor(
                examples, "cp_ep.kv_p2p_in", (max_kv_factor * max_cp_st, 512), torch.bfloat16, device
            )
        if max_out_st > 0:
            declaration_tensor(
                examples,
                "cp_ep.kv_cols_out",
                (max_kv_factor * max_out_st, 512 * max_out_ws),
                torch.bfloat16,
                device,
            )
        from hyperflare_recipes.components.engram_row_shard_lookup import (
            cp_engram_lookup_preseed_shape,
        )

        engram_lookup_shape = cp_engram_lookup_preseed_shape(
            has_engram=has_engram,
            max_cp_tokens=max_cp_tokens,
            direct_row_shard_lookup=direct_engram_lookup,
        )
        if engram_lookup_shape is not None:
            declaration_tensor(
                examples, "cp_ep.engram_lookup", engram_lookup_shape, torch.bfloat16, device
            )
        boundary_has_r1 = (
            decoder_start is not None
            and (
                compress_ratios is None
                or (0 <= decoder_start < len(ratios) and ratios[decoder_start] == 1)
            )
        )
        if boundary_has_r1 and max_cp_st > 0 and max_out_st > 0:
            declaration_tensor(
                examples, "cp_ep.boundary_val_in", (max_cp_st, 512), torch.bfloat16, device
            )
            declaration_tensor(
                examples,
                "cp_ep.boundary_val_cols_out",
                (max_out_st, 512 * max_out_ws),
                torch.bfloat16,
                device,
            )
        if cp_terminal_prefill_catalog:
            terminal_rows = cp_terminal_suffix_gather_rows(CP_TERMINAL_SUFFIX_TOKENS)
            for cp_ws, caps in sorted(cp_terminal_prefill_catalog.items()):
                if not caps:
                    continue
                declaration_tensor(
                    examples,
                    f"cp_ep.suffix_state_in.{cp_ws}",
                    (terminal_rows, 512),
                    torch.bfloat16,
                    device,
                )
                declaration_tensor(
                    examples,
                    f"cp_ep.suffix_state_out.{cp_ws}",
                    (terminal_rows, 512 * cp_ws),
                    torch.bfloat16,
                    device,
                )
        max_cp_window_half = max((cap // 2 for cp_ws, cap in cp_entries if cp_ws > 2), default=0)
        if max_cp_window_half > 0:
            declaration_tensor(
                examples, "row_shard.window_values", (max_cp_window_half, 512), torch.bfloat16, device
            )
            if has_r1 or has_r2:
                declaration_tensor(
                    examples, "row_shard.index_keys", (max_cp_window_half, 128), torch.bfloat16, device
                )
                declaration_tensor(
                    examples, "row_shard.normalized_keys", (max_cp_window_half, 128), torch.bfloat16, device
                )
    # Compressor roles are shared by every prefill catalog, including non-CP and
    # narrow catalogs where `cp_entries` is empty.  Pre-seed them outside the CP
    # gate so ascending/smaller graph construction reuses one max slab.
    max_prefill_cap = max(prefill_capacities, default=0)
    max_non_cp_compressor = max(
        max_prefill_cap // 2 if row_shard_attention else max_prefill_cap,
        max((packed for _, _, packed in packed_prefill_shapes), default=0),
        max((packed for _, _, packed in packed_encoder_prefill_shapes), default=0),
    )
    max_compressor_tokens = max(max_non_cp_compressor, max_cp_half)
    if max_compressor_tokens > 0 and (has_r1 or has_r2):
        if has_r1:
            declaration_tensor(
                examples, "compressor.values.r1", (max_compressor_tokens, 512), torch.bfloat16, device
            )
        if has_r2:
            if _uses_fused_compressor_vg():
                declaration_tensor(
                    examples, "compressor.vg.r2", (max_compressor_tokens, 1024), torch.float32, device
                )
            else:
                declaration_tensor(
                    examples, "compressor.values.r2", (max_compressor_tokens, 512), torch.float32, device
                )
                declaration_tensor(
                    examples, "compressor.gates", (max_compressor_tokens, 512), torch.float32, device
                )
        declaration_tensor(
            examples, "compressor.output", (max_compressor_tokens, 512), torch.bfloat16, device
        )
        declaration_tensor(
            examples, "compressor.emitted", (max_compressor_tokens,), torch.bool, device
        )
        declaration_tensor(
            examples, "compressor.slots", (max_compressor_tokens,), torch.int64, device
        )

    if preseed_window_cache:
        window_cache_bytes = max(
            (
                *(1 * (128 + cap) * 528 for cap in prefill_capacities),
                *(1 * (128 + cap) * 528 for _, cap in cp_entries),
                *(batch * (128 + req) * 528 for batch, req, _ in packed_prefill_shapes),
                *(batch * (128 + req) * 528 for batch, req, _ in packed_encoder_prefill_shapes),
            ),
            default=0,
        )
        if window_cache_bytes > 0:
            declaration_tensor(
                examples, "attention.window_cache", (1, window_cache_bytes), torch.uint8, device
            )

    if verify_layer_bytes > 0 and 0 < verify_layer_width <= 128:
        declaration_tensor(
            examples,
            "verify.window_layer_staging",
            (1, verify_layer_bytes),
            torch.uint8,
            device,
        )

    max_aux_rows = 0
    if draft_config is not None:
        max_aux_rows = _max_decoder_auxiliary_rows(
            prefill_capacities,
            packed_prefill_shapes,
            decoder_start=decoder_start,
            speculative_shapes=speculative_shapes,
            packed_speculative_shapes=packed_speculative_shapes,
            scoring=scoring,
        )
        if max_aux_rows > 0:
            aux_shape, aux_dtype = decoder_auxiliary_spec(max_aux_rows, draft_config, hidden_size=hidden_size)
            _decoder_auxiliary_tensor(examples, aux_shape, aux_dtype, output_world, device)
            draft_layers = getattr(draft_config, "layers", 0)
            if not isinstance(draft_config, DFly2Config) and draft_layers > 0:
                local_hidden = (
                    hidden_size // output_world
                    if output_world > 1 and hidden_size % output_world == 0
                    else None
                )
                reuse_routed = context_scratch_reuses_routed(
                    max_aux_rows,
                    hidden_size,
                    draft_layers,
                    routed_scratch_elements(examples, device),
                    local_hidden=local_hidden,
                )
                if not reuse_routed:
                    # Preseed only projected/main plus dedicated fallback roles;
                    # kv/normalized share projected and output-sharded
                    # local_projected shares main when the lifetime plan fits.
                    preseed_context_scratch_declarations(
                        examples,
                        declaration_tensor,
                        rows=max_aux_rows,
                        hidden_size=hidden_size,
                        draft_layers=draft_layers,
                        output_world=output_world,
                        device=device,
                        bfloat16=torch.bfloat16,
                    )
                declaration_tensor(
                    examples, CONTEXT_SLOTS_ROLE, (max_aux_rows,), torch.int64, device
                ).fill_(-1)

    return max_suffix_cap, max_aux_rows


def _default_parameters() -> DeepSeek41Parameters:
    return DeepSeek41Parameters(
        max_concurrency=32,
        max_concurrency_limit=MAX_CONCURRENCY,
        prefill_chunk=4096,
        mla_compute_mode="auto",
        expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=64,
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    )


def _context_gather_runtime(config, group, device, *, coordinator, core_storage, collective=None):
    """Allocate a BF16 column-gather channel for output-sharded ``mtp.0.main_proj``."""
    world = len(config.devices)
    if not config.dspark or config.dp_ep or world < 2 or coordinator is None or 5120 % (world * 64) != 0:
        return None
    if coordinator.spans_hosts:
        return collective
    return create_all_gather_runtime(
        group, device, max_rows=max(128, config.decode_tokens, config.packed_prefill_max_tokens), columns=5120,
        ipc=core_storage.peer_storage)


def _prepare_draft(*args, draft_vocabulary_runtime, vocabulary_runtime=None,
                   logit_slice=None, backbone=None, **kwargs):
    # Fixed-width PCIe channels distinguish FP32 target words from BF16 proposals.
    runtime = vocabulary_runtime if draft_vocabulary_runtime is None else draft_vocabulary_runtime
    return PreparedDraft(*args, vocabulary_runtime=runtime,
                         logit_slice=logit_slice, backbone=backbone, **kwargs)


def _forward_factories(mla_compute_mode, *, vision,
                       draft_vocabulary_runtime=None, kv_runtime=None, examples=None,
                       metadata_examples=None,
                       row_shard_prefill=False, row_shard_attention=False, dfly2=False,
                       dp_ep: bool = False, ep_runtime=None, ep_runtime_alt=None,
                       prefill_ep_runtime=None, prefill_ep_runtime_alt=None,
                       draft_ep_runtime=None,
                       ep_dispatch_codec: str = "mxfp8",
                       prefill_ep_dispatch_codec: str = "mxfp8",
                       ep_hetero_recv_tokens: int = 0,
                       ep_max_local_tokens: int = 0,
                       dp_ep_tbo_reserve_sms: int = 8,
                       dp_ep_prefill_tbo: bool = False,
                       dp_ep_verify_tbo_min_tokens: int = DP_EP_VERIFY_TBO_MIN_TOKENS,
                       dp_ep_verify_tbo: bool = False,
                       ep_local_only: bool = False,
                       ep_expert_layout: str = "interleaved",
                       ep_rank_tensor: torch.Tensor | None = None,
                       prefill_w4a4_mx: bool = False,
                       prefill_w4a4_mx_p1_only: bool = False,
                       dp_ep_verify_w4a4_mx: bool = False,
                       dp_ep_verify_w4a4_mx_p1_only: bool = False,
                       dp_ep_verify_w4a4_mx_min_tokens: int = 128,
                       draft_w4a4_mx: bool = False,
                       dcp_decode: DcpDecodeContext | None = None):
    """Bind attention arithmetic and the proposal head's BF16 gather channel."""
    draft_factory = (
        partial(PreparedDFly2Draft, mla_compute_mode=mla_compute_mode, examples=examples)
        if dfly2 else
        partial(_prepare_draft, draft_vocabulary_runtime=draft_vocabulary_runtime,
                mla_compute_mode=mla_compute_mode, examples=examples,
                dp_ep=dp_ep, ep_runtime=draft_ep_runtime,
                ep_dispatch_codec=ep_dispatch_codec,
                ep_hetero_recv_tokens=ep_hetero_recv_tokens,
                ep_local_only=ep_local_only,
                ep_expert_layout=ep_expert_layout,
                ep_rank_tensor=ep_rank_tensor,
                prefill_w4a4_mx=prefill_w4a4_mx,
                draft_w4a4_mx=draft_w4a4_mx,
                prefill_w4a4_mx_p1_only=prefill_w4a4_mx_p1_only)
    )
    return (partial(PreparedDecoder, vision=vision, mla_compute_mode=mla_compute_mode,
                    kv_runtime=kv_runtime, examples=examples,
                    metadata_examples=metadata_examples,
                    row_shard_prefill=row_shard_prefill,
                    row_shard_attention=row_shard_attention,
                    dp_ep=dp_ep, ep_runtime=ep_runtime,
                    ep_runtime_alt=ep_runtime_alt,
                    prefill_ep_runtime=prefill_ep_runtime,
                    prefill_ep_runtime_alt=prefill_ep_runtime_alt,
                    ep_dispatch_codec=ep_dispatch_codec,
                    prefill_ep_dispatch_codec=prefill_ep_dispatch_codec,
                    ep_hetero_recv_tokens=ep_hetero_recv_tokens,
                    ep_max_local_tokens=ep_max_local_tokens,
                    dp_ep_tbo_reserve_sms=dp_ep_tbo_reserve_sms,
                    dp_ep_prefill_tbo=dp_ep_prefill_tbo,
                    dp_ep_verify_tbo_min_tokens=dp_ep_verify_tbo_min_tokens,
                    dp_ep_verify_tbo=dp_ep_verify_tbo,
                    ep_local_only=ep_local_only,
                    ep_expert_layout=ep_expert_layout,
                    ep_rank_tensor=ep_rank_tensor,
                    prefill_w4a4_mx=prefill_w4a4_mx,
                    prefill_w4a4_mx_p1_only=prefill_w4a4_mx_p1_only,
                    dp_ep_verify_w4a4_mx=dp_ep_verify_w4a4_mx,
                    dp_ep_verify_w4a4_mx_p1_only=dp_ep_verify_w4a4_mx_p1_only,
                    dp_ep_verify_w4a4_mx_min_tokens=dp_ep_verify_w4a4_mx_min_tokens,
                    dcp_decode=dcp_decode),
            draft_factory)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: DeepSeek41Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0, 1, 2, 3)
    # Device ordinals are host-local when each rank runs on its own Spark.
    hosts: tuple[str, ...] | None = None
    context: int = 1048576
    minimum_pages: int = 8
    # An explicit cache capacity makes memory comparisons independent of automatic sizing.
    kv_pages: int | None = None
    draft_checkpoint: str | None = None
    speculation_reference_graphs: bool = False
    sm103: SM103Config | None = None
    lcm_shards: int | None = None
    trellismx_sidecar_sha256: str | None = None
    trellismx_source: object | None = None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def dspark(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_method(self) -> str | None:
        return None if self.parameters.speculation is None else self.parameters.speculation.method

    @property
    def draft_body_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_body_quantization

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def markov_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.markov_head_quantization

    @property
    def vocabulary_parallel_sampling(self) -> bool:
        return self.parameters.vocabulary_parallel_sampling

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def steering_sidecar(self) -> str | None:
        return self.parameters.steering_sidecar

    @property
    def expert_scale_compression(self) -> str | None:
        return self.parameters.expert_scale_compression.encoding

    @property
    def mla_compute_mode(self) -> str:
        return self.parameters.mla_compute_mode

    @property
    def row_shard_prefill(self) -> bool:
        return self.parameters.row_shard_prefill

    @property
    def row_shard_attention(self) -> bool:
        return self.parameters.row_shard_attention

    @property
    def tiered_moe_offload(self):
        return self.parameters.tiered_moe_offload

    @property
    def packed_prefill(self) -> bool:
        return self.parameters.packed_prefill

    @property
    def wide_packed_prefill(self) -> bool:
        return bool(getattr(self.parameters, "wide_packed_prefill", False))

    @property
    def full_4k_packed_prefill(self) -> bool:
        return bool(getattr(self.parameters, "full_4k_packed_prefill", False))

    @property
    def prefill_w4a4_mx(self) -> bool:
        return bool(getattr(self.parameters, "prefill_w4a4_mx", False))

    @property
    def prefill_w4a4_mx_p1_only(self) -> bool:
        return bool(getattr(self.parameters, "prefill_w4a4_mx_p1_only", False))

    @property
    def dp_ep_verify_w4a4_mx(self) -> bool:
        return bool(getattr(self.parameters, "dp_ep_verify_w4a4_mx", False))

    @property
    def dp_ep_verify_w4a4_mx_p1_only(self) -> bool:
        return bool(getattr(self.parameters, "dp_ep_verify_w4a4_mx_p1_only", False))

    @property
    def dp_ep_verify_w4a4_mx_min_tokens(self) -> int:
        return int(getattr(self.parameters, "dp_ep_verify_w4a4_mx_min_tokens", 128))

    @property
    def draft_w4a4_mx(self) -> bool:
        return bool(getattr(self.parameters, "draft_w4a4_mx", False))

    @property
    def interleaved_kv_pages(self) -> bool:
        return bool(getattr(self.parameters, "interleaved_kv_pages", False))

    @property
    def packed_prefill_shapes(self) -> tuple[tuple[int, int, int], ...]:
        """Compact text-only multi-request ``terminal_prefill`` `(B, W_req, P)` shapes."""
        return _packed_prefill_shapes(
            enabled=self.packed_prefill,
            max_active=self.max_active,
            request_capacity=self.request_capacity,
            prefill_chunk_size=self.prefill_chunk_size,
            include_wide=self.wide_packed_prefill,
            include_full_4k=self.full_4k_packed_prefill,
        )

    @property
    def packed_encoder_prefill_shapes(self) -> tuple[tuple[int, int, int], ...]:
        """Packed multi-request EncoderOnly (`kind="prefill"`) `(B, W_req, P)` shapes."""
        return _packed_encoder_prefill_shapes(
            enabled=self.packed_prefill and self.full_4k_packed_prefill,
            max_active=self.max_active,
            request_capacity=self.request_capacity,
            prefill_chunk_size=self.prefill_chunk_size,
        )

    @property
    def packed_prefill_max_tokens(self) -> int:
        return packed_prefill_max_tokens(self.packed_prefill_shapes)

    @property
    def packed_prefill_max_batch(self) -> int:
        return packed_prefill_max_batch(self.packed_prefill_shapes)

    @property
    def packed_verification(self) -> bool:
        return bool(self.parameters.speculation and self.parameters.speculation.packed_verification)

    @property
    def speculative_schedule(self) -> str:
        return self.parameters.speculative_schedule

    @property
    def split_speculative_drafts(self) -> int:
        return self.parameters.split_speculative_drafts

    @property
    def sa_extension_depth(self) -> int:
        return self.parameters.sa_extension_depth

    @property
    def resolved_split_drafts(self) -> int:
        """Resolved draft depth for split speculative graphs, or 0 when speculation is disabled."""
        if not self.draft_tokens:
            return 0
        return self.split_speculative_drafts or self.draft_tokens

    @property
    def wide_split_packed_speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        """Split packed speculative shapes emitted on the wide catalog, including SA-extended rungs."""
        base = _split_packed_shapes(self.packed_speculative_shapes, self.split_speculative_drafts)
        if not (self.dspark and self.sa_extension_depth and self.speculative_schedule in ("split", "both")):
            return base
        max_cap = max(
            (tokens for _, tokens in self.packed_speculative_shapes),
            default=self.speculative_token_capacity or 0,
        )
        sa_shapes = _sa_extended_split_packed_shapes(
            base,
            split_draft_tokens=self.resolved_split_drafts,
            sa_extension_depth=self.sa_extension_depth,
            max_token_capacity=max_cap,
        )
        return _sa_demand_aligned_split_packed_shapes(
            sa_shapes,
            split_draft_tokens=self.resolved_split_drafts,
            sa_extension_depth=self.sa_extension_depth,
            max_token_capacity=max_cap,
        )

    @property
    def emitted_packed_speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        """Packed speculative `(batch, packed_tokens)` shapes emitted on the wide catalog."""
        if self.speculative_schedule == "split" and (self.split_speculative_drafts or self.sa_extension_depth):
            return self.wide_split_packed_speculative_shapes
        return self.packed_speculative_shapes

    @property
    def narrow_split_packed_speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        """Split packed speculative shapes emitted on the narrow catalog, including SA-extended rungs."""
        sizing = self.narrow_sizing
        return () if sizing is None else sizing.split_packed_speculative_shapes

    @property
    def emitted_narrow_packed_speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        """Packed speculative `(batch, packed_tokens)` shapes emitted on the narrow catalog."""
        if self.speculative_schedule == "split" and (self.split_speculative_drafts or self.sa_extension_depth):
            return self.narrow_split_packed_speculative_shapes
        return self.narrow_packed_speculative_shapes

    @property
    def exported_speculative_widths(self) -> tuple[int, ...]:
        widths = tuple(self.speculative_widths)
        if not self.dspark:
            return widths
        sa_ext_d = (
            getattr(self, "sa_extension_depth", 0)
            if self.speculative_schedule in ("split", "both")
            else 0
        )
        if not self.split_speculative_drafts and not sa_ext_d:
            return widths
        resolved_split = getattr(self, "resolved_split_drafts", self.split_speculative_drafts)
        split_width = resolved_split + 1
        verify_width = split_width + sa_ext_d
        if self.speculative_schedule == "split":
            base = {*(w for w in widths if w <= split_width), 1, split_width}
            if sa_ext_d:
                base.add(verify_width)
            return tuple(sorted(base))
        out = {*widths, split_width}
        if sa_ext_d:
            out.add(verify_width)
        return tuple(sorted(out))

    @property
    def exported_speculative_token_capacity(self) -> int:
        widths = self.exported_speculative_widths
        max_width = max(widths)
        base = speculative_token_capacity(
            self.max_active, max_width, self.speculative_token_capacity
        )
        if self.dspark and self.split_speculative_drafts and self.speculative_schedule == "split":
            raw_cap = (
                self.parameters.speculation.token_capacity
                if self.parameters.speculation is not None
                else None
            )
            if raw_cap is None:
                return speculative_token_capacity(self.max_active, max_width, None)
            split_cap = max(max_width, self.request_capacity * max_width)
            return min(base, split_cap)
        return base

    @property
    def packed_grammar_mask(self) -> bool:
        return self.parameters.packed_grammar_mask

    @property
    def proposal_probabilities_dtype(self) -> str:
        return self.parameters.proposal_probabilities_dtype

    @property
    def draft_prefix_selection(self) -> str:
        if self.parameters.speculation is None:
            return "cpu"
        return self.parameters.speculation.draft_prefix_selection

    @property
    def dp_ep(self) -> bool:
        return self.parameters.dp_ep

    @property
    def ep_dispatch_codec(self) -> str:
        return self.parameters.ep_dispatch_codec

    @property
    def ep_combine_codec(self) -> str:
        return self.parameters.ep_combine_codec

    @property
    def prefill_ep_dispatch_codec(self) -> str:
        return self.parameters.effective_prefill_ep_dispatch_codec

    @property
    def prefill_ep_combine_codec(self) -> str:
        return self.parameters.effective_prefill_ep_combine_codec

    @property
    def prefill_dma_codec(self) -> str:
        return self.parameters.prefill_dma_codec

    @property
    def dp_ep_narrow_dma_mxfp8(self) -> bool:
        return bool(self.parameters.dp_ep_narrow_dma_mxfp8)

    @property
    def ep_expert_layout(self) -> str:
        return self.parameters.ep_expert_layout

    @property
    def ep_shadow_experts(self) -> int:
        return int(self.parameters.ep_shadow_experts)

    @property
    def ep_shadow_profile(self) -> str | None:
        return self.parameters.ep_shadow_profile

    @property
    def ep_shadow_layer_experts(self) -> str | None:
        return getattr(self.parameters, "ep_shadow_layer_experts", None)

    @property
    def ep_shadow_layer_budgets(self) -> tuple[int, ...] | None:
        resolver = getattr(self.parameters, "_ep_shadow_layer_budgets", None)
        return resolver() if callable(resolver) else None

    @property
    def ep_streaming_bar1(self) -> bool:
        resolver = getattr(self.parameters, "effective_ep_streaming_bar1", None)
        if callable(resolver):
            return bool(resolver())
        return bool(self.dp_ep and ep_all_to_all_supports_streaming_bar1())

    @property
    def ep_max_local_tokens(self) -> int:
        return self.parameters.effective_ep_max_local_tokens(len(self.devices))

    @property
    def ep_slab_max_local_tokens(self) -> int:
        return self.parameters.effective_ep_slab_max_local_tokens(len(self.devices))

    @property
    def ep_tbo_slab_max_local_tokens(self) -> int:
        return self.parameters.effective_ep_tbo_slab_max_local_tokens(len(self.devices))

    @property
    def ep_hetero_recv_tokens(self) -> int:
        return self.parameters.ep_hetero_recv_tokens

    @property
    def ep_hetero_peer_max_tokens(self) -> int:
        return self.parameters.effective_ep_hetero_peer_max_tokens(len(self.devices))

    @property
    def dp_ep_tbo_reserve_sms(self) -> int:
        return int(self.parameters.dp_ep_tbo_reserve_sms)

    @property
    def dp_ep_narrow_max_fleet_concurrency(self) -> int:
        return self.parameters.dp_ep_narrow_max_fleet_concurrency

    @property
    def dp_ep_prefill_tbo(self) -> bool:
        return bool(self.parameters.dp_ep_prefill_tbo)

    @property
    def dp_ep_verify_tbo(self) -> bool:
        return bool(self.parameters.dp_ep_verify_tbo)

    @property
    def dp_ep_verify_tbo_min_tokens(self) -> int:
        effective = getattr(self.parameters, "effective_dp_ep_verify_tbo_min_tokens", None)
        if callable(effective):
            return int(effective(len(self.devices)))
        return int(self.parameters.dp_ep_verify_tbo_min_tokens)

    @property
    def dp_ep_coexec_prefill(self) -> bool:
        return bool(self.parameters.dp_ep_coexec_prefill)

    @property
    def dp_ep_cp_prefill(self) -> bool:
        return bool(self.parameters.dp_ep_cp_prefill)

    @property
    def cp_prefill_catalog(self) -> dict[int, tuple[int, ...]]:
        if not (self.dp_ep and self.dp_ep_cp_prefill):
            return {}
        return self.parameters.effective_cp_prefill_capacities(
            world_size=len(self.devices),
            ep_max_local_tokens=self.ep_slab_max_local_tokens,
            context=self.context,
        )

    @property
    def max_cp_prefill_tokens(self) -> int:
        return max((max(caps) for caps in self.cp_prefill_catalog.values() if caps), default=0)

    @property
    def cp_terminal_prefill_catalog(self) -> dict[int, tuple[int, ...]]:
        if not (self.dp_ep and self.dp_ep_cp_prefill):
            return {}
        return cp_terminal_prefill_capacities(
            self.cp_prefill_catalog,
            self.prefill_chunk_size,
            world_size=len(self.devices),
        )

    @property
    def max_cp_terminal_prefill_tokens(self) -> int:
        return max(
            (max(caps) for caps in self.cp_terminal_prefill_catalog.values() if caps),
            default=0,
        )

    @property
    def dp_ep_cp_sharded_kv_decode(self) -> bool:
        return bool(self.parameters.dp_ep_cp_sharded_kv_decode)

    @property
    def cp_sharded_kv_decode_group_size(self) -> int:
        if not (self.dp_ep and self.dp_ep_cp_sharded_kv_decode and len(self.devices) in (2, 4)):
            return 0
        return len(self.devices)

    @property
    def cp_sharded_kv_decode_capacities(self) -> tuple[int, ...]:
        if not (self.dp_ep and self.dp_ep_cp_sharded_kv_decode):
            return ()
        return self.parameters.effective_cp_sharded_kv_decode_capacities(world_size=len(self.devices))

    @property
    def cp_sharded_kv_decode_speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not (self.dspark and self.dp_ep and self.dp_ep_cp_sharded_kv_decode):
            return ()
        return tuple((batch, 1) for batch in self.cp_sharded_kv_decode_capacities)

    @property
    def cp_sharded_kv_decode_packed_speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not (self.dspark and self.draft_tokens and self.dp_ep and self.dp_ep_cp_sharded_kv_decode):
            return ()
        caps = frozenset(self.cp_sharded_kv_decode_capacities)
        return tuple(shape for shape in self.narrow_packed_speculative_shapes if shape[0] in caps)

    @property
    def cp_sharded_kv_decode_split_packed_speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not (self.dspark and self.draft_tokens and self.dp_ep and self.dp_ep_cp_sharded_kv_decode):
            return ()
        caps = frozenset(self.cp_sharded_kv_decode_capacities)
        return tuple(shape for shape in self.narrow_split_packed_speculative_shapes if shape[0] in caps)

    @property
    def cp_sharded_kv_decode_max_tokens(self) -> int:
        return max(
            max(self.cp_sharded_kv_decode_capacities, default=0),
            max((tokens for _, tokens in self.cp_sharded_kv_decode_packed_speculative_shapes), default=0),
            max((tokens for _, tokens in self.cp_sharded_kv_decode_split_packed_speculative_shapes), default=0),
        )

    @property
    def dp_ep_narrow_enabled(self) -> bool:
        return bool(self.dp_ep and self.dp_ep_narrow_max_fleet_concurrency > 0 and len(self.devices) > 1)

    @property
    def narrow_vocabulary_parallel_sampling(self) -> bool:
        return bool(
            self.dp_ep_narrow_enabled
            and len(self.devices) in self.parameters.vocabulary_parallel_world_sizes
            and self.markov_head_quantization != "nvfp4"
        )

    def __post_init__(self):
        if not isinstance(self.parameters, DeepSeek41Parameters):
            raise TypeError("DeepSeek V4.1 PreparationConfig requires DeepSeek41Parameters")
        if self.speculative_method not in (None, "dspark", "dfly2"):
            raise ValueError("DeepSeek V4.1 speculative method must be None, 'dspark', or 'dfly2'")
        if self.mtp_only and (not self.dspark
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if (self.draft_head_quantization is not None or self.markov_head_quantization is not None
                or self.draft_body_quantization is not None) and (not self.dspark or self.draft_tokens < 1):
            raise ValueError("draft precision overrides require positive learned draft depth")
        if self.is_dfly2:
            if self.dp_ep:
                raise ValueError("DeepSeek V4.1 DFly2 cannot accompany dp_ep")
            if not self.draft_tokens:
                raise ValueError("DeepSeek V4.1 DFly2 requires positive draft depth")
            if max(self.speculative_widths) > 6:
                raise ValueError("DeepSeek V4.1 DFly2-B6 supports at most five draft tokens")
            if not self.draft_checkpoint:
                raise ValueError("DeepSeek V4.1 DFly2 requires a resolved draft checkpoint")
            if not self.vocabulary_parallel_sampling:
                raise ValueError("DeepSeek V4.1 DFly2 requires --vocabulary-parallel-sampling")
            if self.markov_head_quantization is not None:
                raise ValueError("DeepSeek V4.1 DFly2 has no Markov transition head")
            if self.draft_body_quantization not in (None, "mxfp8"):
                raise ValueError("DeepSeek V4.1 DFly2 draft body quantization must be None or 'mxfp8'")
        else:
            if self.speculative_widths and max(self.speculative_widths) > 8:
                raise ValueError("DeepSeek V4.1 draft model supports at most seven draft tokens")
            if self.draft_body_quantization is not None:
                raise ValueError("DeepSeek V4.1 draft body quantization requires --speculative-method dfly2")
        from hyperflare_recipes.components.compressed_mla import validate_mla_compute_mode

        validate_mla_compute_mode(self.mla_compute_mode)
        self.speculative_shapes
        self.packed_speculative_shapes
        drafting = self.dspark and self.draft_tokens > 0
        if drafting:
            if not self.packed_verification or self.draft_prefix_selection != "gpu":
                raise ValueError("DeepSeek V4.1 DSpark requires packed GPU draft prefix selection")
            if self.speculative_fixed_width is not None or self.speculation_reference_graphs:
                raise ValueError("DeepSeek V4.1 DSpark requires adaptive packed GPU rounds")
        elif self.packed_verification or self.draft_prefix_selection != "cpu" or self.speculation_reference_graphs:
            raise ValueError("packed GPU speculation requires positive DSpark draft depth")
        if self.expert_scale_compression not in (None, "csf"):
            raise ValueError("DeepSeek V4.1 expert scale compression must be None or 'csf'")
        if self.parameters.vision is not None:
            if type(self.parameters.vision.language_model_only) is not bool:
                raise TypeError("language_model_only must be a boolean")
            if self.parameters.vision.language_model_only and (
                self.image_concurrency or self.parameters.vision.image_concurrency is not None
            ):
                raise ValueError("--language-model-only cannot accompany --image-concurrency")
        if type(self.stream_overlap) is not bool:
            raise TypeError("stream_overlap must be a boolean")
        if self.row_shard_attention and not self.row_shard_prefill:
            raise ValueError("row_shard_attention requires row_shard_prefill")
        if self.tiered_moe_offload.enabled and self.row_shard_prefill:
            raise ValueError("tiered_moe_offload cannot accompany row_shard_prefill")
        if self.tiered_moe_offload.enabled and self.wide_packed_prefill:
            raise ValueError("tiered_moe_offload cannot accompany wide_packed_prefill")
        if self.prefill_dma_codec != "bf16" and not self.parameters._pcie_dma_supports_wire_codec(
            prefill_dma_wire_mode(self.prefill_dma_codec)
        ):
            raise ValueError(
                f"--prefill-dma-codec {self.prefill_dma_codec} requires b12x.comm.pcie.DmaAllReduce "
                f"fp8={prefill_dma_wire_mode(self.prefill_dma_codec)!r} support in the installed flashinfer package"
            )
        if self.prefill_dma_codec != "bf16" and self.dp_ep_narrow_dma_mxfp8:
            raise ValueError(
                "--prefill-dma-codec compressed modes cannot be combined with --dp-ep-narrow-dma-mxfp8"
            )
        if self.speculative_schedule not in ("fused", "split", "both"):
            raise ValueError("speculative_schedule must be 'fused', 'split', or 'both'")
        if type(self.split_speculative_drafts) is not int or self.split_speculative_drafts < 0:
            raise ValueError("--split-speculative-drafts must be a non-negative integer")
        if self.split_speculative_drafts > self.draft_tokens:
            raise ValueError(
                f"--split-speculative-drafts ({self.split_speculative_drafts}) cannot exceed"
                f" configured draft_tokens ({self.draft_tokens})"
            )
        if self.split_speculative_drafts and self.speculative_schedule == "fused":
            raise ValueError("--split-speculative-drafts requires --speculative-schedule split or both")
        if type(self.sa_extension_depth) is not int or self.sa_extension_depth < 0:
            raise ValueError("--sa-extension-depth must be a non-negative integer")
        if self.sa_extension_depth:
            if not self.dp_ep:
                raise ValueError("--sa-extension-depth requires --dp-ep")
            if self.speculative_schedule == "fused":
                raise ValueError("--sa-extension-depth requires --speculative-schedule split or both")
            if not drafting:
                raise ValueError("--sa-extension-depth requires positive learned draft depth")
            if self.resolved_split_drafts + self.sa_extension_depth > 15:
                raise ValueError(
                    f"resolved split draft depth ({self.resolved_split_drafts}) + --sa-extension-depth"
                    f" ({self.sa_extension_depth}) exceeds maximum total draft depth 15 (width 16)"
                )
        if type(self.packed_grammar_mask) is not bool:
            raise TypeError("packed_grammar_mask must be a boolean")
        if self.speculative_schedule != "fused" and not drafting:
            raise ValueError("--speculative-schedule requires positive learned draft depth")
        if self.packed_grammar_mask and self.speculative_schedule == "fused":
            raise ValueError("--packed-grammar-mask requires --speculative-schedule split or both")
        if self.proposal_probabilities_dtype not in ("auto", "float32", "bfloat16"):
            raise ValueError("proposal_probabilities_dtype must be 'auto', 'float32', or 'bfloat16'")
        if self.proposal_probabilities_dtype != "auto" and not drafting:
            raise ValueError("--proposal-probabilities-dtype requires positive learned draft depth")
        if self.proposal_probabilities_dtype == "bfloat16" and not block_scaled_proposal_probabilities_enabled(
            is_dfly2=self.is_dfly2,
            vocabulary_parallel_sampling=self.vocabulary_parallel_sampling,
            markov_head_quantization=self.markov_head_quantization,
            proposal_probabilities_dtype="bfloat16",
        ):
            raise ValueError(
                "--proposal-probabilities-dtype bfloat16 requires full-vocabulary DSpark without NVFP4 Markov head"
            )
        if self.dp_ep:
            if self.tiered_moe_offload.enabled:
                raise ValueError("tiered_moe_offload cannot accompany dp_ep")
            if self.tiered_moe_offload.extents_dir is not None:
                raise ValueError("tiered_moe_offload extents_dir cannot accompany dp_ep")
            if self.row_shard_prefill or self.row_shard_attention:
                raise ValueError("row_shard_prefill and row_shard_attention cannot accompany dp_ep")
            if self.vocabulary_parallel_sampling:
                raise ValueError("vocabulary_parallel_sampling cannot accompany dp_ep")
            if self.is_dfly2:
                raise ValueError("DeepSeek V4.1 DFly2 cannot accompany dp_ep")
            if self.parameters.multi_host or self.roce_ring or self.roce_chain:
                raise ValueError("--dp-ep requires single-host PCIe GPUs and does not support multi-host or RoCE placements")
            if self.lcm_shards is not None:
                raise ValueError("lcm_shards cannot accompany dp_ep")
            if self.sm103 is not None:
                raise ValueError("reference SM103 preparation does not support --dp-ep")
            if self.trellismx_sidecar_sha256 is not None or self.trellismx_source is not None:
                raise ValueError("TrellisMX sidecars cannot accompany dp_ep")
        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        if self.sm103 is not None and (not isinstance(self.sm103, SM103Config)
                or self.hosts is not None or self.kernel_cache is None):
            raise ValueError("SM103 preparation requires explicit placement and kernel cache on one local GPU")
        if self.sm103 is not None and self.expert_scale_compression is not None:
            raise ValueError("SM103 MegaMoE requires expanded native expert scales; CSF checkpoint loading remains lossless")
        if self.sm103 is not None:
            if self.interleaved_kv_pages:
                raise ValueError("reference SM103 preparation does not support --interleaved-kv-pages")
            if self.prompt_logprobs:
                raise ValueError("reference SM103 preparation does not support --prompt-logprobs")
            if self.row_shard_prefill:
                raise ValueError("reference SM103 preparation does not support --row-shard-prefill")
            if self.packed_prefill:
                raise ValueError("reference SM103 preparation does not support --packed-prefill")
            if self.speculative_schedule != "fused":
                raise ValueError("reference SM103 preparation does not support --speculative-schedule")
            if self.vocabulary_parallel_sampling:
                raise ValueError("reference SM103 preparation does not support vocabulary-parallel sampling on one GPU")
            if self.is_dfly2:
                raise ValueError("reference SM103 preparation does not support --speculative-method dfly2")
            if self.steering_sidecar is not None:
                raise ValueError("reference SM103 preparation does not support --steering-sidecar")
            if self.language_model_only:
                raise ValueError("reference SM103 preparation does not support --language-model-only")
            if self.draft_head_quantization not in (None, "nvfp4", "mxfp8"):
                raise ValueError("reference SM103 draft head quantization must be None, 'nvfp4', or 'mxfp8'")
            if self.markov_head_quantization not in (None, "fp8"):
                raise ValueError("reference SM103 Markov head quantization must be None or 'fp8'")
        if self.lcm_shards is not None:
            if type(self.lcm_shards) is not int or self.lcm_shards <= 0:
                raise ValueError("lcm_shards must be a positive integer")
            from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition

            if isinstance(self.devices, tuple) and len(self.devices) > 0:
                EmbeddingHeadPartition.resolve_lcm_shards(24, len(self.devices), self.lcm_shards)
        worlds = (
            (1,) if self.sm103 is not None
            else (
                self.parameters.dp_ep_world_sizes if self.dp_ep
                else (
                    (1, 2, 3, 4, 6) if self.tiered_moe_offload.enabled
                    else ((2, 3, 4, 6) if self.trellismx_sidecar_sha256 is not None else (3, 4, 6))
                )
            )
        )
        if (not isinstance(self.devices, tuple) or len(self.devices) not in worlds
                or len(set(placements)) != len(self.devices)
                or self.hosts is not None and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                or any(type(d) is not int or d < 0 for d in self.devices)):
            raise ValueError(
                "DeepSeek V4.1 Flash preparation requires three, four, or six distinct GPUs, "
                "TP1/TP2 with --enable-offload, TP2 with TrellisMX sidecars, "
                "2/4/8 GPUs with --dp-ep, or explicit SM103 TP1 preparation"
            )
        if self.is_dfly2 and len(self.devices) < 2:
            raise ValueError("DeepSeek V4.1 DFly2 requires tensor parallelism with at least two GPUs")
        spans_hosts = self.hosts is not None and len(set(self.hosts)) > 1
        if self.dp_ep and spans_hosts:
            raise ValueError("--dp-ep requires single-host PCIe GPUs and does not support multi-host or RoCE placements")
        if self.dp_ep and self.ep_hetero_recv_tokens > len(self.devices) * EP_MAX_LOCAL_TOKENS:
            max_recv = len(self.devices) * EP_MAX_LOCAL_TOKENS
            raise ValueError(
                f"--ep-hetero-recv-tokens ({self.ep_hetero_recv_tokens})"
                f" exceeds world_size * {EP_MAX_LOCAL_TOKENS} ({max_recv})"
            )
        if self.dp_ep and not self.parameters._pcie_ep_all_to_all_available():
            raise ValueError(
                "--dp-ep requires b12x.comm.pcie.EpAllToAll support in the installed flashinfer package"
            )
        if type(self.ep_shadow_experts) is not int or not 0 <= self.ep_shadow_experts <= MAX_EP_SHADOW_EXPERTS:
            raise ValueError(
                f"--ep-shadow-experts ({self.ep_shadow_experts!r}) must be an integer in "
                f"[0, {MAX_EP_SHADOW_EXPERTS}]"
            )
        if self.ep_shadow_experts > 0:
            if not self.dp_ep or len(self.devices) < 2:
                raise ValueError("--ep-shadow-experts requires --dp-ep with at least 2 GPUs")
            total_experts = TEXT_GEOMETRY["n_routed_experts"]
            max_remote = total_experts - (total_experts // len(self.devices))
            if self.ep_shadow_experts > max_remote:
                raise ValueError(
                    f"--ep-shadow-experts ({self.ep_shadow_experts}) exceeds remote experts "
                    f"per rank ({max_remote}) at world size {len(self.devices)}"
                )
            if not self.parameters._pcie_ep_supports_shadow():
                raise ValueError(
                    "--ep-shadow-experts requires b12x.comm.pcie.EpAllToAll "
                    "shadow_local_expert_id support in the installed flashinfer package"
                )
            if self.ep_shadow_profile is not None:
                profile_path = Path(self.ep_shadow_profile).expanduser()
                if not profile_path.is_file():
                    raise ValueError(f"--ep-shadow-profile file does not exist: {profile_path}")
                budgets = self.ep_shadow_layer_budgets
                if budgets is not None and self.ep_shadow_experts > MAX_ELASTIC_EP_SHADOW_EXPERTS:
                    raise ValueError(
                        f"--ep-shadow-experts ({self.ep_shadow_experts}) exceeds elastic "
                        f"maximum ({MAX_ELASTIC_EP_SHADOW_EXPERTS}) when profile defines shadow_experts"
                    )
        if len(self.devices) == 3 and not spans_hosts and (
            self.vocabulary_parallel_sampling or self.row_shard_prefill
        ):
            if not self.parameters._pcie_dcp_supports_tp3():
                raise ValueError(
                    "TP3 vocabulary-parallel sampling and row-sharded prefill require cross-host RoCE ranks"
                    " or TP3 support in b12x DcpAllToAll"
                )
        from ignition.planning import host_shape_error

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error:
            raise ValueError(error)
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError("DeepSeek context must be 128-aligned in [128,1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("prefill chunk size must be 64-aligned in [64,context]")
        if (self.sm103 is not None and self.sm103.prefill_staging is not None
                and self.sm103.prefill_staging.min_rows > self.prefill_chunk_size):
            raise ValueError("prefill staging row threshold exceeds the prepared prefill capacity")
        if self.packed_prefill and not _has_terminal_prefill_op():
            raise ValueError(
                "--packed-prefill requires an Ignition runtime_core_pb2 with TERMINAL_PREFILL support"
            )
        if self.dp_ep_cp_prefill and not _has_terminal_prefill_op():
            raise ValueError(
                "--dp-ep-cp-prefill requires an Ignition runtime_core_pb2 with TERMINAL_PREFILL support"
            )
        request_capacity(self.max_active)
        if self.dp_ep_narrow_max_fleet_concurrency > 0:
            if self.dp_ep_narrow_max_fleet_concurrency > self.request_capacity:
                raise ValueError(
                    f"--dp-ep-narrow-max-fleet-concurrency ({self.dp_ep_narrow_max_fleet_concurrency})"
                    f" cannot exceed prepared request capacity ({self.request_capacity})"
                )
            if self.is_dfly2:
                raise ValueError("--dp-ep-narrow-max-fleet-concurrency does not support --speculative-method dfly2")
        if self.dp_ep_cp_sharded_kv_decode:
            if not self.dp_ep or not self.dp_ep_narrow_enabled:
                raise ValueError(
                    "--dp-ep-cp-sharded-kv-decode requires --dp-ep and --dp-ep-narrow-max-fleet-concurrency > 0"
                )
            if len(self.devices) not in (2, 4):
                raise ValueError(
                    f"--dp-ep-cp-sharded-kv-decode requires 2 or 4 GPUs (got {len(self.devices)})"
                )
        if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.exported_speculative_widths:
            raise ValueError("fixed verification width must belong to the prepared widths")
        if self.minimum_pages <= 0 or self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("page and snapshot budgets must be positive and headroom nonnegative")
        if self.kv_pages is not None and (type(self.kv_pages) is not int or self.kv_pages < self.minimum_pages):
            raise ValueError("kv_pages must cover the minimum page capacity")

    @property
    def request_capacity(self):
        return request_capacity(self.max_active)

    @property
    def prefill_capacities(self):
        alignment = row_shard_prefill_alignment(
            row_shard_prefill=self.row_shard_prefill,
            world_size=len(self.devices),
            stream_overlap=self.stream_overlap,
            supported_world_sizes=self.parameters.row_shard_prefill_world_sizes,
        )
        return aligned_prefill_capacities(self.prefill_chunk_size, alignment=alignment)

    @property
    def batch_capacities(self):
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def speculative_shapes(self):
        from ignition.components.capacity import speculative_shapes

        return tuple((batch, width) for batch, width in
            speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
            if width == 1) if self.dspark else ()

    @property
    def packed_speculative_shapes(self):
        if self.sm103 is not None:
            return tuple(sorted({(batch, tokens) for batch, _, tokens in self.packed_speculative_depth_shapes}))
        from ignition.components.capacity import packed_speculative_shapes

        return packed_speculative_shapes(self.max_active, max(self.speculative_widths),
            self.speculative_token_capacity, self.speculative_graph_budget) if self.draft_tokens else ()

    @property
    def packed_speculative_depth_shapes(self):
        if not self.draft_tokens:
            return ()
        widths = self.exported_speculative_widths
        capacity = (
            self.exported_speculative_token_capacity
            if self.speculative_schedule == "split" and self.split_speculative_drafts
            else self.speculative_token_capacity
        )
        return _packed_speculative_depth_shapes(
            self.max_active, widths, capacity, self.speculative_graph_budget
        )

    @property
    def decode_tokens(self):
        emitted_max = max((tokens for _, tokens in self.emitted_packed_speculative_shapes), default=0)
        if self.dspark and self.sa_extension_depth and self.speculative_schedule in ("split", "both"):
            emitted_max = max(
                emitted_max,
                max((tokens for _, tokens in self.wide_split_packed_speculative_shapes), default=0),
            )
        return max(self.request_capacity, emitted_max)

    @property
    def is_dfly2(self):
        return self.dspark and self.speculative_method == "dfly2"

    @property
    def draft_tokens(self):
        return max(self.speculative_widths) - 1 if self.dspark else 0

    @property
    def draft_block_size(self):
        return (self.draft_tokens + 1) if self.is_dfly2 else self.draft_tokens

    @property
    def all_reduce_tokens(self):
        return max(self.decode_tokens, self.request_capacity * self.draft_block_size,
                   *(capacity for capacity in self.prefill_capacities if capacity < 512))

    @property
    def pcie_all_reduce_tokens(self):
        # Cover [5 * decode_tokens, 5120] BF16 Engram reductions and any prefill
        # capacities that cannot satisfy DmaAllReduce native shard alignment (e.g.
        # 512 / 1024 on TP=3/6 where 5120 % world != 0) in one PCIe all-reduce.
        world = len(self.devices)
        fallback_prefill = [
            capacity
            for capacity in self.prefill_capacities
            if not _prefill_uses_dma(capacity, world, stream_overlap=self.stream_overlap)
        ]
        fallback_prefill.extend(
            packed
            for _, _, packed in self.packed_prefill_shapes
            if not _prefill_uses_dma(packed, world, stream_overlap=self.stream_overlap)
        )
        return max(self.all_reduce_tokens, 5 * self.decode_tokens, *fallback_prefill)

    @property
    def completion_token_capacity(self):
        return max(self.exported_speculative_widths) if self.dspark else 1

    @property
    def narrow_sizing(self) -> NarrowCatalogSizing | None:
        if not self.dp_ep_narrow_enabled:
            return None
        return narrow_catalog_sizing(
            max_fleet_concurrency=self.dp_ep_narrow_max_fleet_concurrency,
            prefill_chunk=self.prefill_chunk_size,
            prefill_capacities=self.prefill_capacities,
            packed_prefill=self.packed_prefill,
            wide_packed_prefill=self.wide_packed_prefill,
            speculation=self.dspark,
            widths=self.speculative_widths,
            draft_tokens=self.draft_tokens,
            draft_block_size=self.draft_block_size,
            token_capacity=self.speculative_token_capacity,
            graph_budget=self.speculative_graph_budget,
            speculative_schedule=self.speculative_schedule,
            split_speculative_drafts=self.split_speculative_drafts,
            sa_extension_depth=self.sa_extension_depth,
        )

    @property
    def narrow_batch_capacities(self) -> tuple[int, ...]:
        sizing = self.narrow_sizing
        return () if sizing is None else tuple(reversed(sizing.batch_capacities))

    @property
    def narrow_max_batch(self) -> int:
        sizing = self.narrow_sizing
        return 0 if sizing is None else sizing.max_batch

    @property
    def narrow_prefill_capacities(self) -> tuple[int, ...]:
        sizing = self.narrow_sizing
        return () if sizing is None else sizing.prefill_capacities

    @property
    def narrow_packed_prefill_shapes(self) -> tuple[tuple[int, int, int], ...]:
        sizing = self.narrow_sizing
        return () if sizing is None else sizing.packed_prefill_shapes

    @property
    def narrow_speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        sizing = self.narrow_sizing
        if sizing is None or not self.dspark:
            return ()
        return tuple((batch, 1) for batch in sizing.batch_capacities)

    @property
    def narrow_packed_speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        """Raw full-depth narrow packed speculative shapes before split-depth filtering.

        Use `emitted_narrow_packed_speculative_shapes` for the shapes emitted under
        `speculative_schedule == "split"` with positive `split_speculative_drafts`.
        """
        sizing = self.narrow_sizing
        return () if sizing is None else sizing.packed_speculative_shapes

    @property
    def narrow_decode_tokens(self) -> int:
        sizing = self.narrow_sizing
        return 0 if sizing is None else sizing.decode_tokens

    @property
    def narrow_all_reduce_tokens(self) -> int:
        sizing = self.narrow_sizing
        return 0 if sizing is None else sizing.all_reduce_tokens

    @property
    def narrow_pcie_all_reduce_tokens(self) -> int:
        sizing = self.narrow_sizing
        return 0 if sizing is None else sizing.pcie_all_reduce_tokens


def _packed_proposal_depth(batch: int, packed_tokens: int, max_drafts: int) -> int:
    if batch < 1 or packed_tokens <= batch or max_drafts < 1:
        raise ValueError("packed proposal depth requires batch >= 1, packed_tokens > batch, and max_drafts >= 1")
    return min(max_drafts, packed_tokens - 1)


@dataclass(frozen=True)
class _SpeculativePackedSchedule:
    """Unified graph-emission plan for fused and/or split packed speculative catalogs."""

    emit_fused: bool
    emit_split: bool
    sorted_packed: tuple[tuple[int, int], ...]
    split_packed: tuple[tuple[int, int], ...]
    proposal_batches: tuple[int, ...]
    split_proposal_batches: tuple[int, ...]
    proposal_depths_by_batch: dict[int, tuple[int, ...]]

    @property
    def graph_count(self) -> int:
        count = len(self.sorted_packed) if self.emit_fused else 0
        if self.emit_split:
            count += len(self.split_proposal_batches) + len(self.split_packed)
        return count


def _plan_speculative_packed_schedule(
    packed_shapes: tuple[tuple[int, int], ...],
    schedule: str,
    *,
    draft_tokens: int = 0,
    is_dfly2: bool = False,
    split_draft_tokens: int = 0,
    split_shapes: tuple[tuple[int, int], ...] | None = None,
) -> _SpeculativePackedSchedule:
    """Resolve schedule flags, proposal depths, and exact graph count in one place."""
    if schedule not in ("fused", "split", "both"):
        raise ValueError("speculative_schedule must be 'fused', 'split', or 'both'")
    emit_fused = schedule in ("fused", "both")
    emit_split = schedule in ("split", "both")
    def sort_key(shape):
        return shape[1], shape[0]

    sorted_packed = tuple(sorted(packed_shapes, key=sort_key, reverse=True))
    if split_shapes is None:
        split_shapes = _split_packed_shapes(sorted_packed, split_draft_tokens)
    split_packed = tuple(sorted(split_shapes, key=sort_key, reverse=True)) if emit_split else ()
    fused_batches = {batch for batch, _ in sorted_packed} if emit_fused else set()
    split_proposal_batches = tuple(sorted({batch for batch, _ in split_packed}, reverse=True))
    proposal_batches = tuple(sorted(fused_batches | set(split_proposal_batches), reverse=True))
    split_drafts = split_draft_tokens or draft_tokens
    depths_by_batch: dict[int, tuple[int, ...]] = {}
    if draft_tokens > 0 and proposal_batches:
        for batch in proposal_batches:
            depth_set: set[int] = set()
            if emit_fused:
                if is_dfly2:
                    depth_set.add(draft_tokens)
                else:
                    depth_set.update(
                        _packed_proposal_depth(batch, packed_tokens, draft_tokens)
                        for b, packed_tokens in sorted_packed
                        if b == batch
                    )
            if emit_split and batch in split_proposal_batches:
                depth_set.add(split_drafts)
            depths_by_batch[batch] = tuple(sorted(depth_set, reverse=True))
    return _SpeculativePackedSchedule(
        emit_fused=emit_fused,
        emit_split=emit_split,
        sorted_packed=sorted_packed,
        split_packed=split_packed,
        proposal_batches=proposal_batches,
        split_proposal_batches=split_proposal_batches,
        proposal_depths_by_batch=depths_by_batch,
    )


def _speculative_packed_graph_count(
    packed_shapes: tuple[tuple[int, int], ...],
    schedule: str,
    split_shapes: tuple[tuple[int, int], ...] | None = None,
) -> int:
    """Return the count of fused, proposal, and verification packed speculative graphs."""
    return _plan_speculative_packed_schedule(packed_shapes, schedule, split_shapes=split_shapes).graph_count


def _speculative_attention_row_catalog(
    config,
    speculation,
    *,
    packed_shapes: tuple[tuple[int, int], ...],
    split_shapes: tuple[tuple[int, int], ...] | None,
) -> tuple[tuple[tuple[int, int], ...], int]:
    """Return emitted packed target token rows and max draft-decoder token rows.

    ``PreparedParallelDraftRound`` builds target decoders at ``packed_tokens`` and
    proposal draft decoders at ``batch * block_size`` (``draft_tokens + 1`` for
    DFly2, else ``draft_tokens``). Raw width-1 target rows are contributed by the
    caller's ``speculative_shapes``; logical ``verification_samples`` never enters.
    """
    if speculation is None or not config.draft_tokens:
        return (), 0
    plan = _plan_speculative_packed_schedule(
        tuple(packed_shapes),
        config.speculative_schedule,
        draft_tokens=config.draft_tokens,
        is_dfly2=config.is_dfly2,
        split_draft_tokens=config.split_speculative_drafts,
        split_shapes=None if split_shapes is None else tuple(split_shapes),
    )
    emitted = []
    if plan.emit_fused:
        emitted.extend(plan.sorted_packed)
    if plan.emit_split:
        emitted.extend(plan.split_packed)
    draft_rows = 0
    if config.is_dfly2:
        if config.split_speculative_drafts:
            for batch in plan.proposal_batches:
                for depth in plan.proposal_depths_by_batch[batch]:
                    draft_rows = max(draft_rows, batch * (depth + 1))
        elif plan.proposal_batches:
            from ignition.components.capacity import proposal_shapes
            packed_batches = set(plan.proposal_batches)
            for batch, depth in proposal_shapes(config.max_active, config.draft_tokens):
                if batch in packed_batches and (
                    plan.emit_fused or depth == config.draft_tokens
                ):
                    draft_rows = max(draft_rows, batch * (depth + 1))
    else:
        for batch in plan.proposal_batches:
            widest = plan.proposal_depths_by_batch[batch][0]
            draft_rows = max(draft_rows, batch * (widest + 1))
    return tuple(sorted(set(emitted))), draft_rows


@dataclass
class _SharedSplitBuffers:
    """Shared host-visible and persistent bridge storage across one or both speculation catalogs."""

    confidence: object = None
    prefix_limits: torch.Tensor | None = None
    grammar_drafts: torch.Tensor | None = None
    grammar_mask: torch.Tensor | None = None
    sa_extension_drafts: torch.Tensor | None = None
    sa_extension_lengths: torch.Tensor | None = None
    storages: list = field(default_factory=list)
    host_resources: list = field(default_factory=list)

    @property
    def device_resources(self) -> list:
        resources = list(self.storages)
        if self.grammar_mask is not None:
            resources.append(self.grammar_mask)
        if self.sa_extension_drafts is not None:
            resources.append(self.sa_extension_drafts)
        if self.sa_extension_lengths is not None:
            resources.append(self.sa_extension_lengths)
        if self.prefix_limits is not None:
            resources.append(self.prefix_limits)
        return resources

    @property
    def disposable_resources(self) -> list:
        """Resources whose storage is zero-initialized and safe to exclude from export.

        ``sa_extension_drafts`` is initialized to the persistent ``-1`` sentinel
        (not zero), so it must remain stored in the exported core and in the
        resource list even while zero-initialized split storages, masks, limits,
        and lengths are marked disposable for zero-range export.
        """
        return [
            resource
            for resource in self.device_resources
            if resource is not self.sa_extension_drafts
        ]

    @property
    def split_proposal_storage_bytes(self) -> int:
        """Deduplicated persistent device bytes across split storages (never double-counting aliased views)."""
        ranges_by_storage: dict[tuple, list[tuple[int, int]]] = {}
        fallback_total = 0
        for storage in self.storages:
            tensors = getattr(storage, "tensors", ())
            if not tensors:
                fallback_total += int(getattr(storage, "nbytes", 0))
                continue
            for tensor in tensors:
                if tensor.nbytes == 0:
                    continue
                untyped = tensor.untyped_storage()
                try:
                    ptr = untyped.data_ptr() if tensor.device.type != "meta" else 0
                except Exception:
                    ptr = 0
                key = (tensor.device, "ptr", ptr) if ptr else (tensor.device, "cdata", untyped._cdata)
                start = tensor.storage_offset() * tensor.element_size()
                ranges_by_storage.setdefault(key, []).append((start, start + tensor.nbytes))
        total = fallback_total
        for spans in ranges_by_storage.values():
            spans.sort()
            cur_start, cur_end = spans[0]
            for start, end in spans[1:]:
                if start <= cur_end:
                    if end > cur_end:
                        cur_end = end
                else:
                    total += cur_end - cur_start
                    cur_start, cur_end = start, end
            total += cur_end - cur_start
        return total

    @property
    def packed_grammar_mask_bytes(self) -> int:
        return 0 if self.grammar_mask is None else self.grammar_mask.nbytes


def _validate_shared_packed_grammar_buffers(
    grammar_drafts: torch.Tensor | None,
    grammar_mask: torch.Tensor | None,
    *,
    max_split_batch: int,
    draft_tokens: int,
    logical_width: int,
    mask_words: int,
) -> None:
    if (grammar_drafts is None) != (grammar_mask is None):
        raise ValueError("shared packed grammar drafts and mask buffers must be provided together")
    if grammar_drafts is None:
        return
    if (
        grammar_drafts.ndim != 2
        or grammar_drafts.shape[0] < max_split_batch
        or grammar_drafts.shape[1] != draft_tokens
        or grammar_drafts.dtype != torch.int32
        or not grammar_drafts.is_contiguous()
    ):
        raise ValueError("shared packed_grammar_drafts must be contiguous int32[max_batch, draft_tokens]")
    if (
        grammar_mask.ndim != 3
        or grammar_mask.shape[0] < max_split_batch
        or grammar_mask.shape[1] != logical_width
        or grammar_mask.shape[2] != mask_words
        or grammar_mask.dtype != torch.int32
        or not grammar_mask.is_contiguous()
    ):
        raise ValueError(
            "shared packed_grammar_mask must be contiguous int32[max_batch, width, mask_words]"
        )


def _speculative_memory_report(
    config,
    *,
    wide_packed_graph_count: int,
    narrow_graphs: int | None = None,
) -> dict:
    """Build consistent `memory_report` speculative catalog entries matching emitted graphs."""
    schedule = config.speculative_schedule
    split_drafts = config.split_speculative_drafts
    report: dict = {
        "speculative_shapes": config.speculative_shapes,
        "packed_speculative_shapes": config.emitted_packed_speculative_shapes,
        "speculative_graph_budget": config.speculative_graph_budget,
        "packed_speculative_graphs": wide_packed_graph_count,
    }
    if schedule == "both" and (split_drafts > 0 or getattr(config, "sa_extension_depth", 0) > 0):
        report["split_packed_speculative_shapes"] = getattr(
            config,
            "wide_split_packed_speculative_shapes",
            _split_packed_shapes(config.packed_speculative_shapes, split_drafts),
        )
    if config.dp_ep_narrow_enabled:
        report.update(
            narrow_graphs=narrow_graphs,
            narrow_prefill_capacities=config.narrow_prefill_capacities,
            narrow_packed_prefill_shapes=config.narrow_packed_prefill_shapes,
            narrow_speculative_shapes=config.narrow_speculative_shapes,
            narrow_packed_speculative_shapes=config.emitted_narrow_packed_speculative_shapes,
        )
        if schedule == "both" and (split_drafts > 0 or getattr(config, "sa_extension_depth", 0) > 0):
            report["narrow_split_packed_speculative_shapes"] = getattr(
                config,
                "narrow_split_packed_speculative_shapes",
                _split_packed_shapes(config.narrow_packed_speculative_shapes, split_drafts),
            )
    return report


def _allocate_shared_split_buffers(
    config,
    *,
    all_packed: tuple[tuple[int, int], ...],
    requests,
    host_allocate,
    buffers: dict,
    device,
    shared: _SharedSplitBuffers | None = None,
) -> _SharedSplitBuffers:
    """Allocate shared confidence, prefix-limit, and optional packed-grammar buffers once."""
    state = _SharedSplitBuffers() if shared is None else shared
    if not (config.draft_tokens and all_packed):
        return state
    slots = config.request_capacity
    if state.confidence is None:
        state.confidence = host_allocate("proposal_confidence", (2, slots, config.draft_tokens), torch.float32)
        buffers["proposal_confidence"] = state.confidence.device_view
    if state.prefix_limits is None:
        state.prefix_limits = torch.zeros(slots, dtype=torch.int32, device=device)
        buffers["speculative_prefix_limits"] = state.prefix_limits
    schedule = getattr(config, "speculative_schedule", "fused")
    split_drafts = config.resolved_split_drafts
    sa_ext_d = getattr(config, "sa_extension_depth", 0)
    want_grammar = bool(getattr(config, "packed_grammar_mask", False))
    if schedule in ("split", "both") and (want_grammar or sa_ext_d > 0):
        split_packed = _split_packed_shapes(
            all_packed, getattr(config, "split_speculative_drafts", 0),
        )
        if not split_packed:
            return state
        max_split_batch = max(batch for batch, _ in split_packed)
        logical_width = split_drafts + 1
        verify_width = logical_width + sa_ext_d
        if want_grammar:
            vocab_size = getattr(requests, "vocab_size", None)
            mask_words = (
                (int(vocab_size) + 31) // 32
                if vocab_size is not None
                else requests.grammar_mask.shape[1]
            )
            _validate_shared_packed_grammar_buffers(
                state.grammar_drafts,
                state.grammar_mask,
                max_split_batch=max_split_batch,
                draft_tokens=split_drafts,
                logical_width=verify_width,
                mask_words=mask_words,
            )
            if state.grammar_drafts is None:
                drafts_handle = host_allocate("packed_grammar_drafts", (max_split_batch, split_drafts), torch.int32)
                state.grammar_drafts = drafts_handle.device_view
                # Zero-initialize to deny all tokens until the runtime stages rows for each verification replay.
                state.grammar_mask = torch.zeros(
                    (max_split_batch, verify_width, mask_words), dtype=torch.int32, device=device,
                )
                buffers.update(
                    packed_grammar_drafts=state.grammar_drafts,
                    packed_grammar_mask=state.grammar_mask,
                )
                state.host_resources.append(drafts_handle)
        if sa_ext_d > 0:
            if state.grammar_drafts is None:
                drafts_handle = host_allocate("packed_grammar_drafts", (max_split_batch, split_drafts), torch.int32)
                state.grammar_drafts = drafts_handle.device_view
                buffers["packed_grammar_drafts"] = state.grammar_drafts
                state.host_resources.append(drafts_handle)
            if state.sa_extension_drafts is None:
                state.sa_extension_drafts = torch.full(
                    (max_split_batch, sa_ext_d), -1, dtype=torch.int32, device=device,
                )
                state.sa_extension_lengths = torch.zeros(
                    (max_split_batch,), dtype=torch.int32, device=device,
                )
                buffers.update(
                    sa_extension_drafts=state.sa_extension_drafts,
                    sa_extension_lengths=state.sa_extension_lengths,
                )
    return state


def _allocate_split_proposal_storage(
    storage_cls,
    max_batch: int,
    max_width: int,
    vocab_shard: int,
    *,
    device,
    mass_blocks: int | None = None,
    has_rotary_offsets: bool = False,
    probability_dtype: torch.dtype = torch.float32,
    scale_blocks: int | None = None,
    existing_storages=(),
):
    """Allocate split proposal storage, aliasing probabilities across serialized wide/narrow catalogs."""
    if probability_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("split proposal storage probabilities must be float32 or bfloat16")
    depth = max_width - 1
    needed = max_batch * depth * vocab_shard
    needed_bytes = needed * probability_dtype.itemsize
    shared_probs = None
    aliased_owners = []
    for existing in existing_storages:
        probs = getattr(existing, "probabilities", None)
        if (
            isinstance(probs, torch.Tensor)
            and probs.device == torch.device(device)
            and probs.is_contiguous()
            and probs.nbytes >= needed_bytes
            and probs.data_ptr() % probability_dtype.itemsize == 0
        ):
            if probs.dtype == probability_dtype:
                shared_probs = probs.view(-1)[:needed].view(max_batch, depth, vocab_shard)
            else:
                shared_probs = (
                    probs.view(torch.uint8)
                    .reshape(-1)[:needed_bytes]
                    .view(probability_dtype)
                    .view(max_batch, depth, vocab_shard)
                )
            aliased_owners.append(existing)
            break
    shared_scales = None
    if scale_blocks is not None:
        needed_scales = max_batch * depth * scale_blocks
        for existing in existing_storages:
            scales = getattr(existing, "probability_block_scales", None)
            if (
                isinstance(scales, torch.Tensor)
                and scales.dtype == torch.float32
                and scales.device == torch.device(device)
                and scales.is_contiguous()
                and scales.numel() >= needed_scales
            ):
                shared_scales = scales.view(-1)[:needed_scales].view(max_batch, depth, scale_blocks)
                if not any(owner is existing for owner in aliased_owners):
                    aliased_owners.append(existing)
                break
    def _shares_backing(a, b) -> bool:
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            return False
        if a.device != b.device:
            return False
        a_ptr, b_ptr = a.data_ptr(), b.data_ptr()
        if a_ptr != 0 and b_ptr != 0 and a_ptr == b_ptr:
            return True
        return a.untyped_storage()._cdata == b.untyped_storage()._cdata

    if shared_probs is not None or shared_scales is not None:
        # Link every existing sibling sharing the same probability/scale backing so 3+ catalogs
        # (wide, narrow, cp4) form a complete mutual-invalidation clique.
        for existing in existing_storages:
            if any(owner is existing for owner in aliased_owners):
                continue
            if (
                (shared_probs is not None and _shares_backing(getattr(existing, "probabilities", None), shared_probs))
                or (
                    shared_scales is not None
                    and _shares_backing(getattr(existing, "probability_block_scales", None), shared_scales)
                )
            ):
                aliased_owners.append(existing)
    alloc_extra: dict = {}
    if probability_dtype != torch.float32 or scale_blocks is not None:
        alloc_extra["probability_dtype"] = probability_dtype
        alloc_extra["scale_blocks"] = scale_blocks
    if shared_probs is not None:
        alloc_extra["probabilities"] = shared_probs
    if shared_scales is not None:
        alloc_extra["probability_block_scales"] = shared_scales
    storage = storage_cls.allocate(
        max_batch,
        max_width,
        vocab_shard,
        device=device,
        mass_blocks=mass_blocks,
        has_rotary_offsets=has_rotary_offsets,
        **alloc_extra,
    )
    if aliased_owners:
        register_alias = getattr(storage, "register_alias", None)
        if not callable(register_alias):
            raise TypeError("aliased split proposal storage must implement register_alias()")
        for owner in aliased_owners:
            register_alias(owner)
    return storage


@dataclass(frozen=True)
class _DecodePolicy:
    """Decode prologue fusion policy passed to SpeculativePreparation.

    ``fuse_decode_prologue=True`` also sets the default for
    ``early_engram_publish`` in ``PreparedPackedSpeculativeRound``.
    """

    fuse_decode_prologue: bool = True


@dataclass(frozen=True)
class _SpeculationPolicy:
    """Speculation policy container read by parallel draft and packed speculation."""

    decode: _DecodePolicy = _DecodePolicy()


_SPECULATION_POLICY = _SpeculationPolicy()


def _split_verify_target_geometry(
    batch: int,
    packed_tokens: int,
    *,
    logical_width: int,
    split_drafts: int,
    sa_extension_depth: int,
    is_dfly2: bool,
    can_reuse_fused: bool,
) -> tuple[int, int]:
    """Return ``(target_width, sa_extension_depth)`` for one split verification graph.

    SA tail grants extend an admitted lane that fills the proposal width using
    remaining packed token capacity. A shape with ``packed_tokens <= logical_width``
    cannot grant any tail tokens, so it keeps the unextended target width and omits
    SA-extension wiring instead of paying for a width-``logical_width + sa_extension_depth``
    target. Otherwise the target row width is capped by the graph's hard packed
    token budget: no lane can exceed ``packed_tokens``, so widths in
    ``(logical_width, logical_width + sa_extension_depth)`` use the matching
    trimmed SA depth. Batched unextended targets retain the proposal width as their
    row stride so proposal-storage slicing stays zero-copy; batch-one targets
    narrow to the packed capacity.
    """
    effective_sa = (
        min(sa_extension_depth, packed_tokens - logical_width)
        if sa_extension_depth > 0 and packed_tokens > logical_width
        else 0
    )
    if effective_sa > 0:
        return logical_width + effective_sa, effective_sa
    if not can_reuse_fused and batch > 1:
        return logical_width, 0
    effective_drafts = split_drafts if is_dfly2 else _packed_proposal_depth(batch, packed_tokens, split_drafts)
    return effective_drafts + 1, 0


def _resolve_speculative_packed_plan(
    config,
    speculation,
    packed_speculative_shapes,
    split_packed_speculative_shapes=None,
):
    """Resolve one catalog's packed schedule and SA-extension depth exactly as graph build does."""
    schedule = getattr(config, "speculative_schedule", "fused")
    split_draft_tokens = getattr(config, "split_speculative_drafts", 0)
    split_drafts = config.resolved_split_drafts
    raw_packed = tuple(packed_speculative_shapes)
    sa_ext_d = (
        getattr(config, "sa_extension_depth", 0)
        if getattr(speculation, "vocabulary_top_k", None) is None
        else 0
    )
    if split_packed_speculative_shapes is not None:
        split_shapes_override = tuple(split_packed_speculative_shapes)
    elif sa_ext_d > 0 and schedule in ("split", "both") and raw_packed:
        sa_shapes = _sa_extended_split_packed_shapes(
            _split_packed_shapes(raw_packed, split_draft_tokens),
            split_draft_tokens=split_drafts,
            sa_extension_depth=sa_ext_d,
            max_token_capacity=max((tokens for _, tokens in raw_packed), default=0),
        )
        split_shapes_override = _sa_demand_aligned_split_packed_shapes(
            sa_shapes,
            split_draft_tokens=split_drafts,
            sa_extension_depth=sa_ext_d,
            max_token_capacity=max((tokens for _, tokens in raw_packed), default=0),
        )
    else:
        split_shapes_override = None
    plan = _plan_speculative_packed_schedule(
        raw_packed,
        schedule,
        draft_tokens=config.draft_tokens,
        is_dfly2=config.is_dfly2,
        split_draft_tokens=split_draft_tokens,
        split_shapes=split_shapes_override,
    )
    return plan, sa_ext_d


def _speculative_verify_target_pairs(
    config,
    speculation,
    packed_speculative_shapes,
    split_packed_speculative_shapes=None,
):
    """Return the exact ``(batch, query_tokens)`` target geometry for verify graphs in one catalog.

    Only fused/split packed target rounds with ``width > 1`` construct a
    ``mode == "verify"`` decoder and declare ``verify.window_staging``; proposal
    rounds are proposal-only and dense width-1 rounds decode without staging.
    """
    if config.draft_tokens < 1:
        return ()
    plan, sa_ext_d = _resolve_speculative_packed_plan(
        config, speculation, packed_speculative_shapes, split_packed_speculative_shapes
    )
    if not plan.sorted_packed:
        return ()
    pairs = []
    if plan.emit_fused:
        for batch, packed_tokens in plan.sorted_packed:
            eff_drafts = (
                config.draft_tokens
                if config.is_dfly2
                else _packed_proposal_depth(batch, packed_tokens, config.draft_tokens)
            )
            pairs.append((batch, eff_drafts + 1))
    if plan.emit_split and plan.split_packed:
        split_drafts = config.resolved_split_drafts
        logical_width = split_drafts + 1
        can_reuse_fused = (
            plan.emit_fused
            and not getattr(config, "packed_grammar_mask", False)
            and sa_ext_d == 0
            and split_drafts == config.draft_tokens
        )
        for batch, packed_tokens in plan.split_packed:
            eff_width, _ = _split_verify_target_geometry(
                batch,
                packed_tokens,
                logical_width=logical_width,
                split_drafts=split_drafts,
                sa_extension_depth=sa_ext_d,
                is_dfly2=config.is_dfly2,
                can_reuse_fused=can_reuse_fused,
            )
            pairs.append((batch, eff_width))
    return tuple(pairs)


def _preseed_verify_window_staging(
    examples,
    config,
    speculation,
    narrow_speculation,
    dcp_speculation,
    *,
    wide_layers,
    narrow_layers,
    device,
):
    """Declare one exact-max ``verify.window_staging`` slab for wide/narrow/DCP targets."""
    catalogs = []
    if speculation is not None and wide_layers > 0:
        catalogs.append((
            speculation,
            config.packed_speculative_shapes,
            getattr(config, "wide_split_packed_speculative_shapes", None),
            wide_layers,
        ))
    narrow_width_layers = narrow_layers if narrow_layers > 0 else wide_layers
    if narrow_speculation is not None:
        catalogs.append((
            narrow_speculation,
            config.narrow_packed_speculative_shapes,
            getattr(config, "narrow_split_packed_speculative_shapes", None),
            narrow_width_layers,
        ))
    if dcp_speculation is not None:
        catalogs.append((
            dcp_speculation,
            config.cp_sharded_kv_decode_packed_speculative_shapes,
            getattr(config, "cp_sharded_kv_decode_split_packed_speculative_shapes", None),
            narrow_width_layers,
        ))
    max_bytes = 0
    for catalog_speculation, packed_shapes, split_shapes, layers in catalogs:
        pairs = _speculative_verify_target_pairs(
            config, catalog_speculation, packed_shapes, split_shapes
        )
        shape = plan_verify_window_staging(pairs, layers=layers)
        if shape is not None and shape[1] > max_bytes:
            max_bytes = shape[1]
    if max_bytes > 0:
        declaration_tensor(examples, "verify.window_staging", (1, max_bytes), torch.uint8, device)


def _prepare_speculation_catalog(
    config,
    speculation,
    *,
    add,
    forward_inputs,
    device,
    shared_buffers: _SharedSplitBuffers,
    name_prefix: str = "",
    speculative_shapes=None,
    packed_speculative_shapes=None,
    split_packed_speculative_shapes=None,
    split_pool=None,
):
    if speculation is None:
        return shared_buffers.confidence
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    schedule = getattr(config, "speculative_schedule", "fused")
    split_draft_tokens = getattr(config, "split_speculative_drafts", 0)
    split_drafts = config.resolved_split_drafts
    packed_grammar_mask = getattr(config, "packed_grammar_mask", False)
    raw_width1 = config.speculative_shapes if speculative_shapes is None else speculative_shapes
    raw_packed = config.packed_speculative_shapes if packed_speculative_shapes is None else packed_speculative_shapes
    plan, sa_ext_d = _resolve_speculative_packed_plan(
        config, speculation, raw_packed, split_packed_speculative_shapes
    )
    shared = shared_buffers
    if config.draft_tokens and plan.sorted_packed:
        if shared is None or shared.confidence is None or shared.prefix_limits is None:
            raise ValueError(
                "_prepare_speculation_catalog requires pre-allocated shared_buffers "
                "from _prepare_speculation_catalogs()"
            )
        if schedule in ("split", "both") and packed_grammar_mask:
            if shared.grammar_drafts is None or shared.grammar_mask is None:
                raise ValueError(
                    "_prepare_speculation_catalog requires pre-allocated packed_grammar_drafts "
                    "and packed_grammar_mask from _prepare_speculation_catalogs()"
                )
    if config.draft_tokens and plan.sorted_packed:
        from ignition.components.capacity import proposal_shapes
        from hyperflare_recipes.components.packed_speculation import (
            PreparedPackedSpeculativeRound,
            PreparedSplitProposalRound,
            PreparedSplitVerifyRound,
            SplitProposalStorage,
        )

        packed_inputs = (
            *(field for field in forward_inputs if field != "query_lengths"),
            "speculative_prefix_limits",
        )
        packed_batches = set(plan.proposal_batches)
        proposals = {}
        if config.is_dfly2:
            if split_draft_tokens:
                proposal_depths = tuple(
                    (batch, depth)
                    for batch in plan.proposal_batches
                    for depth in plan.proposal_depths_by_batch[batch]
                )
            else:
                proposal_depths = tuple(
                    (batch, depth)
                    for batch, depth in proposal_shapes(config.max_active, config.draft_tokens)
                    if batch in packed_batches and (plan.emit_fused or depth == config.draft_tokens)
                )
            for batch, depth in sorted(proposal_depths, reverse=True):
                name = f"{name_prefix}proposal{batch}x{depth + 1}"
                source = PreparedParallelDraftRound(speculation, batch, depth + 1, name,
                    proposal_only=True)
                source.prepare()
                proposals[(batch, depth)] = source
        else:
            for batch in plan.proposal_batches:
                depths = plan.proposal_depths_by_batch[batch]
                widest = depths[0]
                widest_name = f"{name_prefix}proposal{batch}x{widest + 1}"
                source = PreparedParallelDraftRound(speculation, batch, widest + 1, widest_name,
                    proposal_only=True)
                source.prepare()
                proposals[(batch, widest)] = source
                backbone = getattr(source, "draft", None)
                for eff_drafts in depths[1:]:
                    name = f"{name_prefix}proposal{batch}x{eff_drafts + 1}"
                    narrower = PreparedParallelDraftRound(speculation, batch, eff_drafts + 1, name,
                        proposal_only=True, draft_backbone=backbone)
                    narrower.prepare()
                    proposals[(batch, eff_drafts)] = narrower
    for batch, _ in reversed(raw_width1):
        name = f"{name_prefix}speculative{batch}x1"
        forward = PreparedParallelDraftRound(speculation, batch, 1, name)
        forward.prepare()
        add(name, forward, "speculative", batch, 1, forward_inputs, enabled=True)
    # Fused and unmasked split verification graphs sharing (batch, packed_tokens) reuse one target forward.
    fused_targets = {}
    if plan.emit_fused and config.draft_tokens and plan.sorted_packed:
        logical_width = max(config.speculative_widths)
        for batch, packed_tokens in plan.sorted_packed:
            eff_drafts = (
                config.draft_tokens
                if config.is_dfly2
                else _packed_proposal_depth(batch, packed_tokens, config.draft_tokens)
            )
            eff_width = eff_drafts + 1
            target_name = f"{name_prefix}verification{batch}x{eff_width}-tokens{packed_tokens}"
            target = PreparedParallelDraftRound(speculation, batch, eff_width, target_name,
                generate_proposals=False, target_token_capacity=packed_tokens,
                reported_verification_width=logical_width,
                has_selector=getattr(proposals[(batch, eff_drafts)], "selector", None) is not None,
                trusted_draft_probabilities=True)
            target.prepare()
            fused_targets[(batch, packed_tokens)] = target
            name = f"{name_prefix}packed-speculative{batch}x{logical_width}-drafts{eff_drafts}-tokens{packed_tokens}"
            forward = PreparedPackedSpeculativeRound(
                proposals[(batch, eff_drafts)], target, shared.prefix_limits, shared.confidence.device_view,
                name=name,
            )
            add(name, forward, "speculative", batch, logical_width, packed_inputs,
                enabled=True, packed_tokens=packed_tokens, draft_tokens=eff_drafts)
    if plan.emit_split and config.draft_tokens and plan.split_packed:
        from hyperflare_recipes.components.paged_batch import RotaryBatch

        logical_width = split_drafts + 1
        max_split_batch = plan.split_proposal_batches[0]
        sample_source = proposals[(max_split_batch, split_drafts)]
        vocab_shard = sample_source.probability_shape[-1]
        prob_dtype = getattr(sample_source, "probability_dtype", torch.float32)
        scale_shape = getattr(sample_source, "probability_scale_shape", None)
        scale_blocks = None if scale_shape is None else scale_shape[-1]
        expected_block_scaled = getattr(speculation, "block_scaled_probabilities", None)
        if expected_block_scaled is not None:
            expected_prob_dtype = torch.bfloat16 if expected_block_scaled else torch.float32
            if prob_dtype != expected_prob_dtype or (scale_blocks is not None) != bool(expected_block_scaled):
                raise ValueError(
                    f"realized proposal probability contract ({prob_dtype}, scale_blocks={scale_blocks}) "
                    f"diverged from block_scaled_probabilities={expected_block_scaled}"
                )
        mass_blocks = (
            sample_source.draft_mass_shape[-1]
            if getattr(sample_source, "vocabulary_parallel", False)
            else None
        )
        has_rotary = isinstance(getattr(sample_source, "validator", None), RotaryBatch)
        with (contextlib.nullcontext() if split_pool is None else split_pool):
            split_storage = _allocate_split_proposal_storage(
                SplitProposalStorage,
                max_split_batch,
                logical_width,
                vocab_shard,
                device=device,
                mass_blocks=mass_blocks,
                has_rotary_offsets=has_rotary,
                probability_dtype=prob_dtype,
                scale_blocks=scale_blocks,
                existing_storages=shared.storages,
            )
        shared.storages.append(split_storage)
        if sa_ext_d > 0 and (
            shared.grammar_drafts is None
            or shared.sa_extension_drafts is None
            or shared.sa_extension_lengths is None
        ):
            raise ValueError(
                "_prepare_speculation_catalog requires pre-allocated packed_grammar_drafts, "
                "sa_extension_drafts, and sa_extension_lengths from _prepare_speculation_catalogs()"
            )
        verify_width = logical_width + sa_ext_d
        grammar_drafts = shared.grammar_drafts if (packed_grammar_mask or sa_ext_d > 0) else None
        grammar_mask = shared.grammar_mask if packed_grammar_mask else None
        base_verify_inputs = (*packed_inputs, "packed_grammar_mask") if packed_grammar_mask else packed_inputs
        verify_inputs_with_sa = (
            (*base_verify_inputs, "sa_extension_drafts", "sa_extension_lengths")
            if sa_ext_d > 0
            else base_verify_inputs
        )
        for batch in plan.split_proposal_batches:
            prop_name = f"{name_prefix}packed-proposal{batch}x{logical_width}-drafts{split_drafts}"
            prop_forward = PreparedSplitProposalRound(
                proposals[(batch, split_drafts)],
                shared.prefix_limits,
                shared.confidence.device_view,
                split_storage,
                name=prop_name,
                packed_grammar_drafts=None if grammar_drafts is None else grammar_drafts[:batch],
            )
            add(prop_name, prop_forward, "speculative", batch, logical_width, packed_inputs,
                enabled=True, packed_tokens=batch, draft_tokens=split_drafts,
                confidence_width=split_drafts)
        can_reuse_fused = (
            plan.emit_fused
            and grammar_mask is None
            and sa_ext_d == 0
            and split_drafts == config.draft_tokens
        )
        for batch, packed_tokens in plan.split_packed:
            eff_width, graph_sa_ext_d = _split_verify_target_geometry(
                batch,
                packed_tokens,
                logical_width=logical_width,
                split_drafts=split_drafts,
                sa_extension_depth=sa_ext_d,
                is_dfly2=config.is_dfly2,
                can_reuse_fused=can_reuse_fused,
            )
            target = fused_targets.get((batch, packed_tokens)) if can_reuse_fused else None
            if target is None:
                target_name = f"{name_prefix}split-verification{batch}x{eff_width}-tokens{packed_tokens}"
                target_kwargs = {"probabilistic_drafts": split_drafts} if graph_sa_ext_d > 0 else {}
                target = PreparedParallelDraftRound(speculation, batch, eff_width, target_name,
                    generate_proposals=False, target_token_capacity=packed_tokens,
                    reported_verification_width=verify_width,
                    packed_grammar_mask=None if grammar_mask is None else grammar_mask[:batch],
                    has_selector=getattr(sample_source, "selector", None) is not None,
                    trusted_draft_probabilities=True,
                    **target_kwargs)
                target.prepare()
            verify_name = f"{name_prefix}packed-verify{batch}x{verify_width}-drafts{split_drafts}-tokens{packed_tokens}"
            sa_kwargs = (
                {
                    "sa_extension_drafts": shared.sa_extension_drafts[:batch],
                    "sa_extension_lengths": shared.sa_extension_lengths[:batch],
                }
                if graph_sa_ext_d > 0
                else {}
            )
            verify_forward = PreparedSplitVerifyRound(
                target,
                shared.prefix_limits,
                split_storage,
                proposal_width=logical_width,
                name=verify_name,
                **sa_kwargs,
            )
            verify_inputs = verify_inputs_with_sa if graph_sa_ext_d > 0 else base_verify_inputs
            add(verify_name, verify_forward, "speculative", batch, verify_width, verify_inputs,
                enabled=True, packed_tokens=packed_tokens, draft_tokens=split_drafts,
                confidence_width=0)
    return shared.confidence


def _prepare_speculation_catalogs(
    config,
    speculation,
    narrow_speculation,
    *,
    add,
    buffers,
    requests,
    forward_inputs,
    host_allocate,
    device,
    shared_buffers: _SharedSplitBuffers | None = None,
    split_pool=None,
    dcp_speculation=None,
    dcp_name_prefix: str = "",
):
    """Register wide, narrow, and optional CP sharded-KV speculation graphs sharing split buffers."""
    all_packed = (
        *(config.packed_speculative_shapes if speculation is not None else ()),
        *(config.narrow_packed_speculative_shapes if narrow_speculation is not None else ()),
        *(config.cp_sharded_kv_decode_packed_speculative_shapes if dcp_speculation is not None else ()),
    )
    shared = _allocate_shared_split_buffers(
        config,
        all_packed=all_packed,
        requests=requests,
        host_allocate=host_allocate,
        buffers=buffers,
        device=device,
        shared=shared_buffers,
    )
    confidence = _prepare_speculation_catalog(
        config,
        speculation,
        add=add,
        forward_inputs=forward_inputs,
        device=device,
        shared_buffers=shared,
        split_packed_speculative_shapes=getattr(config, "wide_split_packed_speculative_shapes", None),
        split_pool=split_pool,
    )
    if narrow_speculation is not None:
        confidence = _prepare_speculation_catalog(
            config,
            narrow_speculation,
            add=add,
            forward_inputs=forward_inputs,
            device=device,
            name_prefix="narrow-",
            speculative_shapes=config.narrow_speculative_shapes,
            packed_speculative_shapes=config.narrow_packed_speculative_shapes,
            split_packed_speculative_shapes=getattr(config, "narrow_split_packed_speculative_shapes", None),
            shared_buffers=shared,
            split_pool=split_pool,
        )
    if dcp_speculation is not None:
        confidence = _prepare_speculation_catalog(
            config,
            dcp_speculation,
            add=add,
            forward_inputs=forward_inputs,
            device=device,
            name_prefix=dcp_name_prefix,
            speculative_shapes=config.cp_sharded_kv_decode_speculative_shapes,
            packed_speculative_shapes=config.cp_sharded_kv_decode_packed_speculative_shapes,
            split_packed_speculative_shapes=getattr(
                config, "cp_sharded_kv_decode_split_packed_speculative_shapes", None
            ),
            shared_buffers=shared,
            split_pool=split_pool,
        )
    return confidence


def _prefill_uses_dma(capacity: int, world: int, *, stream_overlap: bool) -> bool:
    """Return whether a prefill capacity satisfies DmaAllReduce shard alignment."""
    if capacity < 512 or world <= 1:
        return False
    align = world * 8
    if (capacity * 5120) % align != 0:
        return False
    if stream_overlap and capacity >= 1024 and capacity % 2 == 0:
        if ((capacity // 2) * 5120) % align != 0:
            return False
    return True


def _packed_suffix_uses_collective(
    *,
    use_packed_prefill_collective: bool,
    decoder_start: int | None,
    batch_rows: int,
    req_tokens: int,
    packed_tokens: int,
    prefill_collective,
    world_size: int,
    stream_overlap: bool,
) -> bool:
    """Route sub-DMA wide packed decoder suffixes (e.g. 256 rows on (2, 1024, 2048)) onto collective."""
    if not use_packed_prefill_collective or decoder_start is None:
        return False
    suffix_cap = decoder_suffix_capacity(batch_rows, req_tokens, packed_tokens)
    if suffix_cap <= 0:
        return False
    from b12x.comm import pcie

    return (
        not isinstance(prefill_collective, pcie.DmaAllReduce)
        or not _prefill_uses_dma(suffix_cap, world_size, stream_overlap=stream_overlap)
    )


def _peer_storage_owned_bytes(peer_storage) -> int:
    owned = getattr(peer_storage, "owned", None)
    return sum(owned.values()) if isinstance(owned, Mapping) else 0


def _prepare_narrow_resume_catalog(
    config, weights, requests, pool, inputs, completion, frame, sequence, *,
    runtime, vocabulary_runtime, coordinator, session, workspace, add, resume_inputs,
    examples=None,
):
    """Construct cached-prefix resume graphs with the narrow TP vocabulary layout."""
    for capacity in config.narrow_batch_capacities:
        name = f"narrow-resume{capacity}"
        forward = PreparedResume(
            weights, requests, pool, inputs, completion, frame, sequence,
            rows=capacity, runtime=runtime, vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator, session=session, name=name,
            logits_dtype=torch.float32, workspace=workspace,
            examples=examples,
        )
        add(name, forward, "resume", capacity, 1, resume_inputs, enabled=True)


def _prefill_dma_tokens(config) -> int:
    """Compute the DmaAllReduce token capacity needed across all prepared prefill graphs.

    Non-row-sharded prefill graphs (capacity < 1024, prompt-logprobs scoring,
    non-overlapping streams, or capacities not divisible by 2 * world * 128)
    size the DMA buffer to 1.2x capacity (6144 / 5120) so Engram AllGather fits
    in one transfer. Eligible row-sharded capacities (>= 1024) transfer at most
    half-chunk [capacity // 2, 5120] per DMA call and chunk Engram via AllToAll.
    """
    def _full_tokens(cap: int) -> int:
        return ((cap * 6 + 4) // 5 + 63) // 64 * 64

    world = len(config.devices)
    dma_caps = tuple(
        cap
        for cap in config.prefill_capacities
        if _prefill_uses_dma(cap, world, stream_overlap=config.stream_overlap)
    )
    if not dma_caps:
        return _full_tokens(config.prefill_chunk_size)
    if (
        not config.row_shard_prefill
        or not config.stream_overlap
        or config.prompt_logprobs
        or world <= 1
    ):
        return _full_tokens(max(dma_caps))

    align = 2 * world * 128
    needed = 0
    for cap in dma_caps:
        if cap >= 1024 and cap % align == 0:
            needed = max(needed, cap // 2)
        else:
            needed = max(needed, _full_tokens(cap))
    for _, _, packed in getattr(config, "packed_prefill_shapes", ()):
        if _prefill_uses_dma(packed, world, stream_overlap=config.stream_overlap):
            needed = max(needed, _full_tokens(packed))
    return needed or _full_tokens(max(dma_caps))


def _collective_runtimes(config, group, device, *, coordinator, core_storage, verification_samples):
    """Share one RoCE channel across ordered graph collectives on separate hosts."""
    if len(config.devices) == 1 or config.dp_ep:
        return None, None, None, None, None
    tokens = max(config.prefill_chunk_size, config.decode_tokens, config.request_capacity * config.draft_block_size)
    sample_rows = max(verification_samples, config.request_capacity * config.draft_block_size)
    layouts = ()
    if config.dspark:
        from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast
        from hyperflare_recipes.components.speculation import SpeculativeAcceptance

        batch = max(config.batch_capacities)
        target_max_width = max(getattr(config, "exported_speculative_widths", config.speculative_widths))
        layouts = (SpeculativeAcceptance.broadcast_layout(batch, target_max_width),)
        if config.draft_tokens:
            layouts += (PreparedDraftBlockBroadcast.broadcast_layout(batch, config.draft_tokens),)
    if coordinator.spans_hosts:
        from hyperflare_recipes.components.collectives import packed_broadcast_layout

        # Vocabulary partitions and packed sampling results use the same serial gather channel.
        result_bytes = max((packed_broadcast_layout(layout.values())[1] for layout in layouts), default=0)
        _, local_vocab = TensorParallelShard(0, len(config.devices)).padded_partition(129280, alignment=64)
        context_gather_bytes = (
            max(128, config.decode_tokens, config.packed_prefill_max_tokens) * (5120 // len(config.devices)) * 2
            if config.dspark and 5120 % (len(config.devices) * 64) == 0 else 0
        )
        gather_bytes = max(sample_rows * local_vocab * 4,
                           context_gather_bytes,
                           (result_bytes + 15) // 16 * 16)
        decode_tokens = config.all_reduce_tokens
        runtime = create_roce_runtime(group, device, max_tokens=decode_tokens, pipe_tokens=tokens,
            hidden_size=5120, gather_bytes=gather_bytes, ring=config.roce_ring, ring_open=config.roce_chain, core_storage=core_storage)
        return runtime, runtime, runtime, runtime if layouts else None, runtime if config.dspark else None
    ipc = core_storage.peer_storage
    if config.tiered_moe_offload.enabled:
        # Helios rejects combining peer DMA copy nodes with AsyncTransfer channels.
        collective = create_all_reduce_runtime(
            group,
            device,
            max_tokens=max(config.pcie_all_reduce_tokens, config.prefill_chunk_size),
            hidden_size=5120,
            ipc=ipc,
        )
        prefill = None
    else:
        collective = create_all_reduce_runtime(group, device, max_tokens=config.pcie_all_reduce_tokens, hidden_size=5120, ipc=ipc)
        has_dma_prefill = any(
            _prefill_uses_dma(cap, len(config.devices), stream_overlap=config.stream_overlap)
            for cap in (
                *config.prefill_capacities,
                *(packed for _, _, packed in getattr(config, "packed_prefill_shapes", ())),
            )
        )
        if has_dma_prefill:
            dma_tokens = _prefill_dma_tokens(config)
            dma_wire_codec = prefill_dma_wire_mode(config.prefill_dma_codec)
            dma_codec_kwargs = {"wire_codec": dma_wire_codec} if dma_wire_codec != "bf16" else {}
            prefill = create_dma_all_reduce_runtime(
                group,
                device,
                max_tokens=dma_tokens,
                hidden_size=5120,
                ipc=ipc,
                **dma_codec_kwargs,
            )
        else:
            prefill = None
    _, local_vocab = TensorParallelShard(0, len(config.devices)).padded_partition(129280, alignment=64)
    vocabulary = create_all_gather_runtime(group, device, max_rows=sample_rows,
        columns=local_vocab * len(config.devices) * 2, ipc=ipc)
    draft_vocabulary = (create_all_gather_runtime(group, device, max_rows=sample_rows,
        columns=local_vocab * len(config.devices), ipc=ipc) if (config.dspark and not config.is_dfly2) else None)
    result = create_result_broadcast_runtime(group, device, layouts=layouts, ipc=ipc) if layouts else None
    return collective, prefill, vocabulary, result, draft_vocabulary


class NarrowCollectiveRuntimes(NamedTuple):
    """Compact TP-Attention and sampling PCIe collectives for dual-mode ``narrow-*`` graphs."""

    collective: Any = None
    prefill: Any = None
    vocabulary: Any = None
    result: Any = None
    draft_vocabulary: Any = None
    context: Any = None
    sampling: Any = None
    logprob: Any = None

    def resources(self) -> tuple[Any, ...]:
        """Return runtimes in the retention order expected by ``PreparedModel.resources``."""
        return (
            self.collective,
            self.prefill,
            self.vocabulary,
            self.draft_vocabulary,
            self.result,
            self.sampling,
            self.logprob,
            self.context,
        )

    def close_resources(self) -> tuple[Any, ...]:
        """Return runtimes in the teardown order expected by ``PreparedModel.close_resources``."""
        return (
            self.sampling,
            self.logprob,
            self.result,
            self.prefill,
            self.context,
            self.vocabulary,
            self.draft_vocabulary,
            self.collective,
        )


def _narrow_collective_runtimes(
    config,
    group,
    device,
    *,
    coordinator,
    core_storage,
    verification_samples: int,
    max_prefill_samples: int = 1,
    max_packed_prefill_tokens: int = 0,
) -> NarrowCollectiveRuntimes:
    """Allocate compact TP-Attention + VP-sampling collectives for dual-mode ``narrow-*`` graphs."""
    if not config.dp_ep_narrow_enabled:
        return NarrowCollectiveRuntimes()
    world = len(config.devices)
    narrow_vp = config.narrow_vocabulary_parallel_sampling
    narrow_batch = config.narrow_max_batch
    narrow_max_width = (
        max(
            (*config.speculative_widths, *getattr(config, "exported_speculative_widths", config.speculative_widths)),
            default=1,
        )
        if config.dspark else 1
    )
    layouts = ()
    if config.dspark and narrow_batch > 0:
        from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast
        from hyperflare_recipes.components.speculation import SpeculativeAcceptance

        layouts = (SpeculativeAcceptance.broadcast_layout(narrow_batch, narrow_max_width),)
        if config.draft_tokens:
            layouts += (PreparedDraftBlockBroadcast.broadcast_layout(narrow_batch, config.draft_tokens),)
    _, local_vocab = TensorParallelShard(0, world).padded_partition(129280, alignment=64)
    if coordinator is not None and coordinator.spans_hosts:
        raise ValueError("--dp-ep narrow collectives require single-host PCIe GPUs")
    sizing = config.narrow_sizing
    assert sizing is not None
    ipc = core_storage.peer_storage
    collective = create_all_reduce_runtime(
        group, device, max_tokens=sizing.pcie_all_reduce_tokens, hidden_size=5120, ipc=ipc
    )
    narrow_dma_wire_codec = prefill_dma_wire_mode(config.prefill_dma_codec)
    narrow_dma_codec_kwargs = (
        {"wire_codec": narrow_dma_wire_codec} if narrow_dma_wire_codec != "bf16" else {}
    )
    prefill = (
        create_dma_all_reduce_runtime(
            group,
            device,
            max_tokens=sizing.dma_prefill_max_tokens,
            hidden_size=5120,
            ipc=ipc,
            **narrow_dma_codec_kwargs,
        )
        if sizing.dma_prefill_max_tokens > 0 else None
    )
    eff_verification_samples = max(verification_samples, sizing.verification_samples)
    eff_prefill_samples = max(max_prefill_samples, sizing.max_prefill_samples)
    sampling = logprob = None
    if narrow_vp:
        vocab_rows = max(sizing.vocab_rows_vp, eff_prefill_samples)
        vocabulary = create_all_gather_runtime(
            group, device, max_rows=vocab_rows,
            columns=local_vocab * world * 2, ipc=ipc,
        )
        draft_vocabulary = None
        sampling_cols = vocabulary_verification_summary_columns(narrow_max_width, world)
        sampling = create_all_gather_runtime(
            group, device, max_rows=eff_verification_samples,
            columns=sampling_cols, ipc=ipc,
        )
        logprob = create_all_gather_runtime(
            group, device, max_rows=eff_verification_samples,
            columns=512 * world, ipc=ipc,
        )
    else:
        sample_rows = max(sizing.sample_rows_non_vp, eff_verification_samples, eff_prefill_samples)
        vocabulary = create_all_gather_runtime(
            group, device, max_rows=sample_rows,
            columns=local_vocab * world * 2, ipc=ipc,
        )
        draft_vocabulary = (
            create_all_gather_runtime(
                group, device, max_rows=sample_rows,
                columns=local_vocab * world, ipc=ipc,
            )
            if config.dspark else None
        )
    result = create_result_broadcast_runtime(group, device, layouts=layouts, ipc=ipc) if layouts else None
    # Dual-mode Narrow reuses Wide's full replicated draft.main_projection (gather=None), so no
    # dedicated DcpAllToAll context channel is allocated.
    context = None
    return NarrowCollectiveRuntimes(
        collective=collective,
        prefill=prefill,
        vocabulary=vocabulary,
        result=result,
        draft_vocabulary=draft_vocabulary,
        context=context,
        sampling=sampling,
        logprob=logprob,
    )


_TUNING_RELEASE_DYNAMIC_GROUPS = frozenset(("STATE_ROWS", "KV_PAGES"))


def _release_dynamic_regions(core_storage, unbacked_dynamic, *, groups=None):
    """Unmap VMM backing for dynamic KV/state regions while preserving their virtual reservations."""
    regions = getattr(core_storage, "dynamic_regions", ()) if core_storage is not None else ()
    try:
        for region in regions:
            if groups is not None and getattr(region, "group", None) not in groups:
                continue
            if region.nbytes <= 0:
                continue
            unbacked_dynamic.append((region, region.nbytes))
            while region.mappings:
                addr, sz = region.mappings[-1]
                region.cuda.call("cuMemUnmap", ctypes.c_uint64(addr), ctypes.c_size_t(sz))
                region.mappings.pop()
                region.nbytes -= sz
    except BaseException:
        _restore_dynamic_regions(unbacked_dynamic)
        raise


def _restore_dynamic_regions(unbacked_dynamic):
    """Restore VMM backing for previously unmapped dynamic KV/state regions."""
    while unbacked_dynamic:
        region, saved_nbytes = unbacked_dynamic[-1]
        region.grow(saved_nbytes)
        unbacked_dynamic.pop()


def _bind_reference_draft_heads(model, config):
    if model.draft is None or (config.draft_head_quantization is None and config.markov_head_quantization is None):
        return
    if model.draft_head is not None or model.target_head is not None or model.markov_head is not None:
        return
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head

    draft_head = target_head = None
    if config.draft_head_quantization == "nvfp4":
        draft_head = nvfp4_draft_head(model.lm_head.weight)
    elif config.draft_head_quantization == "mxfp8":
        draft_head = mxfp8_draft_head(model.lm_head.weight)
        target_head = draft_head
    markov_head = (fp8_markov_head(model.draft.markov_w2.weight)
                   if config.markov_head_quantization == "fp8" else None)
    model.bind_draft_heads(draft_head=draft_head, target_head=target_head, markov_head=markov_head)


def _reject_reference_sm103_interleaved_kv_pages(config) -> None:
    if getattr(config, "interleaved_kv_pages", False):
        raise ValueError(
            "reference SM103 preparation does not support --interleaved-kv-pages"
        )


def _prepare_reference_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    _reject_reference_sm103_interleaved_kv_pages(config)
    import gc
    from deepinfer.model_executor.execution_settings import ExecutionSettings
    from deepinfer.model_executor.parallel_utils.parallel_state import LocalProcessGroup, PG
    from ignition.preparation.persistent import allocated_tensor_bytes
    from .config import ModelConfig
    from .reference_checkpoint import ReferenceCheckpoint
    from .reference_engram import ReferenceEngramDelivery
    from .reference_model import (
        ReferenceExpertPreparation, ReferenceModel, reference_yoco_keep_tokens,
    )
    from .reference_parameters import ReferenceParameters

    if core_storage is None:
        raise ValueError("DeepSeek preparation requires core storage")
    if rank != 0 or group is not None or len(config.devices) != 1:
        raise ValueError("reference SM103 preparation requires one local GPU rank")
    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (10, 3):
        raise ValueError("reference SM103 preparation requires an SM103 GPU")
    if torch.distributed.is_initialized():
        raise ValueError("reference SM103 preparation requires single-device process geometry")
    if PG.world is None:
        PG.initialize_local()
    if not isinstance(PG.world, LocalProcessGroup):
        raise ValueError("reference SM103 preparation requires LocalProcessGroup")

    with phase(progress, "Inspect checkpoint"):
        checkpoint = ReferenceCheckpoint(snapshot)
        metadata_path = checkpoint.source.metadata_path
        model_config = ModelConfig.load(metadata_path)
    from hyperflare_recipes.components.model import validate_max_position_embeddings
    validate_max_position_embeddings(metadata_path, config.context, recipe="DeepSeek V4.1")
    dspark_loaded = config.dspark and config.draft_tokens > 0
    config.sm103.validate_model(model_config, dspark=dspark_loaded)
    modes = serving_modes(config.dspark, config.mtp_only)
    verification_width = max(config.speculative_widths) if dspark_loaded else 1
    yoco_keep_tokens = reference_yoco_keep_tokens(
        model_config.decoder_start if model_config.decoder_start is not None else model_config.layers,
        model_config.layers, model_config.text["sliding_window"], verification_width,
        config.prefill_chunk_size)
    target_row_set = set(config.prefill_capacities)
    if yoco_keep_tokens is not None:
        target_row_set.add(yoco_keep_tokens)
    if False in modes:
        target_row_set.update(config.batch_capacities)
    if True in modes:
        target_row_set.update(batch for batch, _ in config.speculative_shapes)
        target_row_set.update(tokens for _, _, tokens in config.packed_speculative_depth_shapes)
    target_rows = tuple(sorted(target_row_set))
    draft_rows = tuple(sorted({batch * (width - 1) for batch, width, _ in config.packed_speculative_depth_shapes}))

    identity = hashlib.sha256(json.dumps({"config": _load_bootstrap_json(
        metadata_path / "config.json", label="bootstrap config"),
        "headers": [s.header_sha256 for s in checkpoint.source.shards], "world_size": 1,
        "contract": "deepseek41.reference-sm103.v2",
        "sm103": config.sm103.to_dict()}, sort_keys=True).encode()).hexdigest()
    session = RecordedPreparationSession(
        compile_workers=config.compile_workers, autotune_effort=config.autotune_effort,
        tuning_replica=config.tuning_replica, native_dense_activations=config.native_dense_activations,
        lock_gpu_clocks=config.lock_gpu_clocks, device=device, checkpoint=identity,
        workload_schema="deepseek41-reference-sm103", numerical_policy="reference-checkpoint",
        coordinator=None, headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
    session.__enter__()

    before_weights = allocated_tensor_bytes(device)
    with phase(progress, "Load reference model and tiered experts"):
        compute_sm_count = 0
        if config.sm103.dynamic_mover is not None:
            import deep_gemm
            from hyperflare_recipes.components.sm103_expert_mover import query_green_context_compute_sms

            _, compute_sm_count = query_green_context_compute_sms(
                device.index, config.sm103.dynamic_mover.worker_sm_count
            )
            deep_gemm.set_num_sms(compute_sm_count)
        with core_storage.transient(allow_pinned=True):
            parameters = ReferenceParameters(checkpoint)
            parameters.load_ordinary(device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        delivery = ReferenceEngramDelivery.from_checkpoint(checkpoint, parameters.config.gpt,
            capacity=max(config.prefill_chunk_size, config.decode_tokens),
            sequence=sequence, frame=frame, host_allocator=core_storage.host_allocate)
        verification_samples = (config.request_capacity * max(config.speculative_widths)
                                if config.packed_verification else config.decode_tokens)
        execution = ExecutionSettings(draft_tokens=config.draft_tokens, batch_invariant=False,
            yoco_prefill_truncation="compact" if yoco_keep_tokens is not None else "off",
            index_memory_limit=max(256 << 20, config.context * 1024),
            sampler_topk=0, confidence_temperature=1.)
        model = ReferenceModel(parameters, None, delivery, execution=execution,
            context=config.context, request_capacity=config.request_capacity,
            prefill_tokens=config.prefill_chunk_size, verification_tokens=verification_samples,
            yoco_keep_tokens=yoco_keep_tokens)
        del parameters
        gc.collect()
        release_unused()
        with core_storage.transient():
            _bind_reference_draft_heads(model, config)
            if config.sm103.host_embed_tokens:
                from .reference_model import relocate_embed_tokens_to_host

                relocate_embed_tokens_to_host(model, core_storage)
        gc.collect()
        release_unused()
        torch.cuda.empty_cache()
        with core_storage.transient(allow_pinned=True):
            experts = ReferenceExpertPreparation.load(checkpoint, dict(config.sm103.placements),
                target_rows=target_rows, draft_rows=draft_rows, storage=core_storage,
                kernel_cache=config.kernel_cache, session=session,
                host_lane_clusters=config.sm103.host_lane_clusters, dspark=dspark_loaded,
                dynamic_mover=config.sm103.dynamic_mover, compute_sm_count=compute_sm_count,
                inline_csf=config.sm103.inline_csf)
            model.attach_experts(experts)
        gc.collect()
        release_unused()
        torch.cuda.empty_cache()
    weights_bytes = max(0, allocated_tensor_bytes(device) - before_weights)

    if progress is not None:
        progress(f"Resident reference tensors: {weights_bytes / (1 << 30):.3f} GiB")
    tier_bytes = config.sm103.expert_bytes(model_config, dspark=dspark_loaded)
    return _assemble_reference_prepared_model(model, config=config, metadata_path=metadata_path,
        snapshot_name=snapshot.name, identity=identity, session=session, core_storage=core_storage,
        sequence=sequence, frame=frame, weights_bytes=weights_bytes, tier_bytes=tier_bytes,
        has_vision=model_config.vision is not None, progress=progress,
        compute_sm_count=compute_sm_count)


def _assemble_reference_prepared_model(model, *, config, metadata_path, snapshot_name, identity,
                                       session, core_storage, sequence, frame, weights_bytes,
                                       tier_bytes, has_vision=True, progress=None,
                                       compute_sm_count=0):
    _reject_reference_sm103_interleaved_kv_pages(config)
    import inspect
    from hyperflare_recipes.components.speculation import SpeculativeRngState
    from ignition.preparation.compilation import _OPTIONS as _COMPILE_OPTIONS
    from ignition.preparation.tensor_metadata import record_numeric_tensor
    from .reference_cache import ReferenceCacheLayout, ReferenceCacheStorage, ReferenceCacheTransaction
    from .reference_engram import ReferenceEngramHistory
    from .reference_generation import ReferenceGeneration, ReferencePrefill
    from .reference_model import _restore_reference_process_globals, declare_reference_weights
    from .reference_resume import ReferenceResume
    from .reference_speculation import ReferenceSpeculation
    from .reference_vision import ReferenceVision

    device = torch.device("cuda", config.devices[0])
    shard = TensorParallelShard(0, 1)
    experts, delivery = model.experts, model.delivery
    if compute_sm_count == 0 and experts.mover is not None:
        from hyperflare_recipes.components.sm103_expert_mover import query_green_context_compute_sms

        _, compute_sm_count = query_green_context_compute_sms(
            device.index, experts.mover.worker_sm_count
        )
    dspark_loaded = config.dspark and config.draft_tokens > 0
    modes = serving_modes(config.dspark, config.mtp_only)

    with core_storage.transient():
        _bind_reference_draft_heads(model, config)
    from hyperflare_recipes.components.sm103_projection import LOW_LATENCY_FP8_MAX_ROWS

    target_small_rows = sorted({
        *(r for r in config.batch_capacities if r <= LOW_LATENCY_FP8_MAX_ROWS),
        *(b for b, _ in config.speculative_shapes if b <= LOW_LATENCY_FP8_MAX_ROWS),
        *(t for _, _, t in config.packed_speculative_depth_shapes if t <= LOW_LATENCY_FP8_MAX_ROWS),
    })
    draft_small_rows = sorted({
        b * (w - 1) for b, w, _ in config.packed_speculative_depth_shapes
        if 1 <= b * (w - 1) <= LOW_LATENCY_FP8_MAX_ROWS
    })
    _restore_reference_process_globals(compute_sm_count)
    model.bind_low_latency_fp8_projections(
        target_rows=target_small_rows, draft_rows=draft_small_rows,
        session=session, kernel_cache=config.kernel_cache)
    sm103_decode_resources = model.bind_sm103_decode_optimizations(
        target_rows=target_small_rows, draft_rows=draft_small_rows,
        kernel_cache=config.kernel_cache, session=session,
        stream_overlap=config.stream_overlap, compute_sm_count=compute_sm_count)
    with phase(progress, "Allocate reference model state"):
        verification_width = max(config.speculative_widths) if dspark_loaded else 1
        geometry = ReferenceCacheLayout.from_config(model.cfg, verification_width=verification_width,
            page_tokens=PAGE_TOKENS, dspark=dspark_loaded)
        snapshots = geometry.continuation.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold a complete DeepSeek continuation")
        slots, blocks = config.request_capacity, config.context // PAGE_TOKENS
        execution_rows = slots
        state_rows = snapshots + execution_rows
        pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        if config.kv_pages is not None:
            pages = config.kv_pages
        bytes_per_page = sum(shape[0] for _, shape in geometry.pages)
        total_memory = virtual_device_memory(device, None, tuning_replica=config.tuning_replica)
        max_row_bytes = min(total_memory, 64 << 30)
        max_page_bytes = min(total_memory, 160 << 30)
        pool = ReferenceCacheStorage.allocate(geometry, state_rows + 1, pages, device,
            storage=core_storage,
            maximum_pages=max(pages, max_page_bytes // bytes_per_page),
            maximum_rows=max(state_rows + 1, max_row_bytes // geometry.continuation.row_bytes),
            backed_slots=min(state_rows + 1, 1 + execution_rows + slots))
        session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        history = ReferenceEngramHistory.from_config(pool.reserved_region("engram_history"), model.cfg)
        requests = DeviceRequestState.allocate(device, vocab_size=model.cfg.vocab_size, capacity=slots)
        inputs = BatchInputs.allocate(max(config.prefill_chunk_size, slots), blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=model.cfg.vocab_size, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)

        vision_state = vision_inputs = vision_prefill = feature_pool = None
        if has_vision and config.image_concurrency:
            tuner = model.vision_language_tuner
            vision_weights = {name: getattr(tuner.params, name)
                              for name in ("image_start", "image_end", "image_newline")}
            vision_inputs = VisionInputs.allocate(device, patches=max(PATCH_CAPACITIES))
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            feature_pool = core_storage.scratch_pool()
            with feature_pool:
                feature_arena = torch.zeros((config.image_concurrency, 4096,
                    vision_weights["image_start"].numel()), dtype=torch.bfloat16, device=device)
            vision_state = VisionState(vision_weights, inputs, vision_prefill, requests, features=4096,
                token_base=model.cfg.vocab_size,
                sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
                feature_type=1, image_slots=config.image_concurrency, arena=feature_arena)

        buffers = dict(inputs.buffers(), **delivery.buffers(), **commands.buffers(), **{
            name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers())
        if vision_state is not None:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

        expert_stagers = {}
        staging = None if config.sm103 is None else config.sm103.prefill_staging
        if staging is not None:
            from hyperflare_recipes.components.megamoe_staging import PreparedExpertStage

            streams = ([torch.cuda.Stream(device=device, priority=-1) for _ in range(2)]
                       if config.stream_overlap else [None, None])
            placements = dict(config.sm103.placements)
            stage_limit = (model.model.yoco_boundary_layer_idx
                           if model.yoco_keep_tokens is not None and model.yoco_keep_tokens < staging.min_rows
                           else len(model.model.layers))
            mover_layer_indices = (
                {tier: idx for idx, (tier, _) in enumerate(experts.mover.layers)}
                if experts.mover is not None else {}
            )
            for index in range(stage_limit):
                expert = experts.weights[f"layers.{index}.ffn"]
                placement = placements[f"layers.{index}.ffn"]
                host_experts = placement.host
                is_indir = bool(expert.host_tier is not None and getattr(expert.host_tier, "indirection", False))
                cold_budget = (placement.experts - len(placement.hbm)) if is_indir else (
                    0 if expert.host_tier is None else expert.host_tier.rows
                )
                if expert.host_tier is not None and cold_budget >= staging.min_cold_experts:
                    worker_mover = None
                    mover_layer_idx = None
                    if is_indir:
                        stage_map = expert.host_tier.live_slot_map
                        stage_ids = range(expert.host_tier.rows)
                        max_cold_rows = cold_budget
                        if expert.host_tier in mover_layer_indices:
                            worker_mover = experts.mover
                            mover_layer_idx = mover_layer_indices[expert.host_tier]
                    else:
                        stage_map = expert.expert_map
                        stage_ids = host_experts
                        max_cold_rows = None
                    expert_stagers[index] = PreparedExpertStage(
                        expert.host_tier, streams[len(expert_stagers) % 2],
                        stage_map, stage_ids, session=session, workspace=arena,
                        name=f"prefill-stage-{index}", min_cold=staging.min_cold_experts,
                        worker_mover=worker_mover, layer_idx=mover_layer_idx,
                        max_cold_rows=max_cold_rows)
            if not expert_stagers:
                raise ValueError("prefill staging requires eligible target host experts")
        model.bind_prefill_staging(expert_stagers, min_rows=1024 if staging is None else staging.min_rows)

    from ignition.preparation import runtime_core_pb2 as _pb2

    reference_terminal_window = 256
    has_terminal_prefill = (
        hasattr(_pb2, "TERMINAL_PREFILL")
        and model.yoco_keep_tokens is not None
        and config.prefill_chunk_size > reference_terminal_window
    )
    terminal_prefill_count = (
        sum(1 for capacity in config.prefill_capacities if capacity > reference_terminal_window)
        if has_terminal_prefill else 0
    )
    forwards, signatures = {}, {}
    count = (len(modes) * (len(config.prefill_capacities) + terminal_prefill_count + 4 * len(config.batch_capacities))
             + len(config.speculative_shapes) + len(config.packed_speculative_depth_shapes)
             + (len(config.batch_capacities) if False in modes else 0)
             + (len(PATCH_CAPACITIES) if vision_state is not None else 0))
    catalog_bytes = {}
    catalog_previous = torch.cuda.memory_allocated(device)
    confidence = rng = proposal_generation = proposal_offset = None
    with phase(progress, "Construct graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None):
            nonlocal catalog_previous
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields),
                speculation_enabled=enabled, packed_token_capacity=packed_tokens,
                draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0)
            allocated = torch.cuda.memory_allocated(device)
            catalog_bytes[kind] = catalog_bytes.get(kind, 0) + allocated - catalog_previous
            catalog_previous = allocated
            stage.update(advance=1)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            for kind, mode, capacities in prefill_modes(
                    config.prefill_capacities, () if enabled else config.batch_capacities, None):
                for capacity in capacities:
                    variants = (
                        (("prefill", False), ("terminal_prefill", True))
                        if has_terminal_prefill and kind == "prefill" and capacity > reference_terminal_window
                        else ((kind, True),)
                    )
                    for graph_kind, terminal in variants:
                        rows = 1 if mode == "prefill" else capacity
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        batch_op = PreparedBatch(inputs, requests, Metadata.allocate(capacity, rows, blocks, device),
                            mode=mode, shard=shard, pool=pool,
                            input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                            validate_prefill=vision_state.validate_prefill
                                if vision_state is not None and mode == "prefill" else None)
                        if terminal:
                            forward = ReferenceGeneration(model, batch_op, history, completion, frame, sequence,
                                session=session, vision=vision_state if mode == "prefill" else None,
                                speculation_enabled=enabled, workspace=arena, name=name)
                        else:
                            forward = ReferencePrefill(model, batch_op, history, completion, frame, sequence,
                                vision=vision_state)
                        fields = ((*forward_inputs, "vision_token_indices", "vision_feature_slot")
                                  if mode == "prefill" and vision_state is not None else forward_inputs)
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields, enabled=enabled)

        if config.dspark:
            rng = SpeculativeRngState.allocate(device, capacity=slots)
            proposal_generation = torch.zeros(slots, dtype=torch.int64, device=device)
            proposal_offset = torch.zeros(slots, dtype=torch.int64, device=device)
            for tensor in (rng.generation, rng.target_offset, proposal_generation, proposal_offset):
                record_numeric_tensor(tensor)
            shared_transaction = ReferenceCacheTransaction(pool) if config.draft_tokens else None
            if config.draft_tokens:
                confidence = core_storage.host_allocate(
                    "proposal_confidence", (2, slots, config.draft_tokens), torch.float32)
                confidence.host_view.zero_()
                buffers["proposal_confidence"] = confidence.device_view
                prefix_limits = torch.zeros(slots, dtype=torch.int32, device=device)
                buffers["speculative_prefix_limits"] = prefix_limits
                packed_inputs = tuple(field for field in forward_inputs if field != "query_lengths")
                packed_inputs += ("speculative_prefix_limits",)
            for batch, _ in reversed(config.speculative_shapes):
                name = f"speculative{batch}x1"
                batch_op = PreparedBatch(inputs, requests, Metadata.allocate(batch, batch, blocks, device),
                    mode="decode", shard=shard, pool=pool, verification_width=1)
                forward = ReferenceSpeculation(model, batch_op, history, completion, frame, sequence,
                    rng=rng, proposal_generation=proposal_generation, proposal_offset=proposal_offset,
                    session=session, workspace=arena)
                add(name, forward, "speculative", batch, 1, forward_inputs, enabled=True)
            for batch, logical_width, packed_tokens in sorted(config.packed_speculative_depth_shapes,
                    key=lambda shape: (shape[2], shape[0], shape[1]), reverse=True):
                depth = logical_width - 1
                name = f"packed-speculative{batch}x{logical_width}-drafts{depth}-tokens{packed_tokens}"
                batch_op = PreparedBatch(inputs, requests, Metadata.allocate(batch, batch, blocks, device),
                    mode="decode", shard=shard, pool=pool, verification_width=logical_width)
                forward = ReferenceSpeculation(model, batch_op, history, completion, frame, sequence,
                    rng=rng, proposal_generation=proposal_generation, proposal_offset=proposal_offset,
                    session=session, prefix_limits=prefix_limits, confidence_output=confidence.device_view,
                    target_token_capacity=packed_tokens, transaction=shared_transaction, workspace=arena)
                add(name, forward, "speculative", batch, logical_width, packed_inputs,
                    enabled=True, packed_tokens=packed_tokens, draft_tokens=depth)

        if vision_state is not None:
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                encoder = ReferenceVision(
                    model.vision_language_tuner, vision_inputs, capacity=capacity, compute_sm_count=compute_sm_count
                )
                add(name, PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                    "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        draft_excluded = (tuple(f"layer{model.cfg.num_hidden_layers + i}.window"
                                for i in range(len(model.draft.layers)))
                          if model.draft is not None else ())
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                forward = ReferenceResume(model, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, session=session, speculation_enabled=enabled, workspace=arena, name=name)
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=None, coordinator=None, session=session, name=name,
                        capacity=capacity, admission_buffers=admission, draft_state=enabled,
                        excluded_regions=() if enabled else draft_excluded)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)

    release_unused()
    torch.cuda.empty_cache()
    if progress is not None:
        msg = (f"before tuning: {torch.cuda.memory_allocated(device) >> 20} MiB allocated, "
               f"{torch.cuda.memory_reserved(device) >> 20} MiB reserved, "
               f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB free")
        progress(msg)
        progress(f"Graph operand allocation by operation: {catalog_bytes}")

    unbacked_dynamic = []

    def release_dynamic_regions():
        # Dynamic KV and state regions are unbacked while CompilePool workers run because
        # materialize() restores them before warmup and CUDA graph capture.
        if not config.compile_decoder:
            return
        torch.cuda.synchronize(device)
        _release_dynamic_regions(core_storage, unbacked_dynamic)

    def restore_dynamic_regions():
        _restore_dynamic_regions(unbacked_dynamic)

    def materialize():
        restore_dynamic_regions()
        if feature_pool is not None:
            feature_pool.materialize()
        pool.clear_for_preparation()

    if feature_pool is not None:
        feature_pool.release_backing()
    try:
        with phase(progress, "Prepare and tune kernels") as stage, transient_tuning_context(
            core_storage, device=device
        ):
            tuning = session.tune(show_progress=progress is not None, console=stage.console)
        stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
        arena.release_preparation()
        release_unused()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Prefill cold-expert staging forks large staging planes onto auxiliary
        # streams; disabling Inductor peak-memory reordering keeps the fork ahead
        # of smaller main-stream work while retaining storage reuse.
        compile_options = ({**_COMPILE_OPTIONS, "reorder_for_peak_memory": False}
                           if expert_stagers else None)
        # DeepGEMM lazily allocates per-stream barrier/workspace tensors on first use and
        # asserts CaptureStatus::None. Because capture_forwards warms on a separate stream,
        # seed the capture stream once here in persistent storage before graph capture.
        import deep_gemm as _dg
        _h = int(model.cfg.hidden_size)
        _hc = int(getattr(model.cfg, "hc_mult", 4))
        _e = 64
        _k = 1
        with core_storage.transient(allow_pinned=True):
            _x = torch.zeros((1, _h), dtype=torch.bfloat16, device=device)
            _res = torch.zeros((1, _hc, _h), dtype=torch.bfloat16, device=device)
            _pm = torch.zeros((1, _hc, 1), dtype=torch.float32, device=device)
            _cm = torch.zeros((1, _hc, _hc), dtype=torch.float32, device=device)
            _fn = torch.zeros((_hc * (_hc + 2), _hc * _h), dtype=torch.float32, device=device)
            _ms = torch.zeros((3,), dtype=torch.float32, device=device)
            _mb = torch.zeros((_hc * (_hc + 2),), dtype=torch.float32, device=device)
            _nw = torch.ones((_h,), dtype=torch.bfloat16, device=device)
            _nres = torch.empty_like(_res)
            _npm = torch.empty_like(_pm)
            _ncm = torch.empty_like(_cm)
            _y = torch.empty_like(_x)
            _gw = torch.zeros((_e, _h), dtype=torch.bfloat16, device=device)
            _gids = torch.empty((1, _k), dtype=torch.int64, device=device)
            _gprob = torch.empty((1, _k), dtype=torch.float32, device=device)
            _ks = torch.zeros((1,), dtype=torch.int32, device=device)
            _ke = torch.zeros((1,), dtype=torch.int32, device=device)
            _sblk = torch.zeros((1, 4), dtype=torch.int32, device=device)
            _cb = torch.zeros((32, _h), dtype=torch.bfloat16, device=device)
            _cd = torch.empty((1, 32), dtype=torch.bfloat16, device=device)
        from ignition.preparation.capture import _seed_warmup_workspaces, _warmup_pools, _warmup_stream

        warm_stream = _warmup_stream(device)
        _seed_warmup_workspaces(warm_stream, device)
        warm_pool = _warmup_pools[torch.cuda.current_device() if device.index is None else device.index]
        mhc_streams = tuple(
            s for s in (stream, getattr(model, "_sm103_aux_stream", None)) if s is not None
        )
        cublaslt_streams = tuple(
            s for s in (getattr(model, "_sm103_aux_kv_stream", None),) if s is not None
        )
        for _seed_stream in (*mhc_streams, warm_stream):
            pool_ctx = (
                torch.cuda.use_mem_pool(warm_pool, device=device)
                if _seed_stream is warm_stream
                else contextlib.nullcontext()
            )
            with pool_ctx, torch.cuda.stream(_seed_stream):
                if hasattr(_dg, "mega_mhc"):
                    _dg.mega_mhc(
                        _x, _res, None, _pm, _cm,
                        fn=_fn, mix_scales=_ms, mix_bases=_mb, hc_mult=_hc,
                        hc_norm_eps=1e-20, hc_pre_eps=1e-6, hc_post_scale=2.0,
                        sinkhorn_eps=1e-6, num_sinkhorn_iters=20,
                        rmsnorm_weight=_nw, rmsnorm_eps=1e-20, rmsnorm_scale=1.0,
                        new_residual=_nres, new_prev_mix=None, new_post_mix=_npm,
                        new_comb_res_mix=_ncm, y_bf16=_y,
                    )
                if _seed_stream in (stream, warm_stream):
                    if hasattr(_dg, "bf16_mega_gate"):
                        _dg.bf16_mega_gate(
                            _x, _gw, num_topk=_k, use_shared_as_routed=False,
                            num_shared_experts=0, routed_scaling_factor=1.0,
                            ep_rank=0, scoring_func="sqrtsoftplus", out=(_gids, _gprob),
                        )
                    if hasattr(_dg, "get_sparse_mqa_logits_metadata"):
                        _dg.get_sparse_mqa_logits_metadata(
                            _ks, _ke, 0, _sblk, torch.float8_e4m3fn, 16,
                        )
            _seed_stream.synchronize()
        for _seed_stream in cublaslt_streams:
            with torch.cuda.stream(_seed_stream):
                if hasattr(_dg, "cublaslt_gemm_nt"):
                    _dg.cublaslt_gemm_nt(_x, _cb, _cd)
            _seed_stream.synchronize()
        del (_x, _res, _pm, _cm, _fn, _ms, _mb, _nw, _nres, _npm, _ncm, _y,
             _gw, _gids, _gprob, _ks, _ke, _sblk, _cb, _cd)
        torch.cuda.empty_cache()
        release_dynamic_regions()
        capture_kwargs = {}
        if "compile_options" in inspect.signature(capture_forwards).parameters:
            capture_kwargs["compile_options"] = compile_options
        graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device, stream=stream,
            pool=graph_pool, collective=None, coordinator=None, compile_decoder=config.compile_decoder,
            progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
            materialize=materialize, warmup_storage=core_storage,
            compile_kinds=("prefill", "terminal_prefill", "decode", "resume", "speculative", "vision"),
            **capture_kwargs)
        persistent_worker = None
        if experts.mover is not None:
            persistent_worker = experts.mover.capture_worker_graph(
                name="sm103_expert_mover", retain_graphs=config.retain_graphs, stream=stream
            )
            buffers[experts.mover.control_buffer_name] = experts.mover.control_region.device_view
    finally:
        restore_dynamic_regions()
        if feature_pool is not None:
            feature_pool.materialize()
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    for stager in expert_stagers.values():
        stager.decision.zero_()
    if experts.mover is not None:
        experts.mover.reset_runtime_state()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    free, total = torch.cuda.mem_get_info(device)
    assets = {"tokenizer": verified_file_asset(metadata_path / "tokenizer.json")}
    buffers["request_pending_token"] = requests.pending_token
    server_config = {"identity": identity, "model_id": snapshot_name,
        "max_sequence_tokens": config.context, "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages, "state_rows": state_rows, "snapshots": snapshots, "page_tokens": PAGE_TOKENS,
        "frontend": prepare_frontend(metadata_path, eos_token_ids=[1], prompt_encoder=PromptEncoder.DEEPSEEK_V41,
            image_spec=DEEPSEEK41_IMAGE_SPEC if vision_state is not None else None),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(), "assets": assets,
        "model_contract": prepare_contract(signatures, buffers, pool,
            image_slots=config.image_concurrency if vision_state is not None else 0,
            page_tokens=PAGE_TOKENS, draft_lag=0 if config.dspark else None, rows=1,
            embedding_tables=range(delivery.num_tables))}
    staging_estimate = 0
    if config.sm103 is not None and config.sm103.prefill_staging is not None:
        from types import SimpleNamespace
        geom = experts.weights["layers.0.ffn"].workspace.geometry
        staging_model = SimpleNamespace(
            text={"hidden_size": geom.hidden, "moe_intermediate_size": geom.intermediate}
        )
        staging_estimate = config.sm103.staging_bytes(staging_model)
    workspace_bytes = sum(workspace.buffer.nbytes for workspace in {
        id(w.workspace): w.workspace for w in experts.weights.values()}.values())
    expert_host_bytes = sum(region.extent for w in experts.weights.values()
                            if w.host_tier is not None for region in w.host_tier.regions)
    offloaded_bytes = sum(weight_src.nbytes + scale_src.nbytes
                          for weight_src, scale_src in delivery.sources.values())
    memory = {"rank": 0, "world_size": 1, "device": config.devices[0],
        "catalog_operand_bytes": catalog_bytes,
        "weights_bytes": weights_bytes, "mapped_host_bytes": expert_host_bytes,
        "expert_tier_bytes": tier_bytes,
        "expert_staging_scratch_estimate": staging_estimate,
        "megamoe_workspace_bytes": workspace_bytes,
        "expert_scale_compression": None,
        "sm103": config.sm103.to_dict(),
        "mla_compute_mode": config.mla_compute_mode,
        "draft_head_quantization": config.draft_head_quantization,
        "markov_head_quantization": config.markov_head_quantization,
        "vocabulary_parallel_sampling": False,
        "target_logits_dtype": "bfloat16" if getattr(model, "target_head", None) is not None else "float32",
        "draft_logits_dtype": ("bfloat16" if config.draft_head_quantization is not None else "float32") if config.dspark else None,
        "offloaded_bytes": offloaded_bytes,
        "continuation_bytes": pool.backing.nbytes, "state_rows": state_rows,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * geometry.continuation.row_bytes,
        "pages": pages, "page_bytes": bytes_per_page, "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * bytes_per_page, "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs), "prefill_capacities": config.prefill_capacities,
        "free_device_bytes": free, "total_device_bytes": total, "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning, "compiled_decoder": config.compile_decoder,
        "draft_prefix_selection": config.draft_prefix_selection}
    if config.dspark:
        exported_widths = config.exported_speculative_widths
        server_config.update(speculative_widths=exported_widths,
            speculative_token_capacity=config.exported_speculative_token_capacity,
            speculative_fixed_width=config.speculative_fixed_width)
        memory.update(speculative_shapes=config.speculative_shapes,
            packed_speculative_shapes=config.packed_speculative_shapes,
            packed_speculative_depth_shapes=config.packed_speculative_depth_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
            packed_speculative_graphs=len(config.packed_speculative_depth_shapes))
    disposable = [reference_engram_zero_buffers(delivery.buffers())]
    if rng is not None:
        disposable.extend((rng.generation, rng.target_offset, proposal_generation, proposal_offset))
    if confidence is not None:
        disposable.append(buffers["speculative_prefix_limits"])
    disposable.extend(inputs.zero_initialized_tensors())
    disposable.extend((frame, sequence))
    disposable.extend(state_zero_initialized_tensors(requests, admission, commands))
    if vision_state is not None:
        disposable.append(vision_state.arena)
        disposable.extend(vision_inputs.disposable_tensors())
        disposable.extend(vision_inputs.zero_initialized_tensors())
        disposable.extend(vision_prefill.zero_initialized_tensors())
        disposable.extend(vision_state.zero_initialized_tensors())
    sm103_zero_ranges = tuple(
        zero_range
        for resource in sm103_decode_resources
        if callable(getattr(resource, "zero_ranges", None))
        for zero_range in resource.zero_ranges()
    )
    worker_kwargs = {"persistent_workers": (persistent_worker,)} if persistent_worker is not None else {}
    for resource in sm103_decode_resources:
        zero_tensors = getattr(resource, "zero_tensors", None)
        if zero_tensors is not None:
            disposable.extend(zero_tensors())
    prepared = PreparedModel(rebuild_weights=declare_reference_weights(model),
        device=config.devices[0], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config, memory_report=memory,
        export_zero_ranges=(
            *storage_ranges(disposable),
            *completion_zero_ranges(completion),
            *sm103_zero_ranges,
            *experts.zero_ranges(),
            *expert_stage_zero_ranges(model.expert_stagers.values()),
        ),
        export_events=delivery.export_events(),
        embedding_catalog=delivery.resident_catalog(),
        core_data=delivery,
        resources=(model, experts, experts.mover, delivery, history, pool, requests, inputs, admission, commands,
            forwards, compiled, stream, graph_pool, session, rng, proposal_generation, proposal_offset,
            confidence, vision_state, vision_inputs, vision_prefill, feature_pool,
            *sm103_decode_resources),
        close_resources=(),
        **worker_kwargs)
    if experts.mover is not None:
        from hyperflare_recipes.components.sm103_expert_mover import attach_worker_metrics_to_export_manifest

        attach_worker_metrics_to_export_manifest(
            prepared, core_storage, control_buffer_name=experts.mover.control_buffer_name
        )
    if confidence is not None:
        prepared.proposal_confidence = confidence.host_view
    return prepared


def _kv_gather_runtime(config, group, device, *, coordinator, core_storage):
    """Allocate a peer-to-peer KV gather channel for single-host row-sharded attention.

    Sizes batch rows to 5x the per-rank shard rows with 512 columns per rank so one
    DcpAllToAll channel covers both full layers ([st, 512]) and mla_wo layers
    ([st, 2560] viewed as [5*st, 512]) without extra IPC handles.
    """
    if (len(config.devices) < 2
            or coordinator is None
            or coordinator.spans_hosts
            or not config.row_shard_attention
            or config.prefill_chunk_size < 1024):
        return None
    from b12x.comm.pcie.pcie_dcp_a2a import (
        DCP_A2A_REQUIRED_SMS, SUPPORTED_WORLD_SIZES as _DCP_WORLD_SIZES,
    )

    world = len(config.devices)
    max_kv_shard_rows = config.prefill_chunk_size // (2 * world)
    if (world not in _DCP_WORLD_SIZES
            or max_kv_shard_rows <= 0
            or torch.cuda.get_device_properties(device).multi_processor_count < DCP_A2A_REQUIRED_SMS):
        return None
    return create_all_gather_runtime(
        group, device, max_rows=5 * max_kv_shard_rows,
        columns=512 * world, ipc=core_storage.peer_storage)


def _cp_kv_gather_runtimes(
    config,
    group,
    device,
    *,
    coordinator,
    core_storage,
    cp_prefill_catalog: dict[int, tuple[int, ...]],
    cp_terminal_prefill_catalog: Mapping[int, tuple[int, ...]] | None = None,
    rank: int,
) -> dict[int, tuple[object, int, tuple[object, ...]]]:
    """Allocate per-CP-group P2P KV gather channels for ``--dp-ep-cp-prefill``.

    Full-world CP groups (e.g. ``CP4`` on 4 GPUs) reuse ``group`` and ``core_storage.peer_storage``.
    Subgroup CP groups (e.g. ``DP2-CP2-EP4`` pairs ``(0, 1)`` and ``(2, 3)`` on 4 GPUs) create
    contiguous subgroups in identical global order, register them on ``coordinator``, and scope
    peer IPC exports via ``core_storage.peer_storage.for_group(cp_group)``.
    """
    if not cp_prefill_catalog:
        return {}
    if not (config.dp_ep and config.dp_ep_cp_prefill):
        return {}
    if len(config.devices) < 2 or coordinator is None or coordinator.spans_hosts:
        raise ValueError("--dp-ep-cp-prefill requires single-host multi-GPU PCIe coordination")
    import torch.distributed as dist
    from b12x.comm.pcie.pcie_dcp_a2a import (
        DCP_A2A_REQUIRED_SMS, SUPPORTED_WORLD_SIZES as _DCP_WORLD_SIZES,
    )

    world = len(config.devices)
    if torch.cuda.get_device_properties(device).multi_processor_count < DCP_A2A_REQUIRED_SMS:
        raise ValueError(
            f"--dp-ep-cp-prefill requires at least {DCP_A2A_REQUIRED_SMS} SMs for b12x DcpAllToAll"
        )
    runtimes: dict[int, tuple[object, int, tuple[object, ...]]] = {}
    for cp_size, capacities in sorted(cp_prefill_catalog.items()):
        if not capacities:
            continue
        if cp_size not in _DCP_WORLD_SIZES or world % cp_size != 0:
            raise ValueError(
                f"CP group size {cp_size} is unsupported for world_size={world} in b12x DcpAllToAll"
            )
        max_st = max(capacities) // (2 * cp_size)
        if max_st <= 0:
            raise ValueError(f"CP group size {cp_size} capacities {capacities} have non-positive shard rows")
        if cp_size == world:
            cp_group = group
            cp_rank = rank
            cp_ipc = core_storage.peer_storage
            subgroups: tuple[object, ...] = ()
        else:
            subgroups = tuple(
                dist.new_group(
                    ranks=list(range(start, start + cp_size)),
                    backend=dist.get_backend(group),
                )
                for start in range(0, world, cp_size)
            )
            for start, subgroup in zip(range(0, world, cp_size), subgroups, strict=True):
                coordinator.register_group(tuple(range(start, start + cp_size)), subgroup)
            cp_group = subgroups[rank // cp_size]
            cp_rank = rank % cp_size
            cp_ipc = core_storage.peer_storage.for_group(cp_group)
        terminal_rows = (
            cp_terminal_suffix_gather_rows(CP_TERMINAL_SUFFIX_TOKENS)
            if (cp_terminal_prefill_catalog and cp_terminal_prefill_catalog.get(cp_size))
            else 0
        )
        kv_rt = create_all_gather_runtime(
            cp_group,
            device,
            max_rows=max(5 * max_st, terminal_rows),
            columns=512 * cp_size,
            ipc=cp_ipc,
        )
        runtimes[cp_size] = (kv_rt, cp_rank, subgroups)
    return runtimes


def _cp_sharded_kv_decode_context(
    config,
    group,
    device,
    *,
    weights,
    coordinator,
    core_storage,
    rank: int,
) -> DcpDecodeContext | None:
    """Allocate shared PCIe head/candidate exchanges and shifted sinks for ``--dp-ep-cp-sharded-kv-decode``."""
    if not (config.dp_ep and config.dp_ep_cp_sharded_kv_decode):
        return None
    max_tokens = config.cp_sharded_kv_decode_max_tokens
    if max_tokens <= 0:
        return None
    world = len(config.devices)
    if world not in (2, 4) or coordinator is None or coordinator.spans_hosts:
        raise ValueError("--dp-ep-cp-sharded-kv-decode requires 2 or 4 single-host PCIe GPUs")
    from b12x.comm.pcie.pcie_dcp_a2a import (
        DCP_A2A_REQUIRED_SMS, SUPPORTED_WORLD_SIZES as _DCP_WORLD_SIZES,
    )

    if world not in _DCP_WORLD_SIZES:
        raise ValueError(f"CP sharded-KV decode world_size={world} is unsupported in b12x DcpAllToAll")
    if torch.cuda.get_device_properties(device).multi_processor_count < DCP_A2A_REQUIRED_SMS:
        raise ValueError(
            f"--dp-ep-cp-sharded-kv-decode requires at least {DCP_A2A_REQUIRED_SMS} SMs for b12x DcpAllToAll"
        )
    total_heads = int(weights.config.text.get("num_attention_heads", 64))
    head_dim = int(weights.config.text.get("head_dim", 512))
    rank_index = persistent_copy(torch.tensor([rank], dtype=torch.int64, device=device))
    record_numeric_tensor(rank_index)
    head_exchange = create_head_exchange(
        group,
        device,
        max_rows=max_tokens,
        heads=total_heads,
        head_dim=head_dim,
        ipc=core_storage.peer_storage,
    )
    candidate_exchange = create_head_exchange(
        group,
        device,
        max_rows=max_tokens,
        heads=DCP_CANDIDATE_HEADS_PER_RANK * world,
        head_dim=DCP_CANDIDATE_HEAD_DIM,
        ipc=core_storage.peer_storage,
    )
    layer_sinks = []
    for layer in weights.layers:
        sink = persistent_copy(shifted_attention_sink(layer.attention["sink"], world))
        record_numeric_tensor(sink)
        layer_sinks.append(sink)
    return DcpDecodeContext(
        world_size=world,
        rank=rank,
        rank_index=rank_index,
        head_exchange=head_exchange,
        candidate_exchange=candidate_exchange,
        coordinator=coordinator,
        layer_sinks=tuple(layer_sinks),
        max_tokens=max_tokens,
        total_heads=total_heads,
        head_dim=head_dim,
    )


def _preseed_dcp_decode_examples(
    examples,
    dcp_decode,
    *,
    max_indexer_rows: int,
    device,
) -> None:
    """Declare shared DCP decode roles at their catalog-maximum row count."""
    if dcp_decode is None or max_indexer_rows <= 0:
        return
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    for plan in plan_dcp_decode_preseed(
        max_tokens=dcp_decode.max_tokens,
        world_size=dcp_decode.world_size,
        total_heads=dcp_decode.total_heads,
        head_dim=dcp_decode.head_dim,
        max_indexer_rows=max_indexer_rows,
    ):
        declaration_tensor(
            examples,
            plan.role,
            plan.shape,
            dtype_map[plan.dtype],
            device,
        )


def _capture_w4a8_resident_repack(
    layers,
    *,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device,
    stream: torch.cuda.Stream,
    graph_pool,
    core_storage,
    serving_graph_names,
    chunk_experts: int = 16,
    kernel_cache: Path | str | None = None,
):
    """Capture an idempotent startup tuning graph that repacks logical MXFP4 resident experts to W4A8.

    Repacking is gated inside the GPU kernels on ``w4a8_repack_needed[0] != 0`` and cleared to ``0``
    at the end of the graph. Live preparation and ``ignition debug-serve`` keep the flag at ``0`` so
    already-prepared weights stay untouched, while exported cores initialize the flag to ``1`` via a
    4-byte ``StridedInitializerSpec`` alongside the raw logical MXFP4 weight segments.
    """
    import tempfile
    from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel

    if type(chunk_experts) is not int or chunk_experts <= 0:
        raise ValueError("chunk_experts must be a positive integer")
    if hidden_size % 8 != 0 or intermediate_size % 8 != 0:
        raise ValueError("W4A8 resident repack requires hidden_size and intermediate_size divisible by 8")
    w1_rows = 2 * intermediate_size
    w13_q_cols = hidden_size // 8
    w2_q_cols = intermediate_size // 8
    w13_words = w1_rows * w13_q_cols
    w2_words = hidden_size * w2_q_cols

    layer_specs = []
    for layer_idx, layer in enumerate(layers):
        experts = getattr(getattr(layer, "experts", None), "experts", layer)
        impl = getattr(experts, "_impl", None)
        rep = getattr(impl, "representation", None)
        rep_val = getattr(rep, "value", None)
        if impl is None or rep_val is None or not hasattr(rep_val, "w13_rp") or not hasattr(rep_val, "w2_rp"):
            raise ValueError(f"resident layer {layer_idx} does not expose b12x W4A8 repacked weights")
        n64_repack = bool(getattr(rep_val, "n64_repack", False))
        w13_layout = str(getattr(getattr(impl, "plan", None), "w13_layout", "w13")).lower()
        if w13_layout != "w13":
            raise ValueError(
                f"resident layer {layer_idx} W4A8 repack requires w13_layout == 'w13', got {w13_layout!r}"
            )
        w13_rp = impl.w1_fp4
        w2_rp = impl.w2_fp4
        if not (w13_rp.is_contiguous() and w2_rp.is_contiguous()):
            raise ValueError(f"resident layer {layer_idx} W4A8 expert weights must be contiguous")
        num_experts = int(w13_rp.shape[0])
        w13_i32 = w13_rp.view(torch.int32).reshape(num_experts, -1)
        w2_i32 = w2_rp.view(torch.int32).reshape(num_experts, -1)
        if int(w13_i32.shape[1]) != w13_words or int(w2_i32.shape[1]) != w2_words:
            raise ValueError(
                f"resident layer {layer_idx} W4A8 word counts ({int(w13_i32.shape[1])}, {int(w2_i32.shape[1])}) "
                f"do not match in-place logical geometry ({w13_words}, {w2_words})"
            )
        if not n64_repack and (
            w1_rows % 256 != 0 or hidden_size % 256 != 0 or intermediate_size % 128 != 0
        ):
            raise ValueError(
                f"resident layer {layer_idx} W4A8 rp repack requires 256/128-aligned geometry without tail padding"
            )
        layer_specs.append((w13_i32, w2_i32, num_experts, n64_repack))

    if not layer_specs:
        raise ValueError("W4A8 resident repack requires at least one expert layer")
    max_chunk = max(min(chunk_experts, num_experts) for _, _, num_experts, _ in layer_specs)
    max_words = max(w13_words, w2_words)

    cache_dir = (
        Path(kernel_cache)
        if kernel_cache is not None
        else Path(tempfile.gettempdir()) / "flare-tiered-moe-kernel"
    )
    mod = init_tiered_kernel(cache_dir)

    repack_needed = persistent_zeros((1,), dtype=torch.int32, device=device)
    repack_status = persistent_zeros((1,), dtype=torch.int32, device=device)
    repack_ready = persistent_zeros((1,), dtype=torch.int32, device=device)
    repack_scratch = persistent_empty((max_chunk * max_words,), dtype=torch.int32, device=device)
    for tensor in (repack_needed, repack_status, repack_ready, repack_scratch):
        record_numeric_tensor(tensor)

    # Materialize every kernel before graph capture while repack_needed == 0 so live prepared GPU
    # weights stay untouched and stream capture never triggers lazy module loading.
    transient_ctx = transient_storage_context(core_storage)
    with torch.cuda.device(device), transient_ctx:
        caller_stream = torch.cuda.current_stream(device)
        stream.wait_stream(caller_stream)
        with torch.cuda.stream(stream):
            warm_needed = torch.zeros((1,), dtype=torch.int32, device=device)
            warm_ready = torch.zeros((1,), dtype=torch.int32, device=device)
            warm_status = torch.zeros((1,), dtype=torch.int32, device=device)
            first_w13, first_w2, _, first_n64 = layer_specs[0]
            mod.tiered_moe_repack_w4a8_resident(
                first_w13,
                first_w2,
                repack_scratch,
                repack_scratch,
                hidden_size,
                intermediate_size,
                int(first_n64),
                warm_needed,
            )
            mod.tiered_moe_finish_w4a8_repack(warm_needed, warm_ready, warm_status)
        stream.synchronize()
        del warm_needed, warm_ready, warm_status

    def _record_all():
        for w13_i32, w2_i32, _, n64_repack in layer_specs:
            mod.tiered_moe_repack_w4a8_resident(
                w13_i32,
                w2_i32,
                repack_scratch,
                repack_scratch,
                hidden_size,
                intermediate_size,
                int(n64_repack),
                repack_needed,
            )
        mod.tiered_moe_finish_w4a8_repack(repack_needed, repack_ready, repack_status)

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.device(device), torch.cuda.graph(graph, pool=graph_pool, stream=stream):
        _record_all()
    stream.synchronize()
    if core_storage is not None:
        record_export_graph(graph, core_storage)
    tuner = TuningGraph(
        graph=graph,
        outputs=("w4a8_repack_ready",),
        status_buffer="w4a8_repack_status",
    )
    binding = TunedBinding(buffer="w4a8_repack_ready", tuning_graph="w4a8_resident_repack")
    bindings = {name: (binding,) for name in serving_graph_names}
    return (
        {"w4a8_resident_repack": tuner},
        bindings,
        {
            "w4a8_repack_needed": repack_needed,
            "w4a8_repack_ready": repack_ready,
            "w4a8_repack_status": repack_status,
        },
        repack_scratch,
    )


def _ep_shadow_layer_budgets_for_config(config) -> tuple[int, ...] | None:
    """Resolve explicit per-layer shadow budgets from a preparation config or test stub."""
    if int(getattr(config, "ep_shadow_experts", 0)) <= 0:
        return None
    resolver = getattr(config, "ep_shadow_layer_budgets", None)
    if callable(resolver):
        resolved = resolver()
        if resolved is not None:
            return tuple(int(value) for value in resolved)
    if isinstance(resolver, (tuple, list)):
        return tuple(int(value) for value in resolver)
    profile = getattr(config, "ep_shadow_profile", None)
    if isinstance(profile, str) and profile.strip():
        return read_ep_shadow_layer_budgets(
            profile,
            num_layers=int(TEXT_GEOMETRY["num_hidden_layers"]),
            max_shadow_experts=int(config.ep_shadow_experts),
        )
    preset = getattr(config, "ep_shadow_layer_experts", None)
    if not isinstance(preset, str) or not preset.strip():
        return None
    return preset_layer_budgets(
        preset,
        num_layers=int(TEXT_GEOMETRY["num_hidden_layers"]),
        max_per_layer=min(int(config.ep_shadow_experts), MAX_ELASTIC_EP_SHADOW_EXPERTS),
    )


def _build_tuning_payload(
    metadata_path,
    manifest,
    shard,
    config,
    *,
    tmx_source=None,
    dfly_identity=None,
    weights=None,
    interleaved_kv_pages: bool = False,
):
    tuning_payload = {
        "config": _load_bootstrap_json(metadata_path / "config.json", label="bootstrap config"),
        "headers": [s.header_sha256 for s in manifest.shards],
        "world_size": shard.world_size,
        "contract": "deepseek41.graph-inputs.v1",
    }
    if getattr(config, "language_model_only", False):
        tuning_payload["language_model_only"] = True
    if interleaved_kv_pages:
        tuning_payload["interleaved_kv_pages"] = True
    if tmx_source is not None:
        tuning_payload["trellismx_manifest_sha256"] = tmx_source.manifest_sha256
    if getattr(config, "prefill_dma_codec", "bf16") != "bf16":
        tuning_payload["prefill_dma_codec"] = config.prefill_dma_codec
    if getattr(config, "dp_ep", False) and getattr(config, "dp_ep_narrow_dma_mxfp8", False):
        tuning_payload["dp_ep_narrow_dma_mxfp8"] = True
    if getattr(config, "dp_ep", False):
        tuning_payload["dp_ep"] = True
        tuning_payload["ep_dispatch_codec"] = config.ep_dispatch_codec
        tuning_payload["ep_combine_codec"] = config.ep_combine_codec
        tuning_payload["ep_expert_layout"] = config.ep_expert_layout
        if config.ep_hetero_recv_tokens > 0:
            tuning_payload["ep_hetero_recv_tokens"] = config.ep_hetero_recv_tokens
        if config.dp_ep_narrow_max_fleet_concurrency > 0:
            tuning_payload["dp_ep_narrow_max_fleet_concurrency"] = config.dp_ep_narrow_max_fleet_concurrency
        if config.dp_ep_prefill_tbo:
            tuning_payload["dp_ep_prefill_tbo"] = True
        if config.dp_ep_verify_tbo:
            tuning_payload["dp_ep_verify_tbo"] = True
            if config.dp_ep_verify_tbo_min_tokens != DP_EP_VERIFY_TBO_MIN_TOKENS:
                tuning_payload["dp_ep_verify_tbo_min_tokens"] = config.dp_ep_verify_tbo_min_tokens
        reserve_sms = getattr(config, "dp_ep_tbo_reserve_sms", 8)
        if reserve_sms != 8:
            tuning_payload["dp_ep_tbo_reserve_sms"] = int(reserve_sms)
        if config.dp_ep_coexec_prefill:
            tuning_payload["dp_ep_coexec_prefill"] = True
        if config.dp_ep_cp_prefill:
            tuning_payload["dp_ep_cp_prefill"] = True
        if getattr(config, "dp_ep_cp_sharded_kv_decode", False):
            tuning_payload["dp_ep_cp_sharded_kv_decode"] = True
        if getattr(config, "ep_shadow_experts", 0) > 0:
            tuning_payload["ep_shadow_experts"] = int(config.ep_shadow_experts)
            shadow_profile = getattr(config, "ep_shadow_profile", None)
            shadow_preset = getattr(config, "ep_shadow_layer_experts", None)
            if shadow_profile is not None:
                profile_bytes = _read_bootstrap_snapshot(
                    Path(shadow_profile).expanduser(), label="ep shadow profile",
                )
                tuning_payload["ep_shadow_profile_sha256"] = hashlib.sha256(profile_bytes).hexdigest()
            elif shadow_preset is not None:
                tuning_payload["ep_shadow_profile_sha256"] = preset_profile_sha256(
                    shadow_preset,
                    num_layers=int(TEXT_GEOMETRY["num_hidden_layers"]),
                )
            if shadow_preset is not None:
                tuning_payload["ep_shadow_layer_experts_preset"] = shadow_preset.strip()
            shadow_budgets = _ep_shadow_layer_budgets_for_config(config)
            if shadow_budgets is not None:
                tuning_payload["ep_shadow_layer_experts"] = list(shadow_budgets)
            if shadow_profile is None or ep_shadow_profile_is_budget_only_profile(shadow_profile):
                tuning_payload["ep_shadow_selection"] = "router_correction_bias"
            if weights is not None:
                w13_caps = getattr(weights, "ep_shadow_csf_w13_record_capacity", None)
                w2_caps = getattr(weights, "ep_shadow_csf_w2_record_capacity", None)
                if w13_caps is not None and w2_caps is not None:
                    tuning_payload["ep_shadow_csf_w13_record_capacity"] = list(w13_caps)
                    tuning_payload["ep_shadow_csf_w2_record_capacity"] = list(w2_caps)
                    quant = getattr(weights, "ep_shadow_csf_quantization", None)
                    if quant is not None:
                        tuning_payload["ep_shadow_csf_quantization"] = str(quant)
        prefill_dispatch = getattr(config, "prefill_ep_dispatch_codec", config.ep_dispatch_codec)
        if prefill_dispatch != config.ep_dispatch_codec:
            tuning_payload["prefill_ep_dispatch_codec"] = prefill_dispatch
        prefill_combine = getattr(config, "prefill_ep_combine_codec", config.ep_combine_codec)
        if prefill_combine != config.ep_combine_codec:
            tuning_payload["prefill_ep_combine_codec"] = prefill_combine
        if getattr(config, "ep_streaming_bar1", False):
            tuning_payload["ep_streaming_bar1"] = True
    if dfly_identity is not None:
        tuning_payload["speculative_method"] = "dfly2"
        tuning_payload["dfly2"] = dfly_identity
    if getattr(weights, "steering", None) is not None:
        tuning_payload["steering_sidecar_sha256"] = weights.steering.sha256.hex()
    if getattr(config, "prefill_w4a4_mx", False):
        tuning_payload["prefill_w4a4_mx"] = True
        if getattr(config, "prefill_w4a4_mx_p1_only", False):
            tuning_payload["prefill_w4a4_mx_p1_only"] = True
    if getattr(config, "dp_ep_verify_w4a4_mx", False):
        tuning_payload["dp_ep_verify_w4a4_mx"] = True
        tuning_payload["dp_ep_verify_w4a4_mx_min_tokens"] = int(
            getattr(config, "dp_ep_verify_w4a4_mx_min_tokens", 128)
        )
        if getattr(config, "dp_ep_verify_w4a4_mx_p1_only", False):
            tuning_payload["dp_ep_verify_w4a4_mx_p1_only"] = True
    if getattr(config, "draft_w4a4_mx", False):
        tuning_payload["draft_w4a4_mx"] = True
    return tuning_payload


def _weight_declaration_components(weights):
    components = ("embedding", "norm", "head", *(() if weights.vision is None else ("vision",)), "draft")
    if weights.replicated_attention is not None:
        components += ("replicated_attention",)
    if getattr(weights, "narrow", None) is not None:
        components += ("narrow",)
    return components


def _create_draft_ep_collective(
    group,
    device,
    *,
    config,
    weights,
    shard,
    ep_collective,
    ep_max_local: int,
    peer_storage,
    progress=None,
):
    """Create the DSpark draft EP All-to-All runtime, aliasing onto `ep_collective` when supported."""
    if not (
        config.dp_ep
        and config.dspark
        and config.draft_tokens > 0
        and not config.is_dfly2
        and shard.world_size > 1
    ):
        return None
    if weights.config.draft is None:
        return None
    draft_ep_max_local = draft_ep_max_local_tokens(config.request_capacity, config.draft_tokens)
    if draft_ep_max_local <= 0:
        return None
    # Aliasing shares ep_collective's IPC slab, epoch bank ring, and scratch views
    # (alias_scratch=True). Target and draft EP rounds must remain strictly serialized
    # (no concurrent dispatch/combine overlap on separate streams) and EpDispatchResult
    # views must be consumed before the next owner/sibling round starts. Captured-graph
    # replay on the single execution stream guarantees this ordering (reinforced by
    # b12x's concurrent-round guard on aliased EpAllToAll instances).
    alias_supported = ep_all_to_all_supports_alias()
    alias_draft_ep = (
        ep_collective is not None
        and can_alias_draft_ep_collective(
            max_local_tokens=ep_max_local,
            draft_max_local_tokens=draft_ep_max_local,
            target_topk=weights.config.text["num_experts_per_tok"],
            draft_topk=weights.config.draft.top_k,
            alias_supported=alias_supported,
        )
    )
    if not alias_draft_ep and progress is not None:
        reason = (
            "installed b12x EpAllToAll lacks alias_from/alias_scratch support"
            if not alias_supported
            else f"draft_ep_max_local={draft_ep_max_local} exceeds target ep_max_local={ep_max_local} or topk"
        )
        progress(f"Draft EP All-to-All falling back to standalone slab ({reason})")
    streaming_bar1_kwargs = (
        {"streaming_bar1": True} if getattr(config, "ep_streaming_bar1", False) else {}
    )
    draft_ep_collective = create_ep_all_to_all_runtime(
        group,
        device,
        max_local_tokens=draft_ep_max_local,
        hidden_size=weights.config.text["hidden_size"],
        local_experts=weights.config.draft.experts // shard.world_size,
        topk=weights.config.draft.top_k,
        dispatch_codec=config.ep_dispatch_codec,
        combine_codec=config.ep_combine_codec,
        expert_layout=config.ep_expert_layout,
        num_banks=EP_NUM_BANKS,
        ipc=peer_storage,
        alias_from=ep_collective if alias_draft_ep else None,
        **streaming_bar1_kwargs,
    )
    if alias_draft_ep and not getattr(draft_ep_collective, "is_aliased", False):
        raise RuntimeError(
            "draft EpAllToAll requested alias_from on an aliasing-capable b12x build "
            "but returned is_aliased=False"
        )
    return draft_ep_collective


def _ep_draft_aliased(draft_ep_collective) -> bool | None:
    """Report draft EP slab aliasing state for `memory_report` (`None` when absent)."""
    if draft_ep_collective is None:
        return None
    return bool(getattr(draft_ep_collective, "is_aliased", False))


def _finalize_ep_runtimes(*runtimes, device, group):
    """Reset unaliased EP runtimes and compute lifetime/accounting summaries."""
    ep_runtimes = tuple(c for c in runtimes if c is not None)
    close_ep_runtimes = tuple(reversed(ep_runtimes))
    if ep_runtimes:
        for runtime in ep_runtimes:
            if hasattr(runtime, "reset_state") and not getattr(runtime, "is_aliased", False):
                runtime.reset_state()
        torch.cuda.synchronize(device)
        if group is not None:
            torch.distributed.barrier(group=group)
    ep_slab_bytes = sum(
        getattr(r, "slab_bytes", 0)
        for r in ep_runtimes
        if not getattr(r, "is_aliased", False)
    )
    ep_zero_ranges = tuple(
        dict.fromkeys(
            z
            for r in ep_runtimes
            if hasattr(r, "zero_ranges")
            and (
                not getattr(r, "is_aliased", False)
                or getattr(r, "_owned_zero_tensors", None) is not None
            )
            for z in r.zero_ranges()
        )
    )
    return ep_runtimes, close_ep_runtimes, ep_slab_bytes, ep_zero_ranges


def _preseed_split_mhc_declarations(
    examples,
    device,
    *,
    weights,
    config,
    modes,
    speculation,
    narrow_speculation=None,
    dcp_speculation=None,
    narrow_weights=None,
    narrow_roce: bool = False,
    dcp_decode_ctx,
    world_size: int,
    native_dense_activations: bool = False,
) -> int:
    """Declare split mHC MXFP8 slabs at the exact catalog maximum before graph build.

    Enumerates the wide, narrow, and DCP decode/draft/verify graphs that can
    actually reach ``PreparedLayer.split_mhc`` and keeps only capacities whose
    weights satisfy the production projection, norm-dtype, device, and A16
    thresholds.  The six ``split_mhc`` roles are declared once per eligible
    family at that family's largest real graph capacity (at most 4096 rows), so
    smaller graphs cannot retain superseded declaration slabs.  Returns the
    number of roles written, or zero when no catalog graph can consume them.
    """
    if not (config.dp_ep and world_size > 1 and config.stream_overlap):
        return 0
    hidden_size = weights.config.text["hidden_size"]
    if (
        type(hidden_size) is not int
        or hidden_size <= 0
        or hidden_size % 128
        or hidden_size not in SUPPORTED_HIDDEN_SIZES
    ):
        return 0
    from hyperflare_recipes.components import sm103_projection

    sm103 = bool(sm103_projection.is_sm103(device))
    if sm103:
        return 0
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.norm.mhc import supports_split_lagged
    from b12x.quantization import mxfp8

    def is_mxfp8_rows_projection(projection) -> bool:
        return (
            isinstance(projection, MXFP8LinearWeight)
            and isinstance(getattr(projection, "weight", None), mxfp8.MXFP8Rows)
            and getattr(projection, "padded_in_features", None) == hidden_size
        )

    norm_support: dict[object, bool] = {}

    def supports_norm_dtype(dtype) -> bool:
        supported = norm_support.get(dtype)
        if supported is None:
            supported = bool(supports_split_lagged(device, 1, hidden_size, dtype))
            norm_support[dtype] = supported
        return supported

    def layer_supported(layer) -> bool:
        residual = getattr(layer, "residual", None)
        if not isinstance(residual, Mapping):
            return False
        attn_norm = residual.get("attn_norm.weight")
        ffn_norm = residual.get("ffn_norm.weight")
        if attn_norm is None or ffn_norm is None:
            return False
        return supports_norm_dtype(attn_norm.dtype) and supports_norm_dtype(ffn_norm.dtype)

    def family_thresholds(layers):
        attention_threshold = None
        shared_threshold = None
        any_supported = False
        for layer in layers or ():
            if not layer_supported(layer):
                continue
            any_supported = True
            attention_weights = getattr(layer, "attention", None)
            if isinstance(attention_weights, Mapping) and is_mxfp8_rows_projection(
                attention_weights.get("qkv_a")
            ):
                paired_mxfp8 = isinstance(
                    getattr(attention_weights.get("q_b"), "weight", None), mxfp8.MXFP8Rows
                )
                cutoff = split_mhc_attention_a16_max_tokens(
                    paired_mxfp8=paired_mxfp8,
                    native_dense_activations=native_dense_activations,
                )
                attention_threshold = (
                    cutoff if attention_threshold is None else min(attention_threshold, cutoff)
                )
            shared_weights = getattr(getattr(layer, "experts", None), "shared", None)
            gate_up = getattr(shared_weights, "gate_up", None)
            if is_mxfp8_rows_projection(gate_up):
                cutoff = split_mhc_shared_a16_max_tokens(
                    out_features=int(gate_up.out_features),
                    native_dense_activations=native_dense_activations,
                )
                shared_threshold = (
                    cutoff if shared_threshold is None else min(shared_threshold, cutoff)
                )
        return attention_threshold, shared_threshold, any_supported

    def draft_layers(owner):
        draft = getattr(owner, "draft", None)
        return getattr(draft, "layers", ()) if draft is not None else ()

    no_family = (None, None, False)
    wide_target = family_thresholds(getattr(weights, "layers", ()))
    wide_draft = family_thresholds(draft_layers(weights))
    narrow_target = (
        family_thresholds(getattr(narrow_weights, "layers", ()))
        if narrow_weights is not None
        else no_family
    )
    narrow_draft = (
        family_thresholds(draft_layers(narrow_weights))
        if narrow_weights is not None
        else no_family
    )
    split_lagged_supported = any(
        group[2] for group in (wide_target, wide_draft, narrow_target, narrow_draft)
    )
    attention_capacities: set[int] = set()
    shared_capacities: set[int] = set()
    roce_cap = _roce_split_mhc_max_tokens() if narrow_roce else None
    wide_target_ep_cap = int(config.ep_slab_max_local_tokens)
    wide_draft_ep_cap = (
        int(draft_ep_max_local_tokens(config.request_capacity, config.draft_tokens))
        if (
            config.dp_ep
            and config.dspark
            and config.draft_tokens > 0
            and not config.is_dfly2
            and world_size > 1
            and getattr(getattr(weights, "config", None), "draft", None) is not None
        )
        else 0
    )

    def add_graph(
        group,
        capacity,
        *,
        mode: str,
        narrow: bool = False,
        dp_ep_wide: bool = False,
        ep_cap: int = 0,
    ) -> None:
        capacity = int(capacity)
        if capacity <= 0 or capacity > SPLIT_LAGGED_MAX_TOKENS:
            return
        if narrow and roce_cap is not None and capacity > roce_cap:
            return
        attention_threshold, shared_threshold, _ = group
        if attention_threshold is not None and capacity > attention_threshold:
            attention_capacities.add(capacity)
        if shared_threshold is not None:
            shared_rows = split_mhc_shared_graph_rows(
                capacity,
                mode=mode,
                dp_ep=dp_ep_wide,
                ep_cap=ep_cap,
                stream_overlap=config.stream_overlap,
                dp_ep_prefill_tbo=config.dp_ep_prefill_tbo,
                dp_ep_verify_tbo=config.dp_ep_verify_tbo,
                dp_ep_verify_tbo_min_tokens=config.dp_ep_verify_tbo_min_tokens,
            )
            if shared_rows is not None and shared_rows > shared_threshold:
                shared_capacities.add(shared_rows)

    def add_speculation_catalog(
        spec,
        *,
        target,
        draft,
        raw_width1,
        raw_packed,
        split_shapes,
        narrow: bool,
        target_dp_ep: bool,
        target_ep_cap: int,
        draft_dp_ep: bool,
        draft_ep_cap: int,
    ) -> None:
        if spec is None:
            return
        for batch, _ in raw_width1:
            add_graph(
                target,
                batch,
                mode="decode",
                narrow=narrow,
                dp_ep_wide=target_dp_ep,
                ep_cap=target_ep_cap,
            )
        plan = _plan_speculative_packed_schedule(
            tuple(raw_packed or ()),
            config.speculative_schedule,
            draft_tokens=config.draft_tokens,
            is_dfly2=config.is_dfly2,
            split_draft_tokens=config.split_speculative_drafts,
            split_shapes=split_shapes,
        )
        if not (config.draft_tokens and plan.sorted_packed):
            return
        block_size = int(getattr(spec, "block_size", max(1, config.draft_tokens)))
        for batch in plan.proposal_batches:
            depths = plan.proposal_depths_by_batch.get(batch, ())
            if any(int(depth) >= 1 for depth in depths):
                add_graph(
                    draft,
                    int(batch) * block_size,
                    mode="draft",
                    narrow=narrow,
                    dp_ep_wide=draft_dp_ep,
                    ep_cap=draft_ep_cap,
                )
        if plan.emit_fused:
            for _, packed_tokens in plan.sorted_packed:
                add_graph(
                    target,
                    packed_tokens,
                    mode="verify",
                    narrow=narrow,
                    dp_ep_wide=target_dp_ep,
                    ep_cap=target_ep_cap,
                )
        if plan.emit_split and plan.split_packed:
            for _, packed_tokens in plan.split_packed:
                add_graph(
                    target,
                    packed_tokens,
                    mode="verify",
                    narrow=narrow,
                    dp_ep_wide=target_dp_ep,
                    ep_cap=target_ep_cap,
                )

    if False in modes:
        for capacity in config.batch_capacities:
            add_graph(
                wide_target,
                capacity,
                mode="decode",
                dp_ep_wide=True,
                ep_cap=wide_target_ep_cap,
            )
    add_speculation_catalog(
        speculation,
        target=wide_target,
        draft=wide_draft,
        raw_width1=config.speculative_shapes if speculation is not None else (),
        raw_packed=config.packed_speculative_shapes if speculation is not None else (),
        split_shapes=getattr(config, "wide_split_packed_speculative_shapes", None),
        narrow=False,
        target_dp_ep=True,
        target_ep_cap=wide_target_ep_cap,
        draft_dp_ep=bool(wide_draft_ep_cap > 0),
        draft_ep_cap=wide_draft_ep_cap,
    )
    add_speculation_catalog(
        narrow_speculation,
        target=narrow_target,
        draft=narrow_draft,
        raw_width1=(
            config.narrow_speculative_shapes if narrow_speculation is not None else ()
        ),
        raw_packed=(
            config.narrow_packed_speculative_shapes if narrow_speculation is not None else ()
        ),
        split_shapes=getattr(config, "narrow_split_packed_speculative_shapes", None),
        narrow=True,
        target_dp_ep=False,
        target_ep_cap=0,
        draft_dp_ep=False,
        draft_ep_cap=0,
    )
    if dcp_decode_ctx is not None and False in modes:
        for capacity in config.cp_sharded_kv_decode_capacities:
            add_graph(narrow_target, capacity, mode="decode", narrow=True)
    add_speculation_catalog(
        dcp_speculation,
        target=narrow_target,
        draft=narrow_draft,
        raw_width1=(
            config.cp_sharded_kv_decode_speculative_shapes if dcp_speculation is not None else ()
        ),
        raw_packed=(
            config.cp_sharded_kv_decode_packed_speculative_shapes
            if dcp_speculation is not None
            else ()
        ),
        split_shapes=getattr(config, "cp_sharded_kv_decode_split_packed_speculative_shapes", None),
        narrow=True,
        target_dp_ep=False,
        target_ep_cap=0,
        draft_dp_ep=False,
        draft_ep_cap=0,
    )
    specs = plan_split_mhc_declarations(
        attention_token_capacities=tuple(sorted(attention_capacities)),
        shared_token_capacities=tuple(sorted(shared_capacities)),
        dp_ep=bool(config.dp_ep),
        world_size=world_size,
        stream_overlap=bool(config.stream_overlap),
        hidden_size=hidden_size,
        attention_mxfp8=bool(attention_capacities),
        shared_mxfp8=bool(shared_capacities),
        sm103=sm103,
        split_lagged_supported=split_lagged_supported,
    )
    if not specs:
        return 0
    dtypes = {"float8_e4m3fn": torch.float8_e4m3fn, "uint8": torch.uint8}
    for role, shape, dtype_name in specs:
        declaration_tensor(examples, role, shape, dtypes[dtype_name], device)
    return len(specs)


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    if config.sm103 is not None:
        return _prepare_reference_rank(snapshot, config, rank=rank, group=group,
                                       progress=progress, core_storage=core_storage)
    if core_storage is None:
        raise ValueError("DeepSeek preparation requires core storage")
    if getattr(config, "interleaved_kv_pages", False):
        from . import pool as _pool_mod

        _require_interleaved = getattr(_pool_mod, "require_interleaved_kv_pages_support", None)
        if callable(_require_interleaved):
            _require_interleaved()
    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    lcm_shards = config.lcm_shards
    if lcm_shards is None:
        lcm_shards = core_snapshot.current_lcm_shards()
    if lcm_shards is not None:
        if config.dp_ep:
            raise ValueError("lcm_shards cannot accompany dp_ep")
        from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition

        EmbeddingHeadPartition.resolve_lcm_shards(24, shard.world_size, lcm_shards)
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
    metadata_path = manifest.metadata_path
    from hyperflare_recipes.components.model import validate_max_position_embeddings
    validate_max_position_embeddings(metadata_path, config.context, recipe="DeepSeek V4.1")
    coordinator = CollectivePreparation(group) if group is not None else None
    if config.dp_ep and coordinator is not None and coordinator.spans_hosts:
        raise ValueError("--dp-ep requires single-host PCIe GPUs and does not support multi-host or RoCE placements")
    load_engram_full = (
        shard.world_size > 1
        and not config.dp_ep
        and not config.tiered_moe_offload.enabled
        and max(config.prefill_capacities, default=0) >= 512
        and (coordinator is None or not coordinator.spans_hosts or config.row_shard_prefill)
    )
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
    from .trellismx import resolve_trellismx_source, trellismx_predictor_model_tag

    tmx_source = (
        config.trellismx_source
        if config.trellismx_source is not None
        else resolve_trellismx_source(manifest.snapshot, world_size=shard.world_size)
    )
    if config.dp_ep and tmx_source is not None:
        raise ValueError("TrellisMX sidecars cannot accompany dp_ep")
    model_tag = trellismx_predictor_model_tag(tmx_source)
    offload_params = config.tiered_moe_offload
    if tmx_source is not None and offload_params.enabled:
        offload_params = replace(offload_params, default_predictor_model=model_tag)
    tiered = TieredMoeAttachment.configure(
        offload_params,
        model_tag=model_tag,
        num_layers=40,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=2304 // shard.world_size,
        top_k=6,
        kernel_cache=config.kernel_cache,
        manifest=manifest,
        group=group,
        checkpoint_key_salt=tmx_source.manifest_sha256 if tmx_source is not None else None,
        s_active_decode=96,
        s_active_prefill=128,
        router_score_mode="sqrtsoftplus",
        k_dma=1,
        k_nvme=4,
        rank=shard.rank,
        world_size=shard.world_size,
        lcm_shards=lcm_shards,
    )
    dfly_identity = None
    with core_storage.transient():
        weights = ModelWeights.load(manifest, device, shard=shard, progress=progress,
                                    dspark=config.dspark and not config.is_dfly2,
                                    confidence=config.draft_tokens > 0 and not config.is_dfly2,
                                    expert_scale_compression=config.expert_scale_compression,
                                    draft_head_quantization=None if config.is_dfly2 else config.draft_head_quantization,
                                    markov_head_quantization=None if config.is_dfly2 else config.markov_head_quantization,
                                    vocabulary_parallel_sampling=config.vocabulary_parallel_sampling,
                                    engram_full_projection=load_engram_full,
                                    row_shard_attention=config.row_shard_attention,
                                    tiered_packer=tiered.packer,
                                    share_expert_slabs=tiered.shares_resident_slabs,
                                    steering_sidecar=config.steering_sidecar,
                                    lcm_shards=lcm_shards,
                                    trellismx_source=tmx_source,
                                    dp_ep=config.dp_ep,
                                    ep_expert_layout=config.ep_expert_layout,
                                    ep_shadow_experts=config.ep_shadow_experts,
                                    ep_shadow_profile=config.ep_shadow_profile,
                                    layer_shadow_experts=getattr(config, "ep_shadow_layer_budgets", None),
                                    dp_ep_narrow=config.dp_ep_narrow_enabled,
                                    narrow_vocabulary_parallel_sampling=config.narrow_vocabulary_parallel_sampling,
                                    language_model_only=bool(getattr(config, "language_model_only", False)),
                                    group=group)
        if config.is_dfly2:
            dfly_snapshot = Path(config.draft_checkpoint).resolve()
            dfly_manifest = inspect_indexed_checkpoint(dfly_snapshot)
            dfly_identity = {
                "config": _load_bootstrap_json(
                    dfly_manifest.metadata_path / "config.json", label="DFly2 bootstrap config",
                ),
                "headers": [s.header_sha256 for s in dfly_manifest.shards],
                "body_quantization": config.draft_body_quantization,
                "head_quantization": config.draft_head_quantization,
            }
            del dfly_manifest
            dfly_cfg = DFly2Config.load(dfly_snapshot, weights.config)
            dfly_model_cfg = replace(weights.config, draft_override=dfly_cfg)
            dfly_load_kwargs = (
                {"language_model_only": config.language_model_only}
                if "language_model_only" in inspect.signature(DFly2Weights.load).parameters
                else {}
            )
            dfly_weights = DFly2Weights.load(
                dfly_snapshot, dfly_model_cfg, device, shard=shard, target_head=weights.head,
                progress=progress, expert_scale_compression=config.expert_scale_compression,
                draft_head_quantization=config.draft_head_quantization,
                draft_body_quantization=config.draft_body_quantization,
                **dfly_load_kwargs,
            )
            weights = replace(
                weights,
                config=dfly_model_cfg,
                draft=dfly_weights,
                allocated_bytes=weights.allocated_bytes + dfly_weights.allocated_bytes,
                scale_scratch=(
                    *getattr(weights, "scale_scratch", ()),
                    *getattr(dfly_weights, "scale_scratch", ()),
                ),
            )
            annotate_deepseek41_weights(
                weights,
                lcm_shards=lcm_shards,
                vocabulary_parallel_sampling=config.vocabulary_parallel_sampling,
            )
        release_unused()
    tiered.bind_weights(weights, device=device, core_storage=core_storage)
    if progress is not None:
        progress("Target head: BF16 checkpoint weights with FP32 accumulation and logits")
    if progress is not None:
        progress(f"Resident model tensors: {weights.allocated_bytes / (1 << 30):.3f} GiB per rank")
    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    has_terminal_op = _has_terminal_prefill_op()
    has_terminal_prefill = has_terminal_op and weights.config.decoder_start is not None
    cp_prefill_catalog = (
        config.cp_prefill_catalog
        if (config.dp_ep and config.dp_ep_cp_prefill and has_terminal_prefill)
        else {}
    )
    max_cp_prefill_tokens = max((max(caps) for caps in cp_prefill_catalog.values() if caps), default=0)
    prefill_input_tokens = max(config.prefill_chunk_size, max_cp_prefill_tokens)
    tables_shard = TensorParallelShard(0, 1) if config.dp_ep else shard
    tables = Tables.prepare(manifest, weights.config, tokens=max(prefill_input_tokens, config.decode_tokens),
        device=device, sequence=sequence, frame=frame, host_allocator=core_storage.host_allocate, progress=progress,
        shard=tables_shard, lcm_shards=None if config.dp_ep else lcm_shards)
    with phase(progress, "Allocate model state and collectives"):
        interleaved_kv_pages = bool(getattr(config, "interleaved_kv_pages", False))
        interleaved_kwargs = {"interleaved_kv_pages": True} if interleaved_kv_pages else {}
        layout = continuation_layout(
            weights.config,
            dspark=config.dspark and not config.is_dfly2,
            dfly2=config.is_dfly2,
            **interleaved_kwargs,
        )
        snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold a complete DeepSeek continuation")
        slots, blocks = config.request_capacity, config.context // PAGE_TOKENS
        # Active continuation execution uses one state row per concurrent request slot
        # (matching RECIPE.verification_rows = 0 and the reference allocator above).
        target_max_width = (
            max(getattr(config, "exported_speculative_widths", config.speculative_widths))
            if config.dspark else 1
        )
        execution_rows = slots
        state_rows = snapshots + execution_rows
        pages = (prefill_input_tokens + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        if config.kv_pages is not None:
            pages = config.kv_pages
        bytes_per_page = page_bytes(weights.config, **interleaved_kwargs)
        total_memory = virtual_device_memory(device, group, tuning_replica=config.tuning_replica)
        max_row_bytes = min(total_memory, 64 << 30)
        pool = ContinuationPool.allocate(weights.config, state_rows + 1, pages, device,
            storage=core_storage, maximum_pages=total_memory // bytes_per_page,
            maximum_rows=max(state_rows + 1, max_row_bytes // layout.row_bytes),
            backed_slots=min(state_rows + 1, 1 + execution_rows + slots),
            dspark=config.dspark and not config.is_dfly2, dfly2=config.is_dfly2,
            **interleaved_kwargs)
        requests = DeviceRequestState.allocate(device, vocab_size=129280, capacity=slots)
        has_steering = getattr(weights, "steering", None) is not None
        cp_terminal_prefill_catalog = (
            config.cp_terminal_prefill_catalog
            if (cp_prefill_catalog and not has_steering)
            else {}
        )
        inputs = BatchInputs.allocate(
            prefill_input_tokens, blocks, device, capacity=slots, steering=has_steering,
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=129280, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        verification_samples = (
            slots * target_max_width
            if config.packed_verification else config.decode_tokens
        )
        collective, prefill_collective, vocabulary_collective, result_collective, draft_vocabulary_collective = _collective_runtimes(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            verification_samples=verification_samples)
        kv_collective = _kv_gather_runtime(
            config, group, device, coordinator=coordinator, core_storage=core_storage)
        cp_kv_runtimes = _cp_kv_gather_runtimes(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            cp_prefill_catalog=cp_prefill_catalog,
            cp_terminal_prefill_catalog=cp_terminal_prefill_catalog,
            rank=rank)
        cp_kv_collectives = tuple(entry[0] for entry in cp_kv_runtimes.values())
        cp_kv_subgroups = tuple(sub for entry in cp_kv_runtimes.values() for sub in entry[2])
        dcp_decode_ctx = _cp_sharded_kv_decode_context(
            config, group, device, weights=weights, coordinator=coordinator,
            core_storage=core_storage, rank=rank,
        )
        dcp_decode_close_resources = (
            (dcp_decode_ctx.candidate_exchange, dcp_decode_ctx.head_exchange)
            if dcp_decode_ctx is not None
            else ()
        )
        dcp_decode_resources = (
            (dcp_decode_ctx, dcp_decode_ctx.rank_index, *dcp_decode_ctx.layer_sinks, *dcp_decode_close_resources)
            if dcp_decode_ctx is not None
            else ()
        )
        context_collective = _context_gather_runtime(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            collective=collective)
        use_vp_sampling = config.vocabulary_parallel_sampling and shard.world_size > 1
        sampling_collective = logprob_collective = None
        if use_vp_sampling:
            sampling_cols = vocabulary_verification_summary_columns(target_max_width, shard.world_size)
            sampling_collective = (collective if coordinator.spans_hosts else create_all_gather_runtime(
                group, device, max_rows=verification_samples, columns=sampling_cols,
                ipc=core_storage.peer_storage))
            logprob_collective = (collective if coordinator.spans_hosts else create_all_gather_runtime(
                group, device, max_rows=verification_samples, columns=512 * shard.world_size,
                ipc=core_storage.peer_storage))
        ep_max_local = config.ep_max_local_tokens
        ep_slab_max_local = config.ep_slab_max_local_tokens
        ep_tbo_slab_max_local = config.ep_tbo_slab_max_local_tokens
        ep_streaming_bar1_kwargs = (
            {"streaming_bar1": True} if getattr(config, "ep_streaming_bar1", False) else {}
        )
        ep_collective = (
            create_ep_all_to_all_runtime(
                group,
                device,
                max_local_tokens=ep_slab_max_local,
                hidden_size=weights.config.text["hidden_size"],
                local_experts=weights.config.text["n_routed_experts"] // shard.world_size,
                topk=weights.config.text["num_experts_per_tok"],
                dispatch_codec=config.ep_dispatch_codec,
                combine_codec=config.ep_combine_codec,
                expert_layout=config.ep_expert_layout,
                num_banks=EP_NUM_BANKS,
                ipc=core_storage.peer_storage,
                **ep_streaming_bar1_kwargs,
            )
            if (config.dp_ep and shard.world_size > 1)
            else None
        )
        # PreparedDecoder/PreparedLayer only enable DP-EP when an EP runtime exists
        # (and world_size > 1); single-rank exports keep the plain non-DP path.
        wide_dp_ep = bool(config.dp_ep and ep_collective is not None)
        # Dual-channel TBO allocates an independent second EP runtime with its own IPC slab,
        # epoch ring, and scratch buffers so strip 1 dispatch overlaps routed MoE(0) and strip 0
        # combine overlaps routed MoE(1) without bank-parity or scratch races.
        use_prefill_ep_alias = (
            ep_collective is not None
            and (
                config.prefill_ep_dispatch_codec != config.ep_dispatch_codec
                or config.prefill_ep_combine_codec != config.ep_combine_codec
            )
        )
        # Only the primary must always accommodate mixed waves. Without verify TBO, no
        # base-codec consumer uses the second channel, so prefill owns it at narrower widths.
        prefill_owns_alt = (
            use_prefill_ep_alias and config.dp_ep_prefill_tbo and not config.dp_ep_verify_tbo
        )
        ep_collective_tbo = (
            create_ep_all_to_all_runtime(
                group,
                device,
                max_local_tokens=ep_tbo_slab_max_local,
                hidden_size=weights.config.text["hidden_size"],
                local_experts=weights.config.text["n_routed_experts"] // shard.world_size,
                topk=weights.config.text["num_experts_per_tok"],
                dispatch_codec=config.ep_dispatch_codec,
                combine_codec=config.ep_combine_codec,
                expert_layout=config.ep_expert_layout,
                num_banks=EP_NUM_BANKS,
                ipc=core_storage.peer_storage,
                **ep_streaming_bar1_kwargs,
            )
            if (ep_collective is not None and ep_tbo_slab_max_local > 0 and not prefill_owns_alt)
            else None
        )
        # Primary prefill always aliases the base. For the second runtime, alias_from=None
        # gives prefill its own narrower allocation when prefill_owns_alt is active.
        prefill_ep_collective = (
            create_ep_all_to_all_runtime(
                group,
                device,
                max_local_tokens=ep_slab_max_local,
                hidden_size=weights.config.text["hidden_size"],
                local_experts=weights.config.text["n_routed_experts"] // shard.world_size,
                topk=weights.config.text["num_experts_per_tok"],
                dispatch_codec=config.prefill_ep_dispatch_codec,
                combine_codec=config.prefill_ep_combine_codec,
                expert_layout=config.ep_expert_layout,
                num_banks=EP_NUM_BANKS,
                ipc=core_storage.peer_storage,
                alias_from=ep_collective,
                **ep_streaming_bar1_kwargs,
            )
            if use_prefill_ep_alias
            else None
        )
        prefill_ep_collective_tbo = (
            create_ep_all_to_all_runtime(
                group,
                device,
                max_local_tokens=ep_tbo_slab_max_local,
                hidden_size=weights.config.text["hidden_size"],
                local_experts=weights.config.text["n_routed_experts"] // shard.world_size,
                topk=weights.config.text["num_experts_per_tok"],
                dispatch_codec=config.prefill_ep_dispatch_codec,
                combine_codec=config.prefill_ep_combine_codec,
                expert_layout=config.ep_expert_layout,
                num_banks=EP_NUM_BANKS,
                ipc=core_storage.peer_storage,
                alias_from=ep_collective_tbo,
                **ep_streaming_bar1_kwargs,
            )
            if (use_prefill_ep_alias and ep_tbo_slab_max_local > 0)
            else None
        )
        draft_ep_collective = _create_draft_ep_collective(
            group,
            device,
            config=config,
            weights=weights,
            shard=shard,
            ep_collective=ep_collective,
            ep_max_local=ep_slab_max_local,
            peer_storage=core_storage.peer_storage,
            progress=progress,
        )
        tables = replace(tables, readiness_runtime=collective)
        tuning_payload = _build_tuning_payload(
            metadata_path,
            manifest,
            shard,
            config,
            tmx_source=tmx_source,
            dfly_identity=dfly_identity,
            weights=weights,
            interleaved_kv_pages=interleaved_kv_pages,
        )
        tuning_identity = hashlib.sha256(json.dumps(tuning_payload, sort_keys=True).encode()).hexdigest()
        identity_payload = {**tuning_payload, **tiered.identity_fields()}
        identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            device=device, checkpoint=tuning_identity, forward_namespace=tiered.identity_fields(),
            workload_schema="deepseek41-text", numerical_policy="default", coordinator=coordinator,
            headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
        session.__enter__()
        unbacked_dynamic = []

        def _clear_pool_if_backed():
            if not unbacked_dynamic:
                pool.clear_for_preparation()

        session.register_benchmark_resource("continuations", pool, restore=_clear_pool_if_backed)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        examples = {}
        scratch_examples = {}
        metadata_examples = {}
        candidate_tokens = _prefill_candidate_tokens(
            config.prefill_chunk_size,
            config.packed_prefill_shapes,
            decoder_start=weights.config.decoder_start,
            candidate_source_layer_id=weights.config.text["candidate_source_layer_id"],
        )
        if config.prompt_logprobs:
            _preseed_scored_candidates(
                scratch_examples, device, prefill=config.prefill_chunk_size, decode=config.decode_tokens,
                narrow=config.narrow_decode_tokens if config.dp_ep_narrow_enabled else 0,
                dcp=max(config.cp_sharded_kv_decode_capacities, default=0) if dcp_decode_ctx is not None else 0,
            )
        scratch_world = 1 if config.dp_ep else shard.world_size
        prefill_runtime_is_dma = bool(
            _is_dma_runtime(collective)
            or (prefill_collective is not None and _is_dma_runtime(prefill_collective))
        )
        prefill_row_shard_surfaces = bool(
            (collective is not None and row_shard_surfaces(collective))
            or (prefill_collective is not None and row_shard_surfaces(prefill_collective))
        )
        prefill_engram_needs_gathered = engram_scratch_needs_gathered_for(
            weights=weights,
            tables=tables,
            world=scratch_world,
            max_tokens=int(config.prefill_chunk_size),
            runtime_is_dma=prefill_runtime_is_dma,
            row_shard_prefill=bool(config.row_shard_prefill),
            row_shard_surfaces=prefill_row_shard_surfaces,
        )
        decoder_engram_needs_gathered = engram_scratch_needs_gathered_for(
            weights=weights,
            tables=tables,
            world=scratch_world,
            max_tokens=int(config.decode_tokens),
            runtime_is_dma=_is_dma_runtime(collective),
            row_shard_prefill=False,
            row_shard_surfaces=False,
        )
        private_dp_ep_logits = bool(config.dp_ep and shard.world_size > 1 and not use_vp_sampling)
        decoder_local_logits_rows = (
            min(verification_samples, config.decode_tokens) if private_dp_ep_logits else None
        )
        prefill_storage = Scratch.allocate(
            config.prefill_chunk_size,
            config.packed_prefill_max_batch,
            scratch_world,
            device,
            candidate_tokens=candidate_tokens,
            local_logits_rows=(
                max(config.packed_prefill_max_batch, decoder_local_logits_rows)
                if decoder_local_logits_rows is not None else None
            ),
            full_logits_rows=0 if private_dp_ep_logits else None,
            examples=scratch_examples,
            dp_ep=wide_dp_ep,
            engram_needs_gathered=prefill_engram_needs_gathered,
        )
        scored_storage = (Scratch.allocate(config.prefill_chunk_size, 1, scratch_world, device,
            candidate_tokens=config.prefill_chunk_size, examples=scratch_examples,
            dp_ep=wide_dp_ep, engram_needs_gathered=prefill_engram_needs_gathered)
            if config.prompt_logprobs else None)
        decoder_storage = Scratch.allocate(
            config.decode_tokens,
            verification_samples,
            scratch_world,
            device,
            local_logits_rows=decoder_local_logits_rows,
            full_logits_rows=0 if private_dp_ep_logits else None,
            examples=scratch_examples,
            dp_ep=wide_dp_ep,
            engram_needs_gathered=decoder_engram_needs_gathered,
        )
        if private_dp_ep_logits and config.is_dfly2:
            # DFly2 sparse verification expands physical rows via sample_indices into a disjoint
            # target-logits buffer; keep it out of shared scratch_examples so smaller views cannot
            # retain verification_samples rows across session.tune(). Standard DP-EP DSpark and
            # non-speculative graphs use compact_logits, head_chunk_rows, or row_indices=None on
            # local_logits (<= decode_tokens rows), so aliasing logits = local_logits saves
            # 757.5 MiB (No-SA, 1536 rows) / 2,020 MiB (SA-16, 4096 rows) during catalog prep.
            decoder_storage = replace(
                decoder_storage,
                logits=torch.zeros((verification_samples, 129280), dtype=Scratch.logits_dtype, device=device),
            )
        narrow_weights = (
            weights.for_narrow(vocabulary_parallel_sampling=config.narrow_vocabulary_parallel_sampling)
            if config.dp_ep_narrow_enabled else None
        )
        narrow_packed_prefill_catalog = config.narrow_packed_prefill_shapes
        max_narrow_prefill_samples = max(
            (batch for batch, _, _ in narrow_packed_prefill_catalog),
            default=1,
        )
        max_narrow_packed_prefill_tokens = max(
            (packed for _, _, packed in narrow_packed_prefill_catalog),
            default=0,
        )
        narrow_verification_samples = (
            config.narrow_sizing.verification_samples
            if config.dp_ep_narrow_enabled else 0
        )
        max_packed_encoder_prefill_batch = max(
            (batch for batch, _, _ in config.packed_encoder_prefill_shapes),
            default=0,
        )
        max_page_table_rows = max(
            slots,
            config.packed_prefill_max_batch,
            max_packed_encoder_prefill_batch,
            config.narrow_max_batch if config.dp_ep_narrow_enabled else 0,
            max_narrow_prefill_samples if config.dp_ep_narrow_enabled else 0,
        )
        wide_metadata_spec_tokens = (
            _max_speculative_metadata_tokens(
                speculative_shapes=config.speculative_shapes,
                packed_speculative_shapes=config.packed_speculative_shapes,
                split_packed_speculative_shapes=config.wide_split_packed_speculative_shapes,
                draft_tokens=config.draft_tokens,
                draft_block_size=config.draft_block_size,
                is_dfly2=config.is_dfly2,
                speculative_schedule=config.speculative_schedule,
                split_speculative_drafts=config.split_speculative_drafts,
            )
            if (config.dspark and config.packed_verification)
            else verification_samples
        )
        narrow_metadata_spec_tokens = (
            _max_speculative_metadata_tokens(
                speculative_shapes=config.narrow_speculative_shapes,
                packed_speculative_shapes=config.narrow_packed_speculative_shapes,
                split_packed_speculative_shapes=config.narrow_split_packed_speculative_shapes,
                draft_tokens=config.draft_tokens,
                draft_block_size=config.draft_block_size,
                is_dfly2=config.is_dfly2,
                speculative_schedule=config.speculative_schedule,
                split_speculative_drafts=config.split_speculative_drafts,
            )
            if (config.dp_ep_narrow_enabled and config.dspark and config.packed_verification)
            else narrow_verification_samples
        )
        max_metadata_tokens = _max_metadata_token_page_table_rows(
            packed_prefill_max_tokens=config.packed_prefill_max_tokens,
            packed_encoder_prefill_shapes=config.packed_encoder_prefill_shapes,
            decode_tokens=config.decode_tokens,
            verification_samples=wide_metadata_spec_tokens,
            dp_ep_narrow_enabled=config.dp_ep_narrow_enabled,
            narrow_decode_tokens=config.narrow_decode_tokens,
            narrow_verification_samples=narrow_metadata_spec_tokens,
            max_narrow_packed_prefill_tokens=max_narrow_packed_prefill_tokens,
        )
        declaration_tensor(metadata_examples, "metadata.page_table", (max_page_table_rows, blocks), torch.int32, device).fill_(-1)
        declaration_tensor(metadata_examples, "metadata.token_page_table", (max_metadata_tokens, blocks), torch.int32, device).fill_(-1)
        narrow_peer_before = _peer_storage_owned_bytes(core_storage.peer_storage)
        narrow_collectives = _narrow_collective_runtimes(
            config, group, device,
            coordinator=coordinator,
            core_storage=core_storage,
            verification_samples=narrow_verification_samples,
            max_prefill_samples=max_narrow_prefill_samples,
            max_packed_prefill_tokens=max_narrow_packed_prefill_tokens,
        )
        narrow_collective_slab_bytes = max(
            0, _peer_storage_owned_bytes(core_storage.peer_storage) - narrow_peer_before
        )
        narrow_tables = None
        narrow_ep_rank = None
        if config.dp_ep_narrow_enabled:
            from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition

            narrow_heads = EmbeddingHeadPartition.rank_heads(24, shard.rank, shard.world_size)
            narrow_columns = persistent_copy(torch.tensor(
                [head * 256 + column for head in narrow_heads for column in range(256)],
                dtype=torch.int64,
                device=device,
            ))
            record_numeric_tensor(narrow_columns)
            narrow_ep_rank = persistent_copy(
                torch.tensor([shard.rank], dtype=torch.int32, device=device)
            )
            record_numeric_tensor(narrow_ep_rank)
            narrow_tables = replace(
                tables,
                shard=shard,
                columns=narrow_columns,
                readiness_runtime=narrow_collectives.collective,
            )
        # Wide and narrow graphs are declared and tuned serially; `declaration_tensor`
        # slices 1D backing by element count and suffix/auxiliary sub-dicts key on
        # `output_world`, so sharing `examples` avoids duplicate Narrow declaration slabs.
        narrow_examples = examples
        narrow_prefill_storage = narrow_decoder_storage = None
        if config.dp_ep_narrow_enabled:
            narrow_candidate_tokens = _prefill_candidate_tokens(
                config.prefill_chunk_size,
                narrow_packed_prefill_catalog,
                decoder_start=weights.config.decoder_start,
                candidate_source_layer_id=weights.config.text["candidate_source_layer_id"],
            )
            narrow_prefill_engram_needs_gathered = engram_scratch_needs_gathered_for(
                weights=narrow_weights,
                tables=narrow_tables,
                world=shard.world_size,
                max_tokens=int(config.prefill_chunk_size),
                runtime_is_dma=bool(
                    _is_dma_runtime(narrow_collectives.prefill)
                    or _is_dma_runtime(narrow_collectives.collective)
                ),
                row_shard_prefill=False,
                row_shard_surfaces=False,
            )
            narrow_decoder_engram_needs_gathered = engram_scratch_needs_gathered_for(
                weights=narrow_weights,
                tables=narrow_tables,
                world=shard.world_size,
                max_tokens=int(config.narrow_decode_tokens),
                runtime_is_dma=_is_dma_runtime(narrow_collectives.collective),
                row_shard_prefill=False,
                row_shard_surfaces=False,
            )
            narrow_prefill_storage = Scratch.allocate(
                config.prefill_chunk_size, max_narrow_prefill_samples, shard.world_size, device,
                candidate_tokens=narrow_candidate_tokens, examples=scratch_examples,
                engram_needs_gathered=narrow_prefill_engram_needs_gathered,
            )
            narrow_decoder_storage = Scratch.allocate(
                config.narrow_decode_tokens, narrow_verification_samples, shard.world_size, device,
                full_logits_rows=0 if config.narrow_vocabulary_parallel_sampling else None,
                examples=scratch_examples,
                engram_needs_gathered=narrow_decoder_engram_needs_gathered,
            )
        dcp_decode_storage = None
        if dcp_decode_ctx is not None and config.cp_sharded_kv_decode_capacities:
            dcp_max_cap = max(config.cp_sharded_kv_decode_capacities)
            dcp_engram_needs_gathered = (
                engram_scratch_needs_gathered_for(
                    weights=narrow_weights,
                    tables=narrow_tables,
                    world=shard.world_size,
                    max_tokens=int(dcp_max_cap),
                    runtime_is_dma=_is_dma_runtime(narrow_collectives.collective),
                    row_shard_prefill=False,
                    row_shard_surfaces=False,
                )
                if narrow_weights is not None and narrow_tables is not None
                else True
            )
            dcp_decode_storage = Scratch.allocate(
                dcp_max_cap, dcp_max_cap, shard.world_size, device,
                examples=scratch_examples,
                engram_needs_gathered=dcp_engram_needs_gathered,
            )
        vision_state = vision_inputs = vision_prefill = vision_max = vision_storage = feature_pool = None
        if weights.vision is not None and config.image_concurrency > 0:
            vision_inputs = VisionInputs.allocate(device, patches=max(PATCH_CAPACITIES))
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            feature_pool = core_storage.scratch_pool()
            with feature_pool:
                feature_arena = torch.zeros((config.image_concurrency, 4096,
                    weights.vision["image_start"].numel()), dtype=torch.bfloat16, device=device)
            vision_state = VisionState(weights.vision, inputs, vision_prefill, requests, features=4096,
                token_base=129280, sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
                feature_type=1, image_slots=config.image_concurrency, arena=feature_arena)
            vision_storage = {}
        decoder_factory, draft_factory = _forward_factories(config.mla_compute_mode,
            vision=vision_state,
            draft_vocabulary_runtime=draft_vocabulary_collective,
            kv_runtime=kv_collective, examples=examples,
            metadata_examples=metadata_examples,
            row_shard_prefill=config.row_shard_prefill,
            row_shard_attention=config.row_shard_attention,
            prefill_w4a4_mx=config.prefill_w4a4_mx,
            prefill_w4a4_mx_p1_only=config.prefill_w4a4_mx_p1_only,
            dp_ep_verify_w4a4_mx=config.dp_ep_verify_w4a4_mx,
            dp_ep_verify_w4a4_mx_p1_only=config.dp_ep_verify_w4a4_mx_p1_only,
            dp_ep_verify_w4a4_mx_min_tokens=config.dp_ep_verify_w4a4_mx_min_tokens,
            draft_w4a4_mx=config.draft_w4a4_mx,
            dfly2=config.is_dfly2,
            dp_ep=config.dp_ep,
            ep_runtime=ep_collective,
            ep_runtime_alt=ep_collective_tbo,
            prefill_ep_runtime=prefill_ep_collective,
            prefill_ep_runtime_alt=prefill_ep_collective_tbo,
            draft_ep_runtime=draft_ep_collective,
            ep_dispatch_codec=config.ep_dispatch_codec,
            prefill_ep_dispatch_codec=config.prefill_ep_dispatch_codec,
            ep_hetero_recv_tokens=config.ep_hetero_recv_tokens,
            ep_max_local_tokens=config.ep_hetero_peer_max_tokens,
            dp_ep_tbo_reserve_sms=config.dp_ep_tbo_reserve_sms,
            dp_ep_prefill_tbo=config.dp_ep_prefill_tbo,
            dp_ep_verify_tbo_min_tokens=config.dp_ep_verify_tbo_min_tokens,
            dp_ep_verify_tbo=config.dp_ep_verify_tbo)
        buffers = dict(inputs.buffers(), **tables.buffers(), **commands.buffers(), **{
            name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers())
        tiered.register_buffers(buffers)
        lookahead_inputs = (
            LookaheadInputs.allocate(prefill_input_tokens, config.request_capacity, device)
            if tables.prefetch_mailboxes else None
        )
        if lookahead_inputs is not None:
            buffers.update(lookahead_inputs.buffers())
        if vision_state is not None:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())
        context_factory = (
            partial(_CONTEXT, runtime=context_collective, coordinator=coordinator, examples=examples)
            if context_collective is not None else partial(_CONTEXT, examples=examples)
        )
        scored_context_factory = (
            partial(PreparedContext, runtime=context_collective, coordinator=coordinator, examples=examples)
            if context_collective is not None else partial(PreparedContext, examples=examples)
        )
        narrow_decoder_factory = narrow_draft_factory = narrow_context_factory = None
        if config.dp_ep_narrow_enabled:
            narrow_decoder_factory, narrow_draft_factory = _forward_factories(
                config.mla_compute_mode,
                vision=vision_state,
                draft_vocabulary_runtime=narrow_collectives.draft_vocabulary,
                kv_runtime=None,
                examples=narrow_examples,
                metadata_examples=metadata_examples,
                row_shard_prefill=False,
                row_shard_attention=False,
                dfly2=False,
                dp_ep=False,
                ep_local_only=True,
                ep_expert_layout=config.ep_expert_layout,
                ep_rank_tensor=narrow_ep_rank,
                prefill_w4a4_mx=config.prefill_w4a4_mx,
                prefill_w4a4_mx_p1_only=config.prefill_w4a4_mx_p1_only,
            )
            narrow_context_factory = (
                partial(_CONTEXT, runtime=narrow_collectives.context, coordinator=coordinator, examples=narrow_examples)
                if narrow_collectives.context is not None else partial(_CONTEXT, examples=narrow_examples)
            )
        dcp_decoder_factory = None
        if dcp_decode_ctx is not None:
            dcp_decoder_factory, _ = _forward_factories(
                config.mla_compute_mode,
                vision=vision_state,
                draft_vocabulary_runtime=narrow_collectives.draft_vocabulary,
                kv_runtime=None,
                examples=narrow_examples,
                metadata_examples=metadata_examples,
                row_shard_prefill=False,
                row_shard_attention=False,
                dfly2=False,
                dp_ep=False,
                ep_local_only=True,
                ep_expert_layout=config.ep_expert_layout,
                ep_rank_tensor=narrow_ep_rank,
                prefill_w4a4_mx=config.prefill_w4a4_mx,
                prefill_w4a4_mx_p1_only=config.prefill_w4a4_mx_p1_only,
                dcp_decode=dcp_decode_ctx,
            )
        forwards, signatures, metadata, scratch = {}, {}, {}, {}
        speculation = None
        narrow_speculation = None
        dcp_speculation = None
        speculation_rng = speculation_generation = speculation_offset = None
        if config.dspark:
            from hyperflare_recipes.components.dspark import DSparkForwards, SpeculativePreparation
            from hyperflare_recipes.components.speculation import SpeculativeRngState

            # Wide DP-EP DSpark draft layers run PreparedLayer(dp_ep=True): no layer
            # reads scratch.routed/scratch.mlp_partial. Narrow/DCP (ep_local_only),
            # DFly2, and non-DP draft graphs keep the default separate declarations.
            wide_draft_dp_ep = draft_dp_ep_enabled(
                config_dp_ep=config.dp_ep,
                is_dfly2=config.is_dfly2,
                draft_ep_runtime_present=draft_ep_collective is not None,
                world_size=shard.world_size,
            )
            # Allocate the shared speculative stream state here (zero-initialized) and
            # pass it into wide/narrow/DCP catalogs so the prepared snapshot can mark
            # these four int64[slots] buffers as disposable zero ranges.
            speculation_rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
            speculation_generation = torch.zeros(
                requests.capacity, dtype=torch.int64, device=device
            )
            speculation_offset = torch.zeros(
                requests.capacity, dtype=torch.int64, device=device
            )
            alias_draft_logits = bool(
                not config.is_dfly2
                and config.speculative_schedule == "split"
                and config.packed_verification
            )
            speculation = SpeculativePreparation(weights, tables, pool, requests, inputs, decoder_storage,
                draft_tokens=config.draft_tokens,
                alias_draft_logits=alias_draft_logits,
                rng=speculation_rng,
                generation=speculation_generation,
                offset=speculation_offset,
                completion=completion, frame=frame, sequence=sequence,
                session=session, workspace=arena,
                runtime=collective, vocabulary_runtime=vocabulary_collective,
                markov_runtime=None, coordinator=coordinator, result_runtime=result_collective,
                block_proposal_broadcast=True,
                vocabulary_parallel_sampling=use_vp_sampling,
                block_scaled_probabilities=block_scaled_proposal_probabilities_enabled(
                    is_dfly2=config.is_dfly2,
                    vocabulary_parallel_sampling=use_vp_sampling,
                    markov_head_quantization=config.markov_head_quantization,
                    proposal_probabilities_dtype=config.proposal_probabilities_dtype,
                ),
                sampling_runtime=sampling_collective, logprob_runtime=logprob_collective,
                forwards=DSparkForwards(
                    decoder_factory, DraftScratch,
                    _CONTEXT_DFLY2 if config.is_dfly2 else context_factory,
                    draft_factory,
                    None if config.is_dfly2 else partial(PreparedMarkov, examples=scratch_examples, workspace=arena),
                ),
                block_size=config.draft_block_size if config.is_dfly2 else None,
                logit_offset=1 if config.is_dfly2 else 0,
                metadata_examples=metadata_examples,
                policy=_SPECULATION_POLICY,
                draft_scratch_kwargs={
                    "candidate_tokens": 1,
                    **({"full_logits_rows": 0} if (use_vp_sampling or (collective is None and weights.shard.world_size > 1)) else {}),
                    **({"dp_ep": True} if wide_draft_dp_ep else {}),
                })
            if config.dp_ep_narrow_enabled:
                narrow_speculation = SpeculativePreparation(
                    narrow_weights, narrow_tables, pool, requests, inputs, narrow_decoder_storage,
                    draft_tokens=config.draft_tokens,
                    alias_draft_logits=alias_draft_logits,
                    completion=completion, frame=frame, sequence=sequence,
                    session=session, workspace=arena,
                    runtime=narrow_collectives.collective, vocabulary_runtime=narrow_collectives.vocabulary,
                    markov_runtime=None, coordinator=coordinator, result_runtime=narrow_collectives.result,
                    block_proposal_broadcast=True,
                    vocabulary_parallel_sampling=config.narrow_vocabulary_parallel_sampling,
                    block_scaled_probabilities=block_scaled_proposal_probabilities_enabled(
                        is_dfly2=config.is_dfly2,
                        vocabulary_parallel_sampling=config.narrow_vocabulary_parallel_sampling,
                        markov_head_quantization=config.markov_head_quantization,
                        proposal_probabilities_dtype=config.proposal_probabilities_dtype,
                    ),
                    sampling_runtime=narrow_collectives.sampling, logprob_runtime=narrow_collectives.logprob,
                    forwards=DSparkForwards(
                        narrow_decoder_factory, DraftScratch,
                        narrow_context_factory,
                        narrow_draft_factory,
                        partial(PreparedMarkov, examples=scratch_examples, workspace=arena),
                    ),
                    block_size=None,
                    logit_offset=0,
                    rng=speculation.rng,
                    generation=speculation.generation,
                    offset=speculation.offset,
                    metadata_examples=metadata_examples,
                    max_batch=config.narrow_max_batch or None,
                    policy=_SPECULATION_POLICY,
                    draft_scratch_kwargs={
                        "candidate_tokens": 1,
                        **(
                            {"full_logits_rows": 0}
                            if (
                                config.narrow_vocabulary_parallel_sampling
                                or (narrow_collectives.collective is None and narrow_weights.shard.world_size > 1)
                            )
                            else {}
                        ),
                    },
                )
            if dcp_decode_ctx is not None and dcp_decoder_factory is not None:
                dcp_speculation = SpeculativePreparation(
                    narrow_weights, narrow_tables, pool, requests, inputs, narrow_decoder_storage,
                    draft_tokens=config.draft_tokens,
                    alias_draft_logits=alias_draft_logits,
                    completion=completion, frame=frame, sequence=sequence,
                    session=session, workspace=arena,
                    runtime=narrow_collectives.collective, vocabulary_runtime=narrow_collectives.vocabulary,
                    markov_runtime=None, coordinator=coordinator, result_runtime=narrow_collectives.result,
                    block_proposal_broadcast=True,
                    vocabulary_parallel_sampling=config.narrow_vocabulary_parallel_sampling,
                    block_scaled_probabilities=block_scaled_proposal_probabilities_enabled(
                        is_dfly2=config.is_dfly2,
                        vocabulary_parallel_sampling=config.narrow_vocabulary_parallel_sampling,
                        markov_head_quantization=config.markov_head_quantization,
                        proposal_probabilities_dtype=config.proposal_probabilities_dtype,
                    ),
                    sampling_runtime=narrow_collectives.sampling, logprob_runtime=narrow_collectives.logprob,
                    forwards=DSparkForwards(
                        dcp_decoder_factory, DraftScratch,
                        narrow_context_factory,
                        narrow_draft_factory,
                        partial(PreparedMarkov, examples=scratch_examples, workspace=arena),
                    ),
                    block_size=None,
                    logit_offset=0,
                    rng=speculation.rng,
                    generation=speculation.generation,
                    offset=speculation.offset,
                    metadata_examples=metadata_examples,
                    max_batch=max(config.cp_sharded_kv_decode_capacities) or None,
                    policy=_SPECULATION_POLICY,
                    draft_scratch_kwargs={
                        "candidate_tokens": 1,
                        **(
                            {"full_logits_rows": 0}
                            if (
                                config.narrow_vocabulary_parallel_sampling
                                or (narrow_collectives.collective is None and narrow_weights.shard.world_size > 1)
                            )
                            else {}
                        ),
                    },
                    sharded_kv_world=dcp_decode_ctx.world_size,
                    sharded_kv_rank=dcp_decode_ctx.rank_index,
                )

    scoring = PromptScoring.allocate(config, device, buffers, frame=frame,
        group=None if config.dp_ep else group,
        ipc=core_storage.peer_storage, runtime=collective, coordinator=coordinator)
    del manifest
    modes = serving_modes(config.dspark, config.mtp_only)
    if dcp_decode_ctx is not None and (dcp_speculation is not None or False in modes):
        ratio_layers = weights.config.text.get("compress_ratios")
        layer_count = len(weights.layers)
        if not ratio_layers:
            ratio_layers = (1,) * layer_count
        candidate_source = int(weights.config.text["candidate_source_layer_id"])
        max_indexer_rows = max(
            (
                indexer_query_rows_for_layer(layer, candidate_source)
                for layer in range(min(layer_count, len(ratio_layers)))
                if ratio_layers[layer] > 0
            ),
            default=0,
        )
        _preseed_dcp_decode_examples(
            examples,
            dcp_decode_ctx,
            max_indexer_rows=max_indexer_rows,
            device=device,
        )
    if config.packed_prefill_shapes and not has_terminal_op:
        raise ValueError(
            "--packed-prefill requires an Ignition runtime_core_pb2 with TERMINAL_PREFILL support"
        )
    if config.dp_ep_cp_prefill and not has_terminal_op:
        raise ValueError(
            "--dp-ep-cp-prefill requires an Ignition runtime_core_pb2 with TERMINAL_PREFILL support"
        )
    packed_encoder_prefill_catalog = (
        config.packed_encoder_prefill_shapes if has_terminal_prefill else ()
    )
    terminal_capacities = frozenset(
        terminal_prefill_capacities(config.prefill_capacities, has_terminal_op=has_terminal_prefill)
    )
    coexec_capacities = (
        config.parameters.effective_coexec_prefill_capacities(
            terminal_capacities,
            world_size=shard.world_size,
            ep_max_local_tokens=ep_slab_max_local,
        )
        if (config.dp_ep and config.dp_ep_coexec_prefill and has_terminal_prefill)
        else ()
    )
    narrow_terminal_capacities = (
        frozenset(terminal_prefill_capacities(config.narrow_prefill_capacities, has_terminal_op=has_terminal_prefill))
        if config.dp_ep_narrow_enabled else frozenset()
    )
    wide_packed_graph_count = _speculative_packed_graph_count(
        config.packed_speculative_shapes if config.draft_tokens else (),
        config.speculative_schedule,
        split_shapes=config.wide_split_packed_speculative_shapes if config.draft_tokens else (),
    )
    narrow_packed_graph_count = _speculative_packed_graph_count(
        config.narrow_packed_speculative_shapes if config.draft_tokens else (),
        config.speculative_schedule,
        split_shapes=config.narrow_split_packed_speculative_shapes if config.draft_tokens else (),
    )
    narrow_count = (
        len(config.narrow_batch_capacities)
        + len(config.narrow_prefill_capacities)
        + len(narrow_terminal_capacities)
        + len(narrow_packed_prefill_catalog)
        + len(config.narrow_speculative_shapes)
        + narrow_packed_graph_count
        if config.dp_ep_narrow_enabled else 0
    )
    cp_prefill_graph_count = sum(len(caps) for caps in cp_prefill_catalog.values())
    cp_terminal_prefill_graph_count = sum(
        len(caps) for caps in cp_terminal_prefill_catalog.values()
    )
    dcp_packed_graph_count = _speculative_packed_graph_count(
        config.cp_sharded_kv_decode_packed_speculative_shapes if (dcp_speculation is not None and config.draft_tokens) else (),
        config.speculative_schedule,
        split_shapes=(
            config.cp_sharded_kv_decode_split_packed_speculative_shapes
            if (dcp_speculation is not None and config.draft_tokens)
            else ()
        ),
    )
    dcp_count = (
        (len(config.cp_sharded_kv_decode_capacities) if (dcp_decode_ctx is not None and False in modes) else 0)
        + (len(config.cp_sharded_kv_decode_speculative_shapes) if dcp_speculation is not None else 0)
        + dcp_packed_graph_count
    )
    count = (len(modes) * (prefill_graph_count(config.prefill_capacities, scoring)
                           + len(terminal_capacities)
                           + len(coexec_capacities)
                           + cp_prefill_graph_count
                           + cp_terminal_prefill_graph_count
                           + len(config.packed_prefill_shapes)
                           + len(packed_encoder_prefill_catalog)
                           + 4 * len(config.batch_capacities))
             + len(config.speculative_shapes) + wide_packed_graph_count
             + (len(config.batch_capacities) if False in modes else 0)
             + narrow_count
             + dcp_count)
    count += len(PATCH_CAPACITIES) if vision_state is not None else 0
    catalog_bytes = {}
    catalog_previous = torch.cuda.memory_allocated(device)
    split_buffers = _SharedSplitBuffers()
    with phase(progress, "Construct graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None,
                confidence_width=None):
            nonlocal catalog_previous
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            resolved_confidence_width = (
                (draft_tokens if "speculative_prefix_limits" in fields else 0)
                if confidence_width is None
                else confidence_width
            )
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled,
                                              packed_token_capacity=packed_tokens, draft_tokens=draft_tokens,
                confidence_width=resolved_confidence_width)
            allocated = torch.cuda.memory_allocated(device)
            catalog_bytes[kind] = catalog_bytes.get(kind, 0) + allocated - catalog_previous
            catalog_previous = allocated
            stage.update(advance=1)

        batch_shard = TensorParallelShard(0, 1) if config.dp_ep else shard
        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        resume_inputs = (*row_inputs, *(("steering_scales",) if has_steering else ()), "sampling_grammar_mask")
        wide_boundary_suffix_preseed = bool(
            config.row_shard_prefill
            and config.stream_overlap
            and shard.world_size > 1
            and prefill_collective is not None
            and (_is_dma_runtime(prefill_collective) or _is_roce_overlap_runtime(prefill_collective))
            and row_shard_surfaces(prefill_collective)
        )
        max_selector_chunk = max(indexer_query_rows(), HIERARCHICAL_INDEXER_QUERY_ROWS)
        wide_indexer_rows = min(
            max(
                max(config.prefill_capacities, default=0),
                config.packed_prefill_max_tokens,
                config.decode_tokens,
                verification_samples,
            ),
            max_selector_chunk,
        )
        wide_ep_routed_tokens = (
            _max_dp_ep_routed_tokens(
                world_size=shard.world_size,
                ep_slab_max_local=ep_slab_max_local,
                ep_tbo_slab_max_local=ep_tbo_slab_max_local,
                ep_max_local_tokens=config.ep_hetero_peer_max_tokens,
                ep_hetero_recv_tokens=config.ep_hetero_recv_tokens,
                prefill_capacities=config.prefill_capacities,
                packed_prefill_shapes=config.packed_prefill_shapes,
                packed_encoder_prefill_shapes=packed_encoder_prefill_catalog,
                cp_prefill_catalog=cp_prefill_catalog,
                coexec_capacities=coexec_capacities,
                batch_capacities=config.batch_capacities,
                verification_samples=verification_samples,
                speculative_shapes=config.speculative_shapes if speculation is not None else (),
                packed_speculative_shapes=(
                    config.packed_speculative_shapes if (speculation is not None and config.draft_tokens) else ()
                ),
                decoder_start=weights.config.decoder_start,
                dp_ep_prefill_tbo=config.dp_ep_prefill_tbo,
                dp_ep_verify_tbo=config.dp_ep_verify_tbo,
                overlap_enabled=config.stream_overlap,
                dp_ep_verify_tbo_min_tokens=config.dp_ep_verify_tbo_min_tokens,
            )
            if (config.dp_ep and ep_collective is not None)
            else 0
        )
        from hyperflare_recipes.components.engram_row_shard_lookup import (
            can_use_direct_row_shard_lookup,
        )

        engram_layers = tuple(getattr(getattr(tables, "geometry", None), "layer_ids", ()))
        cp_direct_engram_lookup = bool(
            engram_layers
            and cp_prefill_catalog
            and max_cp_prefill_tokens > 0
            and tables.shard.world_size == 1
            and config.dp_ep_cp_prefill
            and all(
                can_use_direct_row_shard_lookup(
                    tables.inputs[layer],
                    tokens=max_cp_prefill_tokens,
                    geometry=tables.geometry,
                    layer=layer,
                    device=device,
                )
                for layer in engram_layers
            )
        )
        # Wide, narrow, and DCP decoder/speculation factories all allocate from the
        # shared `examples` mapping (`narrow_examples = examples` below), and every
        # compact verify graph declares the same `verify.window_layer_staging` role
        # key.  Pre-seed that one shared map's exact catalog maximum across all three
        # schedules before any graph is built.
        verify_layer_fused_shapes = (
            *(config.packed_speculative_shapes if speculation is not None and config.draft_tokens else ()),
            *(config.narrow_packed_speculative_shapes if narrow_speculation is not None and config.draft_tokens else ()),
            *(config.cp_sharded_kv_decode_packed_speculative_shapes
              if dcp_speculation is not None and config.draft_tokens else ()),
        )
        verify_layer_split_shapes = (
            *(config.wide_split_packed_speculative_shapes if speculation is not None and config.draft_tokens else ()),
            *(config.narrow_split_packed_speculative_shapes
              if narrow_speculation is not None and config.draft_tokens else ()),
            *(config.cp_sharded_kv_decode_split_packed_speculative_shapes
              if dcp_speculation is not None and config.draft_tokens else ()),
        )
        _verify_layer_batch, verify_layer_width, verify_layer_bytes = plan_verify_layer_staging(
            verify_layer_fused_shapes,
            verify_layer_split_shapes,
            draft_tokens=config.draft_tokens,
            is_dfly2=config.is_dfly2,
            split_drafts=config.resolved_split_drafts,
            sa_extension_depth=config.sa_extension_depth,
            schedule=config.speculative_schedule,
            packed_grammar_mask=config.packed_grammar_mask,
        ) or (0, 0, 0)
        _preseed_split_mhc_declarations(
            examples,
            device,
            weights=weights,
            config=config,
            modes=modes,
            speculation=speculation,
            narrow_speculation=narrow_speculation,
            dcp_speculation=dcp_speculation,
            narrow_weights=narrow_weights,
            narrow_roce=bool(
                narrow_collectives.collective is not None
                and collectives._roce(narrow_collectives.collective)
            ),
            dcp_decode_ctx=dcp_decode_ctx,
            world_size=shard.world_size,
            native_dense_activations=bool(getattr(session, "native_dense_activations", False)),
        )
        _preseed_decoder_suffix_examples(
            examples,
            prefill_capacities=config.prefill_capacities,
            packed_prefill_shapes=config.packed_prefill_shapes,
            decoder_start=weights.config.decoder_start,
            output_world=1 if config.dp_ep else shard.world_size,
            world_size=shard.world_size,
            device=device,
            draft_config=weights.config.draft if (True in modes and weights.draft is not None) else None,
            speculative_shapes=config.speculative_shapes if speculation is not None else (),
            packed_speculative_shapes=(
                config.packed_speculative_shapes if (speculation is not None and config.draft_tokens) else ()
            ),
            scoring=scoring is not None,
            preseed_boundary_suffix=wide_boundary_suffix_preseed,
            hidden_size=weights.config.text["hidden_size"],
            index_n_heads=weights.config.text.get("index_n_heads", 0),
            max_indexer_rows=wide_indexer_rows,
            cp_prefill_catalog=cp_prefill_catalog,
            cp_terminal_prefill_catalog=cp_terminal_prefill_catalog,
            packed_encoder_prefill_shapes=packed_encoder_prefill_catalog,
            compress_ratios=tuple(weights.config.text.get("compress_ratios", ())),
            has_engram=any(
                getattr(layer, "engram", None) is not None
                for layer in getattr(weights, "layers", ())
            ),
            direct_engram_lookup=cp_direct_engram_lookup,
            max_ep_routed_tokens=wide_ep_routed_tokens,
            row_shard_attention=config.row_shard_attention,
            preseed_window_cache=bool(cp_prefill_catalog or config.packed_prefill_shapes or packed_encoder_prefill_catalog),
            dp_ep=wide_dp_ep,
            verify_layer_width=verify_layer_width,
            verify_layer_bytes=verify_layer_bytes,
        )
        _preseed_verify_window_staging(
            examples,
            config,
            speculation,
            narrow_speculation,
            dcp_speculation,
            wide_layers=len(getattr(weights, "layers", ())),
            narrow_layers=len(getattr(narrow_weights, "layers", ())) if narrow_weights is not None else 0,
            device=device,
        )
        wide_packed_speculation, wide_draft_rows = _speculative_attention_row_catalog(
            config, speculation,
            packed_shapes=config.packed_speculative_shapes,
            split_shapes=config.wide_split_packed_speculative_shapes,
        )
        narrow_packed_speculation, narrow_draft_rows = _speculative_attention_row_catalog(
            config,
            narrow_speculation if config.dp_ep_narrow_enabled else None,
            packed_shapes=config.narrow_packed_speculative_shapes,
            split_shapes=config.narrow_split_packed_speculative_shapes,
        )
        dcp_packed_speculation, dcp_draft_rows = _speculative_attention_row_catalog(
            config,
            dcp_speculation,
            packed_shapes=config.cp_sharded_kv_decode_packed_speculative_shapes,
            split_shapes=config.cp_sharded_kv_decode_split_packed_speculative_shapes,
        )
        decoder_start = weights.config.decoder_start
        row_shard_prefill = bool(
            config.row_shard_prefill
            and not config.dp_ep
            and not getattr(config, "ep_local_only", False)
        )
        row_shard_attention = bool(row_shard_prefill and config.row_shard_attention)
        row_shard_runtime = prefill_collective
        row_shard_surfaces_ok = bool(
            row_shard_prefill
            and shard.world_size > 1
            and row_shard_runtime is not None
            and row_shard_surfaces(row_shard_runtime)
        )
        row_shard_dma = bool(
            row_shard_surfaces_ok
            and config.stream_overlap
            and (_is_dma_runtime(row_shard_runtime) or _is_roce_overlap_runtime(row_shard_runtime))
        )
        row_shard_roce = bool(
            row_shard_surfaces_ok
            and not _is_dma_runtime(row_shard_runtime)
        )
        prefill_pipeline = bool(
            not config.dp_ep
            and config.stream_overlap
            and prefill_collective is not None
            and not config.tiered_moe_offload.enabled
            and (
                _is_dma_runtime(prefill_collective)
                or (row_shard_prefill and _is_roce_overlap_runtime(prefill_collective))
            )
        )
        pipeline_layers = (
            weights.layers[:decoder_start]
            if decoder_start is not None else weights.layers
        )
        mla_declaration_specs = plan_mla_declaration_preseed(
            prefill_capacities=config.prefill_capacities,
            packed_prefill_shapes=config.packed_prefill_shapes,
            packed_encoder_prefill_shapes=packed_encoder_prefill_catalog,
            cp_prefill_catalog=cp_prefill_catalog,
            cp_terminal_prefill_catalog=cp_terminal_prefill_catalog,
            coexec_capacities=coexec_capacities,
            decode_tokens=config.decode_tokens,
            speculative_shapes=config.speculative_shapes if speculation is not None else (),
            packed_speculative_shapes=wide_packed_speculation,
            narrow_prefill_capacities=(
                config.narrow_prefill_capacities if config.dp_ep_narrow_enabled else ()
            ),
            narrow_packed_prefill_shapes=(
                narrow_packed_prefill_catalog if config.dp_ep_narrow_enabled else ()
            ),
            narrow_decode_tokens=config.narrow_decode_tokens if config.dp_ep_narrow_enabled else 0,
            narrow_speculative_shapes=(
                config.narrow_speculative_shapes
                if (config.dp_ep_narrow_enabled and narrow_speculation is not None)
                else ()
            ),
            narrow_packed_speculative_shapes=narrow_packed_speculation,
            dcp_decode_capacities=(
                config.cp_sharded_kv_decode_capacities
                if (dcp_decode_ctx is not None or dcp_speculation is not None)
                else ()
            ),
            dcp_packed_speculative_shapes=dcp_packed_speculation,
            speculative_draft_rows=wide_draft_rows,
            narrow_speculative_draft_rows=narrow_draft_rows,
            dcp_speculative_draft_rows=dcp_draft_rows,
            row_shard_prefill=row_shard_prefill,
            row_shard_attention=row_shard_attention,
            row_shard_dma=row_shard_dma,
            row_shard_roce=row_shard_roce,
            world_size=shard.world_size,
            roce_overlap_min_tokens=_min_roce_overlap_tokens(device),
            decoder_start=decoder_start,
            prefill_pipeline=prefill_pipeline,
            pipeline_full_rows=_attention_has_mla_wo_layers(pipeline_layers),
            write_scale_rows=_mla_norm_writes_scale_rows(),
            scoring=scoring is not None,
        )
        _preseed_mla_declarations(
            examples,
            device,
            weights=weights,
            config=config,
            specs=mla_declaration_specs,
            native_dense_activations=bool(getattr(session, "native_dense_activations", False)),
        )
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for kind, mode, capacities in prefill_modes(
                    config.prefill_capacities, () if enabled else config.batch_capacities, scoring):
                for capacity in capacities:
                    variants = (
                        (("prefill", True, False), ("terminal_prefill", False, True))
                        if kind == "prefill" and capacity in terminal_capacities
                        else ((kind, False, True),)
                    )
                    for graph_kind, encoder_only, sample in variants:
                        rows = 1 if mode == "prefill" else capacity
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        metadata[name] = Metadata.allocate(
                            capacity, rows, blocks, device, steering=has_steering,
                            examples=metadata_examples,
                        )
                        storage = prefill_storage if mode == "prefill" else decoder_storage
                        if graph_kind == "scored_prefill":
                            storage = scored_storage
                        scratch[name] = storage.rows(capacity, rows)
                        from b12x.comm import pcie
                        use_prefill_collective = (
                            prefill_collective is not None
                            and mode == "prefill"
                            and capacity >= 512
                            and (
                                not isinstance(prefill_collective, pcie.DmaAllReduce)
                                or _prefill_uses_dma(capacity, shard.world_size, stream_overlap=config.stream_overlap)
                            )
                        )
                        decoder = decoder_factory(mode_weights, tables, scratch[name], metadata[name], pool,
                            mode=mode,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            runtime=prefill_collective if use_prefill_collective else collective,
                            suffix_runtime=collective if use_prefill_collective else None,
                            vocabulary_runtime=vocabulary_collective,
                            coordinator=coordinator, session=session, name=name, workspace=arena,
                            encoder_only=encoder_only,
                            lookahead_inputs=lookahead_inputs if graph_kind == "prefill" else None)
                        batch = PreparedBatch(inputs, requests, metadata[name], mode=mode, shard=batch_shard, pool=pool,
                            input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                            validate_prefill=vision_state.validate_prefill if vision_state is not None and mode == "prefill" else None,
                            fuse_decode_prologue=(mode == "decode"),
                            )
                        ctx_factory = (
                            (PreparedDFly2Context if graph_kind == "scored_prefill" else _CONTEXT_DFLY2)
                            if config.is_dfly2 else
                            (scored_context_factory if graph_kind == "scored_prefill" else context_factory)
                        )
                        forward = PreparedGeneration(decoder, batch, completion, frame, sequence, runtime=collective,
                            coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                            context_factory=ctx_factory,
                            sample=sample)
                        fields = (*forward_inputs, "vision_token_indices", "vision_feature_slot") if mode == "prefill" and vision_state is not None else forward_inputs
                        if graph_kind == "prefill" and lookahead_inputs is not None:
                            fields = (*fields, "lookahead_token_ids", "lookahead_query_lengths")
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields, enabled=enabled)
            for capacity in coexec_capacities:
                name = f"coexec_prefill{capacity}{suffix}"
                metadata[name] = Metadata.allocate(
                    capacity, 1, blocks, device, steering=has_steering,
                    examples=metadata_examples,
                )
                scratch[name] = prefill_storage.rows(capacity, 1)
                decoder = decoder_factory(
                    mode_weights, tables, scratch[name], metadata[name], pool,
                    mode="prefill",
                    scoring=None,
                    runtime=collective,
                    suffix_runtime=None,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator, session=session, name=name, workspace=arena,
                    encoder_only=True,
                    coexec_ep_tail=True,
                    lookahead_inputs=lookahead_inputs,
                )
                batch = PreparedBatch(
                    inputs, requests, metadata[name], mode="prefill", shard=batch_shard, pool=pool,
                    input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                    validate_prefill=vision_state.validate_prefill if vision_state is not None else None,
                )
                ctx_factory = _CONTEXT_DFLY2 if config.is_dfly2 else context_factory
                forward = PreparedGeneration(
                    decoder, batch, completion, frame, sequence, runtime=collective,
                    coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                    context_factory=ctx_factory,
                    sample=False,
                )
                fields = (*forward_inputs, "vision_token_indices", "vision_feature_slot") if vision_state is not None else forward_inputs
                if lookahead_inputs is not None:
                    fields = (*fields, "lookahead_token_ids", "lookahead_query_lengths")
                add(name, forward, "prefill", 1, capacity, fields, enabled=enabled)
            for cp_group_size, cp_capacities in sorted(cp_prefill_catalog.items()):
                cp_kv_runtime, cp_rank, _ = cp_kv_runtimes[cp_group_size]
                for capacity in cp_capacities:
                    name = f"cp{cp_group_size}_prefill{capacity}{suffix}"
                    metadata[name] = Metadata.allocate(
                        capacity, 1, blocks, device, steering=has_steering,
                        examples=metadata_examples,
                    )
                    local_tokens = capacity // cp_group_size
                    scratch[name] = prefill_storage.rows(local_tokens, 1)
                    decoder = decoder_factory(
                        mode_weights, tables, scratch[name], metadata[name], pool,
                        mode="prefill",
                        scoring=None,
                        runtime=collective,
                        suffix_runtime=None,
                        vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator, session=session, name=name, workspace=arena,
                        encoder_only=True,
                        vision=None,
                        kv_runtime=cp_kv_runtime,
                        cp_world_size=cp_group_size,
                        cp_rank=cp_rank,
                        cp_zigzag=True,
                        lookahead_inputs=lookahead_inputs,
                    )
                    batch = PreparedBatch(
                        inputs, requests, metadata[name], mode="prefill", shard=batch_shard, pool=pool,
                        input_vocabulary=None,
                        validate_prefill=None,
                    )
                    ctx_factory = _CONTEXT_DFLY2 if config.is_dfly2 else context_factory
                    forward = PreparedGeneration(
                        decoder, batch, completion, frame, sequence, runtime=collective,
                        coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                        context_factory=ctx_factory,
                        sample=False,
                    )
                    fields = forward_inputs
                    if lookahead_inputs is not None:
                        fields = (*fields, "lookahead_token_ids", "lookahead_query_lengths")
                    add(name, forward, "prefill", 1, capacity, fields, enabled=enabled)
            for cp_group_size, cp_terminal_capacities in sorted(
                    cp_terminal_prefill_catalog.items()):
                cp_kv_runtime, cp_rank, _ = cp_kv_runtimes[cp_group_size]
                for capacity in cp_terminal_capacities:
                    name = f"cp{cp_group_size}_terminal_prefill{capacity}{suffix}"
                    metadata[name] = Metadata.allocate(
                        capacity, 1, blocks, device, steering=has_steering,
                        examples=metadata_examples,
                    )
                    scratch[name] = prefill_storage.rows(capacity // cp_group_size, 1)
                    decoder = decoder_factory(
                        mode_weights, tables, scratch[name], metadata[name], pool,
                        mode="prefill",
                        scoring=None,
                        runtime=collective,
                        suffix_runtime=collective,
                        vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator, session=session, name=name, workspace=arena,
                        encoder_only=False,
                        vision=None,
                        kv_runtime=cp_kv_runtime,
                        cp_world_size=cp_group_size,
                        cp_rank=cp_rank,
                        cp_zigzag=True,
                        cp_terminal=True,
                        lookahead_inputs=None,
                    )
                    batch = PreparedBatch(
                        inputs, requests, metadata[name], mode="prefill", shard=batch_shard, pool=pool,
                        input_vocabulary=None,
                        validate_prefill=None,
                    )
                    ctx_factory = _CONTEXT_DFLY2 if config.is_dfly2 else context_factory
                    forward = PreparedGeneration(
                        decoder, batch, completion, frame, sequence, runtime=collective,
                        coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                        context_factory=ctx_factory,
                        sample=True,
                    )
                    add(name, forward, "terminal_prefill", 1, capacity, forward_inputs, enabled=enabled)
            for batch_rows, req_tokens, packed_tokens in config.packed_prefill_shapes:
                name = packed_prefill_graph_name(batch_rows, req_tokens, packed_tokens, suffix=suffix)
                metadata[name] = Metadata.allocate(
                    packed_tokens, batch_rows, blocks, device, max_query_tokens=req_tokens,
                    steering=has_steering, examples=metadata_examples,
                )
                scratch[name] = prefill_storage.rows(packed_tokens, batch_rows)
                from b12x.comm import pcie
                use_packed_prefill_collective = (
                    prefill_collective is not None
                    and packed_tokens >= 512
                    and (
                        not isinstance(prefill_collective, pcie.DmaAllReduce)
                        or _prefill_uses_dma(packed_tokens, shard.world_size, stream_overlap=config.stream_overlap)
                    )
                )
                use_packed_suffix_collective = _packed_suffix_uses_collective(
                    use_packed_prefill_collective=use_packed_prefill_collective,
                    decoder_start=weights.config.decoder_start,
                    batch_rows=batch_rows,
                    req_tokens=req_tokens,
                    packed_tokens=packed_tokens,
                    prefill_collective=prefill_collective,
                    world_size=shard.world_size,
                    stream_overlap=config.stream_overlap,
                )
                decoder = decoder_factory(
                    mode_weights, tables, scratch[name], metadata[name], pool,
                    mode="prefill",
                    scoring=None,
                    runtime=prefill_collective if use_packed_prefill_collective else collective,
                    suffix_runtime=collective if use_packed_suffix_collective else None,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator, session=session, name=name, workspace=arena,
                    encoder_only=False,
                    lookahead_inputs=None,
                )
                batch = PreparedBatch(
                    inputs, requests, metadata[name], mode="prefill", shard=batch_shard, pool=pool,
                    input_vocabulary=None,
                    validate_prefill=None,
                )
                ctx_factory = _CONTEXT_DFLY2 if config.is_dfly2 else context_factory
                forward = PreparedGeneration(
                    decoder, batch, completion, frame, sequence, runtime=collective,
                    coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                    context_factory=ctx_factory,
                    sample=True,
                )
                add(
                    name, forward, "terminal_prefill", batch_rows, req_tokens,
                    forward_inputs, enabled=enabled, packed_tokens=packed_tokens,
                )
            for batch_rows, req_tokens, packed_tokens in packed_encoder_prefill_catalog:
                name = packed_encoder_prefill_graph_name(batch_rows, req_tokens, packed_tokens, suffix=suffix)
                metadata[name] = Metadata.allocate(
                    packed_tokens, batch_rows, blocks, device, max_query_tokens=req_tokens,
                    steering=has_steering, examples=metadata_examples,
                )
                scratch[name] = prefill_storage.rows(packed_tokens, batch_rows)
                from b12x.comm import pcie
                use_packed_prefill_collective = (
                    prefill_collective is not None
                    and packed_tokens >= 512
                    and (
                        not isinstance(prefill_collective, pcie.DmaAllReduce)
                        or _prefill_uses_dma(packed_tokens, shard.world_size, stream_overlap=config.stream_overlap)
                    )
                )
                decoder = decoder_factory(
                    mode_weights, tables, scratch[name], metadata[name], pool,
                    mode="prefill",
                    scoring=None,
                    runtime=prefill_collective if use_packed_prefill_collective else collective,
                    suffix_runtime=None,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator, session=session, name=name, workspace=arena,
                    encoder_only=True,
                    lookahead_inputs=None,
                )
                batch = PreparedBatch(
                    inputs, requests, metadata[name], mode="prefill", shard=batch_shard, pool=pool,
                    input_vocabulary=None,
                    validate_prefill=None,
                )
                ctx_factory = _CONTEXT_DFLY2 if config.is_dfly2 else context_factory
                forward = PreparedGeneration(
                    decoder, batch, completion, frame, sequence, runtime=collective,
                    coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                    context_factory=ctx_factory,
                    sample=False,
                )
                add(
                    name, forward, "prefill", batch_rows, req_tokens,
                    forward_inputs, enabled=enabled, packed_tokens=packed_tokens,
                )
        if config.dp_ep_narrow_enabled:
            _prepare_narrow_resume_catalog(
                config, narrow_weights, requests, pool, inputs, completion, frame, sequence,
                runtime=narrow_collectives.collective, vocabulary_runtime=narrow_collectives.vocabulary,
                coordinator=coordinator, session=session, workspace=arena, add=add,
                resume_inputs=resume_inputs,
                examples=scratch_examples,
            )
            narrow_indexer_rows = min(
                max(
                    max(config.narrow_prefill_capacities, default=0),
                    max_narrow_packed_prefill_tokens,
                    config.narrow_decode_tokens,
                    narrow_verification_samples,
                ),
                max_selector_chunk,
            )
            _preseed_decoder_suffix_examples(
                narrow_examples,
                prefill_capacities=config.narrow_prefill_capacities,
                packed_prefill_shapes=narrow_packed_prefill_catalog,
                decoder_start=narrow_weights.config.decoder_start,
                output_world=shard.world_size,
                world_size=shard.world_size,
                device=device,
                draft_config=narrow_weights.config.draft if narrow_weights.draft is not None else None,
                speculative_shapes=config.narrow_speculative_shapes if narrow_speculation is not None else (),
                packed_speculative_shapes=(
                    tuple(sorted(
                        set(config.narrow_packed_speculative_shapes)
                        | set(config.narrow_split_packed_speculative_shapes)
                    ))
                    if (narrow_speculation is not None and config.draft_tokens)
                    else ()
                ),
                scoring=False,
                preseed_boundary_suffix=False,
                hidden_size=narrow_weights.config.text["hidden_size"],
                index_n_heads=narrow_weights.config.text.get("index_n_heads", 0),
                max_indexer_rows=narrow_indexer_rows,
                compress_ratios=tuple(narrow_weights.config.text.get("compress_ratios", ())),
                row_shard_attention=False,
                preseed_window_cache=bool(narrow_packed_prefill_catalog),
                dp_ep=False,
                # `narrow_examples is examples`; the shared
                # `verify.window_layer_staging` slab was already seeded once by
                # the wide call above, before any wide or narrow graph was built.
            )
            for capacity in reversed(config.narrow_prefill_capacities):
                variants = (
                    (("prefill", True, False), ("terminal_prefill", False, True))
                    if capacity in narrow_terminal_capacities
                    else (("prefill", False, True),)
                )
                for graph_kind, encoder_only, sample in variants:
                    name = f"narrow-{graph_kind}{capacity}"
                    metadata[name] = Metadata.allocate(
                        capacity, 1, blocks, device, steering=has_steering,
                        examples=metadata_examples,
                    )
                    scratch[name] = narrow_prefill_storage.rows(capacity, 1)
                    use_narrow_prefill_collective = (
                        narrow_collectives.prefill is not None and capacity >= 512
                    )
                    decoder = narrow_decoder_factory(
                        narrow_weights, narrow_tables, scratch[name], metadata[name], pool,
                        mode="prefill",
                        scoring=None,
                        narrow_dma_mxfp8=config.dp_ep_narrow_dma_mxfp8,
                        runtime=narrow_collectives.prefill if use_narrow_prefill_collective else narrow_collectives.collective,
                        suffix_runtime=narrow_collectives.collective if use_narrow_prefill_collective else None,
                        vocabulary_runtime=narrow_collectives.vocabulary,
                        coordinator=coordinator, session=session, name=name, workspace=arena,
                        encoder_only=encoder_only,
                        lookahead_inputs=lookahead_inputs if graph_kind == "prefill" else None,
                    )
                    batch = PreparedBatch(
                        inputs, requests, metadata[name], mode="prefill", shard=shard, pool=pool,
                        input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                        validate_prefill=vision_state.validate_prefill if vision_state is not None else None,
                    )
                    forward = PreparedGeneration(
                        decoder, batch, completion, frame, sequence, runtime=narrow_collectives.collective,
                        coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                        context_factory=narrow_context_factory,
                        sample=sample,
                    )
                    fields = (
                        (*forward_inputs, "vision_token_indices", "vision_feature_slot")
                        if vision_state is not None
                        else forward_inputs
                    )
                    if graph_kind == "prefill" and lookahead_inputs is not None:
                        fields = (*fields, "lookahead_token_ids", "lookahead_query_lengths")
                    add(name, forward, graph_kind, 1, capacity, fields, enabled=True)
            for batch_rows, req_tokens, packed_tokens in narrow_packed_prefill_catalog:
                name = f"narrow-{packed_prefill_graph_name(batch_rows, req_tokens, packed_tokens)}"
                metadata[name] = Metadata.allocate(
                    packed_tokens, batch_rows, blocks, device, max_query_tokens=req_tokens,
                    steering=has_steering, examples=metadata_examples,
                )
                scratch[name] = narrow_prefill_storage.rows(packed_tokens, batch_rows)
                use_narrow_packed_prefill_collective = (
                    narrow_collectives.prefill is not None and packed_tokens >= 512
                )
                use_narrow_packed_suffix_collective = _packed_suffix_uses_collective(
                    use_packed_prefill_collective=use_narrow_packed_prefill_collective,
                    decoder_start=narrow_weights.config.decoder_start,
                    batch_rows=batch_rows,
                    req_tokens=req_tokens,
                    packed_tokens=packed_tokens,
                    prefill_collective=narrow_collectives.prefill,
                    world_size=shard.world_size,
                    stream_overlap=config.stream_overlap,
                )
                decoder = narrow_decoder_factory(
                    narrow_weights, narrow_tables, scratch[name], metadata[name], pool,
                    mode="prefill",
                    scoring=None,
                    narrow_dma_mxfp8=config.dp_ep_narrow_dma_mxfp8,
                    runtime=(
                        narrow_collectives.prefill
                        if use_narrow_packed_prefill_collective
                        else narrow_collectives.collective
                    ),
                    suffix_runtime=(
                        narrow_collectives.collective
                        if use_narrow_packed_suffix_collective
                        else None
                    ),
                    vocabulary_runtime=narrow_collectives.vocabulary,
                    coordinator=coordinator, session=session, name=name, workspace=arena,
                    encoder_only=False,
                    lookahead_inputs=None,
                )
                batch = PreparedBatch(
                    inputs, requests, metadata[name], mode="prefill", shard=shard, pool=pool,
                    input_vocabulary=None,
                    validate_prefill=None,
                )
                forward = PreparedGeneration(
                    decoder, batch, completion, frame, sequence, runtime=narrow_collectives.collective,
                    coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                    context_factory=narrow_context_factory,
                    sample=True,
                )
                add(
                    name, forward, "terminal_prefill", batch_rows, req_tokens,
                    forward_inputs, enabled=True, packed_tokens=packed_tokens,
                )
        if dcp_decode_ctx is not None and dcp_decoder_factory is not None and False in modes:
            cp_decode_prefix = f"cp{dcp_decode_ctx.world_size}_"
            dcp_non_mtp_weights = replace(narrow_weights, draft=None)
            for capacity in reversed(config.cp_sharded_kv_decode_capacities):
                name = f"{cp_decode_prefix}decode{capacity}"
                metadata[name] = Metadata.allocate(
                    capacity, capacity, blocks, device, steering=has_steering,
                    examples=metadata_examples,
                )
                scratch[name] = dcp_decode_storage.rows(capacity, capacity)
                decoder = dcp_decoder_factory(
                    dcp_non_mtp_weights, narrow_tables, scratch[name], metadata[name], pool,
                    mode="decode",
                    scoring=None,
                    runtime=narrow_collectives.collective,
                    suffix_runtime=None,
                    vocabulary_runtime=narrow_collectives.vocabulary,
                    coordinator=coordinator, session=session, name=name, workspace=arena,
                    encoder_only=False,
                    lookahead_inputs=None,
                )
                batch = PreparedBatch(
                    inputs, requests, metadata[name], mode="decode", shard=shard, pool=pool,
                    fuse_decode_prologue=True,
                    sharded_world=dcp_decode_ctx.world_size,
                    shard_rank=dcp_decode_ctx.rank_index,
                )
                forward = PreparedGeneration(
                    decoder, batch, completion, frame, sequence, runtime=narrow_collectives.collective,
                    coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                    context_factory=narrow_context_factory,
                    sample=True,
                )
                add(name, forward, "decode", capacity, 1, forward_inputs, enabled=False)
        split_pool = (
            core_storage.scratch_pool()
            if (speculation is not None and config.draft_tokens and config.speculative_schedule != "fused")
            else None
        )
        confidence = _prepare_speculation_catalogs(
            config, speculation, narrow_speculation,
            add=add, buffers=buffers, requests=requests,
            forward_inputs=forward_inputs,
            host_allocate=core_storage.host_allocate, device=device,
            shared_buffers=split_buffers,
            split_pool=split_pool,
            dcp_speculation=dcp_speculation,
            dcp_name_prefix=f"cp{dcp_decode_ctx.world_size}_" if dcp_decode_ctx is not None else "",
        )
        if vision_state is not None:
            vision_max = VisionScratch.allocate(max(PATCH_CAPACITIES), device, hidden=5120)
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                vision_storage[capacity] = vision_max.rows(capacity)
                encoder = PreparedVision(weights.vision, vision_storage[capacity], vision_inputs,
                    session=session, workspace=arena, name=name)
                add(name, PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                    "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                forward = PreparedResume(mode_weights, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, runtime=collective, vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator, session=session, name=name, logits_dtype=torch.float32,
                    workspace=arena, gather=not config.dp_ep, examples=scratch_examples)
                add(name, forward, "resume", capacity, 1, resume_inputs, enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=collective, coordinator=coordinator, session=session, name=name,
                        capacity=capacity, admission_buffers=admission, draft_state=enabled)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)
    # A growing overlay replaces its dictionary entry. Earlier catalog rows can
    # still refer to the previous slab, so include the original scratch objects.
    declarations = declaration_storages(
        scratch_examples, metadata_examples, examples, narrow_examples, scratch, metadata,
        prefill_storage, decoder_storage, scored_storage, narrow_prefill_storage,
        narrow_decoder_storage, dcp_decode_storage, vision_storage,
        *(s.draft_scratch for s in (speculation, narrow_speculation, dcp_speculation) if s is not None),
    )
    if speculation is not None:
        speculation.release_examples()
    if narrow_speculation is not None:
        narrow_speculation.release_examples()
    if dcp_speculation is not None:
        dcp_speculation.release_examples()
    metadata.clear()
    scratch.clear()
    examples.clear()
    scratch_examples.clear()
    metadata_examples.clear()
    narrow_examples.clear()
    vision_max = vision_storage = None
    prefill_storage = decoder_storage = scored_storage = storage = decoder = batch = None
    narrow_prefill_storage = narrow_decoder_storage = dcp_decode_storage = None
    release_unused()
    torch.cuda.empty_cache()
    if progress is not None:
        progress(f"before tuning: {torch.cuda.memory_allocated(device) >> 20} MiB allocated, "
                 f"{torch.cuda.memory_reserved(device) >> 20} MiB reserved, "
                 f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB free")
        progress(f"Graph operand allocation by operation: {catalog_bytes}")
    def materialize():
        _restore_dynamic_regions(unbacked_dynamic)
        if feature_pool is not None:
            feature_pool.materialize()
        if split_pool is not None:
            split_pool.materialize()
        pool.clear_for_preparation()

    if feature_pool is not None:
        feature_pool.release_backing()
    try:
        if split_pool is not None:
            split_pool.release_backing()
            if progress is not None:
                progress(f"after releasing split proposal backing: {torch.cuda.mem_get_info(device)[0] >> 20} MiB free")
        # None of DeepSeek V4.1's `session.tune()` prepare/benchmark fixtures read or write
        # `ContinuationPool` (`STATE_ROWS`/`KV_PAGES`) — every attention/indexer/cache-writer
        # fixture allocates private synthetic buffers — and `capture_forwards` invokes
        # `materialize()` after worker compilation and before GPU warmup/capture. Unmapping
        # `STATE_ROWS` + `KV_PAGES` here preserves virtual addresses while reclaiming ~1.56 GiB
        # (1,558.7 MiB logical: 1,489.15 MiB STATE_ROWS + 69.53 MiB KV_PAGES) of physical VRAM
        # at C1024 for P4/P5 tuning (e.g. `--ep-shadow-experts 4`) and CompilePool, while
        # excluding `tiered_moe`'s `EXPERT_POOL` dynamic region.
        if torch.device(device).type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        _release_dynamic_regions(
            core_storage,
            unbacked_dynamic,
            groups=_TUNING_RELEASE_DYNAMIC_GROUPS,
        )
        if unbacked_dynamic and progress is not None:
            progress(f"after releasing dynamic KV/state backing: {torch.cuda.mem_get_info(device)[0] >> 20} MiB free")
        with phase(progress, "Prepare and tune kernels") as stage, transient_tuning_context(
            core_storage, device=device
        ):
            tuning = session.tune(show_progress=progress is not None and rank == 0,
                                  console=stage.console)
        stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
        arena.release_preparation()
        release_unused()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        check_plan_owners(declarations, (
            (plan.handle, plan.prepared.owners) for plan in session._plans if plan.prepared is not None
        ))
        capture_collective = collective if collective is not None else narrow_collectives.collective
        graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device, stream=stream,
            pool=graph_pool, collective=capture_collective, coordinator=coordinator, compile_decoder=config.compile_decoder,
            progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
            materialize=materialize, warmup_storage=core_storage,
            compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "vision"))
        repack_tuning_graphs = None
        repack_tuned_bindings = None
        repack_scratch = None
        repack_needed = None
        repack_resources = ()
        repack_zero_tensors = ()
        if getattr(tiered, "uses_canonical_w4a8_atoms", False) and not config.tiered_moe_offload.enabled:
            repack_tuning_graphs, repack_tuned_bindings, repack_buffers, repack_scratch = _capture_w4a8_resident_repack(
                weights.layers,
                hidden_size=5120,
                intermediate_size=2304 // shard.world_size,
                device=device,
                stream=stream,
                graph_pool=graph_pool,
                core_storage=core_storage,
                serving_graph_names=tuple(graphs.keys()),
                kernel_cache=config.kernel_cache,
            )
            repack_needed = repack_buffers["w4a8_repack_needed"]
            buffers.update(repack_buffers)
            repack_resources = (*repack_buffers.values(), repack_scratch)
            # w4a8_repack_needed is initialized to 1 for exported cores by the
            # shared/w4a8-repack-flag StridedInitializerSpec, so it must stay stored.
            # Only the zero-initialized runtime ready/status outputs are export-zero
            # ranges (8 B/rank on this path).
            repack_zero_tensors = (
                repack_buffers["w4a8_repack_ready"],
                repack_buffers["w4a8_repack_status"],
            )
        tiered_export = tiered.export_kwargs(
            stream=stream, graph_pool=graph_pool, core_storage=core_storage,
            serving_graph_names=tuple(graphs.keys()),
            tuning_graphs=repack_tuning_graphs,
            tuned_bindings=repack_tuned_bindings,
            repack_flag=repack_needed,
        )
    except Exception:
        tiered.close()
        raise
    finally:
        _restore_dynamic_regions(unbacked_dynamic)
        if split_pool is not None:
            split_pool.materialize()
        if feature_pool is not None:
            feature_pool.materialize()
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    check_declaration_release(declarations)
    del declarations
    if group is not None:
        torch.distributed.barrier(group=group)
    ep_runtimes, close_ep_runtimes, ep_slab_bytes, ep_zero_ranges = _finalize_ep_runtimes(
        ep_collective,
        ep_collective_tbo,
        prefill_ep_collective,
        prefill_ep_collective_tbo,
        draft_ep_collective,
        device=device,
        group=group,
    )
    free, total = torch.cuda.mem_get_info(device)
    assets = {"tokenizer": verified_file_asset(metadata_path / "tokenizer.json")}
    buffers["request_pending_token"] = requests.pending_token
    server_config = {"identity": identity, "model_id": snapshot.name,
        "max_sequence_tokens": config.context, "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages, "state_rows": state_rows, "snapshots": snapshots, "page_tokens": PAGE_TOKENS,
        "frontend": prepare_frontend(metadata_path, eos_token_ids=[1], prompt_encoder=PromptEncoder.DEEPSEEK_V41,
            image_spec=DEEPSEEK41_IMAGE_SPEC if vision_state is not None else None),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(), "assets": assets,
        "model_contract": prepare_contract(signatures, buffers, pool,
            image_slots=config.image_concurrency if vision_state is not None else 0,
            page_tokens=PAGE_TOKENS, draft_lag=0 if config.dspark else None,
            embedding_tables=range(len(tables.sources)),
            steering=has_steering)}
    memory = {"rank": rank, "world_size": shard.world_size, "device": config.devices[rank],
        "catalog_operand_bytes": catalog_bytes,
        "weights_bytes": weights.allocated_bytes, "mapped_host_bytes": 0,
        "expert_scale_compression": config.expert_scale_compression,
        "mla_compute_mode": config.mla_compute_mode,
        "row_shard_prefill": config.row_shard_prefill,
        "row_shard_attention": config.row_shard_attention,
        "dp_ep": config.dp_ep,
        "ep_dispatch_codec": config.ep_dispatch_codec if config.dp_ep else None,
        "ep_combine_codec": config.ep_combine_codec if config.dp_ep else None,
        "prefill_ep_dispatch_codec": config.prefill_ep_dispatch_codec if config.dp_ep else None,
        "prefill_ep_combine_codec": config.prefill_ep_combine_codec if config.dp_ep else None,
        "ep_expert_layout": config.ep_expert_layout if config.dp_ep else None,
        "ep_max_local_tokens": ep_max_local if config.dp_ep else 0,
        "ep_slab_max_local_tokens": ep_slab_max_local if config.dp_ep else 0,
        "ep_tbo_slab_max_local_tokens": ep_tbo_slab_max_local if config.dp_ep else 0,
        "ep_hetero_recv_tokens": config.ep_hetero_recv_tokens if config.dp_ep else 0,
        "dp_ep_narrow_max_fleet_concurrency": config.dp_ep_narrow_max_fleet_concurrency if config.dp_ep else 0,
        "dp_ep_prefill_tbo": bool(config.dp_ep and config.dp_ep_prefill_tbo),
        "dp_ep_verify_tbo": bool(config.dp_ep and config.dp_ep_verify_tbo),
        "dp_ep_coexec_prefill": bool(config.dp_ep and config.dp_ep_coexec_prefill),
        "dp_ep_coexec_prefill_capacities": tuple(coexec_capacities),
        "dp_ep_cp_prefill": bool(config.dp_ep and config.dp_ep_cp_prefill),
        "dp_ep_cp_group_sizes": tuple(sorted(cp_prefill_catalog)),
        "dp_ep_cp_prefill_capacities": {
            str(group_size): tuple(caps) for group_size, caps in sorted(cp_prefill_catalog.items())
        },
        "ep_cp_prefill_max_tokens": max_cp_prefill_tokens,
        "cp_terminal_prefill_capacities": {
            str(group_size): tuple(caps)
            for group_size, caps in sorted(cp_terminal_prefill_catalog.items())
        },
        "dp_ep_cp_zigzag": bool(config.dp_ep and config.dp_ep_cp_prefill),
        "dp_ep_cp_sharded_kv_decode": bool(config.dp_ep and config.dp_ep_cp_sharded_kv_decode),
        "dp_ep_cp_sharded_kv_group_size": config.cp_sharded_kv_decode_group_size,
        "dp_ep_cp_sharded_kv_capacities": config.cp_sharded_kv_decode_capacities,
        "dp_ep_cp_sharded_kv_max_tokens": config.cp_sharded_kv_decode_max_tokens,
        "ep_slab_bytes": ep_slab_bytes,
        "ep_draft_aliased": _ep_draft_aliased(draft_ep_collective),
        "narrow_collective_slab_bytes": narrow_collective_slab_bytes,
        "ep_shadow_experts": int(getattr(config, "ep_shadow_experts", 0)) if config.dp_ep else 0,
        "ep_shadow_layer_experts": (
            list(shadow_budgets)
            if (config.dp_ep and (shadow_budgets := _ep_shadow_layer_budgets_for_config(config)) is not None)
            else None
        ),
        "ep_shadow_csf_w13_record_capacity": (
            list(weights.ep_shadow_csf_w13_record_capacity)
            if (config.dp_ep and getattr(weights, "ep_shadow_csf_w13_record_capacity", None) is not None)
            else None
        ),
        "ep_shadow_csf_w2_record_capacity": (
            list(weights.ep_shadow_csf_w2_record_capacity)
            if (config.dp_ep and getattr(weights, "ep_shadow_csf_w2_record_capacity", None) is not None)
            else None
        ),
        "ep_shadow_csf_quantization": (
            getattr(weights, "ep_shadow_csf_quantization", None)
            if config.dp_ep
            else None
        ),
        "speculative_method": config.speculative_method,
        "draft_body_quantization": config.draft_body_quantization,
        "draft_head_quantization": config.draft_head_quantization,
        "markov_head_quantization": config.markov_head_quantization,
        "vocabulary_parallel_sampling": use_vp_sampling,
        "target_logits_dtype": "float32",
        "draft_logits_dtype": "bfloat16" if config.dspark else None,
        "proposal_probabilities_dtype": (
            ("bfloat16" if getattr(speculation, "block_scaled_probabilities", False) else "float32")
            if (config.dspark and config.draft_tokens > 0) else None
        ),
        "offloaded_bytes": sum(tables.partition(ordinal, tables_shard.rank).rows * 264
                               for ordinal in range(len(tables.sources))),
        "continuation_bytes": pool.backing.nbytes, "state_rows": state_rows,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * layout.row_bytes,
        "pages": pages, "page_bytes": bytes_per_page, "page_tokens": PAGE_TOKENS,
        "interleaved_kv_pages": interleaved_kv_pages,
        "kv_bytes": pages * bytes_per_page, "completion_output_bytes": completion.nbytes, "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs), "prefill_capacities": config.prefill_capacities,
        "indexer_query_rows": INDEXER_QUERY_ROWS,
        "hierarchical_indexer_query_rows": HIERARCHICAL_INDEXER_QUERY_ROWS,
        "free_device_bytes": free, "total_device_bytes": total, "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning, "compiled_decoder": config.compile_decoder}
    if config.prefill_dma_codec != "bf16":
        memory["prefill_dma_codec"] = config.prefill_dma_codec
    if config.dp_ep_narrow_dma_mxfp8:
        memory["dp_ep_narrow_dma_mxfp8"] = True
    if scoring is not None:
        memory.update(scoring.memory_report())
    memory["draft_prefix_selection"] = config.draft_prefix_selection
    memory["speculative_schedule"] = config.speculative_schedule
    memory["split_speculative_drafts"] = config.split_speculative_drafts
    if config.dp_ep_verify_tbo and config.dp_ep_verify_tbo_min_tokens != DP_EP_VERIFY_TBO_MIN_TOKENS:
        memory["dp_ep_verify_tbo_min_tokens"] = config.dp_ep_verify_tbo_min_tokens
    if config.dp_ep_tbo_reserve_sms != 8:
        memory["dp_ep_tbo_reserve_sms"] = config.dp_ep_tbo_reserve_sms
    if config.sa_extension_depth:
        memory["sa_extension_depth"] = config.sa_extension_depth
    memory["packed_grammar_mask"] = config.packed_grammar_mask
    memory["split_proposal_storage_bytes"] = split_buffers.split_proposal_storage_bytes
    memory["packed_grammar_mask_bytes"] = split_buffers.packed_grammar_mask_bytes
    if config.full_4k_packed_prefill:
        memory["full_4k_packed_prefill"] = True
        memory["packed_encoder_prefill_shapes"] = packed_encoder_prefill_catalog
    if config.prefill_w4a4_mx:
        memory["prefill_w4a4_mx"] = True
        memory["prefill_w4a4_mx_p1_only"] = config.prefill_w4a4_mx_p1_only
    if config.dp_ep_verify_w4a4_mx:
        memory["dp_ep_verify_w4a4_mx"] = True
        memory["dp_ep_verify_w4a4_mx_min_tokens"] = config.dp_ep_verify_w4a4_mx_min_tokens
        memory["dp_ep_verify_w4a4_mx_p1_only"] = config.dp_ep_verify_w4a4_mx_p1_only
    if config.draft_w4a4_mx:
        memory["draft_w4a4_mx"] = True
    if config.dspark:
        exported_widths = config.exported_speculative_widths
        server_config.update(speculative_widths=exported_widths,
            speculative_token_capacity=config.exported_speculative_token_capacity,
            speculative_fixed_width=config.speculative_fixed_width)
        memory.update(
            _speculative_memory_report(
                config,
                wide_packed_graph_count=wide_packed_graph_count,
                narrow_graphs=(
                    sum(1 for name in graphs if name.startswith("narrow-"))
                    if config.dp_ep_narrow_enabled
                    else None
                ),
            )
        )
        if config.dp_ep_narrow_enabled:
            memory["narrow_proposal_probabilities_dtype"] = (
                "bfloat16" if getattr(narrow_speculation, "block_scaled_probabilities", False) else "float32"
            )
    split_device_resources = split_buffers.device_resources
    split_disposable_resources = split_buffers.disposable_resources
    disposable = [main_engram_zero_buffers(tables.buffers(), tables.inputs), *split_disposable_resources]
    if getattr(weights, "scale_scratch", ()):
        disposable.append(weights.scale_scratch)
    disposable.extend(inputs.zero_initialized_tensors())
    disposable.extend((frame, sequence))
    disposable.extend(state_zero_initialized_tensors(requests, admission, commands))
    if repack_scratch is not None:
        disposable.extend(repack_resources)
    if speculation is not None:
        disposable.extend(main_speculation_zero_initialized_tensors(
            speculation_rng, speculation_generation, speculation_offset))
    if vision_state is not None:
        disposable.append(vision_state.arena)
        disposable.extend(vision_inputs.disposable_tensors())
        disposable.extend(vision_inputs.zero_initialized_tensors())
        disposable.extend(vision_prefill.zero_initialized_tensors())
        disposable.extend(vision_state.zero_initialized_tensors())
    if lookahead_inputs is not None:
        disposable.extend(lookahead_inputs.zero_initialized_tensors())
    for forward in forwards.values():
        if isinstance(forward, PreparedScoredPrefill):
            forward = forward.forward
        if hasattr(forward, "completion") and hasattr(forward.completion, "scratch_tensors"):
            disposable.append(forward.completion.scratch_tensors)
    weight_components = _weight_declaration_components(weights)
    model = PreparedModel(rebuild_weights=declare_weights(weights, components=weight_components), device=config.devices[rank], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config, memory_report=memory,
        **tiered_export,
        export_zero_ranges=(*(() if scoring is None else scoring.zero_ranges()),
                           *storage_ranges(disposable), *completion_zero_ranges(completion), *tiered.zero_ranges(),
                           *ep_zero_ranges,
                           *storage_ranges([*ep_runtime_zero_tensors(ep_runtimes)]),
                           *storage_ranges(repack_zero_tensors),
                           *storage_ranges(ep_helper_zero_live_tensors(forwards))),
        export_events=tables.events(),
        embedding_catalog=tables.resident_catalog(),
        core_data=tables if rank == 0 else None,
        resources=(scoring, weights, narrow_weights, tables, narrow_tables, narrow_ep_rank, pool, requests, inputs, admission, commands, forwards,
            compiled, stream, graph_pool, session,
            collective, prefill_collective, vocabulary_collective, draft_vocabulary_collective, result_collective, sampling_collective, logprob_collective, kv_collective, *cp_kv_collectives, *cp_kv_subgroups, *dcp_decode_resources, context_collective,
            *narrow_collectives.resources(),
            coordinator, speculation, narrow_speculation, dcp_speculation, confidence,
            *split_device_resources, *split_buffers.host_resources,
            *ep_runtimes,
            vision_state, vision_inputs, vision_prefill, feature_pool, split_pool, *repack_resources, *tiered.resources()),
        close_resources=tuple(dict.fromkeys(c for c in
            (scoring, sampling_collective, logprob_collective, result_collective, prefill_collective, kv_collective, *cp_kv_collectives, *dcp_decode_close_resources, context_collective, vocabulary_collective, draft_vocabulary_collective,
             *narrow_collectives.close_resources(),
             collective, *close_ep_runtimes, *tiered.close_resources()) if c is not None)))
    if confidence is not None:
        model.proposal_confidence = confidence.host_view
    from .export_audit import validate_rank_export_contract

    try:
        validate_rank_export_contract(config, memory)
    except Exception:
        close = getattr(model, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
        raise
    return model

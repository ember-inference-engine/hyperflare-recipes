# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured DSpark proposals, packed target verification, and accepted-state commits."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.speculation import SpeculativeRngState

from hyperflare_recipes.components.collectives import PreparedAllGather
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer
from .compressed_mla import PreparedCompressedCacheWriter
from .dspark_scratch_layout import (
    CONTEXT_KV_ROLE,
    CONTEXT_LOCAL_PROJECTED_ROLE,
    CONTEXT_MAIN_ROLE,
    CONTEXT_NORMALIZED_ROLE,
    CONTEXT_PROJECTED_ROLE,
    CONTEXT_SLOTS_ROLE,
    context_scratch_materialization_targets,
    plan_context_scratch,
)
from .embedding import PreparedEmbedding
from .linear import QuantizedProjection, UnquantizedProjection, _callable_accepts_kwarg
from .markov_sampling import PreparedRowScaledFP8MarkovProjection, RowScaledFP8MarkovWeight
from .rms_norm import PreparedRMSNorm
from .rotary import CompressedRotary as Rotary


@dataclass(frozen=True)
class DSparkForwards:
    decoder: type
    scratch: type
    context: type
    draft: type
    markov: type


class SpeculativePreparation:
    def __init__(
        self,
        weights,
        tables,
        pool,
        requests,
        inputs,
        scratch,
        *,
        draft_tokens,
        completion,
        frame,
        sequence,
        session,
        workspace,
        runtime,
        vocabulary_runtime,
        markov_runtime,
        coordinator,
        forwards,
        page_tokens=128,
        result_runtime=None,
        block_proposal_broadcast=False,
        vocabulary_parallel_sampling=False,
        sampling_runtime=None,
        logprob_runtime=None,
        block_size=None,
        logit_offset=0,
        rng=None,
        generation=None,
        offset=None,
        metadata_examples=None,
        max_batch: int | None = None,
        block_scaled_probabilities: bool = False,
        draft_scratch_kwargs=None,
        policy=None,
        sharded_kv_world: int = 1,
        sharded_kv_rank: torch.Tensor | None = None,
        alias_draft_logits: bool = False,
    ):
        if max_batch is not None and (type(max_batch) is not int or max_batch < 1):
            raise ValueError(f"speculative max_batch must be a positive integer, got {max_batch!r}")
        if type(sharded_kv_world) is not int or sharded_kv_world < 1:
            raise ValueError(f"sharded_kv_world must be a positive integer, got {sharded_kv_world!r}")
        if sharded_kv_world > 1 and (
            not isinstance(sharded_kv_rank, torch.Tensor)
            or tuple(sharded_kv_rank.shape) != (1,)
            or sharded_kv_rank.dtype != torch.int64
        ):
            raise ValueError("sharded_kv_world > 1 requires sharded_kv_rank as a 1-element int64 tensor")
        self.sharded_kv_world = sharded_kv_world
        self.sharded_kv_rank = sharded_kv_rank if sharded_kv_world > 1 else None
        self.metadata_examples = metadata_examples
        self.forwards = forwards
        self.policy = policy
        self.page_tokens = page_tokens
        self.weights, self.tables, self.pool = weights, tables, pool
        self.requests, self.inputs, self.scratch = requests, inputs, scratch
        self.completion, self.frame, self.sequence = completion, frame, sequence
        self.session, self.workspace = session, workspace
        self.collectives = {
            "runtime": runtime, "vocabulary_runtime": vocabulary_runtime, "coordinator": coordinator
        }
        self.vocabulary_parallel_sampling = vocabulary_parallel_sampling
        self.sampling_runtime, self.logprob_runtime = sampling_runtime, logprob_runtime
        self.markov_runtime = markov_runtime
        # Only sampling uses the result channel; model forwards receive the collectives above.
        self.result_runtime = result_runtime
        self.block_proposal_broadcast = block_proposal_broadcast
        self.block_scaled_probabilities = bool(block_scaled_probabilities)
        device = pool.backing.device
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity) if rng is None else rng
        self.generation = torch.zeros_like(requests.generation) if generation is None else generation
        self.offset = torch.zeros_like(requests.generation) if offset is None else offset
        draft = weights.config.draft
        self.logit_offset = logit_offset
        self.block_size = max(1, draft_tokens) if block_size is None else block_size
        if type(alias_draft_logits) is not bool:
            raise TypeError(f"alias_draft_logits must be a boolean, got {alias_draft_logits!r}")
        batch_capacity = requests.capacity if max_batch is None else max_batch
        tokens = batch_capacity * self.block_size
        scratch_kwargs = {} if draft_scratch_kwargs is None else dict(draft_scratch_kwargs)
        caller_examples = scratch_kwargs.get("examples")
        pre_examples_snapshot = dict(caller_examples) if isinstance(caller_examples, dict) else None
        isolated_logits_key = None
        aliased = None
        alias_check = None
        if alias_draft_logits:
            markov_columns = 129280 if markov_runtime is None else 129280 // weights.shard.world_size
            aliased, alias_check, isolated_logits_key = _alias_draft_logits_examples(
                caller_examples,
                scratch,
                device=device,
                tokens=tokens,
                world_size=1 if runtime is None else weights.shard.world_size,
                batch_capacity=batch_capacity,
                markov_enabled=bool(forwards.markov is not None and not vocabulary_parallel_sampling),
                markov_columns=markov_columns,
            )
            if aliased is not None:
                scratch_kwargs["examples"] = aliased
        self.draft_scratch = forwards.scratch.allocate(
            tokens,
            tokens,
            1 if runtime is None else weights.shard.world_size,
            device,
            experts=draft.experts,
            top_k=draft.top_k,
            **scratch_kwargs,
        )
        if (
            isinstance(caller_examples, dict)
            and isinstance(aliased, dict)
            and aliased is not caller_examples
        ):
            from .dspark_scratch_alias import sync_non_logits_examples

            sync_non_logits_examples(
                caller_examples,
                aliased,
                pre_snapshot=pre_examples_snapshot,
                isolated_key=isolated_logits_key,
            )
        if alias_check is not None:
            from .dspark_scratch_alias import draft_logits_alias_matches

            target_storage, plan = alias_check
            actual = getattr(self.draft_scratch, "local_logits", None)
            if not isinstance(actual, torch.Tensor) or not draft_logits_alias_matches(
                actual_storage_ptr=int(actual.untyped_storage().data_ptr()),
                actual_storage_offset_elements=int(actual.storage_offset()),
                actual_shape=tuple(actual.shape),
                target_storage_ptr=int(target_storage.data_ptr()),
                plan=plan,
            ):
                raise ValueError(
                    "DraftScratch.allocate did not consume the seeded BF16 scratch.local_logits "
                    "alias; check scratch declaration overlays and live storage union"
                )

    def release_examples(self):
        self.scratch = self.draft_scratch = self.metadata_examples = None


def _routed_scratch_spans(examples, device):
    """Yield ``(storage, element_offset, element_extent)`` for declared routed views.

    The routed role's actual view offset and extent are honored so a view into a
    larger parent arena cannot claim unrelated prefix or suffix storage.
    """
    if not isinstance(examples, dict):
        return
    target_device = torch.device(device)
    itemsize = torch.bfloat16.itemsize
    for key, value in examples.items():
        if not (
            isinstance(key, tuple)
            and len(key) >= 3
            and key[0] == "dp_ep.routed"
            and key[1] == torch.bfloat16
            and isinstance(value, torch.Tensor)
        ):
            continue
        try:
            if torch.device(key[2]) != target_device:
                continue
        except (TypeError, RuntimeError):
            continue
        storage = value.untyped_storage()
        total = storage.nbytes() // itemsize
        offset = value.storage_offset()
        extent = value.numel()
        if offset < 0 or extent <= 0 or offset + extent > total:
            continue
        yield storage, offset, extent


def routed_scratch_elements(examples, device) -> int:
    """Return BF16 elements in the largest declared ``dp_ep.routed`` view.

    The declaration role is shared across the DeepSeek V4.1 DP-EP catalog, so
    its view capacity exceeds every individual routed-MoE graph's row count.
    Only BF16 declarations on ``device`` are eligible for context reuse.
    """
    elements = 0
    for _, _, extent in _routed_scratch_spans(examples, device):
        elements = max(elements, extent)
    return elements


def _routed_context_scratch(examples, device, elements: int):
    """Return a flat view of an existing routed scratch span, or ``None``.

    Ordering invariant: ``PreparedContext`` executes only after the target
    decoder has completed and joined all routed-MoE work for the graph
    (including auxiliary-stream/overlap paths), so its writes into this routed
    span cannot race a live MoE consumer. Do not call this helper from a path
    where context preparation can overlap target MoE execution.
    """
    if elements <= 0:
        return None
    target_device = torch.device(device)
    for storage, offset, extent in _routed_scratch_spans(examples, device):
        if extent < elements:
            continue
        return torch.empty(0, dtype=torch.bfloat16, device=target_device).set_(
            storage, offset, (elements,)
        )
    return None


class PreparedFeedbackCapture:
    """Capture target stream means as forward-local accepted-context features."""

    def __init__(self, metadata, columns, *, compact_prefill=False):
        rows = metadata.positions.numel()
        self.compact = compact_prefill and columns > 0 and metadata.starts.numel() == 1 and rows > 128
        self.shape = (128 if self.compact else rows, columns)

    def begin(self, metadata):
        indices = live = None
        if self.compact:
            offsets = torch.arange(self.shape[0], device=metadata.positions.device)
            count = metadata.lengths[0].long()
            kept = count.clamp(max=self.shape[0])
            indices = (metadata.query_start_loc[0] + count - kept + offsets).clamp(0, metadata.positions.numel() - 1)
            live = (offsets < kept) & (metadata.positions[indices] >= 0)
        return torch.empty(self.shape, dtype=torch.bfloat16, device=metadata.positions.device), indices, live

    def __call__(self, state, residual, column):
        output, indices, live = state
        values = residual.float().mean(1) if indices is None else residual[indices].float().mean(1)
        if live is not None:
            values = torch.where(live[:, None], values, 0)
        output[:, column:column + residual.shape[-1]].copy_(values)
        return state


def _pdl_supported(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device)[0] >= 9
    )


def _pdl_kwargs(device: torch.device) -> dict:
    return {"USE_PDL": True, "launch_pdl": True} if _pdl_supported(device) else {}


_DSPARK_CONTEXT_LIVE_MIN_ROWS = 32


def _dspark_context_live_gating_eligible(
    tokens: int,
    compact: bool,
    has_live_counts: bool,
) -> bool:
    """Whether DSpark main/context-KV projections can use device live-row gating."""
    return bool(tokens >= _DSPARK_CONTEXT_LIVE_MIN_ROWS and not compact and has_live_counts)


def _dspark_context_benchmark_live_rows(tokens: int) -> int:
    """Benchmark live-row representative at two-thirds of the context graph capacity."""
    return min(int(tokens), max(1, (int(tokens) * 2) // 3))


_DSPARK_CONTEXT_SLOTS_BLOCK = 256


def _can_fuse_dspark_context_slots(
    positions,
    requests,
    starts,
    counts,
    state_rows,
) -> bool:
    """Return whether DSpark context KV slot computation fits the fused Triton kernel."""
    tensors = (positions, requests, starts, counts, state_rows)
    if not all(isinstance(t, torch.Tensor) and t.is_cuda and t.ndim == 1 for t in tensors):
        return False
    device = positions.device
    if any(t.device != device for t in tensors[1:]):
        return False
    if any(not (t.is_contiguous() and (t.shape[0] <= 1 or t.stride(0) == 1)) for t in tensors):
        return False
    int_dtypes = (torch.int32, torch.int64)
    if any(t.dtype not in int_dtypes for t in (positions, requests, starts, counts)):
        return False
    if state_rows.dtype != torch.int64:
        return False
    n_tokens = positions.shape[0]
    n_requests = starts.shape[0]
    return bool(
        n_tokens > 0
        and requests.shape[0] == n_tokens
        and n_requests > 0
        and counts.shape[0] == n_requests
        and state_rows.shape[0] == n_requests
    )


@triton.jit(do_not_specialize=("n_tokens", "n_requests"))
def _dspark_context_slots_kernel(
    Positions,
    Requests,
    Starts,
    Counts,
    StateRows,
    SlotsOut,
    n_tokens,
    n_requests,
    BLOCK: tl.constexpr = _DSPARK_CONTEXT_SLOTS_BLOCK,
    USE_PDL: tl.constexpr = False,
):
    """Fuse DSpark context KV ring-buffer slot computation into one PDL-aware kernel."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    n_tok_i64 = tl.full((), 0, tl.int64) + n_tokens
    n_req_i64 = tl.full((), 0, tl.int64) + n_requests
    in_t = t < n_tok_i64
    pos = tl.load(Positions + t, mask=in_t, other=-1).to(tl.int64)
    in_live_pos = in_t & (pos >= 0)
    raw_req = tl.load(Requests + t, mask=in_live_pos, other=0).to(tl.int64)
    req = tl.where(raw_req < 0, raw_req + n_req_i64, raw_req)
    req = tl.minimum(tl.maximum(req, 0), n_req_i64 - 1)
    start = tl.load(Starts + req, mask=in_live_pos, other=0).to(tl.int64)
    count = tl.load(Counts + req, mask=in_live_pos, other=0).to(tl.int64)
    state_row = tl.load(StateRows + req, mask=in_live_pos, other=0).to(tl.int64)
    offset = pos - start
    min_offset = tl.maximum(count - 128, 0)
    live = in_live_pos & (offset < count) & (offset >= min_offset)
    slot = state_row * 128 + (pos & 127)
    out = tl.where(live, slot, tl.full((), -1, tl.int64))
    tl.store(SlotsOut + t, out, mask=in_t)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _compute_dspark_context_slots(positions, requests, starts, counts, state_rows):
    """Compute per-token accepted draft-KV ring slots, using one Triton kernel on CUDA."""
    if _can_fuse_dspark_context_slots(positions, requests, starts, counts, state_rows):
        n_tokens = int(positions.shape[0])
        n_requests = int(starts.shape[0])
        slots = torch.empty((n_tokens,), dtype=torch.int64, device=positions.device)
        grid = (triton.cdiv(n_tokens, _DSPARK_CONTEXT_SLOTS_BLOCK),)
        torch.library.wrap_triton(_dspark_context_slots_kernel)[grid](
            positions,
            requests,
            starts,
            counts,
            state_rows,
            slots,
            n_tokens,
            n_requests,
            BLOCK=_DSPARK_CONTEXT_SLOTS_BLOCK,
            num_warps=2,
            **_pdl_kwargs(positions.device),
        )
        return slots
    offset = positions - starts[requests]
    count = counts[requests]
    live = (positions >= 0) & (offset < count) & (offset >= (count - 128).clamp_min(0))
    return torch.where(live, state_rows[requests] * 128 + positions % 128, -1)


@triton.jit
def _context_kv_norm_rope_kernel(
    KV, Weights, Positions, Frequencies, Out,
    kv_row_stride, out_stage_stride, out_row_stride,
    EPS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Fused single-pass multi-layer context KV RMSNorm (512) + RoPE (last 64), BF16-exact seam."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    raw_pos = tl.load(Positions + row)
    if raw_pos < 0:
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    stage = tl.program_id(1).to(tl.int64)
    src = KV + row * kv_row_stride + stage * 512
    w_base = Weights + stage * 512
    dst = Out + stage * out_stage_stride + row * out_row_stride
    # Load all 512 elements once (unmasked coalesced 128-bit vector loads) for a single BAR.SYNC
    # reduction; 1.0 / 512.0 == 2^-9 is exact in IEEE FP32 (0-ULP bit-exact to / 512.0).
    # Then reload the L1-hot [448..511] tail contiguously (eliminating 4 stride-2 GMEM reloads
    # and 2 stride-2 scalar stores) and split/join the 32 RoPE pairs in registers.
    col = tl.arange(0, 512)
    x = tl.load(src + col).to(tl.float32)
    w = tl.load(w_base + col).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 512.0) + EPS)
    tl.store(dst + col, (x * inv * w).to(tl.bfloat16), mask=col < 448)
    col_hi = tl.arange(0, 64)
    x_hi = tl.load(src + 448 + col_hi).to(tl.float32)
    w_hi = tl.load(w_base + 448 + col_hi).to(tl.float32)
    norm_hi = (x_hi * inv * w_hi).to(tl.bfloat16)
    a_bf, b_bf = tl.split(tl.reshape(norm_hi, (32, 2)))
    a_f = a_bf.to(tl.float32)
    b_f = b_bf.to(tl.float32)
    angle = raw_pos.to(tl.float32) * tl.load(Frequencies + tl.arange(0, 32))
    cos, sin = tl.cos(angle), tl.sin(angle)
    out_a = (a_f * cos - b_f * sin).to(tl.bfloat16)
    out_b = (a_f * sin + b_f * cos).to(tl.bfloat16)
    tl.store(dst + 448 + col_hi, tl.reshape(tl.join(out_a, out_b), (64,)))
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@torch.library.custom_op(
    "flare::start_dspark_context",
    mutates_args=("buffers", "workspace", "normalized_all"),
)
def _start_dspark_context(
    auxiliary: torch.Tensor,
    positions: torch.Tensor,
    main_w: torch.Tensor,
    main_s: torch.Tensor,
    main_gain: torch.Tensor | None,
    main_act_scale: torch.Tensor | None,
    main_scale_kind: int,
    main_plan: int,
    norm_w: torch.Tensor,
    norm_eps: float,
    norm_plan: int,
    norm_zero_centered: bool,
    kv_w: torch.Tensor,
    kv_s: torch.Tensor,
    kv_gain: torch.Tensor | None,
    kv_act_scale: torch.Tensor | None,
    kv_scale_kind: int,
    kv_plan: int,
    kv_norm_weights: torch.Tensor,
    frequencies: torch.Tensor,
    num_stages: int,
    eps: float,
    gather_handles: list[int],
    gather_starts: list[int],
    gather_ends: list[int],
    buffers: list[torch.Tensor],
    workspace: torch.Tensor,
    normalized_all: torch.Tensor,
    stream: int,
    main_live_tokens: torch.Tensor | None = None,
    kv_live_tokens: torch.Tensor | None = None,
) -> None:
    from hyperflare_recipes.components import collectives
    from hyperflare_recipes.components.sm103_projection import packed_out_workspace

    kinds = ("none", "multiplier", "reciprocal")
    aux = torch.cuda.ExternalStream(stream, device=auxiliary.device)
    aux.wait_stream(torch.cuda.current_stream(auxiliary.device))
    with torch.cuda.stream(aux):
        if not gather_handles:
            projected, main, kv = buffers
            if main_live_tokens is not None:
                packed_out_workspace(
                    auxiliary, main_w, main_s, main_gain, main_act_scale, projected, workspace,
                    kinds[main_scale_kind], None, main_plan, "any", live_tokens=main_live_tokens,
                )
            else:
                packed_out_workspace(
                    auxiliary, main_w, main_s, main_gain, main_act_scale, projected, workspace,
                    kinds[main_scale_kind], None, main_plan, "any",
                )
        else:
            local_projected, projected, main, kv = buffers
            if main_live_tokens is not None:
                packed_out_workspace(
                    auxiliary, main_w, main_s, main_gain, main_act_scale, local_projected, workspace,
                    kinds[main_scale_kind], None, main_plan, "any", live_tokens=main_live_tokens,
                )
            else:
                packed_out_workspace(
                    auxiliary, main_w, main_s, main_gain, main_act_scale, local_projected, workspace,
                    kinds[main_scale_kind], None, main_plan, "any",
                )
            for begin, end, handle in zip(gather_starts, gather_ends, gather_handles, strict=True):
                if handle < 0:
                    projected[begin:end].copy_(local_projected[begin:end])
                else:
                    collectives._gather_columns(local_projected[begin:end], projected[begin:end], handle)
        torch.ops.b12x.hyperconnection_grouped_rmsnorm(
            projected, norm_w, main, norm_eps, norm_plan, norm_zero_centered,
        )
        if kv_live_tokens is not None:
            packed_out_workspace(
                main, kv_w, kv_s, kv_gain, kv_act_scale, kv, workspace,
                kinds[kv_scale_kind], None, kv_plan, "any", live_tokens=kv_live_tokens,
            )
        else:
            packed_out_workspace(
                main, kv_w, kv_s, kv_gain, kv_act_scale, kv, workspace,
                kinds[kv_scale_kind], None, kv_plan, "any",
            )
        _context_kv_norm_rope_kernel[(kv.shape[0], num_stages)](
            kv, kv_norm_weights, positions, frequencies, normalized_all,
            kv.stride(0), normalized_all.stride(0), normalized_all.stride(1), eps,
            num_warps=4, **_pdl_kwargs(kv.device),
        )


@_start_dspark_context.register_fake
def _fake_start_dspark_context(
    auxiliary, positions,
    main_w, main_s, main_gain, main_act_scale, main_scale_kind, main_plan,
    norm_w, norm_eps, norm_plan, norm_zero_centered,
    kv_w, kv_s, kv_gain, kv_act_scale, kv_scale_kind, kv_plan,
    kv_norm_weights, frequencies, num_stages, eps,
    gather_handles, gather_starts, gather_ends,
    buffers, workspace, normalized_all, stream,
    main_live_tokens=None, kv_live_tokens=None,
):
    pass


@torch.library.custom_op(
    "flare::join_dspark_context",
    mutates_args=("buffers", "workspace", "normalized_all"),
)
def _join_dspark_context(
    dependency: torch.Tensor,
    auxiliary: torch.Tensor,
    positions: torch.Tensor,
    buffers: list[torch.Tensor],
    workspace: torch.Tensor,
    normalized_all: torch.Tensor,
    stream: int,
    live_tokens: torch.Tensor | None = None,
) -> None:
    torch.cuda.current_stream(normalized_all.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=normalized_all.device)
    )


@_join_dspark_context.register_fake
def _fake_join_dspark_context(
    dependency, auxiliary, positions, buffers, workspace, normalized_all, stream,
    live_tokens=None,
):
    pass


@torch.library.custom_op(
    "flare::start_dspark_main_proj",
    mutates_args=("local_projected", "workspace"),
)
def _start_dspark_main_proj(
    auxiliary: torch.Tensor,
    main_w: torch.Tensor,
    main_s: torch.Tensor,
    main_gain: torch.Tensor | None,
    main_act_scale: torch.Tensor | None,
    main_scale_kind: int,
    main_plan: int,
    local_projected: torch.Tensor,
    workspace: torch.Tensor,
    stream: int,
    live_tokens: torch.Tensor | None = None,
) -> None:
    from hyperflare_recipes.components.sm103_projection import packed_out_workspace

    kinds = ("none", "multiplier", "reciprocal")
    aux = torch.cuda.ExternalStream(stream, device=auxiliary.device)
    aux.wait_stream(torch.cuda.current_stream(auxiliary.device))
    with torch.cuda.stream(aux):
        if live_tokens is not None:
            packed_out_workspace(
                auxiliary, main_w, main_s, main_gain, main_act_scale, local_projected, workspace,
                kinds[main_scale_kind], None, main_plan, "any", live_tokens=live_tokens,
            )
        else:
            packed_out_workspace(
                auxiliary, main_w, main_s, main_gain, main_act_scale, local_projected, workspace,
                kinds[main_scale_kind], None, main_plan, "any",
            )


@_start_dspark_main_proj.register_fake
def _fake_start_dspark_main_proj(
    auxiliary, main_w, main_s, main_gain, main_act_scale, main_scale_kind, main_plan,
    local_projected, workspace, stream, live_tokens=None,
):
    pass


@torch.library.custom_op(
    "flare::join_dspark_main_proj",
    mutates_args=("local_projected", "workspace"),
)
def _join_dspark_main_proj(
    dependency: torch.Tensor,
    dependencies: list[torch.Tensor],
    auxiliary: torch.Tensor,
    local_projected: torch.Tensor,
    workspace: torch.Tensor,
    stream: int,
    live_tokens: torch.Tensor | None = None,
) -> None:
    torch.cuda.current_stream(local_projected.device).wait_stream(
        torch.cuda.ExternalStream(stream, device=local_projected.device)
    )


@_join_dspark_main_proj.register_fake
def _fake_join_dspark_main_proj(
    dependency, dependencies, auxiliary, local_projected, workspace, stream, live_tokens=None,
):
    pass


class PreparedContext:
    """Project accepted target feedback into persistent draft context rings."""

    def __init__(self, weights, auxiliary, metadata, pool, *, session, name, workspace,
                 cache_format="deepseek_v41", compact_prefill=False, runtime=None, coordinator=None,
                 examples=None):
        from hyperflare_recipes.components import collectives

        tokens, device = auxiliary.shape[0], auxiliary.device
        batch = metadata.starts.numel()
        total_rows = metadata.positions.numel()
        self.compact = (
            compact_prefill
            and total_rows > 128
            and (batch == 1 or (batch > 1 and metadata.max_query_tokens > 128))
        )
        expected_compact_tokens = 128 if batch == 1 else min(total_rows, batch * 128)
        if self.compact and tokens != expected_compact_tokens:
            raise ValueError(
                f"compact prefill feedback must contain the retained {expected_compact_tokens}-row suffix"
            )
        hidden = weights.config.text["hidden_size"]
        main_weight = weights.draft.main_projection
        local_hidden = main_weight.shape[0] if isinstance(main_weight, torch.Tensor) else main_weight.out_features
        world_size = getattr(getattr(weights, "shard", None), "world_size", 1)
        sharded_main = local_hidden != hidden
        if sharded_main and (
            world_size < 2 or hidden % world_size != 0 or local_hidden != hidden // world_size
        ):
            raise ValueError(
                f"draft main_projection output width {local_hidden} must equal hidden_size {hidden} "
                f"or hidden_size // world_size ({hidden} // {world_size})"
            )
        def alloc(role, shape, dtype):
            if examples is not None:
                from ignition.preparation.examples import declaration_tensor
                return declaration_tensor(examples, role, shape, dtype, device)
            return torch.empty(shape, dtype=dtype, device=device)

        local_hidden_arg = local_hidden if sharded_main else None
        # kv and normalized reuse the dead projected suffix, and output-sharded
        # local_projected reuses main after the gather has consumed it.  A
        # routed slab is reused only when it holds this packed (unique) span,
        # not the conservative disjoint layout from context_scratch_layout.
        context_plan = plan_context_scratch(
            tokens, hidden, 512 * len(weights.draft.layers),
            local_hidden=local_hidden_arg,
        )
        routed_scratch = _routed_context_scratch(
            examples, device, context_plan.unique_elements
        )
        materialization = {
            target.role: target
            for target in context_scratch_materialization_targets(
                context_plan, routed=routed_scratch is not None
            )
        }
        if routed_scratch is None:
            backings = {
                "projected": alloc(
                    CONTEXT_PROJECTED_ROLE,
                    context_plan.view(CONTEXT_PROJECTED_ROLE).shape,
                    torch.bfloat16,
                ),
                "main": alloc(
                    CONTEXT_MAIN_ROLE,
                    context_plan.view(CONTEXT_MAIN_ROLE).shape,
                    torch.bfloat16,
                ),
            }
        else:
            backings = {}

        def materialize(role):
            view = context_plan.view(role)
            target = materialization[role]
            if target.backing == "dedicated":
                return alloc(view.role, view.shape, torch.bfloat16)
            if target.backing == "routed":
                return routed_scratch[
                    target.offset:target.offset + view.numel
                ].view(view.shape)
            backing = backings[target.backing].view(-1)
            return backing[
                target.offset:target.offset + view.numel
            ].view(view.shape)

        projected = materialize(CONTEXT_PROJECTED_ROLE)
        main = materialize(CONTEXT_MAIN_ROLE)
        kv = materialize(CONTEXT_KV_ROLE)
        normalized = materialize(CONTEXT_NORMALIZED_ROLE)
        local_projected = (
            materialize(CONTEXT_LOCAL_PROJECTED_ROLE) if sharded_main else None
        )
        slots = (
            alloc(CONTEXT_SLOTS_ROLE, (tokens,), torch.int64).fill_(-1)
            if examples is not None
            else torch.full((tokens,), -1, dtype=torch.int64, device=device)
        )
        want_live_gating = _dspark_context_live_gating_eligible(
            tokens,
            self.compact,
            getattr(metadata, "live_counts", None) is not None,
        )
        live_kwargs = {}
        if want_live_gating and _callable_accepts_kwarg(QuantizedProjection, "live_tokens_gating"):
            live_kwargs["live_tokens_gating"] = True
            if _callable_accepts_kwarg(QuantizedProjection, "benchmark_live_tokens"):
                live_kwargs["benchmark_live_tokens"] = _dspark_context_benchmark_live_rows(tokens)
        self._gather_runtime = None if local_hidden == hidden else runtime
        if local_hidden == hidden:
            self.gather = None
            self._main_proj_op = QuantizedProjection(auxiliary, main_weight, projected,
                session=session, name=name + ".main", workspace=workspace, activation_mode="auto",
                **live_kwargs).functional(session=session)
            self.project = self._main_proj_op
            overlap_buffers = [projected, main, kv]
        else:
            if runtime is None:
                raise ValueError("output-sharded draft main_projection requires a collective all-gather runtime")
            self._main_proj_op = QuantizedProjection(auxiliary, main_weight, local_projected,
                session=session, name=name + ".main", workspace=workspace, activation_mode="auto",
                **live_kwargs).functional(session=session)
            self.gather = _prepare_context_gather(local_projected, projected, runtime=runtime,
                coordinator=coordinator, session=session, name=name + ".main_gather")
            self.project = _ShardedMainProjection(self._main_proj_op, self.gather)
            overlap_buffers = [local_projected, projected, main, kv]
        self.norm = PreparedRMSNorm(projected, weights.draft.main_norm, main,
            eps=weights.config.text["rms_norm_eps"], session=session, name=name + ".main_norm").functional()
        self.context_projection = QuantizedProjection(main, weights.draft.context_kv, kv,
            session=session, name=name + ".kv", workspace=workspace, activation_mode="auto",
            **live_kwargs).functional(session=session)
        self._main_live_tokens_gating = bool(getattr(self._main_proj_op, "live_tokens_gating", False))
        self._kv_live_tokens_gating = bool(getattr(self.context_projection, "live_tokens_gating", False))
        self.rotary = Rotary(weights.config, device)
        self.eps = float(weights.config.text["rms_norm_eps"])
        self.fused_stage_norm_rope = device.type == "cuda" and len(weights.draft.layers) > 0
        self.kv_norm_weights = None
        self.stages = []
        if self.fused_stage_norm_rope:
            self.kv_norm_weights = persistent_copy(torch.stack([
                layer.attention["kv_norm"] for layer in weights.draft.layers
            ]))
            record_numeric_tensor(self.kv_norm_weights)
        for index, layer in enumerate(weights.draft.layers):
            norm = (None if self.fused_stage_norm_rope else PreparedRMSNorm(
                kv[:, index * 512:(index + 1) * 512], layer.attention["kv_norm"],
                normalized, eps=self.eps, session=session,
                name=f"{name}.{index}.norm").functional())
            writer = PreparedCompressedCacheWriter(normalized, pool.window(index, draft=True), slots,
                page_size=128, kind="swa", session=session, name=f"{name}.{index}.write", cache_format=cache_format)
            self.stages.append((norm, writer.functional(session=session)))
        self.stream = (
            workspace.auxiliary_stream
            if isinstance(workspace, ScratchArena) and getattr(workspace, "overlap", False)
            else None
        )
        self.stream_handle = None if self.stream is None else self.stream.cuda_stream
        self._overlap_buffer_layouts = tuple((tuple(t.shape), t.dtype) for t in overlap_buffers)
        self._overlap_workspace_nbytes = 256
        self._main_output_layout = (
            (tuple(local_projected.shape), local_projected.dtype) if self.gather is not None else None
        )
        self._main_workspace_nbytes = 256
        self._main_overlap_supported = (
            not self.compact
            and self.stream_handle is not None
            and self.gather is not None
            and isinstance(self._main_proj_op, QuantizedProjection)
            and not getattr(self._main_proj_op, "sm103", True)
            and getattr(self._main_proj_op, "encoded", None) is None
            and getattr(self._main_proj_op, "encoded_layout", None) is None
            and getattr(self._main_proj_op, "bias", None) is None
        )
        self._overlap_supported = (
            not self.compact
            and self.fused_stage_norm_rope
            and self.stream_handle is not None
            and isinstance(self._main_proj_op, QuantizedProjection)
            and isinstance(self.context_projection, QuantizedProjection)
            and not getattr(self._main_proj_op, "sm103", True)
            and not getattr(self.context_projection, "sm103", True)
            and getattr(self._main_proj_op, "encoded", None) is None
            and getattr(self._main_proj_op, "encoded_layout", None) is None
            and getattr(self.context_projection, "encoded", None) is None
            and getattr(self.context_projection, "encoded_layout", None) is None
            and getattr(self._main_proj_op, "bias", None) is None
            and getattr(self.context_projection, "bias", None) is None
            and not getattr(self.norm, "add_residual", True)
            and not getattr(self.norm, "stage_source", True)
            and (
                self.gather is None
                or (
                    hasattr(self.gather, "parts")
                    and hasattr(self.gather, "bounds")
                    and not collectives._roce(runtime)
                )
            )
        )
        self.plans = []
        self._main_weights = self._kv_weights = None
        self._main_gain = self._main_act_scale = None
        self._kv_gain = self._kv_act_scale = None
        self._main_scale_kind = self._kv_scale_kind = 0
        self._gather_parts = ()
        self._gather_starts = []
        self._gather_ends = []
        if self._overlap_supported or self._main_overlap_supported:
            from b12x.gemm.blockscaled import weight_parts as _weight_parts

            kinds = ("none", "multiplier", "reciprocal")
            m_vals, m_scales, m_gain, m_fp4 = _weight_parts(self._main_proj_op.weight)
            if m_scales.dtype == torch.float8_e8m0fnu:
                m_scales = m_scales.view(torch.uint8)
            self._main_weights = (m_vals, m_scales)
            self._main_gain = m_gain
            self._main_act_scale = self._main_proj_op.activation_scale
            self._main_scale_kind = kinds.index(
                self._main_proj_op.weight.global_scale_kind if m_fp4 else "none"
            )
            self.plans = [self._main_proj_op.plan.handle]
            if self._overlap_supported:
                k_vals, k_scales, k_gain, k_fp4 = _weight_parts(self.context_projection.weight)
                if k_scales.dtype == torch.float8_e8m0fnu:
                    k_scales = k_scales.view(torch.uint8)
                self._kv_weights = (k_vals, k_scales)
                self._kv_gain = k_gain
                self._kv_act_scale = self.context_projection.activation_scale
                self._kv_scale_kind = kinds.index(
                    self.context_projection.weight.global_scale_kind if k_fp4 else "none"
                )
                self.plans = [
                    self._main_proj_op.plan.handle,
                    self.norm.plan.handle,
                    self.context_projection.plan.handle,
                ]
                if self.gather is not None:
                    self._gather_parts = tuple(self.gather.parts)
                    self._gather_starts = [begin for begin, _ in self.gather.bounds]
                    self._gather_ends = [end for _, end in self.gather.bounds]
            register_finalizer(session, self._finalize_overlap)

    def _finalize_overlap(self):
        main_bytes = getattr(self._main_proj_op, "workspace_nbytes", None)
        if main_bytes is None:
            main_bytes = self._main_proj_op.plan.memory_requirements().scratch_nbytes
        self._main_workspace_nbytes = max(256, ((int(main_bytes) + 255) // 256) * 256)
        if self._overlap_supported:
            kv_bytes = getattr(self.context_projection, "workspace_nbytes", None)
            if kv_bytes is None:
                kv_bytes = self.context_projection.plan.memory_requirements().scratch_nbytes
            self._overlap_workspace_nbytes = max(256, ((max(int(main_bytes), int(kv_bytes)) + 255) // 256) * 256)
            self.plans = [
                self._main_proj_op.plan.handle,
                self.norm.plan.handle,
                self.context_projection.plan.handle,
            ]
        else:
            self.plans = [self._main_proj_op.plan.handle]

    def can_overlap_with(self, *other_runtimes) -> bool:
        return self._overlap_supported and (
            self._gather_runtime is None or all(rt is not self._gather_runtime for rt in other_runtimes)
        )

    def can_overlap_main(self) -> bool:
        """True when the local sharded ``main_proj`` GEMM can overlap without touching any collective."""
        return self._main_overlap_supported

    def start_prepare(self, auxiliary, metadata):
        """Launch context projection, gather, RMSNorm, and RoPE on the auxiliary stream."""
        if not self._overlap_supported:
            raise RuntimeError("overlapped DSpark context preparation is not enabled for this configuration")
        device = auxiliary.device
        buffers = [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in self._overlap_buffer_layouts]
        workspace_buf = torch.empty((self._overlap_workspace_nbytes,), dtype=torch.uint8, device=device)
        normalized_all = torch.empty(
            (len(self.stages), auxiliary.shape[0], 512), dtype=torch.bfloat16, device=device
        )
        from hyperflare_recipes.components.collectives import _materialize_async_input

        gather_handles = [-1 if part.single else part.handle for part in self._gather_parts]
        positions = _materialize_async_input(metadata.positions)
        live_counts = getattr(metadata, "live_counts", None)
        main_gated = bool(getattr(self, "_main_live_tokens_gating", False))
        kv_gated = bool(getattr(self, "_kv_live_tokens_gating", False))
        live_tokens = (
            _materialize_async_input(live_counts[:1])
            if (live_counts is not None and (main_gated or kv_gated))
            else None
        )
        main_live = live_tokens if main_gated else None
        kv_live = live_tokens if kv_gated else None
        start_args = (
            auxiliary, positions,
            self._main_weights[0], self._main_weights[1], self._main_gain, self._main_act_scale,
            self._main_scale_kind, self.plans[0],
            self.norm.weight, self.norm.eps, self.plans[1], self.norm.zero_centered,
            self._kv_weights[0], self._kv_weights[1], self._kv_gain, self._kv_act_scale,
            self._kv_scale_kind, self.plans[2],
            self.kv_norm_weights, self.rotary.frequencies[False], len(self.stages), self.eps,
            gather_handles, self._gather_starts, self._gather_ends,
            buffers, workspace_buf, normalized_all, self.stream_handle,
        )
        if main_live is not None or kv_live is not None:
            _start_dspark_context(*start_args, main_live, kv_live)
        else:
            _start_dspark_context(*start_args)
        return auxiliary, positions, buffers, workspace_buf, normalized_all, live_tokens

    def start_prepare_main(self, auxiliary, metadata=None):
        """Launch only the local sharded ``main_proj`` GEMM on the auxiliary stream.

        Because no collective runs on the auxiliary stream, single-channel RoCE
        collectives on the main stream remain strictly serialized across ranks.
        """
        if not self._main_overlap_supported:
            raise RuntimeError("overlapped DSpark main projection is not enabled for this configuration")
        device = auxiliary.device
        shape, dtype = self._main_output_layout
        local_projected = torch.empty(shape, dtype=dtype, device=device)
        workspace_buf = torch.empty((self._main_workspace_nbytes,), dtype=torch.uint8, device=device)
        live_counts = getattr(metadata, "live_counts", None) if metadata is not None else None
        live_tokens = None
        if live_counts is not None and getattr(self, "_main_live_tokens_gating", False):
            from hyperflare_recipes.components.collectives import _materialize_async_input

            live_tokens = _materialize_async_input(live_counts[:1])
        start_args = (
            auxiliary,
            self._main_weights[0], self._main_weights[1], self._main_gain, self._main_act_scale,
            self._main_scale_kind, self.plans[0],
            local_projected, workspace_buf, self.stream_handle,
        )
        if live_tokens is not None:
            _start_dspark_main_proj(*start_args, live_tokens)
            return auxiliary, local_projected, workspace_buf, live_tokens
        _start_dspark_main_proj(*start_args)
        return auxiliary, local_projected, workspace_buf

    def _commit_kv(self, kv, positions, slots):
        if self.fused_stage_norm_rope:
            normalized_all = torch.empty((len(self.stages), kv.shape[0], 512), dtype=torch.bfloat16, device=kv.device)
            torch.library.wrap_triton(_context_kv_norm_rope_kernel)[(kv.shape[0], len(self.stages))](
                kv, self.kv_norm_weights, positions, self.rotary.frequencies[False], normalized_all,
                kv.stride(0), normalized_all.stride(0), normalized_all.stride(1), self.eps,
                num_warps=4, **_pdl_kwargs(kv.device))
            for index, (_, writer) in enumerate(self.stages):
                writer(normalized_all[index], slots)
            return
        for index, (norm, writer) in enumerate(self.stages):
            normalized = norm(kv[:, index * 512:(index + 1) * 512])
            self.rotary.apply(normalized, positions.clamp_min(0), compressed=False)
            writer(normalized, slots)

    def commit_prepared_main(self, state, counts, metadata, *, dependencies=()):
        """Join the auxiliary ``main_proj`` stream, then run gather, context KV, and cache writes on the main stream."""
        if not self._main_overlap_supported:
            raise RuntimeError("overlapped DSpark main projection is not enabled for this configuration")
        if len(state) == 4:
            auxiliary, local_projected, workspace_buf, live_tokens = state
        else:
            auxiliary, local_projected, workspace_buf = state
            live_tokens = None
        join_args = (
            counts, list(dependencies), auxiliary, local_projected, workspace_buf, self.stream_handle
        )
        if live_tokens is not None:
            _join_dspark_main_proj(*join_args, live_tokens)
        else:
            _join_dspark_main_proj(*join_args)
        m = metadata
        positions = m.positions
        slots = _compute_dspark_context_slots(positions, m.requests, m.starts, counts, m.state_rows)
        projected = self.gather(local_projected)
        normed = self.norm(projected)
        del projected
        live_counts = getattr(m, "live_counts", None)
        kv_live = (
            live_counts[:1]
            if (live_counts is not None and getattr(self, "_kv_live_tokens_gating", False))
            else None
        )
        kv = (
            self.context_projection(normed, live_tokens=kv_live)
            if kv_live is not None
            else self.context_projection(normed)
        )
        del normed
        self._commit_kv(kv, positions, slots)

    def commit_prepared(self, state, counts, metadata):
        """Join the auxiliary context preparation stream and commit accepted KV rows."""
        if not self._overlap_supported:
            raise RuntimeError("overlapped DSpark context preparation is not enabled for this configuration")
        if len(state) == 6:
            auxiliary, positions, buffers, workspace_buf, normalized_all, live_tokens = state
        else:
            auxiliary, positions, buffers, workspace_buf, normalized_all = state
            live_tokens = None
        if live_tokens is not None:
            _join_dspark_context(
                counts, auxiliary, positions, buffers, workspace_buf, normalized_all,
                self.stream_handle, live_tokens,
            )
        else:
            _join_dspark_context(
                counts, auxiliary, positions, buffers, workspace_buf, normalized_all, self.stream_handle
            )
        m = metadata
        positions = m.positions
        slots = _compute_dspark_context_slots(positions, m.requests, m.starts, counts, m.state_rows)
        for index, (_, writer) in enumerate(self.stages):
            writer(normalized_all[index], slots)

    def functional(self):
        return self

    def __call__(self, auxiliary, counts, metadata):
        m = metadata
        if self.compact:
            batch = m.starts.numel()
            cap = auxiliary.shape[0]
            offsets = torch.arange(cap, dtype=torch.int64, device=auxiliary.device)
            if batch == 1:
                count = counts[0].long()
                kept = count.clamp(max=128)
                indices = (m.query_start_loc[0] + count - kept + offsets).clamp(0, m.positions.numel() - 1)
                positions = m.positions[indices]
                live = (offsets < kept) & (positions >= 0)
                slots = torch.where(live, m.state_rows[0] * 128 + positions % 128, -1)
                positions = torch.where(live, positions, -1)
            else:
                req_counts = counts.long().clamp_min(0)
                kept = req_counts.clamp(max=128)
                skipped = req_counts - kept
                out_ends = kept.cumsum(0)
                out_begins = out_ends - kept
                total_kept = out_ends[-1]
                requests = (offsets[:, None] >= out_ends[None, :]).sum(1).clamp(max=batch - 1)
                within = offsets - out_begins[requests]
                src_begins = m.query_start_loc[:-1].long() + skipped
                indices = (src_begins[requests] + within).clamp(0, m.positions.numel() - 1)
                positions = m.positions[indices]
                live = (offsets < total_kept) & (positions >= 0)
                slots = torch.where(live, m.state_rows[requests] * 128 + positions % 128, -1)
                positions = torch.where(live, positions, -1)
        else:
            positions = m.positions
            slots = _compute_dspark_context_slots(positions, m.requests, m.starts, counts, m.state_rows)
        live_counts = getattr(m, "live_counts", None)
        live_tokens = live_counts[:1] if (live_counts is not None and not self.compact) else None
        main_live = (
            live_tokens
            if (live_tokens is not None and getattr(self, "_main_live_tokens_gating", False))
            else None
        )
        kv_live = (
            live_tokens
            if (live_tokens is not None and getattr(self, "_kv_live_tokens_gating", False))
            else None
        )
        projected = (
            self.project(auxiliary, live_tokens=main_live)
            if main_live is not None
            else self.project(auxiliary)
        )
        normed = self.norm(projected)
        del projected
        kv = (
            self.context_projection(normed, live_tokens=kv_live)
            if kv_live is not None
            else self.context_projection(normed)
        )
        del normed
        self._commit_kv(kv, positions, slots)


class PreparedMarkovEmbedding:
    """Retain replicated predecessor embeddings for fused transition proposals."""

    def __init__(self, weights, tokens, *, session, name):
        embedding = torch.zeros((tokens.numel(), weights.config.draft.markov_rank),
                                     dtype=torch.bfloat16, device=tokens.device)
        self.embed = PreparedEmbedding(weights.draft.markov_embedding, tokens, embedding,
                                       session=session, name=name + ".embed").functional(session=session, dynamic_inputs=True)


    def __call__(self, tokens):
        return self.embed(token_ids=tokens)


class PreparedMarkov:
    """Project FP32 transition logits from replicated or vocabulary-sharded weights.

    A replicated head runs independently on each rank without a collective.
    A sharded head uses the supplied runtime to gather its FP32 bits unchanged.
    NVFP4 A16 projections produce BF16 logits that are widened before addition;
    row-scaled E4M3 projections write FP32 logits directly.
    """

    def __init__(self, weights, tokens, *, runtime, coordinator, session, name, examples=None, workspace=None):
        rows, device = tokens.numel(), tokens.device

        def alloc(role, shape, dtype):
            if examples is not None:
                from ignition.preparation.examples import declaration_tensor
                return declaration_tensor(examples, role, shape, dtype, device)
            return torch.zeros(shape, dtype=dtype, device=device)

        embedding = alloc("dspark.markov.embedding", (rows, weights.config.draft.markov_rank), torch.bfloat16)
        head = weights.draft.markov_head
        columns = head.shape[0] if isinstance(head, torch.Tensor) else head.out_features
        expected_columns = 129280 if runtime is None else 129280 // weights.shard.world_size
        if columns != expected_columns:
            raise ValueError("Markov head vocabulary partition must match its gather runtime")
        local = alloc("scratch.local_logits", (rows, columns), torch.float32)
        if isinstance(head, (torch.Tensor, RowScaledFP8MarkovWeight)):
            projected = local
        elif examples is not None:
            from .dspark_markov_scratch import alias_markov_projected_declaration

            hidden_template = (
                examples.get(("scratch.hidden", torch.bfloat16, device))
                if hasattr(examples, "get") else None
            )
            projected = alias_markov_projected_declaration(
                examples, shape=(rows, columns), dtype=torch.bfloat16, device=device,
                disjoint_from=(embedding, hidden_template),
            )
            if projected is None:
                projected = alloc("dspark.markov.projected", (rows, columns), torch.bfloat16)
        else:
            projected = torch.empty((rows, columns), dtype=torch.bfloat16, device=device)
        logits = local if runtime is None else alloc("scratch.logits", (rows, 129280), torch.float32)
        self.embed = PreparedEmbedding(
            weights.draft.markov_embedding, tokens, embedding, session=session, name=name + ".embed"
        ).functional(session=session, dynamic_inputs=True)
        if isinstance(head, RowScaledFP8MarkovWeight):
            self.projection = PreparedRowScaledFP8MarkovProjection(embedding, head, projected,
                session=session, name=name + ".head").functional(session=session)
        elif isinstance(head, torch.Tensor):
            self.projection = UnquantizedProjection(
                embedding, head, projected, session=session, name=name + ".head"
            ).functional(session=session)
        else:
            self.projection = QuantizedProjection(
                embedding, head, projected, session=session, name=name + ".head",
                activation_mode="a16", workspace=workspace,
            ).functional(session=session)
        self.gather = None if runtime is None else PreparedAllGather(
            local.view(torch.bfloat16),
            logits.view(torch.bfloat16),
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".gather",
        ).functional(session=session)

    def __call__(self, tokens):
        logits = self.projection(self.embed(token_ids=tokens)).float()
        if self.gather is not None:
            logits = self.gather(logits.view(torch.bfloat16)).view(torch.float32)
        return logits


class _ShardedMainProjection:
    """Run an output-sharded ``mtp.0.main_proj`` projection and gather its BF16 columns."""

    def __init__(self, local, gather):
        self.local = local
        self.gather = gather

    def __call__(self, auxiliary, *, live_tokens=None):
        local_out = (
            self.local(auxiliary, live_tokens=live_tokens)
            if live_tokens is not None
            else self.local(auxiliary)
        )
        return self.gather(local_out)


class _ChunkedRoceAllGather:
    """Row-chunked column all-gather for RoCE payloads exceeding ``runtime.max_gather_bytes``."""

    def __init__(self, source, output, *, runtime, session, coordinator, name):
        from hyperflare_recipes.components import collectives

        rows = source.shape[0]
        row_bytes = source.shape[1] * source.element_size()
        step = runtime.max_gather_bytes // row_bytes
        if step < 1:
            raise ValueError("one draft context row exceeds the RoCE all-gather capacity")
        self.bounds = tuple((start, min(start + step, rows)) for start in range(0, rows, step))
        self.parts = tuple(
            collectives.PreparedAllGather(
                source[begin:end],
                output[begin:end],
                runtime=runtime,
                session=session,
                coordinator=coordinator,
                name=name if len(self.bounds) == 1 else f"{name}.{index}",
            ).functional(session=session)
            for index, (begin, end) in enumerate(self.bounds)
        )
        self.output_layout = (tuple(output.shape), output.stride(), output.dtype)

    def __call__(self, source):
        shape, stride, dtype = self.output_layout
        output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        for (begin, end), part in zip(self.bounds, self.parts, strict=True):
            part(source[begin:end], output[begin:end])
        return output


def _prepare_context_gather(source, output, *, runtime, coordinator, session, name):
    """Prepare a functional BF16 column all-gather sized for any context row count."""
    from hyperflare_recipes.components import collectives

    if collectives._roce(runtime) and source.numel() * source.element_size() > runtime.max_gather_bytes:
        return _ChunkedRoceAllGather(
            source, output, runtime=runtime, session=session, coordinator=coordinator, name=name
        )
    return collectives.PreparedChunkedAllGather(
        source, output, runtime=runtime, session=session, coordinator=coordinator, name=name
    ).functional(session=session)


def _alias_draft_logits_examples(
    examples,
    scratch,
    *,
    device,
    tokens: int,
    world_size: int,
    batch_capacity: int,
    markov_enabled: bool,
    markov_columns: int,
):
    """Place the BF16 draft logits view in the target FP32 logits storage when safe.

    Returns ``(examples, alias_check, isolated_key)`` where ``alias_check`` is
    ``(storage, plan)`` whenever an alias was either validated for reuse or newly
    seeded, and ``isolated_key`` is the BF16 ``scratch.local_logits`` declaration
    key kept private to the returned copy so non-logits roles can still be synced
    back to a shared caller dict. The BF16 view starts after the FP32 Markov
    prefix (or stays disjoint from the target span) so split proposal graphs
    never overlap both roles.
    """
    from .dspark_scratch_alias import (
        DRAFT_LOGITS_DRAFT_ELEMENT_BYTES,
        DRAFT_LOGITS_ROLE,
        draft_logits_geometry,
        find_role_key,
        markov_logits_reserved_bytes,
        plan_draft_logits_alias,
        plan_existing_draft_logits_reuse,
    )

    target = getattr(scratch, "local_logits", None)
    if (
        not isinstance(target, torch.Tensor)
        or target.dtype != torch.float32
        or not target.is_contiguous()
    ):
        return examples, None, None
    rows, columns = draft_logits_geometry(tokens, world_size)
    storage = target.untyped_storage()
    target_storage_ptr = int(storage.data_ptr())
    target_storage_bytes = int(storage.nbytes())
    target_storage_offset_bytes = int(target.storage_offset()) * target.element_size()
    target_usable_bytes = int(target.numel()) * target.element_size()
    reserved_prefix_bytes = markov_logits_reserved_bytes(
        batch_capacity, enabled=markov_enabled, markov_columns=markov_columns,
    )
    bf16_key = (
        find_role_key(examples, DRAFT_LOGITS_ROLE, torch.bfloat16, target.device)
        if examples is not None else None
    )
    if bf16_key is not None:
        existing = examples[bf16_key]
        if (
            isinstance(existing, torch.Tensor)
            and existing.dtype == torch.bfloat16
            and existing.device == target.device
            and existing.is_contiguous()
        ):
            existing_storage = existing.untyped_storage()
            reuse_plan = plan_existing_draft_logits_reuse(
                existing_storage_ptr=int(existing_storage.data_ptr()),
                existing_storage_bytes=int(existing_storage.nbytes()),
                existing_storage_offset_bytes=int(existing.storage_offset()) * existing.element_size(),
                existing_nbytes=int(existing.numel()) * existing.element_size(),
                target_storage_ptr=target_storage_ptr,
                target_storage_bytes=target_storage_bytes,
                target_storage_offset_bytes=target_storage_offset_bytes,
                target_usable_bytes=target_usable_bytes,
                reserved_prefix_bytes=reserved_prefix_bytes,
                rows=rows,
                columns=columns,
            )
            if reuse_plan is not None:
                return examples, (existing_storage, reuse_plan), None
    plan = plan_draft_logits_alias(
        target_storage_bytes=target_storage_bytes,
        target_storage_offset_bytes=target_storage_offset_bytes,
        target_usable_bytes=target_usable_bytes,
        reserved_prefix_bytes=reserved_prefix_bytes,
        rows=rows,
        columns=columns,
    )
    if plan is None:
        if examples is not None and bf16_key is not None:
            # Never reuse a non-reusable/foreign/overlapping BF16 alias, and never
            # mutate the caller's shared examples dictionary in place.
            cleaned = dict(examples)
            cleaned.pop(bf16_key, None)
            return cleaned, None, bf16_key
        return examples, None, None
    out_examples = {} if examples is None else dict(examples)
    alias = torch.empty(0, dtype=torch.bfloat16, device=device).set_(
        storage, plan.start_bytes // DRAFT_LOGITS_DRAFT_ELEMENT_BYTES, (plan.rows, plan.columns)
    )
    key = (DRAFT_LOGITS_ROLE, torch.bfloat16, target.device)
    isolated_key = bf16_key if bf16_key is not None else key
    out_examples[isolated_key] = alias
    return out_examples, (storage, plan), isolated_key

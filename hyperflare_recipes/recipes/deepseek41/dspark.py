# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Block drafts conditioned on accepted target states, with sequential Markov logits."""

import torch

from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.linear import _callable_accepts_kwarg
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Weight
from hyperflare_recipes.components.vocabulary import (
    PreparedVocabularyProjection,
    draft_head_activation_mode,
)
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import register_finalizer

from .attention import AttentionIndices, Rotary, normalize
from .decoder import PreparedLayer, _link_fused_mhc_layers, _needs_initial_selection
from .head_collapse import HEAD_COLLAPSE_CHUNK_ROWS, collapse_chunk_bounds
from .mhc_stream_init import init_mhc_streams


#: Multi-row split proposal rungs start at 2x6-drafts5 (10 head rows).
_DRAFT_HEAD_LIVE_GATING_MIN_ROWS = 8
#: Monolithic BF16 dense LM-head kernels split M across tiles only at <=32 rows
#: and >128 rows; 33..128 rows run a single M tile.
_DRAFT_HEAD_BF16_SMALL_BAND_MAX_ROWS = 32
_DRAFT_HEAD_BF16_SINGLE_TILE_BAND_MAX_ROWS = 128


def _draft_head_live_gating_enabled(
    head_rows: int,
    *,
    tensor_fp8_head: bool,
    has_live_counts: bool,
    bf16_tensor_head: bool = False,
) -> bool:
    """Return whether the draft proposal vocabulary head can skip padded rows."""
    if head_rows <= _DRAFT_HEAD_LIVE_GATING_MIN_ROWS or tensor_fp8_head or not has_live_counts:
        return False
    if bf16_tensor_head:
        return (
            head_rows <= _DRAFT_HEAD_BF16_SMALL_BAND_MAX_ROWS
            or head_rows > _DRAFT_HEAD_BF16_SINGLE_TILE_BAND_MAX_ROWS
        )
    return True


def _draft_head_benchmark_live_rows(head_rows: int) -> int:
    """Benchmark live-row representative at two-thirds of the draft head capacity."""
    return min(int(head_rows), max(1, (int(head_rows) * 2) // 3))


def _collapse_draft_head(residual, pre_mix, sample_indices):
    """Gather per tile, keeping unnormalized BF16 features for every draft position."""
    def collapse(indices):
        return (residual[indices].float() * pre_mix[indices, :, None]).sum(1).bfloat16()

    rows = sample_indices.shape[0]
    if rows <= HEAD_COLLAPSE_CHUNK_ROWS:
        return collapse(sample_indices)
    hidden = torch.empty((rows, residual.shape[-1]), dtype=torch.bfloat16, device=residual.device)
    for start, end in collapse_chunk_bounds(rows):
        hidden[start:end] = collapse(sample_indices[start:end])
    return hidden


class PreparedDraft:
    logit_slice = None
    logit_pre_sliced = False

    def __init__(self, weights, scratch, metadata, pool, *, runtime, vocabulary_runtime,
                 coordinator, session, name, workspace, mla_compute_mode="auto", vocabulary_parallel=False,
                 examples=None, logit_slice: tuple[int, int] | None = None, backbone=None,
                 dp_ep: bool = False, ep_runtime=None,
                 ep_dispatch_codec: str = "mxfp8",
                 ep_hetero_recv_tokens: int = 0,
                 ep_local_only: bool = False,
                 ep_expert_layout: str = "interleaved",
                 ep_rank_tensor: torch.Tensor | None = None,
                 prefill_w4a4_mx: bool = False,
                 draft_w4a4_mx: bool = False,
                 prefill_w4a4_mx_p1_only: bool = False):
        if scratch.local_logits.dtype != torch.bfloat16 or scratch.logits.dtype != torch.bfloat16:
            raise ValueError("DSpark proposal vocabulary logits require BF16 storage")
        self.weights, self.scratch, self.metadata = weights, scratch, metadata
        self.dp_ep = bool(dp_ep and ep_runtime is not None and weights.shard.world_size > 1)
        self.ep_local_only = bool(ep_local_only and not self.dp_ep and weights.shard.world_size > 1)
        if self.ep_local_only and ep_rank_tensor is None:
            ep_rank_tensor = persistent_copy(
                torch.tensor([weights.shard.rank], dtype=torch.int32, device=scratch.embedding.device)
            )
            record_numeric_tensor(ep_rank_tensor)
        self.head_hidden_shape = tuple(scratch.hidden.shape)
        if backbone is not None:
            if (not isinstance(backbone, PreparedDraft)
                    or getattr(backbone, "head_hidden_shape", None) != self.head_hidden_shape
                    or getattr(backbone, "weights", None) is not weights):
                raise ValueError("draft backbone geometry must match caller scratch and weights")
            self.embedding = backbone.embedding
            self.window_metadata = backbone.window_metadata
            self.layers = backbone.layers
        else:
            self.embedding = PreparedEmbedding(weights.embedding, metadata.token_ids, scratch.embedding,
                num_rows=metadata.live_counts[:1], session=session, name=name + ".embedding").functional(session=session, dynamic_inputs=True)
            rotary = Rotary(weights.config, scratch.embedding.device)
            page_size = 128 + metadata.max_query_tokens
            self.window_metadata = AttentionIndices(metadata, mode="draft",
                tokens=metadata.positions.numel(), page_size=page_size, width=page_size)
            layer_examples = {} if (self.dp_ep and examples is None) else examples
            self.layers = tuple(PreparedLayer(i, layer, None, scratch, metadata, pool, rotary,
                shard=weights.shard, mode="draft", runtime=runtime, coordinator=coordinator,
                session=session, name=f"{name}.layer{i}", workspace=workspace, carry=i > 0,
                defer_post=i + 1 < len(weights.draft.layers), mla_compute_mode=mla_compute_mode,
                window_metadata=self.window_metadata, examples=layer_examples,
                dp_ep=self.dp_ep, ep_runtime=ep_runtime,
                ep_dispatch_codec=ep_dispatch_codec,
                ep_hetero_recv_tokens=ep_hetero_recv_tokens,
                ep_local_only=self.ep_local_only,
                ep_expert_layout=ep_expert_layout,
                ep_rank_tensor=ep_rank_tensor,
                prefill_w4a4_mx=prefill_w4a4_mx,
                draft_w4a4_mx=draft_w4a4_mx,
                prefill_w4a4_mx_p1_only=prefill_w4a4_mx_p1_only)
                for i, layer in enumerate(weights.draft.layers))
            _link_fused_mhc_layers(self.layers)
        self._needs_initial_selection = _needs_initial_selection(self.layers)
        if logit_slice is not None:
            rows = metadata.starts.numel()
            if rows <= 0 or metadata.positions.numel() % rows != 0:
                raise ValueError("draft logit_slice requires metadata positions divisible by batch rows")
            block = metadata.positions.numel() // rows
            if (not isinstance(logit_slice, tuple) or len(logit_slice) != 2
                    or type(logit_slice[0]) is not int or type(logit_slice[1]) is not int):
                raise ValueError("draft logit_slice must be an integer (start, stop) pair")
            start, stop = logit_slice
            if not (0 <= start < stop <= block):
                raise ValueError(f"draft logit_slice {(start, stop)} must satisfy 0 <= start < stop <= {block}")
            active_per_row = stop - start
            head_rows = rows * active_per_row
            self.logit_slice = (start, stop)
            self.logit_pre_sliced = True
            head_scratch_in = scratch.hidden[:head_rows]
            head_local_out = scratch.local_logits[:head_rows]
            head_out = scratch.logits[:head_rows]
        else:
            self.logit_slice = None
            self.logit_pre_sliced = False
            head_scratch_in = scratch.hidden
            head_local_out = scratch.local_logits
            head_out = scratch.logits
        # The head normalization is functional at runtime, so this tensor is only the
        # tuning/planning output template. Reuse the existing same-shape scratch slab
        # instead of allocating a second full hidden-sized device tensor, guarding
        # against storage overlap with scratch.hidden (b12x grouped-RMSNorm requires
        # disjoint source/output storage during eager prepare/benchmark).
        head_output = getattr(scratch, "attention_output", None)
        if (
            isinstance(head_output, torch.Tensor)
            and isinstance(scratch.hidden, torch.Tensor)
            and head_output.untyped_storage().data_ptr() == scratch.hidden.untyped_storage().data_ptr()
        ):
            head_output = None
        if head_output is not None:
            if tuple(head_output.shape) != tuple(scratch.hidden.shape):
                raise ValueError("draft head output template must match scratch.hidden shape")
            self.head_hidden = head_output
        else:
            self.head_hidden = torch.zeros_like(scratch.hidden)
        self.logit_shape, self.logit_dtype = tuple(head_out.shape), head_out.dtype
        self.local_logit_shape, self.local_logit_dtype = tuple(head_local_out.shape), head_local_out.dtype
        head = weights.head if weights.draft.draft_head is None else weights.draft.draft_head
        head_rows = head_scratch_in.shape[0]
        self.final_norm = (
            PreparedRMSNorm(
                head_scratch_in,
                weights.draft.norm,
                self.head_hidden[:head_rows],
                eps=weights.config.text["rms_norm_eps"],
                session=session,
                name=name + ".norm",
            ).functional()
            if (
                session is not None
                and head_scratch_in.device.type == "cuda"
                and hasattr(weights, "config")
                and hasattr(weights.draft, "norm")
            )
            else None
        )
        want_head_live_gating = _draft_head_live_gating_enabled(
            head_rows,
            tensor_fp8_head=isinstance(head, TensorFP8Weight),
            has_live_counts=getattr(metadata, "live_counts", None) is not None,
            bf16_tensor_head=isinstance(head, torch.Tensor),
        )
        head_live_kwargs = {}
        if want_head_live_gating and _callable_accepts_kwarg(PreparedVocabularyProjection, "live_tokens_gating"):
            head_live_kwargs["live_tokens_gating"] = True
            if _callable_accepts_kwarg(PreparedVocabularyProjection, "benchmark_live_tokens"):
                head_live_kwargs["benchmark_live_tokens"] = _draft_head_benchmark_live_rows(head_rows)
        self.head_live_tokens_gating = bool(head_live_kwargs)
        self.head = PreparedVocabularyProjection(head_scratch_in, head, head_local_out, head_out,
            runtime=None if self.dp_ep else vocabulary_runtime, coordinator=coordinator, session=session,
            name=name + ".head", activation_mode=draft_head_activation_mode(head),
            workspace=workspace,
            gather=not vocabulary_parallel and not self.dp_ep,
            **head_live_kwargs).functional(session=session)
        if backbone is None:
            self.window_metadata.functional()
        register_finalizer(session, self.release_outputs)

    def release_outputs(self):
        self.scratch = self.metadata = self.head_hidden = None

    def __call__(self, metadata):
        embedding = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        residual, pre_mix = init_mhc_streams(embedding)
        incoming = (residual,)
        indices = self.window_metadata(metadata)
        if getattr(self, "_needs_initial_selection", True):
            selection = (torch.full((embedding.shape[0], 512), -1, dtype=torch.int32, device=embedding.device), None, None)
        else:
            selection = (None, None, None)
        del embedding
        for layer in self.layers:
            incoming, pre_mix, record, selection = layer(incoming, pre_mix, metadata, indices, selection)
            del record
        del indices, selection
        residual, = incoming
        head_hidden = _collapse_draft_head(residual, pre_mix, metadata.sample_indices)
        # Keep the full Markov features, not their four-stream inputs, through projection.
        del incoming, residual, pre_mix
        features = {"head_hidden": head_hidden.view(metadata.starts.numel(), -1, head_hidden.shape[-1])}
        logit_slice = getattr(self, "logit_slice", None)
        if logit_slice is not None:
            start, stop = logit_slice
            head_input = features["head_hidden"][:, start:stop].reshape(-1, head_hidden.shape[-1])
        else:
            head_input = head_hidden
        if getattr(self, "final_norm", None) is not None:
            hidden = self.final_norm(head_input)
        else:
            hidden = torch.empty_like(head_input)
            normalize(head_input, self.weights.draft.norm, hidden, self.weights.config.text["rms_norm_eps"])
        head_live = None
        if (
            getattr(self, "head_live_tokens_gating", False)
            and getattr(metadata, "live_counts", None) is not None
            and metadata.starts.numel() > 0
        ):
            active_per_row = (
                (stop - start)
                if logit_slice is not None
                else (metadata.sample_indices.numel() // metadata.starts.numel())
            )
            head_live = (metadata.live_counts[1:2] * active_per_row).to(torch.int32)
        if head_live is not None:
            return self.head(hidden, live_tokens=head_live), None, features
        return self.head(hidden), None, features

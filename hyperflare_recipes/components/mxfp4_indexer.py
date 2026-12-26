# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared MXFP4 sparse selection and hierarchical candidate sharing."""

from functools import partial
import inspect

import torch
from b12x.attention import dsa_indexer as dsa
from b12x.preparation import PreparedCall, require_prepared
from b12x.preparation.types import plan_from_handle

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tuning import declare, register_finalizer
from hyperflare_recipes.fixtures.mxfp4_indexer import acquire_inputs, benchmark_call


def _bind_accepts_param(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _callable_accepts_kwarg(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _is_strided_page_cache(cache: torch.Tensor | None) -> bool:
    return (
        cache is not None
        and cache.ndim == 2
        and int(cache.shape[0]) > 0
        and int(cache.stride(0)) != int(cache.shape[1])
    )


def supports_dsa_strided_kv_pages() -> bool:
    """Return True when installed b12x dsa_indexer supports strided interleaved KV slabs."""
    dsa_probe = getattr(dsa, "supports_interleaved_kv_pages", None)
    if callable(dsa_probe):
        return bool(dsa_probe())
    # Compatibility fallback for fork b12x builds (#285) that hardened strided interleaved KV
    # slabs with non-overlapping page validation before upstream flashinfer#491 added the
    # explicit supports_interleaved_kv_pages() probe.
    try:
        from b12x.attention.dsa_indexer import kernel as dsa_kernel

        return callable(getattr(dsa_kernel, "_validate_index_k_cache_non_overlapping", None))
    except ImportError:
        return False


def supports_wide_mxfp4_indexer() -> bool:
    """Return True when the installed b12x MXFP4 indexer supports 2048-row batches.

    Public ``request_ids`` binding on ``b12x.attention.dsa_indexer.bind`` landed
    after the partitioned MXFP4 merge barrier fix and eight-query tiling, so its
    presence guarantees 2048-row selector batches are safe on SM120.
    """
    return _bind_accepts_param(dsa.bind, "request_ids")


def supports_mxfp4_request_ids() -> bool:
    """Return True when public ``b12x.attention.dsa_indexer.bind`` accepts ``request_ids``."""
    return _bind_accepts_param(dsa.bind, "request_ids")


_COMPACT_CANDIDATE_BLOCKS = 2048
_EXPANDED_CANDIDATE_TOKENS = 16384
_COMPACT_CANDIDATE_BLOCK_SIZE = 8


def supports_mxfp4_query_start_loc() -> bool:
    """Return True when public ``b12x.attention.dsa_indexer`` accepts ``query_start_loc``."""
    return (
        _bind_accepts_param(dsa.bind, "query_start_loc")
        and _callable_accepts_kwarg(dsa.invocation_from_tensors, "query_start_loc")
    )


def supports_compact_block_candidates() -> bool:
    """Return True when installed b12x dsa_indexer supports compact 8-token candidate blocks."""
    probe = getattr(dsa, "supports_compact_block_candidates", None)
    if callable(probe):
        return bool(probe())
    return False


def mxfp4_candidate_buffer_width() -> int:
    """Return per-row int32 width for DeepSeek-V4.1 MXFP4 candidate scratch buffers."""
    return (
        _COMPACT_CANDIDATE_BLOCKS
        if supports_compact_block_candidates()
        else _EXPANDED_CANDIDATE_TOKENS
    )


def _resolve_candidate_block_size(
    *,
    candidates,
    candidates_out,
    candidate_block_size: int | None,
) -> int:
    has_candidates = candidates is not None or candidates_out is not None
    if candidate_block_size is None:
        if not has_candidates:
            return 1
        if candidates_out is not None:
            resolved = (
                _COMPACT_CANDIDATE_BLOCK_SIZE
                if int(candidates_out.shape[1]) == _COMPACT_CANDIDATE_BLOCKS
                else 1
            )
        else:
            resolved = (
                _COMPACT_CANDIDATE_BLOCK_SIZE
                if (
                    int(candidates.shape[1]) == _COMPACT_CANDIDATE_BLOCKS
                    and supports_compact_block_candidates()
                )
                else 1
            )
    else:
        resolved = int(candidate_block_size)
        if resolved not in (1, _COMPACT_CANDIDATE_BLOCK_SIZE):
            raise ValueError("candidate_block_size must be 1 or 8")
        if resolved == _COMPACT_CANDIDATE_BLOCK_SIZE and not has_candidates:
            raise ValueError(
                "compact block candidates require candidates or candidates_out"
            )
    if (
        resolved == _COMPACT_CANDIDATE_BLOCK_SIZE
        and not supports_compact_block_candidates()
    ):
        raise ValueError(
            "compact 8-token candidate blocks require a b12x build with compact block candidate support"
        )
    return resolved


def _validate_multiquery_metadata(query_rows, query_device, pages, *, request_ids=None, query_start_loc=None):
    if request_ids is not None and query_start_loc is not None:
        raise ValueError("request_ids and query_start_loc are mutually exclusive")
    if request_ids is not None:
        if pages.ndim != 2 or pages.shape[0] < 1:
            raise ValueError("request_ids requires a non-empty 2D page_table")
        if (request_ids.ndim != 1 or request_ids.shape[0] != query_rows
                or request_ids.dtype != torch.int32 or request_ids.device != query_device
                or not request_ids.is_contiguous()):
            raise ValueError("request_ids must be contiguous int32 [rows] on the query device")
    if query_start_loc is not None:
        if pages.ndim != 2 or pages.shape[0] < 1:
            raise ValueError("query_start_loc requires a non-empty 2D page_table")
        if (query_start_loc.ndim != 1 or query_start_loc.shape[0] != pages.shape[0] + 1
                or query_start_loc.dtype != torch.int32 or query_start_loc.device != query_device
                or not query_start_loc.is_contiguous()):
            raise ValueError("query_start_loc must be contiguous int32 [num_requests + 1] on the query device")


def _state_uses_multiquery(state) -> bool:
    return (
        getattr(state, "multiquery_dense", None) is not None
        or getattr(state, "multiquery_hierarchical", None) is not None
    )


@torch.library.custom_op("flare::index_quantize", mutates_args=("packed", "scales"))
def _quantize(query: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor, handle: int) -> None:
    dsa.quantize_q_mxfp4(plan_from_handle(handle), query, q_mxfp4=packed, q_scales=scales)


@_quantize.register_fake
def _quantize_fake(query, packed, scales, handle):
    pass


@torch.library.custom_op("flare::index_cache_write", mutates_args=("cache",))
def _write(keys: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor, handle: int) -> None:
    dsa.quantize_write_index_k_mxfp4(plan_from_handle(handle), keys, index_k_cache=cache, slot_mapping=slots)


@_write.register_fake
def _write_fake(keys, cache, slots, handle):
    pass


@torch.library.custom_op("flare::mxfp4_index", mutates_args=("output", "scratch", "candidates_out", "counts_out", "scores_out"))
def _select(query: torch.Tensor, scales: torch.Tensor, weights: torch.Tensor, cache: torch.Tensor,
            pages: torch.Tensor, lengths: torch.Tensor, active: torch.Tensor, output: torch.Tensor,
            scratch: torch.Tensor, candidates: torch.Tensor | None, counts: torch.Tensor | None,
            candidates_out: torch.Tensor | None, counts_out: torch.Tensor | None,
            request_ids: torch.Tensor | None, handle: int,
            query_start_loc: torch.Tensor | None = None,
            scores_out: torch.Tensor | None = None) -> None:
    plan = plan_from_handle(handle)
    if request_ids is not None and query_start_loc is not None:
        raise ValueError("request_ids and query_start_loc are mutually exclusive")
    score_kwargs = {"output_scores": scores_out} if scores_out is not None else {}
    if request_ids is not None:
        if not supports_mxfp4_request_ids():
            raise ValueError("request_ids requires public b12x dsa.bind request_ids support")
        state = require_prepared(plan, "attention.dsa_indexer", query.device)
        if not _state_uses_multiquery(state):
            raise RuntimeError(
                "request_ids binding requires a multiquery MXFP4 indexer state; "
                "bind caller-owned per-token pages with request_ids=None instead"
            )
        binding = dsa.bind(
            plan, scratch=scratch, q_mxfp4=query, q_scales=scales,
            query_weights=weights, index_k_cache=cache, page_table=pages,
            cache_lengths=lengths, active_width=active, output_indices=output,
            candidate_indices=candidates, candidate_lengths=counts,
            candidate_output=candidates_out, candidate_output_lengths=counts_out,
            request_ids=request_ids, **score_kwargs,
        )
        dsa.run(binding)
        return
    if query_start_loc is not None:
        if not supports_mxfp4_query_start_loc():
            raise ValueError("query_start_loc requires public b12x dsa.bind query_start_loc support")
        state = require_prepared(plan, "attention.dsa_indexer", query.device)
        if not _state_uses_multiquery(state):
            raise RuntimeError(
                "query_start_loc binding requires a multiquery MXFP4 indexer state; "
                "bind caller-owned per-token pages with query_start_loc=None instead"
            )
        binding = dsa.bind(
            plan, scratch=scratch, q_mxfp4=query, q_scales=scales,
            query_weights=weights, index_k_cache=cache, page_table=pages,
            cache_lengths=lengths, active_width=active, output_indices=output,
            candidate_indices=candidates, candidate_lengths=counts,
            candidate_output=candidates_out, candidate_output_lengths=counts_out,
            query_start_loc=query_start_loc, **score_kwargs,
        )
        dsa.run(binding)
        return
    binding = dsa.bind(plan, scratch=scratch, q_mxfp4=query, q_scales=scales,
        query_weights=weights, index_k_cache=cache, page_table=pages, cache_lengths=lengths,
        active_width=active, output_indices=output, candidate_indices=candidates, candidate_lengths=counts,
        candidate_output=candidates_out, candidate_output_lengths=counts_out, **score_kwargs)
    dsa.run(binding)


@_select.register_fake
def _select_fake(query, scales, weights, cache, pages, lengths, active, output, scratch,
                 candidates, counts, candidates_out, counts_out, request_ids, handle,
                 query_start_loc=None, scores_out=None):
    pass


class PreparedMXFP4Indexer:
    has_request_ids = False
    has_query_start_loc = False
    has_output_scores = False
    candidate_block_size = 1

    def __init__(self, query, weights, cache, pages, lengths, active, output, *, page_size,
                 session, name, workspace, candidates=None, counts=None, candidates_out=None, counts_out=None,
                 request_ids=None, query_start_loc=None, token_pages=None, buffers=None, examples=None,
                 mode="decode", output_scores=None, candidate_block_size=None):
        if request_ids is not None and query_start_loc is not None:
            raise ValueError("request_ids and query_start_loc are mutually exclusive")
        self.has_request_ids = request_ids is not None
        self.has_query_start_loc = query_start_loc is not None
        self.has_output_scores = output_scores is not None
        if output_scores is not None and (
            not isinstance(output_scores, torch.Tensor)
            or tuple(output_scores.shape) != (int(query.shape[0]), 512)
            or output_scores.dtype != torch.float32
            or output_scores.device != query.device
            or not output_scores.is_contiguous()
        ):
            raise ValueError("output_scores must be contiguous FP32 [rows, 512] on the query device")
        self.uses_multiquery = False
        self._device = query.device
        if request_ids is not None and not supports_mxfp4_request_ids():
            raise ValueError("request_ids requires public b12x dsa.bind request_ids support")
        if query_start_loc is not None and not supports_mxfp4_query_start_loc():
            raise ValueError("query_start_loc requires public b12x dsa.bind query_start_loc support")
        _validate_multiquery_metadata(
            query.shape[0], query.device, pages,
            request_ids=request_ids, query_start_loc=query_start_loc,
        )
        if token_pages is not None and (
            token_pages.ndim != 2
            or token_pages.shape != (query.shape[0], pages.shape[1])
            or token_pages.dtype != torch.int32
            or token_pages.device != query.device
        ):
            raise ValueError("token_pages must be int32 [rows, blocks] on the query device")
        self.token_pages = token_pages
        if _is_strided_page_cache(cache) and not supports_dsa_strided_kv_pages():
            raise ValueError(
                "strided index_k_cache views require a b12x build with strided interleaved KV slab support"
            )
        self.query, self.cache, self.output = query, cache, output
        # Each call quantizes the query into these before selecting, so a graph's `buffers` may hold them.
        packed, scales = (*query.shape[:-1], 64), (*query.shape[:-1], 4)
        if buffers is None:
            if examples is not None:
                self.packed = declaration_tensor(examples, "mxfp4_indexer.packed", packed, torch.uint8, query.device)
                self.scales = declaration_tensor(examples, "mxfp4_indexer.scales", scales, torch.uint8, query.device)
                self.scales.fill_(127)
            else:
                self.packed = torch.zeros(packed, dtype=torch.uint8, device=query.device)
                self.scales = torch.full(scales, 127, dtype=torch.uint8, device=query.device)
        else:
            self.packed = buffers.zeros(packed, torch.uint8)
            self.scales = buffers.full(scales, 127, torch.uint8)
        resolved_block_size = _resolve_candidate_block_size(
            candidates=candidates,
            candidates_out=candidates_out,
            candidate_block_size=candidate_block_size,
        )
        self.candidate_block_size = resolved_block_size
        caps_kwargs = {}
        if resolved_block_size != 1:
            caps_kwargs["candidate_block_size"] = resolved_block_size
        caps = dsa.Caps(
            device=query.device,
            num_q_heads=query.shape[1],
            max_q_rows=query.shape[0],
            max_page_table_width=pages.shape[1],
            topk=512,
            page_size=page_size,
            cache_format="mxfp4",
            mode=mode,
            max_candidates=(
                0 if candidates is None else int(candidates.shape[1]) * resolved_block_size
            ),
            candidate_topk_blocks=(
                0
                if candidates_out is None
                else (
                    int(candidates_out.shape[1])
                    if resolved_block_size == _COMPACT_CANDIDATE_BLOCK_SIZE
                    else int(candidates_out.shape[1]) // 8
                )
            ),
            **caps_kwargs,
        )
        self.arguments = dict(q_mxfp4=self.packed, q_scales=self.scales, query_weights=weights,
            index_k_cache=cache, page_table=pages, cache_lengths=lengths, active_width=active,
            output_indices=output, candidate_indices=candidates, candidate_lengths=counts,
            candidate_output=candidates_out, candidate_output_lengths=counts_out)
        if output_scores is not None:
            self.arguments["output_scores"] = output_scores
        if request_ids is not None:
            self.arguments["request_ids"] = request_ids
        if query_start_loc is not None:
            self.arguments["query_start_loc"] = query_start_loc
        self.plan = dsa.plan(caps, invocation=dsa.invocation_from_tensors(caps, **self.arguments))
        self.workspace = workspace

        declaration = self.arguments

        def prepare(state):
            scratch = planned_scratch(state.layout.scratch_specs(), workspace)
            inputs = acquire_inputs(state, declaration, session)
            arguments = inputs.bind_arguments(state)
            binding = state.bind(scratch=scratch, **arguments)
            def run():
                state.quantize_query(inputs.query, q_mxfp4=arguments["q_mxfp4"], q_scales=arguments["q_scales"])
                state.run(binding)
            return PreparedCall(run=run, owners=prime_owners(workspace, inputs, scratch, binding))

        declare(session, (self.plan.request(name=name, prepare_call=prepare,
            benchmark_call=partial(benchmark_call, arguments=declaration, session=session, workspace=workspace)),))
        register_finalizer(session, self.rebind, workspace=workspace)

    def _resolve_multiquery(self) -> bool:
        if not (self.has_request_ids or getattr(self, "has_query_start_loc", False)):
            return False
        state = require_prepared(self.plan, "attention.dsa_indexer", self._device)
        return _state_uses_multiquery(state)

    def rebind(self):
        self.scratch = planned_scratch(self.plan.scratch_specs(), self.workspace)
        self.uses_multiquery = self._resolve_multiquery()

    def write_keys(self, keys, slots):
        _write(keys, self.cache, slots, self.plan.handle)

    def functional(self, *, session):
        self.layouts = {key: None if value is None else (tuple(value.shape), tuple(value.stride()), value.dtype)
                       for key, value in self.arguments.items()
                       if key in ("q_mxfp4", "q_scales", "output_indices", "output_scores", "candidate_output", "candidate_output_lengths")}
        register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self):
        self.uses_multiquery = self._resolve_multiquery()
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        self.query = self.output = self.packed = self.scales = self.arguments = self.workspace = self.scratch = None
        self.token_pages = None

    def __call__(self, query=None, weights=None, pages=None, lengths=None, active=None, *,
                 candidates=None, counts=None, quantized=None, request_ids=None,
                 query_start_loc=None, token_pages=None, candidates_out=None, counts_out=None):
        if request_ids is not None and query_start_loc is not None:
            raise ValueError("request_ids and query_start_loc are mutually exclusive")
        if (candidates_out is None) != (counts_out is None):
            raise ValueError("candidates_out and counts_out must be provided together")
        if candidates_out is not None:
            if self.arguments is not None:
                raise ValueError("candidate output overrides require a functional indexer")
            for name, tensor in (("candidate_output", candidates_out), ("candidate_output_lengths", counts_out)):
                if (tensor.device != self._device
                        or (tuple(tensor.shape), tensor.stride(), tensor.dtype) != self.layouts[name]):
                    raise ValueError(f"{name} must match the prepared layout and device")
        has_qstart = getattr(self, "has_query_start_loc", False)
        if self.arguments is None:
            if not self.has_request_ids and request_ids is not None:
                raise ValueError("indexer request_ids must match the prepared contract")
            if not has_qstart and query_start_loc is not None:
                raise ValueError("indexer query_start_loc must match the prepared contract")
            active_request_ids = None
            active_query_start_loc = None
            query_device = query.device if query is not None else quantized[0].device
            if self.uses_multiquery:
                query_rows = query.shape[0] if query is not None else self.layouts["q_mxfp4"][0][0]
                if self.has_request_ids:
                    if request_ids is None:
                        raise ValueError("indexer request_ids must match the prepared contract")
                    _validate_multiquery_metadata(query_rows, query_device, pages, request_ids=request_ids)
                    active_pages, active_request_ids = pages, request_ids
                else:
                    if query_start_loc is None:
                        raise ValueError("indexer query_start_loc must match the prepared contract")
                    _validate_multiquery_metadata(query_rows, query_device, pages, query_start_loc=query_start_loc)
                    active_pages, active_query_start_loc = pages, query_start_loc
            elif request_ids is not None or query_start_loc is not None:
                if token_pages is not None:
                    active_pages = token_pages
                elif pages.shape[0] == 1:
                    active_pages = pages
                else:
                    raise ValueError(
                        "non-multiquery MXFP4 indexer requires caller-owned per-token pages "
                        "(pass token_pages or pages=token_page_table with request_ids=None and query_start_loc=None)"
                    )
            else:
                active_pages = pages
            def allocate(name):
                layout = self.layouts[name]
                if layout is None:
                    return None
                return torch.empty_strided(layout[0], layout[1], dtype=layout[2], device=query_device)
            if quantized is None:
                packed, scales = allocate("q_mxfp4"), allocate("q_scales")
                _quantize(query, packed, scales, self.plan.handle)
            else:
                packed, scales = quantized
            output = allocate("output_indices")
            scores_out = allocate("output_scores") if self.has_output_scores else None
            if candidates_out is None:
                candidates_out = allocate("candidate_output")
                counts_out = allocate("candidate_output_lengths")
            scratch, = (torch.empty(shape, dtype=dtype, device=query_device) for shape, dtype in self.scratch_layout)
            _select(packed, scales, weights, self.cache, active_pages, lengths, active, output, scratch,
                    candidates, counts, candidates_out, counts_out, active_request_ids, self.plan.handle,
                    active_query_start_loc, scores_out)
            if self.has_output_scores:
                return (output, scores_out) if candidates_out is None else (output, candidates_out, counts_out, scores_out)
            return output if candidates_out is None else (output, candidates_out, counts_out)
        _quantize(self.query, self.packed, self.scales, self.plan.handle)
        a = self.arguments
        if (self.has_request_ids or has_qstart) and not self.uses_multiquery:
            eager_pages = self.token_pages if self.token_pages is not None else a["page_table"]
            if eager_pages.shape[0] not in (1, self.query.shape[0]):
                raise ValueError("non-multiquery eager MXFP4 indexer requires token_pages or broadcast page_table")
            eager_request_ids = None
            eager_query_start_loc = None
        else:
            eager_pages = a["page_table"]
            eager_request_ids = a.get("request_ids")
            eager_query_start_loc = a.get("query_start_loc")
        eager_scores = a.get("output_scores")
        _select(self.packed, self.scales, a["query_weights"], self.cache, eager_pages,
            a["cache_lengths"], a["active_width"], self.output, self.scratch,
            a["candidate_indices"], a["candidate_lengths"], a["candidate_output"],
            a["candidate_output_lengths"], eager_request_ids, self.plan.handle,
            eager_query_start_loc, eager_scores)
        return (self.output, eager_scores) if eager_scores is not None else self.output

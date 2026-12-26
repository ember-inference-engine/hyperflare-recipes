# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib attribution for persistent graph-unreferenced plan rows.

The export plan reports a few persistent allocations with zero direct graph
references.  Their addresses are not names, so source attribution must use
exact storage geometry and byte arithmetic rather than a nearest-size guess.
This module keeps the recipes-side owner catalog in one stdlib-only place so
offline export audits can:

* match rows that carry an explicit ``shape`` and ``dtype`` against exact
  declaration templates;
* match allocation-only rows (for example B12x IPC slabs) from explicit
  geometry context;
* report ``ambiguous`` instead of choosing the first same-size candidate.

Every catalog entry records a source ``file::symbol`` and a proof expression.
The catalog deliberately includes known same-byte collisions (for example a
4096-row BF16 hidden/embedding/output shared shape), because those collisions
are the cases where size-only attribution is provably unsafe.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MIB = 1 << 20

_DTYPE_ITEMSIZE = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "int16": 2,
    "uint16": 2,
    "float16": 2,
    "bfloat16": 2,
    "int32": 4,
    "uint32": 4,
    "float32": 4,
    "int64": 8,
    "uint64": 8,
    "float64": 8,
}

_DTYPE_ALIASES = {
    "torch.uint8": "uint8",
    "torch.int8": "int8",
    "torch.int16": "int16",
    "torch.int32": "int32",
    "torch.int64": "int64",
    "torch.uint32": "uint32",
    "torch.uint64": "uint64",
    "torch.float16": "float16",
    "torch.float32": "float32",
    "torch.float64": "float64",
    "torch.bfloat16": "bfloat16",
    "torch.bool": "bool",
    "torch.float8_e4m3fn": "float8_e4m3fn",
    "torch.float8_e5m2": "float8_e5m2",
    "fp8_e4m3fn": "float8_e4m3fn",
    "fp8_e5m2": "float8_e5m2",
}


def normalize_dtype(dtype: Any) -> str | None:
    """Return the canonical dtype name for a string or torch-like object."""
    if dtype is None:
        return None
    text = str(dtype)
    if text.startswith("torch."):
        text = text[len("torch."):]
    if text.endswith(")"):
        # A caller may pass str(torch.int32) style repr from a memory report.
        text = text.rstrip(")")
    text = _DTYPE_ALIASES.get(text, text)
    return text if text in _DTYPE_ITEMSIZE else None


def dtype_itemsize(dtype: Any) -> int:
    name = normalize_dtype(dtype)
    if name is None:
        raise ValueError(f"unsupported dtype {dtype!r}")
    return _DTYPE_ITEMSIZE[name]


def _product_shape(shape: Sequence[int]) -> int:
    return math.prod(int(dim) for dim in shape)


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def _shape_int_tuple(shape: Any) -> tuple[int, ...] | None:
    if shape is None or isinstance(shape, (str, bytes)):
        return None
    try:
        result = tuple(int(dim) for dim in shape)
    except (TypeError, ValueError):
        return None
    if any(dim < 0 for dim in result):
        return None
    return result


@dataclass(frozen=True)
class OwnerTemplate:
    """One exact persistent-owner geometry candidate."""

    owner: str
    source: str
    policy: str
    dtype: str | None = None
    shape_rule: str | None = None
    context_keys: tuple[str, ...] = ()
    proof: str = ""

    def matches_shape(self, shape: tuple[int, ...], dtype: str) -> bool:
        if self.shape_rule is None or self.dtype is None or dtype != self.dtype:
            return False
        return _match_shape_rule(self.shape_rule, shape)

    def bytes_from_shape(self, shape: tuple[int, ...]) -> int | None:
        if self.shape_rule is None or self.dtype is None:
            return None
        if not _match_shape_rule(self.shape_rule, shape):
            return None
        return _product_shape(shape) * _DTYPE_ITEMSIZE[self.dtype]

    def bytes_from_context(self, context: Mapping[str, Any]) -> int | None:
        return _match_context_rule(self.owner, self.shape_rule, context)


def _match_shape_rule(rule: str, shape: tuple[int, ...]) -> bool:
    if any(dim < 0 for dim in shape):
        return False
    if rule == "rows_16384":
        return len(shape) == 2 and shape[1] == 16384
    if rule == "rows_1792":
        return len(shape) == 2 and shape[1] == 1792
    if rule == "rows_5120":
        return len(shape) == 2 and shape[1] == 5120
    if rule == "rows_4_5120":
        return len(shape) == 3 and shape[1:] == (4, 5120)
    if rule == "rows_1280":
        return len(shape) == 2 and shape[1] == 1280
    if rule == "rows_512":
        return len(shape) == 2 and shape[1] == 512
    if rule == "rows_heads_512":
        return len(shape) == 3 and shape[2] == 512 and shape[1] > 0
    if rule == "rows_32_128":
        return len(shape) == 3 and shape[1:] == (32, 128)
    if rule == "rows_32":
        return len(shape) == 2 and shape[1] == 32
    if rule == "indexer_packed":
        return len(shape) == 3 and shape[2] == 64 and shape[1] > 0
    if rule == "indexer_scales":
        return len(shape) == 3 and shape[2] == 4 and shape[1] > 0
    if rule == "ep_values":
        return len(shape) == 2 and shape[1] > 0 and shape[1] % 128 == 0
    if rule == "ep_scales":
        return len(shape) == 2 and 0 < shape[1] <= 512 and shape[1] % 4 == 0
    if rule == "ep_topk":
        return len(shape) == 2 and shape[0] > 0 and 0 < shape[1] <= 16
    if rule == "window_cache":
        return len(shape) == 2 and shape[0] in (1, 2, 4, 8, 16, 32, 64, 128, 256)
    return False


def _int_context(context: Mapping[str, Any], *names: str) -> int | None:
    for name in names:
        if name in context:
            value = context[name]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                return None
            return value
    return None


def _ep_slab_context_bytes(context: Mapping[str, Any]) -> int | None:
    world = _int_context(context, "world_size", "ep_world_size")
    local = _int_context(context, "max_local_tokens")
    hidden = _int_context(context, "hidden_size")
    topk = _int_context(context, "topk")
    if None in (world, local, hidden, topk):
        return None
    codec = str(context.get("dispatch_codec", "mxfp8"))
    combine = str(context.get("combine_codec", "bf16"))
    banks = context.get("num_banks", 2)
    if not isinstance(banks, int) or banks <= 0:
        return None
    if codec == "mxfp8":
        d_val, d_sc = hidden, _align_up(hidden // 32, 16)
    elif codec == "mxfp4":
        d_val, d_sc = hidden // 2, _align_up(hidden // 32, 16)
    elif codec == "bf16":
        d_val, d_sc = hidden * 2, 0
    else:
        return None
    r_words = _align_up(topk, 4)
    d_rec = _align_up(d_val + d_sc + r_words * 4, 16)
    if combine == "mxfp8":
        c_val, c_sc = hidden, _align_up(hidden // 32, 16)
    elif combine == "mxfp4":
        c_val, c_sc = hidden // 2, _align_up(hidden // 32, 16)
    elif combine == "bf16":
        c_val, c_sc = hidden * 2, 0
    else:
        return None
    c_rec = _align_up(c_val + c_sc, 16)
    dispatch = _align_up(world * local * d_rec, 256)
    combine_bytes = _align_up(world * local * c_rec, 256)
    flags = _align_up(2 * world * 8, 256)
    bank_stride = dispatch + combine_bytes + world * 8 + flags
    return banks * bank_stride


def _match_context_rule(
    owner: str, shape_rule: str | None, context: Mapping[str, Any]
) -> int | None:
    hidden = _int_context(context, "hidden_size")
    rows = _int_context(context, "rows", "tokens", "capacity")
    if owner == "b12x.ep_ipc_slab":
        return _ep_slab_context_bytes(context)
    if hidden is None:
        return None
    if owner == "attention.candidates":
        if rows is None:
            rows = _int_context(context, "candidate_tokens")
        return None if rows is None else rows * 16384 * 4
    if owner == "attention.projected":
        return None if rows is None else rows * 1792 * 2
    if owner in ("attention.query", "attention.attended"):
        heads = _int_context(context, "heads", "local_heads")
        return None if (rows is None or heads is None) else rows * heads * 512 * 2
    if owner in ("attention.output", "scratch.embedding", "scratch.residual",
                 "dspark.context.projected", "dspark.context.main"):
        return None if rows is None else rows * hidden * 2
    if owner in ("scratch.engram_residual", "draft.engram_residual"):
        return None if rows is None else rows * 4 * hidden * 2
    if owner == "batch.candidates_out":
        return None if rows is None else rows * hidden * 2
    world = _int_context(context, "world_size")
    local = _int_context(context, "max_local_tokens")
    max_ep = None if (world is None or local is None) else world * local
    if owner == "b12x.ep_values":
        return None if max_ep is None else max_ep * hidden
    if owner == "b12x.ep_scales":
        return None if max_ep is None else max_ep * (hidden // 32)
    if owner == "b12x.ep_topk_tensor":
        topk = _int_context(context, "topk")
        return None if (max_ep is None or topk is None) else max_ep * topk * 4
    if owner in ("mxfp4_csf.scale_scratch.w13", "mxfp4_csf.scale_scratch.w2"):
        count = _int_context(context, "experts", "count")
        local = _int_context(context, "local_intermediate", "intermediate_per_rank")
        if count is None or local is None:
            return None
        if owner.endswith(".w13"):
            return count * (hidden // 32) * (2 * local)
        return count * (local // 32) * hidden
    if shape_rule is not None:
        return None
    return None


def _templates() -> tuple[OwnerTemplate, ...]:
    return (
        OwnerTemplate(
            "attention.candidates",
            "hyperflare_recipes/recipes/deepseek41/attention.py::AttentionScratch.declaration_specs",
            "declaration",
            dtype="int32",
            shape_rule="rows_16384",
            context_keys=("rows", "hidden_size"),
            proof="rows * 16384 * 4 bytes; 2272 rows = 148,897,792 B = 142.00 MiB",
        ),
        OwnerTemplate(
            "attention.projected",
            "hyperflare_recipes/recipes/deepseek41/attention.py::AttentionScratch.declaration_specs",
            "declaration",
            dtype="bfloat16",
            shape_rule="rows_1792",
            context_keys=("rows", "hidden_size"),
            proof="rows * 1792 * 2 bytes; 4096 rows = 14,680,064 B = 14.00 MiB",
        ),
        OwnerTemplate(
            "attention.attended",
            "hyperflare_recipes/recipes/deepseek41/attention.py::AttentionScratch.declaration_specs",
            "declaration",
            dtype="bfloat16",
            shape_rule="rows_heads_512",
            context_keys=("rows", "heads"),
            proof="rows * local_heads * 512 * 2 bytes",
        ),
        OwnerTemplate(
            "attention.query",
            "hyperflare_recipes/recipes/deepseek41/attention.py::AttentionScratch.declaration_specs",
            "declaration",
            dtype="bfloat16",
            shape_rule="rows_heads_512",
            context_keys=("rows", "heads"),
            proof="rows * local_heads * 512 * 2 bytes",
        ),
        OwnerTemplate(
            "attention.output",
            "hyperflare_recipes/recipes/deepseek41/attention.py::AttentionScratch.declaration_specs",
            "declaration",
            dtype="bfloat16",
            shape_rule="rows_5120",
            context_keys=("rows", "hidden_size"),
            proof="rows * hidden * 2 bytes; same 4096x5120 shape as scratch.embedding/residual",
        ),
        OwnerTemplate(
            "scratch.embedding",
            "hyperflare_recipes/recipes/deepseek41/decoder.py::Scratch.allocate",
            "declaration",
            dtype="bfloat16",
            shape_rule="rows_5120",
            context_keys=("rows", "hidden_size"),
            proof="rows * hidden * 2 bytes; collides with attention.output/residual at fixed rows",
        ),
        OwnerTemplate(
            "scratch.residual",
            "hyperflare_recipes/recipes/deepseek41/decoder.py::Scratch.allocate",
            "declaration",
            dtype="bfloat16",
            shape_rule="rows_4_5120",
            context_keys=("rows", "hidden_size"),
            proof="rows * 4 * hidden * 2 bytes",
        ),
        OwnerTemplate(
            "scratch.engram_residual",
            "hyperflare_recipes/recipes/deepseek41/decoder.py::Scratch.allocate",
            "declaration",
            dtype="bfloat16",
            shape_rule="rows_4_5120",
            context_keys=("rows", "hidden_size"),
            proof="rows * 4 * hidden * 2 bytes; aliases residual when include_engram is false",
        ),
        OwnerTemplate(
            "draft.engram_residual",
            "hyperflare_recipes/recipes/deepseek41/decoder.py::DraftScratch.allocate",
            "declaration",
            dtype="bfloat16",
            shape_rule="rows_4_5120",
            context_keys=("rows", "hidden_size"),
            proof="DraftScratch inherited Engram residual before B6-8 include_engram=False",
        ),
        OwnerTemplate(
            "scratch.hidden",
            "hyperflare_recipes/recipes/deepseek41/decoder.py::Scratch.allocate",
            "declaration",
            dtype="bfloat16",
            shape_rule="rows_5120",
            context_keys=("rows", "hidden_size"),
            proof="samples * hidden * 2 bytes; declaration-only target-head buffer",
        ),
        OwnerTemplate(
            "dspark.context.projected",
            "hyperflare_recipes/components/dspark_scratch_layout.py::CONTEXT_PROJECTED_ROLE",
            "declaration",
            dtype="bfloat16",
            shape_rule="rows_5120",
            context_keys=("rows", "hidden_size"),
            proof="draft context rows * hidden * 2 bytes",
        ),
        OwnerTemplate(
            "dspark.context.main",
            "hyperflare_recipes/components/dspark_scratch_layout.py::CONTEXT_MAIN_ROLE",
            "declaration",
            dtype="bfloat16",
            shape_rule="rows_5120",
            context_keys=("rows", "hidden_size"),
            proof="draft context rows * hidden * 2 bytes",
        ),
        OwnerTemplate(
            "mxfp4_indexer.packed",
            "hyperflare_recipes/recipes/deepseek41/bootstrap.py::_preseed_decoder_suffix_examples",
            "declaration",
            dtype="uint8",
            shape_rule="indexer_packed",
            proof="rows * index_n_heads * 64 bytes",
        ),
        OwnerTemplate(
            "mxfp4_indexer.scales",
            "hyperflare_recipes/recipes/deepseek41/bootstrap.py::_preseed_decoder_suffix_examples",
            "declaration",
            dtype="uint8",
            shape_rule="indexer_scales",
            proof="rows * index_n_heads * 4 bytes",
        ),
        OwnerTemplate(
            "attention.index_query",
            "hyperflare_recipes/recipes/deepseek41/attention.py::AttentionScratch.declaration_specs",
            "declaration",
            dtype="bfloat16",
            shape_rule="rows_32_128",
            proof="rows * 32 * 128 * 2 bytes",
        ),
        OwnerTemplate(
            "attention.index_weights",
            "hyperflare_recipes/recipes/deepseek41/attention.py::AttentionScratch.declaration_specs",
            "declaration",
            dtype="bfloat16",
            shape_rule="rows_32",
            proof="rows * 32 * 2 bytes",
        ),
        OwnerTemplate(
            "attention.window_cache",
            "hyperflare_recipes/recipes/deepseek41/attention.py::PreparedMLA.__init__",
            "declaration",
            dtype="uint8",
            shape_rule="window_cache",
            proof="rows * window_page_size * 528 bytes; preseeded as (1, bytes)",
        ),
        OwnerTemplate(
            "mxfp4_csf.scale_scratch.w13",
            "hyperflare_recipes/components/weights.py::load_mxfp4_csf_experts",
            "persistent_scratch",
            dtype="uint8",
            shape_rule=None,
            context_keys=("experts", "hidden_size", "local_intermediate"),
            proof="count * (hidden/32) * (2*local) bytes; shared target+draft after B6-7",
        ),
        OwnerTemplate(
            "mxfp4_csf.scale_scratch.w2",
            "hyperflare_recipes/components/weights.py::load_mxfp4_csf_experts",
            "persistent_scratch",
            dtype="uint8",
            shape_rule=None,
            context_keys=("experts", "hidden_size", "local_intermediate"),
            proof="count * (local/32) * hidden bytes; shared target+draft after B6-7",
        ),
        OwnerTemplate(
            "b12x.ep_values",
            "/ref/flashinfer-lil/flashinfer/experimental/b12x/comm/pcie/pcie_ep_a2a.py::_init_runtime_tensors",
            "runtime_owned_zero",
            dtype="float8_e4m3fn",
            shape_rule="ep_values",
            context_keys=("world_size", "max_local_tokens", "hidden_size"),
            proof="(world * max_local_tokens) * hidden bytes = 20.00 MiB at DP4/C1024/hidden5120",
        ),
        OwnerTemplate(
            "b12x.ep_scales",
            "/ref/flashinfer-lil/flashinfer/experimental/b12x/comm/pcie/pcie_ep_a2a.py::_init_runtime_tensors",
            "runtime_owned_zero",
            dtype="uint8",
            shape_rule="ep_scales",
            context_keys=("world_size", "max_local_tokens", "hidden_size"),
            proof="(world * max_local_tokens) * (hidden/32) bytes = 0.625 MiB at DP4/C1024/hidden5120",
        ),
        OwnerTemplate(
            "b12x.ep_topk_tensor",
            "/ref/flashinfer-lil/flashinfer/experimental/b12x/comm/pcie/pcie_ep_a2a.py::_init_runtime_tensors",
            "runtime_owned_zero",
            dtype="int32",
            shape_rule="ep_topk",
            context_keys=("world_size", "max_local_tokens", "topk"),
            proof="(world * max_local_tokens) * topk * 4 bytes; ids are int32, weights are float32",
        ),
        OwnerTemplate(
            "b12x.ep_ipc_slab",
            "/ref/flashinfer-lil/flashinfer/experimental/b12x/comm/pcie/_ep_a2a_cute.py::EpSlabLayout.build",
            "runtime_ipc_slab",
            shape_rule=None,
            context_keys=(
                "world_size",
                "max_local_tokens",
                "hidden_size",
                "topk",
                "dispatch_codec",
                "combine_codec",
                "num_banks",
            ),
            proof=(
                "num_banks * (align256(world*local*d_rec) + align256(world*local*c_rec)"
                " + world*8 + align256(2*world*8)); DP4/C1024/topk6/mxfp8/bf16/2banks ="
                " 121.5005 MiB"
            ),
        ),
    )


CATALOG: tuple[OwnerTemplate, ...] = _templates()


def _field(row: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in row:
            return row[name]
    return None


def _row_bytes(row: Mapping[str, Any]) -> int | None:
    value = _field(row, "bytes", "nbytes", "size_bytes")
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    return None


def _row_refs(row: Mapping[str, Any]) -> int | None:
    value = _field(row, "direct_refs", "refs", "graph_refs")
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    return None


@dataclass(frozen=True)
class CandidateMatch:
    owner: str
    source: str
    policy: str
    evidence: tuple[str, ...]
    proof: str


@dataclass(frozen=True)
class RowAttribution:
    name: str
    nbytes: int | None
    status: str
    candidates: tuple[CandidateMatch, ...]
    notes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bytes": self.nbytes,
            "mib": None if self.nbytes is None else round(self.nbytes / MIB, 6),
            "status": self.status,
            "candidates": [
                {
                    "owner": item.owner,
                    "source": item.source,
                    "policy": item.policy,
                    "evidence": list(item.evidence),
                    "proof": item.proof,
                }
                for item in self.candidates
            ],
            "notes": list(self.notes),
        }


def attribute_unreferenced_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    context: Mapping[str, Any] | None = None,
    catalog: Sequence[OwnerTemplate] = CATALOG,
    only_zero_ref: bool = True,
) -> tuple[RowAttribution, ...]:
    """Attribute plan rows against ``catalog`` using exact shape/dtype/bytes math.

    Rows with a known nonzero direct-reference count are skipped when
    ``only_zero_ref`` is true.  A row is ``matched`` only when exactly one
    catalog candidate agrees with its exact bytes and either its shape+dtype or
    the supplied geometry context.  Multiple agree => ``ambiguous``; none =>
    ``unmatched``.  Missing row bytes never match.
    """
    ctx = {} if context is None else context
    results = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"row {index} must be a mapping, got {type(row).__name__}")
        refs = _row_refs(row)
        if only_zero_ref and refs is not None and refs != 0:
            continue
        name = str(_field(row, "name", "id", "address", "ptr") or f"row[{index}]")
        nbytes = _row_bytes(row)
        shape = _shape_int_tuple(_field(row, "shape", "dims"))
        raw_dtype = _field(row, "dtype", "type")
        dtype = normalize_dtype(raw_dtype)
        notes: list[str] = []
        if nbytes is None:
            results.append(
                RowAttribution(name, None, "unmatched", (), ("missing_or_invalid_byte_count",))
            )
            continue
        if raw_dtype is not None and dtype is None:
            notes.append(f"unrecognized_dtype:{raw_dtype!r}")
        if shape is not None and dtype is not None:
            computed = _product_shape(shape) * _DTYPE_ITEMSIZE[dtype]
            if computed != nbytes:
                notes.append(f"shape_dtype_bytes_mismatch:shape={computed},row={nbytes}")
        matches: dict[str, CandidateMatch] = {}
        for template in catalog:
            evidence: list[str] = []
            if shape is not None and dtype is not None and template.matches_shape(shape, dtype):
                expected = template.bytes_from_shape(shape)
                if expected == nbytes:
                    evidence.append(f"shape={shape},dtype={dtype}")
            expected_context = template.bytes_from_context(ctx)
            if expected_context == nbytes:
                evidence.append("context_bytes")
            if evidence:
                existing = matches.get(template.owner)
                merged = evidence if existing is None else sorted(set(existing.evidence) | set(evidence))
                matches[template.owner] = CandidateMatch(
                    template.owner,
                    template.source,
                    template.policy,
                    tuple(merged),
                    template.proof,
                )
        ordered = tuple(matches[key] for key in sorted(matches))
        if len(ordered) == 1:
            status = "matched"
        elif ordered:
            status = "ambiguous"
            notes.append("multiple_exact_owner_candidates")
        else:
            status = "unmatched"
        results.append(RowAttribution(name, nbytes, status, ordered, tuple(notes)))
    return tuple(results)


def summarize(attributions: Sequence[RowAttribution]) -> dict[str, Any]:
    counts = {"matched": 0, "ambiguous": 0, "unmatched": 0}
    for item in attributions:
        counts[item.status] = counts.get(item.status, 0) + 1
    return {
        "rows": len(attributions),
        "counts": counts,
        "matched_bytes": sum(item.nbytes or 0 for item in attributions if item.status == "matched"),
        "ambiguous_bytes": sum(
            item.nbytes or 0 for item in attributions if item.status == "ambiguous"
        ),
        "unmatched_bytes": sum(
            item.nbytes or 0 for item in attributions if item.status == "unmatched"
        ),
        "attributions": [item.as_dict() for item in attributions],
    }


def _load_input(path: str) -> tuple[Sequence[Mapping[str, Any]], Mapping[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return payload, {}
    if not isinstance(payload, Mapping):
        raise ValueError("input JSON must be a list of rows or an object with 'rows'")
    rows = payload.get("rows", [])
    context = payload.get("context", {})
    if not isinstance(rows, list) or not isinstance(context, Mapping):
        raise ValueError("input JSON 'rows' must be a list and 'context' a mapping")
    if any(not isinstance(row, Mapping) for row in rows):
        raise ValueError("every input row must be a JSON object")
    return rows, context


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exact byte/shape attribution for zero-direct-ref persistent plan rows"
    )
    parser.add_argument("input", help="JSON list of rows or object with rows/context")
    parser.add_argument(
        "--include-referenced",
        action="store_true",
        help="also classify rows whose direct_refs field is nonzero",
    )
    parser.add_argument(
        "--require-matched",
        action="store_true",
        help="exit 1 if any row is ambiguous or unmatched",
    )
    args = parser.parse_args(argv)
    rows, context = _load_input(args.input)
    summary = summarize(
        attribute_unreferenced_rows(
            rows, context=context, only_zero_ref=not args.include_referenced
        )
    )
    json.dump(summary, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    if args.require_matched and (
        summary["counts"]["ambiguous"] or summary["counts"]["unmatched"]
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

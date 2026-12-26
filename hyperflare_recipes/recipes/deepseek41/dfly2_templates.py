# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib layout and view packing for DFly2 preparation-only templates.

DFly2 draft and correction construction allocate BF16 source/output templates that
are only consumed by preparation and tuning; served forwards allocate fresh outputs
through the functional preparation wrappers. Packing those templates as disjoint
views of the existing live ``scratch.local_logits`` tensor removes the duplicate
preparation-time allocations without changing any runtime graph operand or shape.
This module keeps the geometry arithmetic and packing checks importable without
torch so the layout can be tested in pure-stdlib cells.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType

TEMPLATE_ALIGNMENT_ELEMENTS = 128

# Declaration-example roles introduced for DFly2 by B6-19/PR #151. The 16 BF16
# roles are satisfied by packed views when ``scratch.local_logits`` is large
# enough; the 7 remaining int/float/page-table roles stay with shared
# declarations and are intentionally absent from the packed layout.
DECLARATION_ROLE_BY_PACKED_ROLE = MappingProxyType({
    "slot0_tpl": "dfly2.draft.slot0_hidden",
    "last_hidden_tpl": "dfly2.draft.last_hidden",
    "mf_in_tpl": "dfly2.draft.mtp_fusion_input",
    "mf_out_tpl": "dfly2.draft.mtp_fusion_output",
    "h_norm_tpl": "dfly2.draft.h_norm",
    "h_proj_tpl": "dfly2.draft.h_proj",
    "emb_tpl": "dfly2.correction.embedding",
    "enorm_tpl": "dfly2.correction.embedding_norm",
    "eproj_tpl": "dfly2.correction.e_proj",
    "swiglu_tpl": "dfly2.correction.swiglu",
    "qlow_tpl": "dfly2.correction.q_low",
    "q_tpl": "dfly2.correction.q",
    "out_tpl": "dfly2.correction.attn_out",
    "partial_tpl": "dfly2.correction.mlp_partial",
    "reduced_tpl": "dfly2.correction.reduced",
    "local_logits_tpl": "dfly2.correction.local_logits",
})
SMALL_DECLARATION_ROLES = (
    "dfly2.correction.tokens",
    "dfly2.correction.window_indices",
    "dfly2.correction.window_lengths",
    "dfly2.correction.index_indices",
    "dfly2.correction.index_lengths",
    "dfly2.correction.page_table",
    "dfly2.correction.angles",
)


def declaration_role_for_template(packed_role: str) -> str:
    """Return the PR #151 declaration role served by a packed BF16 template."""
    try:
        return DECLARATION_ROLE_BY_PACKED_ROLE[packed_role]
    except KeyError as exc:
        raise ValueError(f"unknown packed DFly2 template role {packed_role!r}") from exc


@dataclass(frozen=True)
class Dfly2PrepTemplatePlan:
    offsets: dict[str, int]
    shapes: dict[str, tuple[int, ...]]
    required_elements: int
    available_elements: int
    alignment_elements: int

    @property
    def packed(self) -> bool:
        return self.required_elements <= self.available_elements

    def saved_bytes(self, dtype_itemsize: int = 2) -> int:
        if type(dtype_itemsize) is not int or dtype_itemsize <= 0:
            raise ValueError(f"dtype_itemsize must be a positive integer, got {dtype_itemsize!r}")
        return self.required_elements * dtype_itemsize if self.packed else 0


@dataclass(frozen=True)
class Dfly2PrepTemplateSpec:
    batch: int
    tokens: int
    hidden_size: int
    fused_rows: int
    local_corr_inter: int
    q_lora_rank: int
    local_heads: int
    head_dim: int
    local_vocab: int
    available_elements: int


def _positive_int(name: str, value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _nonnegative_int(name: str, value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return value


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def plan_dfly2_prep_templates(
    *,
    batch: int,
    tokens: int,
    hidden_size: int,
    fused_rows: int,
    local_corr_inter: int,
    q_lora_rank: int,
    local_heads: int,
    head_dim: int,
    local_vocab: int,
    available_elements: int,
    alignment_elements: int = TEMPLATE_ALIGNMENT_ELEMENTS,
) -> Dfly2PrepTemplatePlan:
    """Return aligned disjoint offsets for all DFly2 BF16 preparation templates."""
    batch = _positive_int("batch", batch)
    tokens = _positive_int("tokens", tokens)
    hidden_size = _positive_int("hidden_size", hidden_size)
    fused_rows = _positive_int("fused_rows", fused_rows)
    local_corr_inter = _positive_int("local_corr_inter", local_corr_inter)
    q_lora_rank = _positive_int("q_lora_rank", q_lora_rank)
    local_heads = _positive_int("local_heads", local_heads)
    head_dim = _positive_int("head_dim", head_dim)
    local_vocab = _positive_int("local_vocab", local_vocab)
    available_elements = _nonnegative_int("available_elements", available_elements)
    alignment_elements = _positive_int("alignment_elements", alignment_elements)
    shapes = {
        # PreparedDFly2Draft slot-0 fusion and pre-loop correction templates.
        "slot0_tpl": (batch, hidden_size),
        "last_hidden_tpl": (batch, hidden_size),
        "mf_in_tpl": (batch, 2 * hidden_size),
        "mf_out_tpl": (batch, hidden_size),
        "h_norm_tpl": (tokens, hidden_size),
        "h_proj_tpl": (tokens, fused_rows),
        # PreparedDFly2Correction sequential per-slot templates.
        "emb_tpl": (batch, hidden_size),
        "enorm_tpl": (batch, hidden_size),
        "eproj_tpl": (batch, fused_rows),
        "swiglu_tpl": (batch, local_corr_inter),
        "qlow_tpl": (batch, q_lora_rank),
        "q_tpl": (batch, local_heads, head_dim),
        "out_tpl": (batch, local_heads, head_dim),
        "partial_tpl": (batch, hidden_size),
        "reduced_tpl": (batch, hidden_size),
        "local_logits_tpl": (batch, local_vocab),
    }
    offsets: dict[str, int] = {}
    cursor = 0
    for role, shape in shapes.items():
        cursor = _align_up(cursor, alignment_elements)
        offsets[role] = cursor
        cursor += math.prod(shape)
    return Dfly2PrepTemplatePlan(
        offsets=offsets,
        shapes=shapes,
        required_elements=cursor,
        available_elements=available_elements,
        alignment_elements=alignment_elements,
    )


def pack_dfly2_prep_templates(base, plan: Dfly2PrepTemplatePlan) -> dict[str, object] | None:
    """Pack planned views into ``base`` or return None when the fallback must allocate."""
    if not plan.packed or base is None:
        return None
    numel = getattr(base, "numel", None)
    is_contiguous = getattr(base, "is_contiguous", None)
    reshape = getattr(base, "reshape", None)
    if not (callable(numel) and callable(is_contiguous) and callable(reshape)):
        return None
    dtype = str(getattr(base, "dtype", "")).rsplit(".", 1)[-1]
    if dtype != "bfloat16" or not bool(is_contiguous()) or int(numel()) < plan.required_elements:
        return None
    flat = reshape(-1)
    templates: dict[str, object] = {}
    for role, offset in plan.offsets.items():
        shape = plan.shapes[role]
        end = offset + math.prod(shape)
        view_fn = getattr(flat[offset:end], "view", None)
        if not callable(view_fn):
            return None
        templates[role] = view_fn(shape)
    return templates

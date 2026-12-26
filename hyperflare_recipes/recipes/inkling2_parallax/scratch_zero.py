# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Zero-initialized shared attention/MoE scratch tensors in Inkling-2 Parallax.

``allocate_parallax_scratch`` mixes ``torch.zeros`` / ``persistent_zeros``
fields with ``torch.empty`` staging buffers and the ``-1`` sentinel
``moe_pred_slot_map``.  Only the source-proven zero fields are eligible for
export zero ranges; keep the role split and byte witness in one pure-stdlib
module so bootstrap wiring and static tests stay in lockstep.
"""

from __future__ import annotations

from collections.abc import Mapping


# PREFILL_ATTN_SUBCHUNK in sm103_blocks.py bounds sub_seq_idx length.
PREFILL_ATTN_SUBCHUNK = 4096

# allocate_parallax_scratch (decoder.py) torch.zeros fields.
DECODER_ZERO_ROLES = (
    "moe_route_scratch",
    "moe_hbm_active_count",
    "moe_cold_active_count",
    "moe_pred_count",
    "moe_pred_scratch",
    "moe_delta_count",
    "moe_grace_cold_rt_off",
)

# allocate_sm103_decoder_scratch (sm103_blocks.py) torch.zeros / persistent_zeros fields.
SM103_ZERO_ROLES = (
    "sub_seq_idx",
    "sub_cu_q",
    "sub_seq_len",
    "mxfp8_asf",
)

# Conditionally allocated when draft is enabled and max_tokens > aux_tail_tokens.
SM103_OPTIONAL_ZERO_ROLES = ("auxiliary_tail_qstart",)

REQUIRED_ZERO_ROLES = DECODER_ZERO_ROLES + SM103_ZERO_ROLES

# ``torch.full((E,), -1)`` sentinel: live state, never zero-range.
EXCLUDED_SENTINEL_ROLES = ("moe_pred_slot_map",)
# persistent_empty(...).fill_(1.0): nonzero constant, never zero-range.
EXCLUDED_NONZERO_ROLES = ("ones_gain",)


def _tensor_span(name, tensor):
    if tensor is None:
        raise ValueError(f"scratch role {name!r} is None")
    data_ptr = getattr(tensor, "data_ptr", None)
    if not callable(data_ptr):
        raise TypeError(f"scratch role {name!r} has no callable data_ptr()")
    address = data_ptr()
    if type(address) is not int or address <= 0:
        raise ValueError(f"scratch role {name!r} has invalid data_ptr {address!r}")
    nbytes = getattr(tensor, "nbytes", None)
    if type(nbytes) is not int or nbytes <= 0:
        raise ValueError(f"scratch role {name!r} has invalid nbytes {nbytes!r}")
    return tensor, address, nbytes


def _check_disjoint(spans):
    ordered = sorted(spans, key=lambda item: item[1])
    for previous, current in zip(ordered, ordered[1:]):
        if current[1] < previous[1] + previous[2]:
            raise ValueError(
                f"scratch roles {previous[0]!r} and {current[0]!r} overlap or alias"
            )


def scratch_zero_tensors(shared_scratch):
    """Return the required and present optional zero-initialized scratch tensors.

    Every required key is looked up directly so a rename fails preparation
    instead of silently dropping a buffer.  The excluded sentinel/nonzero
    roles must exist and must not alias the selected zero fields.
    """
    if not isinstance(shared_scratch, Mapping):
        raise TypeError("shared_scratch must be a mapping")
    selected = []
    selected_spans = []
    seen_names = set()
    for name in REQUIRED_ZERO_ROLES + SM103_OPTIONAL_ZERO_ROLES:
        if name in SM103_OPTIONAL_ZERO_ROLES and name not in shared_scratch:
            continue
        if name not in shared_scratch:
            raise ValueError(f"missing required scratch role {name!r}")
        tensor, address, nbytes = _tensor_span(name, shared_scratch[name])
        selected.append(tensor)
        selected_spans.append((name, address, nbytes))
        seen_names.add(name)
    _check_disjoint(selected_spans)
    excluded_spans = []
    for name in EXCLUDED_SENTINEL_ROLES + EXCLUDED_NONZERO_ROLES:
        if name not in shared_scratch:
            raise ValueError(f"missing excluded scratch role {name!r}")
        _, address, nbytes = _tensor_span(name, shared_scratch[name])
        excluded_spans.append((name, address, nbytes))
    _check_disjoint(selected_spans + excluded_spans)
    return tuple(selected)


def _cdiv(value, divisor):
    return (value + divisor - 1) // divisor


def scratch_zero_bytes(
    *,
    max_tokens,
    experts,
    hidden,
    heads,
    head_dim,
    include_auxiliary_tail_qstart=True,
):
    """Exact selected zero bytes for a Parallax scratch geometry.

    Decoder MoE scratch is ``4388 + 4*experts`` bytes; SM103 scratch is
    ``4*min(max_tokens, 4096) + 12 + max_sf_bytes`` plus the optional 8-byte
    ``auxiliary_tail_qstart``, where
    ``max_sf_bytes = cdiv(max_tokens, 128) * cdiv(max(hidden, heads*head_dim)//32, 4) * 512``.
    """
    for name, value in (
        ("max_tokens", max_tokens),
        ("experts", experts),
        ("hidden", hidden),
        ("heads", heads),
        ("head_dim", head_dim),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if type(include_auxiliary_tail_qstart) is not bool:
        raise ValueError("include_auxiliary_tail_qstart must be a bool")
    q_rel_tokens = min(max_tokens, PREFILL_ATTN_SUBCHUNK)
    max_k_mxfp8 = max(hidden, heads * head_dim)
    max_sf_bytes = (
        _cdiv(max_tokens, 128) * _cdiv(max_k_mxfp8 // 32, 4) * 512
    )
    decoder = 4388 + 4 * experts
    sm103 = 4 * q_rel_tokens + 8 + 4 + max_sf_bytes
    if include_auxiliary_tail_qstart:
        sm103 += 8
    return decoder + sm103

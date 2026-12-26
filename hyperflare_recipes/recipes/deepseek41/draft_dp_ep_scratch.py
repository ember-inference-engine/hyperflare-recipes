# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure planning helpers for the wide DP-EP DSpark draft scratch cut.

Wide DP-EP DSpark proposal layers are prepared with ``PreparedLayer(dp_ep=True)``:
they route through the ``dp_ep.routed`` declaration and set ``mlp_reduce = None``,
so the per-scratch ``scratch.routed`` / ``scratch.mlp_partial`` declaration roles
are never graph operands. ``DraftScratch.allocate`` is still invoked through the
shared ``SpeculativePreparation`` constructor, and the bootstrap site now passes
the ``dp_ep`` scratch kwarg only for the exact wide DSpark DP-EP catalog geometry.
Narrow/DCP ``ep_local_only`` draft layers, DFly2 draft layers, and non-DP graphs
keep the default ``dp_ep=False`` scratch allocation byte-for-byte.
"""

from __future__ import annotations

DRAFT_DEAD_SCRATCH_ROLES = ("scratch.routed", "scratch.mlp_partial")
DRAFT_DEAD_SCRATCH_HIDDEN_SIZE = 5120
DRAFT_DEAD_SCRATCH_ELEMENT_BYTES = 2


def draft_dp_ep_enabled(
    *,
    config_dp_ep: bool,
    is_dfly2: bool,
    draft_ep_runtime_present: bool,
    world_size: int,
) -> bool:
    """Return whether the wide DSpark draft scratch may skip dead DP-EP roles.

    Matches ``PreparedDraft.dp_ep`` (``dp_ep and ep_runtime is not None and
    world_size > 1``) plus the fact that DFly2 uses ``PreparedDFly2Draft`` without
    a DP-EP draft layer flag. Inputs are validated strictly so a bad caller fails
    before any declaration is skipped.
    """
    for name, value in (
        ("config_dp_ep", config_dp_ep),
        ("is_dfly2", is_dfly2),
        ("draft_ep_runtime_present", draft_ep_runtime_present),
    ):
        if type(value) is not bool:
            raise TypeError(f"{name} must be a boolean")
    if type(world_size) is not int or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    return bool(
        config_dp_ep
        and not is_dfly2
        and draft_ep_runtime_present
        and world_size > 1
    )


def draft_dead_scratch_role_bytes(
    tokens: int,
    *,
    hidden_size: int = DRAFT_DEAD_SCRATCH_HIDDEN_SIZE,
) -> int:
    """Return exact pre-tuning bytes for the two dead ``(tokens, hidden)`` BF16 roles."""
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("tokens must be a positive integer")
    if type(hidden_size) is not int or hidden_size <= 0:
        raise ValueError("hidden_size must be a positive integer")
    return (
        len(DRAFT_DEAD_SCRATCH_ROLES)
        * tokens
        * hidden_size
        * DRAFT_DEAD_SCRATCH_ELEMENT_BYTES
    )

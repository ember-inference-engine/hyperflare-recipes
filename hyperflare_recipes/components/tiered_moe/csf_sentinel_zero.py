# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Keep the persistent ``-1`` CSF active-ID sentinel out of export zero ranges."""

from __future__ import annotations


CSF_ACTIVE_IDS_SENTINEL_ROLE = "stg_csf_active_ids"


def exclude_csf_active_ids(tensors, active_ids):
    """Return ``tensors`` without the ``stg_csf_active_ids`` sentinel identity.

    ``TieredMoeRuntime.stg_csf_active_ids`` is allocated with
    ``persistent_copy(torch.full((S_max,), -1, dtype=torch.int32, ...))`` and is
    read/written with ``-1`` meaning an inactive or failed transfer slot. Export
    load zeroes omitted zero ranges, so including that tensor would replace its
    initial sentinels with zero. Other zero-initialized tensors and the existing
    sentinel exclusions remain untouched.
    """
    if active_ids is None:
        return tuple(tensors)
    sentinel_id = id(active_ids)
    return tuple(tensor for tensor in tensors if id(tensor) != sentinel_id)

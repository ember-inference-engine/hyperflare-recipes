# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure selection of zero-initialized DP-EP coexec helper live-count tensors.

``PreparedEpHelperLayer.__init__`` stores ``self.zero_live`` from
``PreparedEpAllToAll.live_count_tensor(0)``. That helper allocates and caches a
one-element persistent int32 tensor filled with zero (4 B) on the shared
``_EpRuntimeState`` so zero-live coexec barrier layers can dispatch/combine with
``live_local=0``. Other ``live_counts`` entries carry positive counts
(``_default_live``/``ep_tail_live``) and must remain stored. Only the retained
helper layers' ``zero_live`` attribute is selected here, identity-deduplicated
across coexec graphs because every helper layer sharing a runtime reuses the
same cached tensor.
"""

from __future__ import annotations

# The sole zero-valued persistent live-count role on PreparedEpHelperLayer.
EP_HELPER_ZERO_LIVE_ATTRIBUTE = "zero_live"


def ep_helper_zero_live_tensors(forwards) -> tuple:
    """Return identity-deduped ``zero_live`` tensors retained by helper layers."""
    values = forwards.values() if hasattr(forwards, "values") else forwards
    seen: set[int] = set()
    tensors: list = []
    for forward in values or ():
        decoder = getattr(forward, "decoder", None)
        if decoder is None:
            wrapped = getattr(forward, "forward", None)
            if wrapped is not None:
                forward = wrapped
                decoder = getattr(forward, "decoder", None)
        if decoder is None:
            continue
        helpers = getattr(decoder, "ep_helper_layers", ()) or ()
        for helper in helpers:
            tensor = getattr(helper, EP_HELPER_ZERO_LIVE_ATTRIBUTE, None)
            if tensor is None:
                continue
            key = id(tensor)
            if key in seen:
                continue
            seen.add(key)
            tensors.append(tensor)
    return tuple(tensors)

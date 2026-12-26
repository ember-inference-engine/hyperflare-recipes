# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Check prepared owners and the lifetime of declaration-only storage."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from types import SimpleNamespace

import torch
from torch.multiprocessing.reductions import StorageWeakRef


def _tensors(value, path, seen):
    # Traverse data containers, not arbitrary runtime objects or their properties.
    if id(value) in seen:
        return
    if isinstance(value, torch.Tensor):
        seen.add(id(value))
        yield path, value
        return
    if isinstance(value, Mapping):
        children = value.items()
    elif isinstance(value, (tuple, list, set, frozenset)):
        children = enumerate(value)
    elif isinstance(value, SimpleNamespace):
        children = vars(value).items()
    elif is_dataclass(value) and not isinstance(value, type):
        children = ((field.name, getattr(value, field.name)) for field in fields(value))
    else:
        return
    seen.add(id(value))
    for key, child in children:
        yield from _tensors(child, f"{path}[{key!r}]", seen)


def declaration_storages(*roots):
    # A weak intrusive reference keeps StorageImpl identity unique even if tuning
    # frees and reuses its device allocation. It does not retain the payload.
    tracked = {}
    for path, tensor in _tensors(roots, "declarations", set()):
        storage = tensor.untyped_storage()
        if storage._cdata not in tracked:
            tracked[storage._cdata] = (StorageWeakRef(storage), path)
    return tracked


def check_declaration_release(tracked):
    """Catch escaped views outside plan owners once tuning and capture have drained."""
    for ref, path in tracked.values():
        if not ref.expired():
            raise RuntimeError(
                f"{path} still owns device storage after preparation freeze. "
                "Release cached declaration views and callbacks before exporting the core."
            )


def check_plan_owners(tracked, published):
    """Fail before capture if an installed plan owns a declaration tensor or view."""
    if all(ref.expired() for ref, _ in tracked.values()):
        return
    seen = set()
    for handle, owners in published:
        for path, tensor in _tensors(owners, "prepared.owners", seen):
            entry = tracked.get(tensor.untyped_storage()._cdata)
            if entry is not None:
                raise RuntimeError(
                    f"b12x plan {handle} {path} retains {entry[1]} after tuning. "
                    "Remove declaration views from prepare_call owners before capture."
                )

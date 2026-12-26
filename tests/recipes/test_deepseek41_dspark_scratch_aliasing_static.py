# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for lifetime-aliased DSpark context scratch declarations."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DSPARK_PATH = REPO_ROOT / "hyperflare_recipes/components/dspark.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"
LAYOUT_PATH = REPO_ROOT / "hyperflare_recipes/components/dspark_scratch_layout.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


layout = _load_module("dspark_scratch_layout", LAYOUT_PATH)


def test_production_geometry_aliases_kv_and_normalized_in_projected_suffix():
    # v0.4.0 wide max_aux_rows=2048 (full-4k packed suffix cap), hidden=5120,
    # 3 DSpark layers -> kv_columns=1536.
    plan = layout.plan_context_scratch(2048, 5120, 512 * 3)
    assert plan.aliased_roles == (
        layout.CONTEXT_KV_ROLE,
        layout.CONTEXT_NORMALIZED_ROLE,
    )
    assert [view.role for view in plan.dedicated_bf16_views] == [
        layout.CONTEXT_PROJECTED_ROLE,
        layout.CONTEXT_MAIN_ROLE,
    ]
    assert plan.view(layout.CONTEXT_KV_ROLE).backing == "projected"
    assert plan.view(layout.CONTEXT_KV_ROLE).offset == 0
    assert plan.view(layout.CONTEXT_NORMALIZED_ROLE).backing == "projected"
    # normalized stays disjoint from kv so non-fused per-layer staging can read
    # every kv slice while writing normalized.
    assert plan.view(layout.CONTEXT_NORMALIZED_ROLE).offset == plan.view(
        layout.CONTEXT_KV_ROLE
    ).numel
    assert (
        plan.view(layout.CONTEXT_NORMALIZED_ROLE).offset
        + plan.view(layout.CONTEXT_NORMALIZED_ROLE).numel
        <= plan.projected_elements
    )
    # Exact BF16 declaration reclaim: (1536 + 512) columns x 2048 rows x 2 B.
    assert plan.saved_bytes == (1536 + 512) * 2048 * 2 == 8_388_608
    assert plan.unique_elements == 2 * 2048 * 5120
    assert plan.legacy_elements == plan.unique_elements + 2048 * (1536 + 512)
    assert plan.unique_bytes == 2 * 2048 * 5120 * 2


def test_sharded_local_projected_reuses_dead_main_slab_and_preseed_elides_roles():
    calls = []

    def declare(examples, role, shape, dtype, device):
        calls.append((role, shape, dtype, device))
        examples[(role, dtype, device)] = object()

    wide = {}
    wide_plan = layout.preseed_context_scratch_declarations(
        wide, declare,
        rows=2048, hidden_size=5120, draft_layers=3,
        output_world=1, device="cpu", bfloat16="bf16",
    )
    narrow = {}
    narrow_calls = []

    def declare_narrow(examples, role, shape, dtype, device):
        narrow_calls.append((role, shape, dtype, device))
        examples[(role, dtype, device)] = object()

    narrow_plan = layout.preseed_context_scratch_declarations(
        narrow, declare_narrow,
        rows=1024, hidden_size=5120, draft_layers=3,
        output_world=4, device="cpu", bfloat16="bf16",
    )
    assert [call[0] for call in calls] == [
        layout.CONTEXT_PROJECTED_ROLE,
        layout.CONTEXT_MAIN_ROLE,
    ]
    assert [call[0] for call in narrow_calls] == [
        layout.CONTEXT_PROJECTED_ROLE,
        layout.CONTEXT_MAIN_ROLE,
    ]
    assert layout.CONTEXT_KV_ROLE not in narrow
    assert layout.CONTEXT_NORMALIZED_ROLE not in narrow
    assert layout.CONTEXT_LOCAL_PROJECTED_ROLE not in narrow
    assert narrow_plan.view(layout.CONTEXT_LOCAL_PROJECTED_ROLE).backing == "main"
    assert narrow_plan.view(layout.CONTEXT_LOCAL_PROJECTED_ROLE).offset == 0
    # Sharded local_projected is 1024 x 1280 BF16; it costs zero extra backing.
    assert narrow_plan.saved_bytes == (1536 + 512 + 1280) * 1024 * 2
    assert wide_plan.saved_bytes == 8_388_608


def test_small_geometry_falls_back_to_dedicated_roles_without_alias_hazard():
    plan = layout.plan_context_scratch(64, 64, 512 * 3, local_hidden=16)
    # 512-column normalized rows cannot fit a 64-column projected slab, and
    # 1536-column kv cannot fit either: keep both dedicated exactly as before.
    assert plan.view(layout.CONTEXT_KV_ROLE).backing == "dedicated"
    assert plan.view(layout.CONTEXT_NORMALIZED_ROLE).backing == "dedicated"
    assert plan.view(layout.CONTEXT_LOCAL_PROJECTED_ROLE).backing == "main"
    assert plan.saved_bytes == 64 * 16 * 2
    assert plan.unique_bytes == (2 * 64 * 64 + 64 * 1536 + 64 * 512) * 2

    # kv is dedicated when it exceeds projected, but normalized still fits in
    # the dead projected slab once the RMSNorm has consumed it.
    partial = layout.plan_context_scratch(128, 1024, 512 * 3)
    assert partial.view(layout.CONTEXT_KV_ROLE).backing == "dedicated"
    assert partial.view(layout.CONTEXT_NORMALIZED_ROLE).backing == "projected"
    assert partial.view(layout.CONTEXT_NORMALIZED_ROLE).offset == 0
    assert partial.saved_bytes == 128 * 512 * 2


def test_invalid_geometry_is_rejected():
    for args in ((0, 5120, 1536), (2048, 0, 1536), (2048, 5120, 0)):
        try:
            layout.plan_context_scratch(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {args}")
    try:
        layout.plan_context_scratch(8, 64, 1536, local_hidden=0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for local_hidden=0")


class _FakeStorage:
    def __init__(self, label):
        self.label = label


class _FakeContextTensor:
    def __init__(self, storage, shape, offset):
        self.storage = storage
        self.shape = tuple(shape)
        self.offset = offset


def _fake_materialize_context(plan, *, routed):
    """Pure-Python stand-in for PreparedContext.materialize storage wiring."""
    targets = {
        target.role: target
        for target in layout.context_scratch_materialization_targets(
            plan, routed=routed
        )
    }
    storages = {}
    allocated = []
    if routed:
        routed_storage = _FakeStorage("routed")
        allocated.append(routed_storage)
    else:
        routed_storage = None
        for backing, role in (
            ("projected", layout.CONTEXT_PROJECTED_ROLE),
            ("main", layout.CONTEXT_MAIN_ROLE),
        ):
            storages[backing] = _FakeStorage(backing)
            allocated.append(storages[backing])
    materialized = {}
    for view in plan.views:
        target = targets[view.role]
        if target.backing == "dedicated":
            storage = _FakeStorage(f"dedicated:{view.role}")
            allocated.append(storage)
        elif target.backing == "routed":
            storage = routed_storage
        else:
            storage = storages[target.backing]
        materialized[view.role] = _FakeContextTensor(
            storage, view.shape, target.offset
        )
    return materialized, allocated


def test_fallback_root_roles_are_allocated_once_and_aliases_slice_them():
    wide = layout.plan_context_scratch(2048, 5120, 512 * 3)
    tensors, allocated = _fake_materialize_context(wide, routed=False)
    assert [storage.label for storage in allocated] == ["projected", "main"]
    projected = tensors[layout.CONTEXT_PROJECTED_ROLE]
    main = tensors[layout.CONTEXT_MAIN_ROLE]
    kv = tensors[layout.CONTEXT_KV_ROLE]
    normalized = tensors[layout.CONTEXT_NORMALIZED_ROLE]
    assert projected.storage is not main.storage
    assert kv.storage is projected.storage is normalized.storage
    assert (projected.shape, projected.offset) == ((2048, 5120), 0)
    assert (main.shape, main.offset) == ((2048, 5120), 0)
    assert (kv.shape, kv.offset) == ((2048, 1536), 0)
    assert (normalized.shape, normalized.offset) == ((2048, 512), 2048 * 1536)

    narrow = layout.plan_context_scratch(1024, 5120, 512 * 3, local_hidden=1280)
    narrow_tensors, narrow_allocated = _fake_materialize_context(
        narrow, routed=False
    )
    assert [storage.label for storage in narrow_allocated] == ["projected", "main"]
    assert (
        narrow_tensors[layout.CONTEXT_LOCAL_PROJECTED_ROLE].storage
        is narrow_tensors[layout.CONTEXT_MAIN_ROLE].storage
    )
    assert narrow_tensors[layout.CONTEXT_LOCAL_PROJECTED_ROLE].offset == 0

    small = layout.plan_context_scratch(128, 1024, 512 * 3)
    small_tensors, small_allocated = _fake_materialize_context(
        small, routed=False
    )
    assert [storage.label for storage in small_allocated] == [
        "projected",
        "main",
        "dedicated:dspark.context.kv",
    ]
    assert (
        small_tensors[layout.CONTEXT_KV_ROLE].storage
        is not small_tensors[layout.CONTEXT_PROJECTED_ROLE].storage
    )
    assert (
        small_tensors[layout.CONTEXT_NORMALIZED_ROLE].storage
        is small_tensors[layout.CONTEXT_PROJECTED_ROLE].storage
    )


def test_routed_materialization_uses_one_slab_with_packed_offsets():
    wide = layout.plan_context_scratch(2048, 5120, 512 * 3)
    tensors, allocated = _fake_materialize_context(wide, routed=True)
    assert [storage.label for storage in allocated] == ["routed"]
    routed = allocated[0]
    for tensor in tensors.values():
        assert tensor.storage is routed
    assert tensors[layout.CONTEXT_PROJECTED_ROLE].offset == 0
    assert tensors[layout.CONTEXT_MAIN_ROLE].offset == 2048 * 5120
    assert tensors[layout.CONTEXT_KV_ROLE].offset == 0
    assert tensors[layout.CONTEXT_NORMALIZED_ROLE].offset == 2048 * 1536

    narrow = layout.plan_context_scratch(1024, 5120, 512 * 3, local_hidden=1280)
    narrow_tensors, narrow_allocated = _fake_materialize_context(
        narrow, routed=True
    )
    assert [storage.label for storage in narrow_allocated] == ["routed"]
    assert (
        narrow_tensors[layout.CONTEXT_LOCAL_PROJECTED_ROLE].storage
        is narrow_tensors[layout.CONTEXT_MAIN_ROLE].storage
    )
    assert narrow_tensors[layout.CONTEXT_LOCAL_PROJECTED_ROLE].offset == 1024 * 5120
    assert narrow_tensors[layout.CONTEXT_MAIN_ROLE].offset == 1024 * 5120

    small = layout.plan_context_scratch(128, 1024, 512 * 3)
    small_tensors, small_allocated = _fake_materialize_context(
        small, routed=True
    )
    assert [storage.label for storage in small_allocated] == ["routed"]
    assert small_tensors[layout.CONTEXT_KV_ROLE].storage is small_allocated[0]
    assert small_tensors[layout.CONTEXT_KV_ROLE].offset == 2 * 128 * 1024
    assert small_tensors[layout.CONTEXT_NORMALIZED_ROLE].offset == 0


def test_prepared_context_and_bootstrap_use_lifetime_plan_not_role_literals():
    dspark_source = DSPARK_PATH.read_text()
    bootstrap_source = BOOTSTRAP_PATH.read_text()
    dspark_tree = ast.parse(dspark_source)
    bootstrap_tree = ast.parse(bootstrap_source)

    # PreparedContext routes every BF16 role through plan_context_scratch and
    # materializes aliased views from the projected/main backings.
    assert "plan_context_scratch(" in dspark_source
    assert 'alloc("dspark.context.kv"' not in dspark_source
    assert 'alloc("dspark.context.normalized"' not in dspark_source
    assert 'alloc("dspark.context.local_projected"' not in dspark_source
    assert "context_scratch_materialization_targets(" in dspark_source
    assert "backings[target.backing].view(-1)" in dspark_source
    assert "target.offset:target.offset + view.numel" in dspark_source
    assert "context_plan.unique_elements" in dspark_source

    # Bootstrap's preseed delegates role selection to the same pure helper and
    # no longer unconditionally declares the redundant context roles.
    assert "preseed_context_scratch_declarations(" in bootstrap_source
    for literal in (
        "dspark.context.kv",
        "dspark.context.normalized",
        "dspark.context.projected",
        "dspark.context.main",
        "dspark.context.local_projected",
    ):
        assert f'"{literal}"' not in bootstrap_source

    # The context helper is pure stdlib: no torch/ignition imports.
    layout_tree = ast.parse(LAYOUT_PATH.read_text())
    imported = set()
    for node in ast.walk(layout_tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "dataclasses"}

    # PreparedContext still calls the planner after validating the sharded
    # geometry and before allocating the projected/main backings.
    assert "sharded_main = local_hidden != hidden" in dspark_source
    assert dspark_tree is not None and bootstrap_tree is not None


if __name__ == "__main__":
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            value()
            print(f"ok {name}")

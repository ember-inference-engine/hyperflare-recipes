# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for SimpleNamespace plan-owner auditing."""

from __future__ import annotations

import gc
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
import weakref

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIT_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/plan_owner_audit.py"


class _FakeStorage:
    def __init__(self, cdata: int) -> None:
        self._cdata = cdata


class _FakeTensor:
    def __init__(self, storage: _FakeStorage) -> None:
        self._storage = storage

    def untyped_storage(self) -> _FakeStorage:
        return self._storage


class _FakeStorageWeakRef:
    def __init__(self, storage: _FakeStorage) -> None:
        self._ref = weakref.ref(storage)

    def expired(self) -> bool:
        return self._ref() is None


def _load_audit():
    """Load plan_owner_audit.py with a minimal fake torch module."""
    names = ("torch", "torch.multiprocessing", "torch.multiprocessing.reductions")
    saved = {name: sys.modules.get(name) for name in names}
    torch_module = ModuleType("torch")
    torch_module.Tensor = _FakeTensor
    multiprocessing = ModuleType("torch.multiprocessing")
    reductions = ModuleType("torch.multiprocessing.reductions")
    reductions.StorageWeakRef = _FakeStorageWeakRef
    torch_module.multiprocessing = multiprocessing
    multiprocessing.reductions = reductions
    sys.modules["torch"] = torch_module
    sys.modules["torch.multiprocessing"] = multiprocessing
    sys.modules["torch.multiprocessing.reductions"] = reductions
    try:
        spec = importlib.util.spec_from_file_location("_plan_owner_audit_under_test", AUDIT_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


class PlanOwnerAuditNamespaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = _load_audit()

    def test_plan_owner_namespace_binding_leak_fails_closed(self) -> None:
        storage = _FakeStorage(101)
        declaration = _FakeTensor(storage)
        tracked = self.audit.declaration_storages({"scratch.declaration": declaration})
        view = _FakeTensor(storage)
        owners = SimpleNamespace(
            unrelated=object(),
            binding=SimpleNamespace(output=view),
        )
        with self.assertRaisesRegex(
            RuntimeError,
            r"plan 7 prepared\.owners\[0\]\['binding'\]\['output'\] "
            r"retains declarations\[0\]\['scratch\.declaration'\]",
        ):
            self.audit.check_plan_owners(tracked, [(7, (owners,))])

    def test_declaration_storages_and_release_follow_namespace_attributes(self) -> None:
        storage = _FakeStorage(202)
        declaration = _FakeTensor(storage)
        root = SimpleNamespace(nested=SimpleNamespace(declaration=declaration))
        tracked = self.audit.declaration_storages(root)
        self.assertIn(202, tracked)
        self.assertIn("declarations[0]['nested']['declaration']", tracked[202][1])
        with self.assertRaisesRegex(RuntimeError, "nested.*declaration.*after preparation freeze"):
            self.audit.check_declaration_release(tracked)
        root.nested.declaration = None
        del declaration, storage, root
        gc.collect()
        self.audit.check_declaration_release(tracked)

    def test_namespace_cycles_and_non_namespace_objects_preserve_bounds(self) -> None:
        storage = _FakeStorage(303)
        declaration = _FakeTensor(storage)
        tracked = self.audit.declaration_storages({"declaration": declaration})
        cyclic = SimpleNamespace()
        cyclic.self = cyclic
        view = _FakeTensor(storage)
        cyclic.view = view
        with self.assertRaisesRegex(RuntimeError, r"prepared\.owners\[0\]\['view'\]"):
            self.audit.check_plan_owners(tracked, [(1, (cyclic,))])

        class ArbitraryOwner:
            def __init__(self, tensor: _FakeTensor) -> None:
                self.tensor = tensor

        self.audit.check_plan_owners(tracked, [(1, (ArbitraryOwner(view),))])


if __name__ == "__main__":
    unittest.main()

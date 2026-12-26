# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU contract tests for ``plan_owner_audit.py``."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock
import weakref

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIT_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "plan_owner_audit.py"


class _FakeStorage:
    def __init__(self, nbytes: int) -> None:
        self.nbytes = nbytes
        self._cdata = id(self)


class _FakeStorageWeakRef:
    def __init__(self, storage: _FakeStorage) -> None:
        self._ref = weakref.ref(storage)

    def expired(self) -> bool:
        return self._ref() is None


class _FakeTensor:
    def __init__(self, storage: _FakeStorage) -> None:
        self._storage = storage

    def untyped_storage(self) -> _FakeStorage:
        return self._storage

    def view(self) -> "_FakeTensor":
        return _FakeTensor(self._storage)


def _load_plan_owner_audit():
    fake_torch = ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_mp = ModuleType("torch.multiprocessing")
    fake_red = ModuleType("torch.multiprocessing.reductions")
    fake_red.StorageWeakRef = _FakeStorageWeakRef
    fake_mp.reductions = fake_red
    fake_torch.multiprocessing = fake_mp

    spec = importlib.util.spec_from_file_location("_test_plan_owner_audit_stdlib", AUDIT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(
        sys.modules,
        {
            "torch": fake_torch,
            "torch.multiprocessing": fake_mp,
            "torch.multiprocessing.reductions": fake_red,
        },
    ):
        spec.loader.exec_module(module)
    return module


class PlanOwnerAuditStdlibTests(unittest.TestCase):
    def test_simplenamespace_nested_and_cyclic_owners_cannot_hide_declaration_view(self) -> None:
        audit = _load_plan_owner_audit()
        slab = _FakeTensor(_FakeStorage(128))
        examples = {"scratch.attention_logits_overlay.float32": slab}
        tracked = audit.declaration_storages(examples)
        view = slab.view()
        examples.clear()
        del slab

        cyclic = SimpleNamespace(binding=SimpleNamespace(views={"output": view}))
        cyclic.binding.self = cyclic
        with self.assertRaisesRegex(
            RuntimeError,
            r"b12x plan 3 prepared\.owners\[0\]\['binding'\]\['views'\]\['output'\] retains .*attention_logits_overlay",
        ):
            audit.check_plan_owners(tracked, [(3, (cyclic,))])

        cyclic.binding.self = None
        del cyclic, view
        gc.collect()
        audit.check_plan_owners(tracked, [(4, (SimpleNamespace(unrelated=object()),))])
        audit.check_declaration_release(tracked)
        self.assertTrue(all(ref.expired() for ref, _ in tracked.values()))

    def test_simplenamespace_rooted_declaration_and_dataclass_and_release_gate(self) -> None:
        audit = _load_plan_owner_audit()

        @dataclass
        class _Holder:
            binding: SimpleNamespace

        root_slab = _FakeTensor(_FakeStorage(64))
        tracked = audit.declaration_storages(SimpleNamespace(scratch={"slab": root_slab}))
        escaped = root_slab.view()
        del root_slab

        audit.check_plan_owners(tracked, [(5, (SimpleNamespace(binding={"other": object()}),))])
        with self.assertRaisesRegex(RuntimeError, r"b12x plan 6 .*binding.*slab"):
            audit.check_plan_owners(tracked, [(6, (_Holder(SimpleNamespace(output=escaped)),))])
        with self.assertRaisesRegex(RuntimeError, r"slab.*after preparation freeze"):
            audit.check_declaration_release(tracked)

        del escaped
        gc.collect()
        audit.check_declaration_release(tracked)

    def test_opaque_object_properties_are_not_invoked(self) -> None:
        audit = _load_plan_owner_audit()
        touched = []

        class _Opaque:
            @property
            def boom(self):
                touched.append(True)
                raise AssertionError("opaque property must not be evaluated")

        slab = _FakeTensor(_FakeStorage(32))
        tracked = audit.declaration_storages({"slab": slab})
        audit.check_plan_owners(tracked, [(1, (SimpleNamespace(runtime=_Opaque()),))])
        self.assertEqual(touched, [])


if __name__ == "__main__":
    unittest.main()

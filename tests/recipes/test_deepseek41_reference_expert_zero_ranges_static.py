# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proofs for SM103 reference MegaMoe/expert-mover zero ranges."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
TIERS_PATH = REPO_ROOT / "hyperflare_recipes/components/megamoe_tiers.py"
MOVER_PATH = REPO_ROOT / "hyperflare_recipes/components/sm103_expert_mover.py"
REFERENCE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/reference_model.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"


def _tree(path: Path):
    return ast.parse(path.read_text(), filename=str(path))


def _class(tree, name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"missing class {name}")


def _method(cls, name):
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing method {name}")


def _exec_method(path: Path, cls_name: str, method_name: str):
    source = path.read_text()
    method = _method(_class(_tree(path), cls_name), method_name)
    segment = ast.get_source_segment(source, method)
    assert segment is not None
    namespace: dict = {}
    exec(segment, namespace)
    return namespace[method_name], segment


def _method_attrs(path: Path, cls_name: str, method_name: str) -> set[str]:
    method = _method(_class(_tree(path), cls_name), method_name)
    attrs = set()
    for node in ast.walk(method):
        if isinstance(node, ast.Attribute):
            attrs.add(node.attr)
    return attrs


class _FakeTensor:
    def __init__(self, ptr: int, numel: int, element_size: int):
        self._ptr = ptr
        self._numel = numel
        self._element_size = element_size

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._element_size


class ReferenceMegaMoeZeroRangeTests(unittest.TestCase):
    def test_host_and_dynamic_tier_zero_ranges_cover_only_zero_tables(self):
        host_fn, host_src = _exec_method(TIERS_PATH, "MegaMoeHostTier", "zero_ranges")
        dynamic_fn, dynamic_src = _exec_method(
            TIERS_PATH, "MegaMoeDynamicHostTier", "zero_ranges"
        )
        self.assertIn("self.descriptors", host_src)
        host_attrs = _method_attrs(TIERS_PATH, "MegaMoeHostTier", "zero_ranges")
        self.assertIn("descriptors", host_attrs)
        for excluded in ("control", "live_slot_map", "slot_owner", "layer_epoch"):
            self.assertNotIn(excluded, host_attrs)
        descriptor = _FakeTensor(0x1000, 160 * 4 * 128, 1)
        host = SimpleNamespace(descriptors=descriptor)
        self.assertEqual(host_fn(host), ((0x1000, 81_920),))

        epoch = _FakeTensor(0x2000, 1, 4)
        dynamic_descriptor = _FakeTensor(0x3000, 160 * 4 * 128, 1)
        dynamic = SimpleNamespace(layer_epoch=epoch, descriptors=dynamic_descriptor)
        self.assertEqual(
            dynamic_fn(dynamic), ((0x2000, 4), (0x3000, 81_920))
        )
        dynamic_attrs = _method_attrs(TIERS_PATH, "MegaMoeDynamicHostTier", "zero_ranges")
        self.assertIn("descriptors", dynamic_attrs)
        self.assertIn("layer_epoch", dynamic_attrs)
        for excluded in ("control", "live_slot_map", "slot_owner"):
            self.assertNotIn(excluded, dynamic_attrs)

    def test_tier_initializers_and_byte_formula(self):
        tiers_source = TIERS_PATH.read_text()
        self.assertIn(
            "self.descriptors = persistent_zeros((160 * 4 * 128,), dtype=torch.uint8, device=device)",
            tiers_source,
        )
        self.assertIn(
            "self.layer_epoch = persistent_zeros((1,), dtype=torch.int32, device=device)",
            tiers_source,
        )
        descriptor_bytes = 160 * 4 * 128
        self.assertEqual(descriptor_bytes, 81_920)
        static_tiers, dynamic_tiers = 2, 3
        dynamic_rows = (128, 256, 384)
        expected = (
            descriptor_bytes * static_tiers
            + (descriptor_bytes + 4) * dynamic_tiers
            + 12 * sum(dynamic_rows)
            + 16_384
        )
        self.assertEqual(expected, 81_920 * 2 + 81_924 * 3 + 12 * 768 + 16_384)

    def test_mover_zero_ranges_exclude_sentinels_headers_and_pointers(self):
        mover_fn, mover_src = _exec_method(
            MOVER_PATH, "SM103ExpertMoverRuntime", "zero_ranges"
        )
        self.assertIn("self.queue_ring", mover_src)
        self.assertIn("self.predictor_bindings", mover_src)
        self.assertIn("binding.scores", mover_src)
        self.assertIn("binding.last_seen", mover_src)
        self.assertIn("binding.cooldown", mover_src)
        mover_attrs = _method_attrs(MOVER_PATH, "SM103ExpertMoverRuntime", "zero_ranges")
        for included in ("queue_ring", "csf_swap_scratch", "scores", "last_seen", "cooldown"):
            self.assertIn(included, mover_attrs)
        for excluded in ("queue_header", "born", "layer_descs", "control_region", "state"):
            self.assertNotIn(excluded, mover_attrs)

        queue_ring = _FakeTensor(0x4000, 1024 * 16, 1)
        scratch = _FakeTensor(0x5000, 1024, 1)
        bindings = (
            SimpleNamespace(
                scores=_FakeTensor(0x6000, 128, 4),
                last_seen=_FakeTensor(0x6100, 128, 4),
                cooldown=_FakeTensor(0x6200, 128, 4),
                born=_FakeTensor(0x6300, 128, 4),
                queue_header=_FakeTensor(0x6400, 270784, 1),
            ),
            SimpleNamespace(
                scores=_FakeTensor(0x7000, 64, 4),
                last_seen=_FakeTensor(0x7100, 64, 4),
                cooldown=_FakeTensor(0x7200, 64, 4),
                born=_FakeTensor(0x7300, 64, 4),
                queue_header=_FakeTensor(0x7400, 270784, 1),
            ),
        )
        mover = SimpleNamespace(
            queue_ring=queue_ring,
            csf_swap_scratch=scratch,
            predictor_bindings=bindings,
        )
        self.assertEqual(
            mover_fn(mover),
            (
                (0x4000, 16_384),
                (0x5000, 1024),
                (0x6000, 512),
                (0x6100, 512),
                (0x6200, 512),
                (0x7000, 256),
                (0x7100, 256),
                (0x7200, 256),
            ),
        )
        mover_no_scratch = SimpleNamespace(
            queue_ring=queue_ring,
            csf_swap_scratch=None,
            predictor_bindings=(),
        )
        self.assertEqual(mover_fn(mover_no_scratch), ((0x4000, 16_384),))

    def test_mover_zero_source_keeps_born_and_header_nonzero_contracts(self):
        source = MOVER_PATH.read_text()
        self.assertIn("self.queue_header = persistent_copy(", source)
        self.assertIn("self.queue_ring = persistent_zeros((queue_capacity * req_bytes,)", source)
        self.assertIn("struct.pack_into(\"<III\", header_init, 0, 0, 0, queue_capacity - 1)", source)
        self.assertIn("born = persistent_copy(self._initial_born_tensor(tier))", source)
        self.assertIn("torch.full((tier.rows,), -(1 << 31), dtype=torch.int32", source)
        self.assertIn("scores = persistent_zeros((tier.rows,), dtype=torch.int32", source)
        self.assertIn("last_seen = persistent_zeros((tier.rows,), dtype=torch.int32", source)
        self.assertIn("cooldown = persistent_zeros((tier.rows,), dtype=torch.int32", source)

    def test_reference_experts_aggregate_unique_tiers_workspaces_and_mover(self):
        fn, source = _exec_method(
            REFERENCE_PATH, "ReferenceExpertPreparation", "zero_ranges"
        )
        calls = []

        class FakeTier:
            def __init__(self, name):
                self.name = name

            def zero_ranges(self):
                calls.append(self.name)
                return ((hash(self.name) & 0xFFFF, 81_920),)

        tier_a, tier_b = FakeTier("a"), FakeTier("b")
        workspace_calls = []

        class FakeWorkspace:
            def __init__(self, name):
                self.name = name

            def zero_ranges(self):
                workspace_calls.append(self.name)
                return ((0xA000, 4_096),)

        ws_a, ws_b = FakeWorkspace("wa"), FakeWorkspace("wb")
        mover_calls = []

        class FakeMover:
            def zero_ranges(self):
                mover_calls.append(True)
                return ((0x9000, 16_384),)

        objective = SimpleNamespace(
            weights={
                "layers.0.ffn": SimpleNamespace(host_tier=tier_a, workspace=ws_a),
                "layers.1.ffn": SimpleNamespace(host_tier=tier_a, workspace=ws_a),
                "layers.2.ffn": SimpleNamespace(host_tier=tier_b, workspace=ws_b),
                "layers.3.ffn": SimpleNamespace(host_tier=None, workspace=SimpleNamespace()),
            },
            mover=FakeMover(),
        )
        result = fn(objective)
        self.assertEqual(calls, ["a", "b"])
        self.assertEqual(workspace_calls, ["wa", "wb"])
        self.assertEqual(mover_calls, [True])
        self.assertEqual(len(result), 5)
        self.assertEqual(result[-1], (0x9000, 16_384))
        self.assertIn("seen_tiers", source)
        self.assertIn("seen_workspaces", source)
        self.assertIn("self.weights.values()", source)
        self.assertIn("tier.zero_ranges()", source)
        self.assertIn('getattr(workspace, "zero_ranges", None)', source)
        self.assertIn("callable(workspace_zero_ranges)", source)
        self.assertIn("self.mover.zero_ranges()", source)
        # A missing mover must still work (all-HBM / static-only reference).
        objective.mover = None
        self.assertEqual(len(fn(objective)), 4)

    def test_reference_export_registers_experts_zero_ranges(self):
        source = BOOTSTRAP_PATH.read_text()
        tree = _tree(BOOTSTRAP_PATH)
        target = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_assemble_reference_prepared_model":
                target = node
                break
        self.assertIsNotNone(target)
        exported = None
        for node in ast.walk(target):
            if isinstance(node, ast.keyword) and node.arg == "export_zero_ranges":
                exported = node.value
        self.assertIsNotNone(exported)
        segment = ast.get_source_segment(source, exported)
        self.assertIsNotNone(segment)
        self.assertIn("*storage_ranges(disposable)", segment)
        self.assertIn("*completion_zero_ranges(completion)", segment)
        self.assertIn("*experts.zero_ranges()", segment)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contract tests for Narrow tree-speculation topology validation."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes/components/tree_speculation.py"
MAX_TREE_NODES = 32
MAX_TREE_CHILDREN = 4


def _load_topology_class():
    """Execute TreeSpeculationTopology without importing torch or Triton."""
    module = ast.parse(MODULE_PATH.read_text())
    class_node = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "TreeSpeculationTopology"
    )
    class_node.body = [
        node
        for node in class_node.body
        if not (isinstance(node, ast.FunctionDef) and node.name == "to_device_tables")
    ]
    synthetic = ast.Module(body=[class_node], type_ignores=[])
    ast.fix_missing_locations(synthetic)
    namespace = {
        "dataclass": dataclass,
        "MAX_TREE_NODES": MAX_TREE_NODES,
        "MAX_TREE_CHILDREN": MAX_TREE_CHILDREN,
    }
    exec(compile(synthetic, str(MODULE_PATH), "exec"), namespace)
    return namespace["TreeSpeculationTopology"]


TreeSpeculationTopology = _load_topology_class()


class TreeTopologyTypeContractTests(unittest.TestCase):
    def test_valid_topology_preserves_tables(self) -> None:
        topology = TreeSpeculationTopology.from_parents(
            [-1, 0, 0, 0, 3],
            [False, True, False, False, False],
        )
        self.assertEqual(topology.parents, (-1, 0, 0, 0, 3))
        self.assertEqual(topology.is_probabilistic, (False, True, False, False, False))
        self.assertEqual(topology.depths, (0, 1, 1, 1, 2))
        self.assertEqual(topology.ancestor_masks, (1, 3, 5, 9, 25))
        self.assertEqual(topology.prob_slots, (-1, 0, -1, -1, -1))
        self.assertEqual(topology.children, ((1, 2, 3), (), (), (4,), ()))
        self.assertEqual(topology.num_probabilistic_nodes, 1)
        self.assertEqual(topology.max_depth, 2)
        self.assertEqual(topology.width, 5)

    def test_presets_still_validate_and_build(self) -> None:
        straggler = TreeSpeculationTopology.wide_root_straggler_tree()
        self.assertLessEqual(straggler.width, 16)
        self.assertEqual(straggler.num_probabilistic_nodes, 4)
        deep = TreeSpeculationTopology.deep_hybrid_chain()
        self.assertEqual(deep.width, 16)
        self.assertEqual(deep.num_probabilistic_nodes, 5)

    def test_non_integer_parents_are_rejected_without_coercion(self) -> None:
        flags = [False, False, False]
        for bad_parent in (0.0, 0.9, "0", None):
            with self.subTest(parent=bad_parent):
                with self.assertRaises(TypeError):
                    TreeSpeculationTopology.from_parents([-1, 0, bad_parent], flags)
        for bad_bool_parent in (False, True):
            with self.subTest(bool_parent=bad_bool_parent):
                with self.assertRaises(TypeError):
                    TreeSpeculationTopology.from_parents([-1, 0, bad_bool_parent], flags)

    def test_non_boolean_probability_flags_are_rejected_without_coercion(self) -> None:
        parents = [-1, 0, 0]
        for bad_flag in (1, 0, "false", "", None):
            with self.subTest(flag=bad_flag):
                with self.assertRaises(TypeError):
                    TreeSpeculationTopology.from_parents(parents, [False, bad_flag, False])

    def test_structural_validation_is_unchanged(self) -> None:
        with self.assertRaises(ValueError):
            TreeSpeculationTopology.from_parents([0], [False])
        with self.assertRaises(ValueError):
            TreeSpeculationTopology.from_parents([-1, 0], [False])
        with self.assertRaises(ValueError):
            TreeSpeculationTopology.from_parents([-1, 0, 0], [False, False, True])
        with self.assertRaises(ValueError):
            TreeSpeculationTopology.from_parents([-1, 1], [False, False])
        with self.assertRaises(ValueError):
            TreeSpeculationTopology.from_parents([-1, 0, 0], [True, False, False])
        with self.assertRaises(ValueError):
            TreeSpeculationTopology.from_parents(
                [-1, 0, 0, 0, 0, 0],
                [False] * 6,
            )
        with self.assertRaises(ValueError):
            TreeSpeculationTopology.from_parents([-1, *range(32)], [False] * 33)


if __name__ == "__main__":
    unittest.main()

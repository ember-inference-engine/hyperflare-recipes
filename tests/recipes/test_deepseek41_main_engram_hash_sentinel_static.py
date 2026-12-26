# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks for main-rank Engram hash sentinel zero-range exclusion."""

import ast
import importlib.util
from pathlib import Path
import sys
import unittest


RECIPE_DIR = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes" / "deepseek41"
ENGRAM_ZERO = RECIPE_DIR / "engram_zero.py"
ENGRAM = RECIPE_DIR / "engram.py"
BOOTSTRAP = RECIPE_DIR / "bootstrap.py"


def _load_engram_zero():
    spec = importlib.util.spec_from_file_location(
        "deepseek41_engram_zero_test_module", ENGRAM_ZERO
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_engram_zero = _load_engram_zero()
main_engram_hash_sentinel_buffers = _engram_zero.main_engram_hash_sentinel_buffers
main_engram_zero_buffers = _engram_zero.main_engram_zero_buffers


class _Tensor:
    def __init__(self, identity):
        self.identity = identity


class TestMainEngramZeroBuffers(unittest.TestCase):
    def test_excludes_only_hash_sentinel_buffers(self):
        weights = _Tensor("weights")
        scales = _Tensor("scales")
        hashes = _Tensor("hashes")
        requests = _Tensor("requests")
        readiness = _Tensor("readiness")
        buffers = {
            "engram_1_weights": weights,
            "engram_1_scales": scales,
            "engram_1_hashes": hashes,
            "engram_1_requests": requests,
            "readiness_timestamps": readiness,
        }
        self.assertEqual(
            main_engram_hash_sentinel_buffers((1,)),
            frozenset({"engram_1_hashes"}),
        )
        filtered = main_engram_zero_buffers(buffers, (1,))
        self.assertEqual(
            filtered,
            {
                "engram_1_weights": weights,
                "engram_1_scales": scales,
                "engram_1_requests": requests,
                "readiness_timestamps": readiness,
            },
        )
        self.assertIn("engram_1_hashes", buffers)
        self.assertIs(filtered["engram_1_weights"], weights)
        self.assertIs(filtered["readiness_timestamps"], readiness)

    def test_handles_multiple_layers_and_preserves_unknown_zero_buffers(self):
        buffers = {
            "engram_1_weights": _Tensor(1),
            "engram_1_hashes": _Tensor(2),
            "engram_13_weights": _Tensor(3),
            "engram_13_hashes": _Tensor(4),
            "engram_13_prefetch": _Tensor(5),
            "readiness_timestamps": _Tensor(6),
        }
        filtered = main_engram_zero_buffers(buffers, (1, 13))
        self.assertEqual(
            set(filtered),
            {
                "engram_1_weights",
                "engram_13_weights",
                "engram_13_prefetch",
                "readiness_timestamps",
            },
        )

    def test_missing_sentinel_fails_closed(self):
        buffers = {
            "engram_1_weights": _Tensor(1),
            "engram_1_scales": _Tensor(2),
        }
        with self.assertRaisesRegex(ValueError, "missing main Engram hash sentinel"):
            main_engram_zero_buffers(buffers, (1,))

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            main_engram_zero_buffers([_Tensor(1)], (1,))


class TestMainEngramWiring(unittest.TestCase):
    def test_tables_buffers_exposes_ignition_hash_planes(self):
        source = ENGRAM.read_text()
        tree = ast.parse(source)
        tables = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Tables")
        buffers = next(
            node for node in tables.body
            if isinstance(node, ast.FunctionDef) and node.name == "buffers"
        )
        segment = ast.get_source_segment(source, buffers)
        self.assertIn("inputs.buffers(layer)", segment)
        self.assertIn("engram_{layer}_requests", segment)
        self.assertIn("engram_{layer}_prefetch", segment)
        self.assertIn("timings.buffers()", segment)

    def test_prepare_rank_filters_only_disposable_tables_buffers(self):
        source = BOOTSTRAP.read_text()
        tree = ast.parse(source)
        prepare_rank = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare_rank"
        )
        disposable_assignments = [
            node for node in prepare_rank.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "disposable" for target in node.targets)
        ]
        self.assertEqual(len(disposable_assignments), 1)
        value = disposable_assignments[0].value
        self.assertIsInstance(value, ast.List)
        first = value.elts[0]
        self.assertIsInstance(first, ast.Call)
        self.assertEqual(ast.unparse(first.func), "main_engram_zero_buffers")
        self.assertEqual([ast.unparse(arg) for arg in first.args], ["tables.buffers()", "tables.inputs"])

        exports = [node for node in ast.walk(prepare_rank) if isinstance(node, ast.Call)]
        export_zero_ranges = next(
            keyword.value for node in exports if isinstance(node.func, ast.Name)
            and node.func.id == "PreparedModel"
            for keyword in node.keywords if keyword.arg == "export_zero_ranges"
        )
        self.assertIn("storage_ranges(disposable)", ast.unparse(export_zero_ranges))

        buffers_assigns = [
            node for node in ast.walk(prepare_rank)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "buffers" for target in node.targets)
        ]
        self.assertEqual(len(buffers_assigns), 1)
        self.assertIn("tables.buffers()", ast.unparse(buffers_assigns[0]))


if __name__ == "__main__":
    unittest.main()

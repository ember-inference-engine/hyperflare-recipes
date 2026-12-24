# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks for bounded DeepSeek V4.1 head-collapse tiles."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
PLANNER_PATH = (
    REPO_ROOT
    / "hyperflare_recipes"
    / "recipes"
    / "deepseek41"
    / "head_collapse.py"
)


def _load_planner():
    name = "deepseek41_head_collapse_test"
    spec = importlib.util.spec_from_file_location(name, PLANNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


planner = _load_planner()


class HeadCollapseChunkTest(unittest.TestCase):
    def test_bounds_partition_rows_without_overlap_and_bound_tile(self) -> None:
        for rows in (0, 1, 127, 255, 256, 257, 1024, 1536, 4096):
            bounds = planner.collapse_chunk_bounds(rows)
            if rows == 0:
                self.assertEqual(bounds, ())
                continue
            self.assertEqual(bounds[0][0], 0)
            self.assertEqual(bounds[-1][1], rows)
            for start, end in bounds:
                self.assertGreater(end, start)
                self.assertLessEqual(end - start, planner.HEAD_COLLAPSE_CHUNK_ROWS)
            for (_, left_end), (right_start, _) in zip(bounds, bounds[1:]):
                self.assertEqual(left_end, right_start)

    def test_custom_chunk_and_invalid_arguments(self) -> None:
        self.assertEqual(planner.collapse_chunk_bounds(7, 3), ((0, 3), (3, 6), (6, 7)))
        self.assertEqual(planner.collapse_chunk_bounds(3, 10), ((0, 3),))
        for rows in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                planner.collapse_chunk_bounds(rows)
        for chunk in (0, -1, True):
            with self.assertRaises(ValueError):
                planner.collapse_chunk_bounds(8, chunk)

    def test_temp_bytes_bound_at_wide_verification_geometry(self) -> None:
        hidden = 5120
        full_1024 = planner.head_collapse_temp_bytes(1024, hidden)
        self.assertEqual(full_1024, 83_886_080)
        full_1536 = planner.head_collapse_temp_bytes(1536, hidden)
        self.assertEqual(full_1536, 125_829_120)
        tiled = planner.head_collapse_temp_bytes(
            1536, hidden, chunk_rows=planner.HEAD_COLLAPSE_CHUNK_ROWS
        )
        self.assertEqual(tiled, 20_971_520)
        self.assertEqual(full_1536 - tiled, 104_857_600)
        self.assertEqual(
            planner.head_collapse_temp_bytes(
                7, hidden, chunk_rows=planner.HEAD_COLLAPSE_CHUNK_ROWS
            ),
            7 * 4 * hidden * 4,
        )
        self.assertEqual(
            planner.head_collapse_temp_bytes(0, hidden, chunk_rows=256), 0
        )



if __name__ == "__main__":
    unittest.main()

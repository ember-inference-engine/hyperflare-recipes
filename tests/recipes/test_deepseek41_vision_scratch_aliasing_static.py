# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for DeepSeek vision scratch aliasing and slot lifetimes."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
LAYOUT_PATH = REPO_ROOT / "hyperflare_recipes/components/vision_scratch_layout.py"
DEEPSEEK4_PATCH_CAPACITIES = (576, 1152, 2304, 3456)
ALL_PATCH_CAPACITIES = (576, 1152, 2304, 3456, 4608, 9216)
MAX_PATCHES = 9216
ALIGNER_FIELDS = ("merged", "aligned", "activated", "output")


def _load_layout_module():
    name = "vision_scratch_layout_test"
    spec = importlib.util.spec_from_file_location(name, LAYOUT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


layout_module = _load_layout_module()


def _interval(layout, name):
    placement = layout.placement(name)
    return placement.offset, placement.offset + placement.numel


def _disjoint(layout, left, right):
    left_start, left_end = _interval(layout, left)
    right_start, right_end = _interval(layout, right)
    return left_end <= right_start or right_end <= left_start


def _rows_interval(layout, name, patches):
    placement = layout.placement(name)
    rows = patches // 9 if name in ALIGNER_FIELDS else patches
    width = placement.numel // placement.shape[0]
    return placement.offset, placement.offset + rows * width


def _rows_disjoint(layout, left, right, patches):
    left_start, left_end = _rows_interval(layout, left, patches)
    right_start, right_end = _rows_interval(layout, right, patches)
    return left_end <= right_start or right_end <= left_start


class TestDeepSeek41VisionScratchAliasing(unittest.TestCase):
    def test_every_capacity_places_all_sixteen_fields_inside_one_slab(self):
        for hidden in (4096, 5120):
            for patches in ALL_PATCH_CAPACITIES:
                layout = layout_module.vision_scratch_layout(patches, hidden)
                self.assertEqual(len(layout.placements), 16)
                self.assertGreater(layout.total_elements, 0)
                self.assertLess(layout.total_elements, layout.unaliased_elements)
                for placement in layout.placements.values():
                    self.assertGreaterEqual(placement.offset, 0)
                    self.assertLessEqual(
                        placement.offset + placement.numel, layout.total_elements
                    )
                self.assertEqual(layout.total_elements % 8, 0)

    def test_aliases_share_exactly_the_lifetime_compatible_regions(self):
        for hidden in (4096, 5120):
            layout = layout_module.vision_scratch_layout(9216, hidden)

            def assert_same(names):
                offsets = {layout.placement(name).offset for name in names}
                self.assertEqual(len(offsets), 1, names)

            assert_same(("normalized", "attended", "mlp_output"))
            assert_same(("qkv", "patches", "projected", "query", "mlp_intermediate", "merged"))
            self.assertEqual(
                layout.placement("query").offset,
                layout.placement("qkv").offset,
            )
            self.assertEqual(
                layout.placement("key").offset,
                layout.placement("qkv").offset + 9216 * 1024,
            )
            self.assertEqual(
                layout.placement("value").offset,
                layout.placement("qkv").offset + 2 * 9216 * 1024,
            )
            align_offsets = [
                layout.placement(name).offset
                for name in ("merged", "aligned", "activated", "output")
            ]
            self.assertEqual(len(set(align_offsets)), 4)

    def test_sequence_live_pairs_never_overlap(self):
        # Pairs that are simultaneously read or written by a single operation or
        # adjacent operations whose inputs must survive the output write.
        live_pairs = (
            ("residual", "normalized"),
            ("residual", "qkv"),
            ("residual", "attended"),
            ("residual", "projected"),
            ("residual", "mlp_gate_up"),
            ("residual", "mlp_intermediate"),
            ("residual", "mlp_output"),
            ("residual", "merged"),
            ("residual", "aligned"),
            ("residual", "activated"),
            ("residual", "output"),
            ("normalized", "qkv"),
            ("normalized", "mlp_gate_up"),
            ("normalized", "aligned"),
            ("normalized", "activated"),
            ("normalized", "output"),
            ("qkv", "attended"),
            ("qkv", "mlp_gate_up"),
            ("attended", "projected"),
            ("attended", "mlp_gate_up"),
            ("projected", "mlp_gate_up"),
            ("projected", "mlp_output"),
            ("mlp_gate_up", "mlp_intermediate"),
            ("mlp_gate_up", "mlp_output"),
            ("mlp_intermediate", "mlp_output"),
            ("merged", "aligned"),
            ("aligned", "activated"),
            ("activated", "output"),
        )
        for hidden in (4096, 5120):
            for patches in ALL_PATCH_CAPACITIES:
                layout = layout_module.vision_scratch_layout(patches, hidden)
                for left, right in live_pairs:
                    self.assertTrue(
                        _disjoint(layout, left, right),
                        f"{left} overlaps {right} at patches={patches}, hidden={hidden}",
                    )

    def test_simultaneous_attention_and_aligner_operands_never_overlap(self):
        attention_operands = ("query", "key", "value", "attended")
        final_operands = ("normalized", "merged")
        for hidden in (4096, 5120):
            for patches in ALL_PATCH_CAPACITIES:
                layout = layout_module.vision_scratch_layout(patches, hidden)
                for operands in (attention_operands, final_operands):
                    for index, left in enumerate(operands):
                        for right in operands[index + 1:]:
                            self.assertTrue(
                                _disjoint(layout, left, right),
                                f"{left} overlaps {right} at patches={patches}, hidden={hidden}",
                            )

    def test_tuning_example_operand_pairs_are_disjoint_for_each_prepared_vision_operation(self):
        # PreparedVision builds projections, normalizations, SwiGLU MLP stages, and
        # varlen attention from declaration views. Every operator's simultaneously
        # live declaration inputs and outputs must be disjoint so serial b12x
        # candidate fixtures never read and write the same bytes, including when
        # a fixture borrows declaration storage.
        operation_operands = (
            ("vision.patch_embed.proj", ("patches", "residual")),
            ("vision.blocks.*.norm1", ("residual", "normalized")),
            ("vision.blocks.*.attn.wqkv", ("normalized", "qkv")),
            ("vision.blocks.*.attn.wo", ("attended", "projected")),
            ("vision.blocks.*.norm2", ("residual", "normalized")),
            ("vision.blocks.*.mlp.up", ("normalized", "mlp_gate_up")),
            ("vision.blocks.*.mlp.swiglu", ("mlp_gate_up", "mlp_intermediate")),
            ("vision.blocks.*.mlp.down", ("mlp_intermediate", "mlp_output")),
            ("vision.attention", ("query", "key", "value", "attended")),
            ("vision.norm", ("residual", "normalized")),
            ("aligner.w1", ("merged", "aligned")),
            ("aligner.w2", ("activated", "output")),
        )
        for hidden in (4096, 5120):
            for patches in ALL_PATCH_CAPACITIES:
                layout = layout_module.vision_scratch_layout(patches, hidden)
                for operation, operands in operation_operands:
                    for index, left in enumerate(operands):
                        for right in operands[index + 1:]:
                            self.assertTrue(
                                _disjoint(layout, left, right),
                                f"{operation}: {left} overlaps {right} at patches={patches}, hidden={hidden}",
                            )

    def test_rows_views_preserve_disjoint_spans_at_every_capacity(self):
        # VisionScratch.rows() slices each field from one maximum-capacity slab,
        # retaining the maximum-capacity offsets. Prefix slices must remain
        # disjoint for every simultaneous operand set.
        live_pairs = (
            ("residual", "normalized"),
            ("residual", "qkv"),
            ("residual", "attended"),
            ("residual", "projected"),
            ("residual", "mlp_gate_up"),
            ("residual", "mlp_intermediate"),
            ("residual", "mlp_output"),
            ("residual", "merged"),
            ("normalized", "qkv"),
            ("normalized", "mlp_gate_up"),
            ("normalized", "merged"),
            ("normalized", "aligned"),
            ("normalized", "activated"),
            ("normalized", "output"),
            ("qkv", "attended"),
            ("qkv", "mlp_gate_up"),
            ("attended", "projected"),
            ("attended", "mlp_gate_up"),
            ("projected", "mlp_gate_up"),
            ("projected", "mlp_output"),
            ("mlp_gate_up", "mlp_intermediate"),
            ("mlp_gate_up", "mlp_output"),
            ("mlp_intermediate", "mlp_output"),
            ("merged", "aligned"),
            ("aligned", "activated"),
            ("activated", "output"),
        ) + tuple(
            (left, right)
            for operands in (("query", "key", "value", "attended"),)
            for index, left in enumerate(operands)
            for right in operands[index + 1:]
        )
        for hidden in (4096, 5120):
            layout = layout_module.vision_scratch_layout(MAX_PATCHES, hidden)
            for patches in ALL_PATCH_CAPACITIES:
                for left, right in live_pairs:
                    self.assertTrue(
                        _rows_disjoint(layout, left, right, patches),
                        f"rows({patches}) {left} overlaps {right} at hidden={hidden}",
                    )

    def test_deepseek4_3456_patch_geometry_is_covered(self):
        for patches in DEEPSEEK4_PATCH_CAPACITIES:
            layout = layout_module.vision_scratch_layout(patches, 4096)
            self.assertEqual(len(layout.placements), 16)
            self.assertEqual(layout.total_elements % 8, 0)
            self.assertEqual(layout.placement("query").offset, layout.placement("qkv").offset)
            self.assertEqual(
                layout.placement("key").offset, layout.placement("qkv").offset + patches * 1024
            )
            self.assertEqual(
                layout.placement("value").offset, layout.placement("qkv").offset + 2 * patches * 1024
            )
            self.assertTrue(_disjoint(layout, "normalized", "merged"))
            self.assertTrue(_disjoint(layout, "query", "attended"))

    def test_max_capacity_savings_are_exact(self):
        layout = layout_module.vision_scratch_layout(9216, 5120)
        self.assertEqual(layout.unaliased_bytes, 424_501_248)  # 404.8359375 MiB
        self.assertEqual(layout.total_bytes, 198_180_864)  # 189.0 MiB
        self.assertEqual(layout.saved_bytes, 226_320_384)  # 215.8359375 MiB
        # Interleaved KV page width is 113,920 B.
        self.assertEqual(layout.saved_bytes // 113_920, 1986)

    def test_layout_rejects_non_positive_capacities(self):
        for patches, hidden in ((0, 5120), (-1, 5120), (True, 5120), (9216, 0), (9216, -1), (9216, True)):
            with self.assertRaises(ValueError):
                layout_module.vision_scratch_layout(patches, hidden)


if __name__ == "__main__":
    unittest.main()

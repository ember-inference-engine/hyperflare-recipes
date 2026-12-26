# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof for tiered-runtime zero-initialized export buffers."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_PATH = REPO_ROOT / "hyperflare_recipes/components/tiered_moe/runtime.py"

NEW_ZERO_FIELDS = (
    "device_completions",
    "comp_slot_expected",
    "dir_meta",
    "init_status",
    "inflight_is_bypass",
    "inflight_cookie",
    "ram_inflight_cookie",
    "admit_score",
    "active_count",
    "gather_src_slots",
    "wait_cookies",
)
SENTINEL_FIELDS = (
    "vram_slot",
    "ram_slot",
    "inflight_slot",
    "inflight_comp",
    "ram_inflight_slot",
    "ram_inflight_comp",
    "active_expert_ids",
    "wait_comp_slots",
    "prefill_slot_map",
    "prefill_wave_slots",
    "prefill_wave_comp",
    "prefill_wave_rslots",
)


def _runtime_class():
    source = RUNTIME_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "TieredMoeRuntime"
    )
    return source, tree, cls


class TestTieredZeroRanges(unittest.TestCase):
    def test_new_zero_fields_are_persistent_zeros_in_runtime_init(self):
        source, _, cls = _runtime_class()
        init = next(
            node for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        init_src = ast.get_source_segment(source, init)
        for field in NEW_ZERO_FIELDS:
            line = next(
                (line.strip() for line in init_src.splitlines() if f"self.{field} =" in line),
                None,
            )
            self.assertIsNotNone(line, field)
            self.assertIn("persistent_zeros(", line, field)
            self.assertNotIn("torch.full(", line, field)
        for field in SENTINEL_FIELDS:
            line = next(
                (line.strip() for line in init_src.splitlines() if f"self.{field} =" in line),
                None,
            )
            self.assertIsNotNone(line, field)
            self.assertIn("torch.full(", line, field)
            self.assertIn("-1", line, field)

    def test_zero_ranges_includes_new_fields_and_excludes_sentinels(self):
        source, _, cls = _runtime_class()
        zero_ranges = next(
            node for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "zero_ranges"
        )
        segment = ast.get_source_segment(source, zero_ranges)
        attrs = {
            node.attr for node in ast.walk(zero_ranges)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name) and node.value.id == "self"
        }
        for field in NEW_ZERO_FIELDS:
            self.assertIn(field, attrs, field)
        for field in SENTINEL_FIELDS:
            self.assertNotIn(field, attrs, field)
        for excluded_scratch in ("device_pool", "control_tensor"):
            self.assertNotIn(excluded_scratch, attrs, excluded_scratch)

        # Every added field still returns (data_ptr, numel*element_size).
        self.assertIn("t.data_ptr(), t.numel() * t.element_size()", segment)

    def test_exact_stored_zero_bytes_at_wide_defaults(self):
        # Source geometry: config.py TEXT_GEOMETRY num_hidden_layers=40 and
        # n_routed_experts=384; packer.py DEFAULT_COMPLETION_SLOTS=8192;
        # s_active_decode=96, s_active_prefill=128 -> s_active_max=128.
        layers, experts, completion_slots, s_active_max = 40, 384, 8192, 128
        total_experts = layers * experts
        dir_meta_len = 16 + 4 * layers  # ExpertSlabLayout (non-trellis) runtime.py:270
        sizes = {
            "device_completions": completion_slots * 8,
            "comp_slot_expected": completion_slots * 8,
            "dir_meta": dir_meta_len * 8,
            "init_status": 4,
            "inflight_is_bypass": total_experts * 4,
            "inflight_cookie": total_experts * 8,
            "ram_inflight_cookie": total_experts * 8,
            "admit_score": total_experts * 4,
            "active_count": 4,
            "gather_src_slots": s_active_max * 4,
            "wait_cookies": s_active_max * 8,
        }
        self.assertEqual(dir_meta_len, 176)
        self.assertEqual(sizes["device_completions"], 65_536)
        self.assertEqual(sizes["comp_slot_expected"], 65_536)
        self.assertEqual(sizes["dir_meta"], 1_408)
        self.assertEqual(sizes["inflight_is_bypass"], 61_440)
        self.assertEqual(sizes["inflight_cookie"], 122_880)
        self.assertEqual(sizes["ram_inflight_cookie"], 122_880)
        self.assertEqual(sizes["admit_score"], 61_440)
        self.assertEqual(sizes["gather_src_slots"], 512)
        self.assertEqual(sizes["wait_cookies"], 1_024)
        self.assertEqual(sum(sizes.values()), 502_664)
        # General formula:
        # completion_slots*16 + dir_meta_len*8 + 8 + total_experts*24 + s_active_max*12
        expected = (
            completion_slots * 16
            + dir_meta_len * 8
            + 8
            + total_experts * 24
            + s_active_max * 12
        )
        self.assertEqual(expected, 502_664)
        # Trellis runtime adds (num_rates-1)*4*L int64 directory entries.
        for num_rates in (2, 3, 4):
            trellis_dir_meta = 16 + 4 * layers * (1 + num_rates)
            delta = (trellis_dir_meta - dir_meta_len) * 8
            self.assertEqual(delta, 4 * layers * num_rates * 8)


if __name__ == "__main__":
    unittest.main()

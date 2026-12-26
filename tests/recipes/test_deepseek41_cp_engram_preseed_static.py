# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contract tests for the CP prefill Engram lookup declaration."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_engram_row_shard_lookup():
    name = "hyperflare_recipes.components.engram_row_shard_lookup"
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "hyperflare_recipes/components/engram_row_shard_lookup.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class CpEngramLookupPreseedTests(unittest.TestCase):
    def test_direct_lookup_omits_dead_full_plane_preseed(self):
        lookup = _load_engram_row_shard_lookup()
        self.assertIsNone(
            lookup.cp_engram_lookup_preseed_shape(
                has_engram=True,
                max_cp_tokens=16384,
                direct_row_shard_lookup=True,
            )
        )
        self.assertEqual(
            lookup.cp_engram_lookup_preseed_shape(
                has_engram=True,
                max_cp_tokens=16384,
                direct_row_shard_lookup=False,
            ),
            (16384, 6144),
        )
        self.assertEqual(16384 * 6144 * 2, 192 * (1 << 20))

    def test_fallback_preseed_covers_cp_catalog_capacities(self):
        lookup = _load_engram_row_shard_lookup()
        for cap, mib in ((4096, 48), (8192, 96), (16384, 192)):
            shape = lookup.cp_engram_lookup_preseed_shape(
                has_engram=True,
                max_cp_tokens=cap,
                direct_row_shard_lookup=False,
            )
            self.assertEqual(shape, (cap, 6144))
            self.assertEqual(shape[0] * shape[1] * 2, mib * (1 << 20))
        self.assertIsNone(
            lookup.cp_engram_lookup_preseed_shape(
                has_engram=False, max_cp_tokens=16384, direct_row_shard_lookup=False
            )
        )
        self.assertIsNone(
            lookup.cp_engram_lookup_preseed_shape(
                has_engram=True, max_cp_tokens=0, direct_row_shard_lookup=False
            )
        )

    def test_direct_lookup_gate_fails_closed_without_cuda_inputs(self):
        lookup = _load_engram_row_shard_lookup()
        self.assertFalse(
            lookup.can_use_direct_row_shard_lookup(
                None, tokens=16384, geometry=None, layer=0, device=None
            )
        )
        saved_torch = lookup.torch
        try:
            lookup.torch = None
            self.assertFalse(
                lookup.can_use_direct_row_shard_lookup(
                    None, tokens=16384, geometry=None, layer=0, device=None
                )
            )
        finally:
            lookup.torch = saved_torch

    def test_bootstrap_wires_live_direct_lookup_gate_into_preseed(self):
        source = (REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py").read_text()
        self.assertIn("cp_direct_engram_lookup = bool(", source)
        self.assertIn("direct_engram_lookup=cp_direct_engram_lookup,", source)
        self.assertIn("engram_lookup_shape = cp_engram_lookup_preseed_shape(", source)


if __name__ == "__main__":
    unittest.main()

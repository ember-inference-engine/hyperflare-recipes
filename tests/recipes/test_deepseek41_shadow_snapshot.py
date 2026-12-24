# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Candidate CSF shadow evidence: rank agreement is not checkpoint agreement."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from qualify.deepseek41_dp_ep import _audit_shadow_planes, _require_native_or_unidentified_snapshot
from tests.recipes.test_deepseek41_arm5_elastic_csf_shadows_static import _load_shadow_modules


# Two native layers: only the first is repacked for this elastic candidate.
CHECKPOINT = ((32, 48), (16, 32), "mxfp4")
W13 = "ep_shadow_csf_w13_record_capacity"
W2 = "ep_shadow_csf_w2_record_capacity"
QUANT = "ep_shadow_csf_quantization"


def _rank():
    return {
        "ep_shadow_experts": 1,
        "ep_shadow_layer_experts": [1, 0],
        W13: [32, 0],
        W2: [16, 0],
        QUANT: "mxfp4",
    }


def _audit(ranks, checkpoint=CHECKPOINT, budgets=(1, 0)):
    return _audit_shadow_planes(ranks, cap=1, budgets=budgets, num_layers=2, checkpoint=checkpoint)


class ShadowSnapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, config, _ = _load_shadow_modules()
        name = config.__name__
        if name in sys.modules:
            cls.addClassCleanup(sys.modules.__setitem__, name, sys.modules[name])
        else:
            cls.addClassCleanup(sys.modules.pop, name)
        sys.modules[name] = config

    def test_shadow_cap_depends_on_presence_of_layer_vector(self):
        for cap, budgets in ((64, (1, 0)), (17, (16, 0)), (16, (17, 0)), (65, None)):
            report = {**_rank(), "ep_shadow_experts": cap, "ep_shadow_layer_experts": budgets}
            with self.subTest(cap=cap), self.assertRaisesRegex(AssertionError, "resolved"):
                _audit_shadow_planes([report], cap=cap, budgets=budgets, num_layers=2, checkpoint=None)
        for cap, budgets in ((16, (16, 0)), (64, None)):
            report = {**_rank(), "ep_shadow_experts": cap, "ep_shadow_layer_experts": budgets}
            if budgets is None:
                report.update({W13: [32, 48], W2: [16, 32]})
            self.assertEqual(
                _audit_shadow_planes([report], cap=cap, budgets=budgets, num_layers=2, checkpoint=CHECKPOINT),
                "checkpoint",
            )

    def test_uniform_and_elastic_masks(self):
        self.assertEqual(_audit([_rank(), _rank()]), "checkpoint")
        uniform = {**_rank(), "ep_shadow_layer_experts": None, W13: [32, 48], W2: [16, 32]}
        self.assertEqual(_audit([uniform], budgets=None), "checkpoint")
        with self.assertRaisesRegex(AssertionError, "layer_experts"):
            _audit([uniform])

    def test_unanimous_but_wrong(self):
        for key, value in ((W13, [16, 0]), (W2, [32, 0]), (QUANT, "nvfp4")):
            ranks = [{**_rank(), key: value} for _ in range(4)]
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, "differs from checkpoint"):
                _audit(ranks)

    def test_declared_csf_container_cannot_drop_to_consensus(self):
        _, _, accounting = _load_shadow_modules()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "metadata").mkdir()
            (root / "tensors").mkdir()
            (root / "manifest.json").write_text(json.dumps({
                "schema": "lil-mxfp4-csf-checkpoint/1",
                "shards": [{"file": "broken.safetensors"}],
            }))
            shard = root / "tensors" / "broken.safetensors"
            for state in ("missing", "truncated"):
                if state == "truncated":
                    shard.write_bytes(b"bad")
                for path in (root, root / "metadata"):
                    with self.subTest(state=state, path=path):
                        self.assertIsNone(accounting.inspect_checkpoint_csf_shadow_metadata(path))
                        with self.assertRaisesRegex(AssertionError, "header evidence"):
                            _require_native_or_unidentified_snapshot(path)

    def test_online_compression_checks_both_planes(self):
        self.assertEqual(_audit([_rank(), _rank()], checkpoint=None), "rank_consensus")
        for key, value in ((W13, [48, 0]), (W2, [32, 0]), (QUANT, "nvfp4")):
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, "rank 1: .*rank_consensus"):
                _audit([_rank(), {**_rank(), key: value}], checkpoint=None)

    def test_invalid_values_even_without_headers(self):
        for key, value in (
            (W13, [32, 16]), (W2, [16, False]), (W13, [0, 0]), (W2, [17, 0]),
            (W13, [32.0, 0]), (W2, None), (W2, [16]), (QUANT, None),
            ("ep_shadow_experts", True), ("ep_shadow_layer_experts", [1.0, 0]),
        ):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(AssertionError, "rank 0"):
                _audit([{**_rank(), key: value}], checkpoint=None)
        for budgets in ((0, 0), (2, 0), (True, 0), (1,)):
            with self.subTest(budgets=budgets), self.assertRaisesRegex(AssertionError, "resolved"):
                _audit([_rank()], budgets=budgets)

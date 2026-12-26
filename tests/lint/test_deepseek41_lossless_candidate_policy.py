# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone lossless preflight must audit nested candidate precision policies."""

import unittest

from scripts.deepseek41_lossless_preflight import audit


class LosslessCandidatePolicyTests(unittest.TestCase):
    def test_clean_preparation_does_not_mask_lossy_candidate_policy(self):
        payload = {
            "preparation": {"parameters": [{"name": "ep_dispatch_codec", "value": "mxfp8"}]},
            "model": {
                "candidate": {
                    "dp_ep_audit": {
                        "precision_policy": {"prefill_w4a4_mx": True},
                    },
                },
            },
        }
        issues = audit(payload)
        self.assertEqual(
            issues,
            ["$.model.candidate.dp_ep_audit.precision_policy.prefill_w4a4_mx: lossy opt-in"],
        )

    def test_candidate_only_and_top_level_precision_policy_are_audited(self):
        lossy = {"precision_policy": {"prefill_dma_codec": "mxfp4-a2a"}}
        self.assertEqual(
            audit({"model": {"candidate": lossy}}),
            ["$.model.candidate.precision_policy.prefill_dma_codec='mxfp4-a2a': expected bf16"],
        )
        self.assertEqual(
            audit({"dp_ep_audit": lossy}),
            ["$.dp_ep_audit.precision_policy.prefill_dma_codec='mxfp4-a2a': expected bf16"],
        )

    def test_clean_nested_policy_passes_and_invalid_policy_fails_closed(self):
        clean = {"precision_policy": {"ep_dispatch_codec": "mxfp8"}}
        self.assertEqual(audit(clean), [])
        self.assertEqual(audit({"model": {"candidate": {"dp_ep_audit": clean}}}), [])
        for payload in (
            {"precision_policy": None},
            {"precision_policy": {}},
            {"model": {"candidate": {"dp_ep_audit": {"precision_policy": []}}}},
        ):
            with self.subTest(payload=payload), self.assertRaisesRegex(
                ValueError, "precision_policy: missing policy fields"
            ):
                audit(payload)

    def test_nested_policy_depth_is_bounded(self):
        payload = {"precision_policy": {"ep_dispatch_codec": "mxfp8"}}
        for _ in range(70):
            payload = {"preparation": payload}
        with self.assertRaisesRegex(ValueError, "nested too deeply"):
            audit(payload)

    def test_precision_policy_under_ranks_and_auxiliary_containers_is_audited(self):
        root = {"dp_ep": False, "ep_dispatch_codec": "mxfp8", "ep_combine_codec": "bf16"}
        lossy = {"precision_policy": {"prefill_w4a4_mx": True}}
        for container in ("ep_shadow", "memory_report", "metadata_extra"):
            with self.subTest(container=container):
                self.assertEqual(
                    audit({**root, container: lossy}),
                    [f"$.{container}.precision_policy.prefill_w4a4_mx: lossy opt-in"],
                )
        ranks_payload = {"ranks": [{"rank": 0, "world_size": 1, **root, "dp_ep_audit": lossy}]}
        self.assertEqual(
            audit(ranks_payload),
            ["$.ranks[0].dp_ep_audit.precision_policy.prefill_w4a4_mx: lossy opt-in"],
        )

    def test_parameter_value_nesting_is_bounded_and_cli_fails_cleanly(self):
        import json
        from pathlib import Path
        import subprocess
        import sys
        import tempfile

        nested = {"bool_value": True}
        for _ in range(129):
            nested = {"list_value": {"values": [nested]}}
        payload = {
            "preparation": {"parameters": [{"name": "ep_dispatch_codec", "value": nested}]}
        }
        with self.assertRaisesRegex(ValueError, "parameter value nesting exceeds 128 levels"):
            audit(payload)

        deep_str = (
            '{"preparation":{"parameters":[{"name":"ep_dispatch_codec","value":'
            + '{"list_value":{"values":[' * 1000
            + '{"bool_value":true}'
            + ']}}' * 1000
            + '}]}}'
        )
        script = Path(__file__).resolve().parents[2] / "scripts/deepseek41_lossless_preflight.py"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "deep.json"
            path.write_text(deep_str, encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-S", str(script), str(path)],
                capture_output=True, text=True, timeout=30,
            )
        self.assertEqual(result.returncode, 1, result.stderr + result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("RecursionError", result.stderr)
        doc = json.loads(result.stdout)
        self.assertFalse(doc["ok"])
        self.assertTrue(
            any("parameter value nesting exceeds 128 levels" in issue for issue in doc["issues"]),
            doc["issues"],
        )


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline DeepSeek V4.1 lossless export and TP-reference contracts."""

import gzip
import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from qualify.deepseek41_dp_ep import build_model_subprocess_argv
from scripts.deepseek41_lossless_preflight import CODECS, SWITCHES, audit


class LosslessPreflight(unittest.TestCase):
    def test_aliases_and_inheritance(self):
        self.assertEqual(audit(["--ep-dispatch-codec=bf16", "--prefill-ep-dispatch-codec", "mxfp8"]), [])
        issues = audit(["--ep-combine-codec=mxfp8", "--prefill-ep-combine-codec", "auto"])
        self.assertEqual(len(issues), 2)
        self.assertIn("prefill_ep_combine_codec='mxfp8'", issues[1])
        self.assertTrue(audit(["--prefill-ep-dispatch-codec=mxfp4"]))
        self.assertIn("slab", audit(["--dp-ep", "--prefill-ep-dispatch-codec=bf16"])[0])
        with self.assertRaises(ValueError):
            audit(["--prefill-dma-c=mxfp8"])
        self.assertTrue(audit(["--prefill-ep-combine-codec=mxfp4"]))
        self.assertTrue(audit(["--prefill-dma-codec=mxfp8-2x2"]))

    def test_candidate_and_reference(self):
        def forwarded(role, raw):
            command = build_model_subprocess_argv(
                raw, role=role, gpus=("0",), output_path=Path("out"), trace_path=Path("trace")
            )
            return command[3:command.index("--gpus")]

        for name in SWITCHES:
            flag = name.replace("_", "-")
            on, off = "--" + flag, "--no-" + flag
            with self.subTest(name=name):
                self.assertEqual(audit([on, off]), [])
                self.assertIn(name, audit(forwarded("candidate", [off, on]))[0])
                self.assertEqual(forwarded("reference", [off, on]), [])
        raw = ["--dp-ep", "--ep-combine-codec=mxfp4", "--prefill-dma-codec", "mxfp8",
               "--max-concurrency-per-rank=64"]
        self.assertTrue(audit(forwarded("candidate", raw)))
        self.assertEqual(forwarded("reference", raw), ["--max-concurrency", "64"])

    def test_sources_do_not_mask_each_other(self):
        payload = {
            "argv": [],
            "parallelism": {"ep_combine_codec": "bf16"},
            "parameters": [{"name": "draft_w4a4_mx", "value": True}],
            "memory_report": {"ranks": [dict(CODECS), {**CODECS, "dp_ep_narrow_dma_mxfp8": True}]},
            "tuning_payload": {"dp_ep_verify_tbo": True},
        }
        issues = audit(payload)
        self.assertEqual(len(issues), 3)
        self.assertIn("$.parameters.draft_w4a4_mx: lossy opt-in", issues)
        self.assertIn("$.memory_report.ranks[1].dp_ep_narrow_dma_mxfp8: lossy opt-in", issues)
        self.assertIn("$.tuning_payload.dp_ep_verify_tbo: profile deviation", issues)

    def test_qualification_candidate_overrides_clean_root(self):
        base = {"ep_dispatch_codec": "mxfp8", "ep_combine_codec": "bf16"}
        params = {**base, "prefill_ep_combine_codec": "mxfp8", "prefill_w4a4_mx": True}
        role = {"preparation": {"parameters": params}}
        for payload in (role, {**base, "model": {"candidate": role}}):
            with self.subTest(payload=payload):
                issues = audit(payload)
                self.assertEqual(len(issues), 2)
                self.assertIn(".preparation.parameters.prefill_w4a4_mx", issues[0])
                self.assertIn(".preparation.parameters.prefill_ep_combine_codec", issues[1])

    def test_grouped_rank_coverage(self):
        ranks = [{**CODECS, "dp_ep": True, "rank": index, "world_size": 4} for index in range(4)]
        self.assertEqual(audit({"ranks": ranks[::-1]}), [])
        wrapped = {"argv": [], "group": {"memory_report": {"ranks": ranks}}}
        ranks[2]["draft_w4a4_mx"] = True
        self.assertEqual(audit(wrapped), ["$.group.memory_report.ranks[2].draft_w4a4_mx: lossy opt-in"])
        del ranks[2]["draft_w4a4_mx"]
        for group in (ranks[:1], ranks[:3] + [ranks[0]], ranks[:3] + [dict(CODECS)],
                      ranks[:3] + [{**ranks[3], "rank": 4}], ranks[:3] + [{**ranks[3], "rank": True}]):
            with self.subTest(group=group), self.assertRaises(ValueError):
                audit({"memory_report": {"ranks": group}})
        with self.assertRaisesRegex(ValueError, "world_size"):
            audit({"world_size": 4, "ranks": [dict(CODECS)]})

    def test_unwrapped_rank_needs_both_base_codecs(self):
        sparse = {"dp_ep": True, "ep_dispatch_codec": "mxfp8"}
        self.assertEqual(audit({"parameters": sparse}), [])
        rank = {"rank": 0, "world_size": 4, **sparse}
        for payload in (rank, {"memory_report": rank}, {"ranks": [rank]}):
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "missing ep_combine_codec"):
                audit(payload)
        self.assertEqual(audit({**rank, "ep_combine_codec": "bf16"}), [])

    def test_invalid_reports_do_not_pass(self):
        for data in ({}, {"ranks": []}, {"ranks": [dict(CODECS), {}]}, {"argv": [False]},
                     {"ranks": [{"dp_ep": True, "ep_dispatch_codec": "mxfp8"}]},
                     {"ranks": [{"dp_ep": 1, "ep_dispatch_codec": "mxfp8"}]},
                     {"parameters": [{"name": "draft_w4a4_mx", "value": False}] * 2}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                audit(data)
        self.assertTrue(audit({"prefill_w4a4_mx": 0}))
        self.assertTrue(audit({"ep_combine_codec": None, "dp_ep": True}))
        self.assertEqual(audit({"ep_combine_codec": None, "dp_ep": False}), [])

    def test_typed_preparation_parameters_accept_wrappers_and_keep_conflicts(self):
        typed = {
            "recipe": "deepseek41",
            "parameters": [
                {"key": "ep_dispatch_codec", "scope": "combine",
                 "value": {"string_value": "mxfp8"}},
                {"key": "ep_combine_codec", "scope": "combine",
                 "value": {"string_value": "bf16"}},
                {"key": "draft_w4a4_mx", "scope": "target_weight",
                 "value": {"bool_value": False}},
            ],
        }
        self.assertEqual(audit(typed), [])
        typed["parameters"][2]["value"] = {"bool_value": True}
        self.assertEqual(audit(typed), ["$.parameters.draft_w4a4_mx: lossy opt-in"])
        typed["parameters"][1]["value"] = {"string_value": "mxfp4"}
        issues = audit(typed)
        self.assertEqual(len(issues), 2)
        self.assertTrue(any("ep_combine_codec='mxfp4'" in issue for issue in issues))
        for entries in (
            [{"key": "draft_w4a4_mx", "value": {"bool_value": False}}] * 2,
            [{"name": "draft_w4a4_mx", "key": "prefill_w4a4_mx", "value": False}],
            [{"key": "", "value": False}],
            [{"key": "draft_w4a4_mx", "value": {"bool_value": 1}}],
            [{"key": "draft_w4a4_mx"}],
        ):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                audit({"parameters": entries})
        self.assertEqual(audit({"parameters": [
            {"key": "unknown", "value": {"nested": "ignored"}},
            {"key": "ep_combine_codec", "value": {"string_value": "bf16"}},
        ]}), [])

    def test_gzip_exit_status(self):
        script = Path(__file__).resolve().parents[2] / "scripts/deepseek41_lossless_preflight.py"
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json.gz"
            for text, status in [('[]', 0), ('["--draft-w4a4-mx"]', 1),
                                 ('{"draft_w4a4_mx":true,"draft_w4a4_mx":false}', 1)]:
                path.write_bytes(gzip.compress(text.encode()))
                run = subprocess.run([sys.executable, script, path], capture_output=True, text=True)
                self.assertEqual(run.returncode, status, run.stderr)
                self.assertIs(json.loads(run.stdout)["ok"], status == 0)

    @unittest.skipUnless(importlib.util.find_spec("ignition"), "requires ignition")
    def test_recipe_defaults(self):
        from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters

        params = DeepSeek41Parameters()
        self.assertEqual({key: getattr(params, key) for key in CODECS}, CODECS)
        for key in SWITCHES:
            self.assertIs(getattr(params, key), False, key)
        self.assertEqual(params.effective_prefill_ep_dispatch_codec, "mxfp8")
        self.assertEqual(params.effective_prefill_ep_combine_codec, "bf16")

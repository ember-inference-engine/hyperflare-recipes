# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for the optional expected-graphs pre-export gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_pre_export_suite.py"
_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_pre_export_expected_graphs_test", SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
suite = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = suite
_SPEC.loader.exec_module(suite)

PARALLELISM = {
    "attention_parallel": "tp",
    "expert_parallel": "tp",
    "dp_world_size": 1,
    "ep_world_size": 1,
}


def _report(*, inspect_graphs=277, expected_graphs=277, graphs=None):
    inspection = {"directory": {"graphs": inspect_graphs}, "parallelism": PARALLELISM}
    return suite.build_report(
        argv_payload=[],
        metadata={"parallelism": PARALLELISM},
        inspection=inspection,
        graphs=graphs,
        expected_graphs=expected_graphs,
    )


class ExpectedGraphsTests(unittest.TestCase):
    def test_matching_count_passes_and_mismatch_fails(self):
        report = _report()
        self.assertEqual(report["exit_code"], 0, report)
        self.assertEqual(report["gates"]["expected_graphs"]["status"], "pass")
        self.assertEqual(report["gates"]["expected_graphs"]["observed"], {"inspect": 277})

        mismatch = _report(inspect_graphs=276)
        self.assertEqual(mismatch["exit_code"], 1, mismatch)
        gate = mismatch["gates"]["expected_graphs"]
        self.assertEqual(gate["status"], "fail")
        self.assertIn("inspect.directory.graphs 276 does not match expected 277", gate["issues"])

    def test_graphs_directory_count_is_checked_and_must_agree(self):
        same = suite.build_report(
            argv_payload=[], metadata={"parallelism": PARALLELISM},
            graphs={"directory": {"graphs": 277},
                    "rank_views": [{"rank": 0, "graphs": ["decode8"]}]},
            expected_graphs=277,
        )
        self.assertEqual(same["exit_code"], 0, same)
        self.assertEqual(same["gates"]["expected_graphs"]["observed"], {"graphs": 277})
        inspection = {
            "package_id": "package-1",
            "directory": {"graphs": 277},
            "parallelism": PARALLELISM,
        }
        disagreement = suite.build_report(
            argv_payload=[], metadata={"parallelism": PARALLELISM},
            inspection=inspection,
            graphs={
                "package_id": "package-1",
                "directory": {"graphs": 276},
                "rank_views": [{"rank": 0, "graphs": ["decode8"]}],
            },
            expected_graphs=277,
        )
        gate = disagreement["gates"]["expected_graphs"]
        self.assertEqual(disagreement["exit_code"], 1, disagreement)
        self.assertEqual(gate["status"], "fail")
        self.assertIn(
            "inspect.directory.graphs 277 disagrees with graphs.directory.graphs 276",
            gate["issues"],
        )

    def test_invalid_expected_or_missing_directory_is_invalid(self):
        for expected in (0, -1, True, "277"):
            with self.subTest(expected=expected):
                report = _report(expected_graphs=expected)
                self.assertEqual(report["exit_code"], 2)
                self.assertEqual(report["gates"]["expected_graphs"]["status"], "invalid")
        for count in (None, -1, True, "277"):
            with self.subTest(count=count):
                report = _report(inspect_graphs=count)
                self.assertEqual(report["exit_code"], 2)
                self.assertEqual(report["gates"]["expected_graphs"]["status"], "invalid")
        no_directory = suite.build_report(
            argv_payload=[], metadata={"parallelism": PARALLELISM},
            inspection={"parallelism": PARALLELISM}, expected_graphs=277,
        )
        self.assertEqual(no_directory["exit_code"], 2)
        self.assertEqual(no_directory["gates"]["expected_graphs"]["status"], "invalid")
        rank_views = suite.build_report(
            argv_payload=[], metadata={"parallelism": PARALLELISM},
            graphs={"rank_views": [{"rank": 0, "graphs": ["decode8"]}]},
            expected_graphs=1,
        )
        self.assertEqual(rank_views["exit_code"], 2)
        self.assertEqual(rank_views["gates"]["expected_graphs"]["status"], "invalid")

    def test_cli_expected_graphs_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = root / "metadata.json"
            inspect = root / "inspect.json"
            metadata.write_text(json.dumps({"parallelism": PARALLELISM}))
            inspect.write_text(json.dumps(
                {"directory": {"graphs": 277}, "parallelism": PARALLELISM}
            ))
            command = [sys.executable, SCRIPT_PATH, "--metadata", metadata,
                       "--inspect", inspect, "--expected-graphs"]
            passed = subprocess.run([*command, "277"], capture_output=True, text=True)
            self.assertEqual(passed.returncode, 0, passed.stderr + passed.stdout)
            mismatch = subprocess.run([*command, "276"], capture_output=True, text=True)
            self.assertEqual(mismatch.returncode, 1, mismatch.stderr + mismatch.stdout)
            invalid = subprocess.run([*command, "0"], capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2, invalid.stderr + invalid.stdout)
            self.assertIn("must be a positive integer", invalid.stdout + invalid.stderr)


if __name__ == "__main__":
    unittest.main()

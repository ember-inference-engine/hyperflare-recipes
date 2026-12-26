# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Deeply nested export metadata must fail as exit-2 input, never a traceback."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_GATE = REPO_ROOT / "scripts/deepseek41_manifest_gate.py"
PRE_EXPORT_SUITE = REPO_ROOT / "scripts/deepseek41_pre_export_suite.py"


def _nested_preparation(depth: int) -> str:
    payload: object = "leaf"
    for _ in range(depth):
        payload = {"preparation": payload}
    return json.dumps(payload)


class ManifestNestingTests(unittest.TestCase):
    def test_deep_metadata_fails_cleanly_in_both_clis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            metadata = Path(tmp) / "deep.json"
            metadata.write_text(_nested_preparation(1000), encoding="utf-8")
            for script, args in (
                (MANIFEST_GATE, [str(metadata)]),
                (PRE_EXPORT_SUITE, ["--metadata", str(metadata)]),
            ):
                with self.subTest(script=script.name):
                    result = subprocess.run(
                        [sys.executable, str(script), *args],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 2, result.stderr + result.stdout)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertNotIn("RecursionError", result.stderr)
            result = subprocess.run(
                [sys.executable, str(MANIFEST_GATE), str(metadata)],
                capture_output=True, text=True, check=False,
            )
            self.assertIn("nesting exceeds", result.stderr)

    def test_deep_proto_list_value_fails_cleanly(self) -> None:
        value: object = {"string_value": "leaf"}
        for _ in range(600):
            value = {"list_value": {"values": [value]}}
        payload = {"parameters": [{"name": "ep_dispatch_codec", "value": value}]}
        with tempfile.TemporaryDirectory() as tmp:
            metadata = Path(tmp) / "deep-value.json"
            metadata.write_text(json.dumps(payload), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(MANIFEST_GATE), str(metadata)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 2, result.stderr + result.stdout)
            self.assertNotIn("Traceback", result.stderr)
            self.assertIn("nested too deeply", result.stderr)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for the shadow-profile trace JSONL reader."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/deepseek41_shadow_profile.py"
SPEC = importlib.util.spec_from_file_location("deepseek41_shadow_profile_under_test", SCRIPT)
PROFILE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PROFILE
SPEC.loader.exec_module(PROFILE)
OWNERS = [expert % 4 for expert in range(PROFILE.EXPERTS)]


def _route(layer, **overrides):
    row = {
        "layer": layer,
        "rank": 0,
        "expert_ids": [1, 2, 3, 4, 5, 6],
        "count": 3,
    }
    row.update(overrides)
    return json.dumps(row)


def _write_valid_trace(path):
    path.write_text("\n".join(_route(layer) for layer in range(PROFILE.LAYERS)) + "\n", encoding="utf-8")


class ShadowProfileReaderTests(unittest.TestCase):
    def test_valid_trace_parses_counts_and_peer_bundles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            _write_valid_trace(path)
            frequencies, groups = PROFILE._read_routes(path, OWNERS, 4)
        for layer in range(PROFILE.LAYERS):
            for expert in (1, 2, 3, 4, 5, 6):
                self.assertEqual(frequencies[layer][expert], 3)
            # Peers 1,2,3 (owners 1,2,3); experts 4,5,6 are local or paired.
            self.assertEqual(groups[layer][0][(1 << 1) | (1 << 5)], 3)
            self.assertEqual(groups[layer][0][(1 << 2) | (1 << 6)], 3)
            self.assertEqual(groups[layer][0][1 << 3], 3)

    def test_fifo_rejected_without_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "trace.fifo"
            os.mkfifo(fifo)
            result = subprocess.run(
                [sys.executable, "-S", str(SCRIPT), str(fifo), "--ep-shadow-experts", "1"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("must be a regular file", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_directory_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                PROFILE._read_routes(Path(tmp), OWNERS, 4)

    def test_oversize_file_and_line_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            _write_valid_trace(path)
            old_limit = PROFILE.MAX_TRACE_BYTES
            PROFILE.MAX_TRACE_BYTES = 64
            try:
                with self.assertRaisesRegex(ValueError, "too large"):
                    PROFILE._read_routes(path, OWNERS, 4)
            finally:
                PROFILE.MAX_TRACE_BYTES = old_limit

            long_line = Path(tmp) / "long.jsonl"
            long_line.write_bytes(b"{" + b" " * (PROFILE.MAX_TRACE_LINE_BYTES + 1) + b"}")
            with self.assertRaisesRegex(ValueError, "route line is too large"):
                PROFILE._read_routes(long_line, OWNERS, 4)

    def test_malformed_jsonl_lines_fail_cleanly(self):
        cases = [
            ('{"layer":0,"layer":0,"rank":0,"expert_ids":[1,2,3,4,5,6],"count":1}', "duplicate JSON key"),
            ('{"layer":0,"rank":0,"expert_ids":[1,2,3,4,5,6],"count":NaN}', "non-finite JSON constant"),
            ('{"layer":0,"rank":0,"expert_ids":[1,2,3,4,5,6],"count":1e999}', "non-finite JSON number"),
            (b"\xff\xfe", "not valid UTF-8"),
            ("{bad", "invalid route JSON"),
            ("[1, 2]", "expected a route object"),
            (b"[" * 20000 + b"]" * 20000, "nesting is too deep"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            for content, message in cases:
                with self.subTest(message=message):
                    if isinstance(content, bytes):
                        path.write_bytes(content + b"\n")
                    else:
                        path.write_text(content + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        PROFILE._read_routes(path, OWNERS, 4)

    def test_mid_read_change_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            _write_valid_trace(path)
            real_read = PROFILE.os.read
            calls = {"count": 0}

            def mutating_read(fd, length):
                chunk = real_read(fd, length)
                if calls["count"] == 0:
                    calls["count"] += 1
                    with path.open("ab") as stream:
                        stream.write(b"\n")
                return chunk

            with mock.patch.object(PROFILE.os, "read", side_effect=mutating_read):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    PROFILE._read_routes(path, OWNERS, 4)


if __name__ == "__main__":
    unittest.main()

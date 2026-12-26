# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed input snapshot tests for deepseek41_lossless_preflight."""

import gzip
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from scripts import deepseek41_lossless_preflight as preflight


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/deepseek41_lossless_preflight.py"


class LosslessInputReader(unittest.TestCase):
    def _run_cli(self, path: Path):
        return subprocess.run(
            [sys.executable, SCRIPT, str(path)],
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_regular_and_gzip_inputs_keep_audit_status(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean = root / "clean.json"
            clean.write_text('{"ep_combine_codec": "bf16"}', encoding="utf-8")
            flagged = root / "flagged.json"
            flagged.write_text('{"draft_w4a4_mx": true}', encoding="utf-8")
            clean_gz = root / "clean.json.gz"
            clean_gz.write_bytes(gzip.compress(clean.read_bytes()))
            for path, status in ((clean, 0), (flagged, 1), (clean_gz, 0)):
                with self.subTest(path=path.name):
                    run = self._run_cli(path)
                    self.assertEqual(run.returncode, status, run.stderr)
                    self.assertIs(json.loads(run.stdout)["ok"], status == 0)

    def test_stable_symlink_accepted_and_dangling_or_target_swap_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.json"
            target.write_text('{"ep_combine_codec": "bf16"}', encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(target)
            self.assertEqual(preflight._read_input(link), {"ep_combine_codec": "bf16"})
            dangling = root / "dangling.json"
            dangling.symlink_to(root / "missing.json")
            with self.assertRaisesRegex(ValueError, "failed to read export JSON|must be a regular file"):
                preflight._read_input(dangling)
            run = self._run_cli(dangling)
            self.assertEqual(run.returncode, 1, run.stderr)

            replacement = root / "replacement.json"
            replacement.write_text('{"draft_w4a4_mx": true}', encoding="utf-8")
            real_lstat = os.lstat
            calls = {"n": 0}

            def swap_target_on_post_lstat(p):
                st = real_lstat(p)
                calls["n"] += 1
                if calls["n"] == 2:
                    os.replace(replacement, target)
                return st

            with mock.patch.object(preflight.os, "lstat", side_effect=swap_target_on_post_lstat):
                with self.assertRaisesRegex(ValueError, "export JSON changed while reading"):
                    preflight._read_input(link)
            self.assertEqual(run.stderr, "")
            self.assertFalse(json.loads(run.stdout)["ok"])

    def test_fifo_input_is_rejected_without_blocking(self):
        with TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "input.json"
            os.mkfifo(fifo)
            run = self._run_cli(fifo)
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertEqual(run.stderr, "")
            report = json.loads(run.stdout)
            self.assertFalse(report["ok"])
            self.assertIn("must be a regular file", report["issues"][0])

    def test_oversized_regular_file_is_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "large.json"
            with path.open("wb") as stream:
                stream.truncate(preflight.MAX_INPUT_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "export JSON exceeds 128 MiB"):
                preflight._read_input(path)

    def test_post_read_path_replacement_is_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "report.json"
            path.write_text('{"ep_combine_codec": "bf16"}', encoding="utf-8")
            replacement = root / "replacement.json"
            replacement.write_text('{"draft_w4a4_mx": true}', encoding="utf-8")
            real_lstat = os.lstat

            def replace_before_stat(target):
                os.replace(replacement, path)
                return real_lstat(target)

            with mock.patch.object(preflight.os, "lstat", side_effect=replace_before_stat):
                with self.assertRaisesRegex(ValueError, "export JSON changed while reading"):
                    preflight._read_input(path)

    def test_gzip_expansion_is_bounded(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bomb.json.gz"
            path.write_bytes(gzip.compress(b"0" * 1024))
            with mock.patch.object(preflight, "MAX_INPUT_BYTES", 256):
                with self.assertRaisesRegex(ValueError, "expanded export JSON exceeds 128 MiB"):
                    preflight._read_input(path)

    def test_deeply_nested_json_fails_closed(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "deep.json"
            path.write_text("[" * 20000 + "]" * 20000, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON nesting exceeds parser limit"):
                preflight._read_input(path)


if __name__ == "__main__":
    unittest.main()

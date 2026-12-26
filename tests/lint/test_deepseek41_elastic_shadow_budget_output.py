# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""The elastic budget planner must fail closed on non-regular --output paths."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts/deepseek41_elastic_shadow_budget.py"
COUNTS = {"counts": [[10, 0, 0, 0, 0, 0, 0, 0]] * 4}


class ElasticShadowBudgetOutputTests(unittest.TestCase):
    def _run(self, root: Path, output: Path, *, timeout: float = 10.0):
        counts = root / "counts.json"
        counts.write_text(json.dumps(COUNTS), encoding="utf-8")
        return subprocess.run(
            [
                sys.executable, str(SCRIPT), str(counts),
                "--ep-shadow-experts", "2", "--reclaim-kv-pages", "10",
                "--kv-page-bytes", "1000000", "--budget-only-profile",
                "--output", str(output),
            ],
            capture_output=True, text=True, check=False, timeout=timeout,
        )

    def test_regular_output_and_overwrite_match_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counts = root / "counts.json"
            counts.write_text(json.dumps(COUNTS), encoding="utf-8")
            stdout = subprocess.run(
                [sys.executable, str(SCRIPT), str(counts),
                 "--ep-shadow-experts", "2", "--reclaim-kv-pages", "10",
                 "--kv-page-bytes", "1000000", "--budget-only-profile"],
                capture_output=True, text=True, check=True,
            ).stdout
            output = root / "profile.json"
            first = self._run(root, output)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), stdout)
            output.write_text("stale", encoding="utf-8")
            second = self._run(root, output)
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), stdout)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), json.loads(stdout))

    def test_symlink_to_regular_file_preserves_target_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.json"
            target.write_bytes(b"placeholder")
            link = root / "link.json"
            link.symlink_to(target)
            result = self._run(root, link)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["shadow_experts"],
                             json.loads(result.stderr.splitlines()[-1])["budgets"])

    def test_directory_and_missing_parent_fail_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = self._run(root, root)
            self.assertEqual(directory.returncode, 2, directory.stderr)
            self.assertIn("deepseek41_elastic_shadow_budget.py: error:", directory.stderr)
            self.assertNotIn("Traceback", directory.stderr)
            missing = self._run(root, root / "missing" / "profile.json")
            self.assertEqual(missing.returncode, 2, missing.stderr)
            self.assertNotIn("Traceback", missing.stderr)

    def test_fifo_output_does_not_block_and_rejects_non_regular(self) -> None:
        if not hasattr(os, "mkfifo"):
            self.skipTest("mkfifo is not available on this platform")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "profile.json"
            os.mkfifo(fifo)
            started = time.monotonic()
            result = self._run(root, fifo, timeout=5.0)
            self.assertLess(time.monotonic() - started, 3.0)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertNotIn("Traceback", result.stderr)

            read_fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
            try:
                with_reader = self._run(root, fifo, timeout=5.0)
            finally:
                os.close(read_fd)
            self.assertEqual(with_reader.returncode, 2, with_reader.stderr)
            self.assertIn("regular file", with_reader.stderr)
            self.assertNotIn("Traceback", with_reader.stderr)


if __name__ == "__main__":
    unittest.main()

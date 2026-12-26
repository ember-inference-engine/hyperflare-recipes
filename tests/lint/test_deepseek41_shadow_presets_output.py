# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""The shadow-preset materializer must fail closed on non-regular --output paths."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts/deepseek41_shadow_presets.py"


def _run(*args: str, timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, check=False, timeout=timeout,
    )


class ShadowPresetsOutputTests(unittest.TestCase):
    def test_nested_output_and_overwrite_are_regular_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "nested" / "k2.json"
            first = _run("--preset", "k2", "--output", str(output))
            self.assertEqual(first.returncode, 0, first.stderr)
            expected = _run("--preset", "k2").stdout
            self.assertEqual(output.read_text(encoding="utf-8"), expected)

            output.write_text("stale", encoding="utf-8")
            second = _run("--preset", "k4", "--output", str(output))
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), _run("--preset", "k4").stdout)

    def test_symlink_to_regular_file_preserves_target_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.json"
            target.write_text("placeholder", encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(target)
            result = _run("--preset", "k6", "--output", str(link))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(target.read_text(encoding="utf-8"), _run("--preset", "k6").stdout)

    def test_directory_output_fails_cleanly_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = _run("--preset", "k2", "--output", tmp)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("deepseek41-shadow-presets:", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_fifo_output_does_not_block_and_rejects_non_regular(self) -> None:
        if not hasattr(os, "mkfifo"):
            self.skipTest("mkfifo is not available on this platform")
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "preset.json"
            os.mkfifo(fifo)
            started = time.monotonic()
            result = _run("--preset", "k2", "--output", str(fifo), timeout=5.0)
            self.assertLess(time.monotonic() - started, 3.0)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("deepseek41-shadow-presets:", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

            read_fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
            try:
                with_open_reader = _run("--preset", "k2", "--output", str(fifo), timeout=5.0)
            finally:
                os.close(read_fd)
            self.assertEqual(with_open_reader.returncode, 2, with_open_reader.stderr)
            self.assertIn("regular file", with_open_reader.stderr)
            self.assertNotIn("Traceback", with_open_reader.stderr)


if __name__ == "__main__":
    unittest.main()

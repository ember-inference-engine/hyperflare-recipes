# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only input bounds and JSON strictness tests for lossless preflight."""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_lossless_preflight.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_lossless_preflight_input_test", SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
preflight = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = preflight
_SPEC.loader.exec_module(preflight)


class LosslessPreflightInputTests(unittest.TestCase):
    def test_non_finite_numbers_are_rejected_even_outside_policy_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            for token in ("NaN", "Infinity", "-Infinity", "1e999"):
                with self.subTest(token=token):
                    path.write_text(
                        '{"ep_dispatch_codec":"bf16","unrelated":' + token + "}",
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ValueError, "non-finite JSON number"):
                        preflight._read_input(path)
            path.write_text('{"ep_dispatch_codec":"bf16","unrelated":NaN}', encoding="utf-8")
            run = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertFalse(json.loads(run.stdout)["ok"])
            self.assertNotIn("Traceback", run.stderr)

    def test_on_disk_and_expanded_gzip_inputs_are_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved = preflight.MAX_INPUT_BYTES
            try:
                preflight.MAX_INPUT_BYTES = 64
                plain = root / "large.json"
                plain.write_bytes(b" " * 65)
                with self.assertRaisesRegex(ValueError, "export JSON exceeds 128 MiB"):
                    preflight._read_input(plain)

                bomb = root / "bomb.json.gz"
                compressed = gzip.compress(b" " * 200)
                self.assertLess(len(compressed), preflight.MAX_INPUT_BYTES)
                bomb.write_bytes(compressed)
                with self.assertRaisesRegex(ValueError, "expanded export JSON exceeds 128 MiB"):
                    preflight._read_input(bomb)

                valid = root / "valid.json.gz"
                payload = json.dumps(["--ep-dispatch-codec=bf16"]).encode()
                valid.write_bytes(gzip.compress(payload))
                self.assertEqual(preflight._read_input(valid), ["--ep-dispatch-codec=bf16"])
            finally:
                preflight.MAX_INPUT_BYTES = saved

    def test_duplicate_keys_still_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.json"
            path.write_text('{"draft_w4a4_mx":true,"draft_w4a4_mx":false}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                preflight._read_input(path)

    def test_fifo_and_directory_fail_closed_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "fifo.json"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "regular file"):
                preflight._read_input(fifo)
            with self.assertRaisesRegex(ValueError, "regular file"):
                preflight._read_input(root)
            run = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(fifo)],
                capture_output=True, text=True, check=False, timeout=5,
            )
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertNotIn("Traceback", run.stderr)
            receipt = json.loads(run.stdout)
            self.assertFalse(receipt["ok"])
            self.assertTrue(any("regular file" in issue for issue in receipt["issues"]))

    def test_symlink_to_regular_is_valid_and_changes_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real.json"
            real.write_text('{"ep_combine_codec":"bf16"}', encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(real)
            self.assertEqual(preflight._read_input(link), {"ep_combine_codec": "bf16"})

            info = os.stat(real)
            changed = SimpleNamespace(
                st_dev=info.st_dev, st_ino=info.st_ino, st_size=info.st_size,
                st_mtime_ns=info.st_mtime_ns + 1, st_ctime_ns=info.st_ctime_ns,
            )
            with mock.patch.object(preflight.os, "stat", return_value=changed):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    preflight._read_input(real)


if __name__ == "__main__":
    unittest.main()

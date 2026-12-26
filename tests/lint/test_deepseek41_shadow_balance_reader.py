# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for the shadow-balance counts reader."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_shadow_balance.py"

_SPEC = importlib.util.spec_from_file_location("_deepseek41_shadow_balance_reader_test", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
balance = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = balance
_SPEC.loader.exec_module(balance)


class ShadowBalanceReaderTests(unittest.TestCase):
    def test_reads_valid_counts_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.json"
            payload = [[[0] * balance.EXPERTS for _ in range(2)] for _ in range(balance.LAYERS)]
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(balance._read_counts(path), payload)

    def test_rejects_fifo_without_blocking_and_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "counts.fifo"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                balance._read_counts(fifo)
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                balance._read_counts(Path(tmp))

    def test_rejects_oversized_duplicate_nonfinite_and_deep_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.json"
            path.write_text("[]", encoding="utf-8")
            original = balance.MAX_COUNTS_BYTES
            try:
                balance.MAX_COUNTS_BYTES = 1
                with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                    balance._read_counts(path)
            finally:
                balance.MAX_COUNTS_BYTES = original
            for text in (
                '{"a": 1, "a": 2}',
                '{"a": NaN}',
                '{"a": Infinity}',
                '{"a": 1e999}',
                "[" * 20000 + "]" * 20000,
            ):
                with self.subTest(text=text[:30]):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        balance._read_counts(path)

    def test_rejects_changed_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.json"
            path.write_text("[]", encoding="utf-8")
            stream_type = balance.os.fdopen

            class MutatingStream:
                def __init__(self, wrapped, target):
                    self._wrapped = wrapped
                    self._target = target

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return self._wrapped.__exit__(*exc)

                def fileno(self):
                    return self._wrapped.fileno()

                def read(self, size):
                    raw = self._wrapped.read(size)
                    self._target.write_text(" []]", encoding="utf-8")
                    return raw

            balance.os.fdopen = lambda fd, mode: MutatingStream(stream_type(fd, mode), path)
            try:
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    balance._read_counts(path)
            finally:
                balance.os.fdopen = stream_type

    def test_rejects_path_replacement_after_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "counts.json"
            replacement = root / "counts.new.json"
            old_payload = [[[1] * balance.EXPERTS for _ in range(2)] for _ in range(balance.LAYERS)]
            new_payload = [[[9] * balance.EXPERTS for _ in range(2)] for _ in range(balance.LAYERS)]
            path.write_text(json.dumps(old_payload), encoding="utf-8")
            replacement.write_text(json.dumps(new_payload), encoding="utf-8")
            real_fstat = os.fstat
            calls = {"count": 0}

            def fstat_replacing_path(fd):
                if calls["count"] == 0:
                    calls["count"] += 1
                    os.replace(replacement, path)
                return real_fstat(fd)

            with mock.patch.object(balance.os, "fstat", side_effect=fstat_replacing_path):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    balance._read_counts(path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), new_payload)

    def test_rejects_symlink_and_removed_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "counts.json"
            link = root / "counts-link.json"
            target.write_text("[]", encoding="utf-8")
            link.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                balance._read_counts(link)
            path = root / "gone.json"
            path.write_text("[]", encoding="utf-8")
            real_fstat = os.fstat
            calls = {"count": 0}

            def fstat_removing_path(fd):
                if calls["count"] == 0:
                    calls["count"] += 1
                    path.unlink()
                return real_fstat(fd)

            with mock.patch.object(balance.os, "fstat", side_effect=fstat_removing_path):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    balance._read_counts(path)
    def test_main_reports_invalid_counts_as_parser_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.json"
            path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
            stderr = io.StringIO()
            old_argv = sys.argv
            sys.argv = ["deepseek41_shadow_balance.py", str(path), "--ep-shadow-experts", "1"]
            try:
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                    balance.main()
            finally:
                sys.argv = old_argv
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("duplicate JSON field", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()

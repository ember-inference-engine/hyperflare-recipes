# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib tests for the fail-closed DeepSeek V4.1 shadow-wave trace reader."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_shadow_wave.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_shadow_wave_path_identity_test", SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
wave = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wave)


def _trace_text(*, experts=(0, 1, 2, 3, 4, 5), count=1):
    return "".join(
        json.dumps(
            {
                "wave": 0,
                "layer": layer,
                "rank": 0,
                "expert_ids": list(experts),
                "count": count,
            }
        )
        + "\n"
        for layer in range(wave.LAYERS)
    )


class ShadowWaveTracePathIdentityTests(unittest.TestCase):
    def test_valid_regular_trace_reads_all_layers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.write_text(_trace_text(), encoding="utf-8")
            layers = list(wave.read_trace(path, [0] * wave.EXPERTS, 1))
        self.assertEqual(len(layers), wave.LAYERS)
        self.assertTrue(all(frequency for _, frequency in layers))

    def test_path_replaced_during_read_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            replacement = Path(directory) / "replacement.jsonl"
            path.write_text(_trace_text(), encoding="utf-8")
            replacement.write_text(_trace_text(count=2), encoding="utf-8")
            real_read = os.read
            replaced = False

            def swap_after_first_read(fd, size):
                nonlocal replaced
                chunk = real_read(fd, size)
                if not replaced:
                    replaced = True
                    os.replace(replacement, path)
                return chunk

            with mock.patch.object(wave.os, "read", side_effect=swap_after_first_read):
                with self.assertRaisesRegex(ValueError, "trace changed while reading"):
                    wave.read_trace(path, [0] * wave.EXPERTS, 1)
            self.assertTrue(replaced)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8").splitlines()[0])["count"], 2)

    def test_symlink_trace_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            real = Path(directory) / "real.jsonl"
            link = Path(directory) / "trace.jsonl"
            real.write_text(_trace_text(), encoding="utf-8")
            os.symlink(real, link)
            with self.assertRaisesRegex(ValueError, "cannot open trace"):
                wave.read_trace(link, [0] * wave.EXPERTS, 1)

    def test_directory_trace_is_rejected_as_non_regular(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.mkdir()
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                wave.read_trace(path, [0] * wave.EXPERTS, 1)

    def test_fifo_trace_is_rejected_without_blocking(self) -> None:
        if not hasattr(os, "mkfifo"):
            self.skipTest("mkfifo unavailable")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            os.mkfifo(path)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                wave.read_trace(path, [0] * wave.EXPERTS, 1)

    def test_oversized_sparse_trace_is_rejected_before_reading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            with path.open("wb") as stream:
                stream.truncate(wave.MAX_TRACE_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                wave.read_trace(path, [0] * wave.EXPERTS, 1)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for the shadow-manifest metadata snapshot reader."""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_shadow_manifest_audit.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_shadow_manifest_reader_test", SCRIPT_PATH,
)
assert _SPEC is not None and _SPEC.loader is not None
reader_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(reader_mod)


class ShadowManifestReaderTests(unittest.TestCase):
    def test_reads_stable_plain_and_gzip_metadata(self) -> None:
        payload = {"parallelism": {"ep_shadow_experts": 2}}
        expected = json.dumps(payload).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            plain = Path(tmp) / "manifest.json"
            plain.write_bytes(expected)
            self.assertEqual(reader_mod._read_bytes(plain, metadata=True), expected)
            compressed = Path(tmp) / "inspect.json.gz"
            compressed.write_bytes(gzip.compress(expected))
            self.assertEqual(reader_mod._read_bytes(compressed, metadata=True), expected)

    def test_rejects_fifo_directory_and_oversized_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "fifo.json"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                reader_mod._read_bytes(fifo, metadata=True)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                reader_mod._read_bytes(Path(tmp), metadata=True)
            large = Path(tmp) / "large.json"
            with large.open("wb") as stream:
                stream.truncate((128 << 20) + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                reader_mod._read_bytes(large, metadata=True)

    def test_rejects_path_replacement_after_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "metadata.json"
            replacement = Path(tmp) / "replacement.json"
            target.write_bytes(b'{"ep_shadow_experts": 2}')
            replacement.write_bytes(b'{"ep_shadow_experts": 4}')
            real_fstat = reader_mod.os.fstat
            real_replace = os.replace
            calls = {"count": 0}

            def replacing_fstat(fd: int):
                result = real_fstat(fd)
                calls["count"] += 1
                if calls["count"] == 2:
                    real_replace(replacement, target)
                return result

            with mock.patch.object(reader_mod.os, "fstat", side_effect=replacing_fstat):
                with self.assertRaisesRegex(ValueError, "input (?:size )?changed while reading"):
                    reader_mod._read_bytes(target, metadata=True)
            self.assertEqual(calls["count"], 2)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["ep_shadow_experts"], 4)

    def test_rejects_fd_identity_change_during_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "metadata.json"
            target.write_bytes(b"{}")
            real_fstat = reader_mod.os.fstat
            calls = {"count": 0}

            def ctime_changing_fstat(fd: int):
                result = real_fstat(fd)
                calls["count"] += 1
                if calls["count"] == 2:
                    return SimpleNamespace(
                        st_mode=result.st_mode,
                        st_dev=result.st_dev,
                        st_ino=result.st_ino,
                        st_size=result.st_size,
                        st_mtime_ns=result.st_mtime_ns,
                        st_ctime_ns=result.st_ctime_ns + 1,
                    )
                return result

            with mock.patch.object(reader_mod.os, "fstat", side_effect=ctime_changing_fstat):
                with self.assertRaisesRegex(ValueError, "input size changed while reading"):
                    reader_mod._read_bytes(target, metadata=True)


if __name__ == "__main__":
    unittest.main()

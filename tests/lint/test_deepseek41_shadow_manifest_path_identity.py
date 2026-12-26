# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for the shadow manifest audit input path-identity reader."""

from __future__ import annotations

import gzip
import importlib.util
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_shadow_manifest_audit.py"


def _load_gate():
    spec = importlib.util.spec_from_file_location(
        "_deepseek41_shadow_manifest_path_identity_test", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ShadowManifestPathIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gate = _load_gate()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_plain_gzip_profile_and_stable_symlink_round_trip(self) -> None:
        payload = b'{"parallelism":{"ep_shadow_experts":0}}'
        plain = self.root / "metadata.json"
        plain.write_bytes(payload)
        self.assertEqual(self.gate._read_bytes(plain), payload)
        self.assertEqual(self.gate._read_bytes(plain, metadata=True), payload)
        compressed = self.root / "metadata.json.gz"
        compressed.write_bytes(gzip.compress(payload))
        self.assertEqual(self.gate._read_bytes(compressed, metadata=True), payload)
        link = self.root / "metadata-link.json"
        link.symlink_to(plain.name)
        self.assertEqual(self.gate._read_bytes(link), payload)
        self.assertEqual(self.gate._read_bytes(link, metadata=True), payload)
        profile = self.root / "profile.json"
        profile.write_bytes(b'[{"counts":[1]}]')
        self.assertEqual(self.gate._read_bytes(profile), b'[{"counts":[1]}]')

    def test_regular_to_symlink_same_inode_swap_is_rejected(self) -> None:
        target = self.root / "target.json"
        target.write_bytes(b'{"dp_ep":false}')
        path = self.root / "metadata.json"
        os.link(target, path)
        real_close = os.close

        def swap_close(fd):
            os.unlink(path)
            os.symlink(target.name, path)
            return real_close(fd)

        with mock.patch.object(os, "close", side_effect=swap_close):
            with self.assertRaisesRegex(ValueError, "size changed while reading"):
                self.gate._read_bytes(path, metadata=True)

    def test_regular_to_symlink_swap_between_post_stat_and_final_lstat_is_rejected(self) -> None:
        target = self.root / "target.json"
        target.write_bytes(b'{"dp_ep":false}')
        path = self.root / "metadata.json"
        os.link(target, path)
        real_stat = os.stat

        def swap_stat(candidate, *args, **kwargs):
            os.unlink(path)
            os.symlink(target.name, path)
            return real_stat(candidate, *args, **kwargs)

        with mock.patch.object(self.gate.os, "stat", side_effect=swap_stat):
            with self.assertRaisesRegex(ValueError, "size changed while reading"):
                self.gate._read_bytes(path, metadata=True)
        self.assertTrue(path.is_symlink())

    def test_stable_symlink_target_replacement_before_final_lstat_is_rejected(self) -> None:
        old_target = self.root / "old-target.json"
        old_target.write_bytes(b'{"source":"old"}')
        link = self.root / "metadata.json"
        link.symlink_to(old_target.name)
        real_lstat = os.lstat
        lstat_calls = []

        def replace_target_on_post_lstat(candidate, *args, **kwargs):
            lstat_calls.append(candidate)
            if len(lstat_calls) == 2:
                replacement = self.root / "new-target.json"
                replacement.write_bytes(b'{"source":"new-target-with-different-bytes"}')
                os.replace(replacement, old_target)
            return real_lstat(candidate, *args, **kwargs)

        with mock.patch.object(self.gate.os, "lstat", side_effect=replace_target_on_post_lstat):
            with self.assertRaisesRegex(ValueError, "size changed while reading"):
                self.gate._read_bytes(link, metadata=True)
        self.assertTrue(link.is_symlink())
        self.assertEqual(old_target.read_bytes(), b'{"source":"new-target-with-different-bytes"}')

    def test_atomic_replacement_and_removal_after_open_are_rejected(self) -> None:
        real_close = os.close
        for operation in ("replace", "remove"):
            with self.subTest(operation=operation):
                root = self.root / operation
                root.mkdir()
                path = root / "metadata.json"
                path.write_bytes(b'{"source":"A"}')
                replacement = root / "replacement.json"
                replacement.write_bytes(b'{"source":"B"}')

                def swap_close(fd, *, _path=path, _replacement=replacement, _operation=operation):
                    if _operation == "replace":
                        os.replace(_replacement, _path)
                    else:
                        os.unlink(_path)
                    return real_close(fd)

                with mock.patch.object(os, "close", side_effect=swap_close):
                    with self.assertRaisesRegex(ValueError, "size changed while reading"):
                        self.gate._read_bytes(path, metadata=True)

    def test_missing_nonregular_dangling_and_oversized_paths_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be read"):
            self.gate._read_bytes(self.root / "missing.json", metadata=True)
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.gate._read_bytes(self.root, metadata=True)
        fifo = self.root / "metadata.fifo"
        os.mkfifo(fifo)
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.gate._read_bytes(fifo, metadata=True)
        dangling = self.root / "dangling.json"
        dangling.symlink_to(self.root / "absent.json")
        with self.assertRaisesRegex(ValueError, "cannot be read"):
            self.gate._read_bytes(dangling, metadata=True)
        oversized = self.root / "oversized.json"
        oversized.write_bytes(b"{}")
        with mock.patch.object(self.gate, "MAX_INPUT_BYTES", 1):
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                self.gate._read_bytes(oversized)

    def test_fd_identity_change_is_rejected_without_extra_fstat(self) -> None:
        path = self.root / "metadata.json.gz"
        raw = gzip.compress(b'{"parallelism":{"ep_shadow_experts":0}}')
        path.write_bytes(raw)
        before = types.SimpleNamespace(
            st_mode=stat.S_IFREG | 0o600,
            st_dev=1,
            st_ino=2,
            st_size=len(raw),
            st_mtime_ns=0,
            st_ctime_ns=0,
        )
        after = types.SimpleNamespace(
            st_mode=stat.S_IFREG | 0o600,
            st_dev=1,
            st_ino=2,
            st_size=len(raw),
            st_mtime_ns=0,
            st_ctime_ns=1,
        )
        with mock.patch.object(self.gate.os, "fstat", side_effect=[before, after]):
            with self.assertRaisesRegex(ValueError, "size changed while reading"):
                self.gate._read_bytes(path, metadata=True)

    def test_gzip_expansion_bound_and_cli_error_handling(self) -> None:
        valid = self.root / "valid.json.gz"
        valid.write_bytes(gzip.compress(b'{"dp_ep":false}'))
        bomb = self.root / "bomb.json.gz"
        bomb.write_bytes(gzip.compress(b" " * 200))
        saved = self.gate.MAX_INPUT_BYTES
        try:
            self.gate.MAX_INPUT_BYTES = 64
            self.assertEqual(self.gate._read_bytes(valid, metadata=True), b'{"dp_ep":false}')
            with self.assertRaisesRegex(ValueError, "expanded metadata exceeds 128 MiB"):
                self.gate._read_bytes(bomb, metadata=True)
        finally:
            self.gate.MAX_INPUT_BYTES = saved
        fifo = self.root / "metadata.fifo"
        os.mkfifo(fifo)
        result = subprocess.run(
            [sys.executable, "-S", str(SCRIPT_PATH), str(fifo)],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("regular file", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()

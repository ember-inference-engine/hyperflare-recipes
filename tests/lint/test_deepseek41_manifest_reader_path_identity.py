# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for the manifest gate export JSON path-identity reader."""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_manifest_gate.py"


def _load_reader():
    spec = importlib.util.spec_from_file_location(
        "_deepseek41_manifest_gate_path_identity_test", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ManifestGatePathIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = _load_reader()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_plain_gzip_and_stable_symlink_round_trip(self) -> None:
        raw = b'{"ok": true, "value": 1}\n'
        plain = self.root / "inspect.json"
        plain.write_bytes(raw)
        self.assertEqual(
            self.reader.read_export_json(plain),
            ({"ok": True, "value": 1}, raw),
        )
        packed = gzip.compress(raw)
        compressed = self.root / "inspect.json.gz"
        compressed.write_bytes(packed)
        self.assertEqual(
            self.reader.read_export_json(compressed),
            ({"ok": True, "value": 1}, packed),
        )
        link = self.root / "inspect-link.json"
        link.symlink_to(plain.name)
        self.assertEqual(
            self.reader.read_export_json(link),
            ({"ok": True, "value": 1}, raw),
        )

    def test_regular_to_symlink_same_inode_swap_is_rejected(self) -> None:
        target = self.root / "target.json"
        target.write_bytes(b'{"a": 1}')
        path = self.root / "profile.json"
        os.link(target, path)
        real_close = os.close

        def swap_close(fd):
            os.unlink(path)
            os.symlink(target.name, path)
            return real_close(fd)

        with mock.patch.object(os, "close", side_effect=swap_close):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                self.reader.read_export_json(path)

    def test_regular_to_symlink_swap_between_post_stat_and_final_lstat_is_rejected(self) -> None:
        target = self.root / "target.json"
        target.write_bytes(b'{"a": 1}')
        path = self.root / "profile.json"
        os.link(target, path)
        real_stat = os.stat

        def swap_stat(candidate, *args, **kwargs):
            os.unlink(path)
            os.symlink(target.name, path)
            return real_stat(candidate, *args, **kwargs)

        with mock.patch.object(self.reader.os, "stat", side_effect=swap_stat):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                self.reader.read_export_json(path)
        self.assertTrue(path.is_symlink())

    def test_stable_symlink_target_replacement_before_final_lstat_is_rejected(self) -> None:
        old_target = self.root / "old-inspect.json"
        old_target.write_bytes(b'{"source":"old"}')
        link = self.root / "inspect.json"
        link.symlink_to(old_target.name)
        real_lstat = os.lstat
        lstat_calls = []

        def replace_target_on_post_lstat(candidate, *args, **kwargs):
            lstat_calls.append(candidate)
            if len(lstat_calls) == 2:
                replacement = self.root / "new-inspect.json"
                replacement.write_bytes(b'{"source":"new-target-with-different-bytes"}')
                os.replace(replacement, old_target)
            return real_lstat(candidate, *args, **kwargs)

        with mock.patch.object(self.reader.os, "lstat", side_effect=replace_target_on_post_lstat):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                self.reader.read_export_json(link)
        self.assertTrue(link.is_symlink())
        self.assertEqual(old_target.read_bytes(), b'{"source":"new-target-with-different-bytes"}')

    def test_atomic_replacement_and_removal_after_open_are_rejected(self) -> None:
        real_close = os.close
        for operation in ("replace", "remove"):
            with self.subTest(operation=operation):
                root = self.root / operation
                root.mkdir()
                path = root / "inspect.json"
                path.write_bytes(b'{"a": 1}')
                replacement = root / "replacement.json"
                replacement.write_bytes(b'{"a": 2}')

                def swap_close(fd, *, _path=path, _replacement=replacement, _operation=operation):
                    if _operation == "replace":
                        os.replace(_replacement, _path)
                    else:
                        os.unlink(_path)
                    return real_close(fd)

                with mock.patch.object(os, "close", side_effect=swap_close):
                    with self.assertRaisesRegex(ValueError, "changed while reading"):
                        self.reader.read_export_json(path)

    def test_missing_nonregular_dangling_and_oversized_paths_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be read"):
            self.reader.read_export_json(self.root / "missing.json")
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.reader.read_export_json(self.root)
        fifo = self.root / "inspect.fifo"
        os.mkfifo(fifo)
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.reader.read_export_json(fifo)
        dangling = self.root / "dangling.json"
        dangling.symlink_to(self.root / "absent.json")
        with self.assertRaisesRegex(ValueError, "cannot be read"):
            self.reader.read_export_json(dangling)
        oversized = self.root / "oversized.json"
        oversized.write_bytes(b"{}")
        with mock.patch.object(self.reader, "MAX_EXPORT_JSON_BYTES", 1):
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                self.reader.read_export_json(oversized)

    def test_fd_identity_change_is_rejected_even_with_unchanged_path(self) -> None:
        path = self.root / "inspect.json"
        path.write_bytes(b'{"a": 1}')
        size = path.stat().st_size
        before = types.SimpleNamespace(
            st_mode=stat.S_IFREG | 0o600,
            st_dev=7,
            st_ino=11,
            st_size=size,
            st_mtime_ns=100,
            st_ctime_ns=200,
        )
        after = types.SimpleNamespace(
            st_mode=stat.S_IFREG | 0o600,
            st_dev=7,
            st_ino=11,
            st_size=size,
            st_mtime_ns=101,
            st_ctime_ns=201,
        )
        with mock.patch.object(os, "fstat", side_effect=[before, after]):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                self.reader.read_export_json(path)

    def test_strict_json_failures_are_preserved(self) -> None:
        cases = (
            ("duplicate.json", '{"a": 1, "a": 2}', "duplicate JSON key"),
            ("nan.json", '{"a": NaN}', "non-finite JSON number"),
            ("deep.json", "[" * 10000 + "0" + "]" * 10000, "nested too deeply"),
        )
        for name, text, match in cases:
            with self.subTest(name=name):
                path = self.root / name
                path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, match):
                    self.reader.read_export_json(path)
        invalid = self.root / "invalid_utf8.json"
        invalid.write_bytes(b"\xff")
        with self.assertRaises(ValueError):
            self.reader.read_export_json(invalid)
        packed = gzip.compress(b'{"ok": true}')
        compressed = self.root / "inspect.json.gz"
        compressed.write_bytes(packed)
        with mock.patch.object(self.reader, "MAX_EXPORT_JSON_BYTES", 1):
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                self.reader.read_export_json(compressed)


if __name__ == "__main__":
    unittest.main()

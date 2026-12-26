# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for the elastic-shadow counts-profile reader."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_elastic_shadow_budget.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_elastic_shadow_budget_profile_test", SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
budget = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = budget
_SPEC.loader.exec_module(budget)


def _valid_profile():
    return [[1, 2, 3, 4], [4, 3, 2, 1]]


def _identity(info):
    return SimpleNamespace(
        st_mode=info.st_mode,
        st_dev=info.st_dev,
        st_ino=info.st_ino,
        st_size=info.st_size,
        st_mtime_ns=info.st_mtime_ns,
        st_ctime_ns=info.st_ctime_ns,
    )


class ElasticShadowProfileReaderTests(unittest.TestCase):
    def test_loads_valid_list_and_object_forms(self) -> None:
        counts = _valid_profile()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, payload in (
                ("list", counts),
                ("counts", {"counts": counts}),
                ("layers", {"layers": counts}),
                ("keyed", {"0": counts[0], "1": counts[1]}),
            ):
                with self.subTest(label=label):
                    path = root / f"{label}.json"
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    self.assertEqual(budget.load_counts_profile(path), [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])

    def test_rejects_oversized_profile_without_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.json"
            with path.open("wb") as stream:
                stream.truncate(budget.MAX_PROFILE_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                budget._read_profile(path)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                budget.load_counts_profile(path)

    def test_rejects_duplicate_keys_and_non_finite_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.json"
            for text in (
                '{"counts": [[1]], "counts": [[2]]}',
                '[[1, NaN]]',
                '[[1, Infinity]]',
                '[[1, 1e999]]',
            ):
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        budget.load_counts_profile(path)

    def test_rejects_invalid_utf8_and_deep_json_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.json"
            path.write_bytes(b'[[1, "\xff"]]')
            with self.assertRaisesRegex(ValueError, "cannot read counts profile"):
                budget.load_counts_profile(path)
            path.write_text("[" * 20000 + "]" * 20000, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cannot read counts profile"):
                budget.load_counts_profile(path)

    def test_rejects_fifo_and_directory_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "counts.pipe"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "expected a regular file"):
                budget._read_profile(fifo)
            with self.assertRaisesRegex(ValueError, "expected a regular file"):
                budget._read_profile(root)
            with self.assertRaisesRegex(ValueError, "cannot read counts profile"):
                budget.load_counts_profile(fifo)

    def test_rejects_path_replacement_after_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = root / "counts.json"
            replacement = root / "counts.new.json"
            profile.write_text(json.dumps([[1, 2]]), encoding="utf-8")
            replacement.write_text(json.dumps([[9, 9]]), encoding="utf-8")
            real_fstat = os.fstat
            calls = {"count": 0}

            def fstat_replacing_path(fd):
                if calls["count"] == 0:
                    calls["count"] += 1
                    os.replace(replacement, profile)
                return real_fstat(fd)

            with mock.patch.object(budget.os, "fstat", side_effect=fstat_replacing_path):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    budget._read_profile(profile)
            self.assertEqual(json.loads(profile.read_text(encoding="utf-8")), [[9, 9]])

    def test_rejects_path_deleted_after_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "counts.json"
            profile.write_text(json.dumps([[1, 2]]), encoding="utf-8")
            real_fstat = os.fstat
            calls = {"count": 0}

            def fstat_deleting_path(fd):
                if calls["count"] == 0:
                    calls["count"] += 1
                    profile.unlink()
                return real_fstat(fd)

            with mock.patch.object(budget.os, "fstat", side_effect=fstat_deleting_path):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    budget._read_profile(profile)

    def test_rejects_ctime_only_identity_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.json"
            path.write_text(json.dumps([[1, 2]]), encoding="utf-8")
            real_fstat = os.fstat
            calls = {"count": 0}

            def fstat_after_change(fd):
                info = real_fstat(fd)
                if calls["count"] == 0:
                    calls["count"] += 1
                    return info
                changed = _identity(info)
                changed.st_ctime_ns += 1
                return changed

            with mock.patch.object(budget.os, "fstat", side_effect=fstat_after_change):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    budget._read_profile(path)

    def test_accepts_stable_symlink_to_regular_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "counts.target.json"
            target.write_text(json.dumps([[1, 2]]), encoding="utf-8")
            link = root / "counts.json"
            link.symlink_to(target.name)
            self.assertEqual(budget.load_counts_profile(link), [[1.0, 2.0]])
            self.assertTrue(link.is_symlink())

    def test_rejects_post_read_non_regular_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.json"
            path.write_text(json.dumps([[1, 2]]), encoding="utf-8")
            real_stat = os.stat

            def stat_replacing_with_directory(target, *args, **kwargs):
                if Path(target) == path:
                    return SimpleNamespace(
                        st_mode=stat.S_IFDIR,
                        st_dev=0,
                        st_ino=0,
                        st_size=0,
                        st_mtime_ns=0,
                        st_ctime_ns=0,
                    )
                return real_stat(target, *args, **kwargs)

            with mock.patch.object(budget.os, "stat", side_effect=stat_replacing_with_directory):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    budget._read_profile(path)

    def test_symlink_swap_between_post_stat_and_final_lstat_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "counts.json"
            path.write_text(json.dumps([[1, 2]]), encoding="utf-8")
            backup = root / "counts-backup.json"
            real_stat = os.stat
            calls = {"count": 0}

            def stat_then_symlink(target, *args, **kwargs):
                info = real_stat(target, *args, **kwargs)
                if Path(target) == path:
                    calls["count"] += 1
                    if calls["count"] == 1:
                        os.rename(path, backup)
                        path.symlink_to(backup)
                return info

            with mock.patch.object(budget.os, "stat", side_effect=stat_then_symlink):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    budget._read_profile(path)
            self.assertTrue(path.is_symlink())

    def test_symlink_target_replacement_between_post_stat_and_final_lstat_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "counts.target.json"
            target.write_text(json.dumps([[1, 2]]), encoding="utf-8")
            link = root / "counts.json"
            link.symlink_to(target.name)
            replacement = root / "counts.replacement.json"
            replacement.write_text(json.dumps([[9, 9]]), encoding="utf-8")
            real_stat = os.stat
            calls = {"count": 0}

            def stat_then_replace_target(source, *args, **kwargs):
                info = real_stat(source, *args, **kwargs)
                if Path(source) == link:
                    calls["count"] += 1
                    if calls["count"] == 2:
                        os.replace(replacement, target)
                return info

            with mock.patch.object(budget.os, "stat", side_effect=stat_then_replace_target):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    budget._read_profile(link)
            self.assertTrue(link.is_symlink())
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), [[9, 9]])

    def test_rejects_missing_profile_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.json"
            with self.assertRaisesRegex(ValueError, "cannot read counts profile"):
                budget.load_counts_profile(path)


if __name__ == "__main__":
    unittest.main()

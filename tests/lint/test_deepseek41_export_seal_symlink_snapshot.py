# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for export package seal path identity."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_export_package_gate.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_export_package_gate_seal_symlink_test", SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
gate = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = gate
_SPEC.loader.exec_module(gate)


class ExportSealSymlinkSnapshotTests(unittest.TestCase):
    def test_regular_seal_parses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seal.json"
            expected = {"schema_version": 1, "flare_manifest_sha256": "a" * 64}
            path.write_text(json.dumps(expected), encoding="utf-8")
            self.assertEqual(gate._read_seal(path), expected)

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlinks")
    def test_stable_symlink_seal_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "real-seal.json"
            expected = {"schema_version": 2}
            target.write_text(json.dumps(expected), encoding="utf-8")
            link = root / "seal.json"
            link.symlink_to(target)
            self.assertEqual(gate._read_seal(link), expected)

    def test_post_read_symlink_swap_to_same_inode_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "seal.json"
            anchor = root / "seal.anchor.json"
            path.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            os.link(path, anchor)
            real_fstat = os.fstat
            calls = 0
            swapped = False

            def swap_after_read(fd):
                nonlocal swapped
                nonlocal calls
                info = real_fstat(fd)
                calls += 1
                if calls == 2:
                    os.unlink(path)
                    os.symlink(anchor.name, path)
                    swapped = True
                return info

            with mock.patch.object(
                gate.os, "fstat", side_effect=swap_after_read
            ):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    gate._read_seal(path)
            self.assertTrue(swapped)
            self.assertTrue(path.is_symlink())

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlinks")
    def test_symlink_retarget_during_read_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.json"
            target.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            link = root / "seal.json"
            link.symlink_to(target)
            replacement = root / "seal.replacement.json"
            replacement.symlink_to(target)
            real_fstat = os.fstat
            calls = 0
            swapped = False

            def replace_link_after_read(fd):
                nonlocal swapped
                nonlocal calls
                info = real_fstat(fd)
                calls += 1
                if calls == 2:
                    os.unlink(link)
                    os.replace(replacement, link)
                    swapped = True
                return info

            with mock.patch.object(
                gate.os, "fstat", side_effect=replace_link_after_read
            ):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    gate._read_seal(link)
            self.assertTrue(swapped)

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlinks")
    def test_symlink_entry_replacement_between_post_stat_and_lstat_is_rejected(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.json"
            target.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            link = root / "seal.json"
            link.symlink_to(target)
            replacement = root / "replacement.json"
            replacement.symlink_to(target)
            real_stat = os.stat
            calls = 0
            swapped = False

            def replace_entry_before_post_stat(*args, **kwargs):
                nonlocal calls, swapped
                calls += 1
                if calls == 1:
                    os.replace(replacement, link)
                    swapped = True
                return real_stat(*args, **kwargs)

            with mock.patch.object(
                gate.os, "stat", side_effect=replace_entry_before_post_stat
            ):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    gate._read_seal(link)
            self.assertTrue(swapped)

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlinks")
    def test_symlink_target_replacement_after_post_stat_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.json"
            target.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            link = root / "seal.json"
            link.symlink_to(target)
            new_target = root / "new-target.json"
            new_target.write_text(json.dumps({"schema_version": 2}), encoding="utf-8")
            real_stat = os.stat
            calls = 0
            swapped = False

            def replace_target_after_stat(*args, **kwargs):
                nonlocal calls, swapped
                calls += 1
                info = real_stat(*args, **kwargs)
                if calls == 1:
                    os.replace(new_target, target)
                    swapped = True
                return info

            with mock.patch.object(
                gate.os, "stat", side_effect=replace_target_after_stat
            ):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    gate._read_seal(link)
            self.assertTrue(swapped)

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlinks")
    def test_symlink_target_replacement_before_open_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.json"
            target.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            link = root / "seal.json"
            link.symlink_to(target)
            new_target = root / "new-target.json"
            new_target.write_text(json.dumps({"schema_version": 2}), encoding="utf-8")
            real_open = os.open
            swapped = False

            def replace_target_before_open(*args, **kwargs):
                nonlocal swapped
                os.replace(new_target, target)
                swapped = True
                return real_open(*args, **kwargs)

            with mock.patch.object(
                gate.os, "open", side_effect=replace_target_before_open
            ):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    gate._read_seal(link)
            self.assertTrue(swapped)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFOs")
    def test_fifo_seal_is_rejected_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seal.fifo"
            os.mkfifo(path)
            with self.assertRaisesRegex(ValueError, "regular file"):
                gate._read_seal(path)


if __name__ == "__main__":
    unittest.main()

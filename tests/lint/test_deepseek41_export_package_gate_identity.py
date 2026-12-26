# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib identity tests for the export package gate script."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_export_package_gate.py"

_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_export_package_gate_script_identity_test", SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
script = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = script
_SPEC.loader.exec_module(script)


def _changed_mtime(info):
    return SimpleNamespace(
        st_mode=info.st_mode,
        st_dev=info.st_dev,
        st_ino=info.st_ino,
        st_size=info.st_size,
        st_mtime_ns=info.st_mtime_ns + 1,
        st_ctime_ns=info.st_ctime_ns,
    )


class ExportPackageGateIdentityTests(unittest.TestCase):
    def test_identity_includes_all_five_snapshot_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "publisher.json"
            path.write_bytes(b"{}")
            info = path.lstat()
            self.assertEqual(
                script._identity(info),
                (
                    info.st_dev,
                    info.st_ino,
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                ),
            )

    def test_publisher_digest_rejects_mtime_only_fstat_change_after_tree_scan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "publisher.json"
            path.write_bytes(b"{}")
            info = path.lstat()
            identity = script._identity(info)
            with mock.patch.object(script.os, "fstat", return_value=_changed_mtime(info)):
                with self.assertRaisesRegex(ValueError, "changed after tree scan"):
                    script._publisher_digest(path, identity)

    def test_publisher_digest_rejects_mtime_only_path_change_while_hashing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "publisher.json"
            path.write_bytes(b"{}")
            info = path.lstat()
            identity = script._identity(info)
            real_lstat = Path.lstat

            def lstat_later(self):
                current = real_lstat(self)
                return _changed_mtime(current) if self == path else current

            with mock.patch.object(Path, "lstat", lstat_later):
                with self.assertRaisesRegex(ValueError, "changed while hashing"):
                    script._publisher_digest(path, identity)

    def test_publisher_digest_accepts_stable_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "publisher.json"
            path.write_bytes(b"{}")
            identity = script._identity(path.lstat())
            self.assertEqual(
                script._publisher_digest(path, identity),
                hashlib.sha256(b"{}").hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()

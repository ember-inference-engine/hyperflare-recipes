# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib snapshot tests for export-kit forward artifact hashing."""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "export_inputs_audit.py"

_SPEC = importlib.util.spec_from_file_location("_deepseek41_forward_snapshot_test", MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
audit = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = audit
_SPEC.loader.exec_module(audit)


def _staged_root(root: Path):
    forwards = root / "forwards"
    forwards.mkdir()
    blob = forwards / "a.bin"
    blob.write_bytes(b"forward")
    manifest = root / "hashes"
    manifest.write_text(f"{hashlib.sha256(blob.read_bytes()).hexdigest()}  a.bin\n")
    return forwards, manifest


class ExportForwardsSnapshotTests(unittest.TestCase):
    def test_valid_forward_still_hashes_and_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            forwards, manifest = _staged_root(Path(tmp))
            issues = []
            report = audit._forwards(forwards, manifest, issues)
            self.assertEqual(report["count"], 1)
            self.assertEqual(issues, [])

    def test_hash_forward_rejects_symlink_without_following(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.bin"
            target.write_bytes(b"forward")
            link = root / "link.bin"
            link.symlink_to(target)
            with self.assertRaises(ValueError):
                audit._hash_forward(link)

    def test_hash_forward_rejects_identity_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.bin"
            path.write_bytes(b"forward")
            info = path.stat()
            before = SimpleNamespace(
                st_mode=stat.S_IFREG,
                st_dev=info.st_dev,
                st_ino=info.st_ino,
                st_size=info.st_size,
                st_mtime_ns=info.st_mtime_ns,
                st_ctime_ns=info.st_ctime_ns,
            )
            after = SimpleNamespace(
                st_mode=stat.S_IFREG,
                st_dev=info.st_dev,
                st_ino=info.st_ino,
                st_size=info.st_size,
                st_mtime_ns=info.st_mtime_ns,
                st_ctime_ns=info.st_ctime_ns + 1,
            )
            with mock.patch.object(audit.os, "fstat", side_effect=[before, after]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._hash_forward(path)

    def test_hash_forward_rejects_post_read_path_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.bin"
            path.write_bytes(b"forward")
            before = path.stat()
            replaced = SimpleNamespace(
                st_mode=stat.S_IFREG,
                st_dev=before.st_dev,
                st_ino=before.st_ino + 1,
                st_size=before.st_size,
                st_mtime_ns=before.st_mtime_ns,
                st_ctime_ns=before.st_ctime_ns,
            )
            with mock.patch.object(audit.os, "fstat", side_effect=[before, before]):
                with mock.patch.object(audit.os, "lstat", return_value=replaced):
                    with self.assertRaisesRegex(ValueError, "changed while reading"):
                        audit._hash_forward(path)

    def test_forward_rejects_post_read_symlink_swap_to_same_inode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "a.bin"
            moved = root / "a.real.bin"
            path.write_bytes(b"forward-bytes")
            real_close = os.close

            def swap_to_symlink_on_close(fd: int) -> None:
                real_close(fd)
                if path.exists() and not path.is_symlink():
                    path.rename(moved)
                    path.symlink_to(moved)

            with mock.patch.object(audit.os, "close", side_effect=swap_to_symlink_on_close):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._hash_forward(path)
            self.assertTrue(path.is_symlink())

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFOs")
    def test_forward_fifo_race_fails_closed_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            forwards, manifest = _staged_root(Path(tmp))
            pipe = forwards / "a.bin"
            pipe.unlink()
            os.mkfifo(pipe)
            code = (
                "import importlib.util, pathlib, sys\n"
                f"spec = importlib.util.spec_from_file_location('m', {str(MODULE_PATH)!r})\n"
                "module = importlib.util.module_from_spec(spec)\n"
                "sys.modules['m'] = module\n"
                "spec.loader.exec_module(module)\n"
                "original = pathlib.Path.is_file\n"
                "target = pathlib.Path(sys.argv[1])\n"
                "pathlib.Path.is_file = lambda self: True if self == target else original(self)\n"
                "issues = []\n"
                "module._forwards(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), issues)\n"
                "print('\\n'.join(issues))\n"
                "raise SystemExit(0 if any('invalid forward' in issue for issue in issues) else 1)\n"
            )
            completed = subprocess.run(
                [sys.executable, "-S", "-c", code, str(pipe), str(forwards), str(manifest)],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertIn("invalid forward: a.bin", completed.stdout)


if __name__ == "__main__":
    unittest.main()

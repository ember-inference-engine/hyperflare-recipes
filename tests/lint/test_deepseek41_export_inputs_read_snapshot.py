# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib snapshot tests for the explicit export-kit input reader."""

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

_SPEC = importlib.util.spec_from_file_location("_deepseek41_export_inputs_read_test", MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
audit = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = audit
_SPEC.loader.exec_module(audit)


def _identity_namespace(info, **changes):
    fields = {
        "st_mode": info.st_mode,
        "st_dev": info.st_dev,
        "st_ino": info.st_ino,
        "st_size": info.st_size,
        "st_mtime_ns": info.st_mtime_ns,
        "st_ctime_ns": info.st_ctime_ns,
    }
    fields.update(changes)
    return SimpleNamespace(**fields)


class ExportInputsReadSnapshotTests(unittest.TestCase):
    def test_read_returns_text_and_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "export.toml"
            path.write_text("hello\n", encoding="utf-8")
            text, record = audit._read(path)
            self.assertEqual(text, "hello\n")
            self.assertEqual(record["path"], str(path))
            self.assertEqual(record["sha256"], hashlib.sha256(b"hello\n").hexdigest())

    def test_read_follows_stable_symlink_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.toml"
            target.write_text("stable\n", encoding="utf-8")
            link = root / "link.toml"
            link.symlink_to(target)
            text, _ = audit._read(link)
            self.assertEqual(text, "stable\n")

    def test_read_rejects_non_regular_and_missing_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "expected a regular file"):
                audit._read(root)
            with self.assertRaisesRegex(ValueError, "cannot open"):
                audit._read(root / "missing.toml")

    def test_read_rejects_identity_change_while_reading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.toml"
            path.write_bytes(b"data")
            before = path.stat()
            after = _identity_namespace(before, st_ctime_ns=before.st_ctime_ns + 1)
            with mock.patch.object(audit.os, "fstat", side_effect=[before, after]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._read(path)

    def test_read_rejects_post_read_path_replacement_after_real_swap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input.toml"
            replacement = root / "replacement.toml"
            path.write_bytes(b"old")
            replacement.write_bytes(b"new")
            real_read = audit.os.read
            swapped = False

            def read_then_swap(fd, size):
                nonlocal swapped
                chunk = real_read(fd, size)
                if not swapped:
                    swapped = True
                    os.replace(replacement, path)
                return chunk

            with mock.patch.object(audit.os, "read", side_effect=read_then_swap):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._read(path)

    def test_read_rejects_same_inode_symlink_swap_at_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input.toml"
            path.write_bytes(b"x = 1\n")
            target = root / "input-target.toml"
            os.link(path, target)
            link = root / "input-link.toml"
            link.symlink_to(target)
            real_close = audit.os.close

            def close_then_swap(fd):
                real_close(fd)
                os.replace(link, path)

            with mock.patch.object(audit.os, "close", side_effect=close_then_swap):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._read(path)
            self.assertTrue(path.is_symlink())

    def test_read_rejects_symlink_retarget_at_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "first.toml"
            target.write_bytes(b"first\n")
            other = root / "second.toml"
            other.write_bytes(b"second\n")
            link = root / "input.toml"
            link.symlink_to(target)
            other_link = root / "other.toml"
            other_link.symlink_to(other)
            real_close = audit.os.close

            def close_then_retarget(fd):
                real_close(fd)
                os.replace(other_link, link)

            with mock.patch.object(audit.os, "close", side_effect=close_then_retarget):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._read(link)
            self.assertEqual(link.resolve(), other)

    def test_read_rejects_symlink_to_regular_swap_at_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.toml"
            target.write_bytes(b"same-inode\n")
            link = root / "input.toml"
            link.symlink_to(target)
            hardlink = root / "hardlink.toml"
            os.link(target, hardlink)
            real_close = audit.os.close

            def close_then_swap(fd):
                real_close(fd)
                os.replace(hardlink, link)

            with mock.patch.object(audit.os, "close", side_effect=close_then_swap):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._read(link)
            self.assertFalse(link.is_symlink())

    def test_read_rejects_stable_symlink_target_replacement_before_final_stat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.toml"
            target.write_bytes(b"old\n")
            replacement = root / "replacement.toml"
            replacement.write_bytes(b"new\n")
            link = root / "input.toml"
            link.symlink_to(target)
            real_stat = audit.os.stat
            calls = 0

            def stat_then_replace(path, *args, **kwargs):
                nonlocal calls
                result = real_stat(path, *args, **kwargs)
                calls += 1
                if calls == 2:
                    os.replace(replacement, target)
                return result

            with mock.patch.object(audit.os, "stat", side_effect=stat_then_replace):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._read(link)
            self.assertEqual(calls, 3)
            self.assertEqual(target.read_bytes(), b"new\n")

    def test_read_rejects_post_close_removal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.toml"
            path.write_bytes(b"data")
            real_close = audit.os.close

            def close_then_remove(fd):
                real_close(fd)
                path.unlink()

            with mock.patch.object(audit.os, "close", side_effect=close_then_remove):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._read(path)

    def test_read_rejects_post_read_path_non_regular(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.toml"
            path.write_bytes(b"data")
            current = path.stat()
            replacement = _identity_namespace(current, st_mode=stat.S_IFDIR)
            with mock.patch.object(audit.os, "stat", return_value=replacement):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._read(path)

    def test_read_bounds_size_and_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oversized = root / "large.toml"
            oversized.write_bytes(b"x" * 9)
            with mock.patch.object(audit, "MAX_BYTES", 8):
                with self.assertRaisesRegex(ValueError, "exceeds 8 bytes"):
                    audit._read(oversized)
            invalid = root / "invalid.toml"
            invalid.write_bytes(b"\xff\xfe")
            with self.assertRaisesRegex(ValueError, "invalid UTF-8"):
                audit._read(invalid)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFOs")
    def test_read_rejects_fifo_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Path(tmp) / "input.fifo"
            os.mkfifo(pipe)
            code = (
                "import importlib.util, pathlib, sys\n"
                f"spec = importlib.util.spec_from_file_location('m', {str(MODULE_PATH)!r})\n"
                "module = importlib.util.module_from_spec(spec)\n"
                "sys.modules['m'] = module\n"
                "spec.loader.exec_module(module)\n"
                "try:\n"
                "    module._read(pathlib.Path(sys.argv[1]))\n"
                "except ValueError as exc:\n"
                "    print(exc)\n"
                "    raise SystemExit(0 if 'expected a regular file' in str(exc) else 1)\n"
                "raise SystemExit(1)\n"
            )
            completed = subprocess.run(
                [sys.executable, "-S", "-c", code, str(pipe)],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertIn("expected a regular file", completed.stdout)


if __name__ == "__main__":
    unittest.main()

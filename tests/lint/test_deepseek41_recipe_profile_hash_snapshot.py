# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib snapshot tests for the recipe --ep-shadow-profile digest reader."""

from __future__ import annotations

import ast
import hashlib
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
RECIPE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/recipe.py"
MAX_PROFILE_BYTES = 128 << 20


def _load_profile_reader():
    tree = ast.parse(RECIPE_PATH.read_text(encoding="utf-8"))
    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_read_ep_shadow_profile_snapshot"
    ]
    assert len(functions) == 1
    module = ast.Module(body=functions, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "__name__": "test_b8_111_recipe_profile_reader",
        "os": os,
        "stat": stat,
        "Path": Path,
        "MAX_EP_SHADOW_PROFILE_BYTES": MAX_PROFILE_BYTES,
    }
    exec(compile(module, str(RECIPE_PATH), "exec"), namespace)
    return namespace


def _changed_ctime(info):
    return SimpleNamespace(
        st_mode=info.st_mode,
        st_dev=info.st_dev,
        st_ino=info.st_ino,
        st_size=info.st_size,
        st_mtime_ns=info.st_mtime_ns,
        st_ctime_ns=info.st_ctime_ns + 1,
    )


class RecipeProfileDigestSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _load_profile_reader()

    def _read(self, path):
        return self.ns["_read_ep_shadow_profile_snapshot"](Path(path))

    def test_stable_profile_bytes_match_expected_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            payload = b'{"shadow_experts": [1, 2]}\n'
            path.write_bytes(payload)
            raw = self._read(path)
            self.assertEqual(raw, payload)
            self.assertEqual(
                hashlib.sha256(raw).hexdigest(),
                hashlib.sha256(payload).hexdigest(),
            )

    def test_accepts_stable_symlink_and_rejects_dangling_directory_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.json"
            target.write_bytes(b"{}")
            link = root / "link.json"
            link.symlink_to(target)
            self.assertEqual(self._read(link), b"{}")
            dangling = root / "dangling.json"
            dangling.symlink_to(root / "nope.json")
            for path in (dangling, root, root / "missing.json"):
                with self.subTest(path=path.name):
                    with self.assertRaises(ValueError):
                        self._read(path)

    def test_rejects_symlink_target_swap_before_closing_stat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.json"
            replacement = root / "replacement.json"
            target.write_bytes(b'{"a":1}')
            replacement.write_bytes(b'{"b":2222}')
            link = root / "link.json"
            link.symlink_to(target)
            real_lstat = self.ns["os"].lstat
            calls = {"n": 0}

            def swap_target_on_post_lstat(p, *args, **kwargs):
                st = real_lstat(p, *args, **kwargs)
                calls["n"] += 1
                if calls["n"] == 2:
                    os.replace(replacement, target)
                return st

            with mock.patch.object(self.ns["os"], "lstat", side_effect=swap_target_on_post_lstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self._read(link)

    def test_rejects_identity_change_while_reading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_bytes(b"{}")
            before = path.stat()
            after = _changed_ctime(before)
            with mock.patch.object(self.ns["os"], "fstat", side_effect=[before, after]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self._read(path)

    def test_rejects_post_read_path_replacement_after_real_swap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "profile.json"
            replacement = root / "replacement.json"
            path.write_bytes(b"old")
            replacement.write_bytes(b"new")
            real_read = self.ns["os"].read
            state = {"swapped": False}

            def read_then_swap(fd, size):
                data = real_read(fd, size)
                if not state["swapped"]:
                    state["swapped"] = True
                    os.replace(replacement, path)
                return data

            with mock.patch.object(self.ns["os"], "read", side_effect=read_then_swap):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self._read(path)

    def test_rejects_post_read_symlink_to_same_inode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "profile.json"
            hidden = root / "hidden.json"
            path.write_bytes(b"{}")
            real_read = self.ns["os"].read
            state = {"swapped": False}

            def read_then_symlink(fd, size):
                data = real_read(fd, size)
                if not state["swapped"]:
                    state["swapped"] = True
                    os.rename(path, hidden)
                    os.symlink(hidden, path)
                return data

            with mock.patch.object(self.ns["os"], "read", side_effect=read_then_symlink):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self._read(path)

    def test_rejects_oversized_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_bytes(b"x" * 9)
            previous = self.ns["MAX_EP_SHADOW_PROFILE_BYTES"]
            self.ns["MAX_EP_SHADOW_PROFILE_BYTES"] = 8
            try:
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    self._read(path)
            finally:
                self.ns["MAX_EP_SHADOW_PROFILE_BYTES"] = previous

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFOs")
    def test_rejects_fifo_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Path(tmp) / "profile.fifo"
            os.mkfifo(pipe)
            code = (
                "import ast, os, pathlib, stat, sys\n"
                f"tree = ast.parse(pathlib.Path({str(RECIPE_PATH)!r}).read_text(encoding='utf-8'))\n"
                "node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) "
                "and n.name == '_read_ep_shadow_profile_snapshot')\n"
                "module = ast.Module(body=[node], type_ignores=[])\n"
                "ast.fix_missing_locations(module)\n"
                "ns = {'os': os, 'stat': stat, 'Path': pathlib.Path, "
                "'MAX_EP_SHADOW_PROFILE_BYTES': 128 << 20}\n"
                "exec(compile(module, 'recipe.py', 'exec'), ns)\n"
                "try:\n"
                "    ns['_read_ep_shadow_profile_snapshot'](pathlib.Path(sys.argv[1]))\n"
                "except ValueError as exc:\n"
                "    print(exc)\n"
                "    raise SystemExit(0 if 'regular file' in str(exc) else 1)\n"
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
            self.assertIn("regular file", completed.stdout)


if __name__ == "__main__":
    unittest.main()

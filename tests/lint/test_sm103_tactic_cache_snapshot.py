# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU tests for the SM103 tactic-cache snapshot reader."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
CSF_MOE_PATH = REPO_ROOT / "hyperflare_recipes/components/sm103_nvfp4_csf_moe.py"
MAX_TACTIC_CACHE_BYTES = 128 << 20


def _parse_csf_moe():
    source = CSF_MOE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    selected = []
    wanted = {"_stat_identity", "_path_identity", "_read_tactic_cache_snapshot"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            selected.append(node)
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "_MAX_TACTIC_CACHE_BYTES"
        ):
            selected.append(node)
    assert len(selected) == len(wanted) + 1
    future = ast.ImportFrom(
        module="__future__",
        names=[ast.alias(name="annotations")],
        level=0,
    )
    module = ast.Module(body=[future, *selected], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "__name__": "test_b8_135_tactic_cache_functions",
        "os": os,
        "stat": stat,
        "Path": Path,
        "json": json,
    }
    exec(compile(module, str(CSF_MOE_PATH), "exec"), namespace)
    return tree, namespace


class TestTacticCacheSnapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree, cls.ns = _parse_csf_moe()

    def _read(self, path: Path):
        return self.ns["_read_tactic_cache_snapshot"](path)

    def test_valid_regular_symlink_missing_and_json_errors_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "tactic-cache.json"
            payload = {"entries": [1, 2], "version": 3}
            cache.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(self._read(cache), payload)

            link = root / "cache-link.json"
            link.symlink_to(cache)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                self._read(link)

            self.assertEqual(self._read(root / "missing.json"), {})
            self.assertEqual(self._read(root / "missing-dir" / "cache.json"), {})

            array_cache = root / "array.json"
            array_cache.write_text("[1, 2]", encoding="utf-8")
            self.assertEqual(self._read(array_cache), [1, 2])

            malformed = root / "malformed.json"
            malformed.write_text("{", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                self._read(malformed)

    def test_nonregular_and_dangling_caches_fail_closed_without_hang(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "cache.fifo"
            os.mkfifo(fifo)
            directory = root / "cache-dir"
            directory.mkdir()
            dangling = root / "dangling.json"
            os.symlink(root / "absent-target", dangling)
            for path in (fifo, directory):
                with self.subTest(path=path.name):
                    with self.assertRaisesRegex(ValueError, "must be a regular file"):
                        self._read(path)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                self._read(dangling)

    def test_oversized_sparse_cache_rejected_before_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "huge.json"
            with cache.open("wb") as handle:
                handle.seek(MAX_TACTIC_CACHE_BYTES)
                handle.write(b"x")
            with self.assertRaisesRegex(ValueError, "exceeds"):
                self._read(cache)

    def test_fd_mutation_and_post_read_replacements_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache.json"
            raw = b'{"entries": 1}'
            cache.write_bytes(raw)
            real = os.stat(cache)
            before = SimpleNamespace(
                st_mode=real.st_mode,
                st_dev=real.st_dev,
                st_ino=real.st_ino,
                st_size=real.st_size,
                st_mtime_ns=real.st_mtime_ns,
                st_ctime_ns=real.st_ctime_ns,
            )
            after = SimpleNamespace(**vars(before))
            after.st_ctime_ns += 1
            with mock.patch.object(os, "fstat", side_effect=[before, after]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self._read(cache)

            replacement = root / "replacement.json"
            replacement.write_bytes(raw)
            real_read = os.read
            swapped = False

            def swap_path(fd, size):
                nonlocal swapped
                data = real_read(fd, size)
                if not swapped:
                    swapped = True
                    os.replace(replacement, cache)
                return data

            with mock.patch.object(os, "read", side_effect=swap_path):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self._read(cache)

            backup = root / "backup.json"
            cache.write_bytes(raw)
            real_stat = os.stat
            swapped_to_link = False

            def swap_to_symlink_after_stat(candidate, *args, **kwargs):
                nonlocal swapped_to_link
                info = real_stat(candidate, *args, **kwargs)
                if not swapped_to_link and Path(candidate) == cache:
                    swapped_to_link = True
                    os.replace(cache, backup)
                    cache.symlink_to(backup)
                return info

            with mock.patch.object(os, "stat", side_effect=swap_to_symlink_after_stat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self._read(cache)
            self.assertTrue(swapped_to_link)
            self.assertTrue(cache.is_symlink())

            cache.unlink()
            cache.write_bytes(b'{"a": 1}')
            replacement_b = root / "target-b.json"
            replacement_b.write_bytes(b'{"a": 2}')
            swapped_target = False

            def stat_then_replace_target(p, *args, **kwargs):
                nonlocal swapped_target
                info = real_stat(p, *args, **kwargs)
                if not swapped_target and Path(p) == cache:
                    swapped_target = True
                    os.replace(replacement_b, cache)
                return info

            with mock.patch.object(os, "stat", side_effect=stat_then_replace_target):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self._read(cache)
            self.assertTrue(swapped_target)

    def test_autotune_tactic_uses_snapshot_and_preserves_object_check(self):
        classes = [
            node for node in self.tree.body
            if isinstance(node, ast.ClassDef) and node.name == "PreparedTrtllmTierRunner"
        ]
        self.assertEqual(len(classes), 1)
        methods = [
            node for node in classes[0].body
            if isinstance(node, ast.FunctionDef) and node.name == "autotune_tactic"
        ]
        self.assertEqual(len(methods), 1)
        source = ast.unparse(methods[0])
        self.assertIn("cached = _read_tactic_cache_snapshot(cache_path)", source)
        self.assertNotIn("cache_path.exists()", source)
        self.assertNotIn("cache_path.read_text()", source)
        self.assertIn("tactic_cache must contain a JSON object or be a dictionary", source)


if __name__ == "__main__":
    unittest.main()

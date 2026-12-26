# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only tests for the SM103 indexed checkpoint index reader."""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "sm103_nvfp4_csf_moe.py"

_FUNCTIONS = {
    "_checkpoint_index_identity",
    "_checkpoint_index_unique_object",
    "_checkpoint_index_reject_constant",
    "_checkpoint_index_finite_float",
    "_read_checkpoint_index_json",
}
_CONSTANTS = {"MAX_CHECKPOINT_INDEX_BYTES"}


def _load_namespace() -> dict:
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE_PATH))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in _CONSTANTS
            for target in node.targets
        ):
            selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in _FUNCTIONS:
            selected.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "IndexedShardReader":
            selected.append(node)
    module = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "json": json,
        "math": math,
        "os": os,
        "stat": stat,
        "Path": Path,
    }
    exec(compile(module, str(MODULE_PATH), "exec"), namespace)
    return namespace


class _OsProxy:
    """Route one operation through a hook while delegating everything else."""

    def __init__(self, *, read_hook=None, close_hook=None, stat_hook=None):
        self._read_hook = read_hook
        self._close_hook = close_hook
        self._stat_hook = stat_hook
        self._fired = False

    def __getattr__(self, name):
        return getattr(os, name)

    def read(self, fd, size):
        chunk = os.read(fd, size)
        if chunk and self._read_hook is not None and not self._fired:
            self._fired = True
            self._read_hook()
        return chunk

    def close(self, fd):
        os.close(fd)
        if self._close_hook is not None and not self._fired:
            self._fired = True
            self._close_hook()

    def stat(self, path, *args, **kwargs):
        result = os.stat(path, *args, **kwargs)
        if self._stat_hook is not None and not self._fired:
            self._fired = True
            self._stat_hook()
        return result


class Sm103CheckpointIndexReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.namespace = _load_namespace()
        cls.read_json = staticmethod(cls.namespace["_read_checkpoint_index_json"])
        cls.reader = cls.namespace["IndexedShardReader"]
        cls.max_bytes = cls.namespace["MAX_CHECKPOINT_INDEX_BYTES"]

    def _index_path(self, root: Path) -> Path:
        return root / "model.safetensors.index.json"

    def _write_index(self, root: Path, text: str) -> Path:
        path = self._index_path(root)
        path.write_text(text, encoding="utf-8")
        return path

    def test_valid_index_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weight_map = {
                "model.layers.0.weight": "model-00001-of-00002.safetensors",
                "model.layers.1.weight": "model-00002-of-00002.safetensors",
            }
            self._write_index(
                root,
                json.dumps(
                    {"metadata": {"total_size": 123}, "weight_map": weight_map}
                ),
            )
            instance = self.reader(root)
            self.assertEqual(instance.weight_map, weight_map)
            self.assertTrue(instance.has("model.layers.0.weight"))
            self.assertFalse(instance.has("missing"))

    def test_missing_index_preserves_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                self.reader(Path(tmp))

    def test_non_regular_entries_fail_closed_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory_index = self._index_path(root)
            directory_index.mkdir()
            with self.assertRaisesRegex(ValueError, "regular file"):
                self.reader(root)
            directory_index.rmdir()

            os.mkfifo(directory_index)
            with self.assertRaisesRegex(ValueError, "regular file"):
                self.reader(root)

    def test_symlink_and_dangling_symlink_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real-index.json"
            real.write_text('{"weight_map": {"a": "shard"}}', encoding="utf-8")
            link = self._index_path(root)
            link.symlink_to(real)
            with self.assertRaisesRegex(ValueError, "regular file"):
                self.reader(root)
            link.unlink()
            link.symlink_to(root / "missing.json")
            with self.assertRaisesRegex(ValueError, "regular file"):
                self.reader(root)

    def test_oversized_sparse_index_rejected_before_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = self._index_path(root)
            with open(index, "wb") as stream:
                stream.truncate(self.max_bytes + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                self.reader(root)

    def test_strict_json_rejections_are_path_qualified(self) -> None:
        cases = {
            "duplicate": b'{"weight_map": {"a": "x"}, "weight_map": {"a": "y"}}',
            "nonfinite": b'{"weight_map": {"a": "x"}, "metadata": {"n": NaN}}',
            "utf8": b"\xff",
            "deep": (
                '{"weight_map": '
                + "[" * 4000
                + "]" * 4000
                + "}"
            ).encode("utf-8"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = self._index_path(root)
            for name, payload in cases.items():
                with self.subTest(name=name):
                    index.write_bytes(payload)
                    with self.assertRaises(ValueError) as raised:
                        self.reader(root)
                    self.assertIn(str(index), str(raised.exception))
        for payload in (b"[]", b'{"weight_map": []}', b'{"weight_map": {"a": 1}}'):
            with self.subTest(payload=payload):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    index = self._write_index(root, payload.decode("utf-8"))
                    with self.assertRaises(ValueError) as raised:
                        self.reader(root)
                    self.assertIn(str(index), str(raised.exception))

    def test_fd_metadata_mutation_during_read_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = self._write_index(root, '{"weight_map": {"a": "shard"}}')
            before = os.stat(index)
            changed_mtime_ns = before.st_mtime_ns + 1_000_000_000
            real_os = self.namespace["os"]
            self.namespace["os"] = _OsProxy(
                read_hook=lambda: os.utime(
                    index, ns=(before.st_atime_ns, changed_mtime_ns)
                )
            )
            try:
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.read_json(index)
            finally:
                self.namespace["os"] = real_os
            self.assertEqual(os.stat(index).st_mtime_ns, changed_mtime_ns)

    def test_post_close_atomic_replacement_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = self._write_index(root, '{"weight_map": {"a": "old"}}')
            replacement = root / "replacement.json"
            replacement.write_text('{"weight_map": {"a": "new"}}', encoding="utf-8")
            real_os = self.namespace["os"]
            self.namespace["os"] = _OsProxy(
                close_hook=lambda: os.replace(replacement, index)
            )
            try:
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.reader(root)
            finally:
                self.namespace["os"] = real_os

    def test_post_close_same_inode_symlink_swap_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = self._write_index(root, '{"weight_map": {"a": "shard"}}')
            backup = root / "backup-index.json"
            real_os = self.namespace["os"]

            def swap_to_symlink() -> None:
                os.replace(index, backup)
                os.symlink(backup.name, index)

            self.namespace["os"] = _OsProxy(close_hook=swap_to_symlink)
            try:
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.reader(root)
            finally:
                self.namespace["os"] = real_os
            self.assertTrue(index.is_symlink())
            self.assertEqual(os.lstat(backup).st_ino, os.stat(index).st_ino)

    def test_regular_to_symlink_swap_between_post_stat_and_final_lstat_fails_closed(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = self._write_index(root, '{"weight_map": {"a": "shard"}}')
            anchor = root / "anchor-index.json"
            os.link(index, anchor)
            real_os = self.namespace["os"]

            def swap_after_stat() -> None:
                os.unlink(index)
                os.symlink(anchor.name, index)

            self.namespace["os"] = _OsProxy(stat_hook=swap_after_stat)
            try:
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.reader(root)
            finally:
                self.namespace["os"] = real_os
            self.assertTrue(index.is_symlink())
            self.assertEqual(os.lstat(anchor).st_ino, os.stat(index).st_ino)


if __name__ == "__main__":
    unittest.main()

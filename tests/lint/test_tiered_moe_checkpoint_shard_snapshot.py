# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for path-bound checkpoint shard hashing in tiered-MoE runtime."""

from __future__ import annotations

import ast
import copy
import hashlib
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
from types import SimpleNamespace
import typing
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_PATH = REPO_ROOT / "hyperflare_recipes/components/tiered_moe/runtime.py"


def _load_helpers() -> dict:
    tree = ast.parse(RUNTIME_PATH.read_text(encoding="utf-8"), filename="runtime.py")
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in {
            "_snapshot_identity",
            "_hash_checkpoint_shard_snapshot",
        }:
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "TieredMoeAttachment":
            for child in node.body:
                if isinstance(child, ast.FunctionDef) and child.name == "checkpoint_key_for":
                    method = copy.deepcopy(child)
                    method.decorator_list = []
                    nodes.append(method)
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "Any": typing.Any,
        "Path": Path,
        "hashlib": hashlib,
        "os": os,
        "stat": stat,
    }
    exec(compile(module, "runtime.py", "exec"), namespace)
    return namespace


def _expected_key(entries: list[tuple[str, str, str]]) -> str:
    combined = hashlib.sha256()
    for rel, header, content_sha in entries:
        combined.update(f"{rel}\0{header}\0{content_sha}\n".encode())
    return f"sha256:{combined.hexdigest()[:32]}"


class TieredMoeCheckpointShardSnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ns = _load_helpers()
        self.hash_shard = self.ns["_hash_checkpoint_shard_snapshot"]
        self.key_for = self.ns["checkpoint_key_for"]
        modules = mock.patch.dict(sys.modules, {"ignition": None})
        modules.start()
        self.addCleanup(modules.stop)

    def _manifest(self, root: Path, *shards: tuple[str, str]) -> SimpleNamespace:
        return SimpleNamespace(
            snapshot=str(root),
            shards=[
                SimpleNamespace(path=rel, header_sha256=header)
                for rel, header in shards
            ],
        )

    def test_valid_regular_and_multi_chunk_shards_match_existing_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "a.safetensors"
            second = root / "b.safetensors"
            first.write_bytes(b"first shard payload")
            second.write_bytes(b"second shard payload" * 100_000)
            self.assertEqual(self.hash_shard(first), hashlib.sha256(first.read_bytes()).hexdigest())
            self.assertEqual(self.hash_shard(second), hashlib.sha256(second.read_bytes()).hexdigest())
            manifest = self._manifest(root, ("a.safetensors", "hdr-a"), ("b.safetensors", "hdr-b"))
            self.assertEqual(
                self.key_for(manifest),
                _expected_key([
                    ("a.safetensors", "hdr-a", hashlib.sha256(first.read_bytes()).hexdigest()),
                    ("b.safetensors", "hdr-b", hashlib.sha256(second.read_bytes()).hexdigest()),
                ]),
            )

    def test_symlink_to_regular_shard_is_rejected_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "blob.bin"
            target.write_bytes(b"checkpoint shard bytes")
            link = root / "shard.safetensors"
            link.symlink_to(target.name)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                self.hash_shard(link)
            manifest = self._manifest(root, ("shard.safetensors", "hdr-link"))
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                self.key_for(manifest)

    def test_missing_shards_return_none_and_dangling_symlink_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = self._manifest(root, ("missing.safetensors", "hdr"))
            self.assertIsNone(self.key_for(missing))
            dangling = root / "dangling.safetensors"
            dangling.symlink_to(root / "absent.bin")
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                self.key_for(self._manifest(root, ("dangling.safetensors", "hdr")))
            self.assertIsNone(self.key_for(SimpleNamespace(shards=[])))

    def test_fifo_directory_and_symlink_to_fifo_fail_closed_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                self.hash_shard(root)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                self.key_for(self._manifest(root, (".", "hdr-dir")))
            if hasattr(os, "mkfifo"):
                fifo = root / "shard.fifo"
                os.mkfifo(fifo)
                with self.assertRaisesRegex(ValueError, "must be a regular file"):
                    self.hash_shard(fifo)
                with self.assertRaisesRegex(ValueError, "must be a regular file"):
                    self.key_for(self._manifest(root, ("shard.fifo", "hdr-fifo")))
                fifo_link = root / "shard-link.fifo"
                fifo_link.symlink_to(fifo.name)
                with self.assertRaisesRegex(ValueError, "must be a regular file"):
                    self.hash_shard(fifo_link)

    def test_atomic_path_replacement_and_removal_after_read_fail_closed(self) -> None:
        for remove in (False, True):
            with self.subTest(remove=remove), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path = root / "shard.safetensors"
                path.write_bytes(b"old shard bytes")
                hidden = root / "hidden.safetensors"
                real_fstat = os.fstat
                calls = 0

                def replace_on_second_fstat(fd):
                    nonlocal calls
                    calls += 1
                    info = real_fstat(fd)
                    if calls == 2:
                        if remove:
                            path.unlink()
                        else:
                            os.replace(path, hidden)
                            path.write_bytes(b"new shard bytes")
                    return info

                with mock.patch.object(os, "fstat", side_effect=replace_on_second_fstat):
                    with self.assertRaisesRegex(ValueError, "changed while hashing"):
                        self.hash_shard(path)
                self.assertEqual(calls, 2)

    def test_ctime_only_mutation_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shard.safetensors"
            path.write_bytes(b"stable bytes")
            real = os.lstat(path)
            before = SimpleNamespace(
                st_mode=real.st_mode,
                st_dev=real.st_dev,
                st_ino=real.st_ino,
                st_size=real.st_size,
                st_mtime_ns=real.st_mtime_ns,
                st_ctime_ns=real.st_ctime_ns,
            )
            after = SimpleNamespace(
                st_mode=real.st_mode,
                st_dev=real.st_dev,
                st_ino=real.st_ino,
                st_size=real.st_size,
                st_mtime_ns=real.st_mtime_ns,
                st_ctime_ns=real.st_ctime_ns + 1,
            )
            with mock.patch.object(os, "fstat", side_effect=[before, after]):
                with self.assertRaisesRegex(ValueError, "changed while hashing"):
                    self.hash_shard(path)

    def test_regular_path_replaced_by_symlink_to_same_inode_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "shard.safetensors"
            hidden = root / "hidden.safetensors"
            path.write_bytes(b"same inode bytes")
            real_fstat = os.fstat
            calls = 0

            def symlink_swap_on_second_fstat(fd):
                nonlocal calls
                calls += 1
                info = real_fstat(fd)
                if calls == 2:
                    os.replace(path, hidden)
                    path.symlink_to(hidden)
                return info

            with mock.patch.object(os, "fstat", side_effect=symlink_swap_on_second_fstat):
                with self.assertRaisesRegex(ValueError, "changed while hashing"):
                    self.hash_shard(path)
            self.assertEqual(calls, 2)
            self.assertTrue(path.is_symlink())

    def test_regular_to_symlink_swap_between_post_stat_and_final_lstat_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "shard.safetensors"
            hidden = root / "hidden.safetensors"
            path.write_bytes(b"same inode bytes")
            real_stat = os.stat
            swapped = False

            def swap_after_post_stat(candidate, *args, **kwargs):
                nonlocal swapped
                info = real_stat(candidate, *args, **kwargs)
                if not swapped and Path(candidate) == path:
                    swapped = True
                    os.replace(path, hidden)
                    path.symlink_to(hidden.name)
                return info

            with mock.patch.object(os, "stat", side_effect=swap_after_post_stat):
                with self.assertRaisesRegex(ValueError, "changed while hashing"):
                    self.hash_shard(path)
            self.assertTrue(swapped)
            self.assertTrue(path.is_symlink())

    def test_target_swap_between_post_stat_and_final_lstat_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "shard.safetensors"
            path.write_bytes(b"old target bytes")
            replacement = root / "replacement.bin"
            replacement.write_bytes(b"new target bytes")
            real_stat = os.stat
            swapped = False

            def swap_target_after_post_stat(candidate, *args, **kwargs):
                nonlocal swapped
                info = real_stat(candidate, *args, **kwargs)
                if not swapped and Path(candidate) == path:
                    swapped = True
                    os.replace(replacement, path)
                return info

            with mock.patch.object(os, "stat", side_effect=swap_target_after_post_stat):
                with self.assertRaisesRegex(ValueError, "changed while hashing"):
                    self.hash_shard(path)
            self.assertTrue(swapped)
            self.assertEqual(path.read_bytes(), b"new target bytes")

    def test_regular_entry_final_observation_is_lstat_without_extra_stat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "shard.safetensors"
            hidden = root / "hidden.safetensors"
            path.write_bytes(b"same inode bytes")
            real_stat = os.stat
            path_stats = 0

            def swap_to_symlink_on_second_path_stat(path_value, *args, **kwargs):
                nonlocal path_stats
                if Path(path_value) == path:
                    path_stats += 1
                    if path_stats == 2:
                        os.replace(path, hidden)
                        path.symlink_to(hidden)
                return real_stat(path_value, *args, **kwargs)

            with mock.patch.object(
                os, "stat", side_effect=swap_to_symlink_on_second_path_stat
            ):
                self.assertEqual(self.hash_shard(path), hashlib.sha256(b"same inode bytes").hexdigest())
            self.assertEqual(path_stats, 1)
            self.assertFalse(path.is_symlink())

    def test_remote_manifest_digest_path_is_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote_sha = "a" * 64

            class Remote:
                files = {"shard.safetensors": {"sha256": remote_sha}}

                def name(self, path: Path) -> str:
                    return path.name

            ignition = types.ModuleType("ignition")
            ignition.__path__ = []
            preparation = types.ModuleType("ignition.preparation")
            preparation.__path__ = []
            checkpoint_source = types.ModuleType("ignition.preparation.checkpoint_source")
            checkpoint_source.source_for = lambda _path: Remote()
            ignition.preparation = preparation
            preparation.checkpoint_source = checkpoint_source
            fake_modules = {
                "ignition": ignition,
                "ignition.preparation": preparation,
                "ignition.preparation.checkpoint_source": checkpoint_source,
            }
            with mock.patch.dict(sys.modules, fake_modules):
                manifest = self._manifest(root, ("shard.safetensors", "hdr-remote"))
                self.assertEqual(
                    self.key_for(manifest),
                    _expected_key([("shard.safetensors", "hdr-remote", remote_sha)]),
                )
            missing_digest = types.ModuleType("ignition.preparation.checkpoint_source")
            missing_digest.source_for = lambda _path: SimpleNamespace(
                name=lambda path: path.name,
                files={"shard.safetensors": {}},
            )
            fake_modules["ignition.preparation.checkpoint_source"] = missing_digest
            preparation.checkpoint_source = missing_digest
            with mock.patch.dict(sys.modules, fake_modules):
                self.assertIsNone(self.key_for(self._manifest(root, ("shard.safetensors", "hdr"))))


if __name__ == "__main__":
    unittest.main()

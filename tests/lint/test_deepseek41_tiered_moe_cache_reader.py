#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the bounded tiered-MoE offload cache metadata reader."""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import stat
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKER_PATH = REPO_ROOT / "hyperflare_recipes/components/tiered_moe/packer.py"
HELPER_NAMES = {
    "MAX_CACHE_METADATA_BYTES",
    "_CACHE_READ_CHUNK_BYTES",
    "_MAX_CACHE_JSON_DEPTH",
    "_cache_file_identity",
    "_read_cache_regular_snapshot",
    "_parse_cache_json",
}


def _load_helpers() -> dict:
    tree = ast.parse(PACKER_PATH.read_text(encoding="utf-8"))
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = {target.id for target in node.targets if isinstance(target, ast.Name)}
            if names & HELPER_NAMES:
                body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in HELPER_NAMES:
            body.append(node)
    module = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "Path": Path, "os": os, "json": json, "math": math, "stat": stat,
    }
    exec(compile(module, str(PACKER_PATH), "exec"), namespace)
    return namespace


def _load_check_existing(namespace: dict):
    tree = ast.parse(PACKER_PATH.read_text(encoding="utf-8"))
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "TieredExpertExtentPacker"
    )
    method = next(
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "_check_existing"
    )
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0,
    )
    module = ast.Module(body=[future, method], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace.update(struct=struct, SCALES_CACHE_VERSION=2)
    exec(compile(module, str(PACKER_PATH), "exec"), namespace)
    return namespace["_check_existing"]


def _layout(seg_idx: int = 0, rel_off: int = 0, nbytes: int = 6) -> bytes:
    return struct.pack("<IIQQ", seg_idx, 0, rel_off, nbytes)


def _valid_manifest() -> dict:
    return {
        "format": "single_slab_v1",
        "num_layers": 2,
        "num_experts": 1,
        "intermediate_size": 8,
        "rank": 0,
        "world_size": 1,
        "slab_bytes": 42,
        "b_w1": 1,
        "b_w2": 2,
        "b_w1s": 3,
        "b_w2s": 4,
        "csf_resident_scales": False,
        "segments": ["seg.bin"],
    }


def _fake_packer(root: Path):
    return SimpleNamespace(
        _manifest_path=root / "manifest.json",
        _dir_path=root / "dir.bin",
        _scales_path=root / "scales.pt",
        extents_dir=root,
        config=SimpleNamespace(
            num_layers=2, num_experts=1, intermediate_size=8, rank=0, world_size=1,
        ),
        _load_cached_scales_if_present=lambda **kwargs: None,
    )


def _layout_obj():
    return SimpleNamespace(
        slab_bytes=42, b_w1=1, b_w2=2, b_w1s=3, b_w2s=4,
        csf_resident_scales=False, template_a4_prefill_scales=False,
    )


class CacheReaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ns = _load_helpers()
        self.read_snapshot = self.ns["_read_cache_regular_snapshot"]
        self.parse_json = self.ns["_parse_cache_json"]
        self.check_existing = _load_check_existing(self.ns)
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_valid_cache(self) -> None:
        (self.root / "seg.bin").write_bytes(b"segment")
        (self.root / "manifest.json").write_text(
            json.dumps(_valid_manifest()), encoding="utf-8",
        )
        (self.root / "dir.bin").write_bytes(_layout(0) + _layout(1, 6, 6))

    def test_valid_cache_is_accepted(self) -> None:
        self._write_valid_cache()
        packer = _fake_packer(self.root)
        self.assertTrue(self.check_existing(packer, _layout_obj()))
        self.assertEqual(packer._seg_paths, [self.root / "seg.bin"])
        self.assertEqual(packer._existing_dir_entries, [(0, 0, 6), (1, 6, 6)])

    def test_missing_cache_paths_are_rejected(self) -> None:
        self.assertFalse(self.check_existing(_fake_packer(self.root), _layout_obj()))

    def test_fifo_manifest_is_rejected_without_blocking(self) -> None:
        self._write_valid_cache()
        manifest = self.root / "manifest.json"
        manifest.unlink()
        os.mkfifo(manifest)
        self.assertFalse(self.check_existing(_fake_packer(self.root), _layout_obj()))

    def test_symlink_manifest_is_rejected(self) -> None:
        self._write_valid_cache()
        manifest = self.root / "manifest.json"
        real = self.root / "real-manifest.json"
        manifest.rename(real)
        manifest.symlink_to(real)
        self.assertFalse(self.check_existing(_fake_packer(self.root), _layout_obj()))

    def test_fifo_and_symlink_dir_index_are_rejected(self) -> None:
        self._write_valid_cache()
        dir_path = self.root / "dir.bin"
        real = self.root / "real-dir.bin"
        dir_path.rename(real)
        dir_path.symlink_to(real)
        self.assertFalse(self.check_existing(_fake_packer(self.root), _layout_obj()))
        dir_path.unlink()
        os.mkfifo(dir_path)
        self.assertFalse(self.check_existing(_fake_packer(self.root), _layout_obj()))

    def test_malformed_and_duplicate_manifest_is_rejected(self) -> None:
        self._write_valid_cache()
        (self.root / "manifest.json").write_text(
            '{"format":"single_slab_v1","format":"single_slab_v1"}', encoding="utf-8",
        )
        self.assertFalse(self.check_existing(_fake_packer(self.root), _layout_obj()))

    def test_snapshot_reads_regular_file_and_rejects_bad_paths(self) -> None:
        regular = self.root / "regular.bin"
        regular.write_bytes(b"hello")
        self.assertEqual(self.read_snapshot(regular, max_bytes=5), b"hello")
        with self.assertRaises(ValueError):
            self.read_snapshot(regular, max_bytes=4)
        with self.assertRaises(FileNotFoundError):
            self.read_snapshot(self.root / "missing.bin", max_bytes=5)

        fifo = self.root / "fifo.bin"
        os.mkfifo(fifo)
        with self.assertRaises(ValueError):
            self.read_snapshot(fifo, max_bytes=5)
        directory = self.root / "directory.bin"
        directory.mkdir()
        with self.assertRaises(ValueError):
            self.read_snapshot(directory, max_bytes=5)
        symlink = self.root / "symlink.bin"
        symlink.symlink_to(regular)
        with self.assertRaises(ValueError):
            self.read_snapshot(symlink, max_bytes=5)
        dangling = self.root / "dangling.bin"
        dangling.symlink_to(self.root / "absent.bin")
        with self.assertRaises(ValueError):
            self.read_snapshot(dangling, max_bytes=5)
        self.assertTrue(stat.S_ISFIFO(os.lstat(fifo).st_mode))

    def test_snapshot_rejects_path_replacement_before_and_after_read(self) -> None:
        first = self.root / "first.bin"
        second = self.root / "second.bin"
        first.write_bytes(b"first")
        second.write_bytes(b"other")
        real_open = os.open
        real_replace = os.replace

        def open_after_swap(path, flags, *args, **kwargs):
            real_replace(second, path)
            return real_open(path, flags, *args, **kwargs)

        with mock.patch.object(os, "open", side_effect=open_after_swap):
            with self.assertRaises(ValueError):
                self.read_snapshot(first, max_bytes=16)

        stable = self.root / "stable.bin"
        stable.write_bytes(b"stable")
        replacement = self.root / "replacement.bin"
        replacement.write_bytes(b"replace")
        real_close = os.close

        def close_after_replace(fd):
            real_replace(replacement, stable)
            real_close(fd)

        with mock.patch.object(os, "close", side_effect=close_after_replace):
            with self.assertRaises(ValueError):
                self.read_snapshot(stable, max_bytes=16)

    def test_strict_cache_json_parser(self) -> None:
        path = self.root / "manifest.json"
        self.assertEqual(self.parse_json(b'{"a": 1}', path), {"a": 1})
        for raw in (
            b'[]',
            b'{"a": 1, "a": 2}',
            b'{"a": NaN}',
            b'{"a": Infinity}',
            b'{"a": "\xff"}',
            b'{"a": ' + b"[" * 128 + b"]" * 128 + b"}",
        ):
            with self.subTest(raw=raw[:24]):
                with self.assertRaises(ValueError):
                    self.parse_json(raw, path)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regular-file and stable-read tests for shard headers."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
from types import SimpleNamespace
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module_direct(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_shadow_accounting():
    saved = {
        key: value
        for key, value in sys.modules.items()
        if key == "hyperflare_recipes" or key.startswith("hyperflare_recipes.")
    }
    pkg_root = types.ModuleType("hyperflare_recipes")
    pkg_root.__path__ = [str(REPO_ROOT / "hyperflare_recipes")]
    pkg_comp = types.ModuleType("hyperflare_recipes.components")
    pkg_comp.__path__ = [str(REPO_ROOT / "hyperflare_recipes/components")]
    pkg_rec = types.ModuleType("hyperflare_recipes.recipes")
    pkg_rec.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes")]
    pkg_ds41 = types.ModuleType("hyperflare_recipes.recipes.deepseek41")
    pkg_ds41.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes/deepseek41")]
    fake_params = types.ModuleType("hyperflare_recipes.parameters")
    fake_params.mxfp8_packed_bytes = lambda r, c: r * c + 2 * (r * c // 32)
    sys.modules["hyperflare_recipes"] = pkg_root
    sys.modules["hyperflare_recipes.parameters"] = fake_params
    sys.modules["hyperflare_recipes.components"] = pkg_comp
    sys.modules["hyperflare_recipes.recipes"] = pkg_rec
    sys.modules["hyperflare_recipes.recipes.deepseek41"] = pkg_ds41
    try:
        _load_module_direct(
            "hyperflare_recipes.components.shadow_csf",
            REPO_ROOT / "hyperflare_recipes/components/shadow_csf.py",
        )
        _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.config",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/config.py",
        )
        return _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.shadow_accounting",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/shadow_accounting.py",
        )
    finally:
        for key in list(sys.modules):
            if key == "hyperflare_recipes" or key.startswith("hyperflare_recipes."):
                sys.modules.pop(key, None)
        sys.modules.update(saved)


def _write_header(path: Path, header: dict) -> None:
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\x00")


class SafetensorsHeaderReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.accounting = _load_shadow_accounting()

    def test_valid_regular_and_symlink_headers(self) -> None:
        header = {"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root / "model.safetensors"
            _write_header(shard, header)
            self.assertEqual(self.accounting.read_safetensors_header_strict(shard), header)
            link = root / "linked.safetensors"
            link.symlink_to(shard)
            self.assertEqual(self.accounting.read_safetensors_header_strict(link), header)

    def test_missing_directory_and_fifo_shards_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "missing"):
                self.accounting.read_safetensors_header_strict(root / "missing.safetensors")
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                self.accounting.read_safetensors_header_strict(root)
            if hasattr(os, "mkfifo"):
                fifo = root / "pipe.safetensors"
                os.mkfifo(fifo)
                with self.assertRaisesRegex(ValueError, "not a regular file"):
                    self.accounting.read_safetensors_header_strict(fifo)

    def test_header_reader_rejects_changed_inode_or_size_mid_read(self) -> None:
        header = {"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "model.safetensors"
            _write_header(shard, header)
            info = shard.stat()
            before = SimpleNamespace(
                st_mode=stat.S_IFREG | 0o600, st_dev=info.st_dev, st_ino=info.st_ino,
                st_size=info.st_size, st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns,
            )
            after = SimpleNamespace(
                st_mode=before.st_mode, st_dev=before.st_dev, st_ino=before.st_ino + 1,
                st_size=before.st_size, st_mtime_ns=before.st_mtime_ns,
                st_ctime_ns=before.st_ctime_ns,
            )
            with mock.patch.object(self.accounting.os, "fstat", side_effect=[before, after]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.accounting.read_safetensors_header_strict(shard)
            grown = SimpleNamespace(
                st_mode=before.st_mode, st_dev=before.st_dev, st_ino=before.st_ino,
                st_size=before.st_size + 1, st_mtime_ns=before.st_mtime_ns,
                st_ctime_ns=before.st_ctime_ns,
            )
            with mock.patch.object(self.accounting.os, "fstat", side_effect=[before, grown]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.accounting.read_safetensors_header_strict(shard)

    def test_truncated_and_oversized_header_lengths_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            short = root / "short.safetensors"
            short.write_bytes(b"\x00" * 7)
            with self.assertRaisesRegex(ValueError, "truncated safetensors header length"):
                self.accounting.read_safetensors_header_strict(short)
            huge = root / "huge.safetensors"
            huge.write_bytes(struct.pack("<Q", (256 << 20) + 1))
            with self.assertRaisesRegex(ValueError, "invalid safetensors header length"):
                self.accounting.read_safetensors_header_strict(huge)


if __name__ == "__main__":
    unittest.main()

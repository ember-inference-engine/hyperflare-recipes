# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for the DirectWeightLoader quantization config snapshot reader."""

from __future__ import annotations

import ast
from functools import cached_property
import json
from math import isfinite
import os
from pathlib import Path
import stat
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_PATH = REPO_ROOT / "hyperflare_recipes/components/weights.py"
MAX_CONFIG_BYTES = 128 << 20


def _load_reader():
    tree = ast.parse(WEIGHTS_PATH.read_text(encoding="utf-8"))
    wanted = {"_stat_identity", "_read_quantization_config"}
    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert len(functions) == len(wanted)
    loader_cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DirectWeightLoader"
    )
    quantization = next(
        node for node in loader_cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "quantization"
    )
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0,
    )
    module = ast.Module(body=[future, *functions], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "__name__": "test_b8_128_direct_weight_reader",
        "Path": Path,
        "isfinite": isfinite,
        "json": json,
        "os": os,
        "stat": stat,
        "MAX_QUANTIZATION_CONFIG_BYTES": MAX_CONFIG_BYTES,
    }
    exec(compile(module, str(WEIGHTS_PATH), "exec"), namespace)

    method_module = ast.Module(body=[future, quantization], type_ignores=[])
    ast.fix_missing_locations(method_module)
    method_namespace = {
        **namespace,
        "cached_property": cached_property,
        "quantized_layers": lambda config: {"config": config},
    }
    exec(compile(method_module, str(WEIGHTS_PATH), "exec"), method_namespace)
    return namespace, method_namespace


class DirectWeightQuantizationConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns, cls.method_ns = _load_reader()

    def _loader(self, metadata_path: Path):
        loader_type = type(
            "DummyDirectWeightLoader",
            (),
            {"quantization": self.method_ns["quantization"]},
        )
        loader = loader_type()
        loader.manifest = SimpleNamespace(metadata_path=metadata_path)
        return loader

    def test_valid_regular_config_parses_through_cached_property(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            payload = {"quantization_config": {"quant_method": "mxfp4"}}
            config_path.write_text(json.dumps(payload), encoding="utf-8")
            loader = self._loader(root)
            self.assertEqual(loader.quantization, {"config": payload})
            config_path.write_text(json.dumps({"changed": True}), encoding="utf-8")
            self.assertEqual(loader.quantization, {"config": payload})

    def test_missing_or_nonregular_config_fails_closed_without_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            directory = root / "directory"
            directory.mkdir()
            other_root = root / "other"
            other_root.mkdir()
            os.symlink(directory, other_root / "config.json")
            fifo_root = root / "fifo"
            fifo_root.mkdir()
            os.mkfifo(fifo_root / "config.json")
            dangling_root = root / "dangling"
            dangling_root.mkdir()
            os.symlink(root / "absent-target", dangling_root / "config.json")
            with self.assertRaises(ValueError):
                self.ns["_read_quantization_config"](root)
            missing_dir = root / "dir-parent"
            missing_dir.mkdir()
            with self.assertRaises(ValueError):
                self.ns["_read_quantization_config"](missing_dir)

            target_root = root / "target"
            target_root.mkdir()
            (target_root / "config.json").write_text("{}", encoding="utf-8")
            link_root = root / "link"
            link_root.mkdir()
            os.symlink(target_root / "config.json", link_root / "config.json")
            with self.assertRaisesRegex(ValueError, "regular file"):
                self.ns["_read_quantization_config"](link_root)
            with self.assertRaisesRegex(ValueError, "regular file"):
                self.ns["_read_quantization_config"](fifo_root)
            with self.assertRaisesRegex(ValueError, "regular file"):
                self.ns["_read_quantization_config"](dangling_root)

            dir_config = root / "dir-as-config"
            dir_config.mkdir()
            (dir_config / "config.json").mkdir()
            with self.assertRaisesRegex(ValueError, "regular file"):
                self.ns["_read_quantization_config"](dir_config)

    def test_oversized_sparse_config_rejected_before_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            with config_path.open("wb") as handle:
                handle.seek(MAX_CONFIG_BYTES)
                handle.write(b"x")
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                self.ns["_read_quantization_config"](root)

    def test_duplicate_nonfinite_invalid_utf8_and_deep_json_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            cases = (
                ("duplicate", b'{"a": 1, "a": 2}', "duplicate"),
                ("nan", b'{"a": NaN}', "non-finite"),
                ("infinity", b'{"a": Infinity}', "non-finite"),
                ("utf8", b"\xff{}", "utf-8"),
                ("deep", b"[" * 2000 + b"]" * 2000, "nested too deeply"),
            )
            for label, raw, pattern in cases:
                with self.subTest(label=label):
                    config_path.write_bytes(raw)
                    with self.assertRaisesRegex(ValueError, pattern):
                        self.ns["_read_quantization_config"](root)

    def test_fd_identity_change_during_read_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            config_path.write_text('{"a": 1}', encoding="utf-8")
            real_fstat = os.fstat
            calls = 0

            def mutated_fstat(fd):
                nonlocal calls
                calls += 1
                info = real_fstat(fd)
                if calls == 2:
                    values = {name: getattr(info, name) for name in (
                        "st_mode", "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns",
                    )}
                    values["st_ctime_ns"] += 1
                    return SimpleNamespace(**values)
                return info

            with mock.patch.object(os, "fstat", side_effect=mutated_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.ns["_read_quantization_config"](root)
            self.assertEqual(calls, 2)

    def test_post_read_path_replacement_or_symlink_swap_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.json"
            config_path.write_text('{"version": 1}', encoding="utf-8")
            replacement = root / "replacement.json"
            replacement.write_text('{"version": 2}', encoding="utf-8")
            original_info = os.lstat(config_path)
            replacement_info = os.lstat(replacement)
            with mock.patch.object(
                os, "lstat", side_effect=[original_info, replacement_info],
            ):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.ns["_read_quantization_config"](root)

            link = root / "link.json"
            os.symlink(config_path, link)
            link_info = os.lstat(link)
            with mock.patch.object(os, "lstat", side_effect=[original_info, link_info]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.ns["_read_quantization_config"](root)


if __name__ == "__main__":
    unittest.main()

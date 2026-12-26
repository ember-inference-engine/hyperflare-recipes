# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU tests for local DFly2 checkpoint resolution."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import stat
from types import ModuleType, SimpleNamespace
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/recipe.py"
MAX_CONFIG_BYTES = 128 << 20


def _load_recipe_functions():
    tree = ast.parse(RECIPE_PATH.read_text(encoding="utf-8"))
    functions = []
    wanted = {"_validate_local_dfly2_config", "_resolve_dfly2_checkpoint"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            functions.append(node)
    assert len(functions) == len(wanted)
    module = ast.Module(body=functions, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "__name__": "test_b8_111_recipe_functions",
        "os": os,
        "stat": stat,
        "Path": Path,
        "DFLY2_REPOSITORY": "dummy/dfly2",
        "DFLY2_REVISION": "rev123",
        "_MAX_DFLY2_CONFIG_BYTES": MAX_CONFIG_BYTES,
    }
    exec(compile(module, str(RECIPE_PATH), "exec"), namespace)
    return namespace


class _FakeHub:
    def __init__(self):
        self.calls = []

    def module(self):
        calls = self.calls

        def snapshot_download(*args, **kwargs):
            calls.append((args, kwargs))
            return "/fake/hf-dfly2"

        module = ModuleType("huggingface_hub")
        module.snapshot_download = snapshot_download
        return module


class TestLocalDfly2Resolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _load_recipe_functions()

    def _resolve(self, snapshot: Path):
        hub = _FakeHub()
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub.module()}):
            result = self.ns["_resolve_dfly2_checkpoint"](
                str(snapshot), SimpleNamespace(hub_cache="/cache/hub")
            )
        return result, hub.calls

    def test_existing_local_bad_configs_fail_closed_without_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label in ("missing", "fifo", "directory", "dangling", "oversized"):
                with self.subTest(label=label):
                    snapshot = root / label
                    local = snapshot / "dfly2"
                    local.mkdir(parents=True)
                    config = local / "config.json"
                    if label == "fifo":
                        os.mkfifo(config)
                    elif label == "directory":
                        config.mkdir()
                    elif label == "dangling":
                        os.symlink(local / "absent-target.json", config)
                    elif label == "oversized":
                        with config.open("wb") as handle:
                            handle.seek(MAX_CONFIG_BYTES)
                            handle.write(b" ")
                    with self.assertRaises(ValueError):
                        self._resolve(snapshot)

    def test_invalid_local_container_fails_closed_without_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file_local = root / "file-local" / "dfly2"
            file_local.parent.mkdir()
            file_local.write_text("not a directory", encoding="utf-8")
            with self.assertRaises(ValueError):
                self._resolve(root / "file-local")
            dangling_local = root / "dangling-local" / "dfly2"
            dangling_local.parent.mkdir()
            os.symlink(root / "missing-dir", dangling_local)
            with self.assertRaises(ValueError):
                self._resolve(root / "dangling-local")

    def test_valid_local_regular_and_symlink_config_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            regular_snapshot = root / "regular"
            regular_local = regular_snapshot / "dfly2"
            regular_local.mkdir(parents=True)
            (regular_local / "config.json").write_text(
                json.dumps({"model_type": "dfly2"}), encoding="utf-8"
            )
            result, calls = self._resolve(regular_snapshot)
            self.assertEqual(result, str(regular_local))
            self.assertEqual(calls, [])

            symlink_snapshot = root / "symlink"
            symlink_local = symlink_snapshot / "dfly2"
            symlink_local.mkdir(parents=True)
            blob = symlink_snapshot / "config.blob.json"
            blob.write_text(json.dumps({"model_type": "dfly2"}), encoding="utf-8")
            (symlink_local / "config.json").symlink_to(blob)
            result, calls = self._resolve(symlink_snapshot)
            self.assertEqual(result, str(symlink_local))
            self.assertEqual(calls, [])

            dir_symlink_snapshot = root / "dir-symlink"
            real_dir = root / "real-dfly2"
            real_dir.mkdir()
            (real_dir / "config.json").write_text("{}", encoding="utf-8")
            dir_symlink_snapshot.mkdir()
            os.symlink(real_dir, dir_symlink_snapshot / "dfly2")
            result, calls = self._resolve(dir_symlink_snapshot)
            self.assertEqual(result, str(dir_symlink_snapshot / "dfly2"))
            self.assertEqual(calls, [])

    def test_absent_local_directory_keeps_snapshot_download_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "snapshot"
            snapshot.mkdir()
            result, calls = self._resolve(snapshot)
            self.assertEqual(result, "/fake/hf-dfly2")
            self.assertEqual(len(calls), 1)
            args, kwargs = calls[0]
            self.assertEqual(args, ("dummy/dfly2",))
            self.assertEqual(kwargs["revision"], "rev123")
            self.assertEqual(kwargs["cache_dir"], "/cache/hub")
            self.assertEqual(
                kwargs["allow_patterns"],
                ("config.json", "model.safetensors*", "*.index.json"),
            )


if __name__ == "__main__":
    unittest.main()

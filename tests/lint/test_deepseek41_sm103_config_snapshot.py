# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only snapshot/path-identity tests for ``SM103Config.load``."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]

# Load only the leaf modules; recipe package __init__ imports the GPU runtime.
def _load_sm103():
    saved = {
        key: value
        for key, value in sys.modules.items()
        if key == "hyperflare_recipes" or key.startswith("hyperflare_recipes.")
    }
    try:
        for name, relative in (
            ("hyperflare_recipes", "hyperflare_recipes"),
            ("hyperflare_recipes.recipes", "hyperflare_recipes/recipes"),
            ("hyperflare_recipes.recipes.deepseek41", "hyperflare_recipes/recipes/deepseek41"),
            ("hyperflare_recipes.components", "hyperflare_recipes/components"),
        ):
            package = types.ModuleType(name)
            package.__path__ = [str(REPO_ROOT / relative)]
            sys.modules[name] = package
        from hyperflare_recipes.recipes.deepseek41 import sm103 as loaded  # noqa: PLC0415

        return loaded
    finally:
        for key in list(sys.modules):
            if key == "hyperflare_recipes" or key.startswith("hyperflare_recipes."):
                sys.modules.pop(key, None)
        sys.modules.update(saved)


sm103 = _load_sm103()


def _config() -> dict:
    return {
        "version": 1,
        "placements": {
            "layers.0.ffn": {"experts": 2, "host": [1], "hbm": [0]},
        },
        "host_lane_clusters": 4,
    }


class SM103ConfigSnapshotTests(unittest.TestCase):
    def test_load_reads_regular_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sm103.json"
            path.write_text(json.dumps(_config()), encoding="utf-8")
            config = sm103.SM103Config.load(path)
        self.assertEqual(len(config.placements), 1)
        self.assertEqual(config.host_lane_clusters, 4)

    def test_atomic_path_replacement_after_open_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "sm103.json"
            replacement = root / "replacement.json"
            path.write_text(json.dumps(_config()), encoding="utf-8")
            replacement.write_text(json.dumps({**_config(), "host_lane_clusters": 5}), encoding="utf-8")
            real_fstat = sm103.os.fstat
            calls = 0

            def replace_after_read(fd):
                nonlocal calls
                calls += 1
                stats = real_fstat(fd)
                if calls == 2:
                    os.replace(replacement, path)
                return stats

            with mock.patch.object(sm103.os, "fstat", side_effect=replace_after_read):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    sm103.SM103Config.load(path)

    def test_ctime_only_fd_change_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sm103.json"
            path.write_text(json.dumps(_config()), encoding="utf-8")
            real_fstat = sm103.os.fstat
            calls = 0

            def change_ctime(fd):
                nonlocal calls
                calls += 1
                stats = real_fstat(fd)
                if calls == 2:
                    return types.SimpleNamespace(
                        st_dev=stats.st_dev,
                        st_ino=stats.st_ino,
                        st_size=stats.st_size,
                        st_mtime_ns=stats.st_mtime_ns,
                        st_ctime_ns=stats.st_ctime_ns + 1,
                    )
                return stats

            with mock.patch.object(sm103.os, "fstat", side_effect=change_ctime):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    sm103.SM103Config.load(path)

    def test_fifo_directory_and_oversize_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fifo = root / "fifo.json"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                sm103.SM103Config.load(fifo)
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                sm103.SM103Config.load(root)
            oversized = root / "oversized.json"
            with oversized.open("wb") as stream:
                stream.truncate(sm103.MAX_CONFIG_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                sm103.SM103Config.load(oversized)


if __name__ == "__main__":
    unittest.main()

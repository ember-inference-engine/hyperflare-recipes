# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for the SM103 preparation config snapshot."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/sm103.py"

_ADDED_PATHS = [
    str(REPO_ROOT),
]
_SAVED_MODULES = {}
for name in (
    "hyperflare_recipes",
    "hyperflare_recipes.components",
    "hyperflare_recipes.components.expert_placement",
):
    _SAVED_MODULES[name] = sys.modules.get(name)
sys.path.insert(0, str(REPO_ROOT))
_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_sm103_config_snapshot_test", MODULE_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
sm103 = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = sm103
_SPEC.loader.exec_module(sm103)


def _cleanup_modules() -> None:
    for name, previous in _SAVED_MODULES.items():
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    sys.modules.pop(_SPEC.name, None)
    if str(REPO_ROOT) in sys.path:
        sys.path.remove(str(REPO_ROOT))


def _config() -> dict:
    return {
        "version": 1,
        "host_lane_clusters": 4,
        "execution": "reference",
        "placements": {
            "layers.0.ffn": {"experts": 2, "host": [1], "hbm": [0]},
        },
    }


class SM103ConfigSnapshotTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls) -> None:
        _cleanup_modules()

    def test_valid_config_loads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sm103.json"
            path.write_text(json.dumps(_config()), encoding="utf-8")
            loaded = sm103.SM103Config.load(path)
            self.assertEqual(loaded.to_dict()["placements"]["layers.0.ffn"]["experts"], 2)
            self.assertEqual(loaded.host_lane_clusters, 4)

    def test_strict_json_and_utf8_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "sm103.json"
            cases = (
                ('{"version": 1, "version": 1}', "duplicate SM103"),
                ('{"version": 1, "x": NaN}', "invalid SM103 preparation JSON constant"),
                ('{"version": 1, "x": Infinity}', "invalid SM103 preparation JSON constant"),
                ('{"version": 1, "x": 1e999}', "invalid SM103 preparation JSON number"),
            )
            for text, expected in cases:
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, expected):
                        sm103.SM103Config.load(path)
            path.write_text("[" * 10000 + "]" * 10000, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nesting"):
                sm103.SM103Config.load(path)
            path.write_bytes(b'{"version": "\xff"}')
            with self.assertRaisesRegex(ValueError, "not valid UTF-8"):
                sm103.SM103Config.load(path)

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlinks")
    def test_stable_symlink_config_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "real.json"
            target.write_text(json.dumps(_config()), encoding="utf-8")
            link = root / "sm103.json"
            link.symlink_to(target)
            loaded = sm103.SM103Config.load(link)
            self.assertEqual(loaded.host_lane_clusters, 4)

    def test_regular_to_same_inode_symlink_swap_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "sm103.json"
            anchor = root / "anchor.json"
            path.write_text(json.dumps(_config()), encoding="utf-8")
            os.link(path, anchor)
            real_fstat = os.fstat
            calls = 0
            swapped = False

            def swap_after_read(fd):
                nonlocal calls, swapped
                info = real_fstat(fd)
                calls += 1
                if calls == 2:
                    os.unlink(path)
                    os.symlink(anchor.name, path)
                    swapped = True
                return info

            with mock.patch.object(sm103.os, "fstat", side_effect=swap_after_read):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    sm103.SM103Config.load(path)
            self.assertTrue(swapped)
            self.assertTrue(path.is_symlink())

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlinks")
    def test_swap_between_post_stat_and_final_lstat_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "sm103.json"
            anchor = root / "anchor.json"
            path.write_text(json.dumps(_config()), encoding="utf-8")
            os.link(path, anchor)
            real_fstat = os.fstat
            real_stat = os.stat
            fstat_calls = 0
            armed = False
            swapped = False

            def fstat_then_arm(fd):
                nonlocal fstat_calls, armed
                info = real_fstat(fd)
                fstat_calls += 1
                if fstat_calls == 2:
                    armed = True
                return info

            def stat_then_swap(*args, **kwargs):
                nonlocal swapped
                info = real_stat(*args, **kwargs)
                if armed and not swapped and Path(args[0]) == path:
                    os.unlink(path)
                    os.symlink(anchor.name, path)
                    swapped = True
                return info

            with mock.patch.object(
                sm103.os, "fstat", side_effect=fstat_then_arm
            ), mock.patch.object(sm103.os, "stat", side_effect=stat_then_swap):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    sm103.SM103Config.load(path)
            self.assertTrue(swapped)
            self.assertTrue(path.is_symlink())

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlinks")
    def test_symlink_entry_replacement_between_post_stat_and_lstat_is_rejected(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.json"
            target.write_text(json.dumps(_config()), encoding="utf-8")
            link = root / "sm103.json"
            link.symlink_to(target)
            replacement = root / "replacement.json"
            replacement.symlink_to(target)
            real_fstat = os.fstat
            real_stat = os.stat
            fstat_calls = 0
            armed = False
            swapped = False

            def fstat_then_arm(fd):
                nonlocal fstat_calls, armed
                info = real_fstat(fd)
                fstat_calls += 1
                if fstat_calls == 2:
                    armed = True
                return info

            def replace_entry_before_post_stat(*args, **kwargs):
                nonlocal swapped
                if armed and not swapped and Path(args[0]) == link:
                    os.replace(replacement, link)
                    swapped = True
                return real_stat(*args, **kwargs)

            with mock.patch.object(
                sm103.os, "fstat", side_effect=fstat_then_arm
            ), mock.patch.object(
                sm103.os, "stat", side_effect=replace_entry_before_post_stat
            ):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    sm103.SM103Config.load(link)
            self.assertTrue(swapped)

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlinks")
    def test_symlink_target_replacement_after_post_stat_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.json"
            target.write_text(json.dumps(_config()), encoding="utf-8")
            link = root / "sm103.json"
            link.symlink_to(target)
            new_target = root / "new-target.json"
            new_config = {**_config(), "host_lane_clusters": 5}
            new_target.write_text(json.dumps(new_config), encoding="utf-8")
            real_fstat = os.fstat
            real_stat = os.stat
            fstat_calls = 0
            armed = False
            swapped = False

            def fstat_then_arm(fd):
                nonlocal fstat_calls, armed
                info = real_fstat(fd)
                fstat_calls += 1
                if fstat_calls == 2:
                    armed = True
                return info

            def replace_target_after_post_stat(*args, **kwargs):
                nonlocal swapped
                info = real_stat(*args, **kwargs)
                if armed and not swapped and Path(args[0]) == link:
                    os.replace(new_target, target)
                    swapped = True
                return info

            with mock.patch.object(
                sm103.os, "fstat", side_effect=fstat_then_arm
            ), mock.patch.object(
                sm103.os, "stat", side_effect=replace_target_after_post_stat
            ):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    sm103.SM103Config.load(link)
            self.assertTrue(swapped)

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlinks")
    def test_symlink_target_replacement_before_open_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.json"
            target.write_text(json.dumps(_config()), encoding="utf-8")
            link = root / "sm103.json"
            link.symlink_to(target)
            new_target = root / "new-target.json"
            new_config = {**_config(), "host_lane_clusters": 5}
            new_target.write_text(json.dumps(new_config), encoding="utf-8")
            real_open = os.open
            swapped = False

            def replace_target_before_open(*args, **kwargs):
                nonlocal swapped
                if Path(args[0]) == link and not swapped:
                    os.replace(new_target, target)
                    swapped = True
                return real_open(*args, **kwargs)

            with mock.patch.object(
                sm103.os, "open", side_effect=replace_target_before_open
            ):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    sm103.SM103Config.load(link)
            self.assertTrue(swapped)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFOs")
    def test_fifo_and_oversized_configs_fail_closed_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "sm103.fifo"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "regular file"):
                sm103.SM103Config.load(fifo)
            oversized = root / "oversized.json"
            with oversized.open("wb") as stream:
                stream.truncate(sm103._MAX_SM103_CONFIG_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                sm103.SM103Config.load(oversized)
            with self.assertRaises(FileNotFoundError):
                sm103.SM103Config.load(root / "missing.json")


if __name__ == "__main__":
    unittest.main()

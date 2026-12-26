# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for the bounded config shadow-profile snapshot reader."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_config_module():
    saved = {}
    names = (
        "hyperflare_recipes",
        "hyperflare_recipes.parameters",
        "hyperflare_recipes.recipes",
        "hyperflare_recipes.recipes.deepseek41",
        "hyperflare_recipes.recipes.deepseek41.config",
        "hyperflare_recipes.recipes.deepseek41.prefill_policy",
    )
    for name in names:
        saved[name] = sys.modules.get(name)
    root = types.ModuleType("hyperflare_recipes")
    root.__path__ = [str(REPO_ROOT / "hyperflare_recipes")]
    params = types.ModuleType("hyperflare_recipes.parameters")
    params.mxfp8_packed_bytes = lambda rows, cols: rows * cols
    recipes = types.ModuleType("hyperflare_recipes.recipes")
    recipes.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes")]
    ds41 = types.ModuleType("hyperflare_recipes.recipes.deepseek41")
    ds41.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes/deepseek41")]
    prefill = types.ModuleType("hyperflare_recipes.recipes.deepseek41.prefill_policy")
    prefill.cp_terminal_suffix_gather_rows = lambda *args, **kwargs: 0
    sys.modules["hyperflare_recipes"] = root
    sys.modules["hyperflare_recipes.parameters"] = params
    sys.modules["hyperflare_recipes.recipes"] = recipes
    sys.modules["hyperflare_recipes.recipes.deepseek41"] = ds41
    sys.modules["hyperflare_recipes.recipes.deepseek41.prefill_policy"] = prefill
    try:
        spec = importlib.util.spec_from_file_location(
            "hyperflare_recipes.recipes.deepseek41.config",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/config.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


class ConfigShadowProfileSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _load_config_module()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _read(self, path: Path):
        return self.config.read_ep_shadow_layer_budgets(
            path, num_layers=2, max_shadow_experts=8
        )

    def test_valid_regular_and_stable_symlink_are_preserved(self) -> None:
        path = self.root / "profile.json"
        path.write_text(json.dumps({"shadow_experts": [1, 2]}), encoding="utf-8")
        self.assertEqual(self._read(path), (1, 2))
        link = self.root / "link.json"
        link.symlink_to(path.name)
        self.assertEqual(self._read(link), (1, 2))
        self.assertEqual(self._read(link), self._read(path))
        legacy = self.root / "legacy.json"
        legacy.write_text(json.dumps({"counts": []}), encoding="utf-8")
        self.assertIsNone(self._read(legacy))

    def test_regular_to_symlink_same_inode_swap_is_rejected(self) -> None:
        target = self.root / "target.json"
        target.write_text(json.dumps({"shadow_experts": [1, 1]}), encoding="utf-8")
        path = self.root / "profile.json"
        os.link(target, path)
        real_close = os.close

        def swap_close(fd):
            os.unlink(path)
            os.symlink(target.name, path)
            return real_close(fd)

        with mock.patch.object(os, "close", side_effect=swap_close):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                self._read(path)

    def test_regular_to_symlink_swap_between_post_stat_and_final_lstat_is_rejected(self) -> None:
        target = self.root / "target.json"
        target.write_text(json.dumps({"shadow_experts": [1, 1]}), encoding="utf-8")
        path = self.root / "profile.json"
        os.link(target, path)
        real_stat = os.stat

        def swap_stat(candidate, *args, **kwargs):
            os.unlink(path)
            os.symlink(target.name, path)
            return real_stat(candidate, *args, **kwargs)

        with mock.patch.object(self.config.os, "stat", side_effect=swap_stat):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                self._read(path)
        self.assertTrue(path.is_symlink())

    def test_stable_symlink_target_replacement_before_final_lstat_is_rejected(self) -> None:
        old_target = self.root / "old-profile.json"
        old_target.write_text(json.dumps({"shadow_experts": [1, 2]}), encoding="utf-8")
        link = self.root / "profile.json"
        link.symlink_to(old_target.name)
        real_lstat = os.lstat
        lstat_calls = []

        def replace_target_on_post_lstat(candidate, *args, **kwargs):
            lstat_calls.append(candidate)
            if len(lstat_calls) == 2:
                replacement = self.root / "new-profile.json"
                replacement.write_text(json.dumps({"shadow_experts": [3, 4]}), encoding="utf-8")
                os.replace(replacement, old_target)
            return real_lstat(candidate, *args, **kwargs)

        with mock.patch.object(self.config.os, "lstat", side_effect=replace_target_on_post_lstat):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                self._read(link)
        self.assertTrue(link.is_symlink())
        self.assertEqual(
            json.loads(old_target.read_text(encoding="utf-8")), {"shadow_experts": [3, 4]}
        )

    def test_atomic_replacement_and_removal_after_open_are_rejected(self) -> None:
        real_close = os.close
        for operation in ("replace", "remove"):
            with self.subTest(operation=operation):
                root = self.root / operation
                root.mkdir()
                path = root / "profile.json"
                path.write_text(json.dumps({"shadow_experts": [1, 1]}), encoding="utf-8")
                replacement = root / "replacement.json"
                replacement.write_text(json.dumps({"shadow_experts": [2, 2]}), encoding="utf-8")

                def swap_close(fd, *, _path=path, _replacement=replacement, _operation=operation):
                    if _operation == "replace":
                        os.replace(_replacement, _path)
                    else:
                        os.unlink(_path)
                    return real_close(fd)

                with mock.patch.object(os, "close", side_effect=swap_close):
                    with self.assertRaisesRegex(ValueError, "changed while reading"):
                        self._read(path)

    def test_missing_nonregular_dangling_and_oversized_paths_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be read"):
            self._read(self.root / "missing.json")
        with self.assertRaisesRegex(ValueError, "must be a regular file"):
            self._read(self.root)
        fifo = self.root / "profile.fifo"
        os.mkfifo(fifo)
        with self.assertRaisesRegex(ValueError, "must be a regular file"):
            self._read(fifo)
        dangling = self.root / "dangling.json"
        dangling.symlink_to(self.root / "absent.json")
        with self.assertRaisesRegex(ValueError, "cannot be read"):
            self._read(dangling)
        oversized = self.root / "oversized.json"
        with oversized.open("wb") as stream:
            stream.truncate(self.config.MAX_EP_SHADOW_PROFILE_BYTES + 1)
        with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
            self._read(oversized)

    def test_fd_identity_change_is_rejected_even_with_unchanged_path(self) -> None:
        path = self.root / "profile.json"
        path.write_text(json.dumps({"shadow_experts": [1, 1]}), encoding="utf-8")
        size = path.stat().st_size
        before = SimpleNamespace(
            st_mode=stat.S_IFREG | 0o600,
            st_dev=7,
            st_ino=11,
            st_size=size,
            st_mtime_ns=100,
            st_ctime_ns=200,
        )
        after = SimpleNamespace(
            st_mode=stat.S_IFREG | 0o600,
            st_dev=7,
            st_ino=11,
            st_size=size,
            st_mtime_ns=101,
            st_ctime_ns=201,
        )
        with mock.patch.object(os, "fstat", side_effect=[before, after]):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                self._read(path)

    def test_strict_json_failures_are_preserved(self) -> None:
        cases = (
            ("duplicate.json", '{"shadow_experts": [1, 1], "shadow_experts": [1, 1]}', "duplicate JSON key"),
            ("nan.json", '{"shadow_experts": [1, NaN]}', "non-finite JSON number"),
            ("inf.json", '{"shadow_experts": [1, 1e999]}', "non-finite JSON number"),
            ("deep.json", "[" * 10000 + "0" + "]" * 10000, "nested too deeply"),
        )
        for name, text, match in cases:
            with self.subTest(name=name):
                path = self.root / name
                path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, match):
                    self._read(path)
        invalid = self.root / "invalid_utf8.json"
        invalid.write_bytes(b"\xff")
        with self.assertRaisesRegex(ValueError, "invalid --ep-shadow-profile JSON"):
            self._read(invalid)


if __name__ == "__main__":
    unittest.main()

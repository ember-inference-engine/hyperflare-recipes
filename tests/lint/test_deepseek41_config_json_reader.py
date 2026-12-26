# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regular-file, identity, and strict-JSON tests for checkpoint config readers."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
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


def _load_config_module():
    saved = {}
    keys = (
        "hyperflare_recipes",
        "hyperflare_recipes.parameters",
        "hyperflare_recipes.recipes",
        "hyperflare_recipes.recipes.deepseek41",
        "hyperflare_recipes.recipes.deepseek41.prefill_policy",
        "hyperflare_recipes.recipes.deepseek41.config",
    )
    for key in keys:
        saved[key] = sys.modules.get(key)
    pkg_root = types.ModuleType("hyperflare_recipes")
    pkg_root.__path__ = [str(REPO_ROOT / "hyperflare_recipes")]
    pkg_rec = types.ModuleType("hyperflare_recipes.recipes")
    pkg_rec.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes")]
    pkg_ds41 = types.ModuleType("hyperflare_recipes.recipes.deepseek41")
    pkg_ds41.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes/deepseek41")]
    fake_params = types.ModuleType("hyperflare_recipes.parameters")
    fake_params.mxfp8_packed_bytes = lambda r, c: r * c + 2 * (r * c // 32)
    sys.modules["hyperflare_recipes"] = pkg_root
    sys.modules["hyperflare_recipes.parameters"] = fake_params
    sys.modules["hyperflare_recipes.recipes"] = pkg_rec
    sys.modules["hyperflare_recipes.recipes.deepseek41"] = pkg_ds41
    try:
        _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.prefill_policy",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/prefill_policy.py",
        )
        return _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.config",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/config.py",
        )
    finally:
        for key, prev in saved.items():
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev


class ConfigJsonReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _load_config_module()

    def _write_config(self, root: Path, payload: str | bytes) -> Path:
        path = root / "config.json"
        if isinstance(payload, str):
            path.write_text(payload, encoding="utf-8")
        else:
            path.write_bytes(payload)
        return path

    def test_regular_and_symlink_configs_reach_existing_validation(self) -> None:
        payload = json.dumps({
            "model_type": "wrong", "architectures": ["wrong"],
            "text_config": {}, "quantization_config": {},
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_config(root, payload)
            with self.assertRaisesRegex(ValueError, "requires DeepseekV41ForCausalLM"):
                self.config.ModelConfig.load(root)
            with self.assertRaisesRegex(ValueError, "DFlyDeepseekV41DraftModel"):
                self.config.DFly2Config.load(root, None)
            linked = root / "linked"
            linked.mkdir()
            (linked / "config.json").symlink_to(root / "config.json")
            with self.assertRaisesRegex(ValueError, "requires DeepseekV41ForCausalLM"):
                self.config.ModelConfig.load(linked)

    def test_missing_directory_and_fifo_configs_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                self.config.ModelConfig.load(root)
            directory = root / "directory"
            directory.mkdir()
            (directory / "config.json").mkdir()
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                self.config.ModelConfig.load(directory)
            if hasattr(os, "mkfifo"):
                fifo_root = root / "fifo"
                fifo_root.mkdir()
                os.mkfifo(fifo_root / "config.json")
                with self.assertRaisesRegex(ValueError, "not a regular file"):
                    self.config.ModelConfig.load(fifo_root)

    def test_duplicate_nonfinite_deep_and_invalid_json_are_clean_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_config(root, '{"model_type": "a", "model_type": "b"}')
            with self.assertRaisesRegex(ValueError, "duplicate config JSON field"):
                self.config.ModelConfig.load(root)
            self._write_config(root, '{"model_type": NaN}')
            with self.assertRaisesRegex(ValueError, "non-finite"):
                self.config.ModelConfig.load(root)
            self._write_config(root, '{"model_type": 1e999}')
            with self.assertRaisesRegex(ValueError, "non-finite"):
                self.config.ModelConfig.load(root)
            self._write_config(root, "[" * 1200 + "]" * 1200)
            with self.assertRaisesRegex(ValueError, "nesting too deep|must be a JSON object"):
                self.config.ModelConfig.load(root)
            self._write_config(root, b"\xff\xfe")
            with self.assertRaisesRegex(ValueError, "invalid UTF-8"):
                self.config.ModelConfig.load(root)
            self._write_config(root, "[]")
            with self.assertRaisesRegex(ValueError, "must be a JSON object"):
                self.config.ModelConfig.load(root)

    def test_size_cap_and_mid_read_mutation_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = self._write_config(root, '{"model_type": "x"}')
            os.truncate(config_path, (128 << 20) + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                self.config.ModelConfig.load(root)
            self._write_config(root, '{"model_type": "x"}')
            info = config_path.stat()
            before = SimpleNamespace(
                st_mode=stat.S_IFREG | 0o600, st_dev=info.st_dev, st_ino=info.st_ino,
                st_size=info.st_size, st_mtime_ns=info.st_mtime_ns,
                st_ctime_ns=info.st_ctime_ns,
            )
            changed_inode = SimpleNamespace(
                st_mode=before.st_mode, st_dev=before.st_dev, st_ino=before.st_ino + 1,
                st_size=before.st_size, st_mtime_ns=before.st_mtime_ns,
                st_ctime_ns=before.st_ctime_ns,
            )
            with mock.patch.object(self.config.os, "fstat", side_effect=[before, changed_inode]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.config.ModelConfig.load(root)
            changed_size = SimpleNamespace(
                st_mode=before.st_mode, st_dev=before.st_dev, st_ino=before.st_ino,
                st_size=before.st_size + 1, st_mtime_ns=before.st_mtime_ns,
                st_ctime_ns=before.st_ctime_ns,
            )
            with mock.patch.object(self.config.os, "fstat", side_effect=[before, changed_size]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.config.ModelConfig.load(root)
            changed_ctime = SimpleNamespace(
                st_mode=before.st_mode, st_dev=before.st_dev, st_ino=before.st_ino,
                st_size=before.st_size, st_mtime_ns=before.st_mtime_ns,
                st_ctime_ns=before.st_ctime_ns + 1,
            )
            with mock.patch.object(self.config.os, "fstat", side_effect=[before, changed_ctime]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.config.ModelConfig.load(root)

    def test_post_read_path_replacement_deletion_and_nonregular_rejected(self) -> None:
        real_fstat = os.fstat
        for mutation in ("replace", "delete", "directory"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config_path = self._write_config(root, '{"model_type": "x"}')
                calls = {"count": 0}

                def mutate_path(fd):
                    if calls["count"] == 0:
                        calls["count"] += 1
                        if mutation == "replace":
                            replacement = root / "replacement.json"
                            replacement.write_text('{"model_type": "y"}', encoding="utf-8")
                            os.replace(replacement, config_path)
                        elif mutation == "delete":
                            config_path.unlink()
                        else:
                            config_path.unlink()
                            config_path.mkdir()
                    return real_fstat(fd)

                with mock.patch.object(self.config.os, "fstat", side_effect=mutate_path):
                    with self.assertRaisesRegex(ValueError, "changed while reading"):
                        self.config.ModelConfig.load(root)

    def test_post_read_symlink_retarget_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_a = self._write_config(root, '{"model_type": "x"}')
            target_b = root / "replacement.json"
            target_b.write_text('{"model_type": "y"}', encoding="utf-8")
            linked = root / "linked"
            linked.mkdir()
            link = linked / "config.json"
            link.symlink_to(target_a)
            real_fstat = os.fstat
            calls = {"count": 0}

            def retarget_symlink(fd):
                if calls["count"] == 0:
                    calls["count"] += 1
                    link.unlink()
                    link.symlink_to(target_b)
                return real_fstat(fd)

            with mock.patch.object(self.config.os, "fstat", side_effect=retarget_symlink):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.config.ModelConfig.load(linked)

    def test_post_read_regular_to_symlink_swap_between_stat_and_lstat_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = self._write_config(root, '{"model_type": "x"}')
            backup = root / "backup.json"
            real_stat = os.stat
            calls = {"count": 0}

            def stat_then_symlink(target, *args, **kwargs):
                info = real_stat(target, *args, **kwargs)
                if Path(target) == config_path:
                    calls["count"] += 1
                    if calls["count"] == 1:
                        os.rename(config_path, backup)
                        config_path.symlink_to(backup)
                return info

            with mock.patch.object(self.config.os, "stat", side_effect=stat_then_symlink):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.config.ModelConfig.load(root)
            self.assertTrue(config_path.is_symlink())

    def test_post_read_symlink_target_replacement_between_stat_and_lstat_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target_config.json"
            target.write_text('{"model_type": "x"}', encoding="utf-8")
            linked = root / "linked"
            linked.mkdir()
            link = linked / "config.json"
            link.symlink_to(target)
            replacement = root / "replacement.json"
            replacement.write_text('{"model_type": "y"}', encoding="utf-8")
            real_stat = os.stat
            calls = {"count": 0}

            def stat_then_replace_target(source, *args, **kwargs):
                info = real_stat(source, *args, **kwargs)
                if Path(source) == link:
                    calls["count"] += 1
                    if calls["count"] == 2:
                        os.replace(replacement, target)
                return info

            with mock.patch.object(self.config.os, "stat", side_effect=stat_then_replace_target):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.config.ModelConfig.load(linked)
            self.assertTrue(link.is_symlink())
            self.assertEqual(target.read_text(encoding="utf-8"), '{"model_type": "y"}')


if __name__ == "__main__":
    unittest.main()

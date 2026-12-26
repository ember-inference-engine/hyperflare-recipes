# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contract tests for DeepSeek V4 checkpoint config snapshots."""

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
MODULE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek4/config.py"
_SPEC = importlib.util.spec_from_file_location("_b8_142_deepseek4_config", MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
config_module = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = config_module
_SPEC.loader.exec_module(config_module)


class DeepSeek4ConfigReaderTests(unittest.TestCase):
    def _load_text(self, snapshot: Path):
        with mock.patch.object(
            config_module.ModelConfig, "from_dict",
            side_effect=lambda text: text,
        ) as from_dict:
            result = config_module.ModelConfig.load(snapshot)
        from_dict.assert_called_once()
        return result

    def test_load_reads_regular_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp)
            raw = {"model_type": "deepseek_v4", "hidden_size": 4096}
            (snapshot / "config.json").write_text(json.dumps(raw), encoding="utf-8")
            self.assertEqual(self._load_text(snapshot), raw)

    def test_missing_config_preserves_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                config_module.ModelConfig.load(Path(tmp))

    def test_rejects_symlink_directory_and_fifo_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "real.json"
            target.write_text("{}", encoding="utf-8")
            link = root / "config.json"
            link.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "regular non-symlink"):
                config_module.ModelConfig.load(root)
            link.unlink()
            link.mkdir()
            with self.assertRaisesRegex(ValueError, "regular non-symlink"):
                config_module.ModelConfig.load(root)
            link.rmdir()
            os.mkfifo(link)
            with self.assertRaisesRegex(ValueError, "regular non-symlink"):
                config_module.ModelConfig.load(root)

    def test_rejects_oversized_config_without_reading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            with config.open("wb") as stream:
                stream.truncate(config_module.MAX_CONFIG_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                config_module.ModelConfig.load(root)

    def test_rejects_path_replaced_after_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            replacement = root / "replacement.json"
            config.write_text('{"version": 1}', encoding="utf-8")
            replacement.write_text('{"version": 2}', encoding="utf-8")
            real_lstat = os.lstat
            calls = 0

            def replace_on_post_check(path):
                nonlocal calls
                calls += 1
                if calls == 2:
                    os.replace(replacement, path)
                return real_lstat(path)

            with mock.patch.object(config_module.os, "lstat", side_effect=replace_on_post_check):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    config_module.ModelConfig.load(root)
            self.assertEqual(calls, 2)

    def test_rejects_post_read_symlink_to_same_inode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            hidden = root / "hidden.json"
            config.write_text('{"version": 1}', encoding="utf-8")
            real_lstat = os.lstat
            calls = 0

            def symlink_on_post_check(path):
                nonlocal calls
                calls += 1
                if calls == 2:
                    config.rename(hidden)
                    config.symlink_to(hidden)
                return real_lstat(path)

            with mock.patch.object(config_module.os, "lstat", side_effect=symlink_on_post_check):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    config_module.ModelConfig.load(root)
            self.assertTrue(config.is_symlink())

    def test_rejects_strict_json_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            for payload in (
                '{"hidden_size": 1, "hidden_size": 2}',
                '{"value": NaN}',
                '{"value": 1e999}',
                '{"value": -Infinity}',
                'not json',
            ):
                config.write_text(payload, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "invalid DeepSeek V4 config JSON"):
                    config_module.ModelConfig.load(root)
            config.write_text('[{"hidden_size": 4096}]', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must be an object"):
                config_module.ModelConfig.load(root)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for the DFlash2 draft config snapshot reader."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes/components/dflash2_geometry.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("_b8_132_dflash2_geometry_test", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


geometry = _load_module()
LOAD_KWARGS = dict(target_hidden=64, target_vocabulary=100, target_layers=2, expected={})


def _valid_config() -> dict:
    return {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "is_causal": False,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "sliding_window": 8,
        "max_position_embeddings": 32,
        "layer_types": ["sliding_attention"],
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "rms_norm_eps": 1e-6,
        "vocab_size": 100,
        "num_target_layers": 2,
        "dflash_config": {
            "block_size": 4,
            "conv_kernel_size": 2,
            "conv_group_size": 4,
            "selector_rank": 4,
            "selector_top_k": 1,
            "target_layer_ids": [0],
            "mask_token_id": 0,
        },
    }


def _snapshot(root: Path, payload: dict | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(payload or _valid_config()), encoding="utf-8")
    return root


class DFlash2ConfigReaderTest(unittest.TestCase):
    def test_valid_config_is_preserved_and_symlink_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _snapshot(Path(tmp) / "draft")
            config = geometry.DFlash2Config.load(root, **LOAD_KWARGS)
            self.assertEqual(config.text, _valid_config())
            self.assertEqual(config.conv_channels, 64)
            target = root / "config-real.json"
            (root / "config.json").rename(target)
            (root / "config.json").symlink_to(target)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                geometry.DFlash2Config.load(root, **LOAD_KWARGS)

    def test_missing_fifo_symlink_fifo_directory_and_dangling_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                geometry.DFlash2Config.load(root / "missing", **LOAD_KWARGS)
            fifo_snapshot = root / "fifo"
            fifo_snapshot.mkdir()
            os.mkfifo(fifo_snapshot / "config.json")
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                geometry.DFlash2Config.load(fifo_snapshot, **LOAD_KWARGS)
            link_snapshot = root / "fifo-link"
            link_snapshot.mkdir()
            (link_snapshot / "config.json").symlink_to(fifo_snapshot / "config.json")
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                geometry.DFlash2Config.load(link_snapshot, **LOAD_KWARGS)
            directory_snapshot = root / "directory"
            (directory_snapshot / "config.json").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                geometry.DFlash2Config.load(directory_snapshot, **LOAD_KWARGS)
            dangling_snapshot = root / "dangling"
            dangling_snapshot.mkdir()
            (dangling_snapshot / "config.json").symlink_to(root / "missing-config")
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                geometry.DFlash2Config.load(dangling_snapshot, **LOAD_KWARGS)
            oversized_snapshot = root / "oversized"
            oversized_snapshot.mkdir()
            with (oversized_snapshot / "config.json").open("wb") as stream:
                stream.truncate(geometry.MAX_DFLASH2_CONFIG_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "is too large"):
                geometry.DFlash2Config.load(oversized_snapshot, **LOAD_KWARGS)

    def test_atomic_replacement_after_open_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _snapshot(Path(tmp) / "draft")
            path = root / "config.json"
            replacement = root / "config-new.json"
            replacement.write_text(json.dumps(_valid_config()), encoding="utf-8")
            real_fstat = os.fstat
            calls = 0

            def replacing_fstat(fd):
                nonlocal calls
                result = real_fstat(fd)
                calls += 1
                if calls == 2:
                    os.replace(replacement, path)
                return result

            with mock.patch.object(geometry.os, "fstat", side_effect=replacing_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    geometry.DFlash2Config.load(root, **LOAD_KWARGS)

    def test_path_removal_after_read_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _snapshot(Path(tmp) / "draft")
            path = root / "config.json"
            real_fstat = os.fstat
            calls = 0

            def removing_fstat(fd):
                nonlocal calls
                result = real_fstat(fd)
                calls += 1
                if calls == 2:
                    path.unlink()
                return result

            with mock.patch.object(geometry.os, "fstat", side_effect=removing_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    geometry.DFlash2Config.load(root, **LOAD_KWARGS)

    def test_ctime_only_change_after_fstat_is_rejected_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _snapshot(Path(tmp) / "draft")
            real_fstat = os.fstat
            calls = 0

            def ctime_only_fstat(fd):
                nonlocal calls
                info = real_fstat(fd)
                calls += 1
                if calls == 2:
                    return SimpleNamespace(
                        st_mode=info.st_mode,
                        st_dev=info.st_dev,
                        st_ino=info.st_ino,
                        st_size=info.st_size,
                        st_mtime_ns=info.st_mtime_ns,
                        st_ctime_ns=info.st_ctime_ns + 1,
                    )
                return info

            with mock.patch.object(geometry.os, "fstat", side_effect=ctime_only_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    geometry.DFlash2Config.load(root, **LOAD_KWARGS)

    def test_regular_to_symlink_same_inode_swap_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _snapshot(Path(tmp) / "draft")
            path = root / "config.json"
            real_close = os.close

            def swapping_close(fd):
                target = root / "config-target.json"
                os.rename(path, target)
                path.symlink_to(target)
                return real_close(fd)

            with mock.patch.object(geometry.os, "close", side_effect=swapping_close):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    geometry.DFlash2Config.load(root, **LOAD_KWARGS)

    def test_regular_to_symlink_entry_swap_after_stat_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _snapshot(Path(tmp) / "draft")
            path = root / "config.json"
            hardlink = root / "config-hardlink.json"
            os.link(path, hardlink)
            symlink = root / "config-symlink.json"
            symlink.symlink_to(hardlink)
            real_stat = os.stat

            def swapping_stat(target, *args, **kwargs):
                result = real_stat(target, *args, **kwargs)
                if Path(target) == path:
                    os.replace(symlink, path)
                return result

            with mock.patch.object(geometry.os, "stat", side_effect=swapping_stat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    geometry.DFlash2Config.load(root, **LOAD_KWARGS)
            self.assertTrue(path.is_symlink())

    def test_target_swap_between_post_stat_and_final_lstat_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _snapshot(Path(tmp) / "draft")
            path = root / "config.json"
            replacement = root / "config-replacement.json"
            replacement.write_text(json.dumps(_valid_config()), encoding="utf-8")
            real_stat = os.stat
            swapped = False

            def swapping_stat(target_path, *args, **kwargs):
                nonlocal swapped
                result = real_stat(target_path, *args, **kwargs)
                if (
                    not swapped
                    and isinstance(target_path, (str, bytes, os.PathLike))
                    and Path(target_path) == path
                ):
                    os.replace(replacement, path)
                    swapped = True
                return result

            with mock.patch.object(geometry.os, "stat", side_effect=swapping_stat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    geometry.DFlash2Config.load(root, **LOAD_KWARGS)
            self.assertTrue(swapped)

    def test_strict_json_and_existing_validation_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "duplicate"
            root.mkdir()
            (root / "config.json").write_text(
                '{"model_type":"qwen3","model_type":"qwen3"}', encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                geometry.DFlash2Config.load(root, **LOAD_KWARGS)
            nonfinite = Path(tmp) / "nonfinite"
            nonfinite.mkdir()
            (nonfinite / "config.json").write_text('{"x": NaN}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-finite JSON constant"):
                geometry.DFlash2Config.load(nonfinite, **LOAD_KWARGS)
            invalid_utf8 = Path(tmp) / "utf8"
            invalid_utf8.mkdir()
            (invalid_utf8 / "config.json").write_bytes(b"\xff\xfe")
            with self.assertRaisesRegex(ValueError, "not valid UTF-8"):
                geometry.DFlash2Config.load(invalid_utf8, **LOAD_KWARGS)
            bad_schema = Path(tmp) / "schema"
            bad_schema.mkdir()
            (bad_schema / "config.json").write_text(
                json.dumps({"model_type": "qwen3"}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "unsupported DFlash2 decoder arithmetic"):
                geometry.DFlash2Config.load(bad_schema, **LOAD_KWARGS)


if __name__ == "__main__":
    unittest.main()

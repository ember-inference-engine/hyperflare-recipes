# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only tests for the checkpoint config.json context-limit reader."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import signal
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "model.py"


def _load_model_module():
    spec = importlib.util.spec_from_file_location(
        "_hyperflare_components_model_test", MODEL_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"torch": types.ModuleType("torch")}):
        spec.loader.exec_module(module)
    return module


model = _load_model_module()


class ModelConfigSnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.metadata = Path(self._tmp.name) / "checkpoint"
        self.metadata.mkdir()
        self.config = self.metadata / "config.json"

    def _write(self, content: str | bytes) -> None:
        if isinstance(content, bytes):
            self.config.write_bytes(content)
        else:
            self.config.write_text(content, encoding="utf-8")

    def test_regular_flat_and_nested_limits_are_preserved(self) -> None:
        self._write('{"max_position_embeddings": 4096}')
        self.assertEqual(
            model.validate_max_position_embeddings(
                self.metadata, 4096, recipe="DeepSeek V4.1"
            ),
            4096,
        )
        with self.assertRaisesRegex(
            ValueError, "DeepSeek V4\\.1 context 4097 exceeds checkpoint max_position_embeddings 4096"
        ):
            model.validate_max_position_embeddings(
                self.metadata, 4097, recipe="DeepSeek V4.1"
            )

        self._write(
            '{"max_position_embeddings": 65536, '
            '"text_config": {"max_position_embeddings": 131072}}'
        )
        self.assertEqual(
            model.validate_max_position_embeddings(
                self.metadata, 131072, recipe="Kimi"
            ),
            131072,
        )

        self._write('{"text_config": {}}')
        self.assertIsNone(
            model.validate_max_position_embeddings(self.metadata, 1024, recipe="MiMo")
        )

    def test_invalid_declared_limit_is_rejected(self) -> None:
        for raw in ('{"max_position_embeddings": 0}',
                    '{"max_position_embeddings": -1}',
                    '{"max_position_embeddings": true}',
                    '{"max_position_embeddings": "4096"}'):
            with self.subTest(raw=raw):
                self._write(raw)
                with self.assertRaisesRegex(
                    ValueError, "invalid checkpoint max_position_embeddings"
                ):
                    model.validate_max_position_embeddings(
                        self.metadata, 1024, recipe="GLM"
                    )

    def test_stable_symlink_to_regular_config_is_rejected_before_open(self) -> None:
        target = self.metadata / "config-target.json"
        target.write_text('{"max_position_embeddings": 8192}', encoding="utf-8")
        os.symlink(target, self.config)
        with mock.patch.object(
            model.os, "open", side_effect=AssertionError("symlink must not be opened")
        ):
            with self.assertRaisesRegex(ValueError, "must be a regular non-symlink file"):
                model.validate_max_position_embeddings(
                    self.metadata, 8192, recipe="DeepSeek V4.1"
                )

    def test_regular_to_symlink_swap_after_precheck_is_rejected_by_o_nofollow(self) -> None:
        self._write('{"max_position_embeddings": 4096}')
        moved = self.metadata / "moved.json"
        real_lstat = os.lstat
        lstat_calls = [0]

        def swap_after_lstat(path, *args, **kwargs):
            info = real_lstat(path, *args, **kwargs)
            if Path(path) == self.config:
                lstat_calls[0] += 1
                if lstat_calls[0] == 1:
                    os.rename(self.config, moved)
                    os.symlink(moved.name, self.config)
            return info

        with mock.patch.object(model.os, "lstat", side_effect=swap_after_lstat):
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                model.validate_max_position_embeddings(
                    self.metadata, 4096, recipe="DeepSeek V4.1"
                )
        self.assertTrue(self.config.is_symlink())

    def test_missing_dangling_directory_and_fifo_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be inspected"):
            model.validate_max_position_embeddings(
                self.metadata, 1024, recipe="DeepSeek V4.1"
            )

        os.symlink(self.metadata / "absent.json", self.config)
        with self.assertRaisesRegex(ValueError, "must be a regular non-symlink file"):
            model.validate_max_position_embeddings(
                self.metadata, 1024, recipe="DeepSeek V4.1"
            )
        self.config.unlink()

        self.config.mkdir()
        with self.assertRaisesRegex(ValueError, "must be a regular non-symlink file"):
            model.validate_max_position_embeddings(
                self.metadata, 1024, recipe="DeepSeek V4.1"
            )
        self.config.rmdir()

        os.mkfifo(self.config)
        old_handler = signal.signal(
            signal.SIGALRM,
            lambda *_: (_ for _ in ()).throw(TimeoutError("blocked on FIFO")),
        )
        signal.setitimer(signal.ITIMER_REAL, 5)
        try:
            with self.assertRaisesRegex(ValueError, "must be a regular non-symlink file"):
                model.validate_max_position_embeddings(
                    self.metadata, 1024, recipe="DeepSeek V4.1"
                )
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)

    def test_oversized_config_is_rejected_before_reading(self) -> None:
        with self.config.open("wb") as stream:
            stream.truncate(model.MAX_CHECKPOINT_CONFIG_BYTES + 1)
        with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
            model.validate_max_position_embeddings(
                self.metadata, 1024, recipe="DeepSeek V4.1"
            )

    def test_strict_json_rejects_duplicates_nonfinite_deep_and_non_object(self) -> None:
        cases = (
            ('{"max_position_embeddings":4096,"max_position_embeddings":8192}',
             "duplicate JSON key"),
            ('{"max_position_embeddings": NaN}', "non-finite JSON number"),
            ('{"max_position_embeddings": Infinity}', "non-finite JSON number"),
            ('{"max_position_embeddings": 1e400}', "non-finite JSON number"),
            ('[1, 2]', "must be a JSON object"),
            (b"\xff", "not valid UTF-8"),
            ('{"nested": ' + "[" * 10000 + "]" * 10000 + "}", "nested too deeply"),
        )
        for raw, expected in cases:
            with self.subTest(expected=expected):
                self._write(raw)
                with self.assertRaisesRegex(ValueError, expected):
                    model.validate_max_position_embeddings(
                        self.metadata, 1024, recipe="DeepSeek V4.1"
                    )

    def test_identity_mutation_and_path_replacement_are_rejected(self) -> None:
        self._write('{"max_position_embeddings": 4096}')
        real_fstat = os.fstat

        def mutated_fstat(fd):
            info = real_fstat(fd)
            if calls[0] == 2:
                return types.SimpleNamespace(
                    st_mode=info.st_mode,
                    st_dev=info.st_dev,
                    st_ino=info.st_ino,
                    st_size=info.st_size,
                    st_mtime_ns=info.st_mtime_ns + 1,
                    st_ctime_ns=info.st_ctime_ns,
                )
            return info

        calls = [0]

        def count_mutated(fd):
            calls[0] += 1
            return mutated_fstat(fd)

        with mock.patch.object(model.os, "fstat", side_effect=count_mutated):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                model.validate_max_position_embeddings(
                    self.metadata, 4096, recipe="DeepSeek V4.1"
                )

        replacement = self.metadata / "replacement.json"
        replacement.write_text('{"max_position_embeddings": 8192}', encoding="utf-8")
        calls = [0]

        def replace_fstat(fd):
            calls[0] += 1
            if calls[0] == 2:
                os.replace(replacement, self.config)
            return real_fstat(fd)

        with mock.patch.object(model.os, "fstat", side_effect=replace_fstat):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                model.validate_max_position_embeddings(
                    self.metadata, 8192, recipe="DeepSeek V4.1"
                )

    def test_same_inode_symlink_swap_and_removal_after_read_are_rejected(self) -> None:
        self._write('{"max_position_embeddings": 4096}')
        real_fstat = os.fstat
        carrier = self.metadata / "carrier.json"
        link = self.metadata / "swap-link.json"
        os.link(self.config, carrier)
        os.symlink(carrier, link)
        calls = [0]

        def swap_fstat(fd):
            calls[0] += 1
            if calls[0] == 2:
                os.replace(link, self.config)
            return real_fstat(fd)

        with mock.patch.object(model.os, "fstat", side_effect=swap_fstat):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                model.validate_max_position_embeddings(
                    self.metadata, 4096, recipe="DeepSeek V4.1"
                )

        self.config.unlink()
        carrier.unlink()
        self._write('{"max_position_embeddings": 4096}')

        carrier = self.metadata / "carrier2.json"
        link = self.metadata / "swap-link2.json"
        os.link(self.config, carrier)
        os.symlink(carrier, link)
        real_stat = os.stat
        stat_calls = [0]

        def swap_stat_after_return(path, *args, **kwargs):
            info = real_stat(path, *args, **kwargs)
            if Path(path) == self.config:
                stat_calls[0] += 1
                if stat_calls[0] == 1:
                    os.replace(link, self.config)
            return info

        with mock.patch.object(model.os, "stat", side_effect=swap_stat_after_return):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                model.validate_max_position_embeddings(
                    self.metadata, 4096, recipe="DeepSeek V4.1"
                )

        self.config.unlink()
        carrier.unlink()
        self._write('{"max_position_embeddings": 4096}')
        calls = [0]

        def remove_fstat(fd):
            calls[0] += 1
            if calls[0] == 2:
                self.config.unlink()
            return real_fstat(fd)

        with mock.patch.object(model.os, "fstat", side_effect=remove_fstat):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                model.validate_max_position_embeddings(
                    self.metadata, 4096, recipe="DeepSeek V4.1"
                )

    def test_regular_to_symlink_swap_between_post_stat_and_final_lstat_is_rejected(self) -> None:
        self._write('{"max_position_embeddings": 4096}')
        moved = self.metadata / "moved.json"
        real_stat = os.stat
        stat_calls = [0]

        def swap_after_post_stat(path, *args, **kwargs):
            info = real_stat(path, *args, **kwargs)
            if Path(path) == self.config:
                stat_calls[0] += 1
                if stat_calls[0] == 1:
                    os.rename(self.config, moved)
                    os.symlink(moved.name, self.config)
            return info

        with mock.patch.object(model.os, "stat", side_effect=swap_after_post_stat):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                model.validate_max_position_embeddings(
                    self.metadata, 4096, recipe="DeepSeek V4.1"
                )
        self.assertTrue(self.config.is_symlink())
        self.assertEqual(os.stat(self.config).st_ino, os.stat(moved).st_ino)


if __name__ == "__main__":
    unittest.main()

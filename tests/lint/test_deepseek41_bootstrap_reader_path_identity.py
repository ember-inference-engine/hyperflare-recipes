# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for bootstrap config/profile snapshot readers."""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import stat
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"


def _load_helpers():
    tree = ast.parse(BOOTSTRAP_PATH.read_text(encoding="utf-8"))
    wanted = {
        "_unique_bootstrap_fields",
        "_reject_bootstrap_constant",
        "_finite_bootstrap_float",
        "_check_bootstrap_json_depth",
        "_bootstrap_identity",
        "_read_bootstrap_snapshot",
        "_load_bootstrap_json",
    }
    assignments = []
    functions = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id.startswith("MAX_BOOTSTRAP_JSON_")
            for target in node.targets
        ):
            assignments.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted:
            functions.append(node)
    assert len(functions) == len(wanted), [node.name for node in functions]
    namespace = {"os": os, "json": json, "stat": stat, "math": math}
    module = ast.Module(body=[*assignments, *functions], type_ignores=[])
    exec(compile(module, str(BOOTSTRAP_PATH), "exec"), namespace)
    return namespace


HELPERS = _load_helpers()


class BootstrapReaderTests(unittest.TestCase):
    def test_stable_config_and_profile_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            expected = {"hidden_size": 1024, "layers": [1, 2]}
            config.write_text(json.dumps(expected), encoding="utf-8")
            self.assertEqual(
                HELPERS["_load_bootstrap_json"](config, label="checkpoint config"),
                expected,
            )
            profile = root / "profile.json"
            profile.write_bytes(b'{"expert_ids": []}')
            self.assertEqual(
                HELPERS["_read_bootstrap_snapshot"](profile, label="ep shadow profile"),
                b'{"expert_ids": []}',
            )
            link = root / "config-link.json"
            os.symlink(config, link)
            self.assertEqual(
                HELPERS["_load_bootstrap_json"](link, label="checkpoint config"),
                expected,
            )

    def test_rejects_fifo_directory_oversized_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "fifo.json"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                HELPERS["_read_bootstrap_snapshot"](fifo, label="checkpoint config")
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                HELPERS["_read_bootstrap_snapshot"](root, label="checkpoint config")
            large = root / "large.json"
            with large.open("wb") as stream:
                stream.truncate((128 << 20) + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                HELPERS["_read_bootstrap_snapshot"](large, label="checkpoint config")
            with self.assertRaises(FileNotFoundError):
                HELPERS["_read_bootstrap_snapshot"](
                    root / "missing.json", label="checkpoint config",
                )

    def test_rejects_path_replacement_after_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "config.json"
            replacement = root / "replacement.json"
            target.write_text('{"v": 1}', encoding="utf-8")
            replacement.write_text('{"v": 2}', encoding="utf-8")
            real_fstat = os.fstat
            real_replace = os.replace
            calls = {"count": 0}

            def replacing_fstat(fd: int):
                result = real_fstat(fd)
                calls["count"] += 1
                if calls["count"] == 2:
                    real_replace(replacement, target)
                return result

            with mock.patch.object(os, "fstat", side_effect=replacing_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    HELPERS["_load_bootstrap_json"](target, label="checkpoint config")
            self.assertEqual(calls["count"], 2)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"v": 2})

    def test_rejects_regular_path_replaced_by_symlink_to_same_inode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "profile.json"
            alias = root / "alias.json"
            link = root / "link.json"
            target.write_bytes(b"profile")
            os.link(target, alias)
            os.symlink(alias, link)
            real_fstat = os.fstat
            real_replace = os.replace
            calls = {"count": 0}

            def symlink_replacing_fstat(fd: int):
                result = real_fstat(fd)
                calls["count"] += 1
                if calls["count"] == 2:
                    real_replace(link, target)
                return result

            with mock.patch.object(os, "fstat", side_effect=symlink_replacing_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    HELPERS["_read_bootstrap_snapshot"](target, label="ep shadow profile")
            self.assertTrue(target.is_symlink())
            self.assertEqual(calls["count"], 2)

    def test_rejects_fd_identity_change_during_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "config.json"
            target.write_text("{}", encoding="utf-8")
            real_fstat = os.fstat
            calls = {"count": 0}

            def mtime_changing_fstat(fd: int):
                result = real_fstat(fd)
                calls["count"] += 1
                if calls["count"] == 2:
                    return SimpleNamespace(
                        st_mode=result.st_mode,
                        st_dev=result.st_dev,
                        st_ino=result.st_ino,
                        st_size=result.st_size,
                        st_mtime_ns=result.st_mtime_ns + 1,
                        st_ctime_ns=result.st_ctime_ns,
                    )
                return result

            with mock.patch.object(os, "fstat", side_effect=mtime_changing_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    HELPERS["_read_bootstrap_snapshot"](target, label="checkpoint config")

    def test_strict_json_rejections(self) -> None:
        cases = (
            (b'{"a": 1, "a": 2}', "duplicate JSON field"),
            (b'{"a": NaN}', "non-finite JSON number"),
            (b"\xff", "invalid checkpoint config JSON"),
            (("[" * 129 + "]" * 129).encode(), "nested too deeply"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "config.json"
            for raw, message in cases:
                with self.subTest(message=message):
                    target.write_bytes(raw)
                    with self.assertRaisesRegex(ValueError, message):
                        HELPERS["_load_bootstrap_json"](target, label="checkpoint config")

    def test_static_wiring_routes_all_bootstrap_reads_through_snapshot_helpers(self) -> None:
        tree = ast.parse(BOOTSTRAP_PATH.read_text(encoding="utf-8"))
        direct_reads = [
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"read_text", "read_bytes"}
        ]
        self.assertEqual(direct_reads, [])
        helper_calls = [
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"_load_bootstrap_json", "_read_bootstrap_snapshot"}
        ]
        self.assertGreaterEqual(helper_calls.count("_load_bootstrap_json"), 3)
        self.assertGreaterEqual(helper_calls.count("_read_bootstrap_snapshot"), 1)


if __name__ == "__main__":
    unittest.main()

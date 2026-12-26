# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for the elastic shadow-budget profile path-identity reader."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_elastic_shadow_budget.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "_deepseek41_elastic_profile_path_identity_test", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ElasticProfilePathIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _load_module()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_valid_regular_schema_and_stable_symlink_are_preserved(self) -> None:
        counts = [[1.5, 2], [3, 4.5]]
        path = self.root / "counts.json"
        path.write_text(json.dumps({"counts": counts}), encoding="utf-8")
        self.assertEqual(self.module.load_counts_profile(path), [[1.5, 2.0], [3.0, 4.5]])
        link = self.root / "counts-link.json"
        link.symlink_to(path.name)
        self.assertEqual(self.module.load_counts_profile(link), [[1.5, 2.0], [3.0, 4.5]])
        bare = self.root / "bare.json"
        bare.write_text(json.dumps(counts), encoding="utf-8")
        self.assertEqual(self.module.load_counts_profile(bare), [[1.5, 2.0], [3.0, 4.5]])
        layers = self.root / "layers.json"
        layers.write_text(json.dumps({"layers": {"0": [1, 2], "1": [3, 4]}}), encoding="utf-8")
        self.assertEqual(self.module.load_counts_profile(layers), [[1.0, 2.0], [3.0, 4.0]])

    def test_regular_to_symlink_same_inode_swap_is_rejected(self) -> None:
        target = self.root / "target.json"
        target.write_text(json.dumps([[1, 2]]), encoding="utf-8")
        path = self.root / "counts.json"
        os.link(target, path)
        real_close = os.close

        def swap_close(fd):
            os.unlink(path)
            os.symlink(target.name, path)
            return real_close(fd)

        with mock.patch.object(os, "close", side_effect=swap_close):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                self.module.load_counts_profile(path)

    def test_atomic_replacement_and_removal_after_open_are_rejected(self) -> None:
        real_close = os.close
        for operation in ("replace", "remove"):
            with self.subTest(operation=operation):
                root = self.root / operation
                root.mkdir()
                path = root / "counts.json"
                path.write_text(json.dumps([[1, 2]]), encoding="utf-8")
                replacement = root / "replacement.json"
                replacement.write_text(json.dumps([[3, 4]]), encoding="utf-8")

                def swap_close(fd, *, _path=path, _replacement=replacement, _operation=operation):
                    if _operation == "replace":
                        os.replace(_replacement, _path)
                    else:
                        os.unlink(_path)
                    return real_close(fd)

                with mock.patch.object(os, "close", side_effect=swap_close):
                    with self.assertRaisesRegex(ValueError, "changed while reading"):
                        self.module.load_counts_profile(path)

    def test_missing_nonregular_dangling_and_oversized_paths_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot read counts profile"):
            self.module.load_counts_profile(self.root / "missing.json")
        with self.assertRaisesRegex(ValueError, "expected a regular file"):
            self.module.load_counts_profile(self.root)
        fifo = self.root / "counts.fifo"
        os.mkfifo(fifo)
        with self.assertRaisesRegex(ValueError, "expected a regular file"):
            self.module.load_counts_profile(fifo)
        dangling = self.root / "dangling.json"
        dangling.symlink_to(self.root / "absent.json")
        with self.assertRaisesRegex(ValueError, "cannot read counts profile"):
            self.module.load_counts_profile(dangling)
        oversized = self.root / "oversized.json"
        oversized.write_bytes(b"12345")
        with mock.patch.object(self.module, "MAX_PROFILE_BYTES", 4):
            with self.assertRaisesRegex(ValueError, "exceeds 4 bytes"):
                self.module.load_counts_profile(oversized)

    def test_fd_identity_change_is_rejected_with_exactly_two_fstat_calls(self) -> None:
        path = self.root / "counts.json"
        path.write_bytes(b"[[1]]\n")
        real_fstat = os.fstat
        calls = []

        def changing_fstat(fd):
            calls.append(fd)
            current = real_fstat(fd)
            if len(calls) == 1:
                return current
            return types.SimpleNamespace(
                st_mode=current.st_mode,
                st_dev=current.st_dev,
                st_ino=current.st_ino,
                st_size=current.st_size,
                st_mtime_ns=current.st_mtime_ns + 1,
                st_ctime_ns=current.st_ctime_ns,
            )

        with mock.patch.object(self.module.os, "fstat", side_effect=changing_fstat):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                self.module.load_counts_profile(path)
        self.assertEqual(len(calls), 2)

    def test_strict_json_failures_and_cli_fifo_handling(self) -> None:
        cases = (
            ("duplicate.json", b'{"counts": [[1]], "counts": [[2]]}'),
            ("nonfinite.json", b'{"counts": [[1e999]]}'),
            ("nan.json", b'{"counts": [[NaN]]}'),
            ("bad-utf8.json", b"\xff"),
            ("deep.json", b'{"a":' * 20000 + b"0" + b"}" * 20000),
        )
        for name, data in cases:
            with self.subTest(name=name):
                path = self.root / name
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "cannot read counts profile"):
                    self.module.load_counts_profile(path)
        fifo = self.root / "counts.pipe"
        os.mkfifo(fifo)
        result = subprocess.run(
            [
                sys.executable,
                "-S",
                str(SCRIPT_PATH),
                str(fifo),
                "--ep-shadow-experts",
                "4",
                "--slot-budget",
                "1024",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("expected a regular file", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()

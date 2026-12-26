# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU tests for present sibling config.json entries in the seam smoke."""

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
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_seam_smoke.py"
_SPEC = importlib.util.spec_from_file_location("_deepseek41_seam_smoke_sibling_test", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
seam = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = seam
_SPEC.loader.exec_module(seam)


class SeamSiblingConfigTests(unittest.TestCase):
    def _layout(self, tmp: str) -> tuple[Path, Path]:
        root = Path(tmp) / "outer" / "clean"
        package = root / "package"
        package.mkdir(parents=True)
        return root, package

    def test_regular_config_in_any_candidate_is_present(self) -> None:
        for label in ("package", "parent", "grandparent"):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                root, package = self._layout(tmp)
                config = {
                    "package": package,
                    "parent": root,
                    "grandparent": root.parent,
                }[label] / "config.json"
                config.write_text("{}", encoding="utf-8")
                check = seam._check_no_sibling_config(package)
                self.assertFalse(check["ok"])
                self.assertIn(str(config), check["present"])
                self.assertTrue(any(str(config) in issue for issue in check["issues"]))

    def test_dangling_symlink_in_any_candidate_is_present(self) -> None:
        for label in ("package", "parent", "grandparent"):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                root, package = self._layout(tmp)
                link = {
                    "package": package,
                    "parent": root,
                    "grandparent": root.parent,
                }[label] / "config.json"
                link.symlink_to("missing.json")
                self.assertTrue(os.path.lexists(link))
                self.assertFalse(link.exists())
                check = seam._check_no_sibling_config(package)
                self.assertFalse(check["ok"])
                self.assertIn(str(link), check["present"])
                self.assertTrue(any(str(link) in issue for issue in check["issues"]))

    def test_symlink_loop_and_symlink_to_regular_are_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, package = self._layout(tmp)
            loop = root / "config.json"
            loop.symlink_to(loop)
            self.assertFalse(loop.exists())
            check = seam._check_no_sibling_config(package)
            self.assertFalse(check["ok"])
            self.assertIn(str(loop), check["present"])

        with tempfile.TemporaryDirectory() as tmp:
            root, package = self._layout(tmp)
            target = root.parent / "real-config.json"
            target.write_text("{}", encoding="utf-8")
            link = root / "config.json"
            link.symlink_to(target)
            check = seam._check_no_sibling_config(package)
            self.assertFalse(check["ok"])
            self.assertEqual(check["present"], [str(link)])

    def test_non_regular_present_entries_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, package = self._layout(tmp)
            directory = root / "config.json"
            directory.mkdir()
            check = seam._check_no_sibling_config(package)
            self.assertFalse(check["ok"])
            self.assertIn(str(directory), check["present"])

        with tempfile.TemporaryDirectory() as tmp:
            root, package = self._layout(tmp)
            fifo = root / "config.json"
            os.mkfifo(fifo)
            check = seam._check_no_sibling_config(package)
            self.assertFalse(check["ok"])
            self.assertIn(str(fifo), check["present"])

    def test_clean_tree_is_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, package = self._layout(tmp)
            (root / "unrelated.json").write_text("{}", encoding="utf-8")
            check = seam._check_no_sibling_config(package)
            self.assertTrue(check["ok"], check)
            self.assertEqual(check["present"], [])
            self.assertEqual(check["issues"], [])
            self.assertEqual(len(check["candidates"]), 3)

    def test_offline_fixture_fails_on_dangling_sibling_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp) / "clean"
            workdir.mkdir()
            (workdir / "config.json").symlink_to("missing.json")
            report = seam.run_seam_smoke(workdir=workdir)
            self.assertFalse(report["ok"])
            check = report["checks"]["sibling_config_absent"]
            self.assertFalse(check["ok"])
            self.assertEqual(check["present"], [str(workdir / "config.json")])
            self.assertTrue(any("config.json" in issue for issue in report["issues"]))

    def test_non_absent_lookup_errors_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, package = self._layout(tmp)
            with mock.patch("os.lstat", side_effect=PermissionError("denied")):
                with self.assertRaises(PermissionError):
                    seam._check_no_sibling_config(package)


if __name__ == "__main__":
    unittest.main()

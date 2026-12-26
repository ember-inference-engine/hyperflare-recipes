# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only discovery tests for local CSF checkpoint repository paths."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class RecipeCsfRepositoryDiscoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_modules = {
            key: value
            for key, value in sys.modules.items()
            if key == "ignition"
            or key.startswith("ignition.")
            or key == "hyperflare_recipes"
            or key.startswith("hyperflare_recipes.")
        }
        from tests.recipes.test_deepseek41_elastic_shadow_capacity_cache import (
            _load_recipe_module,
            _load_shadow_modules,
        )

        shadow_csf, config, accounting = _load_shadow_modules()
        cls.recipe, *_ = _load_recipe_module(shadow_csf, config, accounting)
        cls.accounting = sys.modules["hyperflare_recipes.recipes.deepseek41.shadow_accounting"]

    @classmethod
    def tearDownClass(cls) -> None:
        for key in list(sys.modules):
            if (
                key == "ignition"
                or key.startswith("ignition.")
                or key == "hyperflare_recipes"
                or key.startswith("hyperflare_recipes.")
            ):
                sys.modules.pop(key, None)
        sys.modules.update(cls._saved_modules)

    def _resolve(self, repository: Path):
        checkpoint = SimpleNamespace(repository=str(repository), revision="test")
        return self.recipe._resolve_ep_shadow_csf_metadata(checkpoint, num_shadow_experts=2)

    def test_absent_repository_path_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(self._resolve(Path(directory) / "missing"))

    def test_present_non_directory_paths_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            regular = root / "checkpoint-file"
            regular.write_text("not a directory", encoding="utf-8")
            fifo = root / "checkpoint-fifo"
            os.mkfifo(fifo)
            dangling = root / "dangling"
            dangling.symlink_to(root / "missing-target")
            looping = root / "looping"
            looping.symlink_to(looping)
            for label, path in (
                ("regular", regular),
                ("fifo", fifo),
                ("dangling", dangling),
                ("looping", looping),
            ):
                with self.subTest(label=label):
                    with self.assertRaisesRegex(ValueError, "local checkpoint repository"):
                        self._resolve(path)

    def test_directory_and_symlink_to_directory_use_strict_inspection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            link = root / "checkpoint-link"
            link.symlink_to(checkpoint)
            original = self.accounting.inspect_checkpoint_csf_shadow_metadata
            calls: list[Path] = []
            expected = ((48, 32), (32, 16), "mxfp4")

            def inspect(path):
                calls.append(Path(path))
                return expected

            self.accounting.inspect_checkpoint_csf_shadow_metadata = inspect
            try:
                self.assertEqual(self._resolve(checkpoint), expected)
                self.assertEqual(self._resolve(link), expected)
            finally:
                self.accounting.inspect_checkpoint_csf_shadow_metadata = original
            self.assertEqual(calls, [checkpoint, link])


if __name__ == "__main__":
    unittest.main()

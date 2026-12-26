# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib regression tests for the elastic shadow layer-budget file snapshot."""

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
MODULE_PATH = REPO_ROOT / "scripts" / "deepseek41_shadow_layer_budgets.py"

_SPEC = importlib.util.spec_from_file_location("_deepseek41_shadow_layer_budgets_snapshot_test", MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
budgets = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = budgets
_SPEC.loader.exec_module(budgets)

EXPECTED = (1,) + (0,) * 39


class ShadowLayerBudgetsSnapshotTests(unittest.TestCase):
    def test_regular_file_and_inline_forms_still_parse(self) -> None:
        self.assertEqual(
            budgets.parse_layer_budgets("1" + ",0" * 39, max_shadow_experts=4),
            EXPECTED,
        )
        self.assertEqual(
            budgets.parse_layer_budgets(json.dumps(list(EXPECTED)), max_shadow_experts=4),
            EXPECTED,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "budgets.json"
            path.write_text(json.dumps({"shadow_experts": list(EXPECTED)}), encoding="utf-8")
            self.assertEqual(budgets.parse_layer_budgets(str(path), max_shadow_experts=4), EXPECTED)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFOs")
    def test_fifo_is_rejected_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pipe"
            os.mkfifo(path)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                budgets.parse_layer_budgets(str(path), max_shadow_experts=4)

    @unittest.skipUnless(
        hasattr(os, "symlink") and hasattr(os, "O_NOFOLLOW"),
        "requires symlinks and O_NOFOLLOW",
    )
    def test_symlink_input_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "budgets.json"
            target.write_text(json.dumps(list(EXPECTED)), encoding="utf-8")
            link = Path(tmp) / "budgets-link.json"
            link.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                budgets.parse_layer_budgets(str(link), max_shadow_experts=4)

    def test_post_read_path_replacement_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "budgets.json"
            replacement = Path(tmp) / "replacement.json"
            path.write_text(json.dumps(list(EXPECTED)), encoding="utf-8")
            replacement.write_text(json.dumps(list(EXPECTED)), encoding="utf-8")
            real_fstat = os.fstat
            calls = 0

            def replace_after_read(fd):
                nonlocal calls
                info = real_fstat(fd)
                calls += 1
                if calls == 2:
                    os.replace(replacement, path)
                return info

            with mock.patch.object(budgets.os, "fstat", side_effect=replace_after_read):
                with self.assertRaisesRegex(ValueError, "file changed while reading at"):
                    budgets.parse_layer_budgets(str(path), max_shadow_experts=4)
            self.assertEqual(calls, 2)

    def test_duplicate_and_nonfinite_json_fail_closed(self) -> None:
        layers = json.dumps(list(EXPECTED))
        for text in (
            f'{{"shadow_experts": {layers}, "shadow_experts": {layers}}}',
            '{"shadow_experts": [NaN]}',
            '{"shadow_experts": [Infinity]}',
        ):
            with self.subTest(text=text), self.assertRaisesRegex(
                ValueError, "invalid --ep-shadow-layer-budgets JSON"
            ):
                budgets.parse_layer_budgets(text, max_shadow_experts=4)


if __name__ == "__main__":
    unittest.main()

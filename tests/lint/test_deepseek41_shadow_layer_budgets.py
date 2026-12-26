# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib regression tests for the elastic shadow layer-budget parser."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "scripts" / "deepseek41_shadow_layer_budgets.py"

_SPEC = importlib.util.spec_from_file_location("_deepseek41_shadow_layer_budgets_test", MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
budgets = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = budgets
_SPEC.loader.exec_module(budgets)


class ShadowLayerBudgetsTests(unittest.TestCase):
    def test_comma_inline_and_file_forms_still_parse(self) -> None:
        expected = (1,) + (0,) * 39
        self.assertEqual(
            budgets.parse_layer_budgets("1" + ",0" * 39, max_shadow_experts=4),
            expected,
        )
        self.assertEqual(
            budgets.parse_layer_budgets(json.dumps(list(expected)), max_shadow_experts=4),
            expected,
        )
        self.assertEqual(
            budgets.parse_layer_budgets(json.dumps({"0": 1, **{str(i): 0 for i in range(1, 40)}}),
                                        max_shadow_experts=4),
            expected,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "budgets.json"
            path.write_text(json.dumps({"shadow_experts": list(expected)}), encoding="utf-8")
            self.assertEqual(budgets.parse_layer_budgets(str(path), max_shadow_experts=4), expected)

    def test_duplicate_keys_and_nonfinite_json_fail_closed(self) -> None:
        layers = json.dumps([1] + [0] * 39)
        for text in (
            f'{{"shadow_experts": {layers}, "shadow_experts": {layers}}}',
            '{"shadow_experts": [NaN]}',
            '{"shadow_experts": [Infinity]}',
            '{"shadow_experts": [1e999]}',
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "invalid --ep-shadow-layer-budgets JSON"):
                budgets.parse_layer_budgets(text, max_shadow_experts=4)

    def test_deep_nesting_becomes_clean_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "nested too deeply"):
            budgets.parse_layer_budgets("[" * (budgets.MAX_JSON_DEPTH + 1) + "]" * (budgets.MAX_JSON_DEPTH + 1),
                                        max_shadow_experts=4)

    def test_oversized_file_is_rejected_before_reading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "huge.json"
            with path.open("wb") as stream:
                stream.truncate(budgets.MAX_INPUT_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                budgets.parse_layer_budgets(str(path), max_shadow_experts=4)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFOs")
    def test_non_regular_file_fails_closed_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pipe"
            os.mkfifo(path)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                budgets.parse_layer_budgets(str(path), max_shadow_experts=4)


if __name__ == "__main__":
    unittest.main()

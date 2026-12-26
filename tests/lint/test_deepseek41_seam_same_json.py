# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for iterative seam-smoke JSON equality."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/deepseek41_seam_smoke.py"
_SPEC = importlib.util.spec_from_file_location("_deepseek41_seam_same_json_test", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
seam = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = seam
_SPEC.loader.exec_module(seam)


def _deep_list(depth: int, leaf: object = "leaf") -> list:
    value: object = leaf
    for _ in range(depth):
        value = [value]
    return value


def _deep_dict(depth: int, leaf: object = "leaf") -> dict:
    value: object = leaf
    for _ in range(depth):
        value = {"k": value}
    return value


def _row() -> dict:
    return {
        "attention_parallel": "dp",
        "expert_parallel": "ep",
        "dp_world_size": 4,
        "ep_world_size": 4,
        "ep_dispatch_codec": "mxfp8",
        "ep_combine_codec": "bf16",
        "ep_expert_layout": "interleaved",
        "ep_max_local_tokens": 4096,
    }


class SeamSameJsonTests(unittest.TestCase):
    def test_deep_equal_and_unequal_lists_and_dicts_do_not_recurse(self) -> None:
        for depth in (1200, 3000):
            left_list = _deep_list(depth)
            right_list = _deep_list(depth)
            self.assertTrue(seam._same_json(left_list, right_list))
            other_leaf = _deep_list(depth, "other")
            self.assertFalse(seam._same_json(left_list, other_leaf))
            deep_list_mismatch = _deep_list(depth)
            node = deep_list_mismatch
            for _ in range(depth - 1):
                node = node[0]
            node.append("extra")
            self.assertFalse(seam._same_json(left_list, deep_list_mismatch))
            left_dict = _deep_dict(depth)
            right_dict = _deep_dict(depth)
            self.assertTrue(seam._same_json(left_dict, right_dict))
            self.assertFalse(seam._same_json(left_dict, _deep_dict(depth, "other")))
            changed = left_dict
            while isinstance(changed["k"], dict):
                changed = changed["k"]
            changed["x"] = 1
            self.assertFalse(seam._same_json(left_dict, right_dict))

    def test_strict_type_and_container_semantics_are_preserved(self) -> None:
        cases = (
            ({"a": [1, {"b": None}]}, {"a": [1, {"b": None}]}, True),
            ({"a": 1}, {"a": 1, "b": 2}, False),
            ([1, 2], [1, 2, 3], False),
            (True, 1, False),
            (False, 0, False),
            (1, 1.0, False),
            (None, False, False),
            ("x", "x", True),
            ({"a": [1]}, {"a": (1,)}, False),
        )
        for left, right, expected in cases:
            with self.subTest(left=left, right=right):
                self.assertEqual(seam._same_json(left, right), expected)

    def test_ready_accepts_deep_extra_parallelism_without_recursion_error(self) -> None:
        deep = json.loads("[" * 1500 + "]" * 1500)
        row = _row()
        row["extra_nested"] = deep
        doc = {
            "content_id": "a" * 64,
            "content_recomputed_id": "a" * 64,
            "content_verified": True,
            "execution": {"model_id": "deepseek-v4.1-flash"},
            "parallelism": row,
        }
        model, inspected = seam._inspect(doc, 0, {"ep_max_local_tokens": 4096})
        health = {
            "status": "ok",
            "state": "serving",
            "parallelism": row,
            "graphs_ready": True,
            "self_test": {"state": "ok"},
            "engram_warm": {"state": "off"},
        }
        models = {"data": [{"id": model}]}
        seam._ready(health, models, model, inspected)
        mismatch = _deep_list(1500, "different")
        with self.assertRaisesRegex(ValueError, "health disagrees"):
            seam._ready(
                {**health, "parallelism": {**row, "extra_nested": mismatch}},
                models,
                model,
                inspected,
            )

    def test_cyclic_containers_terminate(self) -> None:
        left: list = []
        left.append(left)
        right: list = []
        right.append(right)
        self.assertTrue(seam._same_json(left, right))
        other: list = [1]
        self.assertFalse(seam._same_json(left, other))


if __name__ == "__main__":
    unittest.main()

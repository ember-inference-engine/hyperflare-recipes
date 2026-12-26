# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU regression tests for DeepSeek41Parameters._ep_shadow_layer_budgets."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/recipe.py"
MAX_PROFILE_BYTES = 128 << 20


class _UsageError(Exception):
    pass


def _preset_layer_budgets(name: str, *, num_layers: int, max_per_layer: int) -> tuple[int, ...]:
    if name != "k2":
        raise ValueError(f"unknown preset {name!r}")
    return tuple([max_per_layer] + [1] * (num_layers - 1))


def _parse_ep_shadow_layer_budgets(
    payload: object,
    *,
    num_layers: int,
    max_shadow_experts: int | None,
    path: Path,
) -> tuple[int, ...] | None:
    if not isinstance(payload, dict) or "shadow_experts" not in payload:
        return None
    raw = payload["shadow_experts"]
    if not isinstance(raw, list) or len(raw) != num_layers:
        raise ValueError(f"--ep-shadow-profile at {path} shadow_experts must map layers")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in raw):
        raise ValueError("shadow_experts values must be non-negative integers")
    if max_shadow_experts is not None and any(value > max_shadow_experts for value in raw):
        raise ValueError("shadow_experts values exceed max_shadow_experts")
    if not any(raw):
        raise ValueError("shadow_experts must enable at least one shadow slot")
    return tuple(raw)


def _load_recipe_functions():
    tree = ast.parse(RECIPE_PATH.read_text(encoding="utf-8"))
    functions = []
    method = None
    wanted = {"_stat_identity", "_read_ep_shadow_layer_budgets_snapshot"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            functions.append(node)
        if isinstance(node, ast.ClassDef) and node.name == "DeepSeek41Parameters":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_ep_shadow_layer_budgets":
                    method = item
    assert len(functions) == len(wanted) and method is not None
    module = ast.Module(body=functions + [method], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "__name__": "test_b8_80_recipe_functions",
        "os": os,
        "stat": stat,
        "json": json,
        "Path": Path,
        "TEXT_GEOMETRY": {"num_hidden_layers": 2},
        "MAX_ELASTIC_EP_SHADOW_EXPERTS": 16,
        "UsageError": _UsageError,
        "preset_layer_budgets": _preset_layer_budgets,
        "_parse_ep_shadow_layer_budgets": _parse_ep_shadow_layer_budgets,
        "_MAX_EP_SHADOW_PROFILE_BYTES": MAX_PROFILE_BYTES,
    }
    exec(compile(module, str(RECIPE_PATH), "exec"), namespace)
    return namespace


class TestEpShadowLayerBudgetsReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _load_recipe_functions()

    def _read(self, *, profile=None, experts=8, preset=None, fail_if_missing=False):
        params = SimpleNamespace(
            ep_shadow_experts=experts,
            ep_shadow_profile=profile,
            ep_shadow_layer_experts=preset,
        )
        return self.ns["_ep_shadow_layer_budgets"](
            params, fail_if_missing=fail_if_missing
        )

    def test_configured_missing_nonregular_profiles_fail_closed_with_preset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "missing.json"
            directory = root / "directory.json"
            directory.mkdir()
            fifo = root / "fifo.json"
            os.mkfifo(fifo)
            dangling = root / "dangling.json"
            os.symlink(root / "absent-target.json", dangling)
            for path in (missing, directory, fifo, dangling):
                with self.subTest(path=path.name):
                    with self.assertRaises(ValueError):
                        self._read(profile=str(path), preset="k2")
                    with self.assertRaises(ValueError):
                        self._read(profile=str(path))
            with self.assertRaises(_UsageError):
                self._read(profile=str(missing), fail_if_missing=True)

    def test_valid_profile_preset_conflict_and_empty_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = root / "profile.json"
            profile.write_text(json.dumps({"shadow_experts": [1, 3]}), encoding="utf-8")
            self.assertEqual(self._read(profile=str(profile)), (1, 3))
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                self._read(profile=str(profile), preset="k2")

            counts_only = root / "counts.json"
            counts_only.write_text(json.dumps({"shadow_experts_total": 4}), encoding="utf-8")
            self.assertEqual(self._read(profile=str(counts_only), preset="k2"), (8, 1))
            self.assertIsNone(self._read(profile=None))
            self.assertEqual(self._read(profile=None, preset="k2"), (8, 1))
            self.assertIsNone(self._read(profile=str(root / "missing.json"), experts=0))
            self.assertEqual(self._read(preset="k2"), (8, 1))

    def test_oversized_profile_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            huge = Path(tmp) / "huge.json"
            with huge.open("wb") as handle:
                handle.seek(MAX_PROFILE_BYTES)
                handle.write(b" ")
            with self.assertRaisesRegex(ValueError, "exceeds"):
                self._read(profile=str(huge), preset="k2")

    def test_invalid_json_and_unstable_identity_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            invalid = root / "invalid.json"
            invalid.write_text("{not valid json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid --ep-shadow-profile JSON"):
                self._read(profile=str(invalid))

            profile = root / "profile.json"
            profile.write_text(json.dumps({"shadow_experts": [1, 3]}), encoding="utf-8")
            real = os.stat(profile)
            before = SimpleNamespace(
                st_mode=real.st_mode,
                st_dev=real.st_dev,
                st_ino=real.st_ino,
                st_size=real.st_size,
                st_mtime_ns=real.st_mtime_ns,
                st_ctime_ns=real.st_ctime_ns,
            )
            after = SimpleNamespace(**vars(before))
            after.st_ctime_ns += 1
            with mock.patch.object(os, "fstat", side_effect=[before, after]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self._read(profile=str(profile))

            replacement = root / "replacement.json"
            replacement.write_text(json.dumps({"shadow_experts": [1, 3]}), encoding="utf-8")
            real_read = os.read
            swapped = False

            def swap_path(fd, size):
                nonlocal swapped
                data = real_read(fd, size)
                if not swapped:
                    swapped = True
                    os.replace(replacement, profile)
                return data

            with mock.patch.object(os, "read", side_effect=swap_path):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self._read(profile=str(profile), preset="k2")

    def test_snapshot_rejects_regular_to_symlink_swap_and_stable_symlink_target_swap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Regular -> same-inode symlink swap between post-close os.stat and final os.lstat.
            profile = root / "profile.json"
            profile.write_text(json.dumps({"shadow_experts": [1, 2]}), encoding="utf-8")
            backup = root / "backup.json"
            real_stat = os.stat
            calls = {"count": 0}

            def swap_to_symlink(target, *args, **kwargs):
                info = real_stat(target, *args, **kwargs)
                if Path(target) == profile:
                    calls["count"] += 1
                    if calls["count"] == 1:
                        os.replace(profile, backup)
                        profile.symlink_to(backup.name)
                return info

            with mock.patch.object(os, "stat", side_effect=swap_to_symlink):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self._read(profile=str(profile))
            self.assertTrue(profile.is_symlink())

            # 2. Stable symlink -> regular target accepted; target swap before closing os.stat rejected.
            target = root / "target.json"
            target.write_text(json.dumps({"shadow_experts": [1, 2]}), encoding="utf-8")
            link = root / "linked.json"
            link.symlink_to(target.name)
            self.assertEqual(self._read(profile=str(link)), (1, 2))

            replacement = root / "replacement.json"
            replacement.write_text(json.dumps({"shadow_experts": [0, 1, 2, 3]}), encoding="utf-8")
            real_lstat = os.lstat
            lcalls = {"count": 0}

            def swap_target_on_post_lstat(candidate, *args, **kwargs):
                if Path(candidate) == link:
                    lcalls["count"] += 1
                    if lcalls["count"] == 2:
                        os.replace(replacement, target)
                return real_lstat(candidate, *args, **kwargs)

            with mock.patch.object(os, "lstat", side_effect=swap_target_on_post_lstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self._read(profile=str(link))


if __name__ == "__main__":
    unittest.main()

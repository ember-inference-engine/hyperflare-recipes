# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for the bounded, path-bound ``--ep-shadow-profile`` loader in weights.py."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/weights.py"
_KEEP_FUNCTIONS = {
    "load_ep_shadow_profile",
    "_read_ep_shadow_profile_snapshot",
    "_unique_ep_shadow_fields",
    "_reject_ep_shadow_constant",
    "_finite_ep_shadow_float",
}


def _load_helpers() -> dict:
    tree = ast.parse(WEIGHTS_PATH.read_text(encoding="utf-8"), filename="weights.py")
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "MAX_EP_SHADOW_PROFILE_BYTES"
            for target in node.targets
        ):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in _KEEP_FUNCTIONS:
            nodes.append(node)
    namespace = {
        "hashlib": hashlib,
        "json": json,
        "math": __import__("math"),
        "os": os,
        "Path": Path,
        "stat": stat,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "weights.py", "exec"), namespace)
    return namespace


class EpShadowProfilePathIdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ns = _load_helpers()
        self.load = self.ns["load_ep_shadow_profile"]
        self.cap = self.ns["MAX_EP_SHADOW_PROFILE_BYTES"]

    def _profile_bytes(self, counts_0, counts_1) -> bytes:
        return json.dumps({"counts": {"0": counts_0, "1": counts_1}}).encode("utf-8")

    def test_valid_schemas_digest_and_symlink_to_regular_still_work(self) -> None:
        counts_0 = [0, 10, 5, 2]
        counts_1 = [3, 0, 8, 7]
        raw = self._profile_bytes(counts_0, counts_1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "counts.json"
            path.write_bytes(raw)
            parsed, digest = self.load(path, num_layers=2, total_experts=4)
            self.assertEqual(digest, hashlib.sha256(raw).hexdigest())
            self.assertEqual(
                parsed,
                {
                    0: ("counts", tuple(float(value) for value in counts_0)),
                    1: ("counts", tuple(float(value) for value in counts_1)),
                },
            )
            link = root / "link.json"
            link.symlink_to(path)
            self.assertEqual(self.load(link, num_layers=2, total_experts=4), (parsed, digest))
            for index, payload, expected in (
                (0, [counts_0, counts_1], parsed),
                (
                    1,
                    {"expert_ids": [[3, 1], [2, 0]]},
                    {0: ("expert_ids", (3, 1)), 1: ("expert_ids", (2, 0))},
                ),
            ):
                candidate = root / f"schema_{index}.json"
                candidate.write_text(json.dumps(payload), encoding="utf-8")
                self.assertEqual(
                    self.load(candidate, num_layers=2, total_experts=4)[0],
                    expected,
                )

    def test_atomic_replacement_after_open_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "profile.json"
            old_raw = self._profile_bytes([1, 0, 0, 0], [0, 1, 0, 0])
            new_raw = self._profile_bytes([0, 1, 0, 0], [0, 0, 1, 0])
            path.write_bytes(old_raw)
            replacement = root / "replacement.json"
            replacement.write_bytes(new_raw)
            real_fstat = os.fstat
            calls = 0

            def swap_during_second_fstat(fd):
                nonlocal calls
                calls += 1
                info = real_fstat(fd)
                if calls == 2:
                    os.replace(replacement, path)
                return info

            with mock.patch.object(os, "fstat", side_effect=swap_during_second_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.load(path, num_layers=2, total_experts=4)
            self.assertEqual(calls, 2)
            self.assertEqual(path.read_bytes(), new_raw)

    def test_regular_path_replaced_by_symlink_to_same_inode_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "profile.json"
            hidden = root / "hidden.json"
            path.write_bytes(self._profile_bytes([1, 0, 0, 0], [0, 1, 0, 0]))
            real_fstat = os.fstat
            calls = 0
            first_info = None

            def symlink_swap_after_first_fstat(fd):
                nonlocal calls, first_info
                calls += 1
                info = real_fstat(fd)
                if calls == 1:
                    first_info = info
                    return info
                os.replace(path, hidden)
                path.symlink_to(hidden)
                return first_info

            with mock.patch.object(
                os, "fstat", side_effect=symlink_swap_after_first_fstat,
            ):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.load(path, num_layers=2, total_experts=4)
            self.assertEqual(calls, 2)
            self.assertTrue(path.is_symlink())

    def test_symlink_retarget_during_read_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "first.json"
            second = root / "second.json"
            first.write_bytes(self._profile_bytes([1, 0, 0, 0], [0, 1, 0, 0]))
            second.write_bytes(self._profile_bytes([0, 1, 0, 0], [0, 0, 1, 0]))
            link = root / "link.json"
            link.symlink_to(first)
            real_fstat = os.fstat
            calls = 0

            def retarget_during_second_fstat(fd):
                nonlocal calls
                calls += 1
                info = real_fstat(fd)
                if calls == 2:
                    link.unlink()
                    link.symlink_to(second)
                return info

            with mock.patch.object(os, "fstat", side_effect=retarget_during_second_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.load(link, num_layers=2, total_experts=4)
            self.assertEqual(calls, 2)

    def test_fd_identity_mutation_rejects_ctime_only_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_text('{"counts": {"0": [1, 2]}}', encoding="utf-8")
            size = path.stat().st_size
            before = SimpleNamespace(
                st_mode=stat.S_IFREG | 0o600,
                st_dev=7,
                st_ino=11,
                st_size=size,
                st_mtime_ns=100,
                st_ctime_ns=200,
            )
            after = SimpleNamespace(
                st_mode=stat.S_IFREG | 0o600,
                st_dev=7,
                st_ino=11,
                st_size=size,
                st_mtime_ns=100,
                st_ctime_ns=201,
            )
            with mock.patch.object(os, "fstat", side_effect=[before, after]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.load(path, num_layers=1, total_experts=2)

    def test_non_regular_missing_and_oversized_inputs_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                self.load(root, num_layers=1, total_experts=2)
            fifo = root / "profile.fifo"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                self.load(fifo, num_layers=1, total_experts=2)
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                self.load(root / "missing.json", num_layers=1, total_experts=2)
            oversized = root / "oversized.json"
            with oversized.open("wb") as stream:
                stream.truncate(self.cap + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                self.load(oversized, num_layers=1, total_experts=2)

    def test_strict_json_rejects_duplicates_nonfinite_and_deep_nesting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            duplicate = root / "duplicate.json"
            duplicate.write_text('{"counts": {"0": [1, 2], "0": [3, 4]}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
                self.load(duplicate, num_layers=1, total_experts=2)
            for name, text, match in (
                ("nan.json", '{"counts": {"0": [NaN, 2]}}', "non-finite JSON constant"),
                ("inf.json", '{"counts": {"0": [1e999, 2]}}', "non-finite JSON number"),
                ("deep.json", "[" * 10000 + "0" + "]" * 10000, "nested too deeply"),
            ):
                path = root / name
                path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, match):
                    self.load(path, num_layers=1, total_experts=2)
            invalid = root / "invalid_utf8.json"
            invalid.write_bytes(b"\xff")
            with self.assertRaisesRegex(ValueError, "invalid --ep-shadow-profile JSON"):
                self.load(invalid, num_layers=1, total_experts=2)


if __name__ == "__main__":
    unittest.main()

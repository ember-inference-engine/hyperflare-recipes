# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for the bounded ``--ep-shadow-profile`` loader in config.py."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/config.py"
_KEEP_FUNCTIONS = {
    "load_ep_shadow_profile",
    "_read_ep_shadow_profile_snapshot",
    "_shadow_profile_identity",
    "_shadow_profile_path_identity",
    "_unique_ep_shadow_profile_fields",
    "_reject_ep_shadow_profile_constant",
    "_finite_ep_shadow_profile_float",
    "ep_shadow_profile_is_budget_only_payload",
    "_parse_ep_shadow_layer_budgets",
}


def _load_helpers() -> dict:
    tree = ast.parse(WEIGHTS_PATH.read_text(encoding="utf-8"), filename="weights.py")
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in {"MAX_EP_SHADOW_PROFILE_BYTES", "_EP_SHADOW_ROUTING_KEYS"}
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


class EpShadowProfileReaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ns = _load_helpers()
        self.load = self.ns["load_ep_shadow_profile"]
        self.cap = self.ns["MAX_EP_SHADOW_PROFILE_BYTES"]

    def test_valid_schemas_preserve_digest_and_entries(self) -> None:
        counts_0 = [0, 10, 5, 2]
        counts_1 = [3, 0, 8, 7]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = json.dumps({"counts": {"0": counts_0, "1": counts_1}}).encode("utf-8")
            counts_path = root / "counts.json"
            counts_path.write_bytes(raw)
            parsed, digest = self.load(counts_path, num_layers=2, total_experts=4)
            self.assertEqual(digest, hashlib.sha256(raw).hexdigest())
            self.assertEqual(
                parsed,
                {
                    0: ("counts", tuple(float(value) for value in counts_0)),
                    1: ("counts", tuple(float(value) for value in counts_1)),
                },
            )
            bare = root / "bare.json"
            bare.write_text(json.dumps([counts_0, counts_1]), encoding="utf-8")
            self.assertEqual(self.load(bare, num_layers=2, total_experts=4)[0], parsed)
            layers = root / "layers.json"
            layers.write_text(
                json.dumps({"layers": {"0": counts_0, "1": counts_1}}), encoding="utf-8",
            )
            self.assertEqual(self.load(layers, num_layers=2, total_experts=4)[0], parsed)
            ids = root / "ids.json"
            ids_raw = json.dumps({"expert_ids": [[3, 1], [2, 0]]}).encode("utf-8")
            ids.write_bytes(ids_raw)
            parsed_ids, ids_digest = self.load(ids, num_layers=2, total_experts=4)
            self.assertEqual(ids_digest, hashlib.sha256(ids_raw).hexdigest())
            self.assertEqual(
                parsed_ids, {0: ("expert_ids", (3, 1)), 1: ("expert_ids", (2, 0))},
            )
            link = root / "link.json"
            link.symlink_to(counts_path)
            self.assertEqual(self.load(link, num_layers=2, total_experts=4)[0], parsed)

    def test_existing_schema_validation_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [
                ({"counts": [], "expert_ids": []}, "at most one"),
                ([0, 1, 2], "layer list length"),
                ({"counts": {"0": [1, 2]}}, "cover layers"),
                ({"counts": {"0": [1, -2, 0, 0], "1": [0, 0, 0, 0]}}, "non-negative"),
                ({"expert_ids": [[4], [0]]}, "out of range"),
                ({"expert_ids": [[1, 1], [0]]}, "duplicate expert ID"),
            ]
            for index, (payload, match) in enumerate(cases):
                path = root / f"bad_{index}.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, match):
                    self.load(path, num_layers=2, total_experts=4)

    def test_non_regular_and_missing_paths_fail_closed_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                self.load(root, num_layers=1, total_experts=2)
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                self.load(root / "missing.json", num_layers=1, total_experts=2)
            fifo = root / "profile.fifo"
            os.mkfifo(fifo)
            code = (
                "import ast, hashlib, json, math, os, stat, sys\n"
                "from pathlib import Path\n"
                "tree = ast.parse(Path('hyperflare_recipes/recipes/deepseek41/config.py').read_text())\n"
                "names = {'load_ep_shadow_profile', '_read_ep_shadow_profile_snapshot',"
                " '_shadow_profile_identity', '_shadow_profile_path_identity',"
                " '_unique_ep_shadow_profile_fields', '_reject_ep_shadow_profile_constant',"
                " '_finite_ep_shadow_profile_float', 'ep_shadow_profile_is_budget_only_payload',"
                " '_parse_ep_shadow_layer_budgets'}\n"
                "nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names)"
                " or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and"
                " t.id in {'MAX_EP_SHADOW_PROFILE_BYTES', '_EP_SHADOW_ROUTING_KEYS'} for t in n.targets))]\n"
                "ns = {'hashlib': hashlib, 'json': json, 'math': math, 'os': os,"
                " 'Path': Path, 'stat': stat}\n"
                "exec(compile(ast.Module(body=nodes, type_ignores=[]), 'weights.py', 'exec'), ns)\n"
                "try:\n"
                "    ns['load_ep_shadow_profile'](Path(sys.argv[1]), num_layers=1, total_experts=2)\n"
                "except ValueError as exc:\n"
                "    print(exc); sys.exit(0)\n"
                "sys.exit(3)\n"
            )
            run = subprocess.run(
                [sys.executable, "-S", "-c", code, str(fifo)],
                cwd=REPO_ROOT, capture_output=True, text=True, timeout=5, check=False,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("must be a regular file", run.stdout)

    def test_size_bound_and_concurrent_rewrite_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oversized = root / "oversized.json"
            with oversized.open("wb") as stream:
                stream.truncate(self.cap + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                self.load(oversized, num_layers=1, total_experts=2)
            path = root / "stable.json"
            path.write_text('{"counts": {"0": [1, 2]}}', encoding="utf-8")
            size = path.stat().st_size
            before = SimpleNamespace(
                st_mode=stat.S_IFREG | 0o600, st_dev=7, st_ino=11, st_size=size,
                st_mtime_ns=100, st_ctime_ns=200,
            )
            after = SimpleNamespace(
                st_mode=stat.S_IFREG | 0o600, st_dev=7, st_ino=11, st_size=size,
                st_mtime_ns=101, st_ctime_ns=201,
            )
            with mock.patch.object(os, "fstat", side_effect=[before, after]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.load(path, num_layers=1, total_experts=2)

    def test_strict_json_rejects_duplicates_nonfinite_and_deep_nesting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            duplicate = root / "duplicate.json"
            duplicate.write_text('{"counts": {"0": [1, 2], "0": [3, 4]}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate JSON (?:field|key)"):
                self.load(duplicate, num_layers=1, total_experts=2)
            for name, text, match in (
                ("nan.json", '{"counts": {"0": [NaN, 2]}}', "non-finite JSON (?:constant|number)"),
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

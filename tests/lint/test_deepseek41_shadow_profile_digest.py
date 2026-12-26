# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for the recipe ``--ep-shadow-profile`` digest snapshot reader."""

import ast
import hashlib
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/recipe.py"
KEEP_FUNCTIONS = {"_read_ep_shadow_profile_snapshot"}


def _load_helpers():
    tree = ast.parse(RECIPE_PATH.read_text(encoding="utf-8"), filename="recipe.py")
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "MAX_EP_SHADOW_PROFILE_BYTES"
            for target in node.targets
        ):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in KEEP_FUNCTIONS:
            nodes.append(node)
    namespace = {
        "hashlib": hashlib,
        "os": os,
        "Path": Path,
        "stat": stat,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "recipe.py", "exec"), namespace)
    return namespace, tree


class ShadowProfileDigestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns, cls.tree = _load_helpers()
        cls.snapshot = staticmethod(cls.ns["_read_ep_shadow_profile_snapshot"])

    def digest(self, path):
        return hashlib.sha256(self.snapshot(path)).hexdigest()

    def test_valid_regular_and_symlink_profile_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = root / "profile.json"
            raw = b'{"counts": {"0": [1, 2]}}'
            profile.write_bytes(raw)
            expected = hashlib.sha256(raw).hexdigest()
            self.assertEqual(self.ns["MAX_EP_SHADOW_PROFILE_BYTES"], 128 << 20)
            self.assertEqual(self.snapshot(profile), raw)
            self.assertEqual(self.digest(profile), expected)
            link = root / "link.json"
            link.symlink_to(profile)
            self.assertEqual(self.digest(link), expected)

    def test_missing_and_directory_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "does not exist"):
                self.digest(root / "missing.json")
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                self.digest(root)

    def test_fifo_rejected_without_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "profile.fifo"
            os.mkfifo(fifo)
            code = (
                "import ast, hashlib, os, stat, sys\n"
                "from pathlib import Path\n"
                "tree = ast.parse(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
                "names = {'_read_ep_shadow_profile_snapshot'}\n"
                "nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names)"
                " or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and"
                " t.id == 'MAX_EP_SHADOW_PROFILE_BYTES' for t in n.targets))]\n"
                "ns = {'hashlib': hashlib, 'os': os, 'Path': Path, 'stat': stat}\n"
                "exec(compile(ast.Module(body=nodes, type_ignores=[]), 'recipe.py', 'exec'), ns)\n"
                "try:\n"
                "    ns['_read_ep_shadow_profile_snapshot'](Path(sys.argv[2]))\n"
                "except ValueError as exc:\n"
                "    print(exc); sys.exit(0)\n"
                "sys.exit(3)\n"
            )
            result = subprocess.run(
                [sys.executable, "-S", "-c", code, str(RECIPE_PATH), str(fifo)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("must be a regular file", result.stdout)

    def test_oversize_profile_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_bytes(b'{"counts": {}}')
            old_limit = self.ns["MAX_EP_SHADOW_PROFILE_BYTES"]
            self.ns["MAX_EP_SHADOW_PROFILE_BYTES"] = 8
            try:
                with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                    self.digest(path)
            finally:
                self.ns["MAX_EP_SHADOW_PROFILE_BYTES"] = old_limit

    def test_mid_read_change_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_bytes(b'{"counts": {}}')
            real_read = self.ns["os"].read
            calls = {"count": 0}

            def mutating_read(fd, length):
                chunk = real_read(fd, length)
                if calls["count"] == 0:
                    calls["count"] += 1
                    with path.open("ab") as stream:
                        stream.write(b" ")
                return chunk

            with mock.patch.object(self.ns["os"], "read", side_effect=mutating_read):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.digest(path)

    def test_active_parameters_uses_digest_helper_not_blocking_read_bytes(self):
        method = None
        for node in self.tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "DeepSeek41Parameters":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "_active_dp_ep_parameters":
                        method = item
                        break
        self.assertIsNotNone(method)
        calls = {
            child.func.id
            for child in ast.walk(method)
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
        }
        self.assertIn("_read_ep_shadow_profile_snapshot", calls)
        read_bytes = [
            child for child in ast.walk(method)
            if isinstance(child, ast.Attribute) and child.attr == "read_bytes"
        ]
        self.assertEqual(read_bytes, [])


if __name__ == "__main__":
    unittest.main()

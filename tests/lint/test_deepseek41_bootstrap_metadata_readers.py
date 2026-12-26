# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks for bootstrap metadata/profile snapshot readers."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"
HELPER_NAMES = (
    "_unique_bootstrap_fields",
    "_reject_bootstrap_constant",
    "_finite_bootstrap_float",
    "_check_bootstrap_json_depth",
    "_bootstrap_identity",
    "_read_bootstrap_snapshot",
    "_load_bootstrap_json",
)


def _load_helpers() -> dict:
    source = BOOTSTRAP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in HELPER_NAMES
    ]
    assert {node.name for node in functions} == set(HELPER_NAMES)
    module = ast.Module(body=functions, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "MAX_BOOTSTRAP_JSON_BYTES": 128 << 20,
        "MAX_BOOTSTRAP_JSON_DEPTH": 128,
        "json": json,
        "math": math,
        "os": os,
        "stat": stat,
    }
    exec(compile(module, str(BOOTSTRAP_PATH), "exec"), namespace)
    return namespace


class BootstrapMetadataReaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ns = _load_helpers()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _write(self, name: str, data: bytes) -> Path:
        path = self.root / name
        path.write_bytes(data)
        return path

    def test_valid_config_and_profile_snapshot(self) -> None:
        config = {"architectures": ["DeepseekV41ForCausalLM"], "text_config": {"hidden_size": 7168},
                  "float": 1.25, "nested": [{"ok": True}, "brace } [ literal"]}
        raw = json.dumps(config).encode("utf-8")
        path = self._write("config.json", raw)
        self.assertEqual(self.ns["_load_bootstrap_json"](path, label="bootstrap config"), config)
        self.assertEqual(self.ns["_read_bootstrap_snapshot"](path, label="ep shadow profile"), raw)
        profile = self._write("profile.json", b'{"shadow_experts": [1, 2]}')
        self.assertEqual(hashlib.sha256(self.ns["_read_bootstrap_snapshot"](
            profile, label="ep shadow profile")).hexdigest(), hashlib.sha256(profile.read_bytes()).hexdigest())
        with self.assertRaises(FileNotFoundError):
            self.ns["_load_bootstrap_json"](self.root / "missing.json", label="bootstrap config")

    def test_fifo_is_rejected_without_blocking(self) -> None:
        fifo = self.root / "config.json"
        os.mkfifo(fifo)
        script = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('m', {str(Path(__file__).resolve())!r})\n"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            "ns = m._load_helpers(); errors = []\n"
            "for name in ('_load_bootstrap_json', '_read_bootstrap_snapshot'):\n"
            "    try:\n"
            "        ns[name](sys.argv[1], label='bootstrap config')\n"
            "    except ValueError as exc:\n"
            "        errors.append(str(exc))\n"
            "print('|'.join(errors))\n"
        )
        proc = subprocess.run([sys.executable, "-S", "-c", script, str(fifo)],
                              capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("must be a regular file", proc.stdout)
        self.assertEqual(proc.stdout.count("must be a regular file"), 2)

    def test_non_regular_directory_oversize_and_mutation(self) -> None:
        self.ns["MAX_BOOTSTRAP_JSON_BYTES"] = 32
        with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
            self.ns["_read_bootstrap_snapshot"](self._write("big.json", b"[" + b" " * 40), label="config")
        self.ns["MAX_BOOTSTRAP_JSON_BYTES"] = 128 << 20
        with self.assertRaisesRegex(ValueError, "must be a regular file"):
            self.ns["_read_bootstrap_snapshot"](self.root, label="config")
        path = self._write("changed.json", b'{"a": 1}')
        real_os = os

        class MutatingOs:
            def __getattr__(self, name):
                return getattr(real_os, name)

            def fdopen(self, fd, mode, closefd=False):
                stream = real_os.fdopen(fd, mode, closefd=closefd)

                class Wrapper:
                    def __enter__(self):
                        return self

                    def __exit__(self, *args):
                        stream.close()
                        return False

                    def read(self, amount):
                        data = stream.read(amount)
                        with open(path, "ab") as handle:
                            handle.write(b" ")
                        return data

                return Wrapper()

        self.ns["os"] = MutatingOs()
        with self.assertRaisesRegex(ValueError, "changed while reading"):
            self.ns["_load_bootstrap_json"](path, label="config")

    def test_strict_json_rejects_duplicate_nonfinite_deep_and_utf8(self) -> None:
        cases = [
            (b'{"a": 1, "a": 2}', "duplicate JSON field"),
            (b'{"a": NaN}', "non-finite JSON number"),
            (b'{"a": Infinity}', "non-finite JSON number"),
            (b'{"a": 1e400}', "non-finite JSON number"),
            (b'{"a": "\\xff"}', "invalid config JSON"),
            (b'[' * 200 + b']' * 200, "nested too deeply"),
            (b'{"a": }', "invalid config JSON"),
        ]
        for index, (raw, expected) in enumerate(cases):
            path = self._write(f"bad-{index}.json", raw)
            with self.assertRaisesRegex(ValueError, expected):
                self.ns["_load_bootstrap_json"](path, label="config")
        bad_utf8 = self._write("bad-utf8.json", b'{"a": "\xff"}')
        with self.assertRaisesRegex(ValueError, "invalid config JSON"):
            self.ns["_load_bootstrap_json"](bad_utf8, label="config")

    def test_ast_wiring_and_no_unbounded_readers_remain(self) -> None:
        tree = ast.parse(BOOTSTRAP_PATH.read_text(encoding="utf-8"))
        helper_ranges = {
            node.name: (node.lineno, node.end_lineno)
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in HELPER_NAMES
        }

        def inside_helpers(node: ast.AST) -> bool:
            line = getattr(node, "lineno", 0)
            return any(start <= line <= end for start, end in helper_ranges.values())

        labels = []
        snapshots = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("read_text", "read_bytes"):
                self.fail(f"unbounded reader remains at line {node.lineno}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not inside_helpers(node):
                if node.func.id == "_load_bootstrap_json":
                    labels.append(next(kw.value.value for kw in node.keywords if kw.arg == "label"))
                elif node.func.id == "_read_bootstrap_snapshot":
                    snapshots += 1
        self.assertEqual(sorted(labels), ["DFly2 bootstrap config", "bootstrap config", "bootstrap config"])
        self.assertEqual(snapshots, 1)


if __name__ == "__main__":
    unittest.main()

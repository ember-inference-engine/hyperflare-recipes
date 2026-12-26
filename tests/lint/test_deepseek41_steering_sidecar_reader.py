# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU tests for the steering sidecar stable snapshot reader."""

from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path
import re
import stat
from types import MappingProxyType, SimpleNamespace
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
STEERING_PATH = REPO_ROOT / "hyperflare_recipes/components/steering.py"
MAX_SIDECAR_BYTES = 128 << 20


def _load_sidecar_functions():
    tree = ast.parse(STEERING_PATH.read_text(encoding="utf-8"))
    functions = []
    wanted = {"_stat_identity", "_read_steering_sidecar_snapshot", "load_sidecar_layers"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            functions.append(node)
    assert len(functions) == len(wanted)
    future = ast.ImportFrom(
        module="__future__",
        names=[ast.alias(name="annotations")],
        level=0,
    )
    module = ast.Module(body=[future, *functions], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "__name__": "test_b8_120_steering_functions",
        "os": os,
        "stat": stat,
        "Path": Path,
        "hashlib": hashlib,
        "MappingProxyType": MappingProxyType,
        "_MAX_STEERING_SIDECAR_BYTES": MAX_SIDECAR_BYTES,
    }
    exec(compile(module, str(STEERING_PATH), "exec"), namespace)
    return namespace


class _SidecarLoader:
    def __init__(self):
        self.payload = None
        self.calls = []

    def load(self, raw: bytes):
        self.calls.append(raw)
        if self.payload is not None:
            return self.payload
        return {"layers.0.foo": {"raw_len": len(raw)}}


class TestSteeringSidecarReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _load_sidecar_functions()

    def setUp(self):
        self.loader = _SidecarLoader()
        self.ns["load_safetensors"] = self.loader.load
        self.key_re = re.compile(r"layers\.(\d+)\.foo$")
        self.required = ("foo",)

    def _load(self, path, *, key_re=None, required=None, layer_count=2):
        return self.ns["load_sidecar_layers"](
            path,
            key_re or self.key_re,
            required or self.required,
            lambda layer, tensors: (layer, tensors),
            label="test",
            layer_count=layer_count,
        )

    def test_valid_regular_and_symlink_sidecars_preserve_digest_and_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sidecar = root / "sidecar.safetensors"
            raw = b"valid-sidecar-bytes"
            sidecar.write_bytes(raw)
            layers, digest = self._load(sidecar)
            self.assertIsInstance(layers, MappingProxyType)
            self.assertEqual(digest, hashlib.sha256(raw).digest())
            self.assertEqual(layers[0], (0, {"layers.0.foo": {"raw_len": len(raw)}}))
            self.assertEqual(self.loader.calls, [raw])

            blob = root / "blob"
            blob.write_bytes(raw)
            link = root / "sidecar-link.safetensors"
            link.symlink_to(blob)
            layers, digest = self._load(link)
            self.assertEqual(digest, hashlib.sha256(raw).digest())
            self.assertEqual(layers[0], (0, {"layers.0.foo": {"raw_len": len(raw)}}))

    def test_missing_or_nonregular_sidecars_fail_closed_without_hang(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "fifo.safetensors"
            os.mkfifo(fifo)
            directory = root / "dir.safetensors"
            directory.mkdir()
            dangling = root / "dangling.safetensors"
            os.symlink(root / "absent-target", dangling)
            for path in (root / "missing.safetensors", fifo, directory, dangling):
                with self.subTest(path=path.name):
                    with self.assertRaisesRegex(ValueError, "not a file"):
                        self._load(path)
            self.assertEqual(self.loader.calls, [])

    def test_oversized_sparse_sidecar_rejected_before_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = Path(tmp) / "huge.safetensors"
            with sidecar.open("wb") as handle:
                handle.seek(MAX_SIDECAR_BYTES)
                handle.write(b"x")
            with self.assertRaisesRegex(ValueError, "exceeds"):
                self._load(sidecar)
            self.assertEqual(self.loader.calls, [])

    def test_fd_identity_mutation_and_post_read_path_replacement_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sidecar = root / "sidecar.safetensors"
            sidecar.write_bytes(b"valid-sidecar-bytes")
            real = os.stat(sidecar)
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
                    self._load(sidecar)
            self.assertEqual(self.loader.calls, [])

            replacement = root / "replacement.safetensors"
            replacement.write_bytes(b"valid-sidecar-bytes")
            real_read = os.read
            swapped = False

            def swap_path(fd, size):
                nonlocal swapped
                data = real_read(fd, size)
                if not swapped:
                    swapped = True
                    os.replace(replacement, sidecar)
                return data

            with mock.patch.object(os, "read", side_effect=swap_path):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self._load(sidecar)
            self.assertEqual(self.loader.calls, [])

    def test_existing_key_and_required_tensor_validation_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = Path(tmp) / "sidecar.safetensors"
            sidecar.write_bytes(b"valid-sidecar-bytes")
            self.loader.payload = {"bad": {}}
            with self.assertRaisesRegex(ValueError, "unexpected test steering sidecar tensor key"):
                self._load(sidecar)
            self.loader.payload = {"layers.3.foo": {}}
            with self.assertRaisesRegex(ValueError, "outside the test decoder"):
                self._load(sidecar)
            self.loader.payload = {"layers.0.bar": {}}
            with self.assertRaisesRegex(ValueError, "missing required tensors"):
                self._load(
                    sidecar,
                    key_re=re.compile(r"layers\.(\d+)\.(?:foo|bar)$"),
                    required=("foo",),
                )


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for the TrellisMX sidecar manifest hash reader."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

SRC = (
    Path(__file__).resolve().parents[2]
    / "hyperflare_recipes/recipes/deepseek41/trellismx.py"
)
TREE = ast.parse(SRC.read_text(encoding="utf-8"), filename=str(SRC))
WANTED_FUNCS = {
    "_snapshot_identity",
    "_read_regular_snapshot",
    "_read_manifest_if_present",
    "_hash_regular_file",
    "_compute_manifest_sha256",
}
NODES = [
    node for node in TREE.body
    if (
        isinstance(node, ast.FunctionDef) and node.name in WANTED_FUNCS
    ) or (
        isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "MAX_MANIFEST_BYTES"
                for target in node.targets)
    )
]
assert {node.name for node in NODES if isinstance(node, ast.FunctionDef)} == WANTED_FUNCS
NS = {
    "Path": Path,
    "hashlib": hashlib,
    "os": os,
    "stat": os.stat,
    "ThreadPoolExecutor": ThreadPoolExecutor,
}
# Use the real stat module even when running under -S.
import stat as _stat
NS["stat"] = _stat
exec(compile(ast.Module(body=NODES, type_ignores=[]), str(SRC), "exec"), NS)


def _changed(stat_result, *, size_delta=0, ctime_delta=1):
    return types.SimpleNamespace(
        st_mode=stat_result.st_mode,
        st_dev=stat_result.st_dev,
        st_ino=stat_result.st_ino,
        st_size=stat_result.st_size + size_delta,
        st_mtime_ns=stat_result.st_mtime_ns,
        st_ctime_ns=stat_result.st_ctime_ns + ctime_delta,
    )


class TrellisMxManifestHashTests(unittest.TestCase):
    def test_regular_parent_manifest_precedes_sidecar_and_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sidecar = root / "trellismx_tp2"
            sidecar.mkdir()
            payload = sidecar / "layer-000-rank-0.safetensors"
            payload.write_bytes(b"weights")
            parent_manifest = root / "manifest.json"
            parent_manifest.write_bytes(b'{"parent": true}')
            (sidecar / "manifest.json").write_bytes(b'{"sidecar": true}')
            self.assertEqual(
                NS["_compute_manifest_sha256"](sidecar, [payload]),
                hashlib.sha256(b'{"parent": true}').hexdigest(),
            )
            real_manifest = root / "real-manifest.json"
            real_manifest.write_bytes(b'{"parent": true}')
            link = root / "manifest-link.json"
            link.symlink_to(real_manifest)
            parent_manifest.unlink()
            link.rename(parent_manifest)
            self.assertEqual(
                NS["_compute_manifest_sha256"](sidecar, [payload]),
                hashlib.sha256(b'{"parent": true}').hexdigest(),
            )

    def test_present_fifo_directory_and_dangling_manifest_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sidecar = root / "trellismx_tp2"
            sidecar.mkdir()
            payload = sidecar / "layer-000-rank-0.safetensors"
            payload.write_bytes(b"weights")
            manifest = root / "manifest.json"

            os.mkfifo(manifest)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                NS["_compute_manifest_sha256"](sidecar, [payload])
            manifest.unlink()

            manifest.mkdir()
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                NS["_compute_manifest_sha256"](sidecar, [payload])
            manifest.rmdir()

            manifest.symlink_to(root / "missing.json")
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                NS["_compute_manifest_sha256"](sidecar, [payload])

    def test_missing_manifest_falls_back_to_ordered_file_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sidecar = root / "trellismx_tp2"
            sidecar.mkdir()
            first = sidecar / "layer-000-rank-0.safetensors"
            second = sidecar / "layer-000-rank-1.safetensors"
            first.write_bytes(b"first")
            second.write_bytes(b"second")
            expected = hashlib.sha256(
                f"{first.name}:{hashlib.sha256(b'first').hexdigest()}\n"
                f"{second.name}:{hashlib.sha256(b'second').hexdigest()}\n".encode()
            ).hexdigest()
            self.assertEqual(
                NS["_compute_manifest_sha256"](sidecar, [first, second]), expected
            )
            reversed_digest = NS["_compute_manifest_sha256"](sidecar, [second, first])
            self.assertNotEqual(reversed_digest, expected)

    def test_oversized_and_changed_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sidecar = root / "trellismx_tp2"
            sidecar.mkdir()
            payload = sidecar / "layer-000-rank-0.safetensors"
            payload.write_bytes(b"weights")
            manifest = root / "manifest.json"
            manifest.write_bytes(b"{" + b"x" * 64 + b"}")
            old_limit = NS["MAX_MANIFEST_BYTES"]
            NS["MAX_MANIFEST_BYTES"] = 32
            try:
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    NS["_compute_manifest_sha256"](sidecar, [payload])
            finally:
                NS["MAX_MANIFEST_BYTES"] = old_limit

            manifest.write_bytes(b"{}")
            real_stat = os.stat(manifest)
            with mock.patch.object(os, "fstat", side_effect=[real_stat, _changed(real_stat)]):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    NS["_compute_manifest_sha256"](sidecar, [payload])

    def test_fifo_payload_fails_without_blocking_and_changed_payload_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sidecar = root / "trellismx_tp2"
            sidecar.mkdir()
            fifo = sidecar / "layer-000-rank-0.safetensors"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                NS["_hash_regular_file"](fifo)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                NS["_compute_manifest_sha256"](sidecar, [fifo])

            regular = root / "regular.safetensors"
            regular.write_bytes(b"payload")
            self.assertEqual(
                NS["_hash_regular_file"](regular),
                hashlib.sha256(b"payload").hexdigest(),
            )
            real_stat = os.stat(regular)
            with mock.patch.object(os, "fstat", side_effect=[real_stat, _changed(real_stat)]):
                with self.assertRaisesRegex(ValueError, "changed while hashing"):
                    NS["_hash_regular_file"](regular)

    def test_atomic_path_replacement_during_read_or_hash_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sidecar = root / "trellismx_tp2"
            sidecar.mkdir()
            payload = sidecar / "layer-000-rank-0.safetensors"
            payload.write_bytes(b"payload")
            manifest = root / "manifest.json"
            manifest.write_bytes(b"old-manifest")
            manifest_replacement = root / "new-manifest.json"
            manifest_replacement.write_bytes(b"new-manifest")
            real_read = os.read
            replaced = False

            def replace_manifest_after_first_read(fd, count):
                nonlocal replaced
                chunk = real_read(fd, count)
                if not replaced:
                    os.replace(manifest_replacement, manifest)
                    replaced = True
                return chunk

            with mock.patch.object(
                os, "read", side_effect=replace_manifest_after_first_read
            ):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    NS["_compute_manifest_sha256"](sidecar, [payload])
            self.assertTrue(replaced)

            payload_replacement = root / "new-payload.safetensors"
            payload_replacement.write_bytes(b"replace")  # same 7-byte size
            replaced_payload = False

            def replace_payload_after_first_read(fd, count):
                nonlocal replaced_payload
                chunk = real_read(fd, count)
                if not replaced_payload:
                    os.replace(payload_replacement, payload)
                    replaced_payload = True
                return chunk

            with mock.patch.object(
                os, "read", side_effect=replace_payload_after_first_read
            ):
                with self.assertRaisesRegex(ValueError, "changed while hashing"):
                    NS["_hash_regular_file"](payload)
            self.assertTrue(replaced_payload)


if __name__ == "__main__":
    unittest.main()

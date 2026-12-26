# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for TrellisMX snapshot path identity."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/trellismx.py"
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
        and any(
            isinstance(target, ast.Name) and target.id == "MAX_MANIFEST_BYTES"
            for target in node.targets
        )
    )
]
assert {node.name for node in NODES if isinstance(node, ast.FunctionDef)} == WANTED_FUNCS
NS = {
    "Path": Path,
    "hashlib": hashlib,
    "os": os,
    "stat": stat,
    "ThreadPoolExecutor": ThreadPoolExecutor,
}
exec(compile(ast.Module(body=NODES, type_ignores=[]), str(SRC), "exec"), NS)


class TrellisMxSnapshotPathTests(unittest.TestCase):
    def test_regular_manifest_and_payload_digests_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sidecar = root / "trellismx_tp2"
            sidecar.mkdir()
            payload = sidecar / "layer-000-rank-0.safetensors"
            payload.write_bytes(b"payload")
            manifest = root / "manifest.json"
            manifest.write_bytes(b'{"manifest": true}')
            self.assertEqual(
                NS["_compute_manifest_sha256"](sidecar, [payload]),
                hashlib.sha256(b'{"manifest": true}').hexdigest(),
            )
            manifest.unlink()
            first = hashlib.sha256(b"payload").hexdigest()
            expected = hashlib.sha256(f"{payload.name}:{first}\n".encode()).hexdigest()
            self.assertEqual(NS["_compute_manifest_sha256"](sidecar, [payload]), expected)

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlinks")
    def test_stable_symlink_manifest_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sidecar = root / "trellismx_tp2"
            sidecar.mkdir()
            payload = sidecar / "layer-000-rank-0.safetensors"
            payload.write_bytes(b"payload")
            real_manifest = root / "real-manifest.json"
            real_manifest.write_bytes(b'{"symlink": true}')
            (root / "manifest.json").symlink_to(real_manifest)
            self.assertEqual(
                NS["_compute_manifest_sha256"](sidecar, [payload]),
                hashlib.sha256(b'{"symlink": true}').hexdigest(),
            )

    def test_same_inode_symlink_swap_manifest_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sidecar = root / "trellismx_tp2"
            sidecar.mkdir()
            payload = sidecar / "layer-000-rank-0.safetensors"
            payload.write_bytes(b"payload")
            manifest = root / "manifest.json"
            anchor = root / "manifest.anchor.json"
            manifest.write_bytes(b'{"manifest": true}')
            os.link(manifest, anchor)
            real_read = os.read
            swapped = False

            def swap_after_first_read(fd, count):
                nonlocal swapped
                chunk = real_read(fd, count)
                if not swapped:
                    os.unlink(manifest)
                    os.symlink(anchor.name, manifest)
                    swapped = True
                return chunk

            with mock.patch.object(os, "read", side_effect=swap_after_first_read):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    NS["_compute_manifest_sha256"](sidecar, [payload])
            self.assertTrue(swapped)
            self.assertTrue(manifest.is_symlink())

    def test_same_inode_symlink_swap_payload_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = root / "layer-000-rank-0.safetensors"
            anchor = root / "payload.anchor.safetensors"
            payload.write_bytes(b"payload")
            os.link(payload, anchor)
            real_read = os.read
            swapped = False

            def swap_after_first_read(fd, count):
                nonlocal swapped
                chunk = real_read(fd, count)
                if not swapped:
                    os.unlink(payload)
                    os.symlink(anchor.name, payload)
                    swapped = True
                return chunk

            with mock.patch.object(os, "read", side_effect=swap_after_first_read):
                with self.assertRaisesRegex(ValueError, "changed while hashing"):
                    NS["_hash_regular_file"](payload)
            self.assertTrue(swapped)
            self.assertTrue(payload.is_symlink())

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlinks")
    def test_symlink_retarget_during_hash_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_a = root / "a.safetensors"
            target_b = root / "b.safetensors"
            target_a.write_bytes(b"payloadA")
            target_b.write_bytes(b"payloadB")
            payload = root / "layer-000-rank-0.safetensors"
            payload.symlink_to(target_a)
            real_read = os.read
            retargeted = False

            def retarget_after_first_read(fd, count):
                nonlocal retargeted
                chunk = real_read(fd, count)
                if not retargeted:
                    os.unlink(payload)
                    os.symlink(target_b, payload)
                    retargeted = True
                return chunk

            with mock.patch.object(
                os, "read", side_effect=retarget_after_first_read
            ):
                with self.assertRaisesRegex(ValueError, "changed while hashing"):
                    NS["_hash_regular_file"](payload)
            self.assertTrue(retargeted)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFOs")
    def test_fifo_payload_is_rejected_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            payload = Path(tmp) / "layer-000-rank-0.safetensors"
            os.mkfifo(payload)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                NS["_hash_regular_file"](payload)


if __name__ == "__main__":
    unittest.main()

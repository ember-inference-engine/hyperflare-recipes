# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only tests for fail-closed staged export cache artifact checks."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_pre_export_suite.py"


def _setup(root: Path):
    kernel_cache = root / "kernel_cache"
    preparation = kernel_cache / "b12x/preparation"
    preparation.mkdir(parents=True)
    (preparation / "ok.json").write_text("{}")
    config = root / "export.toml"
    keys = ("kernel_cache", "core_cache", "hub_cache", "export_staging", "prefix_cache")
    config.write_text(
        '[preparation]\nautotune_effort="default"\n[paths]\n'
        + "".join(f'{key}="{root / key}"\n' for key in keys)
    )
    argv = root / "argv.json"
    tokens = ["ignition", "export", "org/model", "--config", str(config)]
    argv.write_text(json.dumps(tokens))
    return config, argv, preparation


def _add_core(root: Path, *, ref_text: str = "r1", carrier_bytes: bytes = b"weights"):
    cache = root / "core_cache"
    (cache / "refs").mkdir(parents=True, exist_ok=True)
    (cache / "refs/org_2Fmodel").write_text(ref_text)
    carrier = cache / "models/org_2Fmodel/r1/model.safetensors"
    carrier.parent.mkdir(parents=True, exist_ok=True)
    carrier.write_bytes(carrier_bytes)
    return cache, carrier


def _run(root: Path, config: Path, argv: Path, *extra: str):
    proc = subprocess.run(
        [
            sys.executable,
            SCRIPT_PATH,
            "--argv",
            argv,
            "--export-toml",
            config,
            "--run-dir",
            root,
            "--check-caches",
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    report = json.loads(proc.stdout)
    if proc.returncode != report["exit_code"]:
        raise AssertionError((proc.returncode, report, proc.stderr))
    return report, report["gates"]["export_inputs"]


class CacheArtifactTests(unittest.TestCase):
    def test_regular_cache_passes_with_ref_and_carrier(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, argv, preparation = _setup(root)
            db = preparation / "key.progress.sqlite3"
            db.write_bytes(b"db")
            db.with_name(db.name + "-wal").write_bytes(b"wal")
            db.with_name(db.name + "-shm").write_bytes(b"shm")
            cache, carrier = _add_core(root, carrier_bytes=b"data")
            report, evidence = _run(root, config, argv, "--cache-model", "org/model")
            self.assertEqual(report["exit_code"], 0, report)
            self.assertEqual(evidence["status"], "pass", evidence)
            self.assertEqual(evidence["caches"]["ref"], "r1")
            self.assertEqual(evidence["caches"]["core_root"], str(cache))
            self.assertTrue(evidence["caches"]["kernel_artifacts_present"])
            self.assertTrue(carrier.is_file())

    def test_non_regular_and_symlink_preparation_artifacts_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            outside = base / "outside.json"
            outside.write_text("{}")
            for name, make, issue in (
                ("fifo.json", lambda p: os.mkfifo(p), "non-regular kernel preparation artifact"),
                ("key.progress.sqlite3", lambda p: os.mkfifo(p), "non-regular kernel preparation artifact"),
                ("dir.json", lambda p: p.mkdir(), "non-regular kernel preparation artifact"),
                ("link.json", lambda p: p.symlink_to(outside), "unexpected symlink in kernel preparation cache"),
                (
                    "linked.progress.sqlite3",
                    lambda p: p.symlink_to(outside),
                    "unexpected symlink in kernel preparation cache",
                ),
            ):
                root = base / name.replace(".", "_")
                root.mkdir()
                config, argv, preparation = _setup(root)
                make(preparation / name)
                report, evidence = _run(root, config, argv)
                self.assertEqual(report["exit_code"], 1, (name, evidence))
                self.assertEqual(evidence["status"], "fail", (name, evidence))
                self.assertIn(issue, str(evidence["issues"]), name)

    def test_preparation_root_must_not_be_symlinked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, argv, preparation = _setup(root)
            real = root / "real_preparation"
            preparation.rename(real)
            preparation.symlink_to(real, target_is_directory=True)
            report, evidence = _run(root, config, argv)
            self.assertEqual(report["exit_code"], 2, evidence)
            self.assertEqual(evidence["status"], "invalid", evidence)
            self.assertIn("without symlinks", str(evidence["issues"]))

    def test_symlinked_and_non_regular_wal_shm_companions_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            outside = base / "outside"
            outside.write_bytes(b"companion")
            for label, wal_make, shm_make in (
                ("symlink-wal", lambda p: p.symlink_to(outside), None),
                (
                    "symlink-pair",
                    lambda p: p.symlink_to(outside),
                    lambda p: p.symlink_to(outside),
                ),
                ("fifo-wal", lambda p: os.mkfifo(p), lambda p: p.write_bytes(b"shm")),
            ):
                root = base / label
                root.mkdir()
                config, argv, preparation = _setup(root)
                db = preparation / "key.progress.sqlite3"
                db.write_bytes(b"db")
                wal = db.with_name(db.name + "-wal")
                shm = db.with_name(db.name + "-shm")
                wal_make(wal)
                if shm_make is not None:
                    shm_make(shm)
                report, evidence = _run(root, config, argv)
                self.assertEqual(report["exit_code"], 1, (label, evidence))
                self.assertIn("WAL/SHM", str(evidence["issues"]), label)

    def test_core_ref_symlink_fifo_and_symlinked_parent_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            outside = base / "external_ref"
            outside.write_text("r1")
            root = base / "leaf"
            root.mkdir()
            config, argv, _ = _setup(root)
            cache, _ = _add_core(root)
            ref = cache / "refs/org_2Fmodel"
            ref.unlink()
            ref.symlink_to(outside)
            report, evidence = _run(root, config, argv, "--cache-model", "org/model")
            self.assertEqual(report["exit_code"], 2, evidence)
            self.assertIn("symlinks", str(evidence["issues"]))

            root = base / "fifo"
            root.mkdir()
            config, argv, _ = _setup(root)
            cache, _ = _add_core(root)
            ref = cache / "refs/org_2Fmodel"
            ref.unlink()
            os.mkfifo(ref)
            report, evidence = _run(root, config, argv, "--cache-model", "org/model")
            self.assertEqual(report["exit_code"], 2, evidence)
            self.assertIn("regular file", str(evidence["issues"]))

            root = base / "parent"
            root.mkdir()
            config, argv, _ = _setup(root)
            cache, _ = _add_core(root)
            external_refs = base / "external_refs"
            external_refs.mkdir()
            (external_refs / "org_2Fmodel").write_text("r1")
            (cache / "refs/org_2Fmodel").unlink()
            (cache / "refs").rmdir()
            (cache / "refs").symlink_to(external_refs, target_is_directory=True)
            report, evidence = _run(root, config, argv, "--cache-model", "org/model")
            self.assertEqual(report["exit_code"], 2, evidence)
            self.assertIn("symlinks", str(evidence["issues"]))

    def test_core_graph_subsets_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "root"
            root.mkdir()
            config, argv, _ = _setup(root)
            tokens = json.loads(argv.read_text())
            tokens.append("--graph-allow-list=g1")
            argv.write_text(json.dumps(tokens))
            external = base / "external_cache"
            (external / "refs").mkdir(parents=True)
            (external / "refs/org_2Fmodel").write_text("r1")
            carrier = external / "models/org_2Fmodel/r1/model.safetensors"
            carrier.parent.mkdir(parents=True)
            carrier.write_bytes(b"weights")
            (root / "core_cache").mkdir()
            (root / "core_cache/graph-subsets").symlink_to(external, target_is_directory=True)
            report, evidence = _run(root, config, argv, "--cache-model", "org/model")
            self.assertEqual(report["exit_code"], 2, evidence)
            self.assertEqual(evidence["status"], "invalid", evidence)
            self.assertIn("symlinks", str(evidence["issues"]))

    def test_core_carrier_symlink_and_non_regular_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            outside = base / "external_weights"
            outside.write_bytes(b"weights")
            for label, replace in (
                ("leaf-symlink", lambda carrier: carrier.symlink_to(outside)),
                ("leaf-fifo", lambda carrier: os.mkfifo(carrier)),
            ):
                root = base / label
                root.mkdir()
                config, argv, _ = _setup(root)
                _, carrier = _add_core(root)
                carrier.unlink()
                if label == "leaf-symlink":
                    carrier.symlink_to(outside)
                else:
                    os.mkfifo(carrier)
                report, evidence = _run(root, config, argv, "--cache-model", "org/model")
                self.assertEqual(report["exit_code"], 1, (label, evidence))
                self.assertIn("without symlinks", str(evidence["issues"]), label)

            root = base / "parent-symlink"
            root.mkdir()
            config, argv, _ = _setup(root)
            cache, carrier = _add_core(root)
            external_ref_dir = base / "external_r1"
            external_ref_dir.mkdir()
            (external_ref_dir / "model.safetensors").write_bytes(b"weights")
            carrier.unlink()
            carrier.parent.rmdir()
            carrier.parent.symlink_to(external_ref_dir, target_is_directory=True)
            report, evidence = _run(root, config, argv, "--cache-model", "org/model")
            self.assertEqual(report["exit_code"], 1, evidence)
            self.assertIn("carrier must be a regular file without symlinks", str(evidence["issues"]))


if __name__ == "__main__":
    unittest.main()

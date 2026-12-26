# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU tests for package path identity across the seam smoke stages."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_seam_smoke.py"
_SPEC = importlib.util.spec_from_file_location("_deepseek41_seam_identity_test", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
seam = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = seam
_SPEC.loader.exec_module(seam)

PUBLISHER = {
    "namespace": "example",
    "public_key": list(range(32)),
}
IDENTITY = {
    "namespace": "example",
    "key_fingerprint": seam.hashlib.sha256(bytes(range(32))).hexdigest(),
}


class SeamPackageIdentityTests(unittest.TestCase):
    def test_stable_regular_and_directory_packages_keep_their_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "model.safetensors"
            package.write_bytes(b"stable package")
            identity = seam._package_identity(package)
            seam._check_package_identity(package, identity, "stable regular")

            directory = root / "package-dir"
            directory.mkdir()
            (directory / "model.safetensors").write_bytes(b"stable directory package")
            directory_identity = seam._package_identity(directory)
            seam._check_package_identity(directory, directory_identity, "stable directory")

    def test_replacement_removal_and_same_inode_symlink_swap_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "model.safetensors"
            package.write_bytes(b"original")
            identity = seam._package_identity(package)
            replacement = root / "replacement.safetensors"
            replacement.write_bytes(b"replacement")
            os.replace(replacement, package)
            with self.assertRaisesRegex(ValueError, "package path changed"):
                seam._check_package_identity(package, identity, "after replace")

            package.write_bytes(b"same inode")
            identity = seam._package_identity(package)
            hardlink = root / "hardlink.safetensors"
            os.link(package, hardlink)
            package.unlink()
            package.symlink_to(hardlink)
            with self.assertRaisesRegex(ValueError, "changed"):
                seam._check_package_identity(package, identity, "after symlink swap")

            package.unlink()
            with self.assertRaisesRegex(ValueError, "changed"):
                seam._check_package_identity(package, identity, "after removal")

    def test_directory_primary_entry_swap_and_directory_replacement_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "package"
            package.mkdir()
            primary = package / "model.safetensors"
            primary.write_bytes(b"original")
            identity = seam._package_identity(package)
            replacement = root / "new.safetensors"
            replacement.write_bytes(b"new bytes")
            os.replace(replacement, primary)
            with self.assertRaisesRegex(ValueError, "package path changed"):
                seam._check_package_identity(package, identity, "after primary replace")

            new_package = root / "new-package"
            new_package.mkdir()
            (new_package / "model.safetensors").write_bytes(b"original")
            os.rename(package, root / "old-package")
            os.rename(new_package, package)
            with self.assertRaisesRegex(ValueError, "package path changed"):
                seam._check_package_identity(package, identity, "after directory replace")

    def test_run_ember_rejects_package_swap_after_inspect_before_serve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = json.dumps({
                "__metadata__": {"format": "flare-payload"},
                "flare.manifest": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
                "flare.locations": {"dtype": "U8", "shape": [1], "data_offsets": [1, 2]},
            }).encode("utf-8")
            minimal_st = len(header).to_bytes(8, "little") + header + b"\x00\x00"
            package = root / "model.safetensors"
            package.write_bytes(minimal_st)
            replacement = root / "package-b.safetensors"
            replacement.write_bytes(len(header).to_bytes(8, "little") + header + b"\x01\x01")
            identity = seam._package_identity(package)
            stages: dict[str, object] = {}
            serve_calls: list[object] = []

            def fake_command(command, stage_map, name, deadline):
                stage_map[name] = {"ok": True}
                return json.dumps(dict(IDENTITY, content_id="a" * 64))

            def fake_inspect(doc, shadow_experts, expected, model_id):
                os.replace(replacement, package)
                return "deepseek-v4.1-flash", {"ep_world_size": 4}

            with mock.patch.object(seam, "_command", side_effect=fake_command), \
                    mock.patch.object(seam, "_inspect", side_effect=fake_inspect), \
                    mock.patch.object(seam, "_audit_inspected_catalog", return_value={"status": "pass", "issues": []}), \
                    mock.patch.object(seam, "_serve", side_effect=lambda *args, **kwargs: serve_calls.append(args)):
                with self.assertRaisesRegex(ValueError, "changed before Ember serve"):
                    seam._run_ember(
                        "ember", package, PUBLISHER, IDENTITY, "0,1", stages,
                        time.monotonic() + 30, 0, {}, seam.DEFAULT_MODEL_ID,
                        package_identity=identity,
                    )
            self.assertEqual(serve_calls, [])
            self.assertNotIn("serve", stages)

    def test_run_ember_rejects_package_swap_during_inspect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = json.dumps({
                "__metadata__": {"format": "flare-payload"},
                "flare.manifest": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
                "flare.locations": {"dtype": "U8", "shape": [1], "data_offsets": [1, 2]},
            }).encode("utf-8")
            minimal_st = len(header).to_bytes(8, "little") + header + b"\x00\x00"
            package = root / "model.safetensors"
            package.write_bytes(minimal_st)
            replacement = root / "package-b.safetensors"
            replacement.write_bytes(len(header).to_bytes(8, "little") + header + b"\x01\x01")
            identity = seam._package_identity(package)
            stages: dict[str, object] = {}

            def fake_command(command, stage_map, name, deadline):
                stage_map[name] = {"ok": True}
                os.replace(replacement, package)
                return json.dumps(dict(IDENTITY, content_id="a" * 64))

            with mock.patch.object(seam, "_command", side_effect=fake_command), \
                    mock.patch.object(seam, "_serve", side_effect=AssertionError("serve must not run")):
                with self.assertRaisesRegex(ValueError, "changed after Ember inspect"):
                    seam._run_ember(
                        "ember", package, PUBLISHER, IDENTITY, "0,1", stages,
                        time.monotonic() + 30, 0, {}, seam.DEFAULT_MODEL_ID,
                        package_identity=identity,
                    )
            self.assertNotIn("serve", stages)

    def test_run_seam_smoke_rejects_swap_during_ember_stages_and_preserves_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            root.mkdir()
            header = json.dumps({
                "__metadata__": {"format": "flare-payload"},
                "flare.manifest": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
                "flare.locations": {"dtype": "U8", "shape": [1], "data_offsets": [1, 2]},
            }).encode("utf-8")
            minimal_st = len(header).to_bytes(8, "little") + header + b"\x00\x00"
            package = root / "model.safetensors"
            package.write_bytes(minimal_st)
            replacement = root / "package-b.safetensors"
            replacement.write_bytes(len(header).to_bytes(8, "little") + header + b"\x01\x01")
            publisher = root / "publisher.json"
            publisher.write_text(json.dumps(PUBLISHER), encoding="utf-8")

            def swap_during_ember(*args, **kwargs):
                os.replace(replacement, package)

            with mock.patch.object(seam, "_check_package_container", return_value={"ok": True, "issues": []}), \
                    mock.patch.object(seam, "_run_ember", side_effect=swap_during_ember):
                report = seam.run_seam_smoke(
                    workdir=root, package=package, ember="ember", publisher=publisher, gpus="0,1",
                )
            self.assertFalse(report["ok"])
            self.assertFalse(report["live_seam_ran"])
            self.assertTrue(any("package path changed after Ember stages" in issue for issue in report["issues"]),
                            report["issues"])

            stable_replacement = root / "package-stable.safetensors"
            stable_replacement.write_bytes(len(header).to_bytes(8, "little") + header + b"\x02\x02")
            link = root / "link.safetensors"
            link.symlink_to(stable_replacement)
            with mock.patch.object(seam, "_check_package_container", return_value={"ok": True, "issues": []}), \
                    mock.patch.object(seam, "_run_ember", return_value=None):
                report = seam.run_seam_smoke(
                    workdir=root, package=link, ember="ember", publisher=publisher, gpus="0,1",
                )
            self.assertTrue(report["ok"], report["issues"])
            self.assertIs(report["live_seam_ran"], True)
            self.assertEqual(report["package"], str(stable_replacement.resolve()))


if __name__ == "__main__":
    unittest.main()

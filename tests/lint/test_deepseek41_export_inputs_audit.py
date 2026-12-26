# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only regression coverage for export-kit staging tree auditing."""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import tempfile
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "export_inputs_audit.py"

_SPEC = importlib.util.spec_from_file_location("_deepseek41_export_inputs_audit_test", MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
audit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(audit)


def _options(forwards: Path, manifest: Path) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        selector=None,
        selector_sha256=None,
        export_toml=None,
        run_dir=None,
        kernel_cache_source=None,
        core_cache_source=None,
        check_caches=False,
        cache_model=None,
        expected_cache_ref=None,
        forwards=forwards,
        forward_manifest=manifest,
    )


class ExportInputsAuditTests(unittest.TestCase):
    def _staged_root(self, root: Path):
        forwards = root / "forwards"
        forwards.mkdir()
        blob = forwards / "a.bin"
        blob.write_bytes(b"forward")
        manifest = root / "hashes"
        manifest.write_text(f"{hashlib.sha256(blob.read_bytes()).hexdigest()}  a.bin\n")
        return forwards, manifest

    def test_valid_forward_root_still_passes_with_guards_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            forwards, manifest = self._staged_root(Path(tmp))
            (forwards / "guards").mkdir()
            report = audit.audit_inputs(
                [("export", ["ignition", "export", "org/model"])],
                _options(forwards, manifest),
            )
            self.assertEqual(report["status"], "pass", report)
            self.assertEqual(report["forwards"]["count"], 1)
            self.assertTrue(report["forwards"]["has_guards"])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFOs")
    def test_non_regular_staging_artifact_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            forwards, manifest = self._staged_root(Path(tmp))
            os.mkfifo(forwards / "pipe")
            report = audit.audit_inputs(
                [("export", ["ignition", "export", "org/model"])],
                _options(forwards, manifest),
            )
            self.assertEqual(report["status"], "fail", report)
            self.assertTrue(
                any("non-regular staging artifact" in issue and "pipe" in issue for issue in report["issues"]),
                report["issues"],
            )


if __name__ == "__main__":
    unittest.main()

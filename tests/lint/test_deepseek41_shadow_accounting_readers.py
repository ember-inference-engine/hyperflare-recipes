# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib bounds and malformed-input tests for checkpoint metadata readers."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module_direct(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_shadow_accounting():
    saved = {
        key: value
        for key, value in sys.modules.items()
        if key == "hyperflare_recipes" or key.startswith("hyperflare_recipes.")
    }

    pkg_root = types.ModuleType("hyperflare_recipes")
    pkg_root.__path__ = [str(REPO_ROOT / "hyperflare_recipes")]
    pkg_comp = types.ModuleType("hyperflare_recipes.components")
    pkg_comp.__path__ = [str(REPO_ROOT / "hyperflare_recipes/components")]
    pkg_rec = types.ModuleType("hyperflare_recipes.recipes")
    pkg_rec.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes")]
    pkg_ds41 = types.ModuleType("hyperflare_recipes.recipes.deepseek41")
    pkg_ds41.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes/deepseek41")]
    fake_params = types.ModuleType("hyperflare_recipes.parameters")
    fake_params.mxfp8_packed_bytes = lambda r, c: r * c + 2 * (r * c // 32)

    sys.modules["hyperflare_recipes"] = pkg_root
    sys.modules["hyperflare_recipes.parameters"] = fake_params
    sys.modules["hyperflare_recipes.components"] = pkg_comp
    sys.modules["hyperflare_recipes.recipes"] = pkg_rec
    sys.modules["hyperflare_recipes.recipes.deepseek41"] = pkg_ds41

    try:
        _load_module_direct(
            "hyperflare_recipes.components.shadow_csf",
            REPO_ROOT / "hyperflare_recipes/components/shadow_csf.py",
        )
        _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.config",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/config.py",
        )
        return _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.shadow_accounting",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/shadow_accounting.py",
        )
    finally:
        for key in list(sys.modules):
            if key == "hyperflare_recipes" or key.startswith("hyperflare_recipes."):
                sys.modules.pop(key, None)
        sys.modules.update(saved)


class ShadowAccountingReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.accounting = _load_shadow_accounting()

    def test_nested_metadata_json_raises_value_error(self) -> None:
        deep = "[" * 10000 + "]" * 10000
        for raw in (deep, deep.encode("utf-8")):
            with self.subTest(kind=type(raw).__name__), self.assertRaisesRegex(
                ValueError, "nested too deeply"
            ):
                self.accounting.parse_metadata_json_strict(raw)

    def test_metadata_reader_enforces_size_bound(self) -> None:
        old_bound = self.accounting.MAX_METADATA_JSON_BYTES
        self.accounting.MAX_METADATA_JSON_BYTES = 32
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.safetensors.index.json"
                path.write_text(json.dumps({"weight_map": {"a": "b", "c": "d"}}), encoding="utf-8")
                self.assertGreater(path.stat().st_size, 32)
                with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                    self.accounting.read_metadata_mapping_strict(path)
        finally:
            self.accounting.MAX_METADATA_JSON_BYTES = old_bound

    def test_metadata_reader_rejects_non_regular_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "manifest.json"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "regular file"):
                self.accounting.read_metadata_mapping_strict(fifo)

    def test_metadata_reader_rejects_file_changed_while_reading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text('{"shards":[]}', encoding="utf-8")
            real_fstat = os.fstat
            calls = 0

            def fake_fstat(fd):
                nonlocal calls
                calls += 1
                current = real_fstat(fd)
                changed = calls == 2
                return SimpleNamespace(
                    st_mode=current.st_mode,
                    st_size=current.st_size,
                    st_mtime_ns=current.st_mtime_ns + (1 if changed else 0),
                    st_ino=current.st_ino,
                )

            old_fstat = self.accounting.os.fstat
            self.accounting.os.fstat = fake_fstat
            try:
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.accounting.read_metadata_mapping_strict(path)
                self.assertEqual(calls, 2)
            finally:
                self.accounting.os.fstat = old_fstat

    def test_metadata_reader_preserves_strict_json_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text('{"shards":[{"file":"part-0.safetensors"}]}', encoding="utf-8")
            self.assertEqual(
                dict(self.accounting.read_metadata_mapping_strict(path)),
                {"shards": [{"file": "part-0.safetensors"}]},
            )
            for text, message in (
                ('{"a":1,"a":2}', "duplicate JSON key"),
                ('{"a":1e999}', "non-finite JSON number"),
                ("{", "malformed checkpoint metadata JSON"),
            ):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                    self.accounting.read_metadata_mapping_strict(path)
            path.write_bytes(b"\xff")
            with self.assertRaisesRegex(ValueError, "invalid UTF-8"):
                self.accounting.read_metadata_mapping_strict(path)

    def test_strict_checkpoint_inspector_reports_nested_manifest_as_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            container = Path(tmp) / "container"
            (container / "metadata").mkdir(parents=True)
            (container / "tensors").mkdir()
            deep = "[" * 10000 + "]" * 10000
            (container / "manifest.json").write_text(deep, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nested too deeply"):
                self.accounting.inspect_checkpoint_csf_shadow_metadata_strict(
                    container / "metadata", text=self.accounting.TEXT_GEOMETRY
                )
            self.assertIsNone(
                self.accounting.inspect_checkpoint_csf_shadow_metadata(
                    container / "metadata", text=self.accounting.TEXT_GEOMETRY
                )
            )


if __name__ == "__main__":
    unittest.main()

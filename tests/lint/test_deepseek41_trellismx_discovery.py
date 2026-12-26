# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for fail-closed TrellisMX sidecar directory discovery."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_trellismx_module():
    saved = {}
    keys = (
        "torch",
        "safetensors",
        "hyperflare_recipes",
        "hyperflare_recipes.components",
        "hyperflare_recipes.components.tiered_moe_offload",
        "ignition",
        "ignition.preparation",
        "ignition.preparation.persistent",
        "ignition.preparation.tensor_metadata",
    )
    for key in keys:
        saved[key] = sys.modules.get(key)

    class _SafeOpen:
        def __init__(self, path):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def metadata(self):
            return {"tp_size": "2"}

    fake_torch = types.ModuleType("torch")
    fake_safetensors = types.ModuleType("safetensors")
    fake_safetensors.safe_open = lambda path, **kwargs: _SafeOpen(path)
    pkg_root = types.ModuleType("hyperflare_recipes")
    pkg_root.__path__ = [str(REPO_ROOT / "hyperflare_recipes")]
    pkg_components = types.ModuleType("hyperflare_recipes.components")
    pkg_components.__path__ = [str(REPO_ROOT / "hyperflare_recipes/components")]
    offload = types.ModuleType("hyperflare_recipes.components.tiered_moe_offload")
    for name in (
        "TRELLIS_RATE_CODE",
        "layer_transient_scope",
        "normalize_trellis_rate_set",
        "pack_trellismx_lcm_atoms",
        "persist_p8_runtime_fields",
        "trellismx_lcm_atom_bytes",
    ):
        setattr(offload, name, (lambda *args, **kwargs: None) if name != "TRELLIS_RATE_CODE" else 0)
    fake_ignition = types.ModuleType("ignition")
    fake_preparation = types.ModuleType("ignition.preparation")
    fake_persistent = types.ModuleType("ignition.preparation.persistent")
    fake_persistent.persistent_copy = lambda *args, **kwargs: None
    fake_metadata = types.ModuleType("ignition.preparation.tensor_metadata")
    fake_metadata.record_numeric_tensor = lambda *args, **kwargs: None

    sys.modules["torch"] = fake_torch
    sys.modules["safetensors"] = fake_safetensors
    sys.modules["hyperflare_recipes"] = pkg_root
    sys.modules["hyperflare_recipes.components"] = pkg_components
    sys.modules["hyperflare_recipes.components.tiered_moe_offload"] = offload
    sys.modules["ignition"] = fake_ignition
    sys.modules["ignition.preparation"] = fake_preparation
    sys.modules["ignition.preparation.persistent"] = fake_persistent
    sys.modules["ignition.preparation.tensor_metadata"] = fake_metadata
    try:
        spec = importlib.util.spec_from_file_location(
            "_b8_120_trellismx_test",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/trellismx.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for key, previous in saved.items():
            if previous is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = previous


trellismx = _load_trellismx_module()


def _write_tp2_sidecars(root: Path, num_layers: int = 1) -> Path:
    folder = root / "trellismx_tp2"
    folder.mkdir()
    for layer in range(num_layers):
        for rank in range(2):
            (folder / f"layer-{layer:03d}-rank-{rank}.safetensors").write_bytes(b"sidecar-bytes")
    return folder


class TrellismxDiscoveryTests(unittest.TestCase):
    def test_absent_candidates_return_none_and_fallback_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(trellismx.resolve_trellismx_source(root, num_layers=1))
            self.assertIsNone(trellismx.resolve_trellismx_source(root, world_size=4, num_layers=1))
            _write_tp2_sidecars(root)
            source = trellismx.resolve_trellismx_source(root, world_size=4, num_layers=1)
            self.assertIsNotNone(source)
            self.assertEqual(source.source_tp_size, 2)
            self.assertEqual(source.target_world_size, 4)

    def test_present_non_directory_candidates_fail_closed_instead_of_fallback(self) -> None:
        for kind in ("file", "fifo", "dangling", "loop"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_tp2_sidecars(root)
                candidate = root / "trellismx_tp4"
                if kind == "file":
                    candidate.write_bytes(b"not a directory")
                elif kind == "fifo":
                    os.mkfifo(candidate)
                elif kind == "dangling":
                    candidate.symlink_to(root / "missing-sidecar-dir")
                else:
                    other = root / "loop-peer"
                    candidate.symlink_to(other)
                    other.symlink_to(candidate)
                with self.assertRaisesRegex(ValueError, "TrellisMX sidecar"):
                    trellismx.resolve_trellismx_source(root, world_size=4, num_layers=1)

    def test_symlink_to_directory_candidate_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real-tp2"
            real.mkdir()
            for rank in range(2):
                (real / f"layer-000-rank-{rank}.safetensors").write_bytes(b"sidecar-bytes")
            (root / "trellismx_tp2").symlink_to(real)
            source = trellismx.resolve_trellismx_source(root, world_size=2, num_layers=1)
            self.assertIsNotNone(source)
            self.assertEqual(source.source_tp_size, 2)

    def test_present_non_regular_sidecar_fails_closed_and_absent_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = _write_tp2_sidecars(root)
            missing = folder / "layer-000-rank-1.safetensors"
            missing.unlink()
            with self.assertRaisesRegex(ValueError, "is incomplete"):
                trellismx.resolve_trellismx_source(root, world_size=2, num_layers=1)
            os.mkfifo(missing)
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                trellismx.resolve_trellismx_source(root, world_size=2, num_layers=1)
            missing.unlink()
            missing.symlink_to(root / "missing-sidecar-file")
            with self.assertRaisesRegex(ValueError, "TrellisMX sidecar file"):
                trellismx.resolve_trellismx_source(root, world_size=2, num_layers=1)


if __name__ == "__main__":
    unittest.main()

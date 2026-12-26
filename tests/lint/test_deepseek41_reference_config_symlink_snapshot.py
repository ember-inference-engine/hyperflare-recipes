# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for reference config path-identity checks."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/reference_checkpoint.py"


class FakeCheckpointError(Exception):
    pass


def _module(name: str, path: Path | None = None) -> types.ModuleType:
    module = types.ModuleType(name)
    if path is not None:
        module.__path__ = [str(path)]
    return module


class ReferenceConfigSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        names = (
            "numpy",
            "torch",
            "safetensors",
            "ignition",
            "ignition.preparation",
            "ignition.preparation.checkpoint",
            "deepinfer",
            "deepinfer.hugging_face",
            "deepinfer.hugging_face.config",
            "hyperflare_recipes",
            "hyperflare_recipes.recipes",
            "hyperflare_recipes.recipes.deepseek41",
            "hyperflare_recipes.recipes.deepseek41.config",
            "hyperflare_recipes.recipes.deepseek41.reference_checkpoint",
        )
        cls._saved = {name: sys.modules.get(name) for name in names}
        for name in names:
            sys.modules.pop(name, None)

        numpy = _module("numpy")
        torch = _module("torch")
        safetensors = _module("safetensors")
        safetensors.safe_open = lambda *args, **kwargs: None
        ignition = _module("ignition")
        ignition_preparation = _module("ignition.preparation")
        ignition_checkpoint = _module("ignition.preparation.checkpoint")
        ignition_checkpoint.CheckpointError = FakeCheckpointError
        ignition_checkpoint.inspect_indexed_checkpoint = lambda snapshot: snapshot

        class FakeModelConfig:
            def __init__(self, raw):
                self.quantization = raw.get("quantization", {})

            @classmethod
            def from_dict(cls, raw):
                return cls(raw)

        config = _module("hyperflare_recipes.recipes.deepseek41.config")
        config.ModelConfig = FakeModelConfig
        deepinfer = _module("deepinfer")
        hugging_face = _module("deepinfer.hugging_face")
        deepinfer_config = _module("deepinfer.hugging_face.config")
        deepinfer_config.model_config_from_dict = lambda raw, hf_dir=None: {
            "raw": raw,
            "hf_dir": hf_dir,
        }
        root = _module("hyperflare_recipes", REPO_ROOT / "hyperflare_recipes")
        recipes = _module("hyperflare_recipes.recipes", REPO_ROOT / "hyperflare_recipes/recipes")
        deepseek41 = _module(
            "hyperflare_recipes.recipes.deepseek41",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41",
        )

        for name, module in (
            ("numpy", numpy),
            ("torch", torch),
            ("safetensors", safetensors),
            ("ignition", ignition),
            ("ignition.preparation", ignition_preparation),
            ("ignition.preparation.checkpoint", ignition_checkpoint),
            ("deepinfer", deepinfer),
            ("deepinfer.hugging_face", hugging_face),
            ("deepinfer.hugging_face.config", deepinfer_config),
            ("hyperflare_recipes", root),
            ("hyperflare_recipes.recipes", recipes),
            ("hyperflare_recipes.recipes.deepseek41", deepseek41),
            ("hyperflare_recipes.recipes.deepseek41.config", config),
        ):
            sys.modules[name] = module

        spec = importlib.util.spec_from_file_location(
            "hyperflare_recipes.recipes.deepseek41.reference_checkpoint",
            MODULE_PATH,
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        cls.module = module

    @classmethod
    def tearDownClass(cls) -> None:
        for name, old in cls._saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old

    def test_regular_config_and_model_config_use_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(
                '{"num_hidden_layers": 40, "quantization": {"quant_method": "mxfp4_csf"}}',
                encoding="utf-8",
            )
            self.assertEqual(
                self.module._read_reference_config(path),
                {
                    "num_hidden_layers": 40,
                    "quantization": {"quant_method": "mxfp4_csf"},
                },
            )
            checkpoint = object.__new__(self.module.ReferenceCheckpoint)
            checkpoint.source = types.SimpleNamespace(metadata_path=Path(directory))
            checkpoint.compressed_scales = frozenset()
            result = checkpoint.model_config()
            self.assertEqual(result["hf_dir"], Path(directory))
            self.assertEqual(result["raw"]["quantization_config"]["quant_method"], "fp8")

    @unittest.skipUnless(
        hasattr(os, "symlink") and hasattr(os, "O_NOFOLLOW"),
        "requires symlinks and O_NOFOLLOW",
    )
    def test_symlink_config_input_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "config.json"
            target.write_text('{"a": 1}', encoding="utf-8")
            link = Path(directory) / "config-link.json"
            link.symlink_to(target)
            with self.assertRaises(FakeCheckpointError):
                self.module._read_reference_config(link)

    def test_post_read_symlink_swap_to_same_inode_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            anchor = Path(directory) / "config.anchor.json"
            path.write_text('{"a": 1}', encoding="utf-8")
            os.link(path, anchor)
            real_read = self.module.os.read
            swapped = False

            def swap_after_first_read(fd, count):
                nonlocal swapped
                chunk = real_read(fd, count)
                if not swapped:
                    os.unlink(path)
                    os.symlink(anchor.name, path)
                    swapped = True
                return chunk

            with mock.patch.object(
                self.module.os, "read", side_effect=swap_after_first_read
            ):
                with self.assertRaises(FakeCheckpointError) as raised:
                    self.module._read_reference_config(path)
            self.assertTrue(swapped)
            self.assertTrue(path.is_symlink())
            self.assertIn("changed while reading", str(raised.exception))

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFOs")
    def test_fifo_is_rejected_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.fifo"
            os.mkfifo(path)
            with self.assertRaises(FakeCheckpointError) as raised:
                self.module._read_reference_config(path)
            self.assertIn("not a regular file", str(raised.exception))

    def test_duplicate_and_nonfinite_json_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for payload in (b'{"a": 1, "a": 2}', b'{"value": NaN}', b'[1, 2]'):
                with self.subTest(payload=payload):
                    path.write_bytes(payload)
                    with self.assertRaises(FakeCheckpointError):
                        self.module._read_reference_config(path)


if __name__ == "__main__":
    unittest.main()

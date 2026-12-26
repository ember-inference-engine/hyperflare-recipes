# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for the reference checkpoint config snapshot reader."""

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


def _package(name: str, path: Path) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    return module


def _load_reference_module():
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
    saved = {name: sys.modules.get(name) for name in names}
    for name in names:
        sys.modules.pop(name, None)

    numpy = types.ModuleType("numpy")
    torch = types.ModuleType("torch")
    safetensors = types.ModuleType("safetensors")
    safetensors.safe_open = lambda *args, **kwargs: None
    ignition = types.ModuleType("ignition")
    ignition_preparation = types.ModuleType("ignition.preparation")
    ignition_checkpoint = types.ModuleType("ignition.preparation.checkpoint")
    ignition_checkpoint.CheckpointError = FakeCheckpointError
    ignition_checkpoint.inspect_indexed_checkpoint = lambda snapshot: snapshot

    class FakeModelConfig:
        def __init__(self, raw):
            self.quantization = raw.get("quantization", {})

        @classmethod
        def from_dict(cls, raw):
            return cls(raw)

    config = types.ModuleType("hyperflare_recipes.recipes.deepseek41.config")
    config.ModelConfig = FakeModelConfig
    deepinfer = types.ModuleType("deepinfer")
    hugging_face = types.ModuleType("deepinfer.hugging_face")
    deepinfer_config = types.ModuleType("deepinfer.hugging_face.config")
    deepinfer_config.model_config_from_dict = lambda raw, hf_dir=None: {
        "raw": raw,
        "hf_dir": hf_dir,
    }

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
        ("hyperflare_recipes", _package("hyperflare_recipes", REPO_ROOT / "hyperflare_recipes")),
        ("hyperflare_recipes.recipes", _package("hyperflare_recipes.recipes", REPO_ROOT / "hyperflare_recipes/recipes")),
        (
            "hyperflare_recipes.recipes.deepseek41",
            _package(
                "hyperflare_recipes.recipes.deepseek41",
                REPO_ROOT / "hyperflare_recipes/recipes/deepseek41",
            ),
        ),
        ("hyperflare_recipes.recipes.deepseek41.config", config),
    ):
        sys.modules[name] = module

    module_name = "hyperflare_recipes.recipes.deepseek41.reference_checkpoint"
    spec = importlib.util.spec_from_file_location(module_name, MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module, saved, names


class ReferenceConfigSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module, cls._saved, cls._names = _load_reference_module()

    @classmethod
    def tearDownClass(cls):
        for name in cls._names:
            if cls._saved[name] is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = cls._saved[name]

    def test_reads_valid_config_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text('{"num_hidden_layers": 40, "theta": 10000.0}', encoding="utf-8")
            self.assertEqual(
                self.module._read_reference_config(path),
                {"num_hidden_layers": 40, "theta": 10000.0},
            )

    def test_rejects_fifo_without_blocking(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            os.mkfifo(path)
            with self.assertRaises(FakeCheckpointError) as raised:
                self.module._read_reference_config(path)
            self.assertIn("not a regular file", str(raised.exception))

    def test_rejects_directory_and_missing_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FakeCheckpointError):
                self.module._read_reference_config(Path(directory))
            with self.assertRaises(FakeCheckpointError):
                self.module._read_reference_config(Path(directory) / "missing.json")

    def test_rejects_oversized_file_before_reading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            with path.open("wb") as stream:
                stream.truncate(self.module.MAX_REFERENCE_CONFIG_BYTES + 1)
            with self.assertRaises(FakeCheckpointError) as raised:
                self.module._read_reference_config(path)
            self.assertIn("exceeds", str(raised.exception))

    def test_rejects_non_strict_json(self):
        payloads = (
            b'{"a": 1, "a": 2}',
            b'{"outer": {"a": 1, "a": 2}}',
            b'{"value": NaN}',
            b'{"value": Infinity}',
            b'{"value": -Infinity}',
            b'{"value": 1e400}',
            b'{"value": ',
            b'{"value": "\xff"}',
            b'[1, 2, 3]',
            b'"text"',
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for payload in payloads:
                with self.subTest(payload=payload):
                    path.write_bytes(payload)
                    with self.assertRaises(FakeCheckpointError):
                        self.module._read_reference_config(path)

    def test_rejects_file_changed_while_reading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text('{"a": 1}', encoding="utf-8")
            real_read = self.module.os.read
            calls = 0

            def mutating_read(fd, size):
                nonlocal calls
                data = real_read(fd, size)
                if calls == 0:
                    with path.open("ab") as stream:
                        stream.write(b" ")
                calls += 1
                return data

            with mock.patch.object(self.module.os, "read", side_effect=mutating_read):
                with self.assertRaises(FakeCheckpointError) as raised:
                    self.module._read_reference_config(path)
            self.assertIn("changed while reading", str(raised.exception))

    def test_model_config_uses_the_snapshot_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            metadata = Path(directory)
            (metadata / "config.json").write_text(
                '{"quantization": {"quant_method": "mxfp4_csf"}}', encoding="utf-8"
            )
            checkpoint = object.__new__(self.module.ReferenceCheckpoint)
            checkpoint.source = types.SimpleNamespace(metadata_path=metadata)
            checkpoint.compressed_scales = frozenset({"weight.scale"})
            result = checkpoint.model_config()
            self.assertEqual(result["hf_dir"], metadata)
            self.assertEqual(result["raw"]["quantization_config"]["quant_method"], "fp8")

            (metadata / "config.json").write_text('{"a": 1, "a": 2}', encoding="utf-8")
            with self.assertRaises(FakeCheckpointError):
                checkpoint.model_config()


if __name__ == "__main__":
    unittest.main()

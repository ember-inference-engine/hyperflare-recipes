# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib fail-closed tests for checkpoint CSF metadata header parsing."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module_direct(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_shadow_modules():
    saved = {}
    for key in (
        "hyperflare_recipes",
        "hyperflare_recipes.parameters",
        "hyperflare_recipes.components",
        "hyperflare_recipes.components.shadow_csf",
        "hyperflare_recipes.recipes",
        "hyperflare_recipes.recipes.deepseek41",
        "hyperflare_recipes.recipes.deepseek41.config",
        "hyperflare_recipes.recipes.deepseek41.shadow_accounting",
    ):
        saved[key] = sys.modules.get(key)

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
        accounting = _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.shadow_accounting",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/shadow_accounting.py",
        )
        return accounting
    finally:
        for key, prev in saved.items():
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev


def _csf_entries() -> dict[str, dict[str, object]]:
    entries = {}
    offset = 0
    for layer, (w3_c, w1_c, w2_c) in enumerate(((12, 20, 9), (40, 33, 18))):
        for expert in range(4):
            for projection, count in (("w3", w3_c), ("w1", w1_c), ("w2", w2_c)):
                key = (
                    f"layers.{layer}.ffn.experts.{expert}.{projection}.scale"
                    ".mxfp4_csf_exceptions"
                )
                nbytes = 4 * count
                entries[key] = {
                    "dtype": "U32",
                    "shape": [count],
                    "data_offsets": [offset, offset + nbytes],
                }
                offset += nbytes
    return entries


def _write_header(path: Path, entries: dict[str, dict[str, object]], *,
                  duplicate: tuple[str, dict[str, object]] | None = None,
                  raw_override: bytes | None = None) -> None:
    if raw_override is None:
        pairs = [json.dumps(key) + ":" + json.dumps(value) for key, value in entries.items()]
        if duplicate is not None:
            pairs.append(json.dumps(duplicate[0]) + ":" + json.dumps(duplicate[1]))
        raw = ("{" + ",".join(pairs) + "}").encode("utf-8")
    else:
        raw = raw_override
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


class ShadowAccountingHeaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.accounting = _load_shadow_modules()
        cls.mini_text = {
            **cls.accounting.TEXT_GEOMETRY,
            "num_hidden_layers": 2,
            "n_routed_experts": 4,
        }

    def test_valid_flat_header_still_reports_capacities(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            flat = Path(tmp)
            _write_header(flat / "model.safetensors", _csf_entries())
            self.assertEqual(
                self.accounting.inspect_checkpoint_csf_shadow_metadata(flat, text=self.mini_text),
                ((32, 48), (16, 32), "mxfp4"),
            )

    def test_duplicate_header_key_fails_closed(self) -> None:
        entries = _csf_entries()
        key = next(key for key in entries if key.startswith("layers.0."))
        override = {
            "dtype": "U32",
            "shape": [400],
            "data_offsets": [0, 1600],
        }
        with tempfile.TemporaryDirectory() as tmp:
            flat = Path(tmp)
            _write_header(flat / "model.safetensors", entries, duplicate=(key, override))
            self.assertIsNone(
                self.accounting.inspect_checkpoint_csf_shadow_metadata(flat, text=self.mini_text)
            )

    def test_nonfinite_and_negative_offsets_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            flat = Path(tmp)
            entries = _csf_entries()
            pairs = [json.dumps(key) + ":" + json.dumps(value) for key, value in entries.items()]
            pairs.append('"unrelated":{"shape":[NaN],"data_offsets":[0,0]}')
            _write_header(
                flat / "model.safetensors",
                {},
                raw_override=("{" + ",".join(pairs) + "}").encode("utf-8"),
            )
            self.assertIsNone(
                self.accounting.inspect_checkpoint_csf_shadow_metadata(flat, text=self.mini_text)
            )

            negative = _csf_entries()
            first = next(iter(negative))
            negative[first]["data_offsets"] = [-4, 0]
            _write_header(flat / "model.safetensors", negative)
            self.assertIsNone(
                self.accounting.inspect_checkpoint_csf_shadow_metadata(flat, text=self.mini_text)
            )

    def test_duplicate_index_and_manifest_keys_fail_closed(self) -> None:
        entries = _csf_entries()
        weight_map = {key: "part-0.safetensors" for key in entries}
        with tempfile.TemporaryDirectory() as tmp:
            flat = Path(tmp)
            _write_header(flat / "part-0.safetensors", entries)
            index_pairs = [
                '"weight_map":' + json.dumps(weight_map, separators=(",", ":")),
                '"weight_map":' + json.dumps(weight_map, separators=(",", ":")),
            ]
            (flat / "model.safetensors.index.json").write_text(
                "{" + ",".join(index_pairs) + "}", encoding="utf-8"
            )
            self.assertIsNone(
                self.accounting.inspect_checkpoint_csf_shadow_metadata(flat, text=self.mini_text)
            )

            container = flat / "container"
            (container / "metadata").mkdir(parents=True)
            _write_header(container / "tensors" / "shard-0.safetensors", entries)
            (container / "manifest.json").write_text(
                json.dumps({
                    "shards": [
                        {"file": "shard-0.safetensors"},
                        {"file": "shard-0.safetensors"},
                    ]
                }),
                encoding="utf-8",
            )
            self.assertIsNone(
                self.accounting.inspect_checkpoint_csf_shadow_metadata(
                    container / "metadata", text=self.mini_text
                )
            )

            (container / "manifest.json").write_text(
                '{"shards":[{"file":"shard-0.safetensors"}],"shards":[]}',
                encoding="utf-8",
            )
            self.assertIsNone(
                self.accounting.inspect_checkpoint_csf_shadow_metadata(
                    container / "metadata", text=self.mini_text
                )
            )

    def test_empty_nonlist_or_absent_container_shards_fail_closed(self) -> None:
        entries = _csf_entries()
        with tempfile.TemporaryDirectory() as tmp:
            container = Path(tmp) / "container"
            (container / "metadata").mkdir(parents=True)
            _write_header(container / "tensors" / "shard-0.safetensors", entries)
            for manifest in (
                {"shards": []},
                {"shards": "shard-0.safetensors"},
                {"schema": "lil-mxfp4-csf-checkpoint/1"},
            ):
                (container / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                self.assertIsNone(
                    self.accounting.inspect_checkpoint_csf_shadow_metadata(
                        container / "metadata", text=self.mini_text
                    )
                )

    def test_same_csf_tensor_in_two_shards_fails_closed(self) -> None:
        entries = _csf_entries()
        key = next(key for key in entries if key.startswith("layers.0."))
        override = list(entries.items())
        override[-1] = (key, {"dtype": "U32", "shape": [400], "data_offsets": [0, 1600]})
        with tempfile.TemporaryDirectory() as tmp:
            container = Path(tmp) / "container"
            (container / "metadata").mkdir(parents=True)
            _write_header(container / "tensors" / "shard-0.safetensors", entries)
            _write_header(container / "tensors" / "shard-1.safetensors", dict(override))
            (container / "manifest.json").write_text(
                json.dumps({
                    "shards": [
                        {"file": "shard-0.safetensors"},
                        {"file": "shard-1.safetensors"},
                    ]
                }),
                encoding="utf-8",
            )
            self.assertIsNone(
                self.accounting.inspect_checkpoint_csf_shadow_metadata(
                    container / "metadata", text=self.mini_text
                )
            )


if __name__ == "__main__":
    unittest.main()

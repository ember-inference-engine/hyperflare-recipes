# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib fail-closed tests for checkpoint CSF metadata header parsing."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module_direct(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_shadow_modules():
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
        accounting = _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.shadow_accounting",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/shadow_accounting.py",
        )
        return accounting
    finally:
        for key in list(sys.modules):
            if key == "hyperflare_recipes" or key.startswith("hyperflare_recipes."):
                sys.modules.pop(key, None)
        sys.modules.update(saved)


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

    def test_valid_container_and_symlink_entries_still_report_capacities(self) -> None:
        entries = _csf_entries()
        with tempfile.TemporaryDirectory() as tmp:
            container = Path(tmp) / "container"
            (container / "metadata").mkdir(parents=True)
            _write_header(container / "tensors" / "shard-0.safetensors", entries)
            (container / "manifest.json").write_text(
                json.dumps({"shards": [{"file": "shard-0.safetensors"}]}), encoding="utf-8"
            )
            expected = ((32, 48), (16, 32), "mxfp4")
            self.assertEqual(
                self.accounting.inspect_checkpoint_csf_shadow_metadata_strict(
                    container / "metadata", text=self.mini_text
                ),
                expected,
            )
            self.assertEqual(
                self.accounting.inspect_checkpoint_csf_shadow_metadata(
                    container, text=self.mini_text
                ),
                expected,
            )

            flat = Path(tmp) / "flat"
            flat.mkdir()
            _write_header(flat / "model.safetensors", entries)
            link = flat / "linked.safetensors"
            link.symlink_to(flat / "model.safetensors")
            self.assertEqual(
                self.accounting.inspect_checkpoint_csf_shadow_metadata_strict(
                    flat, text=self.mini_text
                ),
                expected,
            )
            missing = Path(tmp) / "missing"
            self.assertIsNone(
                self.accounting.inspect_checkpoint_csf_shadow_metadata_strict(
                    missing, text=self.mini_text
                )
            )

    def test_present_non_regular_discovery_entries_fail_closed(self) -> None:
        entries = _csf_entries()
        expected_issues = (
            "manifest.json FIFO",
            "manifest.json dangling symlink",
            "manifest.json directory",
            "model.safetensors.index.json FIFO",
            "model.safetensors.index.json dangling symlink",
            "model.safetensors FIFO",
            "model.safetensors dangling symlink",
            "model.safetensors directory",
        )
        for issue in expected_issues:
            with self.subTest(issue=issue), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                if issue.startswith("manifest.json"):
                    (root / "metadata").mkdir()
                    (root / "tensors").mkdir()
                    target = root / "manifest.json"
                else:
                    (root / "metadata").mkdir()
                    checkpoint = root / "metadata"
                    target_name = issue.split(" ", 1)[0]
                    target = checkpoint / target_name
                    if issue.endswith("dangling symlink"):
                        target.symlink_to(root / "does-not-exist")
                    elif issue.endswith("FIFO"):
                        os.mkfifo(target)
                    else:
                        target.mkdir()
                    if issue.startswith("model.safetensors.index.json"):
                        _write_header(checkpoint / "part-0.safetensors", entries)
                    self._assert_strict_fails_closed(checkpoint)
                    continue
                if issue.endswith("dangling symlink"):
                    target.symlink_to(root / "does-not-exist")
                elif issue.endswith("FIFO"):
                    os.mkfifo(target)
                else:
                    target.mkdir()
                self._assert_strict_fails_closed(root / "metadata")

    def test_present_non_directory_checkpoint_path_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            regular = root / "checkpoint-file"
            regular.write_text("not a directory", encoding="utf-8")
            with self.assertRaises(ValueError):
                self.accounting.inspect_checkpoint_csf_shadow_metadata_strict(
                    regular, text=self.mini_text
                )
            self.assertIsNone(
                self.accounting.inspect_checkpoint_csf_shadow_metadata(regular, text=self.mini_text)
            )
            dangling = root / "checkpoint-dangling"
            dangling.symlink_to(root / "missing")
            with self.assertRaises(ValueError):
                self.accounting.inspect_checkpoint_csf_shadow_metadata_strict(
                    dangling, text=self.mini_text
                )
            fifo = root / "checkpoint-fifo"
            os.mkfifo(fifo)
            with self.assertRaises(ValueError):
                self.accounting.inspect_checkpoint_csf_shadow_metadata_strict(
                    fifo, text=self.mini_text
                )
            self.assertIsNone(
                self.accounting.inspect_checkpoint_csf_shadow_metadata(
                    root / "missing-checkpoint", text=self.mini_text
                )
            )

    def _assert_strict_fails_closed(self, checkpoint: Path) -> None:
        with self.assertRaises(ValueError):
            self.accounting.inspect_checkpoint_csf_shadow_metadata_strict(
                checkpoint, text=self.mini_text
            )
        self.assertIsNone(
            self.accounting.inspect_checkpoint_csf_shadow_metadata(
                checkpoint, text=self.mini_text
            )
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

    def test_strict_readers_reject_fifo_and_oversize_metadata_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "metadata.fifo"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "regular file"):
                self.accounting.read_metadata_mapping_strict(fifo)
            with self.assertRaisesRegex(ValueError, "regular file"):
                self.accounting.read_safetensors_header_strict(fifo)
            oversized = root / "oversized.json"
            with oversized.open("wb") as stream:
                stream.truncate(self.accounting._MAX_METADATA_JSON_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                self.accounting.read_metadata_mapping_strict(oversized)

    def test_strict_readers_reject_path_replacement_after_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = root / "manifest.json"
            metadata.write_text('{"shards":[]}', encoding="utf-8")
            metadata_replacement = root / "manifest_replacement.json"
            metadata_replacement.write_text('{"shards":[]}', encoding="utf-8")
            original_read = self.accounting._read_fd_exact
            replaced = False

            def read_metadata_then_replace(fd: int, size: int, *, truncated: str) -> bytes:
                nonlocal replaced
                raw = original_read(fd, size, truncated=truncated)
                if not replaced:
                    os.replace(metadata_replacement, metadata)
                    replaced = True
                return raw

            with mock.patch.object(
                self.accounting, "_read_fd_exact", side_effect=read_metadata_then_replace,
            ):
                with self.assertRaisesRegex(ValueError, "metadata JSON changed while reading"):
                    self.accounting.read_metadata_mapping_strict(metadata)

            header = root / "model.safetensors"
            _write_header(header, _csf_entries())
            replacement = root / "replacement.safetensors"
            _write_header(replacement, _csf_entries())
            replaced = False

            def read_header_then_replace(fd: int, size: int, *, truncated: str) -> bytes:
                nonlocal replaced
                raw = original_read(fd, size, truncated=truncated)
                if not replaced:
                    os.replace(replacement, header)
                    replaced = True
                return raw

            with mock.patch.object(
                self.accounting, "_read_fd_exact", side_effect=read_header_then_replace,
            ):
                with self.assertRaisesRegex(
                    ValueError, "checkpoint safetensors shard changed while reading",
                ):
                    self.accounting.read_safetensors_header_strict(header)

    def test_strict_readers_reject_post_read_symlink_swap_to_same_inode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = root / "manifest.json"
            metadata.write_text('{"shards":[]}', encoding="utf-8")
            metadata_backup = root / "manifest-backup.json"
            original_read = self.accounting._read_fd_exact
            replaced = False

            def read_metadata_then_symlink(fd: int, size: int, *, truncated: str) -> bytes:
                nonlocal replaced
                raw = original_read(fd, size, truncated=truncated)
                if not replaced:
                    os.rename(metadata, metadata_backup)
                    metadata.symlink_to(metadata_backup)
                    replaced = True
                return raw

            with mock.patch.object(
                self.accounting, "_read_fd_exact", side_effect=read_metadata_then_symlink,
            ):
                with self.assertRaisesRegex(ValueError, "metadata JSON changed while reading"):
                    self.accounting.read_metadata_mapping_strict(metadata)
            self.assertTrue(metadata.is_symlink())

            header = root / "model.safetensors"
            _write_header(header, _csf_entries())
            header_backup = root / "model-backup.safetensors"
            replaced = False

            def read_header_then_symlink(fd: int, size: int, *, truncated: str) -> bytes:
                nonlocal replaced
                raw = original_read(fd, size, truncated=truncated)
                if not replaced:
                    os.rename(header, header_backup)
                    header.symlink_to(header_backup)
                    replaced = True
                return raw

            with mock.patch.object(
                self.accounting, "_read_fd_exact", side_effect=read_header_then_symlink,
            ):
                with self.assertRaisesRegex(
                    ValueError, "checkpoint safetensors shard changed while reading",
                ):
                    self.accounting.read_safetensors_header_strict(header)
            self.assertTrue(header.is_symlink())

    def test_strict_readers_accept_stable_symlinks_and_reject_swapped_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = root / "manifest.json"
            metadata.write_text('{"shards":[]}', encoding="utf-8")
            metadata_link = root / "manifest-link.json"
            metadata_link.symlink_to(metadata)
            self.assertEqual(
                self.accounting.read_metadata_mapping_strict(metadata_link),
                {"shards": []},
            )

            header = root / "model.safetensors"
            _write_header(header, _csf_entries())
            header_link = root / "model-link.safetensors"
            header_link.symlink_to(header)
            self.assertEqual(
                self.accounting.read_safetensors_header_strict(header_link),
                self.accounting.read_safetensors_header_strict(header),
            )

            replacement = root / "manifest-new.json"
            replacement.write_text('{"shards":["x"]}', encoding="utf-8")
            real_lstat = os.lstat
            calls = {"n": 0}

            def swap_on_post_lstat(p):
                st = real_lstat(p)
                calls["n"] += 1
                if calls["n"] == 2:
                    os.replace(replacement, metadata)
                return st

            with mock.patch.object(self.accounting.os, "lstat", side_effect=swap_on_post_lstat):
                with self.assertRaisesRegex(ValueError, "metadata JSON changed while reading"):
                    self.accounting.read_metadata_mapping_strict(metadata_link)


if __name__ == "__main__":
    unittest.main()

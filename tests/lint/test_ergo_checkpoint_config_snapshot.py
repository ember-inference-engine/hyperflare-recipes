# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only tests for the Ergo checkpoint config.json snapshot readers."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
ERGO_DIR = REPO_ROOT / "hyperflare_recipes" / "recipes" / "ergo"


def _load_ergo_modules():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    package_name = "_ergo_checkpoint_snapshot_test"
    package = types.ModuleType(package_name)
    package.__path__ = [str(ERGO_DIR)]
    before = set(sys.modules)
    sys.modules[package_name] = package
    modules = {}
    for name in ("config", "dspark_config"):
        spec = importlib.util.spec_from_file_location(
            f"{package_name}.{name}", ERGO_DIR / f"{name}.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[name] = module
    added = {key: sys.modules[key] for key in list(sys.modules) if key not in before}
    return modules["config"], modules["dspark_config"], added


config_module, dspark_module, _ADDED_MODULES = _load_ergo_modules()


def tearDownModule():
    for name in list(_ADDED_MODULES):
        sys.modules.pop(name, None)


def _ergo_config() -> dict:
    return {
        "architectures": ["ErgoForCausalLM"],
        "model_type": "ergo",
        "hidden_size": 8192,
        "num_hidden_layers": 4,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "moe_intermediate_size": 4096,
        "shared_intermediate_size": 8192,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "global_attention_every_n_layers": 4,
        "max_position_embeddings": 4096,
        "vocab_size": 262144,
        "num_dense_blocks": 1,
        "first_dense_intermediate_size": 4096,
        "moe_routed_scaling_factor": 1.0,
        "moe_routing_method": "sigmoid_topk",
        "moe_expert_output_rms_norm": True,
        "moe_latent_size": 0,
        "tie_word_embeddings": False,
        "local_attention_window": 512,
        "global_attention_scale": None,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
    }


def _ergo_dspark_config() -> dict:
    return {
        "architectures": ["DSparkDraftModel"],
        "attention_bias": False,
        "block_size": 8,
        "confidence_head_with_markov": True,
        "dflash_config": {
            "attention_mode": "gqa",
            "markov_head_type": "vanilla",
            "markov_rank": 256,
            "mask_token_id": 4,
            "projector_type": "dspark",
            "target_layer_ids": [1, 3],
        },
        "draft_vocab_size": 262144,
        "dtype": "bfloat16",
        "enable_confidence_head": True,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 8192,
        "intermediate_size": 16384,
        "layer_types": ["sliding_attention"] * 5,
        "markov_head_type": "vanilla",
        "markov_rank": 256,
        "model_type": "qwen3",
        "num_attention_heads": 64,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "num_target_layers": 4,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000,
        "sliding_window": 32768,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "vocab_size": 262144,
    }


class ErgoCheckpointConfigSnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _snapshot(self, name: str = "checkpoint") -> Path:
        snapshot = self.root / name
        snapshot.mkdir(parents=True, exist_ok=True)
        return snapshot

    def _write_config(self, snapshot: Path, payload=None, *, name: str = "config.json") -> Path:
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(_ergo_config() if payload is None else payload),
            encoding="utf-8",
        )
        return path

    def test_regular_and_draft_configs_preserve_semantics(self) -> None:
        snap = self._snapshot()
        self._write_config(snap)
        loaded = config_module.ModelConfig.load(snap)
        self.assertEqual(loaded.expert_quantization, "bf16")
        self.assertEqual(loaded.hidden, 8192)
        self.assertEqual(loaded.layers, 4)

        draft_snap = snap / "dspark"
        draft_path = draft_snap / "config.json"
        draft_path.parent.mkdir()
        draft_path.write_text(json.dumps(_ergo_dspark_config()), encoding="utf-8")
        with_draft = config_module.ModelConfig.load(snap, draft_snapshot=draft_snap)
        self.assertIsNotNone(with_draft.draft)
        self.assertEqual(with_draft.draft.hidden, 8192)
        self.assertEqual(with_draft.draft.auxiliary_layers, (1, 3))
        direct_draft = dspark_module.DSparkConfig.load(draft_snap, with_draft)
        self.assertEqual(direct_draft.layers, 5)

    def test_stable_symlink_and_dangling_configs_are_rejected_before_open(self) -> None:
        for kind in ("stable", "dangling"):
            with self.subTest(kind=kind):
                snap = self._snapshot(kind)
                target = snap / "config-target.json"
                if kind == "stable":
                    target.write_text(json.dumps(_ergo_config()), encoding="utf-8")
                    os.symlink(target.name, snap / "config.json")
                else:
                    os.symlink("absent.json", snap / "config.json")
                with mock.patch.object(
                    config_module.os,
                    "open",
                    side_effect=AssertionError("symlink must not be opened"),
                ):
                    with self.assertRaisesRegex(
                        ValueError, "must be a regular non-symlink file"
                    ):
                        config_module.ModelConfig.load(snap)
                if kind == "stable":
                    base = config_module.ModelConfig.from_dict(_ergo_config())
                    with mock.patch.object(
                        config_module.os,
                        "open",
                        side_effect=AssertionError("symlink must not be opened"),
                    ):
                        with self.assertRaisesRegex(
                            ValueError, "must be a regular non-symlink file"
                        ):
                            dspark_module.DSparkConfig.load(snap, base)

    def test_regular_to_symlink_swap_after_precheck_is_rejected_by_o_nofollow(self) -> None:
        snap = self._snapshot()
        path = self._write_config(snap)
        moved = snap / "moved.json"
        real_lstat = os.lstat
        lstat_calls = [0]

        def swap_after_lstat(target_path, *args, **kwargs):
            info = real_lstat(target_path, *args, **kwargs)
            if Path(target_path) == path:
                lstat_calls[0] += 1
                if lstat_calls[0] == 1:
                    os.rename(path, moved)
                    os.symlink(moved.name, path)
            return info

        with mock.patch.object(config_module.os, "lstat", side_effect=swap_after_lstat):
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                config_module.ModelConfig.load(snap)
        self.assertTrue(path.is_symlink())

    def test_missing_directory_dangling_and_fifo_paths_fail_closed(self) -> None:
        missing = self._snapshot("missing")
        with self.assertRaises(FileNotFoundError):
            config_module.ModelConfig.load(missing)
        with self.assertRaises(FileNotFoundError):
            dspark_module.DSparkConfig.load(missing, config_module.ModelConfig.from_dict(_ergo_config()))

        directory_snap = self._snapshot("directory")
        (directory_snap / "config.json").mkdir()
        with self.assertRaisesRegex(ValueError, "must be a regular non-symlink file"):
            config_module.ModelConfig.load(directory_snap)

        dangling_snap = self._snapshot("dangling")
        os.symlink("does-not-exist.json", dangling_snap / "config.json")
        with self.assertRaisesRegex(ValueError, "must be a regular non-symlink file"):
            config_module.ModelConfig.load(dangling_snap)

        fifo_snap = self._snapshot("fifo")
        fifo_path = fifo_snap / "config.json"
        os.mkfifo(fifo_path)
        symlink_fifo_snap = self._snapshot("symlink-fifo")
        os.mkfifo(symlink_fifo_snap / "fifo-target")
        os.symlink("fifo-target", symlink_fifo_snap / "config.json")
        for snap in (fifo_snap, symlink_fifo_snap):
            with self.subTest(snap=snap.name):
                signal.alarm(5)
                try:
                    with self.assertRaisesRegex(
                        ValueError, "must be a regular non-symlink file"
                    ):
                        config_module.ModelConfig.load(snap)
                finally:
                    signal.alarm(0)

    def test_oversized_sparse_config_is_rejected_before_reading(self) -> None:
        snap = self._snapshot()
        path = snap / "config.json"
        with path.open("wb") as stream:
            stream.truncate(config_module.MAX_CHECKPOINT_CONFIG_BYTES + 1)
        with self.assertRaisesRegex(ValueError, "exceeds 16 MiB"):
            config_module.ModelConfig.load(snap)
        with self.assertRaisesRegex(ValueError, "exceeds 16 MiB"):
            dspark_module.DSparkConfig.load(snap, config_module.ModelConfig.from_dict(_ergo_config()))

    def test_strict_json_rejects_duplicates_nonfinite_deep_and_invalid_utf8(self) -> None:
        snap = self._snapshot()
        path = snap / "config.json"
        cases = (
            ('{"model_type": "ergo", "model_type": "ergo"}', "duplicate JSON field"),
            ('{"model_type": "ergo", "hidden_size": NaN}', "non-finite JSON number"),
            ('{"model_type": "ergo", "hidden_size": Infinity}', "non-finite JSON number"),
            ('{"model_type": "ergo", "hidden_size": 1e400}', "non-finite JSON number"),
            (b"\xff", "not valid UTF-8"),
            ("[" * 10000 + "]" * 10000, "nested too deeply"),
        )
        for raw, expected in cases:
            with self.subTest(expected=expected):
                if isinstance(raw, bytes):
                    path.write_bytes(raw)
                else:
                    path.write_text(raw, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, expected):
                    config_module.ModelConfig.load(snap)

    def test_from_dict_validation_and_non_object_errors_are_preserved(self) -> None:
        snap = self._snapshot()
        path = snap / "config.json"
        path.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Ergo configuration must be a JSON object"):
            config_module.ModelConfig.load(snap)
        invalid = _ergo_config()
        invalid.pop("vocab_size")
        path.write_text(json.dumps(invalid), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Ergo requires a positive integer vocab_size"):
            config_module.ModelConfig.load(snap)

    def test_identity_mutation_during_read_is_rejected(self) -> None:
        snap = self._snapshot()
        self._write_config(snap)
        real_fstat = os.fstat
        calls = [0]

        def mutate_ctime(fd):
            info = real_fstat(fd)
            calls[0] += 1
            if calls[0] == 2:
                return types.SimpleNamespace(
                    st_mode=info.st_mode,
                    st_dev=info.st_dev,
                    st_ino=info.st_ino,
                    st_size=info.st_size,
                    st_mtime_ns=info.st_mtime_ns,
                    st_ctime_ns=info.st_ctime_ns + 1,
                )
            return info

        with mock.patch.object(config_module.os, "fstat", side_effect=mutate_ctime):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                config_module.ModelConfig.load(snap)

    def test_post_read_replacement_removal_and_same_inode_swap_are_rejected(self) -> None:
        real_close = os.close
        for operation in ("replace", "remove", "same-inode-swap"):
            with self.subTest(operation=operation):
                snap = self._snapshot(operation)
                path = self._write_config(snap)
                replacement = snap / "replacement.json"
                replacement.write_text(json.dumps(_ergo_config()), encoding="utf-8")
                carrier = snap / "carrier.json"
                link = snap / "swap-link.json"
                if operation == "same-inode-swap":
                    os.link(path, carrier)
                    os.symlink(carrier.name, link)

                def close_swap(fd, *, _path=path, _replacement=replacement,
                               _link=link, _operation=operation):
                    if _operation == "replace":
                        os.replace(_replacement, _path)
                    elif _operation == "remove":
                        _path.unlink()
                    else:
                        os.replace(_link, _path)
                    return real_close(fd)

                with mock.patch.object(config_module.os, "close", side_effect=close_swap):
                    with self.assertRaisesRegex(ValueError, "changed while reading"):
                        config_module.ModelConfig.load(snap)
    def test_regular_to_symlink_swap_between_post_stat_and_final_lstat_is_rejected(self) -> None:
        snap = self._snapshot()
        path = self._write_config(snap)
        carrier = snap / "carrier.json"
        os.link(path, carrier)
        link = snap / "swap-link.json"
        os.symlink(carrier.name, link)
        real_stat = os.stat
        stat_calls = [0]

        def swap_after_post_stat(target_path, *args, **kwargs):
            info = real_stat(target_path, *args, **kwargs)
            if Path(target_path) == path:
                stat_calls[0] += 1
                if stat_calls[0] == 1:
                    os.replace(link, path)
            return info

        with mock.patch.object(config_module.os, "stat", side_effect=swap_after_post_stat):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                config_module.ModelConfig.load(snap)
        self.assertTrue(path.is_symlink())
        self.assertEqual(os.stat(path).st_ino, os.stat(carrier).st_ino)


if __name__ == "__main__":
    unittest.main()

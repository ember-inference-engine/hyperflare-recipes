# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib reader tests for the DeepSeek V4.1 SM103 preparation config."""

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


REPO_ROOT = Path(__file__).resolve().parents[2]
SM103_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "sm103.py"
EXPERT_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "expert_placement.py"
_MODULE_NAME = "_deepseek41_sm103_reader_test"
_EXPERT_NAME = "hyperflare_recipes.components.expert_placement"


def _load_sm103():
    saved = {
        name: sys.modules.get(name)
        for name in ("hyperflare_recipes", "hyperflare_recipes.components", _EXPERT_NAME, _MODULE_NAME)
    }
    try:
        root = types.ModuleType("hyperflare_recipes")
        root.__path__ = []
        components = types.ModuleType("hyperflare_recipes.components")
        components.__path__ = [str(EXPERT_PATH.parent)]
        sys.modules["hyperflare_recipes"] = root
        sys.modules["hyperflare_recipes.components"] = components

        expert_spec = importlib.util.spec_from_file_location(_EXPERT_NAME, EXPERT_PATH)
        assert expert_spec is not None and expert_spec.loader is not None
        expert = importlib.util.module_from_spec(expert_spec)
        sys.modules[_EXPERT_NAME] = expert
        expert_spec.loader.exec_module(expert)

        spec = importlib.util.spec_from_file_location(_MODULE_NAME, SM103_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[_MODULE_NAME] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


sm103 = _load_sm103()

CONFIG = {
    "version": 1,
    "execution": "reference",
    "placements": {
        "layers.0.ffn": {"experts": 4, "host": [0, 1], "hbm": [2, 3]},
        "mtp.0.ffn": {"experts": 2, "host": [0], "hbm": [1]},
    },
    "host_lane_clusters": 4,
    "context": 262144,
    "prefill_staging": {"min_rows": 1024, "min_cold_experts": 8},
    "inline_csf": True,
    "host_embed_tokens": True,
}


class SM103ConfigReaderTests(unittest.TestCase):
    def _write(self, root: Path, name: str, payload: object) -> Path:
        path = root / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def _guarded(self, call):
        if not hasattr(signal, "setitimer"):
            return call()

        def _timeout(signum, frame):
            raise TimeoutError("SM103 config reader blocked")

        previous = signal.signal(signal.SIGALRM, _timeout)
        signal.setitimer(signal.ITIMER_REAL, 5.0)
        try:
            return call()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous)

    def test_roundtrip_and_symlink_to_regular_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self._write(root, "sm103.json", CONFIG)
            self.assertEqual(sm103.SM103Config.load(path).to_dict(), CONFIG)
            link = root / "sm103-link.json"
            link.symlink_to(path)
            self.assertEqual(sm103.SM103Config.load(link).to_dict(), CONFIG)

    def test_fifo_and_directory_fail_closed_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fifo = root / "sm103.pipe"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "regular file"):
                self._guarded(lambda: sm103.SM103Config.load(fifo))
            with self.assertRaisesRegex(ValueError, "regular file"):
                self._guarded(lambda: sm103.SM103Config.load(root))

    def test_oversized_and_changed_reads_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self._write(root, "sm103.json", CONFIG)
            real_limit = sm103.MAX_CONFIG_BYTES
            sm103.MAX_CONFIG_BYTES = 128
            try:
                with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                    sm103.SM103Config.load(path)
            finally:
                sm103.MAX_CONFIG_BYTES = real_limit

            real_fstat = os.fstat
            calls = 0

            class _Changed:
                def __init__(self, base):
                    self._base = base

                def __getattr__(self, name):
                    if name == "st_ctime_ns":
                        return self._base.st_ctime_ns + 1
                    return getattr(self._base, name)

            def fake_fstat(fd):
                nonlocal calls
                calls += 1
                info = real_fstat(fd)
                return _Changed(info) if calls == 2 else info

            sm103.os.fstat = fake_fstat
            try:
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    sm103.SM103Config.load(path)
            finally:
                sm103.os.fstat = real_fstat

    def test_strict_json_rejects_duplicate_nonfinite_deep_and_bad_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            duplicate = root / "duplicate.json"
            duplicate.write_text(
                '{"version": 1, "version": 1, "placements": {}, "host_lane_clusters": 4}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate SM103 preparation field: version"):
                sm103.SM103Config.load(duplicate)

            base_text = json.dumps(CONFIG)
            for label, token in (("nan", "NaN"), ("overflow", "1e999")):
                path = root / f"{label}.json"
                path.write_text(
                    base_text.replace('"context": 262144', f'"context": {token}'),
                    encoding="utf-8",
                )
                with self.subTest(token=token), self.assertRaisesRegex(ValueError, "non-finite"):
                    sm103.SM103Config.load(path)

            deep = root / "deep.json"
            deep.write_text("[" * 20000 + "]" * 20000, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nested too deeply"):
                sm103.SM103Config.load(deep)

            utf8 = root / "utf8.json"
            utf8.write_bytes(b'{"version": 1, "execution": "\xff"}')
            with self.assertRaisesRegex(ValueError, "invalid SM103 preparation JSON"):
                sm103.SM103Config.load(utf8)

    def test_missing_path_and_existing_validation_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                sm103.SM103Config.load(root / "missing.json")
            for label, payload in (
                ("unknown_field", {**CONFIG, "unexpected": True}),
                (
                    "bad_placement",
                    {**CONFIG, "placements": {"layers.0.ffn": {"experts": 4, "host": [0], "hbm": [1]}}},
                ),
                ("bad_staging", {**CONFIG, "prefill_staging": {"min_rows": 1024}}),
                ("bad_mover", {**CONFIG, "dynamic_mover": {"unknown": 1}}),
            ):
                path = self._write(root, f"{label}.json", payload)
                with self.subTest(label=label), self.assertRaises(ValueError):
                    sm103.SM103Config.load(path)


if __name__ == "__main__":
    unittest.main()

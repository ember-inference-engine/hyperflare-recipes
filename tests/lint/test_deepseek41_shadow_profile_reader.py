# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib bounds, malformed-input, and route snapshot tests for shadow-profile readers."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts/deepseek41_shadow_profile.py"


def _load_module_direct(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_script():
    spec = importlib.util.spec_from_file_location("_deepseek41_shadow_profile_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _load_config():
    saved = {}
    keys = (
        "hyperflare_recipes",
        "hyperflare_recipes.parameters",
        "hyperflare_recipes.recipes",
        "hyperflare_recipes.recipes.deepseek41",
        "hyperflare_recipes.recipes.deepseek41.prefill_policy",
        "hyperflare_recipes.recipes.deepseek41.config",
    )
    for key in keys:
        saved[key] = sys.modules.get(key)

    pkg_root = types.ModuleType("hyperflare_recipes")
    pkg_root.__path__ = [str(REPO_ROOT / "hyperflare_recipes")]
    pkg_rec = types.ModuleType("hyperflare_recipes.recipes")
    pkg_rec.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes")]
    pkg_ds41 = types.ModuleType("hyperflare_recipes.recipes.deepseek41")
    pkg_ds41.__path__ = [str(REPO_ROOT / "hyperflare_recipes/recipes/deepseek41")]
    fake_params = types.ModuleType("hyperflare_recipes.parameters")
    fake_params.mxfp8_packed_bytes = lambda r, c: r * c + 2 * (r * c // 32)

    sys.modules["hyperflare_recipes"] = pkg_root
    sys.modules["hyperflare_recipes.parameters"] = fake_params
    sys.modules["hyperflare_recipes.recipes"] = pkg_rec
    sys.modules["hyperflare_recipes.recipes.deepseek41"] = pkg_ds41

    try:
        _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.prefill_policy",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/prefill_policy.py",
        )
        return _load_module_direct(
            "hyperflare_recipes.recipes.deepseek41.config",
            REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/config.py",
        )
    finally:
        for key, prev in saved.items():
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev


class ShadowProfileReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _load_config()

    def test_valid_and_legacy_profiles_preserve_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_text(json.dumps({"shadow_experts": [2, 0, 1, 0]}), encoding="utf-8")
            self.assertEqual(
                self.config.read_ep_shadow_layer_budgets(
                    path, num_layers=4, max_shadow_experts=4
                ),
                (2, 0, 1, 0),
            )
            path.write_text(
                json.dumps({"shadow_experts": {"0": 2, "1": 0, "2": 1, "3": 0}}),
                encoding="utf-8",
            )
            self.assertEqual(
                self.config.read_ep_shadow_layer_budgets(
                    path, num_layers=4, max_shadow_experts=4
                ),
                (2, 0, 1, 0),
            )
            path.write_text(json.dumps({"counts": [[1], [1], [1], [1]]}), encoding="utf-8")
            self.assertIsNone(
                self.config.read_ep_shadow_layer_budgets(
                    path, num_layers=4, max_shadow_experts=4
                )
            )

    def test_profile_reader_enforces_size_bound(self) -> None:
        old_bound = self.config.MAX_EP_SHADOW_PROFILE_BYTES
        self.config.MAX_EP_SHADOW_PROFILE_BYTES = 32
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "profile.json"
                path.write_text(
                    json.dumps({"shadow_experts": [1] * 40}, separators=(",", ":")),
                    encoding="utf-8",
                )
                self.assertGreater(path.stat().st_size, 32)
                with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                    self.config.read_ep_shadow_layer_budgets(
                        path, num_layers=40, max_shadow_experts=4
                    )
        finally:
            self.config.MAX_EP_SHADOW_PROFILE_BYTES = old_bound

    def test_profile_reader_rejects_fifo_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "profile.json"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "regular file"):
                self.config.read_ep_shadow_layer_budgets(
                    fifo, num_layers=4, max_shadow_experts=4
                )

    def test_profile_reader_rejects_changed_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_text(json.dumps({"shadow_experts": [1, 0, 0, 0]}), encoding="utf-8")
            real_fstat = os.fstat
            calls = 0

            def fake_fstat(fd):
                nonlocal calls
                calls += 1
                current = real_fstat(fd)
                changed = calls == 2
                return SimpleNamespace(
                    st_mode=current.st_mode,
                    st_dev=current.st_dev,
                    st_ino=current.st_ino,
                    st_size=current.st_size,
                    st_mtime_ns=current.st_mtime_ns,
                    st_ctime_ns=current.st_ctime_ns + (1 if changed else 0),
                )

            old_fstat = self.config.os.fstat
            self.config.os.fstat = fake_fstat
            try:
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    self.config.read_ep_shadow_layer_budgets(
                        path, num_layers=4, max_shadow_experts=4
                    )
                self.assertEqual(calls, 2)
            finally:
                self.config.os.fstat = old_fstat

    def test_profile_reader_rejects_malformed_json_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            missing = Path(tmp) / "missing.json"
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                self.config.read_ep_shadow_layer_budgets(
                    missing, num_layers=4, max_shadow_experts=4
                )
            cases = (
                (b'{"shadow_experts":[1,0,0,0],"shadow_experts":[0,0,0,1]}',
                 "duplicate JSON key"),
                (b'{"shadow_experts":[NaN,0,0,0]}', "non-finite JSON number"),
                (b'{"shadow_experts":[1e999,0,0,0]}', "non-finite JSON number"),
                (("[" * 10000 + "]" * 10000).encode("utf-8"), "nested too deeply"),
                (b"\xff", "invalid --ep-shadow-profile JSON"),
            )
            for raw, message in cases:
                path.write_bytes(raw)
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    self.config.read_ep_shadow_layer_budgets(
                        path, num_layers=4, max_shadow_experts=4
                    )


profile = _load_script()
OWNERS = [expert % 4 for expert in range(384)]


def _write_valid_trace(path: Path, count: int = 10) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for layer in range(40):
            print(
                json.dumps(
                    {"layer": layer, "rank": 0, "expert_ids": [1, 5, 2, 0, 4, 8], "count": count}
                ),
                file=stream,
            )


class ShadowProfileReaderTest(unittest.TestCase):
    def test_valid_routes_preserve_replay_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "routes.jsonl"
            _write_valid_trace(path)
            frequencies, groups = profile._read_routes(path, OWNERS, 4)
        self.assertEqual(len(frequencies), 40)
        for layer in range(40):
            self.assertEqual(frequencies[layer][1], 10)
            self.assertEqual(frequencies[layer][5], 10)
            self.assertEqual(sum(groups[layer][0].values()), 20)

    def test_fifo_and_symlink_to_fifo_fail_closed_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "routes.fifo"
            os.mkfifo(fifo)
            link = root / "routes-link.jsonl"
            link.symlink_to(fifo)
            for path in (fifo, link):
                with self.subTest(path=path.name):
                    with self.assertRaisesRegex(ValueError, "must be a regular file"):
                        profile._read_routes(path, OWNERS, 4)
                    result = subprocess.run(
                        [
                            sys.executable,
                            str(SCRIPT),
                            str(path),
                            "--ep-shadow-experts",
                            "1",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=5,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("must be a regular file", result.stderr)

    def test_directory_dangling_symlink_and_missing_paths_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "routes-dir"
            directory.mkdir()
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                profile._read_routes(directory, OWNERS, 4)
            dangling = root / "routes-dangling"
            dangling.symlink_to(root / "missing")
            with self.assertRaises(FileNotFoundError):
                profile._read_routes(dangling, OWNERS, 4)
            with self.assertRaises(FileNotFoundError):
                profile._read_routes(root / "missing", OWNERS, 4)

    def test_oversized_trace_is_rejected_before_reading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "routes.jsonl"
            with path.open("wb") as stream:
                stream.truncate(profile.MAX_TRACE_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "is too large"):
                profile._read_routes(path, OWNERS, 4)

    def test_atomic_path_replacement_after_open_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "routes.jsonl"
            _write_valid_trace(path, count=10)
            replacement = root / "routes-new.jsonl"
            _write_valid_trace(replacement, count=99)
            real_fstat = os.fstat
            calls = 0

            def replacing_fstat(fd):
                nonlocal calls
                result = real_fstat(fd)
                calls += 1
                if calls == 2:
                    os.replace(replacement, path)
                return result

            with mock.patch.object(profile.os, "fstat", side_effect=replacing_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    profile._read_routes(path, OWNERS, 4)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8").splitlines()[0])["count"], 99)

    def test_path_removal_after_read_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "routes.jsonl"
            _write_valid_trace(path)
            real_fstat = os.fstat
            calls = 0

            def removing_fstat(fd):
                nonlocal calls
                result = real_fstat(fd)
                calls += 1
                if calls == 2:
                    path.unlink()
                return result

            with mock.patch.object(profile.os, "fstat", side_effect=removing_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    profile._read_routes(path, OWNERS, 4)

    def test_ctime_only_path_change_after_close_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "routes.jsonl"
            _write_valid_trace(path)
            before = path.stat()
            real_path_stat = Path.stat

            def ctime_bumped_stat(self_path, *args, **kwargs):
                st = real_path_stat(self_path, *args, **kwargs)
                if self_path == path:
                    return types.SimpleNamespace(
                        st_mode=st.st_mode,
                        st_dev=st.st_dev,
                        st_ino=st.st_ino,
                        st_size=st.st_size,
                        st_mtime_ns=st.st_mtime_ns,
                        st_ctime_ns=st.st_ctime_ns + 1,
                    )
                return st

            with mock.patch.object(Path, "stat", ctime_bumped_stat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    profile._read_routes(path, OWNERS, 4)
            after = path.stat()
            self.assertEqual(before.st_size, after.st_size)
            self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)

    def test_strict_route_json_and_line_cap_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            duplicate = root / "duplicate.jsonl"
            duplicate.write_text(
                '{"layer":0,"layer":0,"rank":0,"expert_ids":[1,5,2,0,4,8]}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                profile._read_routes(duplicate, OWNERS, 4)
            nonfinite = root / "nonfinite.jsonl"
            nonfinite.write_text(
                '{"layer":0,"rank":0,"expert_ids":[1,5,2,0,4,8],"count":1,"extra":NaN}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "non-finite JSON"):
                profile._read_routes(nonfinite, OWNERS, 4)
            huge = root / "huge-line.jsonl"
            huge.write_bytes(b" " * (profile.MAX_TRACE_LINE_BYTES + 1) + b"\n")
            with self.assertRaisesRegex(ValueError, "route line is too large"):
                profile._read_routes(huge, OWNERS, 4)

    def test_regular_to_symlink_same_inode_swap_at_close_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "routes.jsonl"
            _write_valid_trace(path)
            hardlink = root / "routes-target.jsonl"
            os.link(path, hardlink)
            tmp_link = root / "routes-link.jsonl"
            tmp_link.symlink_to(hardlink)
            real_close = os.close

            def swap_at_close(fd):
                real_close(fd)
                os.replace(tmp_link, path)

            with mock.patch.object(profile.os, "close", side_effect=swap_at_close):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    profile._read_routes(path, OWNERS, 4)
            self.assertTrue(path.is_symlink())


if __name__ == "__main__":
    unittest.main()

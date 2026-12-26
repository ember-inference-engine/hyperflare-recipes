# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib regression tests for export-audit shadow-profile path binding."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.recipes.test_deepseek41_export_audit_static import _load_export_audit_bundle

audit = _load_export_audit_bundle().export_audit


def _write_profile(path: Path) -> None:
    path.write_text(json.dumps({"shadow_experts": [1, 1, 1, 1]}), encoding="utf-8")


def _config(profile: Path):
    return SimpleNamespace(ep_shadow_profile=str(profile))


class ExportAuditProfileReaderTest(unittest.TestCase):
    def test_valid_regular_and_stable_symlink_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = root / "profile.json"
            _write_profile(profile)
            self.assertEqual(
                audit._resolve_config_shadow_budgets(
                    _config(profile), shadow_experts=4, num_layers=4
                ),
                (1, 1, 1, 1),
            )
            link = root / "profile-link.json"
            link.symlink_to(profile)
            self.assertEqual(
                audit._resolve_config_shadow_budgets(
                    _config(link), shadow_experts=4, num_layers=4
                ),
                (1, 1, 1, 1),
            )
            plan = SimpleNamespace(parameters=_config(link))
            self.assertEqual(
                audit._resolve_plan_shadow_budgets(
                    plan, shadow_experts=4, num_layers=4
                ),
                (1, 1, 1, 1),
            )

    def test_missing_dangling_directory_fifo_and_oversized_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "missing.json"
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                audit._resolve_config_shadow_budgets(
                    _config(missing), shadow_experts=4, num_layers=4
                )
            dangling = root / "dangling.json"
            dangling.symlink_to(missing)
            with self.assertRaisesRegex(ValueError, "cannot be read"):
                audit._resolve_config_shadow_budgets(
                    _config(dangling), shadow_experts=4, num_layers=4
                )
            directory = root / "profile-dir"
            directory.mkdir()
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                audit._resolve_config_shadow_budgets(
                    _config(directory), shadow_experts=4, num_layers=4
                )
            fifo = root / "profile.fifo"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                audit._resolve_config_shadow_budgets(
                    _config(fifo), shadow_experts=4, num_layers=4
                )
            fifo_link = root / "profile-fifo-link"
            fifo_link.symlink_to(fifo)
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                audit._resolve_config_shadow_budgets(
                    _config(fifo_link), shadow_experts=4, num_layers=4
                )
            oversized = root / "oversized.json"
            with oversized.open("wb") as stream:
                stream.truncate(audit.MAX_EP_SHADOW_PROFILE_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                audit._resolve_config_shadow_budgets(
                    _config(oversized), shadow_experts=4, num_layers=4
                )
            oversized_link = root / "oversized-link.json"
            oversized_link.symlink_to(oversized)
            with self.assertRaisesRegex(ValueError, "exceeds 128 MiB"):
                audit._resolve_config_shadow_budgets(
                    _config(oversized_link), shadow_experts=4, num_layers=4
                )

    def test_plan_resolver_profile_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "profile.fifo"
            os.mkfifo(fifo)
            params = SimpleNamespace(
                _ep_shadow_layer_budgets=lambda: None,
                ep_shadow_profile=str(fifo),
            )
            with self.assertRaisesRegex(ValueError, "must be a regular file"):
                audit._resolve_plan_shadow_budgets(
                    SimpleNamespace(parameters=params), shadow_experts=4, num_layers=4
                )

    def test_atomic_path_replacement_after_open_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "profile.json"
            _write_profile(path)
            replacement = root / "profile-new.json"
            _write_profile(replacement)
            real_fstat = os.fstat
            calls = 0

            def replacing_fstat(fd):
                nonlocal calls
                result = real_fstat(fd)
                calls += 1
                if calls == 2:
                    os.replace(replacement, path)
                return result

            with mock.patch.object(audit.os, "fstat", side_effect=replacing_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._resolve_config_shadow_budgets(
                        _config(path), shadow_experts=4, num_layers=4
                    )

    def test_path_removal_after_read_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            _write_profile(path)
            real_fstat = os.fstat
            calls = 0

            def removing_fstat(fd):
                nonlocal calls
                result = real_fstat(fd)
                calls += 1
                if calls == 2:
                    path.unlink()
                return result

            with mock.patch.object(audit.os, "fstat", side_effect=removing_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._resolve_config_shadow_budgets(
                        _config(path), shadow_experts=4, num_layers=4
                    )

    def test_ctime_only_path_change_after_close_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            _write_profile(path)
            real_fstat = os.fstat
            calls = 0

            def ctime_only_fstat(fd):
                nonlocal calls
                info = real_fstat(fd)
                calls += 1
                if calls == 2:
                    return SimpleNamespace(
                        st_mode=info.st_mode,
                        st_dev=info.st_dev,
                        st_ino=info.st_ino,
                        st_size=info.st_size,
                        st_mtime_ns=info.st_mtime_ns,
                        st_ctime_ns=info.st_ctime_ns + 1,
                    )
                return info

            with mock.patch.object(audit.os, "fstat", side_effect=ctime_only_fstat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._resolve_config_shadow_budgets(
                        _config(path), shadow_experts=4, num_layers=4
                    )

    def test_regular_to_symlink_same_inode_swap_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "profile.json"
            _write_profile(path)
            real_close = os.close

            def swapping_close(fd):
                target = root / "profile-target.json"
                os.rename(path, target)
                path.symlink_to(target)
                return real_close(fd)

            with mock.patch.object(audit.os, "close", side_effect=swapping_close):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._resolve_config_shadow_budgets(
                        _config(path), shadow_experts=4, num_layers=4
                    )

    def test_regular_to_symlink_entry_swap_after_stat_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "profile.json"
            _write_profile(path)
            hardlink = root / "profile-hardlink.json"
            os.link(path, hardlink)
            symlink = root / "profile-symlink.json"
            symlink.symlink_to(hardlink)
            real_stat = os.stat

            def swapping_stat(target, *args, **kwargs):
                result = real_stat(target, *args, **kwargs)
                if Path(target) == path:
                    os.replace(symlink, path)
                return result

            with mock.patch.object(audit.os, "stat", side_effect=swapping_stat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._resolve_config_shadow_budgets(
                        _config(path), shadow_experts=4, num_layers=4
                    )
            self.assertTrue(path.is_symlink())

    def test_stable_symlink_target_swap_between_post_stat_and_final_lstat_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "profile-target.json"
            _write_profile(target)
            link = root / "profile.json"
            link.symlink_to(target)
            replacement = root / "profile-replacement.json"
            replacement.write_text(
                json.dumps({"shadow_experts": [2, 2, 2, 2]}), encoding="utf-8"
            )
            real_stat = os.stat
            swapped = False

            def swapping_stat(target_path, *args, **kwargs):
                nonlocal swapped
                result = real_stat(target_path, *args, **kwargs)
                if (
                    not swapped
                    and isinstance(target_path, (str, bytes, os.PathLike))
                    and Path(target_path) == link
                ):
                    os.replace(replacement, target)
                    swapped = True
                return result

            with mock.patch.object(audit.os, "stat", side_effect=swapping_stat):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    audit._resolve_config_shadow_budgets(
                        _config(link), shadow_experts=4, num_layers=4
                    )
            self.assertTrue(swapped)

    def test_post_precheck_swap_parses_validated_snapshot_without_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "profile.json"
            _write_profile(path)
            replacement = root / "profile-new.json"
            replacement.write_text(
                json.dumps({"shadow_experts": [2, 2, 2, 2]}), encoding="utf-8"
            )
            real_precheck = audit._require_regular_ep_shadow_profile_path

            def swapping_precheck(profile_path):
                snapshot = real_precheck(profile_path)
                os.replace(replacement, path)
                return snapshot

            with mock.patch.object(
                audit, "_require_regular_ep_shadow_profile_path", side_effect=swapping_precheck
            ):
                self.assertEqual(
                    audit._resolve_config_shadow_budgets(
                        _config(path), shadow_experts=4, num_layers=4
                    ),
                    (1, 1, 1, 1),
                )
            self.assertEqual(
                audit._resolve_config_shadow_budgets(
                    _config(path), shadow_experts=4, num_layers=4
                ),
                (2, 2, 2, 2),
            )

    def test_post_precheck_fifo_swap_does_not_reopen_or_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "profile.json"
            _write_profile(path)
            fifo = root / "profile.fifo"
            os.mkfifo(fifo)
            real_precheck = audit._require_regular_ep_shadow_profile_path

            def swapping_precheck(profile_path):
                snapshot = real_precheck(profile_path)
                os.replace(fifo, path)
                return snapshot

            with mock.patch.object(
                audit, "_require_regular_ep_shadow_profile_path", side_effect=swapping_precheck
            ):
                self.assertEqual(
                    audit._resolve_config_shadow_budgets(
                        _config(path), shadow_experts=4, num_layers=4
                    ),
                    (1, 1, 1, 1),
                )

    def test_plan_post_precheck_swap_parses_snapshot_without_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "profile.json"
            _write_profile(path)
            replacement = root / "profile-new.json"
            replacement.write_text(
                json.dumps({"shadow_experts": [2, 2, 2, 2]}), encoding="utf-8"
            )
            real_precheck = audit._require_regular_ep_shadow_profile_path

            def swapping_precheck(profile_path):
                snapshot = real_precheck(profile_path)
                os.replace(replacement, path)
                return snapshot

            params = SimpleNamespace(
                _ep_shadow_layer_budgets=lambda: None,
                ep_shadow_profile=str(path),
            )
            with mock.patch.object(
                audit, "_require_regular_ep_shadow_profile_path", side_effect=swapping_precheck
            ):
                self.assertEqual(
                    audit._resolve_plan_shadow_budgets(
                        SimpleNamespace(parameters=params), shadow_experts=4, num_layers=4
                    ),
                    (1, 1, 1, 1),
                )

    def test_explicit_budgets_precedence_and_native_none_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "profile.fifo"
            os.mkfifo(fifo)
            explicit = SimpleNamespace(
                ep_shadow_layer_budgets=(1, 0, 1, 0),
                ep_shadow_profile=str(fifo),
            )
            self.assertEqual(
                audit._resolve_config_shadow_budgets(
                    explicit, shadow_experts=4, num_layers=4
                ),
                (1, 0, 1, 0),
            )
            native = SimpleNamespace(ep_shadow_profile=None)
            self.assertIsNone(
                audit._resolve_config_shadow_budgets(
                    native, shadow_experts=4, num_layers=4
                )
            )


if __name__ == "__main__":
    unittest.main()

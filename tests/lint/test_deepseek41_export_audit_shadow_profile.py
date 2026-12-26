# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for configured shadow-profile fail-closed budget resolution."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXPORT_AUDIT_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/export_audit.py"
_KEEP_FUNCTIONS = {
    "_shadow_profile_identity",
    "_shadow_profile_path_identity",
    "_require_regular_ep_shadow_profile_path",
    "_resolve_config_shadow_budgets",
    "_resolve_plan_shadow_budgets",
}


def _load_helpers():
    tree = ast.parse(EXPORT_AUDIT_PATH.read_text(encoding="utf-8"), filename="export_audit.py")
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in _KEEP_FUNCTIONS]
    calls = []
    presets = []

    def parse_profile_bytes(raw_bytes, *, num_layers, max_shadow_experts, path):
        calls.append(("profile", Path(path), num_layers, max_shadow_experts))
        if Path(path).name == "no_budgets.json":
            return None
        return tuple(1 for _ in range(num_layers))

    def preset(preset_name, *, num_layers, max_per_layer):
        presets.append((preset_name, num_layers, max_per_layer))
        return tuple(min(2, max_per_layer) for _ in range(num_layers))

    def validate(raw, *, shadow_experts, num_layers):
        if len(raw) != num_layers:
            raise ValueError("wrong layer count")
        return tuple(raw)

    namespace = {
        "Any": Any,
        "MAX_ELASTIC_EP_SHADOW_EXPERTS": 64,
        "MAX_EP_SHADOW_PROFILE_BYTES": 128 << 20,
        "Path": Path,
        "os": os,
        "stat": __import__("stat"),
        "preset_layer_budgets": preset,
        "parse_ep_shadow_layer_budgets_bytes": parse_profile_bytes,
        "_validate_strict_layer_budgets": validate,
        "__calls": calls,
        "__presets": presets,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "export_audit.py", "exec"), namespace)
    return namespace


class ExportAuditShadowProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ns = _load_helpers()
        self.config_resolver = self.ns["_resolve_config_shadow_budgets"]
        self.plan_resolver = self.ns["_resolve_plan_shadow_budgets"]
        self.calls = self.ns["__calls"]
        self.presets = self.ns["__presets"]

    def _resolvers(self, profile: str, *, preset: str | None = "k4"):
        config = SimpleNamespace(
            ep_shadow_experts=8,
            ep_shadow_profile=profile,
            ep_shadow_layer_experts=preset,
        )
        return (
            lambda: self.config_resolver(config, shadow_experts=8, num_layers=2),
            lambda: self.plan_resolver(
                SimpleNamespace(parameters=config), shadow_experts=8, num_layers=2,
            ),
        )

    def test_missing_nonregular_and_dangling_profiles_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "profile.fifo"
            os.mkfifo(fifo)
            dangling = root / "dangling.json"
            dangling.symlink_to(root / "missing-target.json")
            loop = root / "loop.json"
            loop.symlink_to(loop)
            candidates = (
                str(root / "missing.json"),
                str(fifo),
                str(root),
                str(dangling),
                str(loop),
            )
            for profile in candidates:
                for label, call in zip(("config", "plan"), self._resolvers(profile)):
                    with self.subTest(profile=profile, resolver=label):
                        with self.assertRaises(ValueError):
                            call()
            self.assertEqual(self.calls, [])
            self.assertEqual(self.presets, [])

    def test_regular_profile_symlink_and_preset_fallback_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = root / "profile.json"
            profile.write_text('{"shadow_experts": [1, 1]}', encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(profile)
            config_call, plan_call = self._resolvers(str(link))
            self.assertEqual(config_call(), (1, 1))
            self.assertEqual(plan_call(), (1, 1))
            self.assertEqual(
                self.calls,
                [("profile", link, 2, 8), ("profile", link, 2, 8)],
            )
            self.assertEqual(self.presets, [])

    def test_profile_without_budgets_allows_preset_and_absent_profile_uses_preset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = root / "no_budgets.json"
            profile.write_text('{"counts": []}', encoding="utf-8")
            config_call, plan_call = self._resolvers(str(profile))
            self.assertEqual(config_call(), (2, 2))
            self.assertEqual(plan_call(), (2, 2))
            self.assertEqual(len(self.calls), 2)
            self.assertEqual(len(self.presets), 2)
            self.calls.clear()
            self.presets.clear()
            for profile_value in (None, "", "   "):
                config_call, plan_call = self._resolvers(profile_value)
                self.assertEqual(config_call(), (2, 2))
                self.assertEqual(plan_call(), (2, 2))
            self.assertEqual(self.calls, [])
            self.assertEqual(len(self.presets), 6)

    def test_callable_resolver_precedence_is_unchanged(self) -> None:
        config = SimpleNamespace(
            ep_shadow_experts=8,
            ep_shadow_profile="/nonexistent/ignored.json",
            ep_shadow_layer_budgets=lambda: (0, 3),
            ep_shadow_layer_experts="k4",
        )
        self.assertEqual(self.config_resolver(config, shadow_experts=8, num_layers=2), (0, 3))
        self.assertEqual(
            self.plan_resolver(SimpleNamespace(parameters=config), shadow_experts=8, num_layers=2),
            (0, 3),
        )
        self.assertEqual(self.calls, [])
        self.assertEqual(self.presets, [])


    def test_plan_callable_none_falls_through_to_config_profile_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "profile.fifo"
            os.mkfifo(fifo)
            for profile in (str(root / "missing.json"), str(fifo)):
                params = SimpleNamespace(
                    ep_shadow_experts=8,
                    ep_shadow_profile=profile,
                    ep_shadow_layer_experts="k4",
                    _ep_shadow_layer_budgets=lambda: None,
                )
                with self.assertRaises(ValueError):
                    self.plan_resolver(
                        SimpleNamespace(parameters=params), shadow_experts=8, num_layers=2,
                    )
            valid = root / "profile.json"
            valid.write_text('{"shadow_experts": [1, 1]}', encoding="utf-8")
            params = SimpleNamespace(
                ep_shadow_experts=8,
                ep_shadow_profile=str(valid),
                ep_shadow_layer_experts="k4",
                _ep_shadow_layer_budgets=lambda: None,
            )
            self.assertEqual(
                self.plan_resolver(
                    SimpleNamespace(parameters=params), shadow_experts=8, num_layers=2,
                ),
                (1, 1),
            )
            params = SimpleNamespace(
                ep_shadow_experts=8,
                ep_shadow_profile=None,
                ep_shadow_layer_experts=None,
                _ep_shadow_layer_budgets=lambda: None,
            )
            self.assertIsNone(
                self.plan_resolver(
                    SimpleNamespace(parameters=params), shadow_experts=8, num_layers=2,
                )
            )
            self.assertEqual(self.calls, [("profile", valid, 2, 8)])
            self.assertEqual(self.presets, [])


if __name__ == "__main__":
    unittest.main()

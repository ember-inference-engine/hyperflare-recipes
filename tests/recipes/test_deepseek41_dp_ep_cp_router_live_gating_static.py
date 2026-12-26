# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks for DP-EP CP prefill router live-row gating."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"


def _exec_functions(path: Path, names: set[str]) -> dict[str, object]:
    """Compile selected top-level constants and functions without importing torch."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & names:
                selected.append(node)
    module = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, object] = {}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


class TestDpEpCpLiveGating(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ns = _exec_functions(
            DECODER_PATH,
            {
                "_DP_EP_CP_ROUTER_LIVE_GATING_MIN_ROWS",
                "_dp_ep_cp_benchmark_live_tokens",
                "_dp_ep_cp_router_live_gating_enabled",
            },
        )

    def test_router_gating_policy(self) -> None:
        self.assertEqual(self.ns["_DP_EP_CP_ROUTER_LIVE_GATING_MIN_ROWS"], 32)
        enabled = self.ns["_dp_ep_cp_router_live_gating_enabled"]
        self.assertFalse(enabled("prefill", 31, has_live_counts=True))
        self.assertTrue(enabled("prefill", 32, has_live_counts=True))
        self.assertTrue(enabled("prefill", 64, has_live_counts=True))
        self.assertTrue(enabled("prefill", 256, has_live_counts=True))
        self.assertFalse(enabled("prefill", 64, has_live_counts=False))
        self.assertFalse(enabled("decode", 256, has_live_counts=True))
        with self.assertRaises(ValueError):
            enabled("prefill", True, has_live_counts=True)

    def test_benchmark_live_tokens_bounds(self) -> None:
        bench = self.ns["_dp_ep_cp_benchmark_live_tokens"]
        self.assertEqual(bench(1), 1)
        self.assertEqual(bench(32), 21)
        self.assertEqual(bench(64), 42)
        self.assertEqual(bench(128), 85)
        for rows in (192, 193, 256, 384, 512, 1536):
            self.assertEqual(bench(rows), max(128, (rows * 2) // 3))
        for rows in (1, 2, 31, 32, 63, 64, 128, 191, 192, 256, 1536):
            self.assertLessEqual(bench(rows), rows)
        with self.assertRaises(ValueError):
            bench(0)
        with self.assertRaises(ValueError):
            bench(True)

    def test_prepared_layer_wires_helpers_into_dp_ep_cp_branch(self) -> None:
        tree = ast.parse(DECODER_PATH.read_text(encoding="utf-8"), filename=str(DECODER_PATH))
        layer = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "PreparedLayer"
        )
        init = next(
            node for node in layer.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        cp_branches = []
        for node in ast.walk(init):
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Attribute)
                and isinstance(node.test.value, ast.Name)
                and node.test.value.id == "self"
                and node.test.attr == "dp_ep_cp"
            ):
                cp_branches.append(node)
        source = DECODER_PATH.read_text(encoding="utf-8")
        bodies = [ast.get_source_segment(source, node) or "" for node in cp_branches]
        body = next((text for text in bodies if "weights.experts.router" in text), None)
        self.assertIsNotNone(body)
        self.assertIn("_dp_ep_cp_router_live_gating_enabled(", body)
        self.assertIn("_dp_ep_cp_benchmark_live_tokens(st)", body)
        self.assertIn("**router_live_kwargs", body)

    def test_dp_ep_cp_runtime_routes_halves_through_live_forwarding_helper(self) -> None:
        tree = ast.parse(DECODER_PATH.read_text(encoding="utf-8"), filename=str(DECODER_PATH))
        layer = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "PreparedLayer"
        )
        methods = {
            node.name: node for node in layer.body
            if isinstance(node, ast.FunctionDef)
        }
        self.assertIn("_run_dp_ep_cp", methods)
        self.assertIn("_run_shared_half", {
            node.name for node in methods["_run_dp_ep_cp"].body
            if isinstance(node, ast.FunctionDef)
        })
        route_half = next(
            node for node in methods["_run_dp_ep_cp"].body
            if isinstance(node, ast.FunctionDef) and node.name == "_route_half"
        )
        route_source = ast.get_source_segment(
            DECODER_PATH.read_text(encoding="utf-8"), route_half
        ) or ""
        self.assertIn('{"live_tokens": live_h}', route_source)
        self.assertIn('getattr(self.router_projection, "live_tokens_gating", False)', route_source)
        self.assertIn("live_h is not None", route_source)
        self.assertIn("self.router_projection(norm_h, **router_proj_live_kwargs)", route_source)
        # Every _route_half call site in _run_dp_ep_cp forwards a half live count
        # (live_a/live_b), including both strips of the dual-channel TBO branch.
        route_calls = [
            node for node in ast.walk(methods["_run_dp_ep_cp"])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_route_half"
        ]
        self.assertGreaterEqual(len(route_calls), 4)
        for call in route_calls:
            self.assertEqual(len(call.args), 3)
            self.assertIsInstance(call.args[2], ast.Name)
            self.assertIn(call.args[2].id, {"live_a", "live_b"})
        # __call__ dispatches dp_ep_cp layers directly to _run_dp_ep_cp.
        call_method = methods["__call__"]
        call_source = ast.get_source_segment(
            DECODER_PATH.read_text(encoding="utf-8"), call_method
        ) or ""
        self.assertIn("if getattr(self, \"dp_ep_cp\", False):", call_source)
        self.assertIn("return self._run_dp_ep_cp(", call_source)


if __name__ == "__main__":
    unittest.main()

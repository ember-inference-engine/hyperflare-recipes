# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib checks for DP-EP CP prefill mHC live-row gating."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"


def _exec_functions(path: Path, names: set[str]) -> dict[str, object]:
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


class TestDpEpCpMhcLiveGating(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ns = _exec_functions(
            DECODER_PATH,
            {
                "_DP_EP_CP_MHC_LIVE_GATING_MIN_ROWS",
                "_dp_ep_cp_mhc_benchmark_live_tokens",
                "_dp_ep_cp_mhc_live_gating_enabled",
            },
        )
        cls.source = DECODER_PATH.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source, filename=str(DECODER_PATH))
        cls.layer = next(
            node for node in cls.tree.body
            if isinstance(node, ast.ClassDef) and node.name == "PreparedLayer"
        )
        cls.methods = {
            node.name: node for node in cls.layer.body
            if isinstance(node, ast.FunctionDef)
        }

    def test_gating_policy(self) -> None:
        self.assertEqual(self.ns["_DP_EP_CP_MHC_LIVE_GATING_MIN_ROWS"], 32)
        enabled = self.ns["_dp_ep_cp_mhc_live_gating_enabled"]
        self.assertFalse(enabled("prefill", 31, has_live_counts=True))
        self.assertTrue(enabled("prefill", 32, has_live_counts=True))
        self.assertTrue(enabled("prefill", 192, has_live_counts=True))
        self.assertFalse(enabled("prefill", 64, has_live_counts=False))
        self.assertFalse(enabled("decode", 64, has_live_counts=True))
        self.assertFalse(enabled("verify", 64, has_live_counts=True))
        with self.assertRaises(ValueError):
            enabled("prefill", True, has_live_counts=True)

    def test_benchmark_live_tokens_bounds_and_legacy_equivalence(self) -> None:
        bench = self.ns["_dp_ep_cp_mhc_benchmark_live_tokens"]
        self.assertEqual(bench(1), 1)
        self.assertEqual(bench(32), 21)
        self.assertEqual(bench(64), 42)
        self.assertEqual(bench(128), 85)
        self.assertEqual(bench(191), 127)
        for rows in (192, 193, 256, 384, 512, 1536):
            self.assertEqual(bench(rows), max(128, (rows * 2) // 3))
        for rows in (1, 2, 31, 32, 63, 64, 128, 191, 192, 256, 1536):
            self.assertLessEqual(bench(rows), rows)
        for bad in (0, -1, True, 64.0, "64"):
            with self.assertRaises(ValueError):
                bench(bad)

    def test_constructor_wires_cp_mhc_gating_into_attention_ffn_and_post(self) -> None:
        init_source = ast.get_source_segment(self.source, self.methods["__init__"]) or ""
        self.assertIn(
            "_dp_ep_cp_mhc_live_gating_enabled(\n"
            "                mode, self.shard_tokens, has_live_counts=has_live_counts",
            init_source,
        )
        self.assertIn(
            "benchmark_live_tokens\": _dp_ep_cp_mhc_benchmark_live_tokens(self.shard_tokens)",
            init_source,
        )
        # Both lagged mHC pre/post modules in the dp_ep_cp branch receive the
        # device gating options; the deferred/lag-free paths without dp_ep_cp
        # are unchanged.
        self.assertEqual(init_source.count("**cp_mhc_live_kwargs, **options"), 2)
        self.assertIn(
            "self.post = None if defer_post else PreparedMHCPost(\n"
            "                s.mlp_output[:st], ffn_hc_scratch.residual, ffn_hc_scratch.post, ffn_hc_scratch.comb,\n"
            "                s.residual[:st], session=session, name=name + \".post\",\n"
            "                live_tokens_gating=cp_mhc_live_enabled)",
            init_source,
        )
        # The switch is confined to dp_ep_cp + prefill + live counts + st>=32;
        # non-CP baseline gating flags remain untouched.
        self.assertIn("cp_mhc_live_enabled = bool(\n            self.dp_ep_cp", init_source)

    def test_dp_ep_cp_runtime_forwards_half_live_counts_to_every_mhc_call(self) -> None:
        run = self.methods["_run_dp_ep_cp"]
        helper = next(
            node for node in run.body
            if isinstance(node, ast.FunctionDef) and node.name == "_mhc_live_kwargs"
        )
        helper_source = ast.get_source_segment(self.source, helper) or ""
        self.assertIn('{"live_tokens": live_h}', helper_source)
        self.assertIn("live_h is not None", helper_source)
        self.assertIn('getattr(module, "live_tokens_gating", False)', helper_source)

        expected_live = {
            "attention_hc": {"inc_a": "live_a", "inc_b": "live_b"},
            "ffn_hc": {"att_a": "live_a", "att_b": "live_b"},
            "post": {"mlp_a": "live_a", "mlp_b": "live_b"},
        }
        observed = {name: [] for name in expected_live}
        for node in ast.walk(run):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            receiver = node.func.value
            if not (isinstance(receiver, ast.Name) and receiver.id == "self"):
                continue
            attr = node.func.attr
            if attr not in expected_live:
                continue
            # Identify the half from the first positional input.
            first = node.args[0]
            if isinstance(first, ast.Starred):
                first = first.value
            self.assertIsInstance(first, ast.Name)
            live_var = expected_live[attr].get(first.id)
            self.assertIsNotNone(live_var, f"unexpected {attr} input {first.id}")
            forwarded = [
                kw.value for kw in node.keywords
                if kw.arg is None and isinstance(kw.value, ast.Call)
                and isinstance(kw.value.func, ast.Name)
                and kw.value.func.id == "_mhc_live_kwargs"
            ]
            self.assertEqual(len(forwarded), 1, f"{attr} call missing live forwarding")
            call = forwarded[0]
            self.assertEqual(len(call.args), 2)
            module = call.args[0]
            self.assertIsInstance(module, ast.Attribute)
            self.assertEqual(module.attr, attr)
            self.assertIsInstance(call.args[1], ast.Name)
            self.assertEqual(call.args[1].id, live_var)
            observed[attr].append(live_var)

        self.assertEqual(observed["attention_hc"].count("live_a"), 2)
        self.assertEqual(observed["attention_hc"].count("live_b"), 3)
        self.assertEqual(observed["ffn_hc"].count("live_a"), 3)
        self.assertEqual(observed["ffn_hc"].count("live_b"), 2)
        self.assertEqual(observed["post"], ["live_a", "live_b"])
        # The runtime path still rejects/delegates non-dp_ep_cp layers before
        # these calls; this contract is scoped to the direct dp_ep_cp dispatch.
        call_source = ast.get_source_segment(self.source, self.methods["__call__"]) or ""
        self.assertIn("if getattr(self, \"dp_ep_cp\", False):", call_source)
        self.assertIn("return self._run_dp_ep_cp(", call_source)


if __name__ == "__main__":
    unittest.main()

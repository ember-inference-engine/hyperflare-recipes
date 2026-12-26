# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib tests for graph-derived verify-TBO default floor wiring."""

from __future__ import annotations

import ast
import pathlib
import types
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PKG = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41"
RECIPE_PATH = PKG / "recipe.py"
BOOTSTRAP_PATH = PKG / "bootstrap.py"
EXPORT_AUDIT_PATH = PKG / "export_audit.py"


def _load_recipe_methods() -> dict:
    tree = ast.parse(RECIPE_PATH.read_text(encoding="utf-8"), filename="recipe.py")
    names = {
        "effective_dp_ep_verify_tbo_min_tokens",
        "effective_ep_slab_max_local_tokens",
        "effective_ep_tbo_slab_max_local_tokens",
        "effective_ep_max_local_tokens",
    }
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "DeepSeek41Parameters":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in names:
                    nodes.append(item)
    ns = {"DP_EP_VERIFY_TBO_MIN_TOKENS": 627, "EP_MAX_LOCAL_TOKENS": 4096}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "recipe_methods.py", "exec"), ns)
    return ns


class TestVerifyTboGraphFloorStatic(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ns = _load_recipe_methods()

    def _make_params(
        self,
        *,
        verify_tbo: bool = True,
        floor: int = 627,
        decode: int = 512,
        prefill: int = 4096,
        prefill_tbo: bool = False,
        widths: tuple[int, ...] = (2, 4, 8),
        speculation: bool = True,
        overlap: bool = True,
        explicit_floor: bool = False,
        hetero: int = 0,
    ) -> types.SimpleNamespace:
        p = types.SimpleNamespace(
            dp_ep=True,
            dp_ep_prefill_tbo=prefill_tbo,
            dp_ep_verify_tbo=verify_tbo,
            dp_ep_verify_tbo_min_tokens=floor,
            dp_ep_coexec_prefill=False,
            ep_hetero_recv_tokens=hetero,
            prefill_chunk=4096,
            stream_overlap=types.SimpleNamespace(enabled=overlap),
            _ep_token_envelopes=lambda _w: (prefill, decode, hetero // 4),
        )
        if speculation:
            p.speculation = types.SimpleNamespace(widths=widths)
        if explicit_floor:
            p._dp_ep_verify_tbo_min_tokens_explicit = True
        for name in (
            "effective_dp_ep_verify_tbo_min_tokens",
            "effective_ep_slab_max_local_tokens",
            "effective_ep_tbo_slab_max_local_tokens",
            "effective_ep_max_local_tokens",
        ):
            setattr(p, name, types.MethodType(self.ns[name], p))
        return p

    def test_default_floor_derives_from_actual_catalog_envelope(self) -> None:
        effective = self.ns["effective_dp_ep_verify_tbo_min_tokens"]
        self.assertEqual(effective(self._make_params(decode=512), 4), 512)
        self.assertEqual(effective(self._make_params(decode=320), 4), 320)
        self.assertEqual(effective(self._make_params(decode=640), 4), 627)
        self.assertEqual(effective(self._make_params(decode=78), 4), 78)
        self.assertEqual(effective(self._make_params(decode=77), 4), 627)
        # Disabled TBO, disabled stream overlap, non-speculative catalogs, and explicit lower floors are unchanged.
        self.assertEqual(effective(self._make_params(verify_tbo=False, decode=512), 4), 627)
        self.assertEqual(effective(self._make_params(overlap=False, decode=512), 4), 627)
        self.assertEqual(effective(self._make_params(speculation=False, decode=512), 4), 627)
        self.assertEqual(effective(self._make_params(widths=(1,), decode=512), 4), 627)
        self.assertEqual(effective(self._make_params(floor=192, decode=512), 4), 192)
        self.assertEqual(effective(self._make_params(floor=300, decode=512), 4), 300)
        self.assertEqual(effective(self._make_params(floor=78, decode=64), 4), 78)
        # Explicit --dp-ep-verify-tbo-min-tokens 627 must not be auto-capped; nor may
        # floor derivation fire when stream overlap is disabled (verify TBO cannot run).
        self.assertEqual(
            effective(self._make_params(decode=512, explicit_floor=True), 4), 627
        )
        self.assertEqual(
            effective(self._make_params(decode=512, overlap=False), 4), 627
        )

    def test_derived_floor_reaches_slab_manifest_boundaries(self) -> None:
        slab = self.ns["effective_ep_slab_max_local_tokens"]
        tbo_slab = self.ns["effective_ep_tbo_slab_max_local_tokens"]
        max_local = self.ns["effective_ep_max_local_tokens"]

        derived = self._make_params(decode=512)
        self.assertEqual(derived.effective_dp_ep_verify_tbo_min_tokens(4), 512)
        self.assertEqual(tbo_slab(derived, 4), 256)
        self.assertEqual(max_local(derived, 4), 511)
        self.assertEqual(slab(derived, 4), 4096)

        # A non-speculative top envelope below 627 keeps the explicit 627 floor and no split.
        old_floor = self._make_params(speculation=False, decode=512)
        self.assertEqual(old_floor.effective_dp_ep_verify_tbo_min_tokens(4), 627)
        self.assertEqual(tbo_slab(old_floor, 4), 0)
        self.assertEqual(max_local(old_floor, 4), 4096)

        explicit = self._make_params(floor=192, decode=512)
        self.assertEqual(explicit.effective_dp_ep_verify_tbo_min_tokens(4), 192)
        self.assertEqual(tbo_slab(explicit, 4), 256)
        self.assertEqual(max_local(explicit, 4), 191)

        prefill = self._make_params(prefill_tbo=True, decode=512)
        self.assertEqual(tbo_slab(prefill, 4), 2048)
        self.assertEqual(max_local(prefill, 4), 511)

    def test_manifest_bootstrap_and_export_audit_use_effective_floor(self) -> None:
        tree = ast.parse(BOOTSTRAP_PATH.read_text(encoding="utf-8"), filename="bootstrap.py")
        prop = None
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "PreparationConfig":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "dp_ep_verify_tbo_min_tokens":
                        prop = item
        self.assertIsNotNone(prop)
        ns: dict = {}
        exec(compile(ast.Module(body=[prop], type_ignores=[]), "bootstrap_prop.py", "exec"), ns)
        fn = ns["dp_ep_verify_tbo_min_tokens"]
        if isinstance(fn, property):
            fn = fn.fget
        stub = types.SimpleNamespace(
            devices=(0, 1, 2, 3),
            parameters=types.SimpleNamespace(
                dp_ep_verify_tbo_min_tokens=627,
                effective_dp_ep_verify_tbo_min_tokens=lambda world=None: 512 if world == 4 else 627,
            )
        )
        self.assertEqual(fn(stub), 512)
        raw_stub = types.SimpleNamespace(
            devices=(0, 1, 2, 3),
            parameters=types.SimpleNamespace(dp_ep_verify_tbo_min_tokens=627)
        )
        self.assertEqual(fn(raw_stub), 627)

        recipe_src = RECIPE_PATH.read_text(encoding="utf-8")
        audit_src = EXPORT_AUDIT_PATH.read_text(encoding="utf-8")
        self.assertIn("verify_tbo_min_tokens = self.effective_dp_ep_verify_tbo_min_tokens(world_size)", recipe_src)
        self.assertIn('("dp_ep_verify_tbo", "--dp-ep-verify-tbo", False)', recipe_src)
        self.assertIn("effective_dp_ep_verify_tbo_min_tokens", audit_src)
        self.assertIn("verify_tbo_min = effective_verify_tbo_min(world_size)", audit_src)
        self.assertIn(
            'if "--dp-ep-verify-tbo-min-tokens" in context.explicit_flags:', recipe_src
        )
        self.assertIn("_dp_ep_verify_tbo_min_tokens_explicit", recipe_src)
        self.assertIn("return int(effective(len(self.devices)))", BOOTSTRAP_PATH.read_text(encoding="utf-8"))

    def test_explicit_627_floor_omits_manifest_key_and_passes_gate(self) -> None:
        import importlib.util
        import sys

        gate_path = PKG / "manifest_gate.py"
        spec = importlib.util.spec_from_file_location(
            "_deepseek41_manifest_gate_tbo_test", gate_path,
            submodule_search_locations=[str(gate_path.parent)],
        )
        assert spec is not None and spec.loader is not None
        gate = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = gate
        spec.loader.exec_module(gate)
        payload = {
            "dp_ep": True,
            "ep_dispatch_codec": "mxfp8",
            "ep_combine_codec": "bf16",
            "ep_expert_layout": "interleaved",
            "ep_max_local_tokens": 4096,
            "dp_ep_verify_tbo": True,
        }
        explicit = gate.audit_export_manifest(
            payload,
            argv=("--dp-ep", "--dp-ep-verify-tbo", "--dp-ep-verify-tbo-min-tokens", "627"),
        )
        self.assertEqual(explicit.issues, ())


if __name__ == "__main__":
    unittest.main()

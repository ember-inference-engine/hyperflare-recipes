# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Static checks for zero-initialized DP-EP coexec helper live-count export ranges."""

from __future__ import annotations

import ast
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "hyperflare_recipes/recipes/deepseek41/ep_zero_live.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location("deepseek41_ep_zero_live", HELPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_HELPER_MODULE = _load_helper()
EP_HELPER_ZERO_LIVE_ATTRIBUTE = _HELPER_MODULE.EP_HELPER_ZERO_LIVE_ATTRIBUTE
ep_helper_zero_live_tensors = _HELPER_MODULE.ep_helper_zero_live_tensors

DECODER = ROOT / "hyperflare_recipes/recipes/deepseek41/decoder.py"
COLLECTIVES = ROOT / "hyperflare_recipes/components/collectives.py"
BOOTSTRAP = ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(), filename=str(path))


def _class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"missing class {name}")


def _method(tree: ast.Module, class_name: str, name: str) -> ast.FunctionDef:
    for child in _class(tree, class_name).body:
        if isinstance(child, ast.FunctionDef) and child.name == name:
            return child
    raise AssertionError(f"missing method {class_name}.{name}")


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


class EpHelperZeroLiveStatic(unittest.TestCase):
    def test_role_selection_dedupes_shared_runtime_tensor_and_byte_formula(self):
        self.assertEqual(EP_HELPER_ZERO_LIVE_ATTRIBUTE, "zero_live")
        # Fake 1-element int32 tensor: 4 bytes. Two helper layers in two coexec
        # forward graphs share one runtime-cached tensor via identity.
        shared = SimpleNamespace(nbytes=4, name="zero_live")
        nonzero_tail = SimpleNamespace(nbytes=4, name="ep_tail_live")
        helpers = (
            SimpleNamespace(zero_live=shared, ep_tail_live=nonzero_tail),
            SimpleNamespace(zero_live=shared, ep_tail_live=nonzero_tail),
        )
        forward_a = SimpleNamespace(decoder=SimpleNamespace(ep_helper_layers=helpers))
        forward_b = SimpleNamespace(decoder=SimpleNamespace(ep_helper_layers=(helpers[0],)))
        wrapped_a = SimpleNamespace(forward=forward_a)
        forwards = {
            "coexec_prefill4": forward_a,
            "coexec_prefill8": wrapped_a,
            "coexec_prefill16": forward_b,
            "decode1": SimpleNamespace(decoder=SimpleNamespace(ep_helper_layers=())),
            "prefill1": SimpleNamespace(decoder=None),
        }
        selected = ep_helper_zero_live_tensors(forwards)
        self.assertEqual(selected, (shared,))
        self.assertEqual(sum(t.nbytes for t in selected), 4)
        # Only zero_live is selected; nonzero tail counts stay stored.
        self.assertNotIn(nonzero_tail, selected)
        # Accumulate: no helper layers -> 0 B, a distinct cached tensor adds 4 B.
        self.assertEqual(ep_helper_zero_live_tensors({}), ())
        self.assertEqual(
            ep_helper_zero_live_tensors({"decode1": forwards["decode1"]}),
            (),
        )
        distinct = SimpleNamespace(nbytes=4, name="zero_live_alt_state")
        forward_c = SimpleNamespace(
            decoder=SimpleNamespace(
                ep_helper_layers=(SimpleNamespace(zero_live=distinct),),
            )
        )
        both = ep_helper_zero_live_tensors([forward_a, forward_c])
        self.assertEqual(both, (shared, distinct))
        self.assertEqual(sum(t.nbytes for t in both), 8)
        # Missing or None role is skipped rather than treated as a zero buffer.
        skipped = SimpleNamespace(
            decoder=SimpleNamespace(
                ep_helper_layers=(SimpleNamespace(zero_live=None), SimpleNamespace()),
            )
        )
        self.assertEqual(ep_helper_zero_live_tensors([skipped]), ())

    def test_decoder_allocates_zero_live_from_count_zero_and_never_mutates_it(self):
        tree = _parse(DECODER)
        helper = _class(tree, "PreparedEpHelperLayer")
        init = _method(tree, "PreparedEpHelperLayer", "__init__")
        zero_assigns = []
        for node in ast.walk(init):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                    and target.attr == EP_HELPER_ZERO_LIVE_ATTRIBUTE
                ):
                    zero_assigns.append(node.value)
        self.assertEqual(len(zero_assigns), 1)
        call = zero_assigns[0]
        self.assertIsInstance(call, ast.Call)
        self.assertIsInstance(call.func, ast.Attribute)
        self.assertEqual(call.func.attr, "live_count_tensor")
        self.assertEqual(len(call.args), 1)
        self.assertIsInstance(call.args[0], ast.Constant)
        self.assertEqual(call.args[0].value, 0)
        self.assertIn("self.ep_a2a.live_count_tensor(0)", ast.unparse(call))

        # zero_live is never reassigned on the helper instance after __init__.
        other_assigns = [
            node
            for node in ast.walk(helper)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
                and target.attr == EP_HELPER_ZERO_LIVE_ATTRIBUTE
                for target in node.targets
            )
            and node.value is not zero_assigns[0]
        ]
        self.assertEqual(other_assigns, [])
        # The only count-0 live_count_tensor call in decoder.py is this helper role.
        count_zero_calls = []
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "live_count_tensor"
            ):
                continue
            if (
                len(node.args) == 1
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == 0
            ):
                count_zero_calls.append(node)
        self.assertEqual(len(count_zero_calls), 1)
        self.assertIs(count_zero_calls[0], call)
        # Helper layers exist only for the encoder-only coexec EP-tail path.
        decoder_cls = _class(tree, "PreparedDecoder")
        decoder_init = _method(tree, "PreparedDecoder", "__init__")
        init_text = ast.unparse(decoder_init)
        self.assertIn("if self.encoder_only:", init_text)
        self.assertIn("if self.coexec_ep_tail:", init_text)
        self.assertIn("PreparedEpHelperLayer(", init_text)
        self.assertEqual(
            sum(
                1
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "PreparedEpHelperLayer"
            ),
            1,
        )
        decode_cls = _class(tree, "PreparedDecoder")
        self.assertIsNotNone(decode_cls)

    def test_collectives_live_count_tensor_allocates_persistent_empty_filled_count(self):
        tree = _parse(COLLECTIVES)
        init = _method(tree, "PreparedEpAllToAll", "__init__")
        default_assigns = [
            node
            for node in ast.walk(init)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
                and target.attr == "_default_live"
                for target in node.targets
            )
        ]
        self.assertEqual(len(default_assigns), 1)
        default_call = default_assigns[0].value
        self.assertIsInstance(default_call, ast.Call)
        self.assertEqual(default_call.func.attr, "live_count_tensor")
        self.assertEqual(
            ast.unparse(default_call.args[0]), "self.max_local_tokens"
        )
        method = _method(tree, "PreparedEpAllToAll", "live_count_tensor")
        method_text = ast.unparse(method)
        self.assertIn("persistent_empty((1,), torch.int32, self._device)", method_text)
        self.assertIn(".fill_(count)", method_text)
        self.assertIn("self._state.live_counts[count] = tensor", method_text)
        # No count-0 call site exists in collectives.py itself.
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "live_count_tensor"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == 0
            ):
                self.fail("unexpected count-0 live_count_tensor call in collectives.py")

    def test_prepare_rank_wires_helper_ranges(self):
        tree = _parse(BOOTSTRAP)
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module == "ep_zero_live"
            for alias in node.names
        }
        self.assertEqual(imported, {"ep_helper_zero_live_tensors"})
        prepare = _function(tree, "prepare_rank")
        matched = False
        for node in ast.walk(prepare):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "PreparedModel"
            ):
                continue
            for keyword in node.keywords:
                if keyword.arg != "export_zero_ranges":
                    continue
                text = ast.unparse(keyword.value)
                if "storage_ranges(ep_helper_zero_live_tensors(forwards))" in text:
                    matched = True
        self.assertTrue(matched)
        # Reference path does not call this main-path helper.
        reference = _function(tree, "_assemble_reference_prepared_model")
        reference_calls = [
            node
            for node in ast.walk(reference)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "ep_helper_zero_live_tensors"
        ]
        self.assertEqual(reference_calls, [])


if __name__ == "__main__":
    unittest.main()

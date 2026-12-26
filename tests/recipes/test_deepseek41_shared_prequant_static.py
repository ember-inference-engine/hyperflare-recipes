# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static checks for padded-tail shared MXFP8 prequant base reuse."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
DECODER_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"
MHC_OVERLAP_PATH = REPO_ROOT / "hyperflare_recipes" / "components" / "mhc_overlap.py"


def _tree() -> ast.Module:
    return ast.parse(DECODER_PATH.read_text(encoding="utf-8"), filename=str(DECODER_PATH))


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


def _method(tree: ast.Module, class_name: str, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise AssertionError(f"missing method {class_name}.{name}")


def _calls(node: ast.AST) -> list[str]:
    names = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            func = child.func
            if isinstance(func, ast.Name):
                names.append(func.id)
            elif isinstance(func, ast.Attribute):
                names.append(func.attr)
    return names


class TestSharedPrequantStatic(unittest.TestCase):
    def test_pad_tail_uses_functional_pad_and_skips_srows_padding(self):
        tree = _tree()
        pad = _function(tree, "_pad_tail_encoded_bases")
        calls = _calls(pad)
        self.assertIn("pad", calls)
        self.assertNotIn("full", calls)
        self.assertNotIn("zeros", calls)
        # tail_srows must stay a zero-copy slice, and padded MMA scales must
        # return the source slice directly when its tile count already matches.
        source = ast.unparse(pad)
        self.assertIn("tail_srows = srows[:, start:start + strip_len]", source)
        self.assertIn("if source_tiles == tail_tiles:", source)
        self.assertIn("tail_smma = smma[:, start_tile:start_tile + tail_tiles]", source)

    def test_slice_dispatch_uses_full_slice_and_partial_pad(self):
        tree = _tree()
        fn = _function(tree, "_slice_dp_ep_shared_encoded_bases")
        calls = _calls(fn)
        self.assertIn("_slice_encoded_bases", calls)
        self.assertIn("_pad_tail_encoded_bases", calls)
        # The old full-strip-only guard must remain removed.
        self.assertNotIn(
            "prequantized DP-EP strip slice requires full unpadded strips",
            DECODER_PATH.read_text(encoding="utf-8"),
        )

    def test_prepare_condition_allows_128_aligned_ep_strips(self):
        tree = _tree()
        prepare = _method(tree, "PreparedLayer", "__init__")
        source = ast.unparse(prepare)
        self.assertIn("can_slice_shared_prequant = not self.dp_ep", source)
        self.assertIn("self.ep_strip_tokens % 128 == 0", source)

    def test_producer_contract_documents_neutral_partial_tile_padding(self):
        source = MHC_OVERLAP_PATH.read_text(encoding="utf-8")
        self.assertIn("neutral UE8M0 127 (0x7F) on padded M-tile tail rows", source)
        self.assertIn("emit_mxfp8_mma", source)

    def test_all_dp_ep_ffn_paths_use_shared_tail_slicer(self):
        tree = _tree()
        for method in (
            "_run_dp_ep_ffn",
            "_run_dp_ep_ffn_tbo_dual_channel",
            "_run_dp_ep_ffn_tbo",
        ):
            calls = _calls(_method(tree, "PreparedLayer", method))
            self.assertIn(
                "_slice_dp_ep_shared_encoded_bases",
                calls,
                msg=f"{method} must slice/pad shared encoded bases per strip",
            )


if __name__ == "__main__":
    unittest.main()

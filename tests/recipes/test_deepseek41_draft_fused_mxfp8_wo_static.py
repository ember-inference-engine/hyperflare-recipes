# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for DeepSeek-V4.1 wide draft single-pass fused MXFP8 WO."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
ATTENTION_PATH = REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "attention.py"


def _exec_attention_symbols(names: set[str]) -> dict[str, object]:
    src = ATTENTION_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(ATTENTION_PATH))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    selected.append(node)
                    break
    module = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(module)
    ns: dict[str, object] = {}
    exec(compile(module, str(ATTENTION_PATH), "exec"), ns)
    return ns


class TestDeepSeek41DraftFusedMxfp8WoStatic(unittest.TestCase):
    def test_wide_extend_stage_qualifies_dspark_draft_matching_verify_cutoffs(self) -> None:
        ns = _exec_attention_symbols({"_EXTEND_HEAD_TOKEN_THRESHOLD", "_is_wide_extend_stage"})
        is_wide = ns["_is_wide_extend_stage"]

        # Wide-head (DP4+EP4 64H and TP2 32H) draft qualifies identically to verify/decode.
        for mode in ("decode", "verify", "draft"):
            for tokens in (1, 6, 12, 24, 32):
                self.assertFalse(is_wide(mode=mode, mla_tokens=tokens, heads=64))
            for tokens in (33, 36, 48, 96, 192, 384, 768, 1536):
                self.assertTrue(is_wide(mode=mode, mla_tokens=tokens, heads=64))
            for tokens in (1, 24, 32, 47):
                self.assertFalse(is_wide(mode=mode, mla_tokens=tokens, heads=32))
            for tokens in (48, 96, 192, 512):
                self.assertTrue(is_wide(mode=mode, mla_tokens=tokens, heads=32))

        # Narrow-head (TP3 24H, TP4 16H, TP8 8H) keeps decode split-KV and qualifies verify/draft.
        for heads in (8, 16, 24):
            for tokens in (1, 32, 64, 128, 512):
                self.assertFalse(is_wide(mode="decode", mla_tokens=tokens, heads=heads))
        for mode in ("verify", "draft"):
            for heads, cutoff in ((24, 128), (16, 128), (8, 192)):
                self.assertFalse(is_wide(mode=mode, mla_tokens=cutoff - 1, heads=heads))
                self.assertTrue(is_wide(mode=mode, mla_tokens=cutoff, heads=heads))

        # Prefill is handled explicitly outside _is_wide_extend_stage.
        for heads in (16, 64):
            for tokens in (1, 33, 128, 512):
                self.assertFalse(is_wide(mode="prefill", mla_tokens=tokens, heads=heads))

    def test_supports_fused_mxfp8_wo_preserves_dfly_exclusion_and_draft_live_gating_wiring(self) -> None:
        src = ATTENTION_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(ATTENTION_PATH))

        supports_fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_supports_fused_mxfp8_wo"
        )
        lines = src.splitlines()
        supports_src = "\n".join(lines[supports_fn.lineno - 1 : supports_fn.end_lineno])
        self.assertIn("not dfly_indexed", supports_src)
        self.assertIn("_is_wide_extend_stage(mode=mode, mla_tokens=mla_tokens, heads=heads)", supports_src)
        self.assertIn("mla_tokens > 32", supports_src)

        # PreparedAttention routes fused_mxfp8_wo stages to mla_mode='extend' and enables
        # mla_live_tokens_gating for mode='draft' when mla_mode is single-pass extend.
        self.assertIn('mla_mode = "extend" if (mode == "prefill" or self.fused_mxfp8_wo) else "decode"', src)
        self.assertIn('mode in ("verify", "prefill", "draft")', src)
        self.assertIn('mla_mode in ("extend", "verify", "draft_extend")', src)


if __name__ == "__main__":
    unittest.main()

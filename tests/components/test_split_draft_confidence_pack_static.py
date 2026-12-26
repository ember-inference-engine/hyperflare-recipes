# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib contracts for fused split-draft confidence packing."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLIT_DRAFT_PATH = REPO_ROOT / "hyperflare_recipes/components/split_draft.py"


def _find(node: ast.AST, name: str, kind: type[ast.AST]) -> ast.AST:
    for child in ast.walk(node):
        if isinstance(child, kind) and getattr(child, "name", None) == name:
            return child
    raise AssertionError(f"missing {kind.__name__} {name}")


def _simulate_pack(batch: int, depth: int, active: list[bool], first: list[int],
                   drafts: list[list[int]]) -> list[list[int]]:
    """Reference semantics for _pack_confidence_predecessors_kernel."""
    packed = [[0] * depth for _ in range(batch)]
    for row in range(batch):
        packed[row][0] = first[row] if active[row] else 0
        for position in range(1, depth):
            packed[row][position] = drafts[row][position - 1]
    return packed


def _simulate_features(hidden: list[list[list[float]]],
                       embedded: list[list[list[float]]]) -> list[list[list[float]]]:
    """Reference semantics for _pack_confidence_features_kernel."""
    packed = []
    for batch_hidden, batch_embedded in zip(hidden, embedded, strict=True):
        packed.append([
            list(h_row) + list(e_row)
            for h_row, e_row in zip(batch_hidden, batch_embedded, strict=True)
        ])
    return packed


class SplitDraftConfidencePackStaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = SPLIT_DRAFT_PATH.read_text()
        cls.tree = ast.parse(cls.source)

    def test_guarded_triton_imports_and_kernel_contracts(self) -> None:
        self.assertIn("import torch\n\ntry:\n    import triton\n    import triton.language as tl", self.source)
        self.assertIn("except ImportError:  # pragma: no cover - pure-stdlib CPU test cells", self.source)
        predecessor_kernel = _find(self.tree, "_pack_confidence_predecessors_kernel", ast.FunctionDef)
        feature_kernel = _find(self.tree, "_pack_confidence_features_kernel", ast.FunctionDef)
        for kernel, expected in (
            (predecessor_kernel, {"DEPTH", "BLOCK_D"}),
            (feature_kernel, {"DEPTH", "HIDDEN", "EMBEDDED", "BLOCK_K"}),
        ):
            decorators = [ast.unparse(item) for item in kernel.decorator_list]
            self.assertTrue(
                any(item.startswith("triton.jit(") and "do_not_specialize" in item for item in decorators),
                f"kernel {kernel.name} must use @triton.jit(do_not_specialize=...) (got {decorators})",
            )
            constexpr = {
                arg.arg for arg in kernel.args.args
                if arg.annotation is not None and "tl.constexpr" in ast.unparse(arg.annotation)
            }
            self.assertEqual(constexpr, expected)
        predecessor_src = ast.get_source_segment(self.source, predecessor_kernel) or ""
        self.assertIn("batch = tl.program_id(0).to(tl.int64)", predecessor_src)
        self.assertIn("offsets = tl.arange(0, BLOCK_D).to(tl.int64)", predecessor_src)
        self.assertIn("tl.where(live, first, zero)", predecessor_src)
        self.assertIn("tl.where(offsets == 0, token, prior)", predecessor_src)
        self.assertIn("mask=mask & (offsets > 0)", predecessor_src)
        feature_src = ast.get_source_segment(self.source, feature_kernel) or ""
        self.assertIn("row = tl.program_id(0).to(tl.int64)", feature_src)
        self.assertIn("block = tl.program_id(1).to(tl.int64)", feature_src)
        self.assertIn("offsets = block * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)", feature_src)
        self.assertIn("tl.store(row_base + offsets, hidden, mask=hidden_mask)", feature_src)
        self.assertIn("tl.store(row_base + HIDDEN + offsets, embedded, mask=embedded_mask)", feature_src)

    def test_fused_paths_are_cuda_guarded_with_eager_fallback(self) -> None:
        predecessors = _find(self.tree, "_fused_predecessors", ast.FunctionDef)
        features = _find(self.tree, "_fused_features", ast.FunctionDef)
        predecessor_src = ast.get_source_segment(self.source, predecessors) or ""
        feature_src = ast.get_source_segment(self.source, features) or ""
        for required in (
            "triton is None",
            "tl is None",
            "not candidates.is_cuda",
            "candidates.dtype != torch.int64",
            "drafts.shape != (self.batch, self.depth)",
            "drafts.stride(1) != 1",
            "active.dtype != torch.bool",
            "active.shape != (self.batch,)",
            "not active.is_contiguous()",
            "return None",
            "torch.library.wrap_triton(_pack_confidence_predecessors_kernel)[(self.batch,)]",
            "DEPTH=self.depth",
            "BLOCK_D=max(16, triton.next_power_of_2(self.depth))",
        ):
            self.assertIn(required, predecessor_src)
        for required in (
            "triton is None",
            "tl is None",
            "not hidden.is_cuda",
            "self.feature_width != self.hidden_width + self.embedding_width",
            "hidden.dtype != embedded.dtype",
            "hidden.dtype != self.feature_dtype",
            "hidden.shape != (self.batch, self.depth, self.hidden_width)",
            "embedded.shape != (self.batch, self.depth, self.embedding_width)",
            "hidden.stride(-1) != 1",
            "embedded.stride(-1) != 1",
            "return None",
            "triton.cdiv(max(self.hidden_width, self.embedding_width), 512)",
            "HIDDEN=self.hidden_width",
            "EMBEDDED=self.embedding_width",
            "BLOCK_K=512",
        ):
            self.assertIn(required, feature_src)
        self.assertIn("torch.library.wrap_triton(_pack_confidence_features_kernel)[", feature_src)
        self.assertIn("(self.batch * self.depth, triton.cdiv(", feature_src)
        call = _find(self.tree, "__call__", ast.FunctionDef)
        call_src = ast.get_source_segment(self.source, call) or ""
        self.assertIn("preceding = self._fused_predecessors(proposal)", call_src)
        self.assertIn("if preceding is None:", call_src)
        self.assertIn("proposal.drafts[:, :self.depth - 1]), dim=1)", call_src)
        self.assertIn("features = self._fused_features(hidden, embedded)", call_src)
        self.assertIn("if features is None:", call_src)
        self.assertIn("features = torch.cat((hidden, embedded), dim=-1).to(self.feature_dtype)", call_src)

    def test_no_persistent_pack_buffers_and_no_runtime_switches(self) -> None:
        init = _find(self.tree, "__init__", ast.FunctionDef)
        init_src = ast.get_source_segment(self.source, init) or ""
        self.assertNotIn("self.preceding", init_src)
        self.assertNotIn("self.features", init_src)
        self.assertIn("self.hidden_width = hidden_width", init_src)
        self.assertIn("self.embedding_width = embedding.shape[1]", init_src)
        self.assertIn("self.feature_width = weight.shape[1]", init_src)
        for forbidden in ("os.environ", "getenv(", "FLARE_", "EMBER_"):
            self.assertNotIn(forbidden, self.source)

    def test_packed_predecessors_and_features_match_eager_oracles(self) -> None:
        cases = (
            (1, 1, [True], [17], [[]]),
            (1, 3, [False], [9], [[1, 2, 3]]),
            (2, 4, [True, False], [7, 11], [[1, 2, 3, 4], [5, 6, 7, 8]]),
        )
        for batch, depth, active, first, drafts in cases:
            eager = []
            for row in range(batch):
                eager.append([
                    (first[row] if active[row] else 0) if position == 0 else drafts[row][position - 1]
                    for position in range(depth)
                ])
            self.assertEqual(_simulate_pack(batch, depth, active, first, drafts), eager)

        hidden = [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]
        embedded = [[[9.0], [10.0]], [[11.0], [12.0]]]
        eager_features = [
            [[1.0, 2.0, 9.0], [3.0, 4.0, 10.0]],
            [[5.0, 6.0, 11.0], [7.0, 8.0, 12.0]],
        ]
        self.assertEqual(_simulate_features(hidden, embedded), eager_features)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static tests for fused split-proposal candidates/drafts/valid publication."""

from __future__ import annotations

import ast
import pathlib
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PACKED_SPEC_PATH = REPO_ROOT / "hyperflare_recipes/components/packed_speculation.py"
FUSION_TEST_PATH = REPO_ROOT / "tests/components/test_packed_spec_and_parallel_draft_fusion.py"


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _is_triton_jit(node: ast.FunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Attribute) and dec.attr == "jit":
            return True
        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "jit":
            return True
    return False


class SplitProposalCohortFusionStaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = PACKED_SPEC_PATH.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source, filename=str(PACKED_SPEC_PATH))

    def _kernel(self) -> ast.FunctionDef:
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "_publish_split_proposal_cohort_kernel":
                return node
        self.fail("missing _publish_split_proposal_cohort_kernel")

    def _proposal_call(self) -> ast.FunctionDef:
        for node in self.tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "PreparedSplitProposalRound":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "__call__":
                        return item
        self.fail("missing PreparedSplitProposalRound.__call__")

    def test_kernel_fuses_candidates_drafts_valid_with_explicit_strides(self) -> None:
        kernel = self._kernel()
        self.assertTrue(_is_triton_jit(kernel))
        args = [arg.arg for arg in kernel.args.args]
        for name in (
            "CandidatesIn",
            "DraftsIn",
            "ValidIn",
            "StCandidates",
            "StDrafts",
            "StValid",
            "ST_CANDIDATES_STRIDE",
            "ST_DRAFTS_STRIDE",
            "ST_VALID_STRIDE",
            "W",
            "COPY_CONF",
            "COPY_DRAFTS",
            "USE_PDL",
        ):
            self.assertIn(name, args)
        self.assertLess(args.index("ST_CANDIDATES_STRIDE"), args.index("B"))
        self.assertEqual(args[-1], "USE_PDL")
        self.assertIsInstance(kernel.args.defaults[-1], ast.Constant)
        self.assertIs(kernel.args.defaults[-1].value, False)

        # Static loops over W/depth must issue direct stores into all three storage tensors.
        for target in ("StCandidates", "StDrafts", "StValid"):
            self.assertTrue(
                any(
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "store"
                    and ast.unparse(node.args[0]).startswith(f"{target} + row")
                    for node in ast.walk(kernel)
                ),
                target,
            )
        self.assertTrue(
            any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "static_range" and ast.unparse(node.args[0]) == "W"
                for node in ast.walk(kernel))
        )

    def test_proposal_round_guards_fusion_and_preserves_fallback(self) -> None:
        fn = self._proposal_call()
        parent: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(fn):
            for child in ast.iter_child_nodes(node):
                parent[child] = node

        guard_assign = next(
            node for node in ast.walk(fn)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "copy_proposal_tensors_fused"
        )
        guard_refs = {
            node.id for node in ast.walk(guard_assign.value) if isinstance(node, ast.Name)
        } | {
            node.attr for node in ast.walk(guard_assign.value) if isinstance(node, ast.Attribute)
        }
        for required in (
            "packed_grammar_drafts",
            "candidates",
            "valid",
            "copy_drafts_fused",
            "is_contiguous",
            "dtype",
            "stride",
        ):
            self.assertIn(required, guard_refs)
        drafts_guard = next(
            node for node in ast.walk(fn)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "copy_drafts_fused"
        )
        drafts_refs = {
            node.id for node in ast.walk(drafts_guard.value) if isinstance(node, ast.Name)
        } | {
            node.attr for node in ast.walk(drafts_guard.value) if isinstance(node, ast.Attribute)
        }
        for required in (
            "packed_grammar_drafts",
            "drafts",
            "is_contiguous",
            "dtype",
            "stride",
        ):
            self.assertIn(required, drafts_refs)
        guard_text = ast.unparse(guard_assign.value)
        self.assertIn("0 < width <= 16", guard_text)
        self.assertIn("0 < depth <= 32", guard_text)
        # Explicit source row-stride checks avoid Python's size-1-dimension
        # is_contiguous() loophole for sliced views.
        self.assertIn("proposal.candidates.stride(0) == width", guard_text)
        self.assertIn("proposal.candidates.stride(1) == 1", guard_text)
        self.assertIn("proposal.valid.stride(0) == depth", guard_text)
        self.assertIn("proposal.valid.stride(1) == 1", guard_text)
        drafts_text = ast.unparse(drafts_guard.value)
        self.assertIn("proposal.drafts.stride(0) == depth", drafts_text)
        self.assertIn("proposal.drafts.stride(1) == 1", drafts_text)

        can_fuse_assign = next(
            node for node in ast.walk(fn)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "can_fuse_cohort"
        )
        self.assertIn(
            "copy_proposal_tensors_fused",
            {node.id for node in ast.walk(can_fuse_assign.value) if isinstance(node, ast.Name)},
        )

        # The three proposal tensor copy_ calls must live only in the `not can_fuse_cohort`
        # fallback branch; the fused branch must not launch any extra copy kernels.
        fallback = next(
            node for node in ast.walk(fn)
            if isinstance(node, ast.If)
            and ast.unparse(node.test) == "not can_fuse_cohort"
        )
        fallback_copies = {
            ast.unparse(node.args[0])
            for node in ast.walk(fallback)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "copy_" and node.args
        }
        self.assertEqual(
            fallback_copies,
            {"proposal.candidates", "proposal.drafts", "proposal.valid"},
        )
        all_tensor_copies = [
            node for node in ast.walk(fn)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "copy_" and node.args
            and ast.unparse(node.args[0]) in {"proposal.candidates", "proposal.drafts", "proposal.valid"}
        ]
        self.assertEqual(len(all_tensor_copies), 3)
        for node in all_tensor_copies:
            cur = node
            inside = False
            while cur in parent:
                cur = parent[cur]
                if cur is fallback:
                    inside = True
                    break
            self.assertTrue(inside)

        # The split-proposal path must still use the grammar draft kernel when grammar is active.
        self.assertIn("_publish_packed_grammar_drafts", ast.unparse(fn))
        self.assertIn("COPY_DRAFTS", ast.unparse(can_fuse_assign.value) + ast.unparse(fn))

    def test_kernel_call_site_forwards_tensor_buffers_and_strides(self) -> None:
        fn = self._proposal_call()
        call = None
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call) or not node.keywords:
                continue
            kw = {item.arg for item in node.keywords}
            if "COPY_CONF" in kw and "HAS_ROTARY_DST" in kw and "W" in kw:
                call = node
                break
        self.assertIsNotNone(call)
        positional = [ast.unparse(arg) for arg in call.args]
        for expected in (
            "proposal.candidates",
            "proposal.drafts",
            "proposal.valid",
            "st.candidates",
            "st.drafts",
            "st.valid",
            "st.candidates.stride(0)",
            "st.drafts.stride(0)",
            "st.valid.stride(0)",
        ):
            self.assertIn(expected, positional)
        kwargs = {item.arg: ast.unparse(item.value) for item in call.keywords}
        self.assertEqual(kwargs["W"], "width")
        self.assertEqual(kwargs["D"], "depth")
        self.assertEqual(kwargs["COPY_CONF"], "copy_conf_fused")
        self.assertEqual(kwargs["COPY_DRAFTS"], "copy_drafts_fused")

    def test_no_env_escape_and_cuda_parity_test_tracks_strides(self) -> None:
        self.assertNotIn("os.getenv", self.source)
        self.assertNotIn("os.environ", self.source)
        fusion_test = FUSION_TEST_PATH.read_text(encoding="utf-8")
        self.assertIn("st_candidates = torch.zeros((cap, prop_w + 2)", fusion_test)
        self.assertIn("W=prop_w", fusion_test)
        self.assertIn("torch.equal(st_candidates[:batch, :prop_w], candidates)", fusion_test)


if __name__ == "__main__":
    unittest.main()

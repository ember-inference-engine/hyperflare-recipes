# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe vocabulary projections and resume callers must pass a scratch workspace.

A quantized vocabulary head prepares through ``QuantizedProjection``, which
passes the workspace to ``prime_owners``. With no workspace, b12x publishes the
declaration storage in ``plan._prepared.owners`` for the plan lifetime, pinning
that storage through capture and export.
"""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REPO = Path(__file__).resolve().parents[2]
SCAN_ROOT = REPO / "hyperflare_recipes"
TARGETS = frozenset({"PreparedVocabularyProjection", "PreparedResume", "PreparedMarkov"})


def _call_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def find_workspace_omissions(source: str, rel_path: str) -> list[str]:
    """Return one violation per vocabulary/resume call missing a workspace kwarg."""
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name == "partial" and node.args and rel_path.startswith("hyperflare_recipes/recipes/deepseek"):
            if ast.unparse(node.args[0]) in {"PreparedMarkov", "FORWARDS.markov"}:
                name = "PreparedMarkov"
        if name not in TARGETS:
            continue
        workspace = next(
            (keyword.value for keyword in node.keywords if keyword.arg == "workspace"),
            None,
        )
        if workspace is None:
            violations.append(
                f"{rel_path}:{node.lineno}: {name} call omits workspace=...; "
                "prime_owners would pin declaration storage"
            )
        elif isinstance(workspace, ast.Constant) and workspace.value is None:
            violations.append(
                f"{rel_path}:{node.lineno}: {name} call passes workspace=None; "
                "prime_owners would pin declaration storage"
            )
    return violations


def find_vocabulary_forwarding_violation(source: str, rel_path: str) -> list[str]:
    """Return a violation when PreparedVocabularyProjection drops its workspace."""
    tree = ast.parse(source, filename=rel_path)
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.name != "PreparedVocabularyProjection":
            continue
        init = next(
            (child for child in node.body
             if isinstance(child, ast.FunctionDef) and child.name == "__init__"),
            None,
        )
        if init is None:
            return [f"{rel_path}: PreparedVocabularyProjection has no __init__"]
        for call in ast.walk(init):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "projection"
            ):
                workspace = next(
                    (keyword.value for keyword in call.keywords if keyword.arg == "workspace"),
                    None,
                )
                if not (
                    isinstance(workspace, ast.Name) and workspace.id == "workspace"
                ):
                    return [
                        f"{rel_path}:{call.lineno}: quantized projection does not "
                        "forward workspace=workspace"
                    ]
                return []
    return [f"{rel_path}: PreparedVocabularyProjection class not found"]


class VocabularyHeadWorkspaceTest(unittest.TestCase):
    def test_production_calls_pass_a_workspace(self) -> None:
        violations: list[str] = []
        for path in sorted(SCAN_ROOT.rglob("*.py")):
            rel = str(path.relative_to(REPO))
            violations.extend(
                find_workspace_omissions(path.read_text(encoding="utf-8"), rel)
            )
        self.assertEqual(violations, [], "\n".join(violations))

    def test_markov_factory_rejects_missing_or_null_workspace(self) -> None:
        for factory in ("PreparedMarkov", "FORWARDS.markov"):
            for kwargs in ("", ", workspace=None"):
                hits = find_workspace_omissions(
                    f"partial({factory}, examples=examples{kwargs})",
                    "hyperflare_recipes/recipes/deepseek41/bootstrap.py",
                )
                self.assertEqual(len(hits), 1)
                self.assertIn("PreparedMarkov", hits[0])

    def test_quantized_vocabulary_projection_forwards_workspace(self) -> None:
        path = (
            REPO
            / "hyperflare_recipes"
            / "components"
            / "vocabulary.py"
        )
        rel = str(path.relative_to(REPO))
        self.assertEqual(
            find_vocabulary_forwarding_violation(
                path.read_text(encoding="utf-8"), rel
            ),
            [],
        )

    def test_negative_reproduces_kimi31_dspark_head_workspace_omission(self) -> None:
        broken = """
def __init__(self, scratch, weights, draft, *, runtime, coordinator, session, name, workspace):
    head = weights.head if draft.head is None else draft.head
    self.head = PreparedVocabularyProjection(
        scratch.hidden, head, scratch.local_logits, scratch.logits,
        runtime=runtime, coordinator=coordinator, session=session, name=name + ".head",
    ).functional(session=session)
"""
        hits = find_workspace_omissions(broken, "synthetic/kimi31/dspark.py")
        self.assertEqual(len(hits), 1, f"expected 1 hit, got {hits}")
        self.assertIn("PreparedVocabularyProjection", hits[0])

    def test_negative_reproduces_explicit_none_and_resume_omission(self) -> None:
        broken = """
def prepare(weights, requests, pool, inputs, completion, frame, sequence, arena):
    head = PreparedVocabularyProjection(
        source, weights.head, local, full, runtime=runtime, session=session,
        name=name, workspace=None,
    )
    resume = PreparedResume(
        weights, requests, pool, inputs, completion, frame, sequence,
        rows=16, runtime=runtime, session=session, name=name,
    )
"""
        hits = find_workspace_omissions(broken, "synthetic/recipes.py")
        self.assertEqual(len(hits), 2, f"expected 2 hits, got {hits}")
        self.assertTrue(any("workspace=None" in hit for hit in hits))
        self.assertTrue(any("PreparedResume" in hit for hit in hits))

    def test_negative_reproduces_component_forwarding_drop(self) -> None:
        broken = """
class PreparedVocabularyProjection:
    def __init__(self, source, weight, local_output, output, *, runtime, session, workspace=None):
        if isinstance(weight, torch.Tensor):
            self.projection = UnquantizedProjection(source, weight, local_output, session=session, name=name)
        else:
            self.projection = projection(
                source, weight, local_output, session=session, name=name,
            )
"""
        hits = find_vocabulary_forwarding_violation(broken, "synthetic/vocabulary.py")
        self.assertEqual(len(hits), 1, f"expected 1 hit, got {hits}")
        self.assertIn("does not forward workspace=workspace", hits[0])

    def test_positive_accepts_workspace_wiring(self) -> None:
        safe = """
def prepare(weights, requests, pool, inputs, completion, frame, sequence, arena, workspace):
    head = PreparedVocabularyProjection(
        source, weights.head, local, full, runtime=runtime, session=session,
        name=name, workspace=workspace,
    )
    resume = PreparedResume(
        weights, requests, pool, inputs, completion, frame, sequence,
        rows=16, runtime=runtime, session=session, name=name, workspace=arena,
    )
"""
        self.assertEqual(find_workspace_omissions(safe, "synthetic/safe.py"), [])


if __name__ == "__main__":
    unittest.main()

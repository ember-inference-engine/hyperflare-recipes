# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only CPU gate for the DeepSeek V4.1 declaration lifetime contract.

The pre-export declaration check spans three modules that are normally only
exercised by a GPU export: ``plan_owner_audit`` provides the weak-reference
helpers, ``bootstrap.prepare_rank`` records declarations before tuning and
checks plan owners before graph capture, and ``bootstrap.prepare_rank`` checks
release after graph capture, freeze, and device synchronization. ``recipe.prepare``
then validates the prepared export manifest before returning the core. A missing
or reordered check lets a leaked declaration slab survive into the roughly
ten-minute graph-capture phase or into the exported package.

This module parses those sources without importing torch, b12x, or ignition so
the CPU lint job catches lifecycle wiring regressions.
"""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

REPO = Path(__file__).resolve().parents[2]


def _module_function(source: str, name: str, filename: str) -> ast.FunctionDef | None:
    tree = ast.parse(source, filename=filename)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _call_lines(function: ast.FunctionDef, target: str) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == target:
            lines.append(node.lineno)
    return sorted(lines)


def _direct_body_call(function: ast.FunctionDef, target: str) -> bool:
    for statement in function.body:
        if not isinstance(statement, ast.Expr):
            continue
        if any(
            isinstance(node, ast.Call) and ast.unparse(node.func) == target
            for node in ast.walk(statement)
        ):
            return True
    return False


def check_plan_owner_audit(source: str) -> list[str]:
    """Check the exported declaration-lifetime helper contract."""
    issues: list[str] = []
    functions = {
        node.name: node
        for node in ast.parse(source, filename="plan_owner_audit.py").body
        if isinstance(node, ast.FunctionDef)
    }
    for name in ("_tensors", "declaration_storages", "check_plan_owners", "check_declaration_release"):
        if name not in functions:
            issues.append(f"plan_owner_audit.py: missing function {name}")
    release = functions.get("check_declaration_release")
    if release is not None and "expired" not in ast.unparse(release):
        issues.append("plan_owner_audit.py: check_declaration_release must inspect StorageWeakRef.expired()")
    owners = functions.get("check_plan_owners")
    if owners is not None:
        text = ast.unparse(owners)
        if ".get(" not in text or "RuntimeError" not in text:
            issues.append("plan_owner_audit.py: check_plan_owners must match tracked storage and fail closed")
    return issues


def check_bootstrap_lifecycle(source: str) -> list[str]:
    """Check prepare_rank ordering of declaration capture, owner, and release audits."""
    function = _module_function(source, "prepare_rank", "bootstrap.py")
    if function is None:
        return ["bootstrap.py: missing prepare_rank"]
    issues: list[str] = []
    ordered = (
        "declaration_storages",
        "session.tune",
        "check_plan_owners",
        "capture_forwards",
        "session.freeze",
        "torch.cuda.synchronize",
        "check_declaration_release",
    )
    previous_line = 0
    previous_target: str | None = None
    for target in ordered:
        all_lines = _call_lines(function, target)
        if not all_lines:
            issues.append(f"bootstrap.py: prepare_rank does not call {target}")
            continue
        later = [line for line in all_lines if line > previous_line]
        if not later:
            issues.append(
                f"bootstrap.py: prepare_rank calls {target} (line {all_lines[0]}) "
                f"before {previous_target} (line {previous_line})"
            )
            continue
        previous_line = later[0]
        previous_target = target
    if not _direct_body_call(function, "check_declaration_release"):
        issues.append(
            "bootstrap.py: check_declaration_release must run unconditionally at prepare_rank top level"
        )
    return issues


def check_recipe_export_boundary(source: str) -> list[str]:
    """Check recipe.prepare validates the prepared export before returning."""
    function = _module_function(source, "prepare", "recipe.py")
    if function is None:
        return ["recipe.py: missing prepare"]
    if not _call_lines(function, "validate_prepared_export_manifest"):
        return ["recipe.py: prepare does not call validate_prepared_export_manifest"]
    return []


def check_declaration_lifecycle(repo_root: Path = REPO) -> list[str]:
    """Return lifecycle wiring issues for the DeepSeek V4.1 pre-export path."""
    files = {
        "plan_owner_audit.py": repo_root / "hyperflare_recipes/recipes/deepseek41/plan_owner_audit.py",
        "bootstrap.py": repo_root / "hyperflare_recipes/recipes/deepseek41/bootstrap.py",
        "recipe.py": repo_root / "hyperflare_recipes/recipes/deepseek41/recipe.py",
    }
    sources = {name: path.read_text(encoding="utf-8") for name, path in files.items()}
    return (
        check_plan_owner_audit(sources["plan_owner_audit.py"])
        + check_bootstrap_lifecycle(sources["bootstrap.py"])
        + check_recipe_export_boundary(sources["recipe.py"])
    )


class DeclarationLifecycleGateTest(unittest.TestCase):
    def test_production_declaration_lifecycle_wiring(self) -> None:
        issues = check_declaration_lifecycle()
        self.assertEqual(issues, [], "\n".join(issues))

    def test_missing_or_reordered_checks_are_rejected(self) -> None:
        valid = (
            "def prepare_rank():\n"
            "    declarations = declaration_storages(examples)\n"
            "    session.tune()\n"
            "    check_plan_owners(declarations, published)\n"
            "    capture_forwards()\n"
            "    session.freeze()\n"
            "    torch.cuda.synchronize(device)\n"
            "    check_declaration_release(declarations)\n"
        )
        self.assertEqual(check_bootstrap_lifecycle(valid), [])
        no_release = valid.replace("    check_declaration_release(declarations)\n", "")
        self.assertTrue(any("check_declaration_release" in issue for issue in check_bootstrap_lifecycle(no_release)))
        reordered = (
            "def prepare_rank():\n"
            "    check_declaration_release(declarations)\n"
            "    declarations = declaration_storages(examples)\n"
            "    session.tune()\n"
            "    check_plan_owners(declarations, published)\n"
            "    capture_forwards()\n"
            "    session.freeze()\n"
            "    torch.cuda.synchronize(device)\n"
        )
        self.assertTrue(any("before" in issue for issue in check_bootstrap_lifecycle(reordered)))
        conditional = valid.replace(
            "    check_declaration_release(declarations)\n",
            "    if group is not None:\n        check_declaration_release(declarations)\n",
        )
        self.assertTrue(any("unconditionally" in issue for issue in check_bootstrap_lifecycle(conditional)))
        missing_phase = valid.replace("    capture_forwards()\n", "")
        self.assertTrue(any("capture_forwards" in issue for issue in check_bootstrap_lifecycle(missing_phase)))

    def test_recipe_and_audit_helper_regressions_are_rejected(self) -> None:
        self.assertEqual(
            check_recipe_export_boundary("def prepare():\n    validate_prepared_export_manifest(plan, prepared)\n"),
            [],
        )
        self.assertTrue(
            check_recipe_export_boundary("def prepare():\n    return prepared\n")
        )
        audit = (
            "def _tensors(value, path, seen):\n    pass\n"
            "def declaration_storages(*roots):\n    pass\n"
            "def check_plan_owners(tracked, published):\n"
            "    entry = tracked.get(key)\n    raise RuntimeError('leak')\n"
            "def check_declaration_release(tracked):\n"
            "    return all(ref.expired() for ref, _ in tracked.values())\n"
        )
        self.assertEqual(check_plan_owner_audit(audit), [])
        self.assertTrue(check_plan_owner_audit(audit.replace("expired", "alive")))
        self.assertTrue(check_plan_owner_audit(audit.replace("check_declaration_release", "check_other")))


if __name__ == "__main__":
    unittest.main()

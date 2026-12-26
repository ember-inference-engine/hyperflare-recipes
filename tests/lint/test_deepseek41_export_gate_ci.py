# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only smoke, timing, and CI-selection parity checks for DeepSeek V4.1 export gates."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
PRE_EXPORT_SUITE = REPO_ROOT / "scripts" / "deepseek41_pre_export_suite.py"
SEAM_SMOKE = REPO_ROOT / "scripts" / "deepseek41_seam_smoke.py"
THREE_MINUTES = 180.0


def _run_stdlib_script(
    command: list[str], *, timeout: float = THREE_MINUTES
) -> tuple[subprocess.CompletedProcess[str], float]:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-S", *command],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
        check=False,
    )
    elapsed = time.monotonic() - started
    if result.returncode:
        raise AssertionError(f"command failed: {command}\n{result.stdout}\n{result.stderr}")
    return result, elapsed



_FORBIDDEN_IMPORT_ROOTS = frozenset({
    "torch", "pytest", "triton", "ignition", "b12x", "cuda", "numpy",
})
_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "python-cpu.yml"
_RECIPE_TESTS = REPO_ROOT / "tests" / "recipes"
_WORKFLOW_MODULE_RE = re.compile(r"^\s*(tests\.recipes\.test_deepseek41_[A-Za-z0-9_]+)\s*\\?$")


def _import_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".", 1)[0])
    return roots


def _pure_stdlib_recipe_modules() -> set[str]:
    return {
        f"tests.recipes.{path.stem}"
        for path in _RECIPE_TESTS.glob("test_deepseek41_*.py")
        if not (_import_roots(path) & _FORBIDDEN_IMPORT_ROOTS)
    }


def _workflow_deepseek_modules() -> list[str]:
    modules: list[str] = []
    for line in _WORKFLOW.read_text(encoding="utf-8").splitlines():
        match = _WORKFLOW_MODULE_RE.match(line)
        if match:
            modules.append(match.group(1))
    return modules


class DeepSeek41ExportGateCITest(unittest.TestCase):
    def test_offline_seam_smoke_runs_without_site_packages_under_three_minutes(self) -> None:
        result, elapsed = _run_stdlib_script([str(SEAM_SMOKE)])
        report = json.loads(result.stdout)
        self.assertTrue(report["ok"], report["issues"])
        self.assertEqual(report["mode"], "offline-fixture")
        self.assertIs(report["live_seam_ran"], False)
        self.assertLess(elapsed, THREE_MINUTES)
        self.assertLess(report["seconds"], THREE_MINUTES)

    def test_pre_export_suite_runs_without_site_packages_and_binds_csf(self) -> None:
        metadata = {
            "dp_ep": True,
            "ep_dispatch_codec": "mxfp8",
            "ep_combine_codec": "bf16",
            "ep_expert_layout": "interleaved",
            "ep_max_local_tokens": 4096,
            "expert_scale_compression": "csf",
            "ep_shadow_experts": 2,
            "ep_shadow_selection": "router_correction_bias",
            "ep_shadow_csf_w13_record_capacity": [64] * 40,
            "ep_shadow_csf_w2_record_capacity": [32] * 40,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.json"
            path.write_text(json.dumps(metadata), encoding="utf-8")
            result, elapsed = _run_stdlib_script(
                [str(PRE_EXPORT_SUITE), "--metadata", str(path), "--csf"]
            )
            report = json.loads(result.stdout)
            self.assertTrue(report["ok"], report["issues"])
            self.assertEqual(report["gates"]["lossless_policy"]["status"], "pass")
            self.assertEqual(report["gates"]["shadow_manifest"]["status"], "pass")
            self.assertLess(elapsed, THREE_MINUTES)

            rejected = subprocess.run(
                [sys.executable, "-S", str(PRE_EXPORT_SUITE), "--metadata", str(path), "--no-csf"],
                capture_output=True,
                text=True,
                timeout=THREE_MINUTES,
                check=False,
            )
            self.assertEqual(rejected.returncode, 1, rejected.stderr)
            self.assertEqual(
                json.loads(rejected.stdout)["gates"]["shadow_manifest"]["status"], "fail"
            )

    def test_ci_step_runs_every_pure_stdlib_recipe_gate_module(self) -> None:
        workflow = _WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("timeout 180s python3 -S -m unittest", workflow)
        self.assertIn("timeout-minutes: 3", workflow)
        listed = _workflow_deepseek_modules()
        self.assertEqual(len(listed), len(set(listed)), "duplicate module in CI step")
        expected = _pure_stdlib_recipe_modules()
        self.assertIn("tests.recipes.test_deepseek41_manifest_gate_static", expected)
        self.assertIn("tests.recipes.test_deepseek41_lossless_preflight", expected)
        self.assertEqual(
            set(listed),
            expected,
            "CI step must run every pure-stdlib tests/recipes/test_deepseek41_* module exactly once",
        )
        for module in listed:
            path = _RECIPE_TESTS / f"{module.rsplit('.', 1)[-1]}.py"
            self.assertTrue(path.is_file(), f"missing recipe test module {module}")
            self.assertFalse(
                _import_roots(path) & _FORBIDDEN_IMPORT_ROOTS,
                f"CI stdlib step must not import torch/pytest/etc: {module}",
            )


if __name__ == "__main__":
    unittest.main()

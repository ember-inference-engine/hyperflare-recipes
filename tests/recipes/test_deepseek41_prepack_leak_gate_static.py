# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib verification of the DeepSeek V4.1 pre-pack allocation gate."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "prepack_leak_gate.py"
)
SCRIPT_PATH = REPO_ROOT / "scripts" / "deepseek41_prepack_leak_gate.py"
MIB = 1 << 20
DEVICE_37_SIZE = 794_296_320


def _load_gate():
    spec = importlib.util.spec_from_file_location("deepseek41_prepack_leak_gate_test", GATE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gate = _load_gate()


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "deepseek41_prepack_leak_gate_script_test", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = _load_script()


def _clean_report():
    return {
        "allocations": [
            _allocation("device-0", 32 * MIB, 32 * MIB, graph_refs=1)
        ]
    }
def _allocation(name, size, stored, *, graph_refs=None, storage=None, memory=None):
    entry = {
        "name": name,
        "size": size,
        "stored": stored,
        "storage": storage or f"storage.{name}",
    }
    if graph_refs is not None:
        entry["graph_refs"] = graph_refs
    if memory is not None:
        entry["memory"] = memory
    return entry


class PrepackLeakGateTests(unittest.TestCase):
    def test_device_37_shape_fails_closed_with_zero_graph_refs(self):
        payload = {
            "allocations": [
                _allocation(
                    "device-37",
                    DEVICE_37_SIZE,
                    DEVICE_37_SIZE,
                    storage="scratch.attention_logits_overlay.float32",
                ),
                _allocation("device-0", 80 * MIB, 80 * MIB, graph_refs=12),
            ],
            "graph_refs": {"device-37": 0, "device-0": 12},
        }
        # 1,536 x 129,280 x 4 B = 794,296,320 B = 757.50 MiB.
        self.assertEqual(DEVICE_37_SIZE, 1_536 * 129_280 * 4)
        report = gate.audit_prepack_allocations(payload)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.violations), 1)
        violation = report.violations[0]
        self.assertEqual(violation.allocation, "device-37")
        self.assertEqual(violation.storage, "scratch.attention_logits_overlay.float32")
        self.assertEqual(violation.stored_bytes, 794_296_320)
        self.assertEqual(violation.graph_refs, 0)
        self.assertEqual(report.unreferenced_device_bytes, DEVICE_37_SIZE)
        rendered = report.as_dict()
        self.assertEqual(rendered["violations"][0]["allocation"], "device-37")
        self.assertFalse(rendered["ok"])

    def test_referenced_allocations_and_small_unreferenced_allocations_pass(self):
        payload = {
            "allocations": [
                _allocation("device-0", 900 * MIB, 900 * MIB, graph_refs=["g0", "g1"]),
                _allocation("device-1", 5 * MIB, 4 * MIB),
                _allocation("device-2", 10 * MIB, 0),
            ],
            "graph_refs": {"device-1": 0, "device-2": 0},
        }
        report = gate.audit_prepack_allocations(payload)
        self.assertTrue(report.ok)
        self.assertEqual(report.violations, ())
        self.assertEqual(report.as_dict()["device_allocations"], 3)

    def test_stored_threshold_is_strictly_greater_than_four_mib(self):
        payload = {
            "allocations": [
                _allocation("device-exact", 8 * MIB, 4 * MIB, graph_refs=0),
                _allocation("device-over", 8 * MIB, 4 * MIB + 1, graph_refs=0),
            ]
        }
        report = gate.audit_prepack_allocations(payload)
        self.assertEqual([item.allocation for item in report.violations], ["device-over"])

    def test_pure_scratch_threshold_is_strictly_greater_than_sixteen_mib(self):
        payload = {
            "allocations": [
                _allocation("device-exact", 16 * MIB, 0, graph_refs=0),
                _allocation("device-over", 16 * MIB + 1, 0, graph_refs=0),
                _allocation("device-referenced", 1024 * MIB, 0, graph_refs=1),
            ]
        }
        report = gate.audit_prepack_allocations(payload)
        self.assertEqual([item.allocation for item in report.violations], ["device-over"])
        self.assertIn("pure-scratch", report.violations[0].reason)

    def test_host_and_peer_allocations_are_outside_the_device_gate(self):
        payload = {
            "allocations": [
                _allocation("host-0", 1024 * MIB, 1024 * MIB, graph_refs=0, memory="MappedHost"),
                _allocation("vendor-host", 64 * MIB, 64 * MIB, graph_refs=0, memory="mapped_host"),
                _allocation("host-legacy-1", 64 * MIB, 64 * MIB, graph_refs=0),
                _allocation("peer-0", 128 * MIB, 128 * MIB, graph_refs=0, memory="Peer"),
                _allocation("device-0", 2 * MIB, 1 * MIB, graph_refs=0, memory="Device"),
            ]
        }
        report = gate.audit_prepack_allocations(payload)
        self.assertTrue(report.ok)
        self.assertEqual(report.as_dict()["device_allocations"], 1)

    def test_referenced_allocations_list_and_local_refs_forms_agree(self):
        payload = {
            "allocations": [
                _allocation("device-0", 64 * MIB, 64 * MIB),
                _allocation("device-1", 64 * MIB, 64 * MIB, graph_refs=["g0", "g0", "g2"]),
            ],
            "referenced_allocations": ["device-0", "device-1"],
        }
        report = gate.audit_prepack_allocations(payload)
        self.assertTrue(report.ok)
        self.assertEqual(report.allocations[1].graph_refs, 2)
        # A local count and a top-level reference that disagree are invalid input.
        payload["graph_refs"] = {"device-1": 3}
        with self.assertRaisesRegex(ValueError, "disagree"):
            gate.audit_prepack_allocations(payload)

    def test_empty_reference_list_is_explicit_but_an_empty_map_is_incomplete(self):
        entry = _allocation("device-37", DEVICE_37_SIZE, DEVICE_37_SIZE)
        report = gate.audit_prepack_allocations({"allocations": [entry], "referenced_allocations": []})
        self.assertEqual([v.allocation for v in report.violations], ["device-37"])
        with self.assertRaisesRegex(ValueError, "no graph reference"):
            gate.audit_prepack_allocations({"allocations": [entry], "graph_refs": {}})

    def test_reference_sources_cannot_mask_a_leak(self):
        entry = _allocation("device-37", DEVICE_37_SIZE, DEVICE_37_SIZE, graph_refs=1)
        for payload in (
            {"allocations": [dict(entry, graph_references=0)]},
            {"allocations": [entry], "referenced_allocations": []},
            {"allocations": [entry], "graph_refs": {"device-37": 1}, "graph_references": {"device-37": 0}},
        ):
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "disagree"):
                gate.audit_prepack_allocations(payload)

    def test_invalid_or_incomplete_reports_fail_closed(self):
        cases = [
            ({}, "allocations list"),
            ({"allocations": []}, "allocations list"),
            ({"allocations": [{"name": "device-0", "size": 8 * MIB, "graph_refs": 0}]}, "requires stored"),
            ({"allocations": [_allocation("device-0", 1, 0, graph_refs=1)],
              "graph_refs": {"device-1": 1}}, "unknown allocations"),
            ({"allocations": [{"name": "device-0", "size": 1, "stored": 0}]}, "no graph reference"),
            ({"allocations": [{"name": "device-0", "size": 1, "stored": 2, "graph_refs": 0}]}, "exceed"),
            ({"allocations": [{"name": "device-0", "size": -1, "stored": 0, "graph_refs": 0}]}, "nonnegative"),
            (
                {
                    "allocations": [
                        _allocation("device-0", 1, 0, graph_refs=0),
                        _allocation("device-0", 2, 0, graph_refs=0),
                    ]
                },
                "duplicate allocation",
            ),
            (
                {"allocations": [_allocation("device-0", 1, 0, graph_refs=0, memory="weird")]},
                "unknown memory",
            ),
            ({"allocations": [_allocation("device-0", 1, 0, graph_refs=True)]}, "integer count"),
        ]
        for payload, pattern in cases:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ValueError, pattern):
                    gate.audit_prepack_allocations(payload)

    def test_cli_exit_codes_and_gzip_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            failing = {
                "allocations": [
                    _allocation(
                        "device-37",
                        DEVICE_37_SIZE,
                        DEVICE_37_SIZE,
                        graph_refs=0,
                        storage="scratch.attention_logits_overlay.float32",
                    )
                ]
            }
            failing_path = root / "plan.json.gz"
            with gzip.open(failing_path, "wt", encoding="utf-8") as stream:
                json.dump(failing, stream)
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(failing_path)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertFalse(json.loads(result.stdout)["ok"])
            self.assertEqual(json.loads(result.stdout)["violations"][0]["allocation"], "device-37")

            clean_path = root / "clean.json"
            clean_path.write_text(
                json.dumps(
                    {
                        "allocations": [
                            _allocation("device-0", 32 * MIB, 32 * MIB, graph_refs=1)
                        ]
                    }
                ),
                encoding="utf-8",
            )
            clean = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(clean_path)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(clean.returncode, 0, clean.stderr)
            self.assertTrue(json.loads(clean.stdout)["ok"])

            invalid_path = root / "invalid.json"
            invalid_path.write_text(
                json.dumps({"allocations": [{"name": "device-0", "size": 8, "stored": 0}]}),
                encoding="utf-8",
            )
            invalid = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(invalid_path)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("no graph reference", invalid.stderr)

    def test_cli_rejects_nonfinite_and_duplicate_json(self):
        allocation = _allocation("device-0", 32 * MIB, 32 * MIB, graph_refs=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for label, token in (("nan", "NaN"), ("infinity", "Infinity"), ("overflow", "1e999")):
                path = root / f"{label}.json"
                path.write_text(
                    '{"allocations": [' + json.dumps(allocation) + '], "note": ' + token + "}",
                    encoding="utf-8",
                )
                result = subprocess.run(
                    [sys.executable, str(SCRIPT_PATH), str(path)],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn("non-finite", result.stderr)
                self.assertEqual(result.stdout, "")

            duplicate = root / "duplicate.json"
            duplicate.write_text(
                '{"allocations": [' + json.dumps(allocation) + '], "allocations": []}',
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), str(duplicate)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("duplicate JSON field", result.stderr)
            self.assertEqual(result.stdout, "")

    def test_reader_enforces_plain_gzip_and_stdin_bounds(self):
        payload = {
            "allocations": [_allocation("device-0", 1, 0, graph_refs=1)]
        }
        original_limit = script.MAX_INPUT_BYTES
        original_stdin = sys.stdin

        class _Input:
            def __init__(self, raw: bytes):
                self.buffer = io.BytesIO(raw)

        script.MAX_INPUT_BYTES = 256
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                oversized = root / "oversized.json"
                oversized.write_bytes(b" " * 257)
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    script._read_json(oversized)

                expanded = root / "bomb.json.gz"
                with gzip.open(expanded, "wb") as stream:
                    stream.write(b" " * 4096)
                with self.assertRaisesRegex(ValueError, "(?:expanded|decompressed).*exceeds"):
                    script._read_json(expanded)

                small = root / "small.json"
                small.write_text(json.dumps(payload), encoding="utf-8")
                self.assertEqual(script._read_json(small), payload)

                sys.stdin = _Input(b"x" * 257)
                with self.assertRaisesRegex(ValueError, "stdin:.*exceeds"):
                    script._read_json(Path("-"))
                sys.stdin = _Input(json.dumps(payload).encode("utf-8"))
                self.assertEqual(script._read_json(Path("-")), payload)
        finally:
            script.MAX_INPUT_BYTES = original_limit
            sys.stdin = original_stdin

    def test_reader_rejects_post_open_path_replacement_and_ctime_change(self):
        payload = {
            "allocations": [_allocation("device-0", 1, 0, graph_refs=1)]
        }
        replacement = {
            "allocations": [_allocation("device-1", 2, 0, graph_refs=1)]
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = root / "report.json"
            report.write_text(json.dumps(payload), encoding="utf-8")
            other = root / "other.json"
            other.write_text(json.dumps(replacement), encoding="utf-8")
            self.assertEqual(script._read_json(report), payload)

            real_open = script.os.open
            swapped = []

            def swap_after_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if not swapped and Path(path) == report:
                    os.replace(other, report)
                    swapped.append(True)
                return fd

            with mock.patch.object(script.os, "open", side_effect=swap_after_open):
                with self.assertRaisesRegex(ValueError, "changed (?:while opening|(?:after|while) reading)"):
                    script._read_json(report)
            self.assertEqual(swapped, [True])
            report.write_text(json.dumps(payload), encoding="utf-8")

            def swap_with_symlink(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if Path(path) == report:
                    other.write_text(json.dumps(replacement), encoding="utf-8")
                    report.unlink()
                    report.symlink_to(other)
                return fd

            with mock.patch.object(script.os, "open", side_effect=swap_with_symlink):
                with self.assertRaisesRegex(ValueError, "changed (?:while opening|(?:after|while) reading)"):
                    script._read_json(report)
            report.unlink()
            report.write_text(json.dumps(payload), encoding="utf-8")

            real_stat = script.os.stat
            calls = 0

            def changed_ctime(path, *args, **kwargs):
                nonlocal calls
                info = real_stat(path, *args, **kwargs)
                if Path(path) != report:
                    return info
                calls += 1
                if calls < 2:
                    return info
                return types.SimpleNamespace(
                    st_mode=info.st_mode,
                    st_dev=info.st_dev,
                    st_ino=info.st_ino,
                    st_size=info.st_size,
                    st_mtime_ns=info.st_mtime_ns,
                    st_ctime_ns=info.st_ctime_ns + 1,
                )

            with mock.patch.object(script.os, "stat", side_effect=changed_ctime):
                with self.assertRaisesRegex(ValueError, "changed (?:while opening|(?:after|while) reading)"):
                    script._read_json(report)

    def test_cli_rejects_fifo_and_directory_without_blocking(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fifo = root / "report.pipe"
            os.mkfifo(fifo)
            for label, target, pattern in (
                ("fifo", fifo, "expected a regular file"),
                ("directory", root, "expected a regular file"),
            ):
                with self.subTest(label=label):
                    result = subprocess.run(
                        [sys.executable, str(SCRIPT_PATH), str(target)],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    self.assertIn(pattern, result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_reader_keeps_stdin_gzip_and_strict_json_contract(self):
        payload = {
            "allocations": [_allocation("device-0", 1, 0, graph_refs=1)]
        }
        original_stdin = sys.stdin

        class _Input:
            def __init__(self, raw: bytes):
                self.buffer = io.BytesIO(raw)

        try:
            sys.stdin = _Input(json.dumps(payload).encode("utf-8"))
            self.assertEqual(script._read_json(Path("-")), payload)
        finally:
            sys.stdin = original_stdin
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compressed = root / "report.json.gz"
            with gzip.open(compressed, "wt", encoding="utf-8") as stream:
                json.dump(payload, stream)
            self.assertEqual(script._read_json(compressed), payload)
            duplicate = root / "duplicate.json"
            duplicate.write_text(
                '{"allocations": [], "allocations": []}', encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
                script._read_json(duplicate)

    def test_report_reader_preserves_stable_regular_and_symlink_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = _clean_report()
            target = root / "report.json"
            target.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(script._read_json(target), payload)
            link = root / "report-link.json"
            link.symlink_to(target.name)
            self.assertEqual(script._read_json(link), payload)

    def test_report_reader_rejects_fifo_directory_and_dangling_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fifo = root / "report.fifo"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "expected a regular file"):
                script._read_json(fifo)
            with self.assertRaisesRegex(ValueError, "expected a regular file"):
                script._read_json(root)
            dangling = root / "dangling.json"
            dangling.symlink_to(root / "missing.json")
            with self.assertRaises(ValueError):
                script._read_json(dangling)

    def test_report_reader_enforces_plain_and_gzip_size_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            oversized = root / "oversized.json"
            with oversized.open("wb") as stream:
                stream.truncate(script.MAX_REPORT_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                script._read_json(oversized)
            compressed = root / "expanded.json.gz"
            with gzip.open(compressed, "wb") as stream:
                stream.write(b"x" * 2048)
            with mock.patch.object(script, "MAX_REPORT_BYTES", 512):
                with self.assertRaisesRegex(ValueError, "decompressed report exceeds"):
                    script._read_json(compressed)
            corrupt = root / "corrupt.json.gz"
            corrupt.write_bytes(b"not gzip")
            with self.assertRaisesRegex(ValueError, "invalid gzip report"):
                script._read_json(corrupt)

    def test_report_reader_rejects_atomic_and_same_inode_symlink_swaps(self):
        for symlink_swap in (False, True):
            with self.subTest(symlink_swap=symlink_swap):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    path = root / "report.json"
                    path.write_text(json.dumps(_clean_report()), encoding="utf-8")
                    real_close = os.close
                    triggered = []

                    def close_and_swap(fd):
                        real_close(fd)
                        if not triggered:
                            triggered.append(True)
                            moved = root / "moved.json"
                            path.rename(moved)
                            if symlink_swap:
                                path.symlink_to(moved.name)
                            else:
                                path.write_text(
                                    json.dumps(_clean_report()), encoding="utf-8"
                                )

                    with mock.patch.object(script.os, "close", side_effect=close_and_swap):
                        with self.assertRaisesRegex(ValueError, "changed after reading"):
                            script._read_json(path)

    def test_report_reader_rejects_strict_json_violations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            non_finite = root / "nonfinite.json"
            non_finite.write_text('{"allocations": [], "bad": NaN}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-finite JSON constant"):
                script._read_json(non_finite)
            duplicate = root / "duplicate.json"
            duplicate.write_text('{"allocations": [], "allocations": []}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
                script._read_json(duplicate)
            invalid_utf8 = root / "invalid.json"
            invalid_utf8.write_bytes(b"\xff")
            with self.assertRaisesRegex(ValueError, "not valid UTF-8"):
                script._read_json(invalid_utf8)

    def test_stdin_input_remains_supported(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "-"],
            input=json.dumps(_clean_report()),
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)["ok"])

if __name__ == "__main__":
    unittest.main()

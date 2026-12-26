# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib framing tests for flare_manifest_wire.check_body_records."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/flare_manifest_wire.py"
_SPEC = importlib.util.spec_from_file_location(
    "_deepseek41_flare_manifest_wire_body_test",
    MODULE_PATH,
    submodule_search_locations=[str(MODULE_PATH.parent)],
)
assert _SPEC is not None and _SPEC.loader is not None
wire = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = wire
_SPEC.loader.exec_module(wire)


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _field(number: int, value: bytes | int, wire_type: int = 2) -> bytes:
    key = _varint(number << 3 | wire_type)
    if wire_type == 2:
        return key + _varint(len(value)) + value
    return key + _varint(value)


class FlareWireBodyRecordsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.digest = bytes(range(32))
        self.reference = (
            _field(1, self.digest)
            + _field(2, 1, 0)
            + _field(3, 1, 0)
        )
        self.frames: list[tuple[str, int]] = []

    def check(self, manifest: bytes, limit: int = 10) -> dict[str, int]:
        return wire.check_body_records(
            manifest, lambda digest, size: self.frames.append((digest, size)), limit
        )

    def test_valid_inline_and_external_deployment_and_rank_frames(self) -> None:
        inline_manifest = (
            _field(6, _field(1, 1, 0) + _field(2, b"abc"))
            + _field(7, _field(1, 1, 0) + _field(2, 0, 0) + _field(3, b"rk"))
        )
        report = self.check(inline_manifest)
        self.assertEqual(report, {
            "deployments": 1,
            "ranks": 1,
            "external": 0,
            "stored_external_bytes": 0,
            "declared_decoded_bytes": 5,
        })
        self.assertEqual(self.frames, [])

        external_manifest = (
            _field(6, _field(1, 2, 0) + _field(4, self.reference))
            + _field(7, _field(1, 2, 0) + _field(2, 0, 0) + _field(5, self.reference))
        )
        report = self.check(external_manifest)
        self.assertEqual(report, {
            "deployments": 1,
            "ranks": 1,
            "external": 2,
            "stored_external_bytes": 2,
            "declared_decoded_bytes": 2,
        })
        self.assertEqual(self.frames, [(self.digest.hex(), 1), (self.digest.hex(), 1)])

    def test_empty_inline_plus_reference_is_rejected_for_both_frame_kinds(self) -> None:
        deployment = _field(6, _field(1, 3, 0) + _field(2, b"") + _field(4, self.reference))
        with self.assertRaisesRegex(ValueError, "exactly one inline or external body"):
            self.check(deployment)
        rank = (
            _field(6, _field(1, 4, 0) + _field(2, b"body"))
            + _field(7, _field(1, 4, 0) + _field(2, 0, 0) + _field(3, b"") + _field(5, self.reference))
        )
        with self.assertRaisesRegex(ValueError, "exactly one inline or external body"):
            self.check(rank)
        self.assertEqual(self.frames, [])

    def test_absent_duplicate_and_empty_body_forms_are_rejected(self) -> None:
        both = _field(6, _field(1, 1, 0) + _field(2, b"x") + _field(4, self.reference))
        empty_only = _field(6, _field(1, 1, 0) + _field(2, b""))
        neither = _field(6, _field(1, 1, 0))
        for manifest in (both, empty_only, neither):
            with self.subTest(manifest=manifest.hex()), self.assertRaisesRegex(
                ValueError, "exactly one inline or external body"
            ):
                self.check(manifest)
        self.assertEqual(self.frames, [])

    def test_invalid_external_reference_is_rejected(self) -> None:
        short_digest = _field(1, b"d" * 31) + _field(2, 1, 0) + _field(3, 1, 0)
        for reference in (
            short_digest,
            _field(1, self.digest) + _field(2, 1, 0) + _field(3, 0, 0),
            _field(1, self.digest) + _field(2, 0, 0) + _field(3, 1, 0),
            _field(1, self.digest) + _field(2, 11, 0) + _field(3, 1, 0),
        ):
            manifest = _field(6, _field(1, 1, 0) + _field(4, reference))
            with self.subTest(reference=reference.hex()), self.assertRaises(ValueError):
                self.check(manifest)
        self.assertEqual(self.frames, [])


if __name__ == "__main__":
    unittest.main()

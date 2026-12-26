# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib CPU contract tests for DeepSeek V4.1 compressor declaration preseed."""

from __future__ import annotations

import ast
import sys
import types
import unittest
from collections.abc import Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"


def _load_preseed_fn(*, fused_vg: bool):
    """Compile `_preseed_decoder_suffix_examples` from source with tiny declarations."""
    src = BOOTSTRAP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(BOOTSTRAP_PATH))
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_preseed_decoder_suffix_examples"
    )
    recorded: list[tuple[str, tuple[int, ...], str]] = []

    class _FakeTensor:
        def fill_(self, value):
            return self
        def zero_(self):
            return self

    def declaration_tensor(examples, role, shape, dtype, device):
        del examples, device
        recorded.append((role, tuple(shape), dtype))
        return _FakeTensor()

    fake_torch = types.SimpleNamespace(
        bfloat16="bfloat16",
        float32="float32",
        bool="bool",
        int64="int64",
        uint8="uint8",
        int32="int32",
    )
    module = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "Mapping": Mapping,
        "declaration_tensor": declaration_tensor,
        "torch": fake_torch,
        # Isolate compressor preseeding from suffix/auxiliary/cache declarations.
        "_max_decoder_suffix_capacity": lambda *args, **kwargs: 0,
        "_uses_fused_compressor_vg": lambda: fused_vg,
    }
    exec(compile(module, str(BOOTSTRAP_PATH), "exec"), namespace)
    return namespace["_preseed_decoder_suffix_examples"], recorded


def _call_preseed(recorded, **overrides):
    del recorded
    fn, recorded = _load_preseed_fn(fused_vg=overrides.pop("fused_vg", False))
    kwargs = dict(
        prefill_capacities=(32, 64),
        packed_prefill_shapes=((4, 32, 64),),
        decoder_start=20,
        output_world=1,
        world_size=1,
        device="cpu",
        compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20,
    )
    kwargs.update(overrides)
    fn({}, **kwargs)
    return list(recorded)


class CompressorPreseedContractTests(unittest.TestCase):
    def test_non_cp_catalog_presees_compressor_once_at_catalog_max(self) -> None:
        roles = _call_preseed([], fused_vg=False)
        expected = [
            ("compressor.values.r1", (64, 512), "bfloat16"),
            ("compressor.values.r2", (64, 512), "float32"),
            ("compressor.gates", (64, 512), "float32"),
            ("compressor.output", (64, 512), "bfloat16"),
            ("compressor.emitted", (64,), "bool"),
            ("compressor.slots", (64,), "int64"),
        ]
        self.assertEqual(roles, expected)
        self.assertFalse(any(role.startswith("cp_ep.") for role, _, _ in roles))

    def test_non_cp_fused_vg_uses_one_vg_slab(self) -> None:
        roles = _call_preseed([], fused_vg=True)
        expected = [
            ("compressor.values.r1", (64, 512), "bfloat16"),
            ("compressor.vg.r2", (64, 1024), "float32"),
            ("compressor.output", (64, 512), "bfloat16"),
            ("compressor.emitted", (64,), "bool"),
            ("compressor.slots", (64,), "int64"),
        ]
        self.assertEqual(roles, expected)

    def test_row_shard_attention_halves_prefill_and_packed_sets_max(self) -> None:
        roles = _call_preseed(
            [],
            fused_vg=False,
            prefill_capacities=(128,),
            packed_prefill_shapes=(),
            row_shard_attention=True,
        )
        self.assertEqual(roles[0], ("compressor.values.r1", (64, 512), "bfloat16"))

        roles = _call_preseed(
            [],
            fused_vg=False,
            prefill_capacities=(32, 64),
            packed_prefill_shapes=(),
            packed_encoder_prefill_shapes=((4, 32, 256),),
            row_shard_attention=True,
        )
        self.assertEqual(roles[0], ("compressor.values.r1", (256, 512), "bfloat16"))

    def test_cp_catalog_still_presees_cp_roles_and_cp_half_compressor(self) -> None:
        roles = _call_preseed(
            [],
            fused_vg=False,
            prefill_capacities=(32, 64),
            packed_prefill_shapes=(),
            cp_prefill_catalog={4: (64, 128, 256)},
            world_size=4,
            has_engram=True,
        )
        names = [role for role, _, _ in roles]
        self.assertIn("cp_ep.kv_p2p_in", names)
        self.assertIn("cp_ep.kv_cols_out", names)
        self.assertIn("cp_ep.engram_lookup", names)
        self.assertIn("row_shard.window_values", names)
        self.assertIn(("compressor.values.r1", (128, 512), "bfloat16"), roles)
        self.assertIn(("compressor.output", (128, 512), "bfloat16"), roles)

    def test_uncompressed_ratios_skip_compressor_roles(self) -> None:
        roles = _call_preseed([], fused_vg=False, compress_ratios=(0, 0))
        self.assertEqual(roles, [])

    def test_narrow_catalog_call_forwards_ratios_and_row_shard_flag(self) -> None:
        tree = ast.parse(BOOTSTRAP_PATH.read_text(encoding="utf-8"), filename=str(BOOTSTRAP_PATH))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_preseed_decoder_suffix_examples"
        ]
        self.assertEqual(len(calls), 2)
        narrow = next(
            call
            for call in calls
            if any(
                kw.arg == "prefill_capacities"
                and isinstance(kw.value, ast.Attribute)
                and kw.value.attr == "narrow_prefill_capacities"
                for kw in call.keywords
            )
        )
        keywords = {kw.arg: kw.value for kw in narrow.keywords}
        self.assertIn("compress_ratios", keywords)
        self.assertIsInstance(keywords["compress_ratios"], ast.Call)
        self.assertIsInstance(keywords["row_shard_attention"], ast.Constant)
        self.assertIs(keywords["row_shard_attention"].value, False)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib proof that TieredMoeRuntime.zero_ranges excludes -1 sentinel state."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_PATH = REPO_ROOT / "hyperflare_recipes/components/tiered_moe/runtime.py"
BOOTSTRAP_PATH = REPO_ROOT / "hyperflare_recipes/recipes/deepseek41/bootstrap.py"

SENTINEL_FIELDS = (
    "vram_owner",
    "vram_slot_comp",
    "ram_owner",
    "ram_slot_comp",
    "prefill_slot_map",
    "prefill_wave_slots",
    "prefill_wave_comp",
    "prefill_wave_rslots",
)
PREFILL_ZERO_FIELDS = (
    "prefill_expert_tile_base",
    "prefill_active_flag",
    "prefill_cold_experts",
    "prefill_cold_count",
    "prefill_wave_cookies",
    "prefill_wave_n_cmds",
)


class _FakeTensor:
    def __init__(self, ptr: int, numel: int, itemsize: int = 4):
        self._ptr = ptr
        self._numel = numel
        self._itemsize = itemsize

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._itemsize


def _runtime_class():
    source = RUNTIME_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(RUNTIME_PATH))
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "TieredMoeRuntime"
    )
    return source, tree, cls


def _method(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
    return next(
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _self_attrs(node: ast.AST) -> list[str]:
    return [
        child.attr for child in ast.walk(node)
        if isinstance(child, ast.Attribute)
        and isinstance(child.value, ast.Name)
        and child.value.id == "self"
    ]


def _tuple_attr_names(init: ast.FunctionDef, attr: str) -> list[str]:
    for node in init.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        elif isinstance(node, ast.AnnAssign):
            target = node.target
        else:
            continue
        if not (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
            and target.attr == attr
        ):
            continue
        value = node.value
        while isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "tuple":
            value = value.args[0] if value.args else value
        assert isinstance(value, (ast.Tuple, ast.List)), (attr, ast.dump(value))
        names = []
        for elt in value.elts:
            assert (
                isinstance(elt, ast.Attribute)
                and isinstance(elt.value, ast.Name)
                and elt.value.id == "self"
            ), ast.dump(elt)
            names.append(elt.attr)
        return names
    raise AssertionError(f"missing self.{attr} assignment")


class TieredPrefillSentinelZeroRangesTests(unittest.TestCase):
    def test_init_sentinels_and_prefill_tuple_partition(self):
        source, _, cls = _runtime_class()
        init = _method(cls, "__init__")
        init_src = ast.get_source_segment(source, init)
        assert init_src is not None
        for field in SENTINEL_FIELDS:
            line = next(
                (line.strip() for line in init_src.splitlines() if f"self.{field} =" in line),
                None,
            )
            self.assertIsNotNone(line, field)
            self.assertIn("torch.full(", line, field)
            self.assertIn("-1", line, field)
        for field in PREFILL_ZERO_FIELDS:
            line = next(
                (line.strip() for line in init_src.splitlines() if f"self.{field} =" in line),
                None,
            )
            self.assertIsNotNone(line, field)
            self.assertIn("persistent_zeros(", line, field)
            self.assertNotIn("torch.full(", line, field)
        self.assertEqual(
            _tuple_attr_names(init, "zero_range_sentinel_tensors"),
            list(SENTINEL_FIELDS),
        )
        # The broad record_numeric_tensor tuple still contains every prefill field;
        # zero_ranges() excludes the sentinel subset explicitly via its own tuple.
        prefill = set(_tuple_attr_names(init, "prefill_wave_tensors"))
        self.assertEqual(prefill, set(PREFILL_ZERO_FIELDS) | {
            "prefill_slot_map",
            "prefill_wave_slots",
            "prefill_wave_comp",
            "prefill_wave_rslots",
        })

    def test_zero_ranges_ast_and_execution_exclude_all_eight_sentinels(self):
        source, tree, cls = _runtime_class()
        zero_ranges = _method(cls, "zero_ranges")
        segment = ast.get_source_segment(source, zero_ranges)
        assert segment is not None
        attrs = set(_self_attrs(zero_ranges))
        # Prefill sentinels are hidden behind the tuple attribute (not direct
        # attrs), while owner/comp sentinels remain listed and are filtered by
        # identity before returning ranges.
        for field in ("prefill_slot_map", "prefill_wave_slots", "prefill_wave_comp", "prefill_wave_rslots"):
            self.assertNotIn(field, attrs)
        self.assertIn("zero_range_sentinel_tensors", attrs)
        self.assertIn("t.data_ptr(), t.numel() * t.element_size()", segment)

        # Execute the real zero_ranges body against a fake runtime: it builds the
        # existing tuple (which still expands *self.prefill_wave_tensors and lists
        # the four owner/comp sentinels) and must filter all eight -1 sentinels.
        module = ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__", names=[ast.alias(name="annotations")], level=0
                ),
                zero_ranges,
            ],
            type_ignores=[],
        )
        ast.fix_missing_locations(module)
        import importlib.util

        roles_spec = importlib.util.spec_from_file_location(
            "tiered_moe_zero_roles", RUNTIME_PATH.with_name("zero_roles.py")
        )
        assert roles_spec is not None and roles_spec.loader is not None
        roles_mod = importlib.util.module_from_spec(roles_spec)
        roles_spec.loader.exec_module(roles_mod)
        csf_spec = importlib.util.spec_from_file_location(
            "tiered_moe_csf_sentinel_zero", RUNTIME_PATH.with_name("csf_sentinel_zero.py")
        )
        assert csf_spec is not None and csf_spec.loader is not None
        csf_mod = importlib.util.module_from_spec(csf_spec)
        csf_spec.loader.exec_module(csf_mod)
        namespace: dict[str, object] = {
            "zero_state_tensors": roles_mod.zero_state_tensors,
            "exclude_csf_active_ids": csf_mod.exclude_csf_active_ids,
        }
        exec(compile(module, str(RUNTIME_PATH), "exec"), namespace)
        execute_zero_ranges = namespace["zero_ranges"]

        field_tensors = {
            field: _FakeTensor(0x1000 + index * 0x100, 8 + index)
            for index, field in enumerate(SENTINEL_FIELDS + PREFILL_ZERO_FIELDS)
        }
        prefill_fields = (
            "prefill_expert_tile_base",
            "prefill_slot_map",
            "prefill_active_flag",
            "prefill_cold_experts",
            "prefill_cold_count",
            "prefill_wave_slots",
            "prefill_wave_comp",
            "prefill_wave_cookies",
            "prefill_wave_rslots",
            "prefill_wave_n_cmds",
        )
        self.assertEqual(set(prefill_fields), set(PREFILL_ZERO_FIELDS) | {
            "prefill_slot_map",
            "prefill_wave_slots",
            "prefill_wave_comp",
            "prefill_wave_rslots",
        })

        class FakeRuntime:
            is_trellis_p8 = False
            stg_w1 = None
            zero_range_sentinel_tensors = tuple(field_tensors[f] for f in SENTINEL_FIELDS)
            prefill_wave_tensors = tuple(field_tensors[f] for f in prefill_fields)

            def __getattr__(self, name):
                if name.startswith("_"):
                    raise AttributeError(name)
                if name not in field_tensors:
                    field_tensors[name] = _FakeTensor(0x9000 + len(field_tensors) * 0x100, 3)
                return field_tensors[name]

        result = execute_zero_ranges(FakeRuntime())
        returned_ptrs = {ptr for ptr, _ in result}
        sentinel_ptrs = {field_tensors[f].data_ptr() for f in SENTINEL_FIELDS}
        self.assertFalse(returned_ptrs & sentinel_ptrs)
        for field in PREFILL_ZERO_FIELDS:
            self.assertIn(field_tensors[field].data_ptr(), returned_ptrs, field)
        # Non-prefill zero state stays included; only the eight -1 sentinels drop.
        self.assertIn(field_tensors["wait_n_cmds"].data_ptr(), returned_ptrs)
        self.assertIn(field_tensors["vram_last_use"].data_ptr(), returned_ptrs)
        self.assertNotIn("vram_slot", field_tensors)
        self.assertNotIn("ram_slot", field_tensors)

    def test_exact_sentinel_bytes_at_wide_defaults(self):
        layers, experts, s_active_max = 40, 384, 128
        total_experts = layers * experts
        prefill_wave_cap = max(1, min(experts, s_active_max) // 2)
        wave_buf_len = 2 * max(prefill_wave_cap, min(experts, s_active_max))
        self.assertEqual(prefill_wave_cap, 64)
        self.assertEqual(wave_buf_len, 256)
        sizes = {
            "vram_owner": total_experts * 4,
            "vram_slot_comp": total_experts * 4,
            "ram_owner": total_experts * 4,
            "ram_slot_comp": total_experts * 4,
            "prefill_slot_map": experts * 4,
            "prefill_wave_slots": wave_buf_len * 4,
            "prefill_wave_comp": wave_buf_len * 4,
            "prefill_wave_rslots": wave_buf_len * 4,
        }
        self.assertEqual(sizes["vram_owner"], 61_440)
        self.assertEqual(sizes["prefill_slot_map"], 1_536)
        self.assertEqual(sizes["prefill_wave_slots"], 1_024)
        self.assertEqual(sum(sizes.values()), 250_368)
        general = (
            4 * total_experts * 4
            + experts * 4
            + 3 * wave_buf_len * 4
        )
        self.assertEqual(general, 250_368)

    def test_bootstrap_forwards_tiered_zero_ranges_to_export(self):
        source = BOOTSTRAP_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(BOOTSTRAP_PATH))
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "PreparedModel"
        ]
        self.assertTrue(calls)
        forwarded = [
            segment for call in calls
            for segment in (ast.get_source_segment(source, call),)
            if segment is not None and "*tiered.zero_ranges()" in segment
        ]
        self.assertTrue(forwarded)


if __name__ == "__main__":
    unittest.main()

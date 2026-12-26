# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib static proofs for Step-5 speculative stored-zero export ranges."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = (
    ROOT / "hyperflare_recipes" / "recipes" / "step5" / "speculation_zero.py"
)
BOOTSTRAP_PATH = ROOT / "hyperflare_recipes" / "recipes" / "step5" / "bootstrap.py"
SPECULATION_PATH = ROOT / "hyperflare_recipes" / "components" / "speculation.py"
CAUSAL_DRAFT_PATH = ROOT / "hyperflare_recipes" / "components" / "causal_draft.py"


def _load_helper():
    spec = importlib.util.spec_from_file_location(
        "step5_speculation_zero_static", HELPER_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helper = _load_helper()


class _FakeTensor:
    def __init__(self, name, data_ptr, nbytes=256):
        self.name = name
        self._data_ptr = data_ptr
        self._nbytes = nbytes

    def data_ptr(self):
        return self._data_ptr

    @property
    def nbytes(self):
        return self._nbytes


def _speculation():
    return SimpleNamespace(
        rng=SimpleNamespace(
            generation=_FakeTensor("rng.generation", 0x1000),
            target_offset=_FakeTensor("rng.target_offset", 0x2000),
        ),
        offset=_FakeTensor("offset", 0x3000),
        generation=_FakeTensor("generation", 0x4000),
        sampling_scratch=None,
    )


class RoleTests(unittest.TestCase):
    def test_role_sets_are_exact_and_disjoint(self):
        self.assertEqual(helper.RNG_ZERO_ROLES, ("generation", "target_offset"))
        self.assertEqual(helper.SPECULATION_ZERO_ROLES, ("offset", "generation"))
        self.assertEqual(
            len(helper.RNG_ZERO_ROLES), len(set(helper.RNG_ZERO_ROLES))
        )
        self.assertEqual(
            len(helper.SPECULATION_ZERO_ROLES),
            len(set(helper.SPECULATION_ZERO_ROLES)),
        )

    def test_none_speculation_returns_empty(self):
        self.assertEqual(helper.speculation_zero_initialized_tensors(None), ())
        self.assertEqual(helper.speculation_zero_ranges(None), ())

    def test_selected_tensors_order(self):
        spec = _speculation()
        selected = helper.speculation_zero_initialized_tensors(spec)
        self.assertEqual(
            [t.name for t in selected],
            ["rng.generation", "rng.target_offset", "offset", "generation"],
        )
        ranges = helper.speculation_zero_ranges(spec)
        self.assertEqual(
            ranges,
            ((0x1000, 256), (0x2000, 256), (0x3000, 256), (0x4000, 256)),
        )

    def test_missing_or_none_owner_and_fields_fail_closed(self):
        spec = _speculation()
        spec.rng = None
        with self.assertRaises(ValueError):
            helper.speculation_zero_initialized_tensors(spec)
        for attr in ("rng", "offset", "generation"):
            spec = _speculation()
            delattr(spec, attr)
            with self.assertRaises(ValueError, msg=attr):
                helper.speculation_zero_initialized_tensors(spec)
        for owner, attr in (("rng", "generation"), ("rng", "target_offset"),
                            ("speculation", "offset"), ("speculation", "generation")):
            spec = _speculation()
            target = spec.rng if owner == "rng" else spec
            delattr(target, attr)
            with self.assertRaises(ValueError, msg=f"{owner}.{attr}"):
                helper.speculation_zero_initialized_tensors(spec)
            spec = _speculation()
            target = spec.rng if owner == "rng" else spec
            setattr(target, attr, None)
            with self.assertRaises(ValueError, msg=f"{owner}.{attr}=None"):
                helper.speculation_zero_initialized_tensors(spec)

    def test_bad_tensor_interfaces_fail_closed(self):
        spec = _speculation()
        spec.offset._nbytes = 0
        with self.assertRaises(ValueError):
            helper.speculation_zero_initialized_tensors(spec)

        spec = _speculation()
        spec.rng.generation._nbytes = None
        with self.assertRaises(ValueError):
            helper.speculation_zero_initialized_tensors(spec)

        spec = _speculation()
        spec.generation._data_ptr = 0
        with self.assertRaises(ValueError):
            helper.speculation_zero_initialized_tensors(spec)

        spec = _speculation()
        class NoPtr:
            nbytes = 8
        spec.offset = NoPtr()
        with self.assertRaises(ValueError):
            helper.speculation_zero_initialized_tensors(spec)

    def test_alias_or_overlap_fails_closed(self):
        spec = _speculation()
        spec.offset = spec.rng.generation
        with self.assertRaises(ValueError):
            helper.speculation_zero_initialized_tensors(spec)
        with self.assertRaises(ValueError):
            helper.speculation_zero_ranges(spec)

        spec = _speculation()
        spec.generation._data_ptr = 0x3000
        with self.assertRaises(ValueError):
            helper.speculation_zero_initialized_tensors(spec)
        with self.assertRaises(ValueError):
            helper.speculation_zero_ranges(spec)

        spec = _speculation()
        # Overlapping range with a distinct address.
        spec.generation._data_ptr = 0x10F0
        spec.generation._nbytes = 256
        with self.assertRaises(ValueError):
            helper.speculation_zero_initialized_tensors(spec)


class ByteWitnessTests(unittest.TestCase):
    def test_exact_step5_speculation_witness(self):
        self.assertEqual(helper.speculation_zero_bytes(32), 1024)
        self.assertEqual(helper.speculation_zero_bytes(32), 4 * 32 * 8)
        self.assertEqual(helper.speculation_zero_bytes(1), 32)
        self.assertEqual(helper.speculation_zero_bytes(4), 128)
        self.assertEqual(helper.speculation_zero_bytes(64), 2048)
        self.assertEqual(helper.speculation_zero_bytes(32) / 1024, 1.0)

    def test_bad_arguments_raise(self):
        for bad in (0, -1, True, 1.0, "32", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                helper.speculation_zero_bytes(bad)


class SourceParityTests(unittest.TestCase):
    def test_helper_is_pure_stdlib(self):
        tree = ast.parse(HELPER_PATH.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertEqual([alias.name for alias in node.names], ["__future__"])
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.module, "__future__")

    def test_shared_components_match_roles_and_zero_init(self):
        spec_tree = ast.parse(SPECULATION_PATH.read_text())
        rng_cls = next(
            node for node in spec_tree.body
            if isinstance(node, ast.ClassDef) and node.name == "SpeculativeRngState"
        )
        annotations = [
            node.target.id for node in rng_cls.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        ]
        self.assertEqual(annotations, list(helper.RNG_ZERO_ROLES))
        rng_source = ast.unparse(rng_cls)
        self.assertIn("generation", rng_source)
        self.assertIn("target_offset", rng_source)
        self.assertEqual(rng_source.count("torch.zeros(capacity, dtype=torch.int64"), 2)
        self.assertIn("device=device", rng_source)

        causal_source = CAUSAL_DRAFT_PATH.read_text()
        self.assertIn(
            "self.rng, self.draft_offset, self.draft_generation = o.rng, o.offset, o.generation",
            causal_source,
        )
        self.assertIn("self.draft_offset.copy_", causal_source)
        self.assertIn("self.draft_generation.copy_", causal_source)

    def test_step5_bootstrap_wires_speculation_zero_inside_guard(self):
        tree = ast.parse(BOOTSTRAP_PATH.read_text())
        module_imports = [
            node for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "speculation_zero"
        ]
        self.assertEqual(len(module_imports), 1)
        self.assertEqual(
            [alias.name for alias in module_imports[0].names],
            ["speculation_zero_initialized_tensors"],
        )
        prepare_rank = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "prepare_rank"
        )
        guard = next(
            node for node in ast.walk(prepare_rank)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and ast.unparse(node.test) == "speculation is not None"
        )
        guard_source = "\n".join(ast.unparse(stmt) for stmt in guard.body)
        self.assertIn("disposable.append(speculation.sampling_scratch)", guard_source)
        self.assertIn(
            "disposable.extend(speculation_zero_initialized_tensors(speculation))",
            guard_source,
        )
        source = BOOTSTRAP_PATH.read_text()
        self.assertIn(
            "rng=SpeculativeRngState.allocate(device, capacity=slots)",
            source,
        )
        self.assertIn(
            "offset=torch.zeros(slots, dtype=torch.int64, device=device)",
            source,
        )
        self.assertIn(
            "generation=torch.zeros(slots, dtype=torch.int64, device=device)",
            source,
        )
        self.assertIn("*storage_ranges(disposable)", source)
        self.assertIn("speculation),", source)  # retained in resources


if __name__ == "__main__":
    unittest.main()

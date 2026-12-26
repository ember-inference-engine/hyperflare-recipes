# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib verification for DeepSeek V4.1 attention/logits scratch lifetime overlay."""

from __future__ import annotations

import ast
from dataclasses import dataclass, fields, is_dataclass
import importlib.util
import math
from pathlib import Path
import struct
import sys
import types
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
OVERLAY_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "attention_logits_overlay.py"
)
SCRATCH_LIFETIME_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "scratch_lifetime.py"
)
ATTENTION_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "attention.py"
)
DECODER_PATH = (
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "decoder.py"
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


overlay_mod = _load_module("deepseek41_attention_logits_overlay_test", OVERLAY_PATH)
scratch_lifetime_mod = _load_module("deepseek41_scratch_lifetime_test", SCRATCH_LIFETIME_PATH)


class _FakeDtype:
    def __init__(self, name: str, itemsize: int):
        self.name = name
        self.itemsize = itemsize

    def __repr__(self) -> str:
        return f"torch.{self.name}"

    def __str__(self) -> str:
        return f"torch.{self.name}"


class _FakeDevice:
    def __init__(self, spec, index: int | None = None):
        if isinstance(spec, _FakeDevice):
            self.type = spec.type
            self.index = spec.index if index is None else index
            return
        if isinstance(spec, str):
            dev_type, _, raw_idx = spec.partition(":")
            self.type = dev_type
            self.index = int(raw_idx) if raw_idx else index
            return
        raise TypeError(f"unsupported device spec: {spec!r}")

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeDevice) and (self.type, self.index) == (
            other.type,
            other.index,
        )

    def __hash__(self) -> int:
        return hash((self.type, self.index))

    def __repr__(self) -> str:
        if self.index is None:
            return f"device(type={self.type!r})"
        return f"device(type={self.type!r}, index={self.index})"


class _FakeStorage:
    _next_ptr = 0x1000_0000

    def __init__(self, nbytes: int, device: _FakeDevice):
        self.device = device
        self.nbytes = nbytes
        self.buf = bytearray(nbytes) if device.type != "meta" else bytearray()
        self._ptr = _FakeStorage._next_ptr
        _FakeStorage._next_ptr += max(256, ((nbytes + 255) // 256) * 256)

    def data_ptr(self) -> int:
        return self._ptr


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: _FakeDtype,
        device: _FakeDevice,
        *,
        storage: _FakeStorage | None = None,
        byte_offset: int = 0,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._byte_offset = byte_offset
        nbytes = self.numel() * dtype.itemsize
        if storage is None:
            self._storage = _FakeStorage(nbytes, device)
        else:
            if device.type != "meta" and byte_offset + nbytes > storage.nbytes:
                raise IndexError(
                    f"view [{byte_offset}:{byte_offset + nbytes}] exceeds storage {storage.nbytes}"
                )
            self._storage = storage

    def numel(self) -> int:
        return math.prod(self.shape) if self.shape else 1

    def element_size(self) -> int:
        return self.dtype.itemsize

    @property
    def nbytes(self) -> int:
        return self.numel() * self.dtype.itemsize

    def untyped_storage(self) -> _FakeStorage:
        return self._storage

    def storage_offset(self) -> int:
        assert self._byte_offset % self.dtype.itemsize == 0
        return self._byte_offset // self.dtype.itemsize

    def data_ptr(self) -> int:
        return self._storage.data_ptr() + self._byte_offset

    def is_contiguous(self) -> bool:
        return True

    def view(self, *args):
        if len(args) == 1 and isinstance(args[0], _FakeDtype):
            new_dtype = args[0]
            assert self._byte_offset % new_dtype.itemsize == 0
            assert self.nbytes % new_dtype.itemsize == 0
            if not self.shape:
                new_shape = ()
            else:
                last_bytes = self.shape[-1] * self.dtype.itemsize
                assert last_bytes % new_dtype.itemsize == 0
                new_shape = (*self.shape[:-1], last_bytes // new_dtype.itemsize)
            return _FakeTensor(
                new_shape,
                new_dtype,
                self.device,
                storage=self._storage,
                byte_offset=self._byte_offset,
            )
        shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
        shape = tuple(shape)
        if -1 in shape:
            assert shape.count(-1) == 1
            known = math.prod(dim for dim in shape if dim != -1)
            inferred = self.numel() // known
            shape = tuple(inferred if dim == -1 else dim for dim in shape)
        assert math.prod(shape) == self.numel()
        return _FakeTensor(
            shape,
            self.dtype,
            self.device,
            storage=self._storage,
            byte_offset=self._byte_offset,
        )

    def reshape(self, *args):
        return self.view(*args)

    def __getitem__(self, key):
        assert isinstance(key, slice) and key.step in (None, 1)
        start = 0 if key.start is None else key.start
        stop = self.shape[0] if key.stop is None else min(key.stop, self.shape[0])
        assert 0 <= start <= stop <= self.shape[0]
        stride_elems = math.prod(self.shape[1:]) if len(self.shape) > 1 else 1
        byte_offset = self._byte_offset + start * stride_elems * self.dtype.itemsize
        new_shape = (stop - start, *self.shape[1:])
        return _FakeTensor(
            new_shape,
            self.dtype,
            self.device,
            storage=self._storage,
            byte_offset=byte_offset,
        )

    def zero_(self):
        if self.device.type != "meta" and self.nbytes > 0:
            end = self._byte_offset + self.nbytes
            self._storage.buf[self._byte_offset:end] = bytes(self.nbytes)
        return self

    def fill_(self, value):
        if self.device.type != "meta" and self.nbytes > 0:
            if self.dtype.name == "int32":
                pattern = struct.pack("<i", int(value))
            elif self.dtype.name == "float32":
                pattern = struct.pack("<f", float(value))
            elif self.dtype.name == "uint8":
                pattern = bytes([int(value) & 0xFF])
            elif self.dtype.name == "bfloat16":
                raw = struct.pack("<f", float(value))
                pattern = raw[2:4]
            else:
                raise AssertionError(f"unsupported dtype for fill_: {self.dtype}")
            end = self._byte_offset + self.nbytes
            self._storage.buf[self._byte_offset:end] = pattern * self.numel()
        return self

    def raw_bytes(self) -> bytes:
        return bytes(self._storage.buf[self._byte_offset:self._byte_offset + self.nbytes])


def _make_fake_torch():
    fake = types.SimpleNamespace()
    fake.uint8 = _FakeDtype("uint8", 1)
    fake.bfloat16 = _FakeDtype("bfloat16", 2)
    fake.float32 = _FakeDtype("float32", 4)
    fake.int32 = _FakeDtype("int32", 4)
    fake.Tensor = _FakeTensor
    fake.device = _FakeDevice
    fake.cuda = types.SimpleNamespace(current_device=lambda: 0)

    def _empty(shape, *, dtype=fake.float32, device="cpu"):
        return _FakeTensor(tuple(shape), dtype, _FakeDevice(device))

    def _zeros(shape, *, dtype=fake.float32, device="cpu"):
        return _empty(shape, dtype=dtype, device=device).zero_()

    fake.empty = _empty
    fake.zeros = _zeros
    return fake


def _fake_declaration_tensor(examples, role, shape, dtype, device):
    resolved = _FakeDevice(device)
    if resolved.type == "cuda" and resolved.index is None:
        resolved = _FakeDevice("cuda", 0)
    needed = math.prod(shape) if shape else 1
    if examples is None:
        return _FakeTensor(tuple(shape), dtype, resolved).zero_()
    key = (role, dtype, resolved)
    existing = examples.get(key)
    if not isinstance(existing, _FakeTensor) or existing.numel() < needed:
        existing = _FakeTensor(tuple(shape), dtype, resolved).zero_()
        examples[key] = existing
    if tuple(existing.shape) == tuple(shape):
        return existing
    return existing.view(-1)[:needed].view(tuple(shape))


class _FakeShard:
    def __init__(self, rank: int, world: int):
        self.rank = rank
        self.world = world

    def padded_partition(self, total: int, *, alignment: int = 1) -> tuple[int, int]:
        chunk = ((total + self.world - 1) // self.world + alignment - 1) // alignment * alignment
        first = self.rank * chunk
        return first, first + chunk


def _build_production_scratch_env():
    """Compile production AttentionScratch and Scratch classes against fake torch."""
    fake_torch = _make_fake_torch()

    pkg_name = "_fake_ds41_overlay_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = []
    sys.modules[pkg_name] = pkg
    sys.modules[f"{pkg_name}.attention_logits_overlay"] = overlay_mod
    sys.modules[f"{pkg_name}.scratch_lifetime"] = scratch_lifetime_mod

    @dataclass(frozen=True)
    class _StubMHCScratch:
        normalized: _FakeTensor

        @classmethod
        def allocate(cls, tokens, width, device, *, buffers=None):
            t = (
                buffers.zeros((tokens, width), fake_torch.bfloat16)
                if buffers is not None
                else fake_torch.zeros((tokens, width), dtype=fake_torch.bfloat16, device=device)
            )
            return cls(t)

    @dataclass(frozen=True)
    class _StubEngramScratch:
        local: _FakeTensor

        @classmethod
        def allocate(cls, tokens, device, *, world=1, buffers=None):
            t = (
                buffers.zeros((tokens, 2048), fake_torch.bfloat16)
                if buffers is not None
                else fake_torch.zeros((tokens, 2048), dtype=fake_torch.bfloat16, device=device)
            )
            return cls(t)

    @dataclass(frozen=True)
    class _StubMLPScratch:
        gate_up: _FakeTensor

        @classmethod
        def allocate(cls, tokens, width, inter, device, *, buffers=None):
            t = (
                buffers.zeros((tokens, inter), fake_torch.bfloat16)
                if buffers is not None
                else fake_torch.zeros((tokens, inter), dtype=fake_torch.bfloat16, device=device)
            )
            return cls(t)

    @dataclass(frozen=True)
    class _StubRouterScratch:
        indices: _FakeTensor

        @classmethod
        def allocate(cls, tokens, device, *, experts=384, top_k=6, buffers=None):
            t = (
                buffers.zeros((tokens, top_k), fake_torch.int32)
                if buffers is not None
                else fake_torch.zeros((tokens, top_k), dtype=fake_torch.int32, device=device)
            )
            return cls(t)

    attn_tree = ast.parse(ATTENTION_PATH.read_text(encoding="utf-8"), filename=str(ATTENTION_PATH))
    attn_cls = next(
        node
        for node in attn_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AttentionScratch"
    )
    attn_mod = ast.Module(body=[attn_cls], type_ignores=[])
    ast.fix_missing_locations(attn_mod)
    attn_module = types.ModuleType(f"{pkg_name}.attention")
    attn_module.__package__ = pkg_name
    sys.modules[attn_module.__name__] = attn_module
    attn_module.__dict__.update({
        "dataclass": dataclass,
        "torch": fake_torch,
        "TensorParallelShard": _FakeShard,
        "declaration_tensor": _fake_declaration_tensor,
    })
    exec(compile(attn_mod, str(ATTENTION_PATH), "exec"), attn_module.__dict__)
    AttentionScratch = attn_module.__dict__["AttentionScratch"]

    dec_tree = ast.parse(DECODER_PATH.read_text(encoding="utf-8"), filename=str(DECODER_PATH))
    wanted_names = {
        "_DeclarationBuffers",
        "_dtype_itemsize",
        "_typed_slab_view",
        "_canonical_device",
        "Scratch",
        "DraftScratch",
    }
    selected = [
        node
        for node in dec_tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted_names
    ]
    dec_mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(dec_mod)
    dec_module = types.ModuleType(f"{pkg_name}.decoder")
    dec_module.__package__ = pkg_name
    sys.modules[dec_module.__name__] = dec_module
    dec_module.__dict__.update({
        "dataclass": dataclass,
        "fields": fields,
        "is_dataclass": is_dataclass,
        "math": math,
        "torch": fake_torch,
        "TensorParallelShard": _FakeShard,
        "declaration_tensor": _fake_declaration_tensor,
        "AttentionScratch": AttentionScratch,
        "MHCScratch": _StubMHCScratch,
        "EngramScratch": _StubEngramScratch,
        "MLPScratch": _StubMLPScratch,
        "RouterScratch": _StubRouterScratch,
    })
    exec(compile(dec_mod, str(DECODER_PATH), "exec"), dec_module.__dict__)
    return (
        fake_torch,
        AttentionScratch,
        dec_module.__dict__["Scratch"],
        dec_module.__dict__["DraftScratch"],
        _fake_declaration_tensor,
    )


def _tensor_byte_range(tensor: _FakeTensor) -> tuple[int, int]:
    return tensor.data_ptr(), tensor.data_ptr() + tensor.nbytes


def _tensors_overlap(left: _FakeTensor, right: _FakeTensor) -> bool:
    if left.nbytes == 0 or right.nbytes == 0:
        return False
    l0, l1 = _tensor_byte_range(left)
    r0, r1 = _tensor_byte_range(right)
    return max(l0, r0) < min(l1, r1)


class TestDeepSeek41AttentionLogitsOverlay(unittest.TestCase):
    def test_working_specs_match_attention_declaration_specs_ast(self):
        """AST parity check against AttentionScratch.declaration_specs (including BF16 index_weights)."""
        attn_tree = ast.parse(
            ATTENTION_PATH.read_text(encoding="utf-8"), filename=str(ATTENTION_PATH)
        )
        attn_cls = next(
            node
            for node in attn_tree.body
            if isinstance(node, ast.ClassDef) and node.name == "AttentionScratch"
        )
        decl_fn = next(
            node
            for node in attn_cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "declaration_specs"
        )
        ret = next(node for node in decl_fn.body if isinstance(node, ast.Return))
        assert isinstance(ret.value, ast.Tuple)

        parsed_roles = []
        parsed_working = []
        for elem in ret.value.elts:
            assert isinstance(elem, ast.Tuple) and len(elem.elts) == 4
            role = ast.literal_eval(elem.elts[0])
            dtype_attr = elem.elts[2]
            assert isinstance(dtype_attr, ast.Attribute) and dtype_attr.attr in (
                "bfloat16",
                "int32",
                "float32",
            )
            fill = ast.literal_eval(elem.elts[3])
            parsed_roles.append((role, dtype_attr.attr, fill))
            if role not in overlay_mod.DEDICATED_ATTENTION_ROLES:
                parsed_working.append((role, dtype_attr.attr))
                self.assertIsNone(fill, f"overlaid role {role} must be zero-initialized")

        self.assertEqual(len(parsed_roles), 13)
        self.assertEqual(
            {role for role, _, fill in parsed_roles if fill is not None},
            {"attn.selected", "attn.candidates"},
        )
        self.assertIn(("attn.index_weights", "bfloat16"), parsed_working)

        planner_working = [
            (role, dtype_name)
            for role, _, dtype_name in overlay_mod.deepseek41_attention_working_specs(4096, 64)
        ]
        self.assertEqual(parsed_working, planner_working)

    def test_exact_byte_accounting_dp4_ep4_and_narrow_geometries(self):
        # DP4-EP4 4096x64, local_logits_rows=1536, full_logits_rows=0.
        attn_entries = overlay_mod.deepseek41_attention_working_entries(4096, 64)
        logits_entries = overlay_mod.deepseek41_logits_entries(
            1536, 129280, full_logits_rows=0, logits_dtype="float32"
        )
        layout = overlay_mod.plan_overlay(attn_entries, logits_entries)

        # Verify attn.index_weights is BF16 (4096 * 32 * 2 = 262,144 B), not FP32.
        attn_sizes = dict(attn_entries)
        self.assertEqual(attn_sizes["attn.index_weights"], 4096 * 32 * 2)
        self.assertEqual(layout.attention.total_bytes, 644_087_808)
        self.assertEqual(layout.logits.total_bytes, 794_296_320)
        self.assertEqual(layout.slab_bytes, 794_296_320)
        self.assertEqual(layout.saved_bytes, 644_087_808)
        self.assertEqual(layout.saved_bytes // 113_920, 5653)
        self.assertTrue(overlay_mod.region_is_disjoint(layout.attention))
        self.assertTrue(overlay_mod.region_is_disjoint(layout.logits))
        for offset in (*layout.attention.offsets.values(), *layout.logits.offsets.values()):
            self.assertEqual(offset % overlay_mod.OVERLAY_ALIGNMENT, 0)

        # Narrow TP4 4096x16 with both local_logits and gathered full logits.
        narrow_attn = overlay_mod.deepseek41_attention_working_entries(4096, 16)
        narrow_logits = overlay_mod.deepseek41_logits_entries(
            16, 32320, full_logits_rows=16, full_vocabulary=129280, logits_dtype="float32"
        )
        narrow_layout = overlay_mod.plan_overlay(narrow_attn, narrow_logits)
        self.assertTrue(overlay_mod.region_is_disjoint(narrow_layout.attention))
        self.assertTrue(overlay_mod.region_is_disjoint(narrow_layout.logits))
        self.assertEqual(narrow_layout.logits.offsets["scratch.local_logits"], 0)
        self.assertGreaterEqual(
            narrow_layout.logits.offsets["scratch.logits"], 16 * 32320 * 4
        )
        self.assertEqual(narrow_layout.saved_bytes, narrow_layout.logits.total_bytes)

        # BF16 draft geometry.
        draft_attn = overlay_mod.deepseek41_attention_working_entries(128, 64)
        draft_logits = overlay_mod.deepseek41_logits_entries(
            128, 129280, full_logits_rows=0, logits_dtype="bfloat16"
        )
        draft_layout = overlay_mod.plan_overlay(draft_attn, draft_logits)
        self.assertEqual(draft_layout.logits.total_bytes, 128 * 129280 * 2)
        self.assertEqual(
            draft_layout.saved_bytes,
            min(draft_layout.attention.total_bytes, draft_layout.logits.total_bytes),
        )

    def test_production_scratch_overlay_disjointness_and_sentinel_isolation(self):
        fake_torch, _, Scratch, DraftScratch, _ = _build_production_scratch_env()
        examples: dict = {}

        # Smaller dimensions that preserve exact world=1 (64 heads) and world=4 (16 heads) contracts.
        dp = Scratch.allocate(
            32, 16, 1, "cpu", candidate_tokens=8, local_logits_rows=12, full_logits_rows=0,
            examples=examples,
        )
        self.assertIs(dp.logits, dp.local_logits)
        self.assertEqual(dp.attention.index_weights.dtype, fake_torch.bfloat16)
        self.assertEqual(dp.attention.index_weights.shape, (32, 32))
        self.assertEqual(dp.local_logits.dtype, fake_torch.float32)

        # All values stored in examples must be tensors (never layout metadata objects).
        for key, value in examples.items():
            self.assertIsInstance(value, fake_torch.Tensor, f"non-tensor entry at {key!r}")

        slab_key = ("scratch.attention_logits_overlay.float32", fake_torch.uint8, fake_torch.device("cpu"))
        self.assertIn(slab_key, examples)
        slab = examples[slab_key]
        self.assertEqual(dp.local_logits.untyped_storage().data_ptr(), slab.untyped_storage().data_ptr())
        self.assertIn(("scratch.local_logits", fake_torch.float32, fake_torch.device("cpu")), examples)
        self.assertNotIn(("scratch.logits", fake_torch.float32, fake_torch.device("cpu")), examples)

        # All 10 working attention tensors live inside slab and are pairwise disjoint & 256B-aligned.
        working_tensors = [
            dp.attention.projected,
            dp.attention.query_low,
            dp.attention.query,
            dp.attention.window_values,
            dp.attention.attended,
            dp.attention.output,
            dp.attention.index_query,
            dp.attention.index_weights,
            dp.attention.index_keys,
            dp.attention.normalized_keys,
        ]
        for idx, tensor in enumerate(working_tensors):
            self.assertEqual(tensor.untyped_storage().data_ptr(), slab.untyped_storage().data_ptr())
            self.assertEqual((tensor.data_ptr() - slab.data_ptr()) % 256, 0)
            for other in working_tensors[idx + 1:]:
                self.assertFalse(_tensors_overlap(tensor, other))

        # All 10 legacy attn.* working roles are also registered in examples on the live slab.
        overlaid_attn_roles = (
            "attn.projected",
            "attn.query_low",
            "attn.query",
            "attn.window_values",
            "attn.attended",
            "attn.output",
            "attn.index_query",
            "attn.index_weights",
            "attn.index_keys",
            "attn.normalized_keys",
        )
        registered_attn = []
        for role in overlaid_attn_roles:
            key = (role, fake_torch.bfloat16, fake_torch.device("cpu"))
            self.assertIn(key, examples, f"missing legacy declaration role {role}")
            reg = examples[key]
            self.assertEqual(reg.untyped_storage().data_ptr(), slab.untyped_storage().data_ptr())
            self.assertEqual((reg.data_ptr() - slab.data_ptr()) % 256, 0)
            registered_attn.append(reg)
        for idx, reg in enumerate(registered_attn):
            for other in registered_attn[idx + 1:]:
                self.assertFalse(_tensors_overlap(reg, other))

        # Dedicated selector roles stay off the slab and never write -1 (0xffffffff NaN) into logits.
        for dedicated in (
            dp.attention.selected,
            dp.attention.candidates,
            dp.attention.candidate_counts,
        ):
            self.assertNotEqual(
                dedicated.untyped_storage().data_ptr(), slab.untyped_storage().data_ptr()
            )
            self.assertFalse(_tensors_overlap(dedicated, dp.local_logits))
        self.assertEqual(dp.attention.selected.raw_bytes()[:4], struct.pack("<i", -1))
        self.assertEqual(dp.attention.candidates.raw_bytes()[:4], struct.pack("<i", -1))
        self.assertEqual(dp.local_logits.raw_bytes(), bytes(dp.local_logits.nbytes))

        # DraftScratch uses its own BF16 slab when examples=None.
        draft = DraftScratch.allocate(16, 16, 1, "cpu", candidate_tokens=1, full_logits_rows=0)
        self.assertEqual(draft.local_logits.dtype, fake_torch.bfloat16)
        self.assertEqual(
            draft.attention.query.untyped_storage().data_ptr(),
            draft.local_logits.untyped_storage().data_ptr(),
        )
        self.assertNotEqual(
            draft.attention.selected.untyped_storage().data_ptr(),
            draft.local_logits.untyped_storage().data_ptr(),
        )
        self.assertIsNone(draft.engram)
        self.assertIs(draft.engram_residual, draft.residual)
        with_engram = DraftScratch.allocate(
            16, 16, 1, "cpu", candidate_tokens=1, full_logits_rows=0, include_engram=True,
        )
        self.assertIsNotNone(with_engram.engram)
        self.assertIsNot(with_engram.engram_residual, with_engram.residual)

    def test_descending_and_ascending_slab_growth_rehoming_and_full_logits_disjointness(self):
        fake_torch, _, Scratch, _, decl_tensor = _build_production_scratch_env()
        dev = fake_torch.device("cpu")
        slab_key = ("scratch.attention_logits_overlay.float32", fake_torch.uint8, dev)
        local_key = ("scratch.local_logits", fake_torch.float32, dev)
        logits_key = ("scratch.logits", fake_torch.float32, dev)

        # 1. Descending (production bootstrap order): DP4-EP4 wide -> narrow TP4 with full logits.
        # Because wide local_logits fills the 6,205,440 B slab, narrow.logits must stay off-slab
        # so examples[local_key] and examples[logits_key] remain disjoint for every world/row slice.
        desc_examples: dict = {}
        wide = Scratch.allocate(
            32, 16, 1, "cpu", candidate_tokens=8, local_logits_rows=12, full_logits_rows=0,
            examples=desc_examples,
        )
        wide_slab_ptr = desc_examples[slab_key].untyped_storage().data_ptr()
        narrow = Scratch.allocate(
            32, 4, 4, "cpu", candidate_tokens=8, examples=desc_examples,
        )
        self.assertEqual(desc_examples[slab_key].untyped_storage().data_ptr(), wide_slab_ptr)
        self.assertEqual(wide.local_logits.untyped_storage().data_ptr(), wide_slab_ptr)
        self.assertEqual(wide.attention.query.untyped_storage().data_ptr(), wide_slab_ptr)
        self.assertEqual(narrow.local_logits.untyped_storage().data_ptr(), wide_slab_ptr)
        self.assertEqual(narrow.attention.query.untyped_storage().data_ptr(), wide_slab_ptr)
        self.assertNotEqual(narrow.logits.untyped_storage().data_ptr(), wide_slab_ptr)
        self.assertFalse(_tensors_overlap(narrow.local_logits, narrow.logits))
        self.assertFalse(_tensors_overlap(desc_examples[local_key], desc_examples[logits_key]))

        # Simultaneous TP4 and TP2 PreparedMarkov / PreparedResume slices stay disjoint.
        for vocab in (32320, 64640, 129280):
            mk_local = decl_tensor(desc_examples, "scratch.local_logits", (4, vocab), fake_torch.float32, "cpu")
            mk_full = decl_tensor(desc_examples, "scratch.logits", (4, 129280), fake_torch.float32, "cpu")
            self.assertFalse(_tensors_overlap(mk_local, mk_full))

        # 1b. Descending when attention dominates the slab: full logits fits behind local_logits on slab.
        attn_dom_examples: dict = {}
        attn_wide = Scratch.allocate(
            128, 4, 1, "cpu", candidate_tokens=8, local_logits_rows=4, full_logits_rows=0,
            examples=attn_dom_examples,
        )
        attn_slab_ptr = attn_dom_examples[slab_key].untyped_storage().data_ptr()
        attn_narrow = Scratch.allocate(
            32, 4, 4, "cpu", candidate_tokens=8, examples=attn_dom_examples,
        )
        self.assertEqual(attn_dom_examples[slab_key].untyped_storage().data_ptr(), attn_slab_ptr)
        self.assertEqual(attn_wide.local_logits.untyped_storage().data_ptr(), attn_slab_ptr)
        self.assertEqual(attn_narrow.local_logits.untyped_storage().data_ptr(), attn_slab_ptr)
        self.assertEqual(attn_narrow.logits.untyped_storage().data_ptr(), attn_slab_ptr)
        self.assertFalse(_tensors_overlap(attn_dom_examples[local_key], attn_dom_examples[logits_key]))
        mk_tp2_local = decl_tensor(attn_dom_examples, "scratch.local_logits", (4, 64640), fake_torch.float32, "cpu")
        mk_tp2_full = decl_tensor(attn_dom_examples, "scratch.logits", (4, 129280), fake_torch.float32, "cpu")
        self.assertEqual(mk_tp2_local.untyped_storage().data_ptr(), attn_slab_ptr)
        self.assertEqual(mk_tp2_full.untyped_storage().data_ptr(), attn_slab_ptr)
        self.assertFalse(_tensors_overlap(mk_tp2_local, mk_tp2_full))

        # 2. Same-world no-growth role collision (local_logits_rows 1 -> 4, full_logits_rows=0):
        # examples[logits_key] must shift past the grown local extent when it fits in the slab.
        same_world_examples: dict = {}
        sw_first = Scratch.allocate(128, 4, 4, "cpu", local_logits_rows=1, examples=same_world_examples)
        sw_slab_ptr = same_world_examples[slab_key].untyped_storage().data_ptr()
        sw_second = Scratch.allocate(
            128, 4, 4, "cpu", local_logits_rows=4, full_logits_rows=0, examples=same_world_examples,
        )
        self.assertEqual(same_world_examples[slab_key].untyped_storage().data_ptr(), sw_slab_ptr)
        self.assertEqual(sw_first.logits.untyped_storage().data_ptr(), sw_slab_ptr)
        self.assertEqual(sw_second.local_logits.untyped_storage().data_ptr(), sw_slab_ptr)
        self.assertEqual(same_world_examples[logits_key].untyped_storage().data_ptr(), sw_slab_ptr)
        self.assertFalse(_tensors_overlap(same_world_examples[local_key], same_world_examples[logits_key]))
        sw_mk_local = decl_tensor(same_world_examples, "scratch.local_logits", (4, 32320), fake_torch.float32, "cpu")
        sw_mk_full = decl_tensor(same_world_examples, "scratch.logits", (4, 129280), fake_torch.float32, "cpu")
        self.assertEqual(sw_mk_local.untyped_storage().data_ptr(), sw_slab_ptr)
        self.assertEqual(sw_mk_full.untyped_storage().data_ptr(), sw_slab_ptr)
        self.assertFalse(_tensors_overlap(sw_mk_local, sw_mk_full))

        # 2b. Same-world no-growth eviction when the slab has no headroom behind grown local_logits.
        tight_examples: dict = {}
        Scratch.allocate(4, 4, 4, "cpu", local_logits_rows=1, examples=tight_examples)
        tight_slab_ptr = tight_examples[slab_key].untyped_storage().data_ptr()
        Scratch.allocate(4, 4, 4, "cpu", local_logits_rows=4, full_logits_rows=0, examples=tight_examples)
        self.assertEqual(tight_examples[slab_key].untyped_storage().data_ptr(), tight_slab_ptr)
        self.assertNotIn(logits_key, tight_examples)
        tight_mk_local = decl_tensor(tight_examples, "scratch.local_logits", (4, 32320), fake_torch.float32, "cpu")
        tight_mk_full = decl_tensor(tight_examples, "scratch.logits", (4, 129280), fake_torch.float32, "cpu")
        self.assertFalse(_tensors_overlap(tight_mk_local, tight_mk_full))

        # 3. Ascending growth (narrow TP4 -> wider DP4-EP4 full_logits_rows=0):
        # examples drops all references to first_slab_ptr and evicts the incompatible logits key;
        # already-returned `first` dataclass views keep their original first_slab_ptr binding
        # (matching declaration_tensor semantics when callers allocate in ascending order).
        asc_examples: dict = {}
        first = Scratch.allocate(8, 4, 4, "cpu", candidate_tokens=4, examples=asc_examples)
        first_slab_ptr = asc_examples[slab_key].untyped_storage().data_ptr()
        self.assertEqual(first.logits.untyped_storage().data_ptr(), first_slab_ptr)
        self.assertFalse(_tensors_overlap(first.local_logits, first.logits))

        second = Scratch.allocate(
            32, 16, 1, "cpu", candidate_tokens=8, local_logits_rows=12, full_logits_rows=0,
            examples=asc_examples,
        )
        second_slab_ptr = asc_examples[slab_key].untyped_storage().data_ptr()
        self.assertNotEqual(second_slab_ptr, first_slab_ptr)
        self.assertEqual(second.local_logits.untyped_storage().data_ptr(), second_slab_ptr)
        # Rehoming updates examples, not previously returned Scratch dataclass fields.
        self.assertEqual(first.logits.untyped_storage().data_ptr(), first_slab_ptr)
        self.assertEqual(first.attention.query.untyped_storage().data_ptr(), first_slab_ptr)
        # examples itself retains zero references to first_slab_ptr and evicts colliding logits_key.
        self.assertNotIn(
            first_slab_ptr,
            {t.untyped_storage().data_ptr() for t in asc_examples.values()},
        )
        self.assertEqual(asc_examples[local_key].untyped_storage().data_ptr(), second_slab_ptr)
        self.assertNotIn(logits_key, asc_examples)
        # Simultaneous TP2 local (4, 64640) and full (4, 129280) after growth must not overlap.
        tp2_local = decl_tensor(asc_examples, "scratch.local_logits", (4, 64640), fake_torch.float32, "cpu")
        tp2_full = decl_tensor(asc_examples, "scratch.logits", (4, 129280), fake_torch.float32, "cpu")
        self.assertEqual(tp2_local.untyped_storage().data_ptr(), second_slab_ptr)
        self.assertNotEqual(tp2_full.untyped_storage().data_ptr(), second_slab_ptr)
        self.assertFalse(_tensors_overlap(tp2_local, tp2_full))

        # 4. Ascending growth when prior logits stays larger than new logits while attention grows slab.
        asc2_examples: dict = {}
        big_logits = Scratch.allocate(4, 8, 4, "cpu", candidate_tokens=4, examples=asc2_examples)
        old_ptr = asc2_examples[slab_key].untyped_storage().data_ptr()
        big_attn = Scratch.allocate(64, 2, 1, "cpu", candidate_tokens=8, examples=asc2_examples)
        new_ptr = asc2_examples[slab_key].untyped_storage().data_ptr()
        self.assertNotEqual(new_ptr, old_ptr)
        self.assertEqual(big_attn.logits.untyped_storage().data_ptr(), new_ptr)
        self.assertEqual(asc2_examples[local_key].untyped_storage().data_ptr(), new_ptr)
        self.assertEqual(asc2_examples[logits_key].untyped_storage().data_ptr(), new_ptr)
        self.assertEqual(asc2_examples[logits_key].shape, big_logits.logits.shape)
        self.assertFalse(_tensors_overlap(asc2_examples[local_key], asc2_examples[logits_key]))
        self.assertNotIn(
            old_ptr,
            {t.untyped_storage().data_ptr() for t in asc2_examples.values()},
        )

    def test_preseeded_candidates_external_bf16_alias_zero_logits_and_meta_fallbacks(self):
        fake_torch, AttentionScratch, Scratch, DraftScratch, decl_tensor = _build_production_scratch_env()
        dev = fake_torch.device("cpu")

        # 1. Pre-seeded attn.candidates must NOT disable the overlay and must be reused intact.
        preseed_examples: dict = {}
        preseeded = decl_tensor(preseed_examples, "attn.candidates", (16, 16384), fake_torch.int32, "cpu")
        preseeded_ptr = preseeded.untyped_storage().data_ptr()
        sc = Scratch.allocate(
            16, 4, 1, "cpu", candidate_tokens=8, local_logits_rows=4, full_logits_rows=0,
            examples=preseed_examples,
        )
        slab_key = ("scratch.attention_logits_overlay.float32", fake_torch.uint8, dev)
        self.assertIn(slab_key, preseed_examples)
        self.assertEqual(sc.attention.candidates.untyped_storage().data_ptr(), preseeded_ptr)
        self.assertEqual(
            sc.attention.query.untyped_storage().data_ptr(),
            sc.local_logits.untyped_storage().data_ptr(),
        )

        # 2. Pre-aliased external BF16 scratch.local_logits inside target FP32 storage is preserved,
        # and DraftScratch's fallback AttentionScratch.allocate reuses all 10 registered attn.* views
        # from the FP32 overlay slab at zero extra attention VRAM (exact #69/#75 composition).
        alias_examples: dict = {}
        target = Scratch.allocate(
            16, 8, 1, "cpu", candidate_tokens=4, local_logits_rows=8, full_logits_rows=0,
            examples=alias_examples,
        )
        target_slab_ptr = target.local_logits.untyped_storage().data_ptr()
        bf16_view = target.local_logits.view(fake_torch.bfloat16).view(-1)[:8 * 129280].view((8, 129280))
        alias_examples[("scratch.local_logits", fake_torch.bfloat16, dev)] = bf16_view
        draft = DraftScratch.allocate(
            8, 8, 1, "cpu", candidate_tokens=1, full_logits_rows=0, examples=alias_examples,
        )
        self.assertNotIn(
            ("scratch.attention_logits_overlay.bfloat16", fake_torch.uint8, dev), alias_examples
        )
        self.assertEqual(draft.local_logits.untyped_storage().data_ptr(), target_slab_ptr)
        draft_working = (
            draft.attention.projected,
            draft.attention.query_low,
            draft.attention.query,
            draft.attention.window_values,
            draft.attention.attended,
            draft.attention.output,
            draft.attention.index_query,
            draft.attention.index_weights,
            draft.attention.index_keys,
            draft.attention.normalized_keys,
        )
        for idx, tensor in enumerate(draft_working):
            self.assertEqual(tensor.untyped_storage().data_ptr(), target_slab_ptr)
            for other in draft_working[idx + 1:]:
                self.assertFalse(_tensors_overlap(tensor, other))

        # Direct AttentionScratch.allocate(..., examples=alias_examples) (e.g., row_shard_attention)
        # also reuses all 10 overlaid attn.* views from the live slab with zero fresh allocation.
        direct_attn = AttentionScratch.allocate(8, 4, "cpu", candidate_tokens=4, examples=alias_examples)
        for tensor in (
            direct_attn.projected,
            direct_attn.query_low,
            direct_attn.query,
            direct_attn.window_values,
            direct_attn.attended,
            direct_attn.output,
            direct_attn.index_query,
            direct_attn.index_weights,
            direct_attn.index_keys,
            direct_attn.normalized_keys,
        ):
            self.assertEqual(tensor.untyped_storage().data_ptr(), target_slab_ptr)

        # Mixed cross-world growth/shrink (TP1 16x64 -> TP4 32x16: attn.projected grows while
        # attn.query shrinks): all 10 registered attn.* views rehome onto live slab and stay disjoint.
        mixed_examples: dict = {}
        Scratch.allocate(16, 4, 1, "cpu", candidate_tokens=4, examples=mixed_examples)
        first_mixed_ptr = mixed_examples[slab_key].untyped_storage().data_ptr()
        Scratch.allocate(32, 4, 4, "cpu", candidate_tokens=4, examples=mixed_examples)
        live_mixed_ptr = mixed_examples[slab_key].untyped_storage().data_ptr()
        mixed_attn_views = [
            mixed_examples[(role, fake_torch.bfloat16, dev)]
            for role in (
                "attn.projected",
                "attn.query_low",
                "attn.query",
                "attn.window_values",
                "attn.attended",
                "attn.output",
                "attn.index_query",
                "attn.index_weights",
                "attn.index_keys",
                "attn.normalized_keys",
            )
        ]
        self.assertEqual(mixed_examples[("attn.projected", fake_torch.bfloat16, dev)].shape, (32, 1792))
        self.assertEqual(mixed_examples[("attn.query", fake_torch.bfloat16, dev)].shape, (16, 64, 512))
        for idx, view in enumerate(mixed_attn_views):
            self.assertEqual(view.untyped_storage().data_ptr(), live_mixed_ptr)
            for other in mixed_attn_views[idx + 1:]:
                self.assertFalse(_tensors_overlap(view, other))
        if live_mixed_ptr != first_mixed_ptr:
            self.assertNotIn(
                first_mixed_ptr,
                {t.untyped_storage().data_ptr() for t in mixed_examples.values()},
            )

        # 3. local_logits_rows=0 (suffix output scratch) does not create an overlay slab.
        suffix_examples: dict = {}
        suffix = Scratch.allocate(
            16, 0, 1, "cpu", local_logits_rows=0, full_logits_rows=0,
            examples=suffix_examples, include_engram=False,
        )
        self.assertNotIn(slab_key, suffix_examples)
        self.assertEqual(suffix.local_logits.numel(), 0)
        self.assertIs(suffix.logits, suffix.local_logits)

        # 4. meta device skips overlay cleanly while preserving shapes and dtypes.
        meta_examples: dict = {}
        meta_sc = Scratch.allocate(32, 8, 4, "meta", examples=meta_examples)
        self.assertNotIn(
            ("scratch.attention_logits_overlay.float32", fake_torch.uint8, fake_torch.device("meta")),
            meta_examples,
        )
        self.assertEqual(meta_sc.attention.index_weights.dtype, fake_torch.bfloat16)
        self.assertEqual(meta_sc.local_logits.shape, (8, 32320))
        self.assertEqual(meta_sc.logits.shape, (8, 129280))

        # 5. Invalid row overrides still raise ValueError.
        for bad in (True, -1):
            with self.assertRaises(ValueError):
                Scratch.allocate(16, 4, 1, "cpu", local_logits_rows=bad)
            with self.assertRaises(ValueError):
                Scratch.allocate(16, 4, 1, "cpu", full_logits_rows=bad)

    def test_external_local_alias_still_overlays_attention_with_full_logits(self):
        """A seeded local_logits alias must not disable the attention/full-logits overlay."""
        fake_torch, AttentionScratch, Scratch, DraftScratch, _ = _build_production_scratch_env()
        dev = fake_torch.device("cpu")
        slab_key = ("scratch.attention_logits_overlay.bfloat16", fake_torch.uint8, dev)
        local_key = ("scratch.local_logits", fake_torch.bfloat16, dev)
        logits_key = ("scratch.logits", fake_torch.bfloat16, dev)

        for tokens, samples, world, full_rows in ((8, 8, 1, 8), (16, 1, 4, 1)):
            examples: dict = {}
            shard = _FakeShard(0, world)
            first, last = shard.padded_partition(8)
            heads = (last - first) * 8
            vocabulary = 129280 // world
            external = fake_torch.zeros((samples, vocabulary), dtype=fake_torch.bfloat16, device="cpu")
            external_ptr = external.untyped_storage().data_ptr()
            examples[local_key] = external

            draft = DraftScratch.allocate(
                tokens, samples, world, "cpu", candidate_tokens=1,
                full_logits_rows=full_rows, examples=examples,
            )
            attn_entries = tuple(
                entry
                for entry in overlay_mod.deepseek41_attention_working_entries(tokens, heads)
                if entry[0] not in AttentionScratch.ATTENTION_INDEXER_ROLES
            )
            logits_entries = (("scratch.logits", full_rows * 129280 * 2),)
            layout = overlay_mod.plan_overlay(attn_entries, logits_entries)
            self.assertEqual(layout.saved_bytes, min(
                sum(size for _, size in attn_entries), full_rows * 129280 * 2
            ))

            self.assertIn(slab_key, examples)
            slab = examples[slab_key]
            slab_ptr = slab.untyped_storage().data_ptr()
            self.assertEqual(slab.numel(), layout.slab_bytes)
            self.assertNotEqual(slab_ptr, external_ptr)
            self.assertIs(examples[local_key], external)
            self.assertEqual(draft.local_logits.untyped_storage().data_ptr(), external_ptr)
            self.assertEqual(draft.local_logits.storage_offset(), 0)

            self.assertEqual(draft.logits.untyped_storage().data_ptr(), slab_ptr)
            self.assertEqual(examples[logits_key].untyped_storage().data_ptr(), slab_ptr)
            self.assertFalse(_tensors_overlap(draft.logits, draft.local_logits))

            working = (
                draft.attention.projected,
                draft.attention.query_low,
                draft.attention.query,
                draft.attention.window_values,
                draft.attention.attended,
                draft.attention.output,
            )
            for index, tensor in enumerate(working):
                self.assertEqual(tensor.untyped_storage().data_ptr(), slab_ptr)
                self.assertEqual((tensor.data_ptr() - slab.data_ptr()) % 256, 0)
                for other in working[index + 1:]:
                    self.assertFalse(_tensors_overlap(tensor, other))
            skipped_indexer = (
                draft.attention.index_query,
                draft.attention.index_weights,
                draft.attention.index_keys,
                draft.attention.normalized_keys,
                draft.attention.selected,
                draft.attention.candidates,
                draft.attention.candidate_counts,
            )
            for tensor in skipped_indexer:
                self.assertEqual(tensor.numel(), 0)
                self.assertNotEqual(tensor.untyped_storage().data_ptr(), slab_ptr)
                self.assertFalse(_tensors_overlap(tensor, draft.local_logits))

    def test_external_local_alias_preserves_shared_foreign_attention_views(self):
        """Shared caller examples with existing attention views keep the legacy no-overlay path."""
        fake_torch, _, Scratch, DraftScratch, _ = _build_production_scratch_env()
        dev = fake_torch.device("cpu")
        bf16_slab_key = ("scratch.attention_logits_overlay.bfloat16", fake_torch.uint8, dev)
        examples: dict = {}
        target = Scratch.allocate(
            16, 8, 1, "cpu", candidate_tokens=4, local_logits_rows=8,
            full_logits_rows=0, examples=examples,
        )
        target_slab_ptr = target.local_logits.untyped_storage().data_ptr()
        alias = target.local_logits.view(fake_torch.bfloat16).view(-1)[:8 * 129280].view((8, 129280))
        examples[("scratch.local_logits", fake_torch.bfloat16, dev)] = alias
        draft = DraftScratch.allocate(
            8, 8, 1, "cpu", candidate_tokens=1, full_logits_rows=8, examples=examples,
        )
        self.assertNotIn(bf16_slab_key, examples)
        self.assertEqual(draft.local_logits.untyped_storage().data_ptr(), target_slab_ptr)
        self.assertEqual(draft.attention.query.untyped_storage().data_ptr(), target_slab_ptr)
        self.assertNotEqual(draft.logits.untyped_storage().data_ptr(), target_slab_ptr)
        self.assertFalse(_tensors_overlap(draft.logits, draft.local_logits))

    def test_randomized_allocation_sequences_preserve_full_span_disjointness(self):
        import random

        fake_torch, _, Scratch, _, decl_tensor = _build_production_scratch_env()
        dev = fake_torch.device("cpu")
        slab_key = ("scratch.attention_logits_overlay.float32", fake_torch.uint8, dev)
        local_key = ("scratch.local_logits", fake_torch.float32, dev)
        logits_key = ("scratch.logits", fake_torch.float32, dev)
        rng = random.Random(20261222)

        for trial in range(5):
            examples: dict = {}
            for _ in range(15):
                tokens = rng.choice((4, 8, 16, 32, 64))
                samples = rng.choice((1, 2, 4, 8))
                world = rng.choice((1, 2, 4))
                local_rows = rng.choice((None, 1, 2, 4, 8, 12))
                full_rows = rng.choice((None, 0, 1, 2, 4))
                prior_slab = examples.get(slab_key)
                prior_ptr = prior_slab.untyped_storage().data_ptr() if prior_slab is not None else None

                sc = Scratch.allocate(
                    tokens, samples, world, "cpu",
                    candidate_tokens=min(tokens, 4),
                    local_logits_rows=local_rows,
                    full_logits_rows=full_rows,
                    examples=examples,
                )
                if full_rows != 0:
                    self.assertFalse(_tensors_overlap(sc.local_logits, sc.logits))
                new_ptr = examples[slab_key].untyped_storage().data_ptr()
                if prior_ptr is not None and new_ptr != prior_ptr:
                    self.assertNotIn(
                        prior_ptr,
                        {t.untyped_storage().data_ptr() for t in examples.values()},
                    )
                # Every registered overlaid attn.* view stays on live slab and pairwise disjoint.
                attn_views = [
                    examples[(role, fake_torch.bfloat16, dev)]
                    for role in (
                        "attn.projected",
                        "attn.query_low",
                        "attn.query",
                        "attn.window_values",
                        "attn.attended",
                        "attn.output",
                        "attn.index_query",
                        "attn.index_weights",
                        "attn.index_keys",
                        "attn.normalized_keys",
                    )
                ]
                for idx, view in enumerate(attn_views):
                    self.assertEqual(view.untyped_storage().data_ptr(), new_ptr)
                    for other in attn_views[idx + 1:]:
                        self.assertFalse(_tensors_overlap(view, other))
                if local_key in examples and logits_key in examples:
                    self.assertFalse(_tensors_overlap(examples[local_key], examples[logits_key]))
                    # Check arbitrary TP1/TP2/TP4 slices up to registered capacities.
                    for test_world in (1, 2, 4):
                        vocab = 129280 // test_world
                        max_local_r = examples[local_key].numel() // vocab
                        max_full_r = examples[logits_key].numel() // 129280
                        rows = min(max_local_r, max_full_r, 4)
                        if rows > 0:
                            probe_local = decl_tensor(
                                examples, "scratch.local_logits", (rows, vocab), fake_torch.float32, "cpu"
                            )
                            probe_full = decl_tensor(
                                examples, "scratch.logits", (rows, 129280), fake_torch.float32, "cpu"
                            )
                            self.assertFalse(_tensors_overlap(probe_local, probe_full))


if __name__ == "__main__":
    unittest.main()
